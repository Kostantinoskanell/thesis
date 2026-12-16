"""I10: integer golden models and FPGA test-vector packing for the activity-annotated power study
(archive/I10_activity_power/PLAN.md).

Two networks with S_star's layout (scan 187 -> 64, [64 + 48 proprio] -> 256 -> 256 -> 256 -> 12):

* S_star (`sstar_ref`): the integer spiking walker of `nmc.fpga.dsnn_int.DSNNInt` (T1C C3). `sstar_ref` re-implements
  `DSNNInt.step_np` frame by frame (same int64 numpy operations) and additionally returns what the HLS IP outputs
  (per-population spike counts, Fletcher checksums of the last-tick state) and the per-tick spike vectors (for the
  activity figure). `check_sstar` asserts ACT == DSNNInt.step_np on every frame, so the IP is checked against the
  unchanged T1C model.
* dense twin (`DenseTwin`, `DenseInt`): an int8 MLP of the same layout with ReLU activations in [0, 127]
  (clock-driven dense comparator, PLAN D3).
    acc1 = W1 . XQ[48:]                       (int16 x int8)     h1 = clamp(rsr(acc1 Q1[j] + B1[j], S1), 0, 127)
    acc2a = W2a . h1, acc2b = W2b . XQ[:48]  (int8 x uint7, int16 x int8)
                                              h2 = clamp(rsr(acc2a QA[j] + acc2b QB[j] + B2[j], S2), 0, 127)
    acc3 = W3 . h2                            h3 = clamp(rsr(acc3 Q3[j] + B3[j], S3), 0, 127)
    acc4 = W4 . h3                            h4 = clamp(rsr(acc4 Q4[j] + B4[j], S4), 0, 127)
    acc5 = W5 . h4                            ACT = rsr(acc5 MD[a] + BD[a], SD)   (Q.12, int64 BD)
  Weights per-output-row symmetric int8 (dsnn_int.quant_rows); activation scales a_k from calibration.

Packing (both IPs): weights pre-major (one row per input / presynaptic neuron), 4 consecutive outputs per 32-bit word
(byte l = output 4w + l), so 4 lanes consume one word per cycle. Inputs: XQ int16 pairs per word (low half = even index).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from nmc.fpga.dsnn_int import _rsr_np, quant_rows

N_IN, N_PROP, N_SCAN, N_ENC, N_H, N_ACT = 235, 48, 187, 64, 256, 12
LANES = 4
MAGIC_S = 0x49313053  # 'I10S'
MAGIC_D = 0x49313044  # 'I10D'
HDR_WORDS = 16
IN_WORDS = 1 + (N_IN + 1) // 2           # flags + 118 words of int16 pairs
OUT_WORDS_S = N_ACT + 4 + 9              # ACT, spike counts enc/h0/h1/h2, 9 checksums
OUT_WORDS_D = N_ACT + 4 + 4              # ACT, nonzero counts h1..h4, 4 checksums
I32 = (-(1 << 31), (1 << 31) - 1)


def fletcher(x) -> int:
    """sum_j (N - j) x_j mod 2^32 (F5 convention)."""
    x = np.asarray(x, np.int64).astype(np.uint64) & np.uint64(0xFFFFFFFF)
    n = len(x)
    w = np.arange(n, 0, -1, dtype=np.uint64)
    return int((x * w).sum() & np.uint64(0xFFFFFFFF)) if n else 0


def u32(v) -> int:
    return int(v) & 0xFFFFFFFF


def pack_premajor(W_out_in: np.ndarray) -> np.ndarray:
    """(n_out, n_in) int8 -> words (n_in * n_out/4,) uint32, row i = input i, byte l of word w = output 4w + l."""
    W = np.asarray(W_out_in, np.int64)
    n_out, n_in = W.shape
    nw = (n_out + LANES - 1) // LANES
    Wp = np.zeros((n_in, nw * LANES), np.int64)
    Wp[:, :n_out] = W.T
    b = (Wp & 0xFF).astype(np.uint32).reshape(n_in, nw, LANES)
    return (b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)).reshape(-1).astype(np.uint32)


def pack_frames(XQ: np.ndarray) -> np.ndarray:
    XQ = np.asarray(XQ, np.int64)
    assert XQ.min() >= -32768 and XQ.max() <= 32767
    n = XQ.shape[0]
    pad = np.zeros((n, 2 * (IN_WORDS - 1)), np.int64)
    pad[:, :N_IN] = XQ
    lo = (pad[:, 0::2] & 0xFFFF).astype(np.uint32)
    hi = (pad[:, 1::2] & 0xFFFF).astype(np.uint32)
    words = np.zeros((n, IN_WORDS), np.uint32)
    words[:, 1:] = lo | (hi << 16)
    return words


def i32_words(a) -> np.ndarray:
    a = np.asarray(a, np.int64)
    assert a.min() >= I32[0] and a.max() <= I32[1], (a.min(), a.max())
    return (a & 0xFFFFFFFF).astype(np.uint32)


# ===================================================================================== S_star
def sstar_arrays(m):
    """integer constants of a DSNNInt as int64 numpy arrays."""
    g = lambda t: t.cpu().numpy().astype(np.int64)  # noqa: E731
    return dict(We=g(m.We), BE=g(m.BE), DCe=g(m.DCe), DVe=g(m.DVe), THe=g(m.THe), Wp=g(m.Wp), RP=g(m.RP),
                W=[g(w) for w in m.W], B=[g(b) for b in m.B], DC=[g(x) for x in m.DC], DV=[g(x) for x in m.DV],
                TH=[g(x) for x in m.TH], Wo=g(m.Wo), BO=g(m.BO), DO=g(m.DO), MD=g(m.MD),
                T=m.T, M=m.M, FXI=m.FXI, SR=m.SR, FA=m.FA, SD=m.SD, FL=m.FL, P=m.P)


def sstar_ref(A, XQ: np.ndarray, want_spikes=False):
    """One frame at a time (XQ: (235,) int). Returns (out_words (25,) int64, spikes list per tick or None).
    Arithmetic identical to DSNNInt.step_np (int64, 32-bit clamps)."""
    x = np.asarray(XQ, np.int64)
    P, FL, M, T = A["P"], A["FL"], A["M"], A["T"]
    cl = lambda v: np.clip(v, I32[0], I32[1])  # noqa: E731
    IE = A["We"] @ x[P:] + A["BE"]
    IP = _rsr_np((A["Wp"] @ x[:P]) * A["RP"], A["SR"]) + A["B"][0]
    Ce = np.zeros(N_ENC, np.int64); Ve = Ce.copy(); Se = Ce.copy()
    C = [np.zeros(N_H, np.int64) for _ in range(3)]
    V = [c.copy() for c in C]; S = [c.copy() for c in C]
    U = np.zeros(N_ACT, np.int64)
    cnt = np.zeros(4, np.int64)
    spikes = []
    for _t in range(T):
        Ce = cl(_rsr_np(Ce * A["DCe"], FL) + IE)
        Ve = cl(np.where(Se > 0, 0, _rsr_np(Ve * A["DVe"], FL)) + Ce)
        Se = (Ve >= A["THe"]).astype(np.int64)
        cnt[0] += Se.sum()
        s_in = Se
        tick = [Se.copy()]
        for k in range(3):
            I = ((A["W"][k] @ s_in) << M) + (IP if k == 0 else A["B"][k])
            C[k] = cl(_rsr_np(C[k] * A["DC"][k], FL) + I)
            V[k] = cl(np.where(S[k] > 0, 0, _rsr_np(V[k] * A["DV"][k], FL)) + C[k])
            S[k] = (V[k] >= A["TH"][k]).astype(np.int64)
            cnt[k + 1] += S[k].sum()
            s_in = S[k]
            tick.append(S[k].copy())
        U = cl(_rsr_np(U * A["DO"], FL) + ((A["Wo"] @ s_in) << M) + A["BO"])
        spikes.append(tick)
    ACT = _rsr_np(U * A["MD"], A["SD"])
    chk = [fletcher(Ce), fletcher(Ve)]
    for k in range(3):
        chk += [fletcher(C[k]), fletcher(V[k])]
    chk.append(fletcher(U))
    out = np.concatenate([ACT, cnt, np.array(chk, np.int64)])
    return out, (spikes if want_spikes else None)


def sstar_params_words(A) -> np.ndarray:
    hdr = np.zeros(HDR_WORDS, np.int64)
    hdr[:9] = [MAGIC_S, 1, A["T"], A["M"], A["FXI"], A["SR"], A["FA"], A["SD"], A["FL"]]
    parts = [hdr.astype(np.uint64).astype(np.uint32),
             i32_words(A["BE"]), i32_words(A["DCe"]), i32_words(A["DVe"]), i32_words(A["THe"]),
             i32_words(A["RP"])]
    for k in range(3):
        parts += [i32_words(A["B"][k]), i32_words(A["DC"][k]), i32_words(A["DV"][k]), i32_words(A["TH"][k])]
    parts += [i32_words(A["BO"]), i32_words(A["DO"]), i32_words(A["MD"])]
    parts += [pack_premajor(A["We"]), pack_premajor(A["Wp"]), pack_premajor(A["W"][0]), pack_premajor(A["W"][1]),
              pack_premajor(A["W"][2]), pack_premajor(A["Wo"])]
    return np.concatenate(parts).astype(np.uint32)


def sstar_domain(A):
    """ranges the HLS widths rely on (asserted at export)."""
    assert A["T"] == 2 and A["M"] == 8 and A["FL"] == 15
    for k in ("DCe", "DVe"):
        assert 0 <= A[k].min() and A[k].max() < (1 << 16)
    for k in range(3):
        assert 0 <= A["DC"][k].min() and A["DC"][k].max() < (1 << 16)
        assert 0 <= A["DV"][k].min() and A["DV"][k].max() < (1 << 16)
    assert 0 <= A["DO"].min() and A["DO"].max() < (1 << 16)
    assert 0 < A["RP"].min() and A["RP"].max() < (1 << 23)
    assert 0 < A["MD"].min() and A["MD"].max() < (1 << 24)
    assert abs(A["BE"]).max() < (1 << 30)


# ===================================================================================== dense twin
class DenseTwin(nn.Module):
    """float MLP with S_star's exact layout; input = S_star's normalised features xn (235)."""

    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(N_SCAN, N_ENC)
        self.l2 = nn.Linear(N_ENC + N_PROP, N_H)
        self.l3 = nn.Linear(N_H, N_H)
        self.l4 = nn.Linear(N_H, N_H)
        self.l5 = nn.Linear(N_H, N_ACT)

    def forward(self, xn, return_hidden=False):
        h1 = torch.relu(self.l1(xn[:, N_PROP:]))
        h2 = torch.relu(self.l2(torch.cat([h1, xn[:, :N_PROP]], 1)))
        h3 = torch.relu(self.l3(h2))
        h4 = torch.relu(self.l4(h3))
        y = self.l5(h4)
        return (y, [h1, h2, h3, h4]) if return_hidden else y


class DenseInt:
    """integer dense twin (see module docstring). Built from a DenseTwin and activation scales a[0..3]."""

    QMAX = 1 << 23

    def __init__(self, net: DenseTwin, a_scales, FXI=12, FA=12):
        self.FXI, self.FA = FXI, FA
        a = [float(v) for v in a_scales]
        self.a = a
        ux = 2.0 ** -FXI

        def shift_for(qf, bf=None):
            # largest shift with every multiplier < 2^23 and every bias (b / a_out, in output LSBs) < 2^30 after scaling
            bmax = float(np.max(np.abs(bf))) if bf is not None else 0.0
            s = 0
            while s < 40 and np.max(qf) * 2.0 ** (s + 1) < self.QMAX and bmax * 2.0 ** (s + 1) < 2.0 ** 30:
                s += 1
            return s

        W1, s1 = quant_rows(net.l1.weight)
        q1f = (s1.numpy() * ux / a[0])
        self.S1 = shift_for(q1f, net.l1.bias.detach().double().numpy() / a[0])
        self.W1, self.Q1 = W1.numpy(), np.round(q1f * 2.0 ** self.S1).astype(np.int64)
        self.B1 = np.round(net.l1.bias.detach().double().numpy() / a[0] * 2.0 ** self.S1).astype(np.int64)
        W2, s2 = quant_rows(net.l2.weight)
        W2 = W2.numpy()
        self.W2a, self.W2b = W2[:, :N_ENC], W2[:, N_ENC:]
        qaf, qbf = s2.numpy() * a[0] / a[1], s2.numpy() * ux / a[1]
        self.S2 = shift_for(np.concatenate([qaf, qbf]), net.l2.bias.detach().double().numpy() / a[1])
        self.QA, self.QB = np.round(qaf * 2.0 ** self.S2).astype(np.int64), np.round(qbf * 2.0 ** self.S2).astype(np.int64)
        self.B2 = np.round(net.l2.bias.detach().double().numpy() / a[1] * 2.0 ** self.S2).astype(np.int64)
        W3, s3 = quant_rows(net.l3.weight)
        q3f = s3.numpy() * a[1] / a[2]
        self.S3 = shift_for(q3f, net.l3.bias.detach().double().numpy() / a[2])
        self.W3, self.Q3 = W3.numpy(), np.round(q3f * 2.0 ** self.S3).astype(np.int64)
        self.B3 = np.round(net.l3.bias.detach().double().numpy() / a[2] * 2.0 ** self.S3).astype(np.int64)
        W4, s4 = quant_rows(net.l4.weight)
        q4f = s4.numpy() * a[2] / a[3]
        self.S4 = shift_for(q4f, net.l4.bias.detach().double().numpy() / a[3])
        self.W4, self.Q4 = W4.numpy(), np.round(q4f * 2.0 ** self.S4).astype(np.int64)
        self.B4 = np.round(net.l4.bias.detach().double().numpy() / a[3] * 2.0 ** self.S4).astype(np.int64)
        W5, s5 = quant_rows(net.l5.weight)
        mdf = s5.numpy() * a[3] * 2.0 ** FA
        self.SD = shift_for(mdf)
        self.W5, self.MD = W5.numpy(), np.round(mdf * 2.0 ** self.SD).astype(np.int64)
        self.BD = np.round(net.l5.bias.detach().double().numpy() * 2.0 ** (FA + self.SD)).astype(np.int64)
        for B in (self.B1, self.B2, self.B3, self.B4):
            assert np.abs(B).max() < (1 << 31), np.abs(B).max()
        assert np.abs(self.BD).max() < (1 << 47)

    def forward(self, XQ: np.ndarray):
        """XQ (B, 235) int -> out words (B, 20) int64 [ACT 12, nonzero counts 4, checksums 4], hidden list."""
        X = np.asarray(XQ, np.int64)
        if X.ndim == 1:
            X = X[None]
        rq = lambda acc, Q, B, S: np.clip(_rsr_np(acc * Q + B, S), 0, 127)  # noqa: E731
        h1 = rq(X[:, N_PROP:] @ self.W1.T, self.Q1, self.B1, self.S1)
        z2 = (h1 @ self.W2a.T) * self.QA + (X[:, :N_PROP] @ self.W2b.T) * self.QB + self.B2
        h2 = np.clip(_rsr_np(z2, self.S2), 0, 127)
        h3 = rq(h2 @ self.W3.T, self.Q3, self.B3, self.S3)
        h4 = rq(h3 @ self.W4.T, self.Q4, self.B4, self.S4)
        ACT = _rsr_np((h4 @ self.W5.T) * self.MD + self.BD, self.SD)
        hs = [h1, h2, h3, h4]
        nz = np.stack([(h > 0).sum(1) for h in hs], 1)
        chk = np.array([[fletcher(h[b]) for h in hs] for b in range(X.shape[0])], np.int64)
        return np.concatenate([ACT, nz, chk], 1), hs

    def params_words(self) -> np.ndarray:
        hdr = np.zeros(HDR_WORDS, np.int64)
        hdr[:8] = [MAGIC_D, 1, self.S1, self.S2, self.S3, self.S4, self.SD, self.FA]
        bd = self.BD.astype(np.int64)
        bd_lo = (bd & 0xFFFFFFFF).astype(np.uint32)
        bd_hi = ((bd >> 32) & 0xFFFFFFFF).astype(np.uint32)
        for q in (self.Q1, self.QA, self.QB, self.Q3, self.Q4, self.MD):
            assert 0 <= q.min() and q.max() < (1 << 24), (q.min(), q.max())
        parts = [hdr.astype(np.uint64).astype(np.uint32),
                 i32_words(self.Q1), i32_words(self.B1),
                 i32_words(self.QA), i32_words(self.QB), i32_words(self.B2),
                 i32_words(self.Q3), i32_words(self.B3), i32_words(self.Q4), i32_words(self.B4),
                 i32_words(self.MD), bd_lo, bd_hi,
                 pack_premajor(self.W1), pack_premajor(self.W2b), pack_premajor(self.W2a), pack_premajor(self.W3),
                 pack_premajor(self.W4), pack_premajor(self.W5)]
        return np.concatenate(parts).astype(np.uint32)


def write_tv(out_dir, params: np.ndarray, XQ: np.ndarray, expected: np.ndarray):
    """binary (F5 style) + hex (one 32-bit word per line, for the SystemVerilog testbench)."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    fr = pack_frames(XQ)
    ex = (np.asarray(expected, np.int64) & 0xFFFFFFFF).astype(np.uint32)
    params.astype("<u4").tofile(os.path.join(out_dir, "params.bin"))
    np.concatenate([np.array([fr.shape[0]], np.uint32), fr.reshape(-1)]).astype("<u4").tofile(
        os.path.join(out_dir, "frames.bin"))
    ex.reshape(-1).astype("<u4").tofile(os.path.join(out_dir, "expected.bin"))
    for name, arr in (("params.hex", params), ("frames.hex", fr.reshape(-1)), ("expected.hex", ex.reshape(-1))):
        with open(os.path.join(out_dir, name), "w") as f:
            f.write("\n".join(f"{int(v):08x}" for v in arr))
            f.write("\n")
    with open(os.path.join(out_dir, "meta.txt"), "w") as f:
        f.write(f"params_words {params.size}\nframes {fr.shape[0]}\nin_words {fr.shape[1]}\nout_words {ex.shape[1]}\n")
