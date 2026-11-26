"""T2 sequence trainer for the spiking student: truncated BPTT over windows of K consecutive
decisions, with the ALIF membrane potential + threshold adaptation optionally CARRIED from
one decision's last tick into the next decision's first tick (CRPI-style, Xu et al. ICML
2026; the fix that let the L8 walker run at T = 1-3).

Same network (ALIF 73->512->512->64, population vote), same data (data/t2/round*.npz via
scripts/t2_data.py, faults re-corrupted the same way), same validation-episode split and
the same loss (soft-label KL + 0.1 CE, or class-weighted hard CE) as scripts/t2_train_snn.py.
What changes:

  * samples are windows of `burnin + K` consecutive decisions of one episode (random phase
    per epoch). Carry mode: the state starts at rest at the window's first decision (or at
    the true episode start, if that is inside the window) and is carried through it; the
    first `burnin` decisions only warm the state (no loss). No-carry mode: every decision
    starts from rest (exactly what t2_train_snn.py / the evaluator do), burn-in unused.
  * `--K 1 --no-carry` therefore reproduces the old per-decision trainer (shuffled single
    decisions), used for the longer "improved-fidelity" reset baseline.
  * the spike encoding runs on the GPU (torch_encode, same distribution as
    train_snn_go2._encode_batch; the TTFS part is identical) to keep CPU use low.

Validation reports two accuracies on the held-out episodes: `val_reset` (every decision from
rest, = t2_train_snn.py's val_acc) and `val_carry` (each whole episode run from its first
decision with the state carried throughout, = what the carry evaluator does closed loop).

Optional MLP-feature distillation (--kd-teacher, R3 S1 last arm, BKDSNN-style; off by
default, default path unchanged): an MSE term between each SNN hidden layer's time-averaged
spike rate, mapped by a learned linear projection (512 -> 512, training-only, saved as
"kd_proj"), and the frozen MLP teacher's post-ReLU hidden activations. The MLP takes its own
input (t2_data with motion=True if the teacher was trained with motion channels; same
samples, asserted identical in the first 37 columns), the SNN keeps its own (no-motion)
input. Loss = KL + 0.1 CE + kd_weight * mean_l MSE_l.

Optional LiDAR event input (--events SPEC, R3 S3; off by default, default path unchanged): the
channels of a nmc.encoding.lidar_events encoder (built by t2_data on the faulted observations)
are appended to the direct input; the spec is stored in the checkpoint ("events") and the
evaluator's Student runs the same encoder online.

Usage (WSL):  python scripts/t2_train_snn_seq.py --rounds 0,1,2,3,4,5,6,7,8,9 --tsteps 10 \
                  --carry --out assets/t2/carry/snn_T10_carry_seed0.pt --device cuda
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
import torch.nn.functional as F

from nmc.controllers.snn import LIFNet
from nmc.encoding.spike_encoding import encode_nav_obs_dim
import t2_data

N_LIDAR = 32
MAX_RATE_P = 200.0 * 1.0 / 1000.0          # = train_snn_go2.MAX_RATE_P
_ARENA_HALF_M, _V_MAX, _OMEGA_MAX = 5.0, 0.8, 1.5


ENCODING = "rate"       # set in main(): "rate" (spike encoder, default) or "direct"


def direct_features(xb: torch.Tensor, motion: bool):
    """Analog input (--encoding direct): nearness + the 9 ON/OFF scalars, i.e. exactly the
    probabilities that drive the rate channels (= nmc.encoding.spike_encoding.
    encode_nav_obs_direct), + raw motion-channel values. (N, 41|105)."""
    near = (1.0 - xb[:, :N_LIDAR]).clamp(0.0, 1.0)
    g = xb[:, N_LIDAR:N_LIDAR + 5]
    gx = (g[:, 0] / _ARENA_HALF_M).clamp(-1, 1)
    gy = (g[:, 1] / _ARENA_HALF_M).clamp(-1, 1)
    h = (g[:, 2] / math.pi).clamp(-1, 1)
    vn = (g[:, 3] / _V_MAX).clamp(0.0, 1.0)
    w = (g[:, 4] / _OMEGA_MAX).clamp(-1, 1)
    parts = [near, torch.stack([gx.clamp(min=0), (-gx).clamp(min=0), gy.clamp(min=0),
                                (-gy).clamp(min=0), h.clamp(min=0), (-h).clamp(min=0), vn,
                                w.clamp(min=0), (-w).clamp(min=0)], 1)]
    if motion:
        parts.append(xb[:, 37:])
    return torch.cat(parts, 1)


def torch_encode(xb: torch.Tensor, T: int, motion: bool, gen=None, uniforms=None):
    """GPU twin of train_snn_go2._encode_batch (+ t2_train_snn motion channels).
    xb (N, 37|101) -> (T, N, 73|137). `uniforms` (list of tensors) replaces torch.rand
    for the exactness test against the numpy encoder. With ENCODING == "direct" the analog
    features are repeated at every tick instead: (T, N, 41|105)."""
    if ENCODING == "direct" and uniforms is None:
        return direct_features(xb, motion)[None].expand(T, -1, -1).contiguous()
    N = xb.shape[0]
    u = list(uniforms) if uniforms is not None else None

    def rnd(*shape):
        if u is not None:
            return u.pop(0)
        return torch.rand(*shape, device=xb.device, generator=gen)

    lidar = xb[:, :N_LIDAR]
    near = (1.0 - lidar).clamp(0.0, 1.0)
    rate_dist = (rnd(T, N, N_LIDAR) < (near * MAX_RATE_P)[None]).float()
    lat = torch.round((1.0 - near) * (T - 1)).long()                 # half-to-even, as np
    ttfs = (torch.arange(T, device=xb.device)[:, None, None] == lat[None]) & (near > 0)[None]
    g = xb[:, N_LIDAR:N_LIDAR + 5]
    gx = (g[:, 0] / _ARENA_HALF_M).clamp(-1, 1)
    gy = (g[:, 1] / _ARENA_HALF_M).clamp(-1, 1)
    h = (g[:, 2] / math.pi).clamp(-1, 1)
    vn = (g[:, 3] / _V_MAX).clamp(0.0, 1.0)
    w = (g[:, 4] / _OMEGA_MAX).clamp(-1, 1)
    scal = torch.stack([gx.clamp(min=0), (-gx).clamp(min=0), gy.clamp(min=0), (-gy).clamp(min=0),
                        h.clamp(min=0), (-h).clamp(min=0), vn, w.clamp(min=0), (-w).clamp(min=0)], 1)
    rate_scal = (rnd(T, N, 9) < (scal * MAX_RATE_P)[None]).float()
    parts = [rate_dist, ttfs.float(), rate_scal]
    if motion:
        p = xb[:, 37:] * MAX_RATE_P
        parts.append((rnd(T, N, p.shape[1]) < p[None]).float())
    return torch.cat(parts, 2)


def logits_of(net, out_sum, T):
    """vote readout: population spike counts; membrane readout: time-averaged membrane."""
    if getattr(net, "readout", "vote") == "membrane":
        return out_sum / T
    return out_sum.view(-1, net.n_pops, net.pop_size).sum(-1)


def make_windows(starts, lens, K, burnin, rng, random_phase=True):
    """Index matrix (Nw, burnin + K) into the flat sample arrays, -1 = padding. Loss
    positions are columns >= burnin with index >= 0. Left padding (burn-in reaching before
    the episode start) is fed as zero input from the resting state, which keeps the state
    exactly at rest, i.e. it is the true episode start."""
    rows = []
    L = burnin + K
    for s0, n in zip(starts, lens):
        ph = int(rng.integers(K)) if (random_phase and K > 1) else 0
        for ws in range(-ph, n, K):
            a, b = max(ws, 0), min(ws + K, n)
            if b <= a:
                continue
            row = np.full(L, -1, dtype=np.int64)
            lo = max(0, a - burnin)                          # first decision fed (episode-relative)
            seq = np.arange(lo, b)
            off = burnin - (a - lo)                           # column where `lo` goes
            row[off:off + len(seq)] = s0 + seq
            rows.append(row)
    return np.stack(rows)


FUSED = False          # set in main(): Triton time loop (nmc.controllers.alif_fused)
GRAD_OPTS = {}         # set in main(): gperiod / detach_reset (training gradients only)


def run_windows(net, xg, idx, T, motion, carry, gen=None, return_hidden=False):
    """idx (B, L) long tensor on device. Returns logits (B, L, 4). return_hidden=True
    (fused only, for --kd-teacher) appends the hidden layers' per-decision time-averaged
    spike rates [(B, L, N_l), ...]."""
    B, L = idx.shape
    valid = (idx >= 0)
    flat = xg[idx.clamp(min=0).reshape(-1)]
    enc = torch_encode(flat, T, motion, gen=gen) * valid.reshape(1, -1, 1).float()
    if FUSED:
        from nmc.controllers.alif_fused import fused_lifnet_ticks
        # (T, B*L, F) -> continuous tick stream (L*T, B, F); decision l = ticks l*T..l*T+T-1
        ticks = enc.view(T, B, L, -1).permute(2, 0, 1, 3).reshape(L * T, B, -1)
        res = fused_lifnet_ticks(net, ticks, period=0 if carry else T,
                                 gperiod=T if GRAD_OPTS.get("cut") else 0,
                                 detach_reset=GRAD_OPTS.get("detach_reset", False),
                                 aperiod=T if (carry and not GRAD_OPTS.get("carry_adapt", True)) else 0,
                                 return_hidden=return_hidden)
        spk = res[0]
        out = spk.view(L, T, B, -1).sum(1)                           # (L, B, 64|4)
        lg = logits_of(net, out.reshape(L * B, -1), T).view(L, B, -1).transpose(0, 1)
        ticks = (spk.view(L, T, B, -1).permute(2, 0, 1, 3)            # (B, L, T, 4) per-tick
                 if getattr(net, "readout", "vote") == "membrane" else None)
        if return_hidden:
            hid = [h.view(L, T, B, -1).mean(1).transpose(0, 1) for h in res[2]]   # (B, L, N)
            return lg, out.mean(-1).T / T, ticks, hid
        return lg, out.mean(-1).T / T, ticks                          # (B, L) output rate
    if return_hidden:
        raise SystemExit("--kd-teacher needs the fused (CUDA) path")
    if not carry:
        out, _ = net(enc)
        return logits_of(net, out, T).view(B, L, -1), out.view(B, L, -1).mean(-1) / T, None
    enc = enc.view(T, B, L, -1)
    state = None
    outs, rates = [], []
    for l in range(L):
        out, _, state = net.step(enc[:, :, l], state, carry_adapt=GRAD_OPTS.get("carry_adapt", True))
        outs.append(logits_of(net, out, T)); rates.append(out.mean(-1) / T)
    return torch.stack(outs, 1), torch.stack(rates, 1), None


@torch.no_grad()
def validate(net, xg, yh_va, va_starts, va_lens, T, motion, gen, chunk_dec=2048):
    """val_reset (each decision from rest) and val_carry (whole episodes, state carried)."""
    net.eval()
    dev = xg.device
    # reset: all val decisions independent
    allidx = np.concatenate([np.arange(s, s + n) for s, n in zip(va_starts, va_lens)])
    correct = 0
    for k in range(0, len(allidx), chunk_dec):
        ii = torch.as_tensor(allidx[k:k + chunk_dec], device=dev)
        x = torch_encode(xg[ii], T, motion, gen=gen)
        if FUSED:
            from nmc.controllers.alif_fused import fused_lifnet_ticks
            spk, _ = fused_lifnet_ticks(net, x, period=T)
            out = spk.sum(0)
        else:
            out, _ = net(x)
        correct += int((logits_of(net, out, T).argmax(-1) == yh_va[ii]).sum())
    acc_reset = correct / len(allidx)
    # carry: episodes in parallel, padded to the longest, decisions in order
    Lmax = int(max(va_lens))
    idx = np.full((len(va_starts), Lmax), -1, dtype=np.int64)
    for j, (s, n) in enumerate(zip(va_starts, va_lens)):
        idx[j, :n] = np.arange(s, s + n)
    idx = torch.as_tensor(idx, device=dev)
    state = None
    correct = 0
    if FUSED:
        from nmc.controllers.alif_fused import fused_lifnet_ticks
        CH = 16                                                       # decisions per chunk
        for l0 in range(0, Lmax, CH):
            cols = idx[:, l0:l0 + CH]                                 # (Bv, c)
            c = cols.shape[1]
            v = (cols >= 0)
            enc = torch_encode(xg[cols.clamp(min=0).reshape(-1)], T, motion, gen=gen)
            enc = enc * v.reshape(1, -1, 1).float()                   # (T, Bv*c, F)
            ticks = enc.view(T, len(cols), c, -1).permute(2, 0, 1, 3).reshape(c * T, len(cols), -1)
            spk, state = fused_lifnet_ticks(net, ticks, period=0, state=state,
                                            aperiod=0 if GRAD_OPTS.get("carry_adapt", True) else T)
            out = spk.view(c, T, len(cols), -1).sum(1)                # (c, Bv, 64)
            pred = logits_of(net, out.reshape(c * len(cols), -1), T).view(c, len(cols), -1).argmax(-1).T
            correct += int(((pred == yh_va[cols.clamp(min=0)]) & v).sum())
    else:
        for l in range(Lmax):
            col = idx[:, l]
            v = (col >= 0)
            x = torch_encode(xg[col.clamp(min=0)], T, motion, gen=gen) * v[None, :, None].float()
            out, _, state = net.step(x, state, carry_adapt=GRAD_OPTS.get("carry_adapt", True))
            pred = logits_of(net, out, T).argmax(-1)
            correct += int(((pred == yh_va[col.clamp(min=0)]) & v).sum())
    acc_carry = correct / len(allidx)
    return acc_reset, acc_carry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--labels", choices=["hard", "soft"], default="soft")
    ap.add_argument("--faults", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--motion", action="store_true")
    ap.add_argument("--families", default="dropout,sensor_bias,sensor_range,goal_drift")
    ap.add_argument("--carry", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--K", type=int, default=16, help="loss decisions per window")
    ap.add_argument("--burnin", type=int, default=-1,
                    help="warm-up decisions without loss; -1 = auto ceil(100 ticks / T) "
                         "with carry, 0 without")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32, help="windows per optimiser step")
    ap.add_argument("--tsteps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lr-min", type=float, default=0.0, help="cosine floor")
    ap.add_argument("--warmup", type=int, default=0, help="linear warm-up epochs")
    ap.add_argument("--clip", type=float, default=0.0, help="grad-norm clip (0 = off)")
    ap.add_argument("--init", default="", help="warm-start checkpoint (optional)")
    ap.add_argument("--encoding", choices=["rate", "direct"], default="rate",
                    help="rate = Bernoulli rate + TTFS spike encoder (default); direct = the 41 "
                         "normalised analog features as constant input current (DIET-SNN)")
    ap.add_argument("--readout", choices=["vote", "membrane"], default="vote",
                    help="vote = spiking population vote (default); membrane = 4 non-spiking "
                         "leaky-integrator outputs, logits = time-averaged membrane")
    ap.add_argument("--tet", type=float, default=0.0,
                    help="weight of the per-tick soft-label KL (TET); membrane readout + fused only")
    ap.add_argument("--out-floor", type=float, default=0.0,
                    help="output-layer rate floor per neuron per tick (0 = off)")
    ap.add_argument("--out-floor-lambda", type=float, default=0.1)
    ap.add_argument("--carry-adapt", action=argparse.BooleanOptionalAction, default=True,
                    help="carry the ALIF adaptation too (default); --no-carry-adapt = membrane-only "
                         "carry ablation (adaptation restarts each decision)")
    ap.add_argument("--grad-cut", action="store_true",
                    help="carry: stop gradients at decision boundaries (state values still carried)")
    ap.add_argument("--detach-reset", action="store_true",
                    help="surrogate gradient not propagated through the reset/adaptation spike terms")
    ap.add_argument("--select", choices=["best", "last"], default="best",
                    help="saved weights: best validation epoch (in the run's own mode) or last")
    ap.add_argument("--kd-teacher", default="",
                    help="MLP checkpoint for hidden-feature distillation (off if empty), e.g. "
                         "assets/t2/mlp_r9_motion.pt")
    ap.add_argument("--kd-weight", type=float, default=1.0, help="weight of the feature-KD MSE")
    ap.add_argument("--events", default="",
                    help="R3 S3 (off if empty): LiDAR event-encoder spec (nmc.encoding.lidar_events, "
                         "e.g. 'ego_lgmd' or 'sd:theta=0.01'); its channels are appended to the direct "
                         "input (needs --encoding direct; exclusive with --motion)")
    ap.add_argument("--val-base-rounds", default="",
                    help="R3 S5 fine-tuning (off if empty): validation split of these leading "
                         "rounds identical to a run on them alone (e.g. 0,...,9), plus 10%% of the "
                         "added rounds' episodes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fused", action=argparse.BooleanOptionalAction, default=True,
                    help="Triton fused ALIF time loop (CUDA only; verified against LIFNet.step)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    global FUSED, ENCODING
    FUSED = bool(args.fused and args.device.startswith("cuda"))
    ENCODING = args.encoding
    if args.tet > 0 and not (FUSED and args.readout == "membrane"):
        raise SystemExit("--tet needs --readout membrane and the fused (CUDA) path")
    GRAD_OPTS.update(cut=args.grad_cut, detach_reset=args.detach_reset, carry_adapt=args.carry_adapt)
    if (args.grad_cut or args.detach_reset) and not FUSED:
        raise SystemExit("--grad-cut / --detach-reset need the fused (CUDA) path")
    if args.events:
        from nmc.encoding.lidar_events import canonical as ev_canonical, n_channels as ev_channels
        if args.encoding != "direct" or args.motion:
            raise SystemExit("--events needs --encoding direct and no --motion")
        args.events = ev_canonical(args.events)
    mflag = bool(args.motion or args.events)     # extra input columns after the 37 obs
    burnin = args.burnin if args.burnin >= 0 else (math.ceil(100 / args.tsteps) if args.carry else 0)
    if not args.carry:
        burnin = 0
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    fams = tuple(args.families.split(","))
    # optional cache of the (deterministic) dataset build: NMC_T2_CACHE=<dir>
    cdir = os.environ.get("NMC_T2_CACHE", "")

    def load_data(motion, events=""):
        evtag = ("_ev" + events.replace(":", "_").replace(",", "_").replace("=", "")) if events else ""
        cfile = (Path(cdir) / f"t2_r{args.rounds.replace(',', '')}_f{int(args.faults)}_m{int(motion)}"
                 f"_s{args.seed}_{'-'.join(fams)}{evtag}.npz") if cdir else None
        if cfile is not None and cfile.exists():
            z = np.load(cfile)
            return z["X"], z["yh"], z["ys"], z["E"], z["R"]
        out = t2_data.build([int(r) for r in args.rounds.split(",")], faults=args.faults,
                            motion=motion, seed=args.seed, families=fams,
                            **({"events": events} if events else {}))
        if cfile is not None:
            cfile.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cfile, X=out[0], yh=out[1], ys=out[2], E=out[3], R=out[4])
        return out

    X, yh, ys, E, R = load_data(args.motion, args.events)
    kd = None
    if args.kd_teacher:
        from nmc.controllers.mlp import MLPPolicy
        tck = torch.load(ROOT / args.kd_teacher, weights_only=False)
        t_motion = bool(tck.get("motion", False))
        Xt_ = X if t_motion == args.motion else load_data(t_motion)[0]
        assert len(Xt_) == len(X) and np.array_equal(Xt_[:, :37], X[:, :37]), \
            "teacher and student datasets must hold the same samples"
        kd = {"teacher": MLPPolicy(tck["obs_dim"], 4, hidden=tuple(tck.get("hidden", (512, 512)))),
              "X": Xt_, "motion": t_motion}
        kd["teacher"].load_state_dict(tck["state_dict"]); kd["teacher"].eval()
        for p_ in kd["teacher"].parameters():
            p_.requires_grad_(False)
    eps = np.unique(E)
    if not args.val_base_rounds:
        # identical validation split to t2_train_snn.py (first draw of rng after build)
        val_eps = set(rng.choice(eps, max(1, len(eps) // 10), replace=False).tolist())
    else:
        # R3 S5 fine-tuning: keep the ORIGINAL split of the base rounds (same first rng draw
        # over the same episode ids, so the init checkpoint's train episodes stay out of val),
        # then hold out 10% of the added rounds' episodes with a second draw.
        base = set(int(r) for r in args.val_base_rounds.split(","))
        in_base = np.isin(R, list(base))
        eps_base = np.unique(E[in_base])
        eps_new = np.unique(E[~in_base])
        assert np.array_equal(eps_base, np.arange(len(eps_base))), \
            "--val-base-rounds must be the leading rounds of --rounds"
        val_eps = set(rng.choice(eps_base, max(1, len(eps_base) // 10), replace=False).tolist())
        if len(eps_new):
            val_eps |= set(rng.choice(eps_new, max(1, len(eps_new) // 10), replace=False).tolist())
    ep_ids, starts, lens = np.unique(E, return_index=True, return_counts=True)
    assert np.all(np.diff(starts) > 0) and np.array_equal(starts + lens, np.r_[starts[1:], len(E)]), \
        "episodes must be contiguous in t2_data.build output"
    is_va = np.array([e in val_eps for e in ep_ids])
    tr_starts, tr_lens = starts[~is_va], lens[~is_va]
    va_starts, va_lens = starts[is_va], lens[is_va]
    dev = torch.device(args.device)
    gen = torch.Generator(device=dev); gen.manual_seed(args.seed)
    xg = torch.from_numpy(X).to(dev)
    yh_g = torch.from_numpy(yh).to(dev)
    ys_g = torch.from_numpy(ys).to(dev)
    tr_mask = np.zeros(len(E), bool)
    for s, n in zip(tr_starts, tr_lens):
        tr_mask[s:s + n] = True
    counts = np.bincount(yh[tr_mask], minlength=4)
    w = torch.as_tensor(counts.sum() / np.maximum(counts, 1), dtype=torch.float32)
    w = (w / w.mean()).to(dev)
    in_dim = ((N_LIDAR + 9) if args.encoding == "direct" else encode_nav_obs_dim(N_LIDAR)) \
        + (64 if args.motion else 0) + (ev_channels(args.events) if args.events else 0)
    net = LIFNet(in_dim=in_dim, hidden=(512, 512), n_pops=4, pop_size=16, neuron="alif",
                 readout=args.readout).to(dev)
    if args.init:
        net.load_state_dict(torch.load(ROOT / args.init, weights_only=False)["state_dict"])
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    if kd is not None:
        if not FUSED:
            raise SystemExit("--kd-teacher needs the fused (CUDA) path")
        kd["teacher"] = kd["teacher"].to(dev)
        kd["xg"] = torch.from_numpy(kd["X"]).to(dev)
        t_hidden = [m.out_features for m in kd["teacher"].body if isinstance(m, torch.nn.Linear)]
        # learned linear projections: SNN hidden rate (N_l) -> MLP hidden (H_l), training only
        kd["proj"] = torch.nn.ModuleList(torch.nn.Linear(net.fc[i].out_features, h_l)
                                         for i, h_l in enumerate(t_hidden)).to(dev)
        opt.add_param_group({"params": kd["proj"].parameters()})

        def teacher_hidden(x):
            """post-ReLU hidden activations of the frozen MLP (Linear-LN-ReLU-Dropout blocks)."""
            hs, z = [], x
            for m in kd["teacher"].body:
                z = m(z)
                if isinstance(m, torch.nn.ReLU):
                    hs.append(z)
            return hs

    def lr_at(ep_float):
        if args.warmup and ep_float < args.warmup:
            return args.lr * (ep_float + 1e-3) / args.warmup
        p = (ep_float - args.warmup) / max(1e-9, args.epochs - args.warmup)
        return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * min(1.0, p)))

    print(f"samples {len(X)} (train {int(tr_mask.sum())}, val {int((~tr_mask).sum())}; "
          f"{len(tr_starts)}/{len(va_starts)} episodes) in_dim {in_dim} T {args.tsteps} "
          f"carry {args.carry} K {args.K} burnin {burnin} batch {args.batch} lr {args.lr} "
          f"epochs {args.epochs} labels {args.labels} faults {args.faults} motion {args.motion} "
          f"fused {FUSED} carry_adapt {args.carry_adapt} grad_cut {args.grad_cut} detach_reset {args.detach_reset} "
          f"out_floor {args.out_floor} init {args.init or '-'} encoding {args.encoding} "
          f"readout {args.readout} tet {args.tet}" + (f" events {args.events}" if args.events else ""),
          flush=True)
    hist = {"epoch": [], "loss": [], "val_reset": [], "val_carry": [], "lr": [], "time": [],
            "step_loss": []}
    t0 = time.time()
    best = (-1.0, -1, None)          # (val in the run mode, epoch, state_dict)
    for ep in range(args.epochs):
        net.train()
        W = make_windows(tr_starts, tr_lens, args.K, burnin, rng)
        W = W[rng.permutation(len(W))]
        nsteps = math.ceil(len(W) / args.batch)
        tot, nl = 0.0, 0
        kd_tot = 0.0
        run_l, run_n = 0.0, 0
        for k in range(nsteps):
            for g_ in opt.param_groups:
                g_["lr"] = lr_at(ep + k / nsteps)
            idx = torch.as_tensor(W[k * args.batch:(k + 1) * args.batch], device=dev)
            if kd is None:
                logits, orate, ticks = run_windows(net, xg, idx, args.tsteps, mflag, args.carry,
                                                   gen=gen)
            else:
                logits, orate, ticks, hid = run_windows(net, xg, idx, args.tsteps, mflag,
                                                        args.carry, gen=gen, return_hidden=True)
            lm = (idx >= 0)
            lm[:, :burnin] = False
            sel = idx[lm]
            lg = logits[lm]
            yb = yh_g[sel]
            if args.labels == "soft":
                loss = F.kl_div(F.log_softmax(lg, -1), ys_g[sel], reduction="batchmean") \
                    + 0.1 * F.cross_entropy(lg, yb)
            else:
                loss = F.cross_entropy(lg, yb, weight=w)
            if args.tet > 0:
                # TET (Deng et al. ICLR 2022): the same soft-label KL on every tick's logits
                tl_ = ticks[lm]                                        # (n, T, 4)
                tgt = ys_g[sel][:, None].expand_as(tl_)
                loss = loss + args.tet * F.kl_div(F.log_softmax(tl_, -1).reshape(-1, tl_.shape[-1]),
                                                  tgt.reshape(-1, tl_.shape[-1]),
                                                  reduction="batchmean")
            if kd is not None:
                with torch.no_grad():
                    th = teacher_hidden(kd["xg"][sel])
                kd_l = sum(F.mse_loss(pj(h[lm]), t_) for pj, h, t_ in zip(kd["proj"], hid, th)) / len(th)
                loss = loss + args.kd_weight * kd_l
                kd_tot += float(kd_l) * len(sel)
            if args.out_floor > 0:
                # output-activity floor: squared hinge on the per-decision output-layer rate
                loss = loss + args.out_floor_lambda * (
                    F.relu(args.out_floor - orate[lm]) / args.out_floor).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            if args.clip > 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
            opt.step()
            tot += float(loss) * len(sel); nl += len(sel)
            run_l += float(loss); run_n += 1
            if (k + 1) % 200 == 0:
                hist["step_loss"].append((ep + (k + 1) / nsteps, run_l / run_n))
                print(f"  ep {ep} step {k + 1}/{nsteps}: loss(last {run_n}) {run_l / run_n:.4f}", flush=True)
                run_l, run_n = 0.0, 0
            if ep == 0 and k == 19:
                print(f"  20 steps in {time.time() - t0:.1f}s ({nsteps} steps/epoch)", flush=True)
        acc_r, acc_c = validate(net, xg, yh_g, va_starts, va_lens, args.tsteps, mflag, gen)
        hist["epoch"].append(ep); hist["loss"].append(tot / nl); hist["val_reset"].append(acc_r)
        hist["val_carry"].append(acc_c); hist["lr"].append(lr_at(ep + 1)); hist["time"].append(time.time() - t0)
        if kd is not None:
            hist.setdefault("kd_mse", []).append(kd_tot / nl)
        print(f"epoch {ep:3d}: loss {tot / nl:.4f}  val_reset {acc_r:.3f}  val_carry {acc_c:.3f}  "
              + (f"kd_mse {kd_tot / nl:.4f}  " if kd is not None else "")
              + f"[{time.time() - t0:.0f}s]", flush=True)
        v_mode = acc_c if args.carry else acc_r
        if v_mode > best[0]:
            best = (v_mode, ep, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    last_sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    sd, sel_ep = (best[2], best[1]) if args.select == "best" else (last_sd, args.epochs - 1)
    vm = hist["val_carry"] if args.carry else hist["val_reset"]
    val_acc = vm[sel_ep]
    torch.save({"state_dict": sd, "selected_epoch": sel_ep, "select": args.select,
                "in_dim": in_dim, "hidden": [512, 512], "n_pops": 4, "pop_size": 16,
                "tsteps": args.tsteps, "neuron": "alif", "motion": args.motion,
                "encoding": args.encoding, "readout": args.readout, "tet": args.tet,
                "carry": bool(args.carry), "carry_adapt": bool(args.carry_adapt),
                "K": args.K, "burnin": burnin,
                "labels": args.labels, "faults": args.faults, "families": list(fams),
                "rounds": args.rounds, "args": vars(args), "val_acc": val_acc, "hist": hist,
                **({"events": args.events} if args.events else {}),
                **({"kd_teacher": args.kd_teacher, "kd_weight": args.kd_weight,
                    "kd_proj": {k: v.detach().cpu() for k, v in kd["proj"].state_dict().items()}}
                   if kd is not None else {})}, out)
    print(json.dumps({"out": args.out, "selected_epoch": sel_ep, "val_acc": val_acc,
                      "val_reset": hist["val_reset"][sel_ep], "val_carry": hist["val_carry"][sel_ep]}),
          flush=True)


if __name__ == "__main__":
    main()
