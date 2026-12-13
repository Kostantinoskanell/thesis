// SNN v2 inference core + ThreshAdapt -- time-multiplexed, event-driven, bit-exact with
// src/nmc/fpga/fixed_point.py (FxpSNNv2.forward, SigmaDeltaInt, ThreshAdaptInt).
//
// Dataflow per CMD_STEP (one navigation decision, T ticks):
//   1. unpack the frame; sigma-delta encoder on the 32 nearness values -> 64 event counts
//   2. layer-0 current I0 = W0 . xq, computed ONCE per decision and held over the T ticks
//      (the input is constant within a decision) -- 512 x 105 MACs, LANES in parallel
//   3. for t in 0..T-1:
//        layer 0 neuron update (leak, threshold incl. adaptation, spike, subtractive reset),
//        emitting a list of spiking neuron indices;
//        layer-1 current = sum of the W1T rows of the spiking layer-0 neurons (event-driven:
//        work ~ #spikes x 512 / LANES, no multiplies);
//        layer 1 neuron update -> spike list; readout current = sum of W2T rows of those
//        spikes; leaky readout membrane O and its running sum S.
//   4. action = first argmax of S; optional ThreshAdapt update of the per-neuron thresholds.
// Arithmetic: fixed-width integers, saturation sat_bits (AP_SAT), rounding rsr = AP_RND.
#include "snn_core.h"

#include <cstdint>

namespace {
using namespace snn;

// ---------------------------------------------------------------- parameters (BRAM / regs)
static int32_t hdr[HDR_WORDS];
static int32_t TH0[2][N_H], KA[2][N_H], RSTAR[2][N_H], INV[2][N_H];
static int8_t W0[N_H][N_IN];
static int8_t W1T[N_H][N_H];
static int8_t W2T[N_H][N_OUT];
// ---------------------------------------------------------------- persistent state
static int32_t near_prev[N_RAY], sd_acc[N_RAY];
static bool sd_valid = false;
static int32_t R[2][N_H], D[2][N_H], DTH[2][N_H];
static uint32_t n_sat = 0;
// ---------------------------------------------------------------- e-prop engine state
static int32_t ehdr[EP_HDR_WORDS];
static int32_t LUT[LUT_MAX], VQ[2][N_H], S1M[N_H], K0M[N_H], CQ[T_MAX], GQ[T_MAX];
static int32_t W0_sh[N_H][N_IN], W0_anc[N_H][N_IN];      // int8 + G guard bits
static int32_t W2_sh[N_OUT][N_H], W2_anc[N_OUT][N_H];
static int64_t REC_V[2][T_MAX][N_H];                     // M - THR before the reset, per tick
static bool REC_Z1[T_MAX][N_H];
static int32_t REC_X[N_IN];

inline int64_t rsr(int64_t x, int k) {
    if (k > 0) return (x + (int64_t(1) << (k - 1))) >> k;
    if (k < 0) return x << (-k);
    return x;
}
inline int64_t sat_bits(int64_t x, int bits) {
    const int64_t hi = (int64_t(1) << (bits - 1)) - 1, lo = -(int64_t(1) << (bits - 1));
    if (x > hi) { ++n_sat; return hi; }
    if (x < lo) { ++n_sat; return lo; }
    return x;
}
inline int64_t clip(int64_t x, int64_t lo, int64_t hi) { return x < lo ? lo : (x > hi ? hi : x); }

void ta_apply() {
    const int Fd = hdr[H_FD];
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            DTH[l][j] = (int32_t)rsr((int64_t)D[l][j] * TH0[l][j], Fd);
        }
}

void ta_reset() {
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            R[l][j] = RSTAR[l][j];
            D[l][j] = 0;
        }
    ta_apply();
}

void ta_update(const uint8_t cnt[2][N_H]) {
    const int Fr = hdr[H_FR], Fi = hdr[H_FI], Fz = hdr[H_FZ], Fd = hdr[H_FD];
    const int64_t ZMAX = hdr[H_ZMAX], DMAX = hdr[H_DMAX];
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            int64_t r = R[l][j];
            r = r + rsr(((int64_t)cnt[l][j] << Fr) - r, hdr[H_ALPHA_SH]);
            int64_t zq = clip(rsr((r - RSTAR[l][j]) * (int64_t)INV[l][j], Fr + Fi - Fz), -ZMAX, ZMAX);
            int64_t d = D[l][j];
            d = d - rsr(d, hdr[H_LAM_SH]) + rsr(zq << (Fd - Fz), hdr[H_ETA_SH]);
            R[l][j] = (int32_t)r;
            D[l][j] = (int32_t)clip(d, -DMAX, DMAX);
        }
    ta_apply();
}

uint32_t read_u32(hls::stream<axis_word>& s) { return (uint32_t)s.read().data; }

void load(hls::stream<axis_word>& s) {
    for (int i = 0; i < HDR_WORDS; ++i) hdr[i] = (int32_t)read_u32(s);
    // per-neuron constants in stream order TH0, KA, RSTAR, INV (each [2][N_H]); explicit loops instead
    // of an array of pointers (Vitis HLS rejects pointer-to-pointer, HLS 214-134). Same read order.
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) TH0[l][j] = (int32_t)read_u32(s);
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) KA[l][j] = (int32_t)read_u32(s);
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) RSTAR[l][j] = (int32_t)read_u32(s);
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) INV[l][j] = (int32_t)read_u32(s);
    // int8 weights, 4 per word, little-endian byte order, in file order. One flat byte counter k runs
    // across W0, W1T, W2T (as before: a word may straddle two tensors).
    uint32_t w = 0;
    int k = 0;
    for (int j = 0; j < N_H; ++j)
        for (int i = 0; i < N_IN; ++i) {
            if ((k & 3) == 0) w = read_u32(s);
            W0[j][i] = (int8_t)((w >> (8 * (k & 3))) & 0xFF);
            ++k;
        }
    for (int i = 0; i < N_H; ++i)
        for (int j = 0; j < N_H; ++j) {
            if ((k & 3) == 0) w = read_u32(s);
            W1T[i][j] = (int8_t)((w >> (8 * (k & 3))) & 0xFF);
            ++k;
        }
    for (int i = 0; i < N_H; ++i)
        for (int o = 0; o < N_OUT; ++o) {
            if ((k & 3) == 0) w = read_u32(s);
            W2T[i][o] = (int8_t)((w >> (8 * (k & 3))) & 0xFF);
            ++k;
        }
    n_sat = 0;
    sd_valid = false;
    ta_reset();
}

// one ALIF layer tick; returns #spikes, writes their indices to spk. The layer's input current is
// cur[j] << sh (F3: the shift is applied here instead of a separate in-place pass over I0 / I1 --
// same values, one 512-cycle pass per tick less, and the 64-bit barrel shift is off the MAC path)
int alif_tick(int l, int t, const int64_t cur[N_H], int sh, int32_t M[N_H], int32_t A[N_H], uint8_t cnt[N_H],
              uint16_t spk[N_H]) {
    const int Lb = hdr[H_LEAK_BITS], Fa = hdr[H_FA], mb = hdr[H_MEM_BITS];
    const int64_t BQ = hdr[H_BQ], RQ = hdr[H_RQ];
    int n = 0;
    for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
        int64_t m = sat_bits(rsr(BQ * M[j], Lb) + (cur[j] << sh), mb);
        int64_t thr = (int64_t)TH0[l][j] + DTH[l][j] + rsr((int64_t)KA[l][j] * A[j], Fa);
        bool z = m > thr;
        REC_V[l][t][j] = m - thr;
        if (l == 1) REC_Z1[t][j] = z;
        if (z) {
            m -= thr;
            spk[n++] = (uint16_t)j;
            cnt[j] += 1;
        }
        M[j] = (int32_t)m;
        A[j] = (int32_t)(rsr(RQ * A[j], Lb) + ((int64_t)z << Fa));
    }
    return n;
}

void step(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, bool adapt) {
    // ---- 1. frame
    const bool new_ep = read_u32(s_in) != 0;
    int32_t xq[N_IN];
#pragma HLS ARRAY_PARTITION variable = xq cyclic factor = 16
    for (int w = 0; w < 11; ++w) {
        uint32_t v = read_u32(s_in);
        for (int b = 0; b < 4; ++b)
            if (4 * w + b < N_DIRECT) xq[4 * w + b] = (v >> (8 * b)) & 0xFF;
    }
    int32_t near[N_RAY];
    for (int w = 0; w < 16; ++w) {
        uint32_t v = read_u32(s_in);
        near[2 * w] = v & 0xFFFF;
        near[2 * w + 1] = (v >> 16) & 0xFFFF;
    }
    // ---- sigma-delta encoder
    if (new_ep) sd_valid = false;
    uint8_t ev[2 * N_RAY];
    const int k = hdr[H_SD_K], nmax = hdr[H_NMAX];
    for (int r = 0; r < N_RAY; ++r) {
#pragma HLS PIPELINE II = 1
        ev[r] = 0;
        ev[N_RAY + r] = 0;
        if (sd_valid) {
            int32_t acc = sd_acc[r] + (near[r] - near_prev[r]);
            int32_t mag = acc < 0 ? -acc : acc;
            int32_t n = mag >> k;
            if (n > nmax) n = nmax;
            if (n > 0) {
                if (acc > 0) ev[r] = (uint8_t)n; else ev[N_RAY + r] = (uint8_t)n;
                acc = 0;
            }
            sd_acc[r] = acc;
        } else {
            sd_acc[r] = 0;
        }
        near_prev[r] = near[r];
    }
    sd_valid = true;
    for (int c = 0; c < 2 * N_RAY; ++c) xq[N_DIRECT + c] = ev[c] * hdr[H_EV_UNIT];
    for (int i = 0; i < N_IN; ++i) REC_X[i] = xq[i];

    // ---- 2. held layer-0 current
    int64_t I0[N_H], I1[N_H];
#pragma HLS ARRAY_PARTITION variable = I1 cyclic factor = 16
#pragma HLS BIND_STORAGE variable = I1 type = ram_2p impl = lutram
    // F3: LANES products per cycle are summed into `part` (an adder tree outside the recurrence),
    // then acc += part; integer addition is associative, so the sum is the same as i-sequential.
    for (int j = 0; j < N_H; ++j) {
        int64_t acc = 0;
        for (int ib = 0; ib < N_IN; ib += LANES) {
#pragma HLS PIPELINE II = 1
            int64_t part = 0;
            for (int u = 0; u < LANES; ++u) {
#pragma HLS UNROLL
                const int i = ib + u;
                if (i < N_IN) part += (int64_t)W0[j][i] * xq[i];
            }
            acc += part;
        }
        I0[j] = acc;  // << H_F0 is applied in alif_tick
    }
    // ---- 3. T ticks
    static int32_t M[2][N_H], A[2][N_H];
    uint8_t cnt[2][N_H];
    uint16_t spk[N_H];
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) { M[l][j] = 0; A[l][j] = 0; cnt[l][j] = 0; }
    int64_t O[N_OUT] = {0, 0, 0, 0}, S[N_OUT] = {0, 0, 0, 0};
    const int T = hdr[H_T], Lb = hdr[H_LEAK_BITS], mb = hdr[H_MEM_BITS], ob = hdr[H_OUT_BITS];
    const int64_t BQ = hdr[H_BQ];
    for (int t = 0; t < T; ++t) {
        int n0 = alif_tick(0, t, I0, hdr[H_F0], M[0], A[0], cnt[0], spk);
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
#pragma HLS UNROLL factor = 16
            I1[j] = 0;
        }
        for (int s = 0; s < n0; ++s) {
#pragma HLS LOOP_TRIPCOUNT min = 0 max = 512 avg = 30
            const int pre = spk[s];
            for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
#pragma HLS UNROLL factor = 16
                I1[j] += W1T[pre][j];
            }
        }
        int n1 = alif_tick(1, t, I1, hdr[H_F1], M[1], A[1], cnt[1], spk);
        int64_t co[N_OUT] = {0, 0, 0, 0};
        for (int s = 0; s < n1; ++s) {
#pragma HLS LOOP_TRIPCOUNT min = 0 max = 512 avg = 16
            for (int o = 0; o < N_OUT; ++o) co[o] += W2T[spk[s]][o];
        }
        for (int o = 0; o < N_OUT; ++o) {
#pragma HLS PIPELINE off
            // F3: not pipelined -- two saturation counters (n_sat) per output made a 1-cycle recurrence
            O[o] = sat_bits(rsr(BQ * O[o], Lb) + (co[o] << hdr[H_F2]), mb);
            S[o] = sat_bits(S[o] + O[o], ob);
        }
    }
    int action = 0;
    for (int o = 1; o < N_OUT; ++o) {
#pragma HLS PIPELINE off
        if (S[o] > S[action]) action = o;
    }
    if (adapt) ta_update(cnt);

    // ---- 4. output
    uint32_t outw[OUT_WORDS];
    for (int w = 0; w < 16; ++w)
        outw[w] = ev[4 * w] | (ev[4 * w + 1] << 8) | (ev[4 * w + 2] << 16) | ((uint32_t)ev[4 * w + 3] << 24);
    for (int o = 0; o < N_OUT; ++o) {
        outw[16 + 2 * o] = (uint32_t)((uint64_t)S[o] & 0xFFFFFFFFu);
        outw[16 + 2 * o + 1] = (uint32_t)(((uint64_t)S[o] >> 32) & 0xFFFFFFFFu);
    }
    uint32_t tot[2] = {0, 0}, chk[2] = {0, 0}, dchk[2] = {0, 0};
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
            tot[l] += cnt[l][j];
            chk[l] += (uint32_t)(j + 1) * cnt[l][j];
            if (adapt) dchk[l] += (uint32_t)(j + 1) * (uint32_t)D[l][j];
        }
    outw[24] = (uint32_t)action;
    outw[25] = tot[0]; outw[26] = tot[1];
    outw[27] = chk[0]; outw[28] = chk[1];
    outw[29] = dchk[0]; outw[30] = dchk[1];
    for (int w = 0; w < OUT_WORDS; ++w) {
        axis_word a;
        a.data = outw[w];
        a.last = (w == OUT_WORDS - 1);
        s_out.write(a);
    }
}

// ================================================================ e-prop engine (EPropInt)
void ep_load(hls::stream<axis_word>& s) {
    for (int i = 0; i < EP_HDR_WORDS; ++i) ehdr[i] = (int32_t)read_u32(s);
    for (int i = 0; i < ehdr[E_LUTN]; ++i) LUT[i] = (int32_t)read_u32(s);
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) VQ[l][j] = (int32_t)read_u32(s);
    for (int j = 0; j < N_H; ++j) S1M[j] = (int32_t)read_u32(s);
    for (int j = 0; j < N_H; ++j) K0M[j] = (int32_t)read_u32(s);
    for (int t = 0; t < T_MAX; ++t) CQ[t] = (int32_t)read_u32(s);
    for (int t = 0; t < T_MAX; ++t) GQ[t] = (int32_t)read_u32(s);
    const int G = ehdr[E_G];
    for (int j = 0; j < N_H; ++j)
        for (int i = 0; i < N_IN; ++i) W0_sh[j][i] = W0_anc[j][i] = (int32_t)W0[j][i] << G;
    for (int k = 0; k < N_OUT; ++k)
        for (int j = 0; j < N_H; ++j) W2_sh[k][j] = W2_anc[k][j] = (int32_t)W2T[j][k] << G;
}

inline int64_t psi(int l, int j, int64_t v) {
    int64_t a = v < 0 ? -v : v;
    int64_t idx = (a * (int64_t)VQ[l][j]) >> 24;
    if (idx > ehdr[E_LUTN] - 1) idx = ehdr[E_LUTN] - 1;
    return LUT[idx];
}

// shadow update + anchor + clip + int8 write-back; returns the new int8 weight
inline int8_t ep_apply(int32_t& wsh, int32_t anc, int64_t dw, int64_t wb) {
    const int G = ehdr[E_G];
    int64_t w = (int64_t)wsh + dw;
    w = w + rsr(((int64_t)anc - w) * ehdr[E_ANC], ehdr[E_ANCF]);
    w = clip(w, -wb, wb);
    wsh = (int32_t)w;
    return (int8_t)clip(rsr(w, G), -ehdr[E_QMAX], ehdr[E_QMAX]);
}

void ep_learn(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out) {
    const int Fs = ehdr[E_FS], G = ehdr[E_G], Fp = ehdr[E_FP], T = ehdr[E_T];
    int64_t Lout[N_OUT];
    for (int k = 0; k < N_OUT; ++k) Lout[k] = (int64_t)(int32_t)read_u32(s_in);
    // L1_j = s2 sum_k Wo_kj Lout_k (current int8 readout weights)
    static int64_t L1[N_H], P[N_H], h[N_H], zbar[N_H], ebar[N_H], q[N_H];
    for (int j = 0; j < N_H; ++j) {
        int64_t acc = 0;
        for (int k = 0; k < N_OUT; ++k) acc += (int64_t)W2T[j][k] * Lout[k];
        L1[j] = rsr(acc * ehdr[E_S2M], ehdr[E_S2SH]);
        P[j] = h[j] = zbar[j] = ebar[j] = 0;
    }
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < N_H; ++i) q[i] = rsr(rsr(psi(1, i, REC_V[1][t][i]) * L1[i], Fs) * S1M[i], ehdr[E_S1SH] - 16);
        for (int j = 0; j < N_H; ++j) {
            // L0_j = sum_i W1[i][j] q_i = row j of W1T (pre-major) . q  -- same layout as the forward
            int64_t acc = 0;
            for (int i = 0; i < N_H; ++i) {
#pragma HLS PIPELINE II = 1
                acc += (int64_t)W1T[j][i] * q[i];
            }
            const int64_t L0 = rsr(acc, 16);
            const int64_t p0 = psi(0, j, REC_V[0][t][j]);
            const int64_t e = rsr(p0 * (GQ[t] - rsr((int64_t)ehdr[E_BAS] * h[j], Fs)), Fs);
            P[j] += rsr(rsr(L0 * CQ[t], Fs) * e, Fs);
            h[j] = rsr(p0 * GQ[t], Fs) + rsr((ehdr[E_RQS] - rsr(p0 * ehdr[E_BAS], Fs)) * h[j], Fs);
            zbar[j] = rsr((int64_t)ehdr[E_BQS] * zbar[j], Fs) + ((int64_t)REC_Z1[t][j] << Fs);
            ebar[j] += zbar[j];
        }
    }
    uint32_t chk0 = 0, chk2 = 0;
    // input layer: dW0_ji = rsr(post0_j * x_i, Fp), post0_j = rsr(P_j K0m_j, Fs + K0sh - G - Fp)
    for (int j = 0; j < N_H; ++j) {
        const int64_t post0 = rsr(P[j] * K0M[j], Fs + ehdr[E_K0SH] - G - Fp);
        for (int i = 0; i < N_IN; ++i) {
#pragma HLS PIPELINE II = 1
            const int64_t dw = rsr(post0 * REC_X[i], Fp);
            W0[j][i] = ep_apply(W0_sh[j][i], W0_anc[j][i], dw, ehdr[E_WB0]);
            chk0 += (uint32_t)(j * N_IN + i + 1) * (uint32_t)W0_sh[j][i];
        }
    }
    // readout: dWo_kj = rsr(post2_k * ebar_j, Fs + Fp), ebar = rsr(ebar invT, Fs)
    for (int k = 0; k < N_OUT; ++k) {
        const int64_t post2 = rsr(Lout[k] * ehdr[E_K2M], Fs + ehdr[E_K2SH] - G - Fp);
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            const int64_t eb = rsr(ebar[j] * ehdr[E_INVT], Fs);
            const int64_t dw = rsr(post2 * eb, Fs + Fp);
            W2T[j][k] = ep_apply(W2_sh[k][j], W2_anc[k][j], dw, ehdr[E_WB2]);
            chk2 += (uint32_t)(k * N_H + j + 1) * (uint32_t)W2_sh[k][j];
        }
    }
    axis_word a;
    a.data = chk0; a.last = 0; s_out.write(a);
    a.data = chk2; a.last = 1; s_out.write(a);
}
}  // namespace

void snn_core(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t cmd, uint32_t flags,
              uint32_t* status) {
#pragma HLS INTERFACE axis port = s_in
#pragma HLS INTERFACE axis port = s_out
#pragma HLS INTERFACE s_axilite port = cmd bundle = CTRL
#pragma HLS INTERFACE s_axilite port = flags bundle = CTRL
#pragma HLS INTERFACE s_axilite port = status bundle = CTRL
#pragma HLS INTERFACE s_axilite port = return bundle = CTRL
#pragma HLS ARRAY_PARTITION variable = W1T cyclic factor = 16 dim = 2
#pragma HLS BIND_STORAGE variable = W1T type = ram_2p impl = bram
#pragma HLS ARRAY_PARTITION variable = W0 cyclic factor = 16 dim = 2
#pragma HLS BIND_STORAGE variable = W0 type = ram_2p impl = bram
    switch (cmd) {
        case CMD_LOAD: load(s_in); break;
        case CMD_STEP: step(s_in, s_out, (flags & 1u) != 0); break;
        case CMD_TA_RESET: ta_reset(); break;
        case CMD_EP_LOAD: ep_load(s_in); break;
        case CMD_LEARN: ep_learn(s_in, s_out); break;
        default: break;
    }
    *status = n_sat;
}
