// F2 plasticity engine (see plast_engine.h for the protocol). Time-multiplexed: one neuron per
// cycle for the per-neuron passes (ThreshAdapt, traces), LANES synapses per cycle for the
// synapse passes (transposed W1 product, W0 / readout write-back). Bit-exact with
// src/nmc/fpga/plasticity_engine.py; arithmetic helpers identical to snn_core.cpp
// (rsr = AP_RND round-half-up shift, clip = AP_SAT to an explicit bound).
#include "plast_engine.h"

namespace {
using namespace pe;

// ---------------------------------------------------------------- engine-owned memories
static int32_t hdr[PE_HDR_WORDS];
static int32_t TH0[2][N_H], RSTAR[2][N_H], INV[2][N_H];      // ThreshAdapt constants
static int32_t R[2][N_H], D[2][N_H];                          // ThreshAdapt state (uint20 / int24)
static int32_t LUT[LUT_MAX], VQ[2][N_H], S1M[N_H], K0M[N_H], CQ[T_MAX], GQ[T_MAX];
static int8_t W0_anc[N_H][N_IN], W2_anc[N_OUT][N_H];          // anchor copies (int8)
static uint32_t rng[LANES];                                   // per-lane xorshift32
static uint32_t n_learn = 0;

inline int64_t rsr(int64_t x, int k) {
    if (k > 0) return (x + (int64_t(1) << (k - 1))) >> k;
    if (k < 0) return x << (-k);
    return x;
}
inline int64_t clip(int64_t x, int64_t lo, int64_t hi) { return x < lo ? lo : (x > hi ? hi : x); }
inline uint32_t xorshift32(uint32_t x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}
uint32_t rd(hls::stream<axis_word>& s) { return (uint32_t)s.read().data; }

void ta_apply(int32_t DTH[2][N_H]) {
    const int Fd = hdr[P_FD];
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            DTH[l][j] = (int32_t)rsr((int64_t)D[l][j] * TH0[l][j], Fd);
        }
}

void ta_reset(int32_t DTH[2][N_H]) {
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            R[l][j] = RSTAR[l][j];
            D[l][j] = 0;
        }
    ta_apply(DTH);
}

// ThreshAdapt (fixed_point.ThreshAdaptInt.update, deterministic rounding, Fd = 24 by default);
// the DTH write-back is fused into the same pass (one neuron per cycle).
void ta_update(const uint8_t cnt[2][N_H], int32_t DTH[2][N_H]) {
    const int Fr = hdr[P_FR], Fi = hdr[P_FI], Fz = hdr[P_FZ], Fd = hdr[P_FD];
    const int64_t ZMAX = hdr[P_ZMAX], DMAX = hdr[P_DMAX];
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            int64_t r = R[l][j];
            r = r + rsr(((int64_t)cnt[l][j] << Fr) - r, hdr[P_ALPHA_SH]);
            const int64_t zq = clip(rsr((r - RSTAR[l][j]) * (int64_t)INV[l][j], Fr + Fi - Fz), -ZMAX, ZMAX);
            int64_t d = D[l][j];
            d = clip(d - rsr(d, hdr[P_LAM_SH]) + rsr(zq << (Fd - Fz), hdr[P_ETA_SH]), -DMAX, DMAX);
            R[l][j] = (int32_t)r;
            D[l][j] = (int32_t)d;
            DTH[l][j] = (int32_t)rsr(d * TH0[l][j], Fd);
        }
}

void load(hls::stream<axis_word>& s, int8_t W0[N_H][N_IN], int8_t W2T[N_H][N_OUT], int32_t DTH[2][N_H]) {
    for (int i = 0; i < PE_HDR_WORDS; ++i) hdr[i] = (int32_t)rd(s);
    // TH0, RSTAR, INV in stream order; explicit loops (Vitis HLS rejects pointer-to-pointer, HLS 214-134)
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) TH0[l][j] = (int32_t)rd(s);
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) RSTAR[l][j] = (int32_t)rd(s);
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) INV[l][j] = (int32_t)rd(s);
    for (int i = 0; i < hdr[P_LUTN]; ++i) LUT[i] = (int32_t)rd(s);
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) VQ[l][j] = (int32_t)rd(s);
    for (int j = 0; j < N_H; ++j) S1M[j] = (int32_t)rd(s);
    for (int j = 0; j < N_H; ++j) K0M[j] = (int32_t)rd(s);
    for (int t = 0; t < T_MAX; ++t) CQ[t] = (int32_t)rd(s);
    for (int t = 0; t < T_MAX; ++t) GQ[t] = (int32_t)rd(s);
    for (int k = 0; k < LANES; ++k) rng[k] = rd(s);
    for (int j = 0; j < N_H; ++j)
        for (int i = 0; i < N_IN; ++i) W0_anc[j][i] = W0[j][i];
    for (int k = 0; k < N_OUT; ++k)
        for (int j = 0; j < N_H; ++j) W2_anc[k][j] = W2T[j][k];
    n_learn = 0;
    ta_reset(DTH);
}

inline int64_t psi(int l, int j, int64_t v) {
    const int64_t a = v < 0 ? -v : v;
    int64_t idx = (a * (int64_t)VQ[l][j]) >> 24;
    if (idx > hdr[P_LUTN] - 1) idx = hdr[P_LUTN] - 1;
    return LUT[idx];
}

// shadow-free SR write-back of one synapse: anchor in the sub-LSB domain, dither from `lane`
inline int8_t sr_apply(int8_t w, int8_t anc, int64_t dw_sh, int lane, int64_t wb) {
    const int G = hdr[P_G];
    const int64_t wg = (int64_t)w << G;
    int64_t t = wg + dw_sh;
    t = t + rsr((((int64_t)anc << G) - t) * hdr[P_ANC], hdr[P_ANCF]);
    rng[lane] = xorshift32(rng[lane]);
    const int64_t u = (int64_t)(rng[lane] >> (32 - G));
    int64_t wn = (int64_t)w + ((t - wg + u) >> G);
    wn = clip(clip(wn, -wb, wb), -hdr[P_QMAX], hdr[P_QMAX]);
    return (int8_t)wn;
}

void learn(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t flags, int8_t W0[N_H][N_IN],
           const int8_t W1T[N_H][N_H], int8_t W2T[N_H][N_OUT], const int64_t REC_V[2][T_MAX][N_H],
           const bool REC_Z1[T_MAX][N_H], const int32_t REC_X[N_IN], int32_t DTH[2][N_H]) {
    const bool ta_on = flags & 1u, ep_on = (flags >> 1) & 1u;
    const int T = hdr[P_T];
    int64_t Lout[N_OUT];
    for (int k = 0; k < N_OUT; ++k) Lout[k] = (int64_t)(int32_t)rd(s_in);

    // ---- 1. spike counts from the recorded membrane distances (z = M > THR <=> v > 0)
    uint8_t cnt[2][N_H];
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            uint8_t c = 0;
            for (int t = 0; t < T; ++t) c += REC_V[l][t][j] > 0;
            cnt[l][j] = c;
        }
    // ---- 2. ThreshAdapt
    if (ta_on) ta_update(cnt, DTH);

    // ---- 3. e-prop (fixed_point.EPropInt.signals, then the SR write-back)
    uint32_t nch0 = 0, nch2 = 0;
    if (ep_on) {
        const int Fs = hdr[P_FS], G = hdr[P_G], Fp = hdr[P_FP];
        const int64_t one_fs = (int64_t)1 << Fs;  // F3: hoisted; z << Fs == (z ? 1 << Fs : 0) for z in {0, 1}
        static int64_t L1[N_H], P[N_H], h[N_H], zbar[N_H], ebar[N_H], q[N_H];
        // F3: q is read LANES-wide by the W1T.q backprop; as BRAM that is 8 banks x 64 x int64 = 16 BRAM36,
        // as distributed RAM ~1k LUT
#pragma HLS BIND_STORAGE variable = q type = ram_2p impl = lutram
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            int64_t acc = 0;
            for (int k = 0; k < N_OUT; ++k) acc += (int64_t)W2T[j][k] * Lout[k];
            L1[j] = rsr(acc * hdr[P_S2M], hdr[P_S2SH]);
            P[j] = h[j] = zbar[j] = ebar[j] = 0;
        }
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < N_H; ++i) {
#pragma HLS PIPELINE II = 1
                q[i] = rsr(rsr(psi(1, i, REC_V[1][t][i]) * L1[i], Fs) * S1M[i], hdr[P_S1SH] - 16);
            }
            for (int j = 0; j < N_H; ++j) {
                // L0_j = sum_i W1[i][j] q_i = row j of W1T . q (LANES MACs / cycle).
                // F3: LANES products are summed per cycle (adder tree outside the recurrence), and the
                // running sum is kept as two short accumulators of the low / high 32-bit halves of each
                // partial sum (2 x ~37-bit adds instead of one 64-bit add in the 1-cycle recurrence).
                // part = (part >> 32) 2^32 + (part & 0xFFFFFFFF) exactly, so acc mod 2^64 is unchanged.
                uint64_t acc_lo = 0;
                int64_t acc_hi = 0;
                for (int ib = 0; ib < N_H; ib += LANES) {
#pragma HLS PIPELINE II = 1
                    int64_t part = 0;
                    for (int u = 0; u < LANES; ++u) {
#pragma HLS UNROLL
                        part += (int64_t)W1T[j][ib + u] * q[ib + u];
                    }
                    acc_lo += (uint64_t)part & 0xFFFFFFFFu;
                    acc_hi += part >> 32;
                }
                const int64_t acc = (int64_t)(((uint64_t)acc_hi << 32) + acc_lo);
                const int64_t L0 = rsr(acc, 16);
                const int64_t p0 = psi(0, j, REC_V[0][t][j]);
                const int64_t e = rsr(p0 * (GQ[t] - rsr((int64_t)hdr[P_BAS] * h[j], Fs)), Fs);
                P[j] += rsr(rsr(L0 * CQ[t], Fs) * e, Fs);
                h[j] = rsr(p0 * GQ[t], Fs) + rsr((hdr[P_RQS] - rsr(p0 * hdr[P_BAS], Fs)) * h[j], Fs);
                zbar[j] = rsr((int64_t)hdr[P_BQS] * zbar[j], Fs) + (REC_Z1[t][j] ? one_fs : 0);  // = z << Fs
                ebar[j] += zbar[j];
            }
        }
        // input layer: dW0_ji = rsr(post0_j x_i, Fp); column i on lane i % LANES
        const int64_t wb0 = hdr[P_WB0], wb2 = hdr[P_WB2];
        for (int j = 0; j < N_H; ++j) {
            const int64_t post0 = rsr(P[j] * K0M[j], Fs + hdr[P_K0SH] - G - Fp);
            // F3: explicit lanes, lane u = i % LANES (ib is a multiple of LANES), so each lane RNG is a
            // compile-time register and the per-cycle change count is a 16-input sum (was a serial chain)
            for (int ib = 0; ib < N_IN; ib += LANES) {
#pragma HLS PIPELINE II = 1
                uint32_t c = 0;
                for (int u = 0; u < LANES; ++u) {
#pragma HLS UNROLL
                    const int i = ib + u;
                    if (i < N_IN) {
                        const int8_t w = W0[j][i];
                        const int8_t wn = sr_apply(w, W0_anc[j][i], rsr(post0 * REC_X[i], Fp), u, wb0);
                        c += wn != w;
                        W0[j][i] = wn;
                    }
                }
                nch0 += c;
            }
        }
        // readout: dWo_kj = rsr(post2_k ebar_j, Fs + Fp), ebar = rsr(ebar invT, Fs); column j on lane j % LANES
        for (int k = 0; k < N_OUT; ++k) {
            const int64_t post2 = rsr(Lout[k] * hdr[P_K2M], Fs + hdr[P_K2SH] - G - Fp);
            // F3: one synapse per cycle (2,048 cycles); the 16-way unroll cost ~140 DSP48 for a pass that
            // is < 3 % of PE_LEARN. Lane assignment j % LANES (and so every RNG draw) is unchanged.
            for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
                const int64_t eb = rsr(ebar[j] * hdr[P_INVT], Fs);
                const int8_t w = W2T[j][k];
                const int8_t wn = sr_apply(w, W2_anc[k][j], rsr(post2 * eb, Fs + Fp), j % LANES, wb2);
                nch2 += wn != w;
                W2T[j][k] = wn;
            }
        }
    }
    // ---- outputs
    uint32_t o[PE_OUT_WORDS] = {0, 0, 0, 0, nch0, nch2, 0};
    for (int l = 0; l < 2 && ta_on; ++l)
        for (int j = 0; j < N_H; ++j) o[l] += (uint32_t)(j + 1) * (uint32_t)D[l][j];
    for (int j = 0; j < N_H; ++j)
        for (int i = 0; i < N_IN; ++i) o[2] += (uint32_t)(j * N_IN + i + 1) * (uint32_t)(int32_t)W0[j][i];
    for (int k = 0; k < N_OUT; ++k)
        for (int j = 0; j < N_H; ++j) o[3] += (uint32_t)(k * N_H + j + 1) * (uint32_t)(int32_t)W2T[j][k];
    for (int k = 0; k < LANES; ++k) o[6] ^= rng[k];
    for (int w = 0; w < PE_OUT_WORDS; ++w) {
        axis_word a;
        a.data = o[w];
        a.last = (w == PE_OUT_WORDS - 1);
        s_out.write(a);
    }
    ++n_learn;
}
}  // namespace

void plast_engine(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t cmd, uint32_t flags,
                  uint32_t* status, int8_t W0[N_H][N_IN], const int8_t W1T[N_H][N_H], int8_t W2T[N_H][N_OUT],
                  const int64_t REC_V[2][T_MAX][N_H], const bool REC_Z1[T_MAX][N_H], const int32_t REC_X[N_IN],
                  int32_t DTH[2][N_H]) {
#pragma HLS INTERFACE axis port = s_in
#pragma HLS INTERFACE axis port = s_out
#pragma HLS INTERFACE s_axilite port = cmd bundle = CTRL
#pragma HLS INTERFACE s_axilite port = flags bundle = CTRL
#pragma HLS INTERFACE s_axilite port = status bundle = CTRL
#pragma HLS INTERFACE s_axilite port = return bundle = CTRL
#pragma HLS INTERFACE bram port = W0
#pragma HLS INTERFACE bram port = W1T
#pragma HLS INTERFACE bram port = W2T
#pragma HLS INTERFACE bram port = REC_V
#pragma HLS INTERFACE bram port = REC_Z1
#pragma HLS INTERFACE bram port = REC_X
#pragma HLS INTERFACE bram port = DTH
#pragma HLS ARRAY_PARTITION variable = W0_anc cyclic factor = 16 dim = 2
#pragma HLS ARRAY_PARTITION variable = rng complete
    switch (cmd) {
        case PE_LOAD: load(s_in, W0, W2T, DTH); break;
        case PE_TA_RESET: ta_reset(DTH); break;
        case PE_LEARN: learn(s_in, s_out, flags, W0, W1T, W2T, REC_V, REC_Z1, REC_X, DTH); break;
        default: break;
    }
    *status = n_learn;
}
