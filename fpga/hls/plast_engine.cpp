// F2 plasticity engine (see plast_engine.h for the protocol). Time-multiplexed: one neuron per
// cycle for the per-neuron passes (ThreshAdapt, traces), LANES synapses per cycle for the
// synapse passes (transposed W1 product, W0 / readout write-back). Bit-exact with
// src/nmc/fpga/plasticity_engine.py; arithmetic helpers identical to snn_core.cpp
// (rsr = AP_RND round-half-up shift, clip = AP_SAT to an explicit bound).
//
// F4: datapath widths of snn_types.h (ap_int<W>; SNN_WIDE = F3 types; SNN_RANGE = range-checking build).
// Bit-exact restructurings: spike-count pass with the tick loop unrolled over T_MAX (REC_V partitioned by tick,
// II = 1 over 1,024 neurons; was a run-time-T inner loop, ~16k cycles); ThreshAdapt offset checksums
// accumulated inside ta_update (separate pass removed); W0 / W2 weight checksums only with -DSNN_DIAG;
// SR write-back with d = t' - (w << G) computed directly as dW + rsr((((a - w) << G) - dW) ANC, ANCF)
// (the same integer, without the two (.) << G terms); W0_anc read through the BRAM output register.
#include "plast_engine.h"

namespace {
using namespace pe;
using namespace snnt;

// ---------------------------------------------------------------- engine-owned memories
static int32_t hdr[PE_HDR_WORDS];
static th_t TH0[2][N_H];                                      // ThreshAdapt constants
static rate_t RSTAR[2][N_H];
static inv_t INV[2][N_H];
static rate_t R[2][N_H];                                      // ThreshAdapt state (uint20 / int24)
static dstate_t D[2][N_H];
static psi_t LUT[LUT_MAX];
static k18_t VQ[2][N_H], S1M[N_H], K0M[N_H];
static cqs_t CQ[T_MAX];
static cq_t GQ[T_MAX];
static int8_t W0_anc[N_H][N_IN], W2_anc[N_OUT][N_H];          // anchor copies (int8)
static uint32_t rng[LANES];                                   // per-lane xorshift32
static uint32_t n_learn = 0;

inline uint32_t xorshift32(uint32_t x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}
uint32_t rd(hls::stream<axis_word>& s) { return (uint32_t)s.read().data; }
inline uint32_t u32(int64_t x) { return (uint32_t)(uint64_t)x; }

// R = r*, D = 0, DTH = rsr(0 * TH0, FD) = 0 (written directly)
void ta_reset(dth_t DTH[2][N_H]) {
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            R[l][j] = RSTAR[l][j];
            D[l][j] = 0;
            DTH[l][j] = 0;
        }
}

// ThreshAdapt (fixed_point.ThreshAdaptInt.update, deterministic rounding, Fd = 24 by default);
// the DTH write-back and the offset checksum dchk[l] = sum (j+1) D_j are fused into the same pass.
void ta_update(const cnt_t cnt[2][N_H], dth_t DTH[2][N_H], uint32_t dchk[2]) {
    const sh_t Fr = hdr[P_FR], ash = hdr[P_ALPHA_SH], lsh = hdr[P_LAM_SH], esh = hdr[P_ETA_SH], Fd = hdr[P_FD];
    const sh_t zsh = hdr[P_FR] + hdr[P_FI] - hdr[P_FZ], dz = hdr[P_FD] - hdr[P_FZ];
    const zq_t ZMAX = hdr[P_ZMAX];
    const dstate_t DMAX = hdr[P_DMAX];
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            rate_t r = R[l][j];
            r = r + rsr<22>(shl<22>(cnt[l][j], Fr) - r, ash);
            const zq_t zq = clip<16>(rsr<38>((r - RSTAR[l][j]) * INV[l][j], zsh), -ZMAX, ZMAX);
            const dstate_t d0 = D[l][j];
            const sw<34> dn = d0 - rsr<24>(d0, lsh) + rsr<32>(shl<32>(zq, dz), esh);
            const dstate_t d = clip<24>(dn, -DMAX, DMAX);
            R[l][j] = r;
            D[l][j] = d;
            DTH[l][j] = rsr<21>(d * TH0[l][j], Fd);
            dchk[l] += u32(i64(sw<35>(uw<10>(j + 1) * d)));
        }
}

#ifndef __SYNTHESIS__
void hdr_domain_check() {
    const int32_t* h = hdr;
    SNN_DOMAIN(h[P_T] >= 1 && h[P_T] <= T_MAX, "T 1..8");
    SNN_DOMAIN(h[P_FR] >= 0 && h[P_FR] <= 16, "FR 0..16");
    SNN_DOMAIN(h[P_FD] >= 1 && h[P_FD] <= 24 && h[P_FD] - h[P_FZ] >= 0 && h[P_FD] - h[P_FZ] <= 15, "FD 1..24, FD-FZ 0..15");
    SNN_DOMAIN(h[P_FR] + h[P_FI] - h[P_FZ] >= 1 && h[P_FR] + h[P_FI] - h[P_FZ] <= 40, "FR+FI-FZ 1..40");
    SNN_DOMAIN(h[P_ALPHA_SH] >= 1 && h[P_ALPHA_SH] <= 31 && h[P_ETA_SH] >= 1 && h[P_ETA_SH] <= 31 &&
                   h[P_LAM_SH] >= 1 && h[P_LAM_SH] <= 31, "ALPHA_SH, ETA_SH, LAM_SH 1..31");
    SNN_DOMAIN(h[P_DMAX] >= 0 && (int64_t)h[P_DMAX] <= ((int64_t)1 << (h[P_FD] - 1)), "DMAX <= 2^(FD-1)");
    SNN_DOMAIN(h[P_ZMAX] >= 0 && h[P_ZMAX] < (1 << 15), "ZMAX < 2^15");
    SNN_DOMAIN(h[P_FS] >= 12 && h[P_FS] <= 16, "FS 12..16");
    SNN_DOMAIN(h[P_G] >= 1 && h[P_G] <= 16, "G 1..16");
    SNN_DOMAIN(h[P_FP] >= 16 && h[P_FP] <= 31, "FP 16..31");
    SNN_DOMAIN(h[P_ANCF] >= 1 && h[P_ANCF] <= 31, "ANCF 1..31");
    SNN_DOMAIN(h[P_ANC] >= 0 && h[P_ANC] < (1 << 17) && (int64_t)h[P_ANC] <= ((int64_t)1 << h[P_ANCF]),
               "ANC <= 2^ANCF, < 2^17");
    SNN_DOMAIN(h[P_LUTN] >= 1 && h[P_LUTN] <= LUT_MAX, "LUTN 1..1024");
    SNN_DOMAIN(h[P_S1SH] - 16 >= 1 && h[P_S1SH] - 16 <= 31, "S1SH-16 1..31");
    SNN_DOMAIN(h[P_S2SH] >= 1 && h[P_S2SH] <= 40, "S2SH 1..40");
    SNN_DOMAIN(h[P_S2M] >= 0 && h[P_S2M] < (1 << 18) && h[P_K2M] >= 0 && h[P_K2M] < (1 << 18), "S2M, K2M < 2^18");
    SNN_DOMAIN(h[P_BAS] >= 0 && h[P_BAS] < (1 << 18), "BAS < 2^18");
    SNN_DOMAIN(h[P_RQS] >= 0 && h[P_RQS] < (1 << 16), "RQS < 2^16");
    SNN_DOMAIN(h[P_BQS] >= 0 && h[P_BQS] < (1 << h[P_FS]), "BQS < 2^FS");
    SNN_DOMAIN(h[P_INVT] >= 0 && h[P_INVT] < (1 << h[P_FS]), "INVT < 2^FS");
    const int s0 = h[P_FS] + h[P_K0SH] - h[P_G] - h[P_FP], s2 = h[P_FS] + h[P_K2SH] - h[P_G] - h[P_FP];
    SNN_DOMAIN(s0 >= -8 && s0 <= 31 && s2 >= -8 && s2 <= 31, "FS+K0SH-G-FP, FS+K2SH-G-FP -8..31");
    SNN_DOMAIN(h[P_WB0] >= 0 && h[P_WB0] <= 511 && h[P_WB2] >= 0 && h[P_WB2] <= 511, "WB0, WB2 0..511");
    SNN_DOMAIN(h[P_QMAX] >= 0 && h[P_QMAX] <= 127, "QMAX 0..127");
}
#endif

void load(hls::stream<axis_word>& s, int8_t W0[N_H][N_IN], int8_t W2T[N_H][N_OUT], dth_t DTH[2][N_H]) {
    for (int i = 0; i < PE_HDR_WORDS; ++i) hdr[i] = (int32_t)rd(s);
#ifndef __SYNTHESIS__
    hdr_domain_check();
#endif
    // TH0, RSTAR, INV in stream order; explicit loops (Vitis HLS rejects pointer-to-pointer, HLS 214-134)
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
            const int32_t v = (int32_t)rd(s);
            SNN_DOMAIN(v >= 0 && v < (1 << 20), "TH0 < 2^20");
            TH0[l][j] = v;
        }
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
            const int32_t v = (int32_t)rd(s);
            SNN_DOMAIN(v >= 0 && (int64_t)v <= ((int64_t)hdr[P_T] << hdr[P_FR]), "RSTAR <= T 2^FR");
            RSTAR[l][j] = v;
        }
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
            const int32_t v = (int32_t)rd(s);
            SNN_DOMAIN(v >= 0 && v < (1 << 17), "INV < 2^17");
            INV[l][j] = v;
        }
    for (int i = 0; i < hdr[P_LUTN]; ++i) {
        const int32_t v = (int32_t)rd(s);
        SNN_DOMAIN(v >= 0 && v < (1 << 17), "LUT < 2^17");
        LUT[i] = v;
    }
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
            const int32_t v = (int32_t)rd(s);
            // REC_V is saturated to int24: exact for psi() iff every VQ >= 2047 (snn_types.h recv_t)
            SNN_DOMAIN(v >= 2047 && v < (1 << 18), "VQ 2047..2^18-1");
            VQ[l][j] = v;
        }
    for (int j = 0; j < N_H; ++j) {
        const int32_t v = (int32_t)rd(s);
        SNN_DOMAIN(v >= 0 && v < (1 << 18), "S1M < 2^18");
        S1M[j] = v;
    }
    for (int j = 0; j < N_H; ++j) {
        const int32_t v = (int32_t)rd(s);
        SNN_DOMAIN(v >= 0 && v < (1 << 18), "K0M < 2^18");
        K0M[j] = v;
    }
    for (int t = 0; t < T_MAX; ++t) {
        const int32_t v = (int32_t)rd(s);
        SNN_DOMAIN(v > -(1 << 19) && v < (1 << 19), "|CQ| < 2^19");
        CQ[t] = v;
    }
    for (int t = 0; t < T_MAX; ++t) {
        const int32_t v = (int32_t)rd(s);
        SNN_DOMAIN(v >= 0 && v < (1 << 20), "GQ < 2^20");
        GQ[t] = v;
    }
    for (int k = 0; k < LANES; ++k) rng[k] = rd(s);
    for (int j = 0; j < N_H; ++j)
        for (int i = 0; i < N_IN; ++i) W0_anc[j][i] = W0[j][i];
    for (int k = 0; k < N_OUT; ++k)
        for (int j = 0; j < N_H; ++j) W2_anc[k][j] = W2T[j][k];
    n_learn = 0;
    ta_reset(DTH);
}

// psi(v) = LUT[min(|v| VQ >> 24, LUTN - 1)]; |v| <= 2^23 (REC_V int24), VQ < 2^18 -> index < 2^17
inline psi_t psi(int l, int j, const recv_t& v, const uw<10>& lutn1) {
    uw<24> a;
    if (v < 0) a = -v; else a = v;
    const uw<18> idx = (a * VQ[l][j]) >> 24;
    lidx_t ix = lutn1;
    if (idx < lutn1) ix = idx;
    return LUT[ix];
}

// shadow-free SR write-back of one synapse: anchor in the sub-LSB domain, dither from `lane`.
// F2: t = (w << G) + dW; t' = t + rsr(((a << G) - t) ANC, ANCF); w' = w + ((t' - (w << G) + u) >> G).
// F4: d = t' - (w << G) = dW + rsr((((a - w) << G) - dW) ANC, ANCF) -- the same integer. Widths for a DWW-bit
// dW: |(a - w) << G| < 2^24 (G <= 16), so the anchor product is (DM x 17) bits, DM = max(DWW, 25) + 1, and
// |rsr(diff ANC, ANCF)| <= |diff| + 1 because ANC <= 2^ANCF.
template <int DWW, class DW>
inline int8_t sr_apply(int8_t w, int8_t anc, const DW& dw, int lane, sh_t G, sh_t ush, sh_t ancf, const anc_t& ANC,
                       const wbound_t& wb, const wbound_t& qmax) {
    constexpr int DM = (DWW > 25 ? DWW : 25) + 1;
    const sw<DM> diff = shl<25>(sw<9>(anc) - sw<9>(w), G) - dw;
    const sw<DM + 1> ra = rsr<DM + 1>(diff * ANC, ancf);
    const sw<DM + 2> d = dw + ra;
    rng[lane] = xorshift32(rng[lane]);
    const uw<16> u = uw<32>(rng[lane]) >> ush;  // top G bits, ush = 32 - G
    const sw<DM + 2> sum = (d + u) >> G;
    const sw<DM + 3> wn = sw<8>(w) + sum;
    const sw<10> c1 = clip<10>(wn, -wb, wb);
    return (int8_t)i64(clip<8>(c1, -qmax, qmax));
}

void learn(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t flags, int8_t W0[N_H][N_IN],
           const int8_t W1T[N_H][N_H], int8_t W2T[N_H][N_OUT], const recv_t REC_V[2][T_MAX][N_H],
           const bool REC_Z1[T_MAX][N_H], const xq_t REC_X[N_IN], dth_t DTH[2][N_H]) {
    const bool ta_on = flags & 1u, ep_on = (flags >> 1) & 1u;
    const int T = hdr[P_T];
    lout_t Lout[N_OUT];
    for (int k = 0; k < N_OUT; ++k) Lout[k] = (int32_t)rd(s_in);

    // ---- 1. spike counts from the recorded membrane distances (z = M > THR <=> v > 0)
    // F4: all T_MAX ticks of one neuron per cycle (REC_V is partitioned by tick), ticks t >= T masked
    cnt_t cnt[2][N_H];
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            cnt_t c = 0;
            for (int t = 0; t < T_MAX; ++t) {
#pragma HLS UNROLL
                if (t < T && REC_V[l][t][j] > 0) c = c + 1;
            }
            cnt[l][j] = c;
        }
    // ---- 2. ThreshAdapt
    uint32_t dchk[2] = {0, 0};
    if (ta_on) ta_update(cnt, DTH, dchk);

    // ---- 3. e-prop (fixed_point.EPropInt.signals, then the SR write-back)
    uint32_t nch0 = 0, nch2 = 0;
    if (ep_on) {
        const sh_t Fs = hdr[P_FS], G = hdr[P_G], Fp = hdr[P_FP], ancf = hdr[P_ANCF], s2sh = hdr[P_S2SH];
        const sh_t s1sh = hdr[P_S1SH] - 16, ush = 32 - hdr[P_G], fsfp = hdr[P_FS] + hdr[P_FP];
        const ssh_t sh0 = hdr[P_FS] + hdr[P_K0SH] - hdr[P_G] - hdr[P_FP];
        const ssh_t sh2 = hdr[P_FS] + hdr[P_K2SH] - hdr[P_G] - hdr[P_FP];
        const uw<18> S2M = hdr[P_S2M], K2M = hdr[P_K2M], BAS = hdr[P_BAS];
        const uw<16> RQS = hdr[P_RQS], BQS = hdr[P_BQS], INVT = hdr[P_INVT];
        const anc_t ANC = hdr[P_ANC];
        const wbound_t wb0 = hdr[P_WB0], wb2 = hdr[P_WB2], qmax = hdr[P_QMAX];
        const uw<10> lutn1 = hdr[P_LUTN] - 1;
        const uw<20> one_fs = shlu<20>(1, Fs);  // z << Fs == (z ? 1 << Fs : 0) for z in {0, 1}
        static l1_t L1[N_H];
        static p_t P[N_H];
        static trace_t h[N_H];
        static zbar_t zbar[N_H];
        static ebar_t ebar[N_H];
        static q_t q[N_H];
        // F3: q is read LANES-wide by the W1T.q backprop; as distributed RAM (F4: 512 x 25 bit)
#pragma HLS BIND_STORAGE variable = q type = ram_2p impl = lutram
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            sw<42> acc = 0;  // 4 x int8 x int32: |acc| <= 2^40
            for (int k = 0; k < N_OUT; ++k) acc += sw<8>(W2T[j][k]) * Lout[k];
            L1[j] = rsr<61>(acc * S2M, s2sh);
            P[j] = 0;
            h[j] = 0;
            zbar[j] = 0;
            ebar[j] = 0;
        }
        for (int t = 0; t < T; ++t) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 8 avg = 5
            for (int i = 0; i < N_H; ++i) {
#pragma HLS PIPELINE II = 1
                const sw<29> a1 = rsr<29>(psi(1, i, REC_V[1][t][i], lutn1) * L1[i], Fs);  // < 2^40 >> 12
                q[i] = rsr<47>(a1 * S1M[i], s1sh);
            }
            for (int j = 0; j < N_H; ++j) {
                // L0_j = sum_i W1[i][j] q_i = row j of W1T . q (LANES MACs / cycle), LANES products summed per
                // cycle (adder tree outside the recurrence). F4: |acc| <= 2^40 fits int42, so the F3 lo / hi
                // split of the int64 accumulator is no longer needed.
                bacc_t acc = 0;
                for (int ib = 0; ib < N_H; ib += LANES) {
#pragma HLS PIPELINE II = 1
                    sw<36> part = 0;
                    for (int u = 0; u < LANES; ++u) {
#pragma HLS UNROLL
                        part += sw<8>(W1T[j][ib + u]) * q[ib + u];
                    }
                    acc += part;
                }
                const l0_t L0 = rsr<26>(acc, 16);
                const psi_t p0 = psi(0, j, REC_V[0][t][j], lutn1);
                const sw<39> bh = rsr<39>(BAS * h[j], Fs);
                const trace_t e = rsr<46>(p0 * (GQ[t] - bh), Fs);
                const l0c_t l0c = rsr<34>(L0 * CQ[t], Fs);
                P[j] += rsr<44>(l0c * e, Fs);
                const sw<24> pb = rsr<24>(p0 * BAS, Fs);
                h[j] = rsr<26>(p0 * GQ[t], Fs) + rsr<46>((RQS - pb) * h[j], Fs);
                zbar_t zb = rsr<21>(BQS * zbar[j], Fs);
                if (REC_Z1[t][j]) zb = zb + one_fs;
                zbar[j] = zb;
                ebar[j] = ebar[j] + zb;
            }
        }
        // input layer: dW0_ji = rsr(post0_j x_i, Fp); column i on lane i % LANES
        for (int j = 0; j < N_H; ++j) {
            const post0_t post0 = rsr_s<51>(P[j] * K0M[j], sh0);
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
                        const dw0_t dw = rsr<25>(post0 * REC_X[i], Fp);
                        const int8_t wn = sr_apply<25>(w, W0_anc[j][i], dw, u, G, ush, ancf, ANC, wb0, qmax);
                        c += wn != w;
                        W0[j][i] = wn;
                    }
                }
                nch0 += c;
            }
        }
        // readout: dWo_kj = rsr(post2_k ebar_j, Fs + Fp), ebar = rsr(ebar invT, Fs); column j on lane j % LANES
        for (int k = 0; k < N_OUT; ++k) {
            const post2_t post2 = rsr_s<59>(Lout[k] * K2M, sh2);
            // F3: one synapse per cycle (2,048 cycles); lane assignment j % LANES (every RNG draw) unchanged
            for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
                const ebar_t eb = rsr<23>(ebar[j] * INVT, Fs);  // <= ebar (INVT < 2^Fs)
                const int8_t w = W2T[j][k];
                const dw2_t dw = rsr<37>(post2 * eb, fsfp);
                const int8_t wn = sr_apply<32>(w, W2_anc[k][j], dw, j % LANES, G, ush, ancf, ANC, wb2, qmax);
                nch2 += wn != w;
                W2T[j][k] = wn;
            }
        }
    }
    // ---- outputs (dchk_L0, dchk_L1 from ta_update; chk_W0 / chk_W2 only in the SNN_DIAG build)
    uint32_t o[PE_OUT_WORDS] = {dchk[0], dchk[1], 0, 0, nch0, nch2, 0};
#ifdef SNN_DIAG
    for (int j = 0; j < N_H; ++j)
        for (int i = 0; i < N_IN; ++i) o[2] += (uint32_t)(j * N_IN + i + 1) * (uint32_t)(int32_t)W0[j][i];
    for (int k = 0; k < N_OUT; ++k)
        for (int j = 0; j < N_H; ++j) o[3] += (uint32_t)(k * N_H + j + 1) * (uint32_t)(int32_t)W2T[j][k];
#endif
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
                  const recv_t REC_V[2][T_MAX][N_H], const bool REC_Z1[T_MAX][N_H], const xq_t REC_X[N_IN],
                  dth_t DTH[2][N_H]) {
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
    // F4: anchor read through the BRAM output register (latency 2): the F3 K26 critical path started here
#pragma HLS BIND_STORAGE variable = W0_anc type = ram_2p impl = bram latency = 2
#pragma HLS ARRAY_PARTITION variable = rng complete
    switch (cmd) {
        case PE_LOAD: load(s_in, W0, W2T, DTH); break;
        case PE_TA_RESET: ta_reset(DTH); break;
        case PE_LEARN: learn(s_in, s_out, flags, W0, W1T, W2T, REC_V, REC_Z1, REC_X, DTH); break;
        default: break;
    }
    *status = n_learn;
}
