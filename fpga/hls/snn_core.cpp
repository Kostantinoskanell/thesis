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
//
// F4: every datapath signal has the width of snn_types.h (ap_int<W>; SNN_WIDE = the F3 int32/int64 types,
// SNN_RANGE = range-checking build). Bit-exact restructurings (no output word changes):
//   * the per-decision state initialisation pass (M, A, spike counters; 1,027 cycles) is folded into the first
//     tick (t == 0 reads 0 instead of the stored value);
//   * the output checksums are accumulated where the values are produced: spike totals / sum (j+1) cnt_j as a
//     sum of (j+1) over the spikes in alif_tick (sum_j (j+1) cnt_j = sum over spikes, exact mod 2^32), and the
//     ThreshAdapt offset checksum sum (j+1) D_j inside ta_update (1,031-cycle pass removed);
//   * ta_apply (DTH = rsr(D TH0, FD)) fused into ta_update (one 1,024-cycle pass per STEP + TA less);
//   * REC_V is stored saturated to 24 bits (recv_t in snn_types.h: exact for its two consumers).
// The legacy in-core e-prop engine (CMD_EP_LOAD / CMD_LEARN, snn_core top only) keeps the F3 int64 code.
#include "snn_core.h"

#include <cstdint>

namespace {
using namespace snn;
using namespace snnt;

// ---------------------------------------------------------------- parameters (BRAM / regs)
static int32_t hdr[HDR_WORDS];
static th_t TH0[2][N_H], KA[2][N_H];
static rate_t RSTAR[2][N_H];
static inv_t INV[2][N_H];
static int8_t W0[N_H][N_IN];
static int8_t W1T[N_H][N_H];
static int8_t W2T[N_H][N_OUT];
// ---------------------------------------------------------------- persistent state
static near_t near_prev[N_RAY];
static sdacc_t sd_acc[N_RAY];
static bool sd_valid = false;
static rate_t R[2][N_H];
static dstate_t D[2][N_H];
static dth_t DTH[2][N_H];
static uint32_t n_sat = 0;
// ---------------------------------------------------------------- recordings of the last STEP (engine input)
static recv_t REC_V[2][T_MAX][N_H];                      // M - THR before the reset, per tick (saturated int24)
static bool REC_Z1[T_MAX][N_H];
static xq_t REC_X[N_IN];
// ---------------------------------------------------------------- legacy e-prop engine state (F3 widths)
static int32_t ehdr[EP_HDR_WORDS];
static int32_t LUT[LUT_MAX], VQ[2][N_H], S1M[N_H], K0M[N_H], CQ[T_MAX], GQ[T_MAX];
static int32_t W0_sh[N_H][N_IN], W0_anc[N_H][N_IN];      // int8 + G guard bits
static int32_t W2_sh[N_OUT][N_H], W2_anc[N_OUT][N_H];

// saturate to `bits` (run time, <= WO) and count the saturation events (status register)
template <int WO, class X> inline sw<WO> sat_bits(const X& x, sh_t bits) {
    const sw<WO + 1> hi = shl<WO + 1>(1, (sh_t)(bits - 1)) - 1;
    const sw<WO + 1> lo = -hi - 1;
    if (x > hi) { ++n_sat; return sw<WO>(hi); }
    if (x < lo) { ++n_sat; return sw<WO>(lo); }
    return sw<WO>(x);
}
inline uint32_t u32(int64_t x) { return (uint32_t)(uint64_t)x; }

// ThreshAdapt state back to its initial value; DTH = rsr(0 * TH0, FD) = 0 written directly (was ta_apply)
void ta_reset() {
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            R[l][j] = RSTAR[l][j];
            D[l][j] = 0;
            DTH[l][j] = 0;
        }
}

// ThreshAdapt update (fixed_point.ThreshAdaptInt.update) with the DTH write-back (was ta_apply) and the output
// checksum dchk[l] = sum (j+1) D_j mod 2^32 (was a separate pass in step) fused, one neuron per cycle
void ta_update(const cnt_t cnt[2][N_H], uint32_t dchk[2]) {
    const sh_t Fr = hdr[H_FR], ash = hdr[H_ALPHA_SH], lsh = hdr[H_LAM_SH], esh = hdr[H_ETA_SH], Fd = hdr[H_FD];
    const sh_t zsh = hdr[H_FR] + hdr[H_FI] - hdr[H_FZ], dz = hdr[H_FD] - hdr[H_FZ];
    const zq_t ZMAX = hdr[H_ZMAX];
    const dstate_t DMAX = hdr[H_DMAX];
    dchk[0] = dchk[1] = 0;
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            rate_t r = R[l][j];
            r = r + rsr<22>(shl<22>(cnt[l][j], Fr) - r, ash);                // stays in [0, 2^19]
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

uint32_t read_u32(hls::stream<axis_word>& s) { return (uint32_t)s.read().data; }

#ifndef __SYNTHESIS__
void hdr_domain_check() {
    const int32_t* h = hdr;
    SNN_DOMAIN(h[H_T] >= 1 && h[H_T] <= T_MAX, "T 1..8");
    SNN_DOMAIN(h[H_F0] >= 0 && h[H_F0] <= 8 && h[H_F1] >= 0 && h[H_F1] <= 8 && h[H_F2] >= 0 && h[H_F2] <= 8,
               "F0, F1, F2 0..8");
    SNN_DOMAIN(h[H_MEM_BITS] >= 2 && h[H_MEM_BITS] <= 32, "MEM_BITS 2..32");
    SNN_DOMAIN(h[H_OUT_BITS] >= 2 && h[H_OUT_BITS] <= 40, "OUT_BITS 2..40");
    SNN_DOMAIN(h[H_LEAK_BITS] >= 1 && h[H_LEAK_BITS] <= 16, "LEAK_BITS 1..16");
    SNN_DOMAIN(h[H_BQ] >= 0 && h[H_BQ] < (1 << h[H_LEAK_BITS]) && h[H_RQ] >= 0 && h[H_RQ] < (1 << h[H_LEAK_BITS]),
               "BQ, RQ < 2^LEAK_BITS");
    SNN_DOMAIN(h[H_FA] >= 0 && h[H_FA] <= 12, "FA 0..12");
    SNN_DOMAIN(h[H_EV_UNIT] >= 0 && h[H_NMAX] >= 0 && h[H_NMAX] <= 255 && (int64_t)h[H_EV_UNIT] * h[H_NMAX] <= 255,
               "EV_UNIT * NMAX <= 255");
    SNN_DOMAIN(h[H_SD_K] >= 0 && h[H_SD_K] <= 16, "SD_K 0..16");
    SNN_DOMAIN(h[H_FR] >= 0 && h[H_FR] <= 16, "FR 0..16");
    SNN_DOMAIN(h[H_FD] >= 1 && h[H_FD] <= 24 && h[H_FD] - h[H_FZ] >= 0 && h[H_FD] - h[H_FZ] <= 15, "FD 1..24, FD-FZ 0..15");
    SNN_DOMAIN(h[H_FR] + h[H_FI] - h[H_FZ] >= 1 && h[H_FR] + h[H_FI] - h[H_FZ] <= 40, "FR+FI-FZ 1..40");
    SNN_DOMAIN(h[H_ALPHA_SH] >= 1 && h[H_ALPHA_SH] <= 31 && h[H_ETA_SH] >= 1 && h[H_ETA_SH] <= 31 &&
                   h[H_LAM_SH] >= 1 && h[H_LAM_SH] <= 31, "ALPHA_SH, ETA_SH, LAM_SH 1..31");
    SNN_DOMAIN(h[H_DMAX] >= 0 && (int64_t)h[H_DMAX] <= ((int64_t)1 << (h[H_FD] - 1)), "DMAX <= 2^(FD-1)");
    SNN_DOMAIN(h[H_ZMAX] >= 0 && h[H_ZMAX] < (1 << 15), "ZMAX < 2^15");
}
#endif

void load(hls::stream<axis_word>& s) {
    for (int i = 0; i < HDR_WORDS; ++i) hdr[i] = (int32_t)read_u32(s);
#ifndef __SYNTHESIS__
    hdr_domain_check();
#endif
    // per-neuron constants in stream order TH0, KA, RSTAR, INV (each [2][N_H]); explicit loops instead
    // of an array of pointers (Vitis HLS rejects pointer-to-pointer, HLS 214-134). Same read order.
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
            const int32_t v = (int32_t)read_u32(s);
            SNN_DOMAIN(v >= 0 && v < (1 << 20), "TH0 < 2^20");
            TH0[l][j] = v;
        }
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
            const int32_t v = (int32_t)read_u32(s);
            SNN_DOMAIN(v >= 0 && v < (1 << 20), "KA < 2^20");
            KA[l][j] = v;
        }
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
            const int32_t v = (int32_t)read_u32(s);
            SNN_DOMAIN(v >= 0 && (int64_t)v <= ((int64_t)hdr[H_T] << hdr[H_FR]), "RSTAR <= T 2^FR");
            RSTAR[l][j] = v;
        }
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) {
            const int32_t v = (int32_t)read_u32(s);
            SNN_DOMAIN(v >= 0 && v < (1 << 17), "INV < 2^17");
            INV[l][j] = v;
        }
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
// cur[j] << sh (F3: the shift is applied here instead of a separate in-place pass over I0 / I1).
// F4: at t == 0 the state M, A, cnt is read as 0 (the per-decision reset, formerly a separate pass), and
// chk += j + 1 per spike accumulates the spike-count checksum sum_j (j+1) cnt_j.
template <class CUR>
int alif_tick(int l, int t, const CUR cur[N_H], sh_t sh, mem_t M[N_H], adapt_t A[N_H], cnt_t cnt[N_H],
              idx_t spk[N_H], uint32_t& chk) {
    const sh_t Lb = hdr[H_LEAK_BITS], Fa = hdr[H_FA], mb = hdr[H_MEM_BITS];
    const uw<16> BQ = hdr[H_BQ], RQ = hdr[H_RQ];
    const bool first = (t == 0);
    int n = 0;
    uint32_t ck = 0;
    for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
        mem_t m0 = M[j];
        adapt_t a0 = A[j];
        cnt_t c0 = cnt[j];
        if (first) {
            m0 = 0;
            a0 = 0;
            c0 = 0;
        }
        // rsr(BQ M, Lb) <= |M| (BQ < 2^Lb); cur << sh < 2^31 (I0 < 2^22, I1 <= 2^16, sh <= 8)
        const sw<34> mpre = rsr<33>(BQ * m0, Lb) + shl<32>(cur[j], sh);
        mem_t m = sat_bits<32>(mpre, mb);
        const thr_t thr = TH0[l][j] + DTH[l][j] + rsr<25>(KA[l][j] * a0, Fa);
        const bool z = m > thr;
        const vpre_t v = m - thr;
        REC_V[l][t][j] = clip<24>(v, sw<25>(-8388608), sw<25>(8388607));  // exact, see recv_t
        if (l == 1) REC_Z1[t][j] = z;
        if (z) {
            m = m - thr;
            spk[n++] = j;
            c0 = c0 + 1;
            ck += (uint32_t)(j + 1);
        }
        cnt[j] = c0;
        M[j] = m;
        uw<16> zin = 0;
        if (z) zin = shlu<16>(1, Fa);
        A[j] = rsr<17>(RQ * a0, Lb) + zin;
    }
    chk += ck;
    return n;
}

void step(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, bool adapt) {
    // ---- 1. frame
    const bool new_ep = read_u32(s_in) != 0;
    xq_t xq[N_IN];
#pragma HLS ARRAY_PARTITION variable = xq cyclic factor = 16
    for (int w = 0; w < 11; ++w) {
        uint32_t v = read_u32(s_in);
        for (int b = 0; b < 4; ++b)
            if (4 * w + b < N_DIRECT) xq[4 * w + b] = (v >> (8 * b)) & 0xFF;
    }
    near_t near[N_RAY];
    for (int w = 0; w < 16; ++w) {
        uint32_t v = read_u32(s_in);
        near[2 * w] = v & 0xFFFF;
        near[2 * w + 1] = (v >> 16) & 0xFFFF;
    }
    // ---- sigma-delta encoder
    if (new_ep) sd_valid = false;
    uint8_t ev[2 * N_RAY];
    const sh_t k = hdr[H_SD_K];
    const uw<8> nmax = hdr[H_NMAX];
    for (int r = 0; r < N_RAY; ++r) {
#pragma HLS PIPELINE II = 1
        ev[r] = 0;
        ev[N_RAY + r] = 0;
        if (sd_valid) {
            sw<19> acc = sd_acc[r] + (near[r] - near_prev[r]);  // |sd_acc| < 2^SD_K <= 2^16, |diff| <= 65535
            uw<18> mag;
            if (acc < 0) mag = -acc; else mag = acc;
            uw<18> n = mag >> k;
            if (n > nmax) n = nmax;
            if (n > 0) {
                if (acc > 0) ev[r] = (uint8_t)i64(n); else ev[N_RAY + r] = (uint8_t)i64(n);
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
    i0_t I0[N_H];
    i1_t I1[N_H];
#pragma HLS ARRAY_PARTITION variable = I1 cyclic factor = 16
#pragma HLS BIND_STORAGE variable = I1 type = ram_2p impl = lutram
    // F3: LANES products per cycle are summed into `part` (an adder tree outside the recurrence),
    // then acc += part; integer addition is associative, so the sum is the same as i-sequential.
    for (int j = 0; j < N_H; ++j) {
        i0_t acc = 0;
        for (int ib = 0; ib < N_IN; ib += LANES) {
#pragma HLS PIPELINE II = 1
            mac_t part = 0;
            for (int u = 0; u < LANES; ++u) {
#pragma HLS UNROLL
                const int i = ib + u;
                if (i < N_IN) part += sw<8>(W0[j][i]) * xq[i];
            }
            acc += part;
        }
        I0[j] = acc;  // << H_F0 is applied in alif_tick
    }
    // ---- 3. T ticks (F4: no state-reset pass; alif_tick reads M, A, cnt as 0 at t == 0)
    static mem_t M[2][N_H];
    static adapt_t A[2][N_H];
    cnt_t cnt[2][N_H];
    idx_t spk[N_H];
    mem_t O[N_OUT] = {0, 0, 0, 0};
    sum_t S[N_OUT] = {0, 0, 0, 0};
    uint32_t tot[2] = {0, 0}, chk[2] = {0, 0}, dchk[2] = {0, 0};
    const int T = hdr[H_T];
    const sh_t Lb = hdr[H_LEAK_BITS], mb = hdr[H_MEM_BITS], ob = hdr[H_OUT_BITS];
    const sh_t F0 = hdr[H_F0], F1 = hdr[H_F1], F2 = hdr[H_F2];
    const uw<16> BQ = hdr[H_BQ];
    for (int t = 0; t < T; ++t) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 8 avg = 5
        const int n0 = alif_tick(0, t, I0, F0, M[0], A[0], cnt[0], spk, chk[0]);
        tot[0] += (uint32_t)n0;
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
#pragma HLS UNROLL factor = 16
            I1[j] = 0;
        }
        for (int s = 0; s < n0; ++s) {
#pragma HLS LOOP_TRIPCOUNT min = 0 max = 512 avg = 30
            const idx_t pre = spk[s];
            for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
#pragma HLS UNROLL factor = 16
                I1[j] += W1T[pre][j];
            }
        }
        const int n1 = alif_tick(1, t, I1, F1, M[1], A[1], cnt[1], spk, chk[1]);
        tot[1] += (uint32_t)n1;
        co_t co[N_OUT] = {0, 0, 0, 0};
        for (int s = 0; s < n1; ++s) {
#pragma HLS LOOP_TRIPCOUNT min = 0 max = 512 avg = 16
            for (int o = 0; o < N_OUT; ++o) co[o] += W2T[spk[s]][o];
        }
        for (int o = 0; o < N_OUT; ++o) {
#pragma HLS PIPELINE off
            // F3: not pipelined -- two saturation counters (n_sat) per output made a 1-cycle recurrence
            O[o] = sat_bits<32>(rsr<33>(BQ * O[o], Lb) + shl<32>(co[o], F2), mb);
            S[o] = sat_bits<40>(S[o] + O[o], ob);
        }
    }
    int action = 0;
    for (int o = 1; o < N_OUT; ++o) {
#pragma HLS PIPELINE off
        if (S[o] > S[action]) action = o;
    }
    if (adapt) ta_update(cnt, dchk);

    // ---- 4. output
    uint32_t outw[OUT_WORDS];
    for (int w = 0; w < 16; ++w)
        outw[w] = ev[4 * w] | (ev[4 * w + 1] << 8) | (ev[4 * w + 2] << 16) | ((uint32_t)ev[4 * w + 3] << 24);
    for (int o = 0; o < N_OUT; ++o) {
        const uint64_t s64 = (uint64_t)i64(S[o]);
        outw[16 + 2 * o] = (uint32_t)(s64 & 0xFFFFFFFFu);
        outw[16 + 2 * o + 1] = (uint32_t)((s64 >> 32) & 0xFFFFFFFFu);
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

// ================================================================ legacy e-prop engine (EPropInt, F1/F3 widths)
inline int64_t rsr(int64_t x, int k) { return rsr64(x, k); }
inline int64_t clip64(int64_t x, int64_t lo, int64_t hi) { return x < lo ? lo : (x > hi ? hi : x); }

void ep_load(hls::stream<axis_word>& s) {
    for (int i = 0; i < EP_HDR_WORDS; ++i) ehdr[i] = (int32_t)read_u32(s);
    for (int i = 0; i < ehdr[E_LUTN]; ++i) LUT[i] = (int32_t)read_u32(s);
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) VQ[l][j] = (int32_t)read_u32(s);
    for (int j = 0; j < N_H; ++j) S1M[j] = (int32_t)read_u32(s);
    for (int j = 0; j < N_H; ++j) K0M[j] = (int32_t)read_u32(s);
    for (int t = 0; t < T_MAX; ++t) CQ[t] = (int32_t)read_u32(s);
    for (int t = 0; t < T_MAX; ++t) GQ[t] = (int32_t)read_u32(s);
#ifndef __SYNTHESIS__
    // REC_V is saturated to int24: exact for psi() iff every VQ >= 2047 and LUTN <= 1024 (recv_t)
    SNN_DOMAIN(ehdr[E_LUTN] >= 1 && ehdr[E_LUTN] <= LUT_MAX, "LUTN 1..1024");
    for (int l = 0; l < 2; ++l)
        for (int j = 0; j < N_H; ++j) SNN_DOMAIN(VQ[l][j] >= 2047, "VQ >= 2047");
#endif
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
    w = clip64(w, -wb, wb);
    wsh = (int32_t)w;
    return (int8_t)clip64(rsr(w, G), -ehdr[E_QMAX], ehdr[E_QMAX]);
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
        for (int i = 0; i < N_H; ++i)
            q[i] = rsr(rsr(psi(1, i, i64(REC_V[1][t][i])) * L1[i], Fs) * S1M[i], ehdr[E_S1SH] - 16);
        for (int j = 0; j < N_H; ++j) {
            // L0_j = sum_i W1[i][j] q_i = row j of W1T (pre-major) . q  -- same layout as the forward
            int64_t acc = 0;
            for (int i = 0; i < N_H; ++i) {
#pragma HLS PIPELINE II = 1
                acc += (int64_t)W1T[j][i] * q[i];
            }
            const int64_t L0 = rsr(acc, 16);
            const int64_t p0 = psi(0, j, i64(REC_V[0][t][j]));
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
            const int64_t dw = rsr(post0 * i64(REC_X[i]), Fp);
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
