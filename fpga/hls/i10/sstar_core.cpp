// I10 -- the T1 spiking terrain walker S_star (`p_dsnn+scan64+nc`) as an HLS IP, bit-exact with the integer model
// src/nmc/fpga/dsnn_int.py (DSNNInt.step_np; frame packing and extra output words: src/nmc/fpga/i10_int.py).
//
// Numerics per STEP (no carried state; every state is reset at the step start; T = 2 ticks):
//   IE = WE . X[48:] + BE                          (64, held over the ticks)
//   IP = rsr(WP . X[:48] * RP, 20) + B0            (256, held)
//   per tick:  enc:  C = sat32(rsr(C DCe, 15) + IE); V = sat32((S ? 0 : rsr(V DVe, 15)) + C); S = V >= THe
//              h_k:  I = (sum over presynaptic spikes of W_k[i][j]) << 8 + (IP | B_k); same LIF with DC_k, DV_k, TH_k
//              out:  U = sat32(rsr(U DO, 15) + (sum over h2 spikes of WO[i][a]) << 8 + BO)
//   ACT = rsr(U MD, 24)  (Q.12)
// Output frame (25 words): ACT[12], spike counts over the T ticks (enc, h0, h1, h2), Fletcher checksums of the
// last-tick C, V of enc, h0, h1, h2 and of U.
//
// Synaptic-layer variants (compile-time I10_MODE), PLAN D1 / D2 / D2b:
//   0  CLK  clock-driven: every weight row is read every tick, the lane adds `spike ? w : 0` (no skipping)
//   1  EVT  event-driven skip: spike lists; only the rows of spiking presynaptic neurons are read (F5 scheme)
//   2  CG   D1's schedule, but the weight read and the accumulator update are predicated on the spike bit
// The input stage, the LIF loops and the readout are the same code in all three.
#include <cstdint>

#include "i10_common.h"

#ifndef I10_MODE
#define I10_MODE 0
#endif

namespace {
using namespace i10;
constexpr uint32_t MAGIC = 0x49313053u;  // 'I10S'
constexpr int OUT_WORDS = N_ACT + 4 + 9;
typedef ap_int<17> acc_t;   // sum of <= 256 int8 weights: |.| <= 32,512
typedef ap_int<34> base_t;  // IP or bias: |rsr(accP RP, 20)| < 2^31 (RP < 2^23) plus int32 bias
typedef ap_int<17> lk_t;    // Q.15 leak multiplier 0..2^16 - 1, signed operand for the multiplier
typedef ap_int<25> md_t;    // MD < 2^24
typedef ap_int<24> rp_t;    // RP < 2^23

// ---------------------------------------------------------------- parameters
static word_t WE[WE_WORDS], WP[WP_WORDS], W0[W0_WORDS], W1[WH_WORDS], W2[WH_WORDS], WO[WO_WORDS];
static i32_t BE[N_ENC], THe[N_ENC];
static lk_t DCe[N_ENC], DVe[N_ENC];
static rp_t RP[N_H];
static i32_t B0[N_H], B1[N_H], B2[N_H], TH0[N_H], TH1[N_H], TH2[N_H];
static lk_t DC0[N_H], DC1[N_H], DC2[N_H], DV0[N_H], DV1[N_H], DV2[N_H];
static i32_t BO[N_ACT];
static lk_t DO[N_ACT];
static md_t MD[N_ACT];

void load(wstream& s) {
    uint32_t hdr[HDR_WORDS];
    for (int i = 0; i < HDR_WORDS; ++i) hdr[i] = (uint32_t)s.read();
#ifndef __SYNTHESIS__
    // the numerics constants are compile-time here; the header must match (dsnn_int defaults)
    if (hdr[0] != MAGIC || hdr[2] != 2 || hdr[3] != 8 || hdr[4] != 12 || hdr[5] != 20 || hdr[6] != 12 ||
        hdr[7] != 24 || hdr[8] != 15) {
        std::fprintf(stderr, "sstar_core: header mismatch\n");
        std::abort();
    }
#endif
    load_i32<N_ENC>(s, BE);
    load_i32<N_ENC>(s, DCe);
    load_i32<N_ENC>(s, DVe);
    load_i32<N_ENC>(s, THe);
    load_i32<N_H>(s, RP);
    load_i32<N_H>(s, B0);
    load_i32<N_H>(s, DC0);
    load_i32<N_H>(s, DV0);
    load_i32<N_H>(s, TH0);
    load_i32<N_H>(s, B1);
    load_i32<N_H>(s, DC1);
    load_i32<N_H>(s, DV1);
    load_i32<N_H>(s, TH1);
    load_i32<N_H>(s, B2);
    load_i32<N_H>(s, DC2);
    load_i32<N_H>(s, DV2);
    load_i32<N_H>(s, TH2);
    load_i32<N_ACT>(s, BO);
    load_i32<N_ACT>(s, DO);
    load_i32<N_ACT>(s, MD);
    load_words<WE_WORDS>(s, WE);
    load_words<WP_WORDS>(s, WP);
    load_words<W0_WORDS>(s, W0);
    load_words<WH_WORDS>(s, W1);
    load_words<WH_WORDS>(s, W2);
    load_words<WO_WORDS>(s, WO);
}

// ---------------------------------------------------------------- synaptic accumulation
// acc[j] = sum over presynaptic spikes i of W[i][j]; NW words per row, NIN presynaptic neurons.
template <int NIN, int NW>
void syn_acc(const word_t* W, const ap_uint<1> spk[NIN], const ap_uint<9> list[NIN], int n_ev, acc_t acc[NW * LANES]) {
    for (int w = 0; w < NW; ++w) {
#pragma HLS PIPELINE II = 1
        for (int l = 0; l < LANES; ++l) acc[LANES * w + l] = 0;
    }
#if I10_MODE == 1
    (void)spk;
    for (int e = 0; e < n_ev; ++e) {
#pragma HLS LOOP_TRIPCOUNT min = 0 max = 256 avg = 20
        for (int w = 0; w < NW; ++w) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = acc inter false
            const word_t wd = W[(int)list[e] * NW + w];
            for (int l = 0; l < LANES; ++l) {
#pragma HLS UNROLL
                acc[LANES * w + l] = acc[LANES * w + l] + byte_of(wd, l);
            }
        }
    }
#else
    (void)list;
    (void)n_ev;
    for (int i = 0; i < NIN; ++i)
        for (int w = 0; w < NW; ++w) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = acc inter false
            const bool s = spk[i] != 0;
#if I10_MODE == 0
            const word_t wd = W[i * NW + w];
            for (int l = 0; l < LANES; ++l) {
#pragma HLS UNROLL
                acc[LANES * w + l] = acc[LANES * w + l] + (s ? byte_of(wd, l) : ap_int<8>(0));
            }
#else
            if (s) {
                const word_t wd = W[i * NW + w];
                for (int l = 0; l < LANES; ++l) {
#pragma HLS UNROLL
                    acc[LANES * w + l] = acc[LANES * w + l] + byte_of(wd, l);
                }
            }
#endif
        }
#endif
}

// readout accumulation (12 outputs, 3 words per row; accumulators in registers)
void out_acc(const ap_uint<1> spk[N_H], const ap_uint<9> list[N_H], int n_ev, acc_t acc[N_ACT]) {
    for (int a = 0; a < N_ACT; ++a) acc[a] = 0;
#if I10_MODE == 1
    (void)spk;
    for (int e = 0; e < n_ev; ++e) {
#pragma HLS LOOP_TRIPCOUNT min = 0 max = 256 avg = 24
        for (int w = 0; w < NW_O; ++w) {
#pragma HLS PIPELINE II = 1
            const word_t wd = WO[(int)list[e] * NW_O + w];
            for (int l = 0; l < LANES; ++l) {
#pragma HLS UNROLL
                acc[LANES * w + l] = acc[LANES * w + l] + byte_of(wd, l);
            }
        }
    }
#else
    (void)list;
    (void)n_ev;
    for (int i = 0; i < N_H; ++i)
        for (int w = 0; w < NW_O; ++w) {
#pragma HLS PIPELINE II = 1
            const bool s = spk[i] != 0;
#if I10_MODE == 0
            const word_t wd = WO[i * NW_O + w];
            for (int l = 0; l < LANES; ++l) {
#pragma HLS UNROLL
                acc[LANES * w + l] = acc[LANES * w + l] + (s ? byte_of(wd, l) : ap_int<8>(0));
            }
#else
            if (s) {
                const word_t wd = WO[i * NW_O + w];
                for (int l = 0; l < LANES; ++l) {
#pragma HLS UNROLL
                    acc[LANES * w + l] = acc[LANES * w + l] + byte_of(wd, l);
                }
            }
#endif
        }
#endif
}

// ---------------------------------------------------------------- LIF tick (one neuron per cycle)
// I = (acc << 8) + base (enc: acc = 0, base = IE). Returns #spikes; writes spike bits and (EVT) the spike list.
template <int N, bool USE_ACC>
int lif_tick(bool zero, bool last, const acc_t acc[N], const base_t base[N], const lk_t DC[N], const lk_t DV[N],
             const i32_t TH[N], i32_t C[N], i32_t V[N], ap_uint<1> S[N], ap_uint<9> list[N], uint32_t& chk_c,
             uint32_t& chk_v) {
    int n = 0;
    Fl fc = {0, 0}, fv = {0, 0};
    for (int j = 0; j < N; ++j) {
#pragma HLS PIPELINE II = 1
        i32_t c0 = C[j], v0 = V[j];
        bool s0 = S[j] != 0;
        if (zero) {
            c0 = 0;
            v0 = 0;
            s0 = false;
        }
        base_t I = base[j];
        if (USE_ACC) I += ap_int<34>(acc[j]) << 8;
        const ap_int<49> pc = c0 * DC[j];
        const ap_int<35> cs = rsrk<15>(pc) + I;
        const i32_t c = sat32(cs);
        ap_int<34> vl = 0;
        if (!s0) vl = rsrk<15>(ap_int<49>(v0 * DV[j]));
        const ap_int<35> vs = vl + c;
        const i32_t v = sat32(vs);
        const bool s = v >= TH[j];
        C[j] = c;
        V[j] = v;
        S[j] = s;
#if I10_MODE == 1
        if (s) list[n] = j;  // spike list only in the event-driven variant
#endif
        n += s ? 1 : 0;
        if (last) {
            fl_add(fc, (uint32_t)c.to_int());
            fl_add(fv, (uint32_t)v.to_int());
        }
    }
    chk_c = fl_val(fc);
    chk_v = fl_val(fv);
    return n;
}

void step(wstream& s_in, wstream& s_out) {
    xq_t X[N_IN];
    read_input(s_in, X);
    acce_t accE[N_ENC];
    accp_t accP[N_H];
#pragma HLS ARRAY_PARTITION variable = accE cyclic factor = 4
#pragma HLS ARRAY_PARTITION variable = accP cyclic factor = 4
    input_stage(X, WE, WP, accE, accP);
    base_t IE[N_ENC], IP[N_H];
    for (int j = 0; j < N_ENC; ++j) {
#pragma HLS PIPELINE II = 1
        IE[j] = accE[j] + BE[j];
    }
    for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
        const ap_int<53> p = accP[j] * RP[j];
        IP[j] = rsrk<20>(p) + B0[j];
    }
    base_t BB1[N_H], BB2[N_H];
    for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
        BB1[j] = B1[j];
        BB2[j] = B2[j];
    }
    i32_t Ce[N_ENC], Ve[N_ENC], C0[N_H], V0[N_H], C1[N_H], V1[N_H], C2[N_H], V2[N_H];
    ap_uint<1> Se[N_ENC], S0[N_H], S1[N_H], S2[N_H];
    ap_uint<9> le[N_ENC], l0[N_H], l1[N_H], l2[N_H];
    acc_t acc[N_H];
#pragma HLS ARRAY_PARTITION variable = acc cyclic factor = 4
    acc_t acco[N_ACT];
#pragma HLS ARRAY_PARTITION variable = acco complete
    i32_t U[N_ACT];
#pragma HLS ARRAY_PARTITION variable = U complete
    acc_t zacc[N_ENC];  // unused (USE_ACC = false): the encoder input is IE only
    uint32_t cnt[4] = {0, 0, 0, 0};
    uint32_t chk[9];
    for (int t = 0; t < 2; ++t) {
        const bool zero = t == 0, last = t == 1;
        int ne = lif_tick<N_ENC, false>(zero, last, zacc, IE, DCe, DVe, THe, Ce, Ve, Se, le, chk[0], chk[1]);
        cnt[0] += ne;
        syn_acc<N_ENC, NW_H>(W0, Se, le, ne, acc);
        int n0 = lif_tick<N_H, true>(zero, last, acc, IP, DC0, DV0, TH0, C0, V0, S0, l0, chk[2], chk[3]);
        cnt[1] += n0;
        syn_acc<N_H, NW_H>(W1, S0, l0, n0, acc);
        int n1 = lif_tick<N_H, true>(zero, last, acc, BB1, DC1, DV1, TH1, C1, V1, S1, l1, chk[4], chk[5]);
        cnt[2] += n1;
        syn_acc<N_H, NW_H>(W2, S1, l1, n1, acc);
        int n2 = lif_tick<N_H, true>(zero, last, acc, BB2, DC2, DV2, TH2, C2, V2, S2, l2, chk[6], chk[7]);
        cnt[3] += n2;
        out_acc(S2, l2, n2, acco);
        for (int a = 0; a < N_ACT; ++a) {
#pragma HLS PIPELINE II = 1
            const i32_t u0 = zero ? i32_t(0) : U[a];
            const ap_int<35> us = rsrk<15>(ap_int<49>(u0 * DO[a])) + (ap_int<34>(acco[a]) << 8) + BO[a];
            U[a] = sat32(us);
        }
    }
    Fl fu = {0, 0};
    for (int a = 0; a < N_ACT; ++a) fl_add(fu, (uint32_t)U[a].to_int());
    chk[8] = fl_val(fu);
    for (int a = 0; a < N_ACT; ++a) {
#pragma HLS PIPELINE II = 1
        const ap_int<57> p = U[a] * MD[a];
        const ap_int<34> act = rsrk<24>(p);
        s_out.write((word_t)(uint32_t)(int32_t)act.to_int64());
    }
    for (int k = 0; k < 4; ++k) s_out.write((word_t)cnt[k]);
    for (int k = 0; k < 9; ++k) s_out.write((word_t)chk[k]);
}
}  // namespace

void sstar_core(i10::wstream& s_in, i10::wstream& s_out, ap_uint<1> cmd) {
#pragma HLS INTERFACE axis port = s_in
#pragma HLS INTERFACE axis port = s_out
#pragma HLS INTERFACE ap_none port = cmd
#pragma HLS INTERFACE ap_ctrl_hs port = return
#pragma HLS BIND_STORAGE variable = WE type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = WP type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = W0 type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = W1 type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = W2 type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = WO type = ram_1p impl = bram
    if (cmd == CMD_LOAD)
        load(s_in);
    else
        step(s_in, s_out);
}
