// P5-FPGA-int4: Event-driven 4-bit Prodromakis memristor-aware S_star HLS IP (`sstar_int4_core`).
// Bit-exact with scripts/p5_fpga_int4.py (symmetric int4 {-7..+7} weights, 8 lanes/word, event-driven skip).
#include <cstdint>

#include "p5_int4_common.h"

namespace {
using namespace p5i4;
constexpr uint32_t MAGIC = 0x50354934u;  // 'P5I4'
constexpr int OUT_WORDS = N_ACT + 4 + 9;
typedef ap_int<13> acc_t;   // sum of <= 256 int4 weights: |.| <= 256 * 7 = 1,792 < 2^11
typedef ap_int<34> base_t;
typedef ap_int<17> lk_t;
typedef ap_int<25> md_t;
typedef ap_int<24> rp_t;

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
    if (hdr[0] != MAGIC || hdr[2] != 2 || hdr[3] != 8 || hdr[4] != 12 || hdr[5] != 20 || hdr[6] != 12 ||
        hdr[7] != 24 || hdr[8] != 15) {
        std::fprintf(stderr, "sstar_int4_core: header mismatch\n");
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

// Event-driven 8-lane int4 synaptic accumulation (only spiking presynaptic rows are read!)
template <int NIN, int NW>
void syn_acc(const word_t* W, const ap_uint<9> list[NIN], int n_ev, acc_t acc[NW * LANES]) {
    for (int w = 0; w < NW; ++w) {
#pragma HLS PIPELINE II = 1
        for (int l = 0; l < LANES; ++l) acc[LANES * w + l] = 0;
    }
    for (int e = 0; e < n_ev; ++e) {
#pragma HLS LOOP_TRIPCOUNT min = 0 max = 256 avg = 20
        for (int w = 0; w < NW; ++w) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = acc inter false
            const word_t wd = W[(int)list[e] * NW + w];
            for (int l = 0; l < LANES; ++l) {
#pragma HLS UNROLL
                acc[LANES * w + l] = acc[LANES * w + l] + nib_of(wd, l);
            }
        }
    }
}

void out_acc(const ap_uint<9> list[N_H], int n_ev, acc_t acc[N_ACT]) {
    for (int a = 0; a < N_ACT; ++a) acc[a] = 0;
    for (int e = 0; e < n_ev; ++e) {
#pragma HLS LOOP_TRIPCOUNT min = 0 max = 256 avg = 24
        for (int w = 0; w < NW_O; ++w) {
#pragma HLS PIPELINE II = 1
            const word_t wd = WO[(int)list[e] * NW_O + w];
            for (int l = 0; l < LANES; ++l) {
#pragma HLS UNROLL
                const int idx = LANES * w + l;
                if (idx < N_ACT) acc[idx] = acc[idx] + nib_of(wd, l);
            }
        }
    }
}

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
        if (s) list[n] = j;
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
#pragma HLS ARRAY_PARTITION variable = accE cyclic factor = 8
#pragma HLS ARRAY_PARTITION variable = accP cyclic factor = 8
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
#pragma HLS ARRAY_PARTITION variable = acc cyclic factor = 8
    acc_t acco[N_ACT];
#pragma HLS ARRAY_PARTITION variable = acco complete
    i32_t U[N_ACT];
#pragma HLS ARRAY_PARTITION variable = U complete
    acc_t zacc[N_ENC];
    uint32_t cnt[4] = {0, 0, 0, 0};
    uint32_t chk[9];
    for (int t = 0; t < 2; ++t) {
        const bool zero = t == 0, last = t == 1;
        int ne = lif_tick<N_ENC, false>(zero, last, zacc, IE, DCe, DVe, THe, Ce, Ve, Se, le, chk[0], chk[1]);
        cnt[0] += ne;
        syn_acc<N_ENC, NW_H>(W0, le, ne, acc);
        int n0 = lif_tick<N_H, true>(zero, last, acc, IP, DC0, DV0, TH0, C0, V0, S0, l0, chk[2], chk[3]);
        cnt[1] += n0;
        syn_acc<N_H, NW_H>(W1, l0, n0, acc);
        int n1 = lif_tick<N_H, true>(zero, last, acc, BB1, DC1, DV1, TH1, C1, V1, S1, l1, chk[4], chk[5]);
        cnt[2] += n1;
        syn_acc<N_H, NW_H>(W2, l1, n1, acc);
        int n2 = lif_tick<N_H, true>(zero, last, acc, BB2, DC2, DV2, TH2, C2, V2, S2, l2, chk[6], chk[7]);
        cnt[3] += n2;
        out_acc(l2, n2, acco);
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

void sstar_int4_core(p5i4::wstream& s_in, p5i4::wstream& s_out, ap_uint<1> cmd) {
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
