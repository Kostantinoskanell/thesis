// I10 -- the dense int8 twin of S_star (same layout, no sparsity) as an HLS IP, bit-exact with
// src/nmc/fpga/i10_int.py DenseInt.forward (PLAN D3). Clock-driven: every MAC of every layer every step; ReLU
// zeros are not skipped.
//   h1 = clamp(rsr(acc1 Q1 + B1, S1), 0, 127)                 acc1 = W1 . X[48:]        (input_stage, accE)
//   h2 = clamp(rsr(acc2a QA + acc2b QB + B2, S2), 0, 127)     acc2a = W2a . h1, acc2b = W2b . X[:48] (accP)
//   h3 = clamp(rsr(acc3 Q3 + B3, S3), 0, 127), h4 likewise
//   ACT = rsr(acc5 MD + BD, SD)                               (Q.12; BD int48 from two words)
// Output frame (20 words): ACT[12], nonzero counts of h1..h4, Fletcher checksums of h1..h4.
#include <cstdint>

#include "i10_common.h"

namespace {
using namespace i10;
constexpr uint32_t MAGIC = 0x49313044u;  // 'I10D'
typedef ap_uint<7> act_t;   // ReLU activation 0..127
typedef ap_int<23> dacc_t;  // sum of <= 256 products uint7 x int8: |.| <= 256 * 127 * 127 = 4,129,024 < 2^22
typedef ap_int<25> q_t;     // requantisation multiplier < 2^24

static word_t W1[WE_WORDS], W2b[WP_WORDS], W2a[W0_WORDS], W3[WH_WORDS], W4[WH_WORDS], W5[WO_WORDS];
static q_t Q1[N_ENC], QA[N_H], QB[N_H], Q3[N_H], Q4[N_H], MD[N_ACT];
static i32_t B1[N_ENC], B2[N_H], B3[N_H], B4[N_H];
static ap_int<48> BD[N_ACT];
static ap_uint<6> S1 = 1, S2 = 1, S3 = 1, S4 = 1, SD = 1;

void load(wstream& s) {
    uint32_t hdr[HDR_WORDS];
    for (int i = 0; i < HDR_WORDS; ++i) hdr[i] = (uint32_t)s.read();
#ifndef __SYNTHESIS__
    if (hdr[0] != MAGIC || hdr[7] != 12) {
        std::fprintf(stderr, "dense_core: header mismatch\n");
        std::abort();
    }
    for (int k = 2; k <= 6; ++k)
        if (hdr[k] < 1 || hdr[k] > 40) {
            std::fprintf(stderr, "dense_core: shift out of 1..40\n");
            std::abort();
        }
#endif
    S1 = hdr[2];
    S2 = hdr[3];
    S3 = hdr[4];
    S4 = hdr[5];
    SD = hdr[6];
    load_i32<N_ENC>(s, Q1);
    load_i32<N_ENC>(s, B1);
    load_i32<N_H>(s, QA);
    load_i32<N_H>(s, QB);
    load_i32<N_H>(s, B2);
    load_i32<N_H>(s, Q3);
    load_i32<N_H>(s, B3);
    load_i32<N_H>(s, Q4);
    load_i32<N_H>(s, B4);
    load_i32<N_ACT>(s, MD);
    uint32_t lo[N_ACT];
    for (int a = 0; a < N_ACT; ++a) lo[a] = (uint32_t)s.read();
    for (int a = 0; a < N_ACT; ++a) {
        const ap_int<32> hi = (ap_int<32>)s.read();
        BD[a] = (ap_int<48>(hi) << 32) | ap_int<48>(ap_uint<32>(lo[a]));
    }
    load_words<WE_WORDS>(s, W1);
    load_words<WP_WORDS>(s, W2b);
    load_words<W0_WORDS>(s, W2a);
    load_words<WH_WORDS>(s, W3);
    load_words<WH_WORDS>(s, W4);
    load_words<WO_WORDS>(s, W5);
}

// dense layer: acc[j] = sum_i W[i][j] x[i], every row every step (4 multipliers per cycle)
template <int NIN, int NW>
void dense_acc(const word_t* W, const act_t x[NIN], dacc_t acc[NW * LANES]) {
    for (int w = 0; w < NW; ++w) {
#pragma HLS PIPELINE II = 1
        for (int l = 0; l < LANES; ++l) acc[LANES * w + l] = 0;
    }
    for (int i = 0; i < NIN; ++i)
        for (int w = 0; w < NW; ++w) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = acc inter false
            const ap_int<8> xi = ap_int<8>(x[i]);
            const word_t wd = W[i * NW + w];
            for (int l = 0; l < LANES; ++l) {
#pragma HLS UNROLL
                acc[LANES * w + l] = acc[LANES * w + l] + xi * byte_of(wd, l);
            }
        }
}

inline act_t relu_q(const ap_int<64>& z, ap_uint<6> sh) {
    const ap_int<64> r = rsrv<64>(z, sh);
    if (r < 0) return 0;
    if (r > 127) return 127;
    return act_t(r);
}

template <int N>
void requant(const dacc_t acc[N], const q_t Q[N], const i32_t B[N], ap_uint<6> sh, act_t h[N], uint32_t& nz,
             uint32_t& chk) {
    Fl f = {0, 0};
    uint32_t n = 0;
    for (int j = 0; j < N; ++j) {
#pragma HLS PIPELINE II = 1
        const ap_int<64> z = ap_int<64>(acc[j] * Q[j]) + B[j];
        const act_t v = relu_q(z, sh);
        h[j] = v;
        n += v != 0 ? 1 : 0;
        fl_add(f, (uint32_t)v.to_uint());
    }
    nz = n;
    chk = fl_val(f);
}

void step(wstream& s_in, wstream& s_out) {
    xq_t X[N_IN];
    read_input(s_in, X);
    acce_t accE[N_ENC];
    accp_t accP[N_H];
#pragma HLS ARRAY_PARTITION variable = accE cyclic factor = 4
#pragma HLS ARRAY_PARTITION variable = accP cyclic factor = 4
    input_stage(X, W1, W2b, accE, accP);
    uint32_t nz[4], chk[4];
    act_t h1[N_ENC], h2[N_H], h3[N_H], h4[N_H];
    // h1 (acc1 = accE, up to 30 bits)
    {
        Fl f = {0, 0};
        uint32_t n = 0;
        for (int j = 0; j < N_ENC; ++j) {
#pragma HLS PIPELINE II = 1
            const ap_int<64> z = ap_int<64>(accE[j] * Q1[j]) + B1[j];
            const act_t v = relu_q(z, S1);
            h1[j] = v;
            n += v != 0 ? 1 : 0;
            fl_add(f, (uint32_t)v.to_uint());
        }
        nz[0] = n;
        chk[0] = fl_val(f);
    }
    dacc_t acc[N_H];
#pragma HLS ARRAY_PARTITION variable = acc cyclic factor = 4
    dense_acc<N_ENC, NW_H>(W2a, h1, acc);
    {
        Fl f = {0, 0};
        uint32_t n = 0;
        for (int j = 0; j < N_H; ++j) {
#pragma HLS PIPELINE II = 1
            const ap_int<64> z = ap_int<64>(acc[j] * QA[j]) + ap_int<64>(accP[j] * QB[j]) + B2[j];
            const act_t v = relu_q(z, S2);
            h2[j] = v;
            n += v != 0 ? 1 : 0;
            fl_add(f, (uint32_t)v.to_uint());
        }
        nz[1] = n;
        chk[1] = fl_val(f);
    }
    dense_acc<N_H, NW_H>(W3, h2, acc);
    requant<N_H>(acc, Q3, B3, S3, h3, nz[2], chk[2]);
    dense_acc<N_H, NW_H>(W4, h3, acc);
    requant<N_H>(acc, Q4, B4, S4, h4, nz[3], chk[3]);
    dacc_t acc5[N_ACT];
#pragma HLS ARRAY_PARTITION variable = acc5 complete
    for (int a = 0; a < N_ACT; ++a) acc5[a] = 0;
    for (int i = 0; i < N_H; ++i)
        for (int w = 0; w < NW_O; ++w) {
#pragma HLS PIPELINE II = 1
            const ap_int<8> xi = ap_int<8>(h4[i]);
            const word_t wd = W5[i * NW_O + w];
            for (int l = 0; l < LANES; ++l) {
#pragma HLS UNROLL
                acc5[LANES * w + l] = acc5[LANES * w + l] + xi * byte_of(wd, l);
            }
        }
    for (int a = 0; a < N_ACT; ++a) {
#pragma HLS PIPELINE II = 1
        const ap_int<64> z = ap_int<64>(acc5[a] * MD[a]) + BD[a];
        const ap_int<64> act = rsrv<64>(z, SD);
        s_out.write((word_t)(uint32_t)(int32_t)act.to_int64());
    }
    for (int k = 0; k < 4; ++k) s_out.write((word_t)nz[k]);
    for (int k = 0; k < 4; ++k) s_out.write((word_t)chk[k]);
}
}  // namespace

void dense_core(i10::wstream& s_in, i10::wstream& s_out, ap_uint<1> cmd) {
#pragma HLS INTERFACE axis port = s_in
#pragma HLS INTERFACE axis port = s_out
#pragma HLS INTERFACE ap_none port = cmd
#pragma HLS INTERFACE ap_ctrl_hs port = return
#pragma HLS BIND_STORAGE variable = W1 type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = W2b type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = W2a type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = W3 type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = W4 type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = W5 type = ram_1p impl = bram
    if (cmd == CMD_LOAD)
        load(s_in);
    else
        step(s_in, s_out);
}
