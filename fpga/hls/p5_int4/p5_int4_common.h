// P5-FPGA-int4: 4-bit Prodromakis memristor-aware S_star walker (16-level ap_int<4> weights, 8 lanes/32-bit word).
// Exact architectural twin of fpga/hls/i10/sstar_core.cpp (D2 EVT) with int8 (4 lanes) -> int4 (8 lanes):
// halves every weight BRAM and doubles synaptic/input throughput!
#pragma once
#include <cstdint>

#include <ap_int.h>
#include "../hls_shim.h"

namespace p5i4 {
constexpr int N_IN = 235, N_PROP = 48, N_SCAN = 187, N_ENC = 64, N_H = 256, N_ACT = 12, LANES = 8;
constexpr int NW_E = N_ENC / LANES;           // 8 words/row  (64 outputs, 8 int4/word)
constexpr int NW_H = N_H / LANES;             // 32 words/row (256 outputs, 8 int4/word)
constexpr int NW_O = (N_ACT + LANES - 1) / LANES;  // 2 words/row (16 slots, 12 outputs used)
constexpr int HDR_WORDS = 16;
constexpr int IN_WORDS = 1 + (N_IN + 1) / 2;  // flags + 118 words of int16 pairs
constexpr int WE_WORDS = N_SCAN * NW_E, WP_WORDS = N_PROP * NW_H, W0_WORDS = N_ENC * NW_H, WH_WORDS = N_H * NW_H,
              WO_WORDS = N_H * NW_O;
enum Cmd { CMD_LOAD = 0, CMD_STEP = 1 };

typedef ap_uint<32> word_t;
typedef hls::stream<word_t> wstream;
typedef ap_int<16> xq_t;    // Q.12 normalised input
typedef ap_int<32> i32_t;
typedef ap_int<27> acce_t;  // |sum of 187 int16 x int4| <= 187 * 32768 * 7 = 42,893,312 < 2^26
typedef ap_int<25> accp_t;  // |sum of 48 int16 x int4|  <= 48 * 32768 * 7  = 11,010,048 < 2^24

inline ap_int<4> nib_of(const word_t& w, int l) { return (ap_int<4>)w.range(4 * l + 3, 4 * l); }

template <int K, int W> inline ap_int<W + 1 - K> rsrk(const ap_int<W>& x) {
    ap_int<W + 1> y = x;
    y += ap_int<W + 1>(1) << (K - 1);
    return ap_int<W + 1 - K>(y >> K);
}
template <int W> inline i32_t sat32(const ap_int<W>& x) {
    if (x > ap_int<W>(2147483647LL)) return i32_t(2147483647LL);
    if (x < ap_int<W>(-2147483648LL)) return i32_t(-2147483648LL);
    return i32_t(x);
}

struct Fl {
    uint32_t q1, q2;
};
inline void fl_add(Fl& f, uint32_t x) {
    f.q2 += f.q1;
    f.q1 += x;
}
inline uint32_t fl_val(const Fl& f) { return f.q2 + f.q1; }

inline void read_input(wstream& s, xq_t X[N_IN]) {
    (void)s.read();
    for (int w = 0; w < IN_WORDS - 1; ++w) {
#pragma HLS PIPELINE II = 1
        const word_t v = s.read();
        X[2 * w] = (xq_t)v.range(15, 0);
        if (2 * w + 1 < N_IN) X[2 * w + 1] = (xq_t)v.range(31, 16);
    }
}

template <int N> void load_words(wstream& s, word_t W[N]) {
    for (int i = 0; i < N; ++i) {
#pragma HLS PIPELINE II = 1
        W[i] = s.read();
    }
}
template <int N, class T> void load_i32(wstream& s, T A[N]) {
    for (int i = 0; i < N; ++i) {
#pragma HLS PIPELINE II = 1
        A[i] = (T)(ap_int<32>)s.read();
    }
}

// 8-lane int16 x int4 input stage: half the cycles and half the weight BRAM of I10 int8!
inline void input_stage(const xq_t X[N_IN], const word_t WE[WE_WORDS], const word_t WP[WP_WORDS],
                        acce_t accE[N_ENC], accp_t accP[N_H]) {
    for (int w = 0; w < NW_H; ++w) {
#pragma HLS PIPELINE II = 1
        for (int l = 0; l < LANES; ++l) {
            if (w < NW_E) accE[LANES * w + l] = 0;
            accP[LANES * w + l] = 0;
        }
    }
    for (int i = 0; i < N_SCAN; ++i)
        for (int w = 0; w < NW_E; ++w) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = accE inter false
            const xq_t x = X[N_PROP + i];
            const word_t wd = WE[i * NW_E + w];
            for (int l = 0; l < LANES; ++l) {
#pragma HLS UNROLL
                accE[LANES * w + l] = accE[LANES * w + l] + x * nib_of(wd, l);
            }
        }
    for (int i = 0; i < N_PROP; ++i)
        for (int w = 0; w < NW_H; ++w) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = accP inter false
            const xq_t x = X[i];
            const word_t wd = WP[i * NW_H + w];
            for (int l = 0; l < LANES; ++l) {
#pragma HLS UNROLL
                accP[LANES * w + l] = accP[LANES * w + l] + x * nib_of(wd, l);
            }
        }
}
}  // namespace p5i4
