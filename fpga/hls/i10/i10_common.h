// I10 -- shared pieces of the activity-annotated power study IPs (archive/I10_activity_power/PLAN.md):
//   sstar_core.cpp  integer spiking walker S_star (T1C dsnn_int), three variants selected by I10_MODE
//   dense_core.cpp  the dense int8 MLP twin with the same layout
// Both: 32-bit word streams (s_in / s_out, ap_fifo-style AXI4-Stream without TLAST), scalar `cmd` (0 = LOAD,
// 1 = STEP), ap_ctrl_hs. Weights in BRAM as 32-bit words of 4 int8 (pre-major: one row per input / presynaptic
// neuron, byte l of word w = output 4w + l), 4 lanes per cycle. The input stage (dense int16 x int8 MACs,
// scan 187 -> 64 and proprio 48 -> 256) is this file's `input_stage` in both IPs, so it is identical by construction.
#pragma once
#include <cstdint>

#include <ap_int.h>
#include "../hls_shim.h"

namespace i10 {
constexpr int N_IN = 235, N_PROP = 48, N_SCAN = 187, N_ENC = 64, N_H = 256, N_ACT = 12, LANES = 4;
constexpr int NW_E = N_ENC / LANES;  // 16 words per row (64 outputs)
constexpr int NW_H = N_H / LANES;    // 64 words per row (256 outputs)
constexpr int NW_O = N_ACT / LANES;  // 3 words per row (12 outputs)
constexpr int HDR_WORDS = 16;
constexpr int IN_WORDS = 1 + (N_IN + 1) / 2;  // flags + 118 words of int16 pairs
constexpr int WE_WORDS = N_SCAN * NW_E, WP_WORDS = N_PROP * NW_H, W0_WORDS = N_ENC * NW_H, WH_WORDS = N_H * NW_H,
              WO_WORDS = N_H * NW_O;
enum Cmd { CMD_LOAD = 0, CMD_STEP = 1 };

typedef ap_uint<32> word_t;
typedef hls::stream<word_t> wstream;
typedef ap_int<16> xq_t;    // Q.12 normalised input (host-quantised, |x| <= 6 * 4096)
typedef ap_int<32> i32_t;
typedef ap_int<31> acce_t;  // |sum of 187 int16 x int8| <= 187 * 32768 * 127 = 778,174,464 < 2^30
typedef ap_int<29> accp_t;  // |sum of 48 int16 x int8| <= 48 * 32768 * 127 = 199,753,728 < 2^28

inline ap_int<8> byte_of(const word_t& w, int l) { return (ap_int<8>)w.range(8 * l + 7, 8 * l); }

// round-half-up arithmetic shift by a compile-time K: (x + 2^(K-1)) >> K (floor), as dsnn_int._rsr_np
template <int K, int W> inline ap_int<W + 1 - K> rsrk(const ap_int<W>& x) {
    ap_int<W + 1> y = x;
    y += ap_int<W + 1>(1) << (K - 1);
    return ap_int<W + 1 - K>(y >> K);
}
// the same with a run-time shift 1..40 (dense twin requantisation)
template <int W> inline ap_int<W> rsrv(const ap_int<W>& x, ap_uint<6> k) {
    ap_int<W + 1> y = x;
    y += ap_int<W + 1>(1) << (k - 1);
    return ap_int<W>(y >> k);
}
// saturate to int32 (dsnn_int clamps every state word to 32 bits)
template <int W> inline i32_t sat32(const ap_int<W>& x) {
    if (x > ap_int<W>(2147483647LL)) return i32_t(2147483647LL);
    if (x < ap_int<W>(-2147483648LL)) return i32_t(-2147483648LL);
    return i32_t(x);
}

// Fletcher checksum sum_j (N - j) x_j mod 2^32 (F5 convention: q2 += q1; q1 += x; value = q2 + q1)
struct Fl {
    uint32_t q1, q2;
};
inline void fl_add(Fl& f, uint32_t x) {
    f.q2 += f.q1;
    f.q1 += x;
}
inline uint32_t fl_val(const Fl& f) { return f.q2 + f.q1; }

inline void read_input(wstream& s, xq_t X[N_IN]) {
    (void)s.read();  // flags word (reserved)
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

// Shared dense input stage: accE[j] = sum_i WE[i][j] X[48 + i] (scan, 64 outputs), accP[j] = sum_i WP[i][j] X[i]
// (proprio, 256 outputs). 4 lanes (4 multipliers) per cycle. The same accumulator element is revisited every
// NW_E = 16 / NW_H = 64 iterations, far beyond the pipeline depth, hence DEPENDENCE inter false.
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
                accE[LANES * w + l] = accE[LANES * w + l] + x * byte_of(wd, l);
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
                accP[LANES * w + l] = accP[LANES * w + l] + x * byte_of(wd, l);
            }
        }
}
}  // namespace i10
