// F4 -- integer types of the HLS datapath: the F1/F2 width tables applied to the C++.
//
// One source, three builds:
//   (default)   the synthesised IP: every datapath signal is ap_int<W> / ap_uint<W> at the width of the table
//               below (archive/F4_narrow_types/README.md has the range evidence for every row). The Vitis
//               headers are used for g++ too (Makefile: VITIS_INC), so g++ and Vitis C-sim run the same types.
//   SNN_WIDE    every signal int64_t (the F3 arithmetic width): g++ reference build for comparison. (Resource
//               comparisons use the F3 sources themselves, commit 0910bff.)
//   SNN_RANGE   g++ only (C++17): every narrowed signal is a checking integer (snnt::rint) that computes in
//               int64, wraps to its width exactly like ap_int, and records min / max / count of every value
//               assigned to it plus the number of values that did not fit (overflows). `make range` prints the
//               table; a non-zero overflow count anywhere is a failure. Anonymous intermediates (sw<W>, uw<W>)
//               are checked too, aggregated per width.
//
// Helpers with the F1 semantics in every build:
//   rsr<WO>(x, k)    round-half-up arithmetic shift right by k >= 0 (AP_RND), result in WO bits
//   rsr_s<WO>(x, k)  same for a signed k (k < 0 = exact shift left)
//   clip<WO>(x, lo, hi)
// ap_int pitfall handled everywhere: `ap_int<W> << k` keeps W bits, so every left shift first widens the
// operand to the destination width (shl<W>).
#pragma once
#include <cstdint>

#if defined(SNN_WIDE) && defined(SNN_RANGE)
#error "SNN_WIDE and SNN_RANGE are exclusive"
#endif
#if !defined(SNN_WIDE) && !defined(SNN_RANGE)
#define SNN_AP 1
#include <ap_int.h>
#endif

#ifdef SNN_RANGE
#include <string>
#include <vector>
#endif
#ifndef __SYNTHESIS__
#include <cstdio>
#include <cstdlib>
// C-simulation guard: a header field / loaded constant outside the width domain below would make the narrow
// types differ from the golden model, so every C-sim build refuses it (the synthesised IP has no such check).
#define SNN_DOMAIN(cond, what)                                                                          \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            std::fprintf(stderr, "F4 width domain violated: %s (%s:%d)\n", what, __FILE__, __LINE__);   \
            std::abort();                                                                               \
        }                                                                                               \
    } while (0)
#else
#define SNN_DOMAIN(cond, what) ((void)0)
#endif

namespace snnt {

// F1 rsr on int64 (the legacy in-core e-prop engine of snn_core and the SNN_WIDE / SNN_RANGE builds)
inline int64_t rsr64(int64_t x, int k) {
    if (k > 0) return (x + (int64_t(1) << (k - 1))) >> k;
    if (k < 0) return x << (-k);
    return x;
}

// =====================================================================================================
#if defined(SNN_AP)
template <int W> using sw = ap_int<W>;
template <int W> using uw = ap_uint<W>;
typedef ap_uint<6> sh_t;   // shift amount 0..63 (header fields; domain-checked at LOAD in C-sim)
typedef ap_int<7> ssh_t;   // signed shift amount -64..63
#define SNN_SSIG(T, W_, WIDE) typedef ap_int<W_> T;
#define SNN_USIG(T, W_, WIDE) typedef ap_uint<W_> T;

// rsr(x, k) = floor((x + 2^(k-1)) / 2^k) = ((x >> (k-1)) + 1) >> 1 for k >= 1 (exact identity; no rounding
// constant, so no overflow of the rounding add for any k), x for k == 0
template <int WO, int WI, bool SI>
inline ap_int<WO> rsr(const ap_int_base<WI, SI>& x, sh_t k) {
    if (k == 0) return ap_int<WO>(x);
    const ap_int<WI + 1> xs = x;
    const ap_int<WI + 2> y = (xs >> (sh_t)(k - 1)) + 1;
    return ap_int<WO>(y >> 1);
}
template <int WO, int WI, bool SI>
inline ap_int<WO> rsr_s(const ap_int_base<WI, SI>& x, ssh_t k) {
    if (k > 0) return rsr<WO>(x, (sh_t)k);
    ap_int<WO> z = x;
    return z << (sh_t)(-k);
}
template <int W, class X> inline ap_int<W> shl(const X& x, sh_t k) { return ap_int<W>(x) << k; }
template <int W, class X> inline ap_uint<W> shlu(const X& x, sh_t k) { return ap_uint<W>(x) << k; }
template <int W, bool S> inline int64_t i64(const ap_int_base<W, S>& x) { return (int64_t)x.to_int64(); }
inline int64_t i64(int64_t x) { return x; }

// =====================================================================================================
#else  // SNN_WIDE or SNN_RANGE: int64 arithmetic with the F1 helper semantics
typedef int sh_t;
typedef int ssh_t;
template <class X> inline int64_t i64(const X& x) { return (int64_t)x; }

#if defined(SNN_WIDE)
template <int W> using sw = int64_t;
template <int W> using uw = int64_t;
// every signal int64 = the F3 arithmetic width (F3 stored some arrays as int32 but always multiplied in int64;
// the narrow code relies on ap_int's full-precision products, which int64 reproduces and int32 would not)
#define SNN_SSIG(T, W_, WIDE) typedef int64_t T;
#define SNN_USIG(T, W_, WIDE) typedef int64_t T;
#else  // SNN_RANGE
struct RStat {
    std::string name;
    int w;
    bool s;
    int64_t mn, mx;
    uint64_t n, ovf;
};
inline std::vector<RStat*>& registry() {
    static std::vector<RStat*> r;
    return r;
}
template <class Tag> inline RStat& stat() {
    static RStat* s = [] {
        RStat* p = new RStat{Tag::nm(), Tag::W, Tag::S, INT64_MAX, INT64_MIN, 0, 0};
        registry().push_back(p);
        return p;
    }();
    return *s;
}
template <int W, bool S> inline int64_t wrap(int64_t x) {
    if (W >= 64) return x;
    const uint64_t m = (1ull << (W & 63)) - 1;
    uint64_t u = (uint64_t)x & m;
    if (S && ((u >> (W - 1)) & 1)) u |= ~m;
    return (int64_t)u;
}
template <int W, bool S, class Tag> struct rint {
    int64_t v = 0;
    rint() = default;
    rint(const rint&) = default;
    rint& operator=(const rint&) = default;
    rint(int64_t x) { set(x); }  // NOLINT(google-explicit-constructor): behaves like an integer
    template <int W2, bool S2, class T2> rint(const rint<W2, S2, T2>& o) { set(o.v); }
    void set(int64_t x) {
        RStat& st = stat<Tag>();
        ++st.n;
        if (x < st.mn) st.mn = x;
        if (x > st.mx) st.mx = x;
        const int64_t y = wrap<W, S>(x);
        if (y != x) ++st.ovf;
        v = y;
    }
    operator int64_t() const { return v; }  // NOLINT(google-explicit-constructor)
    rint& operator+=(int64_t x) { set(v + x); return *this; }
    rint& operator-=(int64_t x) { set(v - x); return *this; }
    rint& operator^=(int64_t x) { set(v ^ x); return *this; }
    rint& operator++() { set(v + 1); return *this; }
};
template <int W_, bool S_> struct anon_tag {
    static constexpr int W = W_;
    static constexpr bool S = S_;
    static std::string nm() { return std::string(S_ ? "(anon) int" : "(anon) uint") + std::to_string(W_); }
};
template <int W> using sw = rint<W, true, anon_tag<W, true>>;
template <int W> using uw = rint<W, false, anon_tag<W, false>>;
#define SNN_TAG_(T, W_, S_)                                \
    struct T##_tag {                                       \
        static constexpr int W = W_;                       \
        static constexpr bool S = S_;                      \
        static std::string nm() { return #T; }             \
    };
#define SNN_SSIG(T, W_, WIDE) SNN_TAG_(T, W_, true) typedef ::snnt::rint<W_, true, T##_tag> T;
#define SNN_USIG(T, W_, WIDE) SNN_TAG_(T, W_, false) typedef ::snnt::rint<W_, false, T##_tag> T;

inline int bits_needed(const RStat& s) {
    if (s.n == 0) return 0;
    if (!s.s) {
        if (s.mn < 0) return 64;
        int b = 1;
        while (b < 64 && (uint64_t)s.mx >> b) ++b;
        return b;
    }
    int b = 1;
    while (b < 64 && !(s.mn >= -(int64_t(1) << (b - 1)) && s.mx <= (int64_t(1) << (b - 1)) - 1)) ++b;
    return b;
}
// one CSV line per signal: RANGE,name,signed,width,min,max,bits_needed,margin_bits,assignments,overflows
inline int range_report(FILE* f) {
    uint64_t ovf = 0;
    for (const RStat* s : registry()) {
        const int b = bits_needed(*s);
        std::fprintf(f, "RANGE,%s,%d,%d,%lld,%lld,%d,%d,%llu,%llu\n", s->name.c_str(), (int)s->s, s->w,
                     (long long)(s->n ? s->mn : 0), (long long)(s->n ? s->mx : 0), b, s->n ? s->w - b : 0,
                     (unsigned long long)s->n, (unsigned long long)s->ovf);
        ovf += s->ovf;
    }
    std::fprintf(f, "RANGE-SUMMARY %zu signals, %llu overflowing assignments\n", registry().size(),
                 (unsigned long long)ovf);
    return ovf ? 1 : 0;
}
#endif  // SNN_RANGE

template <int WO> inline sw<WO> rsr(int64_t x, int k) { return sw<WO>(rsr64(x, k)); }
template <int WO> inline sw<WO> rsr_s(int64_t x, int k) { return sw<WO>(rsr64(x, k)); }
template <int W> inline sw<W> shl(int64_t x, int k) { return sw<W>(x << k); }
template <int W> inline uw<W> shlu(int64_t x, int k) { return uw<W>(x << k); }
#endif  // build selection

// clip / saturate to an explicit bound (AP_SAT), result in WO bits
template <int WO, class X, class L, class H> inline sw<WO> clip(const X& x, const L& lo, const H& hi) {
    if (x < lo) return sw<WO>(lo);
    if (x > hi) return sw<WO>(hi);
    return sw<WO>(x);
}

}  // namespace snnt

// ======================================================================================================
// Width table (F4). Columns: type, width, F3 C type. Evidence per row: archive/F4_narrow_types/README.md
// (structural bound from the header domain below, F1/F2 width tables, and the SNN_RANGE run over tv/,
// tv_f2/cl, tv_f2/ol). "S" = structural (holds for every input within the header domain),
// "E" = empirical (measured peak + margin; the F2 width table assumed the same or narrower).
//
// Header domain (checked at LOAD / PE_LOAD in every C-sim build; see snn_hdr_domain_* in the sources):
//   T 1..8; F0, F1, F2 0..8; MEM_BITS 2..32; OUT_BITS 2..40; LEAK_BITS 1..16; BQ, RQ < 2^LEAK_BITS;
//   FA 0..12; EV_UNIT * NMAX <= 255; SD_K 0..16; FR 0..16; FD 1..24; FD-FZ 0..15; FR+FI-FZ 1..40;
//   ALPHA_SH, ETA_SH, LAM_SH 1..31; DMAX <= 2^(FD-1); ZMAX < 2^15; per-neuron TH0, KA < 2^20, RSTAR <= T 2^FR,
//   INV < 2^17. Engine: FS 12..16, G 1..16, FP 16..31, ANCF 1..31, ANC <= 2^ANCF and < 2^17, LUTN 1..1024,
//   LUT < 2^17, VQ 2047..2^18-1, S1M, K0M < 2^18, S1SH-16 1..31, BQS, RQS < 2^16, BAS < 2^18, INVT < 2^16,
//   GQ < 2^20, |CQ| < 2^19, S2M, K2M < 2^18, S2SH 1..40, FS+K0SH-G-FP -8..31, FS+K2SH-G-FP -8..31,
//   WB0, WB2 0..511, QMAX 0..127.
// ======================================================================================================
namespace snnt {
// ---- forward core (snn_core.cpp / snn_infer.cpp)
SNN_USIG(xq_t, 8, int32_t)       // S  direct uint8; events n * EV_UNIT <= NMAX * EV_UNIT <= 255
SNN_USIG(near_t, 16, int32_t)    // S  uint16 nearness
SNN_SSIG(sdacc_t, 18, int32_t)   // S  |sd_acc| < 2^SD_K, |acc| <= 65535 + 2^16
SNN_SSIG(mac_t, 20, int64_t)     // S  16 x int8 x uint8 <= 16 * 128 * 255 < 2^19
SNN_SSIG(i0_t, 23, int64_t)      // S  105 x int8 x uint8 <= 3,427,200 < 2^22 (F1: int24)
SNN_SSIG(i1_t, 18, int64_t)      // S  <= 512 spikes x 128 = 2^16
SNN_SSIG(co_t, 18, int64_t)      // S  readout current, <= 512 x 128
SNN_SSIG(mem_t, 32, int32_t)     // S  membranes M, readout O: saturated to MEM_BITS <= 32
SNN_SSIG(sum_t, 40, int64_t)     // S  readout sum S: saturated to OUT_BITS <= 40
SNN_USIG(adapt_t, 16, int32_t)   // S  A <= T 2^FA <= 2^15 (rsr(RQ A) <= A for RQ < 2^LEAK_BITS)
SNN_USIG(cnt_t, 4, uint8_t)      // S  spikes per neuron per decision <= T <= 8
SNN_USIG(idx_t, 9, uint16_t)     // S  neuron index 0..511
SNN_USIG(th_t, 20, int32_t)      // E  TH0 (measured 17 bit), KA (18 bit); domain < 2^20
SNN_USIG(rate_t, 20, int32_t)    // S  rbar, r*: <= T 2^FR <= 2^19 (F1/F2: uint20)
SNN_USIG(inv_t, 17, int32_t)     // S  1/(T sigma*) (F1/F2: uint17)
SNN_SSIG(dstate_t, 24, int32_t)  // S  ThreshAdapt offset D, clipped to +-DMAX <= 2^23 (F1/F2: int24)
SNN_SSIG(zq_t, 16, int64_t)      // S  clipped to +-ZMAX < 2^15
SNN_SSIG(dth_t, 21, int32_t)     // S  DTH = rsr(D TH0, FD), |D| <= 2^(FD-1), TH0 < 2^20 -> |DTH| <= 2^19
SNN_SSIG(thr_t, 25, int64_t)     // S  TH0 + DTH + rsr(KA A, FA) < 2^20 + 2^19 + 2^23
SNN_SSIG(vpre_t, 33, int64_t)    // S  M - THR before saturation (int32 - int25)
SNN_SSIG(recv_t, 24, int64_t)    // S  M - THR, SATURATED to int24 at the write (exact, see README §2: the
                                 //    engine uses only sign(v) and min(|v| VQ >> 24, LUTN - 1), and
                                 //    VQ >= 2047 makes every |v| >= 2^23 - 1 land on the last LUT entry)
// ---- plasticity engine (plast_engine.cpp)
SNN_SSIG(lout_t, 32, int64_t)    // S  third factor from the ARM, int32 word
SNN_SSIG(l1_t, 24, int64_t)      // E  L1 = s2 W2^T Lout (F2: 15 bit measured, int32 assumed)
SNN_SSIG(q_t, 25, int64_t)       // E  q (F2: 20 bit measured; 25 = DSP48E1 A-port width)
SNN_SSIG(bacc_t, 42, int64_t)    // S  W1T . q: |acc| <= 512 x 128 x 2^24 = 2^40 (was mod-2^64 lo/hi in F3)
SNN_SSIG(l0_t, 26, int64_t)      // S  rsr(bacc, 16)
SNN_USIG(psi_t, 17, int32_t)     // S  psi LUT entry (F2: uint17)
SNN_USIG(lidx_t, 10, int64_t)    // S  LUT index <= LUTN - 1 <= 1023
SNN_SSIG(trace_t, 32, int64_t)   // E  e, h (F2: 20 bit measured, int32 assumed)
SNN_SSIG(l0c_t, 24, int64_t)     // E  rsr(L0 CQ, FS) (= L0 for c_t <= 1; F2: L0 12 bit measured)
SNN_SSIG(p_t, 24, int64_t)       // E  P (F2: 10 bit measured, int32 assumed)
SNN_USIG(zbar_t, 20, int64_t)    // S  zbar <= T 2^FS <= 2^19 (BQS < 2^FS), non-negative
SNN_USIG(ebar_t, 23, int64_t)    // S  ebar = sum_t zbar <= 2^22
SNN_SSIG(post0_t, 33, int64_t)   // E  post0 (F2: 30 bit measured, int32 assumed; 33 = 3 bit margin)
SNN_SSIG(post2_t, 40, int64_t)   // E  post2 = rsr(Lout K2M, .)
SNN_SSIG(dw0_t, 25, int64_t)     // S  rsr(post0 x, FP >= 16): |post0 x| < 2^40 -> |dW| <= 2^24
SNN_SSIG(dw2_t, 32, int64_t)     // E  rsr(post2 ebar', FS + FP) (F2: 17 bit measured)
SNN_USIG(cq_t, 20, int32_t)      // S  GQ (g_t in Q.FS, <= T 2^16)
SNN_SSIG(cqs_t, 20, int32_t)     // S  CQ (c_t in Q.FS)
SNN_USIG(k18_t, 18, int32_t)     // S  VQ, S1M, K0M, K2M, S2M, BAS, RQS, BQS, INVT: < 2^18
SNN_USIG(anc_t, 17, int32_t)     // S  ANC <= 2^ANCF, < 2^17
SNN_SSIG(wbound_t, 10, int64_t)  // S  WB0 / WB2 <= 511, QMAX <= 127
}  // namespace snnt
