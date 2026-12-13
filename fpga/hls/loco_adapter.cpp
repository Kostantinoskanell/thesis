// F5 task 5 -- L-ReS-RMA locomotion adapter IP (see loco_adapter.h), bit-exact with
// src/nmc/fpga/loco_adapter_int.py.
//
// Arithmetic inventory (the I2 "0-DSP" question):
//   multiplier-free by construction: the recurrent layer fc_rec (96 x 96) and the e readout fc_e (6 x 96) are driven
//     by ternary spikes {-1, 0, +1} -> add / subtract / skip; the spike, threshold and reset logic; the 3x and
//     median-of-4 operations; the extractor's division (restoring, shift-subtract) and square root (digit by digit).
//   genuine multiplications: fc_in (32 real-valued features x int8, 3,072 MACs per step); the per-neuron leaks
//     BETA mem, RHO a and the adaptive threshold BA a (the time constants are geometric-spaced exp(-dt/tau), not
//     powers of two); the requantisation scales (acc MI, acc MR, acc_e MBE, BE oute); and in the extractor the
//     products r a, a^2, qd^2, ex^2, ey^2, c^2, pe qd_mean plus constant multiplies (EMA rates 0.04 / 0.03, 1/3,
//     0.4, 0.075, 0.08).
//   Area-first: every loop is sequential with ALLOCATION limits so the multiplications share as few multipliers
//   as possible (one shared multiplier function `shmul`); -DLAD_FABRIC binds both multipliers (shmul, latency 4,
//   and the fc_in MAC, latency 2) to LUT fabric = 0 DSP48, the I2 comparison. Numerics are identical.
#include "loco_adapter.h"

#if defined(__GNUC__) && !defined(__SYNTHESIS__)
#pragma GCC diagnostic ignored "-Wunused-label"  // loop labels name the HLS loops in the reports
#endif

#include <cstdint>

namespace {
using namespace lad;
using namespace ladt;
using snnt::clip;
using snnt::rsr;
using snnt::sh_t;
using snnt::shl;
using snnt::shlu;

constexpr int K_QD = 5243, K3_20 = 349525, K3_16 = 21845, A_G = 2621, A_S = 1966, K04 = 26214, K0075 = 4915;

// ---------------------------------------------------------------- parameters
static int32_t hdr[HDR_WORDS];
static m17_t BETA[NH], RHO[NH], BA[NH], VTH[NH], BE[NE], MBE[NE];
static int8_t WI[NB_WI], WR[NB_WR], WE[NB_WE];
// ---------------------------------------------------------------- carried state
static erq_t E_RQ[NLEG];
static eact_t E_ACT[NLEG];
static eurn_t E_URN[NLEG];
static eurd_t E_URD[NLEG];
static esag_t E_SAG[NLEG];
static evw_t E_VW = 0;
static ev_t E_V = 0;
static ec_t E_C = 0;
static ew_t E_W = 0;
static ecw_t E_CW = 0;
static eslip_t E_SLIP = 0;
static mem_t MEM[NH];
static ad_t AD[NH];
static spk_t SPK[NH];
static oute_t OUTE[NE];
static uint32_t n_sat = 0;

inline uint32_t read_u32(hls::stream<axis_word>& s) { return (uint32_t)s.read().data; }
inline void put(hls::stream<axis_word>& s, uint32_t v, bool last) {
    axis_word w;
    w.data = v;
    w.last = last;
    s.write(w);
}
inline int8_t byte_of(uint32_t w, int l) { return (int8_t)(uint8_t)((w >> (8 * l)) & 0xFFu); }
inline uint32_t u32(int64_t x) { return (uint32_t)(uint64_t)x; }

struct Fl {
    uint32_t q1 = 0, q2 = 0;
    void add(int64_t x) {
        q1 += u32(x);
        q2 += q1;
    }
};

template <int W, class X> inline sw<W> absw(const X& x) { return x < 0 ? sw<W>(-x) : sw<W>(x); }

// int24 saturation (= D43 _q24 clamp); hit counted by the caller
template <class X> inline sw<24> sat24(const X& x, bool& hit) {
    hit = (x > 8388607) || (x < -8388608);
    if (x > 8388607) return sw<24>(8388607);
    if (x < -8388608) return sw<24>(-8388608);
    return sw<24>(x);
}

// THE shared multiplier (area-first): every product of the extractor and of the neuron / readout updates goes
// through this one non-inlined 36 x 18-bit signed function; ALLOCATION limit = 1 in each caller keeps a single
// instance per caller (2 cascaded DSP48 on a 25 x 18 part). Only the fc_in MAC (loop FCI, II = 1, 16 x 8 bit) has
// its own multiplier.
typedef sw<36> ma_t;
typedef sw<18> mb_t;
typedef sw<54> mp_t;
mp_t shmul(const ma_t& a, const mb_t& b) {
#pragma HLS INLINE off
    const mp_t p = a * b;
#ifdef LAD_FABRIC
#pragma HLS BIND_OP variable = p op = mul impl = fabric latency = 4
#else
    // latency 4 = registered operands (A/B/M/P regs): v1 with latency 2 failed post-route at 10 ns by 0.62 ns on the
    // FSM -> operand-mux -> cascaded-DSP path
#pragma HLS BIND_OP variable = p op = mul impl = dsp latency = 4
#endif
    return p;
}

// e + rsr(A (x - e), 16) in WS bits (the result lies between e and x)
template <int WS, class E, class X> inline sw<WS> ema(const E& e, const X& x, int A) {
    const sw<WS + 2> d = x - e;
    const sw<WS + 15> p = shmul(d, mb_t(A));
    return sw<WS>(e + rsr<WS + 1>(p, 16));
}

// floor(num 2^12 / den), saturated to 2^15 - 1 (restoring shift-subtract, no multiplier). The callers clip the
// quotient minus an offset to <= 2.7 x 2^12 < 2^15 - 1, so the saturation never changes a result.
uw<15> udiv_sat(const uw<23>& num, const uw<24>& den) {
#pragma HLS INLINE off
#pragma HLS PIPELINE off
    uw<36> rem = shlu<36>(num, 12);
    if (rem >= shlu<40>(den, 15)) return uw<15>(32767);
    uw<15> q = 0;
DIV:
    for (int b = 14; b >= 0; --b) {
#pragma HLS PIPELINE off
        const uw<39> dd = shlu<39>(den, b);
        if (rem >= dd) {
            rem = rem - dd;
            q = q + (1 << b);
        }
    }
    return q;
}

// floor(sqrt(v)), v < 2^34 (digit by digit, no multiplier)
uw<17> isqrt34(const uw<34>& v) {
#pragma HLS INLINE off
    uw<34> x = v;
    uw<35> res = 0;
SQRT:
    for (int i = 16; i >= 0; --i) {
#pragma HLS PIPELINE off
        const uw<34> bit = shlu<34>(uw<2>(1), 2 * i);
        const uw<35> t = res + bit;
        if (x >= t) {
            x = x - t;
            res = (res >> 1) + bit;
        } else {
            res = res >> 1;
        }
    }
    return uw<17>(res);
}

// median of 4 = mean of the middle two = (sum - min - max) / 2, round half up
inline sw<16> med4(const sw<15> v[NLEG]) {
    sw<17> s = 0;
    sw<15> mn = v[0], mx = v[0];
    for (int l = 0; l < NLEG; ++l) {
        s += v[l];
        if (v[l] < mn) mn = v[l];
        if (v[l] > mx) mx = v[l];
    }
    return rsr<16>(sw<18>(s - mn - mx), 1);
}

#ifndef __SYNTHESIS__
void lad_hdr_domain() {
    SNN_DOMAIN((uint32_t)hdr[H_MAGIC] == MAGIC, "magic");
    SNN_DOMAIN(hdr[H_MI] >= 1 && hdr[H_MI] < (1 << 17) && hdr[H_MR] >= 1 && hdr[H_MR] < (1 << 17), "MI, MR < 2^17");
    SNN_DOMAIN(hdr[H_SI] >= 4 && hdr[H_SI] <= 40 && hdr[H_SR] >= 0 && hdr[H_SR] <= 40 && hdr[H_SE] >= 0 &&
                   hdr[H_SE] <= 40,
               "SI 4..40, SR, SE 0..40");
}
#endif

void reset_state() {
RS_L:
    for (int l = 0; l < NLEG; ++l) {
        E_RQ[l] = 0;
        E_ACT[l] = 0;
        E_URN[l] = 0;
        E_URD[l] = 0;
        E_SAG[l] = 0;
    }
    E_VW = 0;
    E_V = 0;
    E_C = 0;
    E_W = 0;
    E_CW = 0;
    E_SLIP = 0;
RS_N:
    for (int n = 0; n < NH; ++n) {
        MEM[n] = 0;
        AD[n] = 0;
        SPK[n] = 0;
    }
RS_E:
    for (int j = 0; j < NE; ++j) OUTE[j] = 0;
}

template <int N> void load_m17(hls::stream<axis_word>& s, m17_t* d, int lim) {
LM:
    for (int i = 0; i < N; ++i) {
        const int32_t v = (int32_t)read_u32(s);
        SNN_DOMAIN(v >= 0 && v <= lim, "per-neuron constant out of range");
        (void)lim;
        d[i] = v;
    }
}
template <int NB> void load_bytes(hls::stream<axis_word>& s, int8_t* d) {
LB:
    for (int w = 0; w < NB / 4; ++w) {
        const uint32_t v = read_u32(s);
        for (int l = 0; l < 4; ++l) d[4 * w + l] = byte_of(v, l);
    }
}

void load(hls::stream<axis_word>& s) {
LH:
    for (int i = 0; i < HDR_WORDS; ++i) hdr[i] = (int32_t)read_u32(s);
#ifndef __SYNTHESIS__
    lad_hdr_domain();
#endif
    load_m17<NH>(s, BETA, 1 << 16);
    load_m17<NH>(s, RHO, 1 << 16);
    load_m17<NH>(s, BA, 1 << 16);
    load_m17<NH>(s, VTH, 1 << 16);
    load_m17<NE>(s, BE, 1 << 16);
    load_m17<NE>(s, MBE, (1 << 17) - 1);
    load_bytes<NB_WI>(s, WI);
    load_bytes<NB_WR>(s, WR);
    load_bytes<NB_WE>(s, WE);
    reset_state();
    n_sat = 0;
}

// ---------------------------------------------------------------- reafference extractor (32 features, Q.12)
void extract(const ob_t o[N_OBS], bool first, feat_t x[NF]) {
#pragma HLS ALLOCATION function instances = shmul limit = 1
#pragma HLS ALLOCATION function instances = udiv_sat limit = 1
#pragma HLS ALLOCATION function instances = isqrt34 limit = 1
    static const uint8_t A2O[NJ] = {3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8};
    sw<15> stiff[NLEG], under[NLEG];
    uw<18> qsum = 0;
LEG:
    for (int l = 0; l < NLEG; ++l) {
#pragma HLS PIPELINE off
        uw<17> s_rabs = 0, s_aabs = 0;
        sw<32> s_ra = 0;
        uw<32> s_aa = 0;
        uw<33> s_qq = 0;
        sw<15> rl[3];
    JNT:
        for (int k = 0; k < 3; ++k) {
#pragma HLS PIPELINE off
            const int j = 3 * l + k;
            const int jo = A2O[j];
            const ob_t q2 = o[9 + jo], qd = o[21 + jo], a = o[33 + j];
            const sw<18> pre = a - q2 - rsr<13>(shmul(qd, mb_t(K_QD)), 16);
            r_t rj = clip<15>(pre, -12288, 12288);
            if (first) rj = 0;
            rl[k] = rj;
            x[j] = rsr<14>(shmul(rj, mb_t(K04)), 16);
            s_rabs += absw<16>(rj);
            s_aabs += absw<17>(a);
            s_ra += shmul(a, rj);
            s_aa += shmul(a, a);
            s_qq += shmul(qd, qd);
        }
        const sw<19> rq_abs = rsr<19>(shmul(ma_t(K3_20), s_rabs), 16);
        const sw<21> act_abs = rsr<21>(shmul(ma_t(K3_20), s_aabs), 16);
        const sw<23> urn = rsr<23>(shmul(s_ra, mb_t(K3_16)), 24);
        const sw<24> urd = rsr<24>(shmul(s_aa, mb_t(K3_16)), 24);
        const sw<20> sag = shl<20>(rsr<16>(sw<17>(rl[1] - rl[2]), 1), 4);
        const sw<32> qd2m = rsr<32>(shmul(s_qq, mb_t(K3_16)), 16);
        qsum += isqrt34(qd2m + 1);
        E_RQ[l] = ema<19>(E_RQ[l], rq_abs, A_G);
        E_ACT[l] = ema<21>(E_ACT[l], act_abs, A_G);
        E_URN[l] = ema<23>(E_URN[l], urn, A_G);
        E_URD[l] = ema<24>(E_URD[l], urd, A_G);
        E_SAG[l] = ema<20>(E_SAG[l], sag, A_G);
        stiff[l] = clip<15>(sw<17>(udiv_sat(E_RQ[l], E_ACT[l] + 16384)) - 1434, -4096, 10240);
        const uw<15> qu = udiv_sat(absw<23>(E_URN[l]), E_URD[l] + 5243);
        const sw<16> su = E_URN[l] < 0 ? sw<16>(-qu) : sw<16>(qu);
        under[l] = clip<15>(sw<17>(su - 819), -4096, 10240);
    }
    const sw<16> ms = med4(stiff), mu = med4(under);
FT:
    for (int l = 0; l < NLEG; ++l) {
        x[12 + l] = stiff[l];
        x[16 + l] = rsr<16>(sw<18>(3 * sw<17>(stiff[l] - ms)), 1);
        x[20 + l] = under[l];
        x[24 + l] = rsr<16>(sw<18>(3 * sw<17>(under[l] - mu)), 1);
    }
    const sw<16> c0 = rsr<16>(o[45], 1), c1 = rsr<16>(o[46], 1), c2 = rsr<16>(o[47], 1);
    const sw<18> ex = o[0] - c0, ey = o[1] - c1;
    const sw<18> ew = shl<17>(o[5], 1) - c2;
    const sw<15> ve2 = clip<15>(ew, -10240, 10240);
    E_VW = ema<20>(E_VW, shl<19>(ve2, 4), A_S);
    const uw<17> pe = isqrt34(shmul(ex, ex) + shmul(ey, ey) + 17);
    const uw<17> cxy = isqrt34(shmul(c0, c0) + shmul(c1, c1) + 17);
    E_V = ema<23>(E_V, shl<22>(pe, 4), A_S);
    E_C = ema<21>(E_C, shl<20>(cxy, 4), A_S);
    E_W = ema<23>(E_W, shl<22>(absw<18>(ew), 4), A_S);
    E_CW = ema<20>(E_CW, shl<20>(absw<17>(c2), 4), A_S);
    const sw<15> slip_v = clip<15>(sw<17>(udiv_sat(E_V, E_C + 16384)) - 819, -2048, 10240);
    const sw<15> slip_w = clip<15>(sw<17>(udiv_sat(E_W, E_CW + 19661)) - 614, -2048, 10240);
    const sw<18> qd_mean = rsr<18>(qsum, 2);
    const sw<15> slip_inst = clip<15>(rsr<22>(shmul(pe, qd_mean), 12), 0, 12288);
    E_SLIP = ema<19>(E_SLIP, shl<19>(slip_inst, 4), A_S);
    sw<21> ssag = 0;
SS:
    for (int l = 0; l < NLEG; ++l) ssag += E_SAG[l];
    const sw<15> gr0 = rsr<15>(o[6], 2);
    x[28] = rsr<16>(E_VW, 4);
    x[29] = slip_v;
    x[30] = slip_w;
    x[31] = clip<15>(sw<18>(rsr<15>(E_SLIP, 4) + rsr<16>(shmul(ssag, mb_t(K0075)), 20) + rsr<15>(absw<16>(gr0), 1)),
                     -8192, 12288);
}

// ---------------------------------------------------------------- 96-neuron bipolar ALIF + e readout
void adapt(const feat_t x[NF], int32_t e_hat[NE], int& npos, int& nneg, uint32_t& fm, uint32_t& fa, uint32_t& fo) {
#pragma HLS ALLOCATION function instances = shmul limit = 1
    const m17_t MI = hdr[H_MI], MR = hdr[H_MR];
    const sh_t SI = hdr[H_SI], SR = hdr[H_SR], SE = hdr[H_SE];
    spk_t SN[NH];
#pragma HLS BIND_STORAGE variable = SN type = ram_2p impl = lutram
    Fl flm, fla, flo;
    int np = 0, nn = 0;
    uint32_t ns = 0;
NEUR:
    for (int n = 0; n < NH; ++n) {
        acci_t ai = 0;
    FCI:
        for (int i = 0; i < NF; ++i) {
#pragma HLS PIPELINE II = 1
            const sw<24> pr = x[i] * WI[n * NF + i];
#ifdef LAD_FABRIC
#pragma HLS BIND_OP variable = pr op = mul impl = fabric latency = 2
#endif
            ai += pr;
        }
        accr_t ar = 0;
    FCR:
        for (int k = 0; k < NH; ++k) {
#pragma HLS PIPELINE II = 1
            const int8_t w = WR[n * NH + k];
            const spk_t s = SPK[k];
            ar += (s == 1) ? sw<9>(w) : (s == -1) ? sw<9>(-w) : sw<9>(0);
        }
        const inp_t inp = rsr<27>(sw<45>(shmul(ai, MI)), SI) + rsr<24>(sw<32>(shmul(ar, MR)), SR);
        bool h1, h2, h3;
        const mem_t m1 = sat24(sw<29>(rsr<25>(shmul(MEM[n], BETA[n]), 16) + inp), h1);
        const thr_t thr = VTH[n] + rsr<24>(shmul(AD[n], BA[n]), 16);
        const spk_t s = (m1 > thr) ? spk_t(1) : (m1 < -thr) ? spk_t(-1) : spk_t(0);
        const mem_t m2 = sat24(sw<26>(s == 1 ? sw<26>(m1 - thr) : s == -1 ? sw<26>(m1 + thr) : sw<26>(m1)), h2);
        const ad_t a2 = sat24(sw<25>(rsr<24>(shmul(AD[n], RHO[n]), 16) + (s != 0 ? 65536 : 0)), h3);
        ns += (uint32_t)h1 + (uint32_t)h2 + (uint32_t)h3;
        MEM[n] = m2;
        AD[n] = a2;
        SN[n] = s;
        np += (s == 1);
        nn += (s == -1);
        flm.add(m2);
        fla.add(a2);
    }
SC:
    for (int n = 0; n < NH; ++n) SPK[n] = SN[n];
RO:
    for (int j = 0; j < NE; ++j) {
#pragma HLS LOOP_FLATTEN off
        acce_t ae = 0;
    ROK:
        for (int n = 0; n < NH; ++n) {
#pragma HLS PIPELINE II = 1
            const int8_t w = WE[j * NH + n];
            const spk_t s = SN[n];
            ae += (s == 1) ? sw<9>(w) : (s == -1) ? sw<9>(-w) : sw<9>(0);
        }
        bool h;
        const oute_t o = sat24(sw<26>(rsr<25>(shmul(OUTE[j], BE[j]), 16) + rsr<20>(sw<32>(shmul(ae, MBE[j])), SE)), h);
        ns += (uint32_t)h;
        OUTE[j] = o;
        flo.add(o);
        e_hat[j] = o < 0 ? 0 : (int32_t)o;
    }
    n_sat += ns;
    npos = np;
    nneg = nn;
    fm = flm.q2;
    fa = fla.q2;
    fo = flo.q2;
}

void step(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out) {
    const uint32_t fl = read_u32(s_in);
    ob_t o[N_OBS];
UNP:
    for (int w = 0; w < N_OBS / 2; ++w) {
        const uint32_t v = read_u32(s_in);
        o[2 * w] = (int16_t)(uint16_t)(v & 0xFFFFu);
        o[2 * w + 1] = (int16_t)(uint16_t)(v >> 16);
    }
    const bool first = (fl & 1u) != 0;
    if (first) reset_state();
    feat_t x[NF];
    extract(o, first, x);
    Fl flx;
FX:
    for (int i = 0; i < NF; ++i) flx.add(x[i]);
    int32_t e_hat[NE];
    int np, nn;
    uint32_t fm, fa, fo;
    adapt(x, e_hat, np, nn, fm, fa, fo);
OUT_E:
    for (int j = 0; j < NE; ++j) put(s_out, (uint32_t)e_hat[j], false);
    put(s_out, (uint32_t)np, false);
    put(s_out, (uint32_t)nn, false);
    put(s_out, flx.q2, false);
    put(s_out, fm, false);
    put(s_out, fa, false);
    put(s_out, fo, true);
}
}  // namespace

void loco_adapter(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t cmd, uint32_t flags,
                  uint32_t* status) {
#pragma HLS INTERFACE axis port = s_in
#pragma HLS INTERFACE axis port = s_out
#pragma HLS INTERFACE s_axilite port = cmd bundle = CTRL
#pragma HLS INTERFACE s_axilite port = flags bundle = CTRL
#pragma HLS INTERFACE s_axilite port = status bundle = CTRL
#pragma HLS INTERFACE s_axilite port = return bundle = CTRL
#pragma HLS BIND_STORAGE variable = WI type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = WR type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = WE type = ram_1p impl = lutram
#pragma HLS BIND_STORAGE variable = MEM type = ram_1p impl = lutram
#pragma HLS BIND_STORAGE variable = AD type = ram_1p impl = lutram
#pragma HLS BIND_STORAGE variable = SPK type = ram_1p impl = lutram
#pragma HLS ARRAY_PARTITION variable = hdr complete
    (void)flags;
    switch (cmd) {
        case CMD_LOAD: load(s_in); break;
        case CMD_STEP: step(s_in, s_out); break;
        default: break;
    }
    *status = n_sat;
}
