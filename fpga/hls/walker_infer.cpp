// F5 -- spiking walker IP (see walker_infer.h), bit-exact with src/nmc/fpga/walker_int.py.
//
// Area-first architecture (the walker runs at 50 Hz: a 20 ms budget, so latency is not critical):
//   * ONE multiplier for the whole STEP datapath (|obs - C| x K of the Gaussian encoder, 480 per tick, and the
//     12 decoder products DACC x MD). Everything else is add / subtract / compare / shift:
//       - synaptic layers are event-driven: for every spike of the presynaptic layer, one weight row is added
//         to the accumulators, LANES = 4 int8 weights per 32-bit memory word per cycle;
//       - the leaks d_c = 0.5 and d_v = 0.75 are rsr(x, 1) and rsr(x + 2x, 2);
//       - the decoder's spike-count x int8 weight products are accumulated as additions per output spike.
//   * weights in BRAM as 32-bit words (4 int8 each); small per-neuron arrays in LUTRAM.
//   * the encoder current exp(-z^2/2) is recomputed in every tick from obs (a 15-bit ROM-like LUT in BRAM)
//     instead of being stored (no 480-entry current buffer).
// Dataflow per CMD_STEP: unpack obs -> for t < T: [encoder IF tick -> spike list] -> 4 x [event-driven accumulate
// -> LIF update -> spike list] -> decoder sums -> ACT = rsr(DACC MD + BD, SD) -> output frame.
#include "walker_infer.h"

#include <cstdint>

namespace {
using namespace wlk;
using namespace wlkt;
using snnt::i64;
using snnt::rsr;
using snnt::sh_t;
using snnt::shl;

// ---------------------------------------------------------------- parameters
static int32_t hdr[HDR_WORDS];
static c_t Cc[N_ENC];
static k_t Kc[N_ENC];
static ae_t LUT[LUT_MAX];
static bias_t B0[N_H], B1[N_H], B2[N_H], B3[N_O];
static bd_t BD[N_ACT];
static int8_t WD[N_O];
static uint32_t W0[N_ENC * NW_H];
static uint32_t W1[N_H * NW_H];
static uint32_t W2[N_H * NW_H];
static uint32_t W3[N_H * NW_O];
// ---------------------------------------------------------------- carried state
static venc_t V[N_ENC];
static cur_t CUR0[N_H], CUR1[N_H], CUR2[N_H], CUR3[N_O];
static volt_t VOLT0[N_H], VOLT1[N_H], VOLT2[N_H], VOLT3[N_O];
static bool SPK0[N_H], SPK1[N_H], SPK2[N_H], SPK3[N_O];
static uint32_t n_sat = 0;

// saturate to `bits` (run time, <= WO); hit = a saturation happened (counted per loop, added to n_sat after it,
// so no 32-bit counter sits on the II = 1 recurrence)
template <int WO, class X> inline sw<WO> sat_bits(const X& x, sh_t bits, bool& hit) {
    const sw<WO + 1> hi = shl<WO + 1>(1, (sh_t)(bits - 1)) - 1;
    const sw<WO + 1> lo = -hi - 1;
    hit = (x > hi) || (x < lo);
    if (x > hi) return sw<WO>(hi);
    if (x < lo) return sw<WO>(lo);
    return sw<WO>(x);
}
inline uint32_t u32(int64_t x) { return (uint32_t)(uint64_t)x; }
inline uint32_t read_u32(hls::stream<axis_word>& s) { return (uint32_t)s.read().data; }
inline void put(hls::stream<axis_word>& s, uint32_t v, bool last) {
    axis_word w;
    w.data = v;
    w.last = last;
    s.write(w);
}
inline int8_t byte_of(uint32_t w, int l) { return (int8_t)(uint8_t)((w >> (8 * l)) & 0xFFu); }

#ifndef __SYNTHESIS__
void walker_hdr_domain() {
    const int32_t* h = hdr;
    SNN_DOMAIN((uint32_t)h[H_MAGIC] == MAGIC, "magic");
    SNN_DOMAIN(h[H_T] >= 1 && h[H_T] <= T_MAX, "T 1..4");
    SNN_DOMAIN(h[H_M] >= 0 && h[H_M] <= 6, "M 0..6");
    SNN_DOMAIN(h[H_FZ] >= 4 && h[H_FZ] <= 10 && h[H_FE] >= 8 && h[H_FE] <= 14, "FZ 4..10, FE 8..14");
    SNN_DOMAIN(h[H_SK] >= 1 && h[H_SK] <= 40, "SK 1..40");
    SNN_DOMAIN(h[H_LUTN] >= 1 && h[H_LUTN] <= LUT_MAX, "LUTN 1..2048");
    SNN_DOMAIN(h[H_THE] > 0 && h[H_THE] < (1 << h[H_FE]), "0 < THE < 2^FE");
    SNN_DOMAIN(h[H_CUR_BITS] >= 8 && h[H_CUR_BITS] <= 18 && h[H_VOLT_BITS] >= 8 && h[H_VOLT_BITS] <= 18,
               "CUR_BITS, VOLT_BITS 8..18");
    for (int k = 0; k < 4; ++k)
        SNN_DOMAIN(h[H_TH0 + k] > 0 && h[H_TH0 + k] < (1 << (h[H_VOLT_BITS] - 1)), "0 < TH < 2^(VOLT_BITS-1)");
    SNN_DOMAIN(h[H_VENC_BITS] >= h[H_FE] + 1 && h[H_VENC_BITS] <= 20, "VENC_BITS FE+1..20");
    SNN_DOMAIN(h[H_MD] > 0 && h[H_MD] < (1 << 24), "0 < MD < 2^24");
    SNN_DOMAIN(h[H_SD] >= 1 && h[H_SD] <= 40, "SD 1..40");
    SNN_DOMAIN(h[H_FA] >= 0 && h[H_FA] <= 14, "FA 0..14");
}
#endif

template <int N> void load_bias(hls::stream<axis_word>& s, bias_t B[N]) {
    for (int j = 0; j < N; ++j) {
#pragma HLS PIPELINE II = 1
        const int32_t v = (int32_t)read_u32(s);
        SNN_DOMAIN(v > -(1 << (hdr[H_CUR_BITS] - 2)) && v < (1 << (hdr[H_CUR_BITS] - 2)), "|B| < 2^(CUR_BITS-2)");
        B[j] = v;
    }
}
template <int N> void load_words(hls::stream<axis_word>& s, uint32_t W[N]) {
    for (int i = 0; i < N; ++i) {
#pragma HLS PIPELINE II = 1
        W[i] = read_u32(s);
    }
}

void load(hls::stream<axis_word>& s) {
    for (int i = 0; i < HDR_WORDS; ++i) hdr[i] = (int32_t)read_u32(s);
#ifndef __SYNTHESIS__
    walker_hdr_domain();
#endif
    for (int n = 0; n < N_ENC; ++n) {
#pragma HLS PIPELINE II = 1
        const int32_t v = (int32_t)read_u32(s);
        SNN_DOMAIN(v > -(1 << 16) && v < (1 << 16), "|C| < 2^16");
        Cc[n] = v;
    }
    for (int n = 0; n < N_ENC; ++n) {
#pragma HLS PIPELINE II = 1
        const uint32_t v = read_u32(s);
        SNN_DOMAIN(v < (1u << 24), "K < 2^24");
        Kc[n] = v;
    }
    const int lutn = hdr[H_LUTN];
    for (int j = 0; j < lutn; ++j) {
#pragma HLS LOOP_TRIPCOUNT min = 1280 max = 2048
#pragma HLS PIPELINE II = 1
        const uint32_t v = read_u32(s);
        SNN_DOMAIN(v <= (1u << hdr[H_FE]), "LUT <= 2^FE");
        LUT[j] = v;
    }
    load_bias<N_H>(s, B0);
    load_bias<N_H>(s, B1);
    load_bias<N_H>(s, B2);
    load_bias<N_O>(s, B3);
    for (int a = 0; a < N_ACT; ++a) {
        const int32_t v = (int32_t)read_u32(s);
        BD[a] = v;  // int32 word: |BD| < 2^31 by construction
    }
    for (int w = 0; w < N_O / 4; ++w) {
#pragma HLS PIPELINE II = 1
        const uint32_t v = read_u32(s);
        for (int l = 0; l < 4; ++l) WD[4 * w + l] = byte_of(v, l);
    }
    load_words<N_ENC * NW_H>(s, W0);
    load_words<N_H * NW_H>(s, W1);
    load_words<N_H * NW_H>(s, W2);
    load_words<N_H * NW_O>(s, W3);
    n_sat = 0;
}

// Fletcher checksum sum_j (N - j) x_j mod 2^32 of a state array, computed with two independent running sums
// (no add chain per cycle): q2 += q1 (before the update), q1 += x_j  =>  q2 = sum_j (N - 1 - j) x_j, and the
// checksum is q2 + q1 (Python: walker_int.fletcher, the s2 of s1 += x; s2 += s1).
struct Fl {
    uint32_t q1, q2;
};
inline void fl_add(Fl& f, int64_t x) {
    f.q2 += f.q1;
    f.q1 += u32(x);
}
inline uint32_t fl_val(const Fl& f) { return f.q2 + f.q1; }

// event-driven synaptic accumulation: acc[j] = sum over presynaptic spikes i of W[i][j]
template <int NW>
void accumulate(const uint32_t* W, const nidx_t* list, int n_ev, acc_t acc[NW * LANES]) {
    for (int w = 0; w < NW; ++w) {
#pragma HLS PIPELINE II = 1
        for (int l = 0; l < LANES; ++l) acc[LANES * w + l] = 0;
    }
    for (int e = 0; e < n_ev; ++e) {
#pragma HLS LOOP_TRIPCOUNT min = 0 max = 480 avg = 10
        const int base = (int)list[e] * NW;
        for (int w = 0; w < NW; ++w) {
#pragma HLS PIPELINE II = 1
            const uint32_t word = W[base + w];
            for (int l = 0; l < LANES; ++l) {
#pragma HLS UNROLL
                acc[LANES * w + l] = acc[LANES * w + l] + byte_of(word, l);
            }
        }
    }
}

// one LIF layer tick (current-based, hard reset): returns #spikes and writes their indices to out; for the
// output layer (is_out) also accumulates the decoder sums dacc[a] += sum of WD[j] over the spiking neurons j of
// action a (summed over the T ticks = sum_p cnt_p WD[a][p], no multiplier). The per-action partial sum is kept in
// a register and written once per 10 neurons (no read-modify-write of dacc inside the II = 1 pipeline).
template <int N>
int lif_tick(bool zero, const acc_t acc[N], const bias_t B[N], cur_t CUR[N], volt_t VOLT[N], bool SPK[N],
             th_t TH, sh_t M, sh_t cb, sh_t vb, uint32_t& chk_c, uint32_t& chk_v, nidx_t out[N], bool is_out,
             dacc_t dacc[N_ACT]) {
    int n = 0;
    int a = 0, p = 0;
    int ns = 0;
    dacc_t run = 0;
    Fl fc = {0, 0}, fv = {0, 0};
    for (int j = 0; j < N; ++j) {
#pragma HLS PIPELINE II = 1
        cur_t c0 = CUR[j];
        volt_t v0 = VOLT[j];
        bool s0 = SPK[j];
        if (zero) {
            c0 = 0;
            v0 = 0;
            s0 = false;
        }
        const curp_t cp = rsr<18>(c0, 1) + shl<23>(acc[j], M) + B[j];
        bool hc, hv;
        const cur_t c = sat_bits<18>(cp, cb, hc);
        voltp_t vp = c;
        if (!s0) vp = rsr<19>(sw<20>(v0) + shl<20>(v0, 1), 2) + c;
        const volt_t v = sat_bits<18>(vp, vb, hv);
        ns += (int)hc + (int)hv;
        const bool s = v > TH;
        CUR[j] = c;
        VOLT[j] = v;
        SPK[j] = s;
        if (s) out[n++] = j;
        if (is_out) {
            const dacc_t r = s ? dacc_t(run + WD[j]) : run;
            if (p == OUT_POP - 1) {
                dacc[a] = dacc[a] + r;
                run = 0;
                p = 0;
                ++a;
            } else {
                run = r;
                ++p;
            }
        }
        fl_add(fc, i64(c));
        fl_add(fv, i64(v));
    }
    chk_c = fl_val(fc);
    chk_v = fl_val(fv);
    n_sat += (uint32_t)ns;
    return n;
}

void step(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out) {
    const bool new_ep = (read_u32(s_in) & 1u) != 0;
    obs_t obs[N_OBS];
    for (int w = 0; w < N_OBS / 2; ++w) {
#pragma HLS PIPELINE II = 1
        const uint32_t v = read_u32(s_in);
        obs[2 * w] = (int16_t)(v & 0xFFFFu);
        obs[2 * w + 1] = (int16_t)(v >> 16);
    }
    const int T = hdr[H_T];
    const sh_t SK = hdr[H_SK], M = hdr[H_M], cb = hdr[H_CUR_BITS], vb = hdr[H_VOLT_BITS], SD = hdr[H_SD];
    const lidx_t lutn_m1 = hdr[H_LUTN] - 1;
    const venc_t THE = hdr[H_THE];
    const venc_t VMAX = (uint32_t)((1u << hdr[H_VENC_BITS]) - 1u);
    const venc_t VMT = VMAX - THE;
    const md_t MD = hdr[H_MD];

    nidx_t le[N_ENC];
    nidx_t lh[N_H];
    nidx_t lo[N_H];
    acc_t acc[N_H];
#pragma HLS ARRAY_PARTITION variable = acc cyclic factor = 4
#pragma HLS BIND_STORAGE variable = lh type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = lo type = ram_2p impl = lutram
    dacc_t dacc[N_ACT];
#pragma HLS ARRAY_PARTITION variable = dacc complete
    for (int a = 0; a < N_ACT; ++a) dacc[a] = 0;
    uint32_t tot[5] = {0, 0, 0, 0, 0};
    Fl fV = {0, 0};
    uint32_t chk[8];  // CUR0, VOLT0, ..., CUR3, VOLT3 of the last tick

    for (int t = 0; t < T; ++t) {
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 2
        const bool zero = new_ep && t == 0;
        const bool last = t == T - 1;
        // ---- encoder: ae = LUT[min(rsr(|obs_i - C_n| K_n, SK), LUTN - 1)], IF neuron with soft reset
        int ne = 0, nse = 0;
        // n = 10 i + p: nested loops over inputs i and fields p (flattened by HLS into one II = 1 pipeline)
        for (int i = 0; i < N_OBS; ++i)
        for (int p = 0; p < N_FIELD; ++p) {
#pragma HLS PIPELINE II = 1
            const int n = N_FIELD * i + p;
            const sw<18> d = obs[i] - Cc[n];
            dabs_t ad;
            if (d < 0) ad = -d; else ad = d;
            const uw<41> prod = ad * Kc[n];
            const sw<42> zq = rsr<42>(prod, SK);
            lidx_t idx;
            if (zq > lutn_m1) idx = lutn_m1; else idx = zq;
            venc_t v0 = V[n];
            if (zero) v0 = 0;
            // v = min(v0 + ae, VMAX); fire = v > THE; v -= fire THE. VMAX > THE, so fire == (vp > THE), and
            // the subtraction and the saturation are evaluated in parallel (same integers, shorter path)
            const vencp_t vp = v0 + LUT[idx];
            const bool fire = vp > THE;
            const bool satv = vp > VMAX;
            const sw<22> vd = vp - THE;  // used only when fire (vp > THE): then 0 < vd < 2^20
            venc_t v;
            if (satv) ++nse;
            if (fire) {
                le[ne++] = n;
                if (satv) v = VMT; else v = vd;
            } else {
                v = vp;
            }
            V[n] = v;
            if (last) fl_add(fV, i64(v));
        }
        tot[0] += (uint32_t)ne;
        n_sat += (uint32_t)nse;
        // ---- L0 .. L3
        accumulate<NW_H>(W0, le, ne, acc);
        int n0 = lif_tick<N_H>(zero, acc, B0, CUR0, VOLT0, SPK0, (th_t)hdr[H_TH0], M, cb, vb, chk[0], chk[1],
                               lh, false, dacc);
        tot[1] += (uint32_t)n0;
        accumulate<NW_H>(W1, lh, n0, acc);
        int n1 = lif_tick<N_H>(zero, acc, B1, CUR1, VOLT1, SPK1, (th_t)hdr[H_TH1], M, cb, vb, chk[2], chk[3],
                               lo, false, dacc);
        tot[2] += (uint32_t)n1;
        accumulate<NW_H>(W2, lo, n1, acc);
        int n2 = lif_tick<N_H>(zero, acc, B2, CUR2, VOLT2, SPK2, (th_t)hdr[H_TH2], M, cb, vb, chk[4], chk[5],
                               lh, false, dacc);
        tot[3] += (uint32_t)n2;
        accumulate<NW_O>(W3, lh, n2, acc);
        int n3 = lif_tick<N_O>(zero, acc, B3, CUR3, VOLT3, SPK3, (th_t)hdr[H_TH3], M, cb, vb, chk[6], chk[7],
                               lo, true, dacc);
        tot[4] += (uint32_t)n3;
    }
    // ---- decoder output: ACT = sat16(rsr(DACC MD + BD, SD))
    for (int a = 0; a < N_ACT; ++a) {
#pragma HLS PIPELINE II = 1
        const dprod_t pr = dacc[a] * MD + BD[a];
        bool ha;
        const act_t act = sat_bits<16>(rsr<40>(pr, SD), 16, ha);
        if (ha) ++n_sat;
        put(s_out, u32(i64(act)), false);
    }
    for (int k = 0; k < 5; ++k) put(s_out, tot[k], false);
    put(s_out, fl_val(fV), false);
    for (int k = 0; k < 8; ++k) put(s_out, chk[k], k == 7);
}
}  // namespace

void walker_infer(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t cmd, uint32_t flags,
                  uint32_t* status) {
#pragma HLS INTERFACE axis port = s_in
#pragma HLS INTERFACE axis port = s_out
#pragma HLS INTERFACE s_axilite port = cmd bundle = CTRL
#pragma HLS INTERFACE s_axilite port = flags bundle = CTRL
#pragma HLS INTERFACE s_axilite port = status bundle = CTRL
#pragma HLS INTERFACE s_axilite port = return bundle = CTRL
#ifdef WALKER_URAM
    // UltraScale+ with UltraRAM (K26 / KV260): the four weight memories (27,392 x 32 bit) in URAM instead of BRAM.
    // Same accesses, same numerics (scheduling only).
#pragma HLS BIND_STORAGE variable = W0 type = ram_1p impl = uram
#pragma HLS BIND_STORAGE variable = W1 type = ram_1p impl = uram
#pragma HLS BIND_STORAGE variable = W2 type = ram_1p impl = uram
#pragma HLS BIND_STORAGE variable = W3 type = ram_1p impl = uram
#else
#pragma HLS BIND_STORAGE variable = W0 type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = W1 type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = W2 type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = W3 type = ram_1p impl = bram
#endif
#pragma HLS BIND_STORAGE variable = LUT type = ram_1p impl = bram
#pragma HLS BIND_STORAGE variable = CUR0 type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = CUR1 type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = CUR2 type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = CUR3 type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = VOLT0 type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = VOLT1 type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = VOLT2 type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = VOLT3 type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = B0 type = ram_1p impl = lutram
#pragma HLS BIND_STORAGE variable = B1 type = ram_1p impl = lutram
#pragma HLS BIND_STORAGE variable = B2 type = ram_1p impl = lutram
#pragma HLS BIND_STORAGE variable = B3 type = ram_1p impl = lutram
    (void)flags;
#pragma HLS ARRAY_PARTITION variable = hdr complete
    switch (cmd) {
        case CMD_LOAD: load(s_in); break;
        case CMD_STEP: step(s_in, s_out); break;
        default: break;
    }
    *status = n_sat;
}
