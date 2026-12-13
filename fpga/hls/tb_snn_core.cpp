// C-simulation testbench: streams the exported parameters and frames (scripts/f1_export_vectors.py)
// through snn_core and compares every output word with the Python golden model's expected words.
// Usage: tb_snn_core <tv_dir>   (exit code 0 = bit-exact)
// Build with -DTB_INFER to drive the inference-only top snn_infer (no e-prop pass).
// Env TB_MAX_FRAMES=N limits every pass to the first N frames (C/RTL co-simulation subsets).
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "snn_core.h"
#ifdef TB_INFER
#include "snn_infer.h"
#define DUT snn_infer
#else
#define DUT snn_core
#endif

static std::vector<uint8_t> slurp(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> b(n);
    if (std::fread(b.data(), 1, n, f) != (size_t)n) { std::exit(2); }
    std::fclose(f);
    return b;
}
static uint32_t u32(const uint8_t* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); }
static void put(hls::stream<axis_word>& s, uint32_t v, bool last = false) {
    axis_word w;
    w.data = v;
    w.last = last;
    s.write(w);
}

int main(int argc, char** argv) {
    const std::string tv = argc > 1 ? argv[1] : "tv";
    using namespace snn;
    // ---- load parameters
    auto P = slurp(tv + "/params.bin");
    const size_t n_hdr = HDR_WORDS * 4, n_per = 8 * N_H * 4;
    const size_t n_w = (size_t)N_H * N_IN + (size_t)N_H * N_H + (size_t)N_H * N_OUT;
    if (P.size() != n_hdr + n_per + n_w) { std::fprintf(stderr, "params.bin size %zu\n", P.size()); return 2; }
    if (u32(P.data()) != 0x534E4E32u) { std::fprintf(stderr, "bad magic\n"); return 2; }
    hls::stream<axis_word> s_in, s_out;
    for (size_t i = 0; i < (n_hdr + n_per) / 4; ++i) put(s_in, u32(&P[4 * i]));
    std::vector<uint8_t> wb(P.begin() + n_hdr + n_per, P.end());
    while (wb.size() % 4) wb.push_back(0);
    for (size_t i = 0; i < wb.size() / 4; ++i) put(s_in, u32(&wb[4 * i]), i + 1 == wb.size() / 4);
    uint32_t status = 0;
    DUT(s_in, s_out, CMD_LOAD, 0, &status);
    if (!s_in.empty()) { std::fprintf(stderr, "LOAD left %zu words\n", s_in.size()); return 2; }

    // ---- frames
    auto F = slurp(tv + "/frames.bin");
    const int n_file = (int)u32(F.data());
    int n_frames = n_file;
    if (const char* m = std::getenv("TB_MAX_FRAMES"))
        if (std::atoi(m) > 0 && std::atoi(m) < n_file) n_frames = std::atoi(m);
    std::printf("frames: %d of %d in %s\n", n_frames, n_file, tv.c_str());
    const int FW = 1 + N_DIRECT + N_RAY;
    int total_bad = 0;
    for (int mode = 0; mode < 2; ++mode) {
        const char* name = mode ? "ta" : "frozen";
        auto E = slurp(tv + "/expected_" + name + ".bin");
        if ((int)E.size() != n_file * OUT_WORDS * 4) { std::fprintf(stderr, "expected size\n"); return 2; }
        DUT(s_in, s_out, CMD_TA_RESET, 0, &status);
        int bad = 0, bad_frames = 0, agree_action = 0;
        for (int n = 0; n < n_frames; ++n) {
            const uint8_t* fr = &F[4 + 4 * (size_t)n * FW];
            int32_t v[1 + N_DIRECT + N_RAY];
            for (int i = 0; i < FW; ++i) v[i] = (int32_t)u32(fr + 4 * i);
            put(s_in, (uint32_t)v[0]);
            for (int w = 0; w < 11; ++w) {
                uint32_t x = 0;
                for (int b = 0; b < 4; ++b)
                    if (4 * w + b < N_DIRECT) x |= (uint32_t)(v[1 + 4 * w + b] & 0xFF) << (8 * b);
                put(s_in, x);
            }
            for (int w = 0; w < 16; ++w)
                put(s_in, (uint32_t)(v[1 + N_DIRECT + 2 * w] & 0xFFFF) | ((uint32_t)(v[2 + N_DIRECT + 2 * w] & 0xFFFF) << 16),
                    w == 15);
            DUT(s_in, s_out, CMD_STEP, mode ? 1u : 0u, &status);
            int fb = 0;
            for (int w = 0; w < OUT_WORDS; ++w) {
                axis_word o = s_out.read();
                uint32_t exp = u32(&E[4 * ((size_t)n * OUT_WORDS + w)]);
                if ((uint32_t)o.data != exp) {
                    if (bad < 10) std::fprintf(stderr, "[%s] frame %d word %d: got %u expected %u\n", name, n, w,
                                               (uint32_t)o.data, exp);
                    ++bad;
                    ++fb;
                }
                if (w == 24 && (uint32_t)o.data == exp) ++agree_action;
                if ((w == OUT_WORDS - 1) != (bool)o.last) { std::fprintf(stderr, "TLAST misplaced\n"); ++bad; }
            }
            bad_frames += fb > 0;
        }
        std::printf("[%s] %d frames x %d words: %d mismatching words, %d mismatching frames, actions equal %d/%d, "
                    "saturations %u\n", name, n_frames, OUT_WORDS, bad, bad_frames, agree_action, n_frames, status);
        total_bad += bad;
    }
    // ---- e-prop: STEP then LEARN (third factor from the "ARM" = lout.bin) on every frame
#ifndef TB_INFER
    {
        FILE* fe = std::fopen((tv + "/eprop.bin").c_str(), "rb");
        if (fe) {
            std::fclose(fe);
            auto EP = slurp(tv + "/eprop.bin");
            auto L = slurp(tv + "/lout.bin");
            auto E = slurp(tv + "/expected_eprop.bin");
            const int EW = OUT_WORDS + 2;
            if ((int)E.size() != n_file * EW * 4 || (int)L.size() != n_file * 16) {
                std::fprintf(stderr, "e-prop vector sizes\n");
                return 2;
            }
            DUT(s_in, s_out, CMD_TA_RESET, 0, &status);
            for (size_t i = 0; i < EP.size() / 4; ++i) put(s_in, u32(&EP[4 * i]), i + 1 == EP.size() / 4);
            snn_core(s_in, s_out, CMD_EP_LOAD, 0, &status);
            if (!s_in.empty()) { std::fprintf(stderr, "EP_LOAD left %zu words\n", s_in.size()); return 2; }
            int bad = 0, bad_frames = 0;
            for (int n = 0; n < n_frames; ++n) {
                const uint8_t* fr = &F[4 + 4 * (size_t)n * FW];
                int32_t v[1 + N_DIRECT + N_RAY];
                for (int i = 0; i < FW; ++i) v[i] = (int32_t)u32(fr + 4 * i);
                put(s_in, (uint32_t)v[0]);
                for (int w = 0; w < 11; ++w) {
                    uint32_t x = 0;
                    for (int b = 0; b < 4; ++b)
                        if (4 * w + b < N_DIRECT) x |= (uint32_t)(v[1 + 4 * w + b] & 0xFF) << (8 * b);
                    put(s_in, x);
                }
                for (int w = 0; w < 16; ++w)
                    put(s_in, (uint32_t)(v[1 + N_DIRECT + 2 * w] & 0xFFFF) |
                                  ((uint32_t)(v[2 + N_DIRECT + 2 * w] & 0xFFFF) << 16), w == 15);
                DUT(s_in, s_out, CMD_STEP, 0u, &status);
                for (int k = 0; k < 4; ++k) put(s_in, u32(&L[16 * (size_t)n + 4 * k]), k == 3);
                snn_core(s_in, s_out, CMD_LEARN, 0u, &status);
                int fb = 0;
                for (int w = 0; w < EW; ++w) {
                    axis_word o = s_out.read();
                    uint32_t exp = u32(&E[4 * ((size_t)n * EW + w)]);
                    if ((uint32_t)o.data != exp) {
                        if (bad < 10) std::fprintf(stderr, "[eprop] frame %d word %d: got %u expected %u\n", n, w,
                                                   (uint32_t)o.data, exp);
                        ++bad; ++fb;
                    }
                }
                bad_frames += fb > 0;
            }
            std::printf("[eprop] %d frames x %d words (STEP + LEARN, shadow-weight checksums): %d mismatching words, "
                        "%d mismatching frames\n", n_frames, EW, bad, bad_frames);
            total_bad += bad;
        }
    }
#endif
    std::printf(total_bad ? "C-SIM FAIL\n" : "C-SIM PASS (bit-exact with the Python golden model)\n");
#ifdef SNN_RANGE
    total_bad += snnt::range_report(stdout);
#endif
    return total_bad ? 1 : 0;
}
