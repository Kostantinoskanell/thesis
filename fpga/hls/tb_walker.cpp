// F5 C-simulation testbench of the walker IP: streams the exported parameters and closed-loop frames
// (scripts/f5_export_vectors.py) through walker_infer and compares every output word with the Python integer
// golden model (src/nmc/fpga/walker_int.py).
// Usage: tb_walker <tv_dir> [<tv_dir> ...]   (exit code 0 = bit-exact on every directory)
// Env TB_MAX_FRAMES=N limits every directory to its first N frames (C/RTL co-simulation subsets).
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "walker_infer.h"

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
    using namespace wlk;
    std::vector<std::string> dirs;
    for (int i = 1; i < argc; ++i) dirs.push_back(argv[i]);
    if (dirs.empty()) dirs.push_back("tv_walker/s0");
    int total_bad = 0;
    long total_frames = 0;
    for (const std::string& tv : dirs) {
        auto P = slurp(tv + "/params.bin");
        if (P.size() % 4 || u32(P.data()) != MAGIC) { std::fprintf(stderr, "%s: bad params.bin\n", tv.c_str()); return 2; }
        const int lutn = (int)u32(&P[4 * H_LUTN]);
        const size_t n_words = HDR_WORDS + 2 * N_ENC + lutn + 3 * N_H + N_O + N_ACT +
                               (N_O + N_ENC * N_H + 2 * N_H * N_H + N_H * N_O) / 4;
        if (P.size() != 4 * n_words) { std::fprintf(stderr, "%s: params.bin size %zu, expected %zu\n", tv.c_str(), P.size(), 4 * n_words); return 2; }
        hls::stream<axis_word> s_in, s_out;
        for (size_t i = 0; i < n_words; ++i) put(s_in, u32(&P[4 * i]), i + 1 == n_words);
        uint32_t status = 0;
        walker_infer(s_in, s_out, CMD_LOAD, 0, &status);
        if (!s_in.empty()) { std::fprintf(stderr, "LOAD left %zu words\n", s_in.size()); return 2; }

        auto F = slurp(tv + "/frames.bin");
        auto E = slurp(tv + "/expected.bin");
        const int n_file = (int)u32(F.data());
        int n_frames = n_file;
        if (const char* m = std::getenv("TB_MAX_FRAMES"))
            if (std::atoi(m) > 0 && std::atoi(m) < n_file) n_frames = std::atoi(m);
        if ((int)F.size() != 4 + 4 * n_file * STEP_IN_WORDS || (int)E.size() != 4 * n_file * OUT_WORDS) {
            std::fprintf(stderr, "%s: vector sizes\n", tv.c_str());
            return 2;
        }
        int bad = 0, bad_frames = 0, act_equal = 0, eps = 0;
        for (int n = 0; n < n_frames; ++n) {
            const uint8_t* fr = &F[4 + 4 * (size_t)n * STEP_IN_WORDS];
            eps += (u32(fr) & 1u) ? 1 : 0;
            for (int w = 0; w < STEP_IN_WORDS; ++w) put(s_in, u32(fr + 4 * w), w + 1 == STEP_IN_WORDS);
            walker_infer(s_in, s_out, CMD_STEP, 0, &status);
            int fb = 0, ab = 0;
            for (int w = 0; w < OUT_WORDS; ++w) {
                axis_word o = s_out.read();
                const uint32_t exp = u32(&E[4 * ((size_t)n * OUT_WORDS + w)]);
                if ((uint32_t)o.data != exp) {
                    if (bad < 10)
                        std::fprintf(stderr, "[%s] frame %d word %d: got %u expected %u\n", tv.c_str(), n, w,
                                     (uint32_t)o.data, exp);
                    ++bad;
                    ++fb;
                    if (w < N_ACT) ++ab;
                }
                if ((w == OUT_WORDS - 1) != (bool)o.last) { std::fprintf(stderr, "TLAST misplaced\n"); ++bad; }
            }
            if (!s_in.empty() || !s_out.empty()) { std::fprintf(stderr, "stream not drained\n"); return 2; }
            bad_frames += fb > 0;
            act_equal += ab == 0;
        }
        std::printf("[%s] %d frames (%d episodes) x %d words: %d mismatching words, %d mismatching frames, "
                    "action words equal %d/%d, saturations %u\n",
                    tv.c_str(), n_frames, eps, OUT_WORDS, bad, bad_frames, act_equal, n_frames, status);
        total_bad += bad;
        total_frames += n_frames;
    }
    std::printf(total_bad ? "C-SIM FAIL (walker)\n"
                          : "C-SIM PASS (walker, %ld frames, bit-exact with the Python integer golden model)\n",
                total_frames);
#ifdef SNN_RANGE
    total_bad += snnt::range_report(stdout);
#endif
    return total_bad ? 1 : 0;
}
