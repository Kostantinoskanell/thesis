// I10 C-simulation testbench (g++ and Vitis C-sim / cosim): streams params.bin (LOAD) and frames.bin (STEP) of a
// vector directory (scripts/i10_vectors.py) through the IP and compares every output word with expected.bin
// (Python integer golden model). Build with -DI10_DENSE for dense_core, otherwise sstar_core (any I10_MODE).
// Usage: tb_i10 <tv_dir> [...]   exit 0 = bit-exact on every directory. Env TB_MAX_FRAMES=N limits the frames.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "i10_common.h"

#ifdef I10_DENSE
void dense_core(i10::wstream& s_in, i10::wstream& s_out, ap_uint<1> cmd);
#define DUT dense_core
static const int OUT_WORDS = 20;
#else
void sstar_core(i10::wstream& s_in, i10::wstream& s_out, ap_uint<1> cmd);
#define DUT sstar_core
static const int OUT_WORDS = 25;
#endif

static std::vector<uint32_t> slurp(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(2);
    }
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> b(n / 4);
    if (std::fread(b.data(), 4, b.size(), f) != b.size()) std::exit(2);
    std::fclose(f);
    return b;
}

int main(int argc, char** argv) {
    using namespace i10;
    int total_bad = 0;
    long total_frames = 0;
    for (int d = 1; d < argc; ++d) {
        const std::string tv = argv[d];
        auto P = slurp(tv + "/params.bin");
        auto F = slurp(tv + "/frames.bin");
        auto E = slurp(tv + "/expected.bin");
        wstream s_in, s_out;
        for (uint32_t w : P) s_in.write(word_t(w));
        DUT(s_in, s_out, CMD_LOAD);
        if (!s_in.empty()) {
            std::fprintf(stderr, "LOAD left %d words\n", (int)s_in.size());
            return 2;
        }
        const int n_file = (int)F[0];
        if ((long)F.size() != 1 + (long)n_file * IN_WORDS || (long)E.size() != (long)n_file * OUT_WORDS) {
            std::fprintf(stderr, "%s: vector sizes\n", tv.c_str());
            return 2;
        }
        int n_frames = n_file;
        if (const char* m = std::getenv("TB_MAX_FRAMES"))
            if (std::atoi(m) > 0 && std::atoi(m) < n_file) n_frames = std::atoi(m);
        int bad = 0, bad_frames = 0, act_eq = 0;
        for (int n = 0; n < n_frames; ++n) {
            for (int w = 0; w < IN_WORDS; ++w) s_in.write(word_t(F[1 + (size_t)n * IN_WORDS + w]));
            DUT(s_in, s_out, CMD_STEP);
            int fb = 0, ab = 0;
            for (int w = 0; w < OUT_WORDS; ++w) {
                const uint32_t got = (uint32_t)s_out.read();
                const uint32_t exp = E[(size_t)n * OUT_WORDS + w];
                if (got != exp) {
                    if (bad < 10)
                        std::fprintf(stderr, "[%s] frame %d word %d: got %u expected %u\n", tv.c_str(), n, w, got, exp);
                    ++bad;
                    ++fb;
                    if (w < N_ACT) ++ab;
                }
            }
            if (!s_in.empty() || !s_out.empty()) {
                std::fprintf(stderr, "stream not drained\n");
                return 2;
            }
            bad_frames += fb > 0;
            act_eq += ab == 0;
        }
        std::printf("[%s] %d frames x %d words: %d mismatching words, %d mismatching frames, action words equal %d/%d\n",
                    tv.c_str(), n_frames, OUT_WORDS, bad, bad_frames, act_eq, n_frames);
        total_bad += bad;
        total_frames += n_frames;
    }
    std::printf(total_bad ? "C-SIM FAIL (i10)\n" : "C-SIM PASS (i10, %ld frames, bit-exact with the Python integer model)\n",
                total_frames);
    return total_bad ? 1 : 0;
}
