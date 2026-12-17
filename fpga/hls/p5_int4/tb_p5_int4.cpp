// Bit-exact C-simulation testbench for P5-FPGA-int4 (`sstar_int4_core`).
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "p5_int4_common.h"

void sstar_int4_core(p5i4::wstream& s_in, p5i4::wstream& s_out, ap_uint<1> cmd);
static const int OUT_WORDS = 25;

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
    using namespace p5i4;
    int total_bad = 0;
    long total_frames = 0;
    for (int d = 1; d < argc; ++d) {
        const std::string tv = argv[d];
        auto P = slurp(tv + "/params.bin");
        auto F = slurp(tv + "/frames.bin");
        auto E = slurp(tv + "/expected.bin");
        wstream s_in, s_out;
        for (uint32_t w : P) s_in.write(word_t(w));
        sstar_int4_core(s_in, s_out, CMD_LOAD);
        if (!s_in.empty()) {
            std::fprintf(stderr, "LOAD left %d words\n", (int)s_in.size());
            return 2;
        }
        const int n_file = (int)F[0];
        int bad = 0, bad_frames = 0;
        for (int n = 0; n < n_file; ++n) {
            for (int w = 0; w < IN_WORDS; ++w) s_in.write(word_t(F[1 + (size_t)n * IN_WORDS + w]));
            sstar_int4_core(s_in, s_out, CMD_STEP);
            int fb = 0;
            for (int w = 0; w < OUT_WORDS; ++w) {
                const uint32_t got = (uint32_t)s_out.read();
                const uint32_t exp = E[(size_t)n * OUT_WORDS + w];
                if (got != exp) {
                    if (bad < 10)
                        std::fprintf(stderr, "[%s] frame %d word %d: got %u expected %u\n", tv.c_str(), n, w, got, exp);
                    ++bad;
                    ++fb;
                }
            }
            bad_frames += fb > 0;
        }
        std::printf("[%s] %d frames x %d words: %d mismatching words, %d mismatching frames\n",
                    tv.c_str(), n_file, OUT_WORDS, bad, bad_frames);
        total_bad += bad;
        total_frames += n_file;
    }
    std::printf(total_bad ? "C-SIM FAIL (p5_int4)\n" : "C-SIM PASS (p5_int4, %ld frames, BIT-EXACT!)\n", total_frames);
    return total_bad ? 1 : 0;
}
