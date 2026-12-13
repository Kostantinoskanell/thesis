// F2 C-simulation testbench: forward core + plasticity engine (snn_system) on the vector sets
// written by scripts/f2_export_vectors.py. Per decision: forward STEP (core, ThreshAdapt off),
// then PE_LEARN with the recorded third factor; every output word (31 forward + 7 engine) is
// compared with the Python golden model. Learned weights and thresholds feed back into the
// next STEP, so one wrong bit anywhere propagates to later words.
// Usage: tb_plast_engine <set_dir> [<set_dir> ...]   (exit code 0 = bit-exact)
// Env TB_MAX_FRAMES=N limits each set to its first N decisions (C/RTL co-simulation subsets).
// F4: unless built with -DSNN_DIAG, the IP returns 0 in the two diagnostic words chk_W0 / chk_W2; in C-sim the
// testbench then compares the golden words with snn_system_diag_checksums() (recomputed from the shared
// memories after the LEARN); in C/RTL co-simulation (__RTL_SIMULATION__) the RTL's memories are not visible,
// so those two words are not compared (counted and reported). All other words are compared in every build.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "snn_system.h"

static std::vector<uint8_t> slurp(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> b(n);
    if (std::fread(b.data(), 1, n, f) != (size_t)n) std::exit(2);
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
static void put_file(hls::stream<axis_word>& s, const std::vector<uint8_t>& b) {
    std::vector<uint8_t> w(b);
    while (w.size() % 4) w.push_back(0);
    for (size_t i = 0; i < w.size() / 4; ++i) put(s, u32(&w[4 * i]), i + 1 == w.size() / 4);
}

static int run_set(const std::string& dir) {
    using namespace snn;
    hls::stream<axis_word> s_in, s_out;
    uint32_t status = 0;
    // ---- forward-core LOAD, then engine PE_LOAD (anchors from the loaded weights)
    auto P = slurp(dir + "/params.bin");
    if (u32(P.data()) != 0x534E4E32u) { std::fprintf(stderr, "bad params magic\n"); return 2; }
    put_file(s_in, P);
    snn_system(s_in, s_out, UNIT_CORE, CMD_LOAD, 0, &status);
    auto E = slurp(dir + "/pe.bin");
    if (u32(E.data()) != pe::PE_MAGIC) { std::fprintf(stderr, "bad pe magic\n"); return 2; }
    put_file(s_in, E);
    snn_system(s_in, s_out, UNIT_PE, pe::PE_LOAD, 0, &status);
    if (!s_in.empty()) { std::fprintf(stderr, "LOAD left %zu words\n", s_in.size()); return 2; }
    const uint32_t pe_flags = u32(slurp(dir + "/cfg.bin").data());

    auto F = slurp(dir + "/frames.bin");
    const int n_file = (int)u32(F.data());
    int n_frames = n_file;
    if (const char* m = std::getenv("TB_MAX_FRAMES"))
        if (std::atoi(m) > 0 && std::atoi(m) < n_file) n_frames = std::atoi(m);
    const int FW = 1 + N_DIRECT + N_RAY;
    auto L = slurp(dir + "/lout.bin");
    auto X = slurp(dir + "/expected.bin");
    const int EW = OUT_WORDS + pe::PE_OUT_WORDS;
    if ((int)X.size() != n_file * EW * 4 || (int)L.size() != n_file * 16) {
        std::fprintf(stderr, "vector sizes\n");
        return 2;
    }
    int bad = 0, bad_frames = 0, first_bad = -1, actions = 0, diag_tb = 0, diag_skip = 0;
    uint64_t changed_w0 = 0, changed_w2 = 0;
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
        snn_system(s_in, s_out, UNIT_CORE, CMD_STEP, 0u, &status);          // forward, TA off in the core
        for (int k = 0; k < 4; ++k) put(s_in, u32(&L[16 * (size_t)n + 4 * k]), k == 3);
        snn_system(s_in, s_out, UNIT_PE, pe::PE_LEARN, pe_flags, &status);  // TA + e-prop (SR)
#if !defined(SNN_DIAG) && !defined(__RTL_SIMULATION__)
        uint32_t tb_chk[2];
        const bool tb_chk_valid = snn_system_diag_checksums(&tb_chk[0], &tb_chk[1]);
#endif
        int fb = 0;
        for (int w = 0; w < EW; ++w) {
            axis_word o = s_out.read();
            const uint32_t exp = u32(&X[4 * ((size_t)n * EW + w)]);
#ifndef SNN_DIAG
            if (w == OUT_WORDS + 2 || w == OUT_WORDS + 3) {  // diagnostic weight checksums
                if ((uint32_t)o.data != 0u) { std::fprintf(stderr, "diagnostic word %d not 0\n", w); ++bad; }
#ifndef __RTL_SIMULATION__
                if (tb_chk_valid) {
                    o.data = tb_chk[w - OUT_WORDS - 2];  // compare the testbench recomputation instead
                    ++diag_tb;
                } else {
                    o.data = exp;  // co-simulation post-check: the C model did not run, memories not observable
                    ++diag_skip;
                }
#else
                o.data = exp;  // not observable in co-simulation
                ++diag_skip;
#endif
            }
#endif
            const bool last_expected = (w == OUT_WORDS - 1) || (w == EW - 1);
            if ((bool)o.last != last_expected) { std::fprintf(stderr, "TLAST misplaced (word %d)\n", w); ++bad; }
            if ((uint32_t)o.data != exp) {
                if (bad < 10)
                    std::fprintf(stderr, "[%s] decision %d word %d: got %u expected %u\n", dir.c_str(), n, w,
                                 (uint32_t)o.data, exp);
                ++bad;
                ++fb;
            }
            if (w == 24 && (uint32_t)o.data == exp) ++actions;
            if (w == OUT_WORDS + 4) changed_w0 += o.data;
            if (w == OUT_WORDS + 5) changed_w2 += o.data;
        }
        if (fb && first_bad < 0) first_bad = n;
        bad_frames += fb > 0;
    }
    if (!s_out.empty() || !s_in.empty()) { std::fprintf(stderr, "streams not drained\n"); ++bad; }
    std::printf("[%s] %d (of %d) decisions x %d words (STEP + PE_LEARN, flags %u): %d mismatching words, %d mismatching "
                "decisions (first %d), actions equal %d/%d, W0 changes %llu, W2 changes %llu, LEARNs %u\n",
                dir.c_str(), n_frames, n_file, EW, pe_flags, bad, bad_frames, first_bad, actions, n_frames,
                (unsigned long long)changed_w0, (unsigned long long)changed_w2, status);
#ifdef SNN_DIAG
    std::printf("[%s] build SNN_DIAG: chk_W0 / chk_W2 computed by the IP and compared\n", dir.c_str());
#else
    std::printf("[%s] diagnostic words chk_W0 / chk_W2: %d compared via testbench recomputation from the memories, "
                "%d not compared (co-simulation)\n", dir.c_str(), diag_tb, diag_skip);
#endif
    return bad;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: tb_plast_engine <set_dir> ...\n"); return 2; }
    int total = 0;
    for (int a = 1; a < argc; ++a) total += run_set(argv[a]);
    std::printf(total ? "F2 C-SIM FAIL\n" : "F2 C-SIM PASS (forward + plasticity engine bit-exact with the golden model)\n");
#ifdef SNN_RANGE
    total += snnt::range_report(stdout);
#endif
    return total ? 1 : 0;
}
