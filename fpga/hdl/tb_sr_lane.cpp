// Verilator testbench of sr_lane.sv: replays per-synapse vectors dumped from the Python golden
// model (scripts/f2_rtl_check.py) and compares every new weight. Exit code 0 = bit-exact.
// vectors file: first line "seed anc_coef qmax n"; then n lines "w anc dw wb wn_expected".
#include <cstdio>
#include <cstdlib>

#include "Vsr_lane.h"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    if (argc < 2) { std::fprintf(stderr, "usage: Vsr_lane <vectors.txt>\n"); return 2; }
    FILE* f = std::fopen(argv[1], "r");
    if (!f) return 2;
    unsigned long seed;
    long anc_coef, qmax, n;
    if (std::fscanf(f, "%lu %ld %ld %ld", &seed, &anc_coef, &qmax, &n) != 4) return 2;
    Vsr_lane* m = new Vsr_lane;
    auto tick = [&]() { m->clk = 0; m->eval(); m->clk = 1; m->eval(); };
    m->en = 0;
    m->seed_load = 1;
    m->seed = (uint32_t)seed;
    tick();
    m->seed_load = 0;
    m->anc_coef = (int32_t)anc_coef & 0x3FFFF;
    m->qmax = (uint8_t)qmax;
    long bad = 0;
    for (long k = 0; k < n; ++k) {
        long w, anc, dw, wb, exp;
        if (std::fscanf(f, "%ld %ld %ld %ld %ld", &w, &anc, &dw, &wb, &exp) != 5) return 2;
        m->w = (uint8_t)(int8_t)w;
        m->anc = (uint8_t)(int8_t)anc;
        m->dw = (uint32_t)(int32_t)dw;
        m->wb = (uint16_t)wb & 0x3FF;
        m->en = 1;
        tick();
        const int got = (int8_t)m->wn;
        if (!m->valid || got != exp) {
            if (bad < 10) std::fprintf(stderr, "vector %ld: w %ld anc %ld dw %ld -> got %d expected %ld\n", k, w, anc, dw,
                                       got, exp);
            ++bad;
        }
    }
    std::fclose(f);
    std::printf("sr_lane: %ld vectors, %ld mismatches, final RNG state %u\n", n, bad, (unsigned)m->state);
    delete m;
    return bad ? 1 : 0;
}
