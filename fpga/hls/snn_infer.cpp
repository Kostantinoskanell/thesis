// SNN v2 inference-only top (F3), see snn_infer.h.
//
// snn_core.cpp is compiled into this translation unit (same pattern as snn_system.cpp), so the
// datapath (load, step, alif_tick, ThreshAdapt) is literally snn_core's; only the command dispatch
// differs. The legacy e-prop functions (ep_load / ep_learn) and their memories (W0_sh, W0_anc,
// W2_sh, W2_anc, LUT, VQ, ...) are not reachable from this top, so synthesis drops them.
#include "snn_core.cpp"  // NOLINT(bugprone-suspicious-include): one translation unit, see above
#include "snn_infer.h"

void snn_infer(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t cmd, uint32_t flags,
               uint32_t* status) {
#pragma HLS INTERFACE axis port = s_in
#pragma HLS INTERFACE axis port = s_out
#pragma HLS INTERFACE s_axilite port = cmd bundle = CTRL
#pragma HLS INTERFACE s_axilite port = flags bundle = CTRL
#pragma HLS INTERFACE s_axilite port = status bundle = CTRL
#pragma HLS INTERFACE s_axilite port = return bundle = CTRL
#ifdef SNN_W1T_URAM
    // UltraScale+ with UltraRAM (K26 / KV260): the 16 lanes of W1T packed into one 128-bit word, stored in
    // URAM (16384 x 128 bit = 8 URAM blocks) instead of 16 x 8 BRAM_18K. Same accesses, same numerics.
#pragma HLS ARRAY_RESHAPE variable = W1T cyclic factor = 16 dim = 2
#pragma HLS BIND_STORAGE variable = W1T type = ram_2p impl = uram
#else
#pragma HLS ARRAY_PARTITION variable = W1T cyclic factor = 16 dim = 2
#pragma HLS BIND_STORAGE variable = W1T type = ram_2p impl = bram
#endif
#pragma HLS ARRAY_PARTITION variable = W0 cyclic factor = 16 dim = 2
#ifdef SNN_BRAM_OREG
    // F4, 200 MHz targets (ZU3EG / K26): W0 read through the BRAM output register (one more cycle of read
    // latency, scheduled by HLS). Removes the BRAM -> DSP48E2 multiply-add path of the layer-0 MAC that failed
    // 5 ns post-synthesis on the K26. Scheduling only: same numerics.
#pragma HLS BIND_STORAGE variable = W0 type = ram_2p impl = bram latency = 2
#else
#pragma HLS BIND_STORAGE variable = W0 type = ram_2p impl = bram
#endif
    switch (cmd) {
        case CMD_LOAD: load(s_in); break;
#ifdef SNN_FWD_NO_TA
        // F2 system: the plasticity engine owns ThreshAdapt (forward STEP always runs with flags = 0), so
        // the core's own ThreshAdapt update (R, D, RSTAR, INV memories + datapath) is not instantiated
        case CMD_STEP: step(s_in, s_out, false); break;
#else
        case CMD_STEP: step(s_in, s_out, (flags & 1u) != 0); break;
#endif
        case CMD_TA_RESET: ta_reset(); break;
        default: break;  // CMD_EP_LOAD / CMD_LEARN: not in this core (F2 engine or snn_core)
    }
    *status = n_sat;
}
