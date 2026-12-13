// F2 C-simulation system: forward core (snn_core, unchanged) + plasticity engine (plast_engine)
// sharing the forward core's weight / recording / threshold-offset memories.
//
// In hardware the two IPs sit side by side in the block design and share true-dual-port BRAMs
// (forward core on port A, engine on port B; they never run at the same time: STEP, then LEARN).
// In C-simulation the sharing is modelled by compiling snn_core.cpp into this translation unit,
// so the engine can be handed the core's internal arrays. snn_core.cpp itself is not modified.
//
// Rules of the F2 system: run the forward STEP with flags = 0 (the engine owns ThreshAdapt);
// after snn_core CMD_LOAD issue PE_LOAD (it copies the anchors from the loaded weights);
// do not use snn_core CMD_TA_RESET / CMD_EP_LOAD / CMD_LEARN in this system (use PE_TA_RESET).
//
// F3 (synthesis): the forward unit is the inference-only top snn_infer (snn_infer.cpp, which itself
// #includes snn_core.cpp), so the legacy in-core e-prop (int32 shadow + anchor weights, CMD_EP_LOAD /
// CMD_LEARN) is not part of the F2 system; snn_core's numerics are unchanged. This makes
// snn_system a synthesisable single-IP model of the F2 design (forward + engine, SR, no shadow).
#define SNN_FWD_NO_TA  // forward STEP never adapts in the F2 system (rules above); see snn_infer.cpp
#include "snn_infer.cpp"  // NOLINT(bugprone-suspicious-include): shared-BRAM model, see above
#include "snn_system.h"

#ifndef __SYNTHESIS__
static unsigned long csim_model_calls = 0;
#endif

void snn_system(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t unit, uint32_t cmd,
                uint32_t flags, uint32_t* status) {
#pragma HLS INTERFACE axis port = s_in
#pragma HLS INTERFACE axis port = s_out
#pragma HLS INTERFACE s_axilite port = unit bundle = CTRL
#pragma HLS INTERFACE s_axilite port = cmd bundle = CTRL
#pragma HLS INTERFACE s_axilite port = flags bundle = CTRL
#pragma HLS INTERFACE s_axilite port = status bundle = CTRL
#pragma HLS INTERFACE s_axilite port = return bundle = CTRL
#pragma HLS ARRAY_PARTITION variable = REC_X cyclic factor = 16
    // F4: REC_V split by layer and tick (2 x 8 banks of 512 x int24 = the same 16 BRAM_18K as one 8192 x 24
    // array), so the engine's spike-count pass reads all ticks of a neuron in one cycle
#pragma HLS ARRAY_PARTITION variable = REC_V complete dim = 1
#pragma HLS ARRAY_PARTITION variable = REC_V complete dim = 2
#ifndef __SYNTHESIS__
    ++csim_model_calls;  // C model executed (not the case in the co-simulation post-check, see below)
#endif
    if (unit == UNIT_CORE)
        snn_infer(s_in, s_out, cmd, flags, status);
    else
        plast_engine(s_in, s_out, cmd, flags, status, W0, W1T, W2T, REC_V, REC_Z1, REC_X, DTH);
}

#ifndef __SYNTHESIS__
bool snn_system_diag_checksums(uint32_t* chk_w0, uint32_t* chk_w2) {
    uint32_t c0 = 0, c2 = 0;
    for (int j = 0; j < snn::N_H; ++j)
        for (int i = 0; i < snn::N_IN; ++i) c0 += (uint32_t)(j * snn::N_IN + i + 1) * (uint32_t)(int32_t)W0[j][i];
    for (int k = 0; k < snn::N_OUT; ++k)
        for (int j = 0; j < snn::N_H; ++j) c2 += (uint32_t)(k * snn::N_H + j + 1) * (uint32_t)(int32_t)W2T[j][k];
    *chk_w0 = c0;
    *chk_w2 = c2;
    // false in the C/RTL co-simulation post-check: there the outputs are replayed from the RTL and the C model
    // (and so these memories) never runs
    return csim_model_calls > 0;
}
#endif
