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
#include "snn_core.cpp"  // NOLINT(bugprone-suspicious-include): shared-BRAM model, see above
#include "snn_system.h"

void snn_system(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t unit, uint32_t cmd,
                uint32_t flags, uint32_t* status) {
    if (unit == UNIT_CORE)
        snn_core(s_in, s_out, cmd, flags, status);
    else
        plast_engine(s_in, s_out, cmd, flags, status, W0, W1T, W2T, REC_V, REC_Z1, REC_X, DTH);
}
