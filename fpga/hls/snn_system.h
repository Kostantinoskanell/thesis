// F2 system (forward core + plasticity engine), C-simulation only. See snn_system.cpp.
#pragma once
#include <cstdint>

#include "hls_shim.h"
#include "plast_engine.h"
#include "snn_core.h"

enum SysUnit : uint32_t { UNIT_CORE = 0, UNIT_PE = 1 };

void snn_system(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t unit, uint32_t cmd,
                uint32_t flags, uint32_t* status);

#ifndef __SYNTHESIS__
// F4, C-simulation only (not part of the IP): the PE_LEARN diagnostic weight checksums chk_W0 = sum (n+1) w_n
// over W0[512][105] and chk_W2 over W2 as [4][512], recomputed by the testbench from the current shared
// memories. The synthesised IP computes them itself only with -DSNN_DIAG (otherwise it returns 0).
// Returns false if the C model has not run (C/RTL co-simulation post-check): the values are then meaningless.
bool snn_system_diag_checksums(uint32_t* chk_w0, uint32_t* chk_w2);
#endif
