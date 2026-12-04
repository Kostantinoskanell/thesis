// F2 system (forward core + plasticity engine), C-simulation only. See snn_system.cpp.
#pragma once
#include <cstdint>

#include "hls_shim.h"
#include "plast_engine.h"
#include "snn_core.h"

enum SysUnit : uint32_t { UNIT_CORE = 0, UNIT_PE = 1 };

void snn_system(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t unit, uint32_t cmd,
                uint32_t flags, uint32_t* status);
