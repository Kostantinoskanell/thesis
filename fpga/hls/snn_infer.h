// SNN v2 inference-only top (F3): the F1 forward core without the legacy in-core e-prop engine.
// Same AXI4-Stream / AXI4-Lite interface and protocol as snn_core (snn_core.h), but only
//   CMD_LOAD, CMD_STEP (flags bit 0 = ThreshAdapt) and CMD_TA_RESET are dispatched;
// CMD_EP_LOAD / CMD_LEARN are ignored (no shadow / anchor weights, no int64 recordings).
// This is the synthesis top for "frozen inference" and "inference + ThreshAdapt", and the forward
// half of the F2 system (snn_system.cpp). Numerics are snn_core.cpp's, unchanged.
#pragma once
#include <cstdint>

#include "hls_shim.h"
#include "snn_core.h"

void snn_infer(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t cmd, uint32_t flags,
               uint32_t* status);
