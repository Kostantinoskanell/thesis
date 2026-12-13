// F5 task 5 -- L-ReS-RMA locomotion adapter IP: the 32-feature reafference extractor + the 96-neuron dual-bank
// bipolar ALIF adapter with its e_hat readout (D43 configuration, use_manifold = False), bit-exact with
// src/nmc/fpga/loco_adapter_int.py.
//
// AXI interface in the snn_infer / walker_infer style: AXI4-Stream in/out (32-bit words), s_axilite cmd / flags /
// status.
//   CMD_LOAD : s_in = PARAM_WORDS words: header[16] (MAGIC, VERSION, MI, SI, MR, SR, SE, 0...), BETA[96], RHO[96],
//              BA[96], VTH[96], BE[6], MBE[6], then the int8 weights Wi (96 x 32), Wr (96 x 96), We (6 x 96), row
//              major, 4 per word (byte 0 = lowest). Clears the state.
//   CMD_STEP : s_in = STEP_IN_WORDS words: flags (bit 0 = new episode -> state reset first), then the walker's 48
//              int16 observation words (the same frame as walker_infer's STEP, two per word, low half first).
//              s_out = OUT_WORDS words: e_hat[6] (Q.16, >= 0), n_pos, n_neg (adapter spikes this step), Fletcher
//              checksums of the 32 features, mem[96], a[96], oute[6] (TLAST on the last word).
//   status = number of state saturations (mem, a, oute to int24) since CMD_LOAD.
#pragma once
#include <cstdint>

#include "hls_shim.h"
#include "snn_types.h"

namespace lad {
constexpr int N_OBS = 48;
constexpr int NF = 32;
constexpr int NH = 96;
constexpr int NE = 6;
constexpr int NLEG = 4;
constexpr int NJ = 12;
constexpr int HDR_WORDS = 16;
constexpr int NB_WI = NH * NF;
constexpr int NB_WR = NH * NH;
constexpr int NB_WE = NE * NH;
constexpr int PARAM_WORDS = HDR_WORDS + 4 * NH + 2 * NE + (NB_WI + NB_WR + NB_WE) / 4;
constexpr int OUT_WORDS = NE + 2 + 4;
constexpr int STEP_IN_WORDS = 1 + N_OBS / 2;
constexpr uint32_t MAGIC = 0x4C414441u;  // "LADA"

enum Cmd : uint32_t { CMD_LOAD = 0, CMD_STEP = 1 };
enum Hdr { H_MAGIC = 0, H_VERSION, H_MI, H_SI, H_MR, H_SR, H_SE };
}  // namespace lad

// Datapath widths (S = structural from the formats below; S/sat = saturated; S/dom = loaded constant, range checked
// at LOAD in C-sim). Formats: obs words as walker_int (Q.12 / Q.11 / Q.14 / Q.13 / Q.10 / Q.12 / Q.13), features Q.12,
// extractor EMAs and adapter state Q.16.
namespace ladt {
using snnt::sw;
using snnt::uw;
SNN_SSIG(ob_t, 16, int32_t)     // S      observation word
SNN_SSIG(r_t, 15, int32_t)      // S/sat  PD residual, clipped to +-3.0 (12,288)
SNN_SSIG(feat_t, 16, int32_t)   // S      features: |x| <= 1.5 x 3.5 x 2^12 = 21,504
SNN_USIG(erq_t, 18, int32_t)    // S      EMA of mean |r| <= 3 x 2^16
SNN_USIG(eact_t, 20, int32_t)   // S      EMA of mean |a| <= 2^15 x 2^4
SNN_SSIG(eurn_t, 23, int32_t)   // S      EMA of mean r a: |.| <= 3 x 8 x 2^16
SNN_USIG(eurd_t, 23, int32_t)   // S      EMA of mean a^2 <= 2^22
SNN_SSIG(esag_t, 19, int32_t)   // S      EMA of sag: |.| <= 3 x 2^16
SNN_SSIG(evw_t, 19, int32_t)    // S      EMA of the clipped yaw error <= 2.5 x 2^16
SNN_USIG(ev_t, 22, int32_t)     // S      EMA of the planar error << 4 (pe < 2^17)
SNN_USIG(ec_t, 20, int32_t)     // S      EMA of |cmd_xy| << 4 (< 2^15.5 x 2^4)
SNN_USIG(ew_t, 22, int32_t)     // S      EMA of |w_err| << 4 (< 81,920 x 2^4)
SNN_USIG(ecw_t, 19, int32_t)    // S      EMA of |cmd_w| << 4 (<= 2^14 x 2^4)
SNN_USIG(eslip_t, 18, int32_t)  // S      EMA of slip_inst << 4 (<= 3 x 2^16)
SNN_SSIG(acci_t, 28, int64_t)   // S      sum of 32 x |x| < 2^15 x 127
SNN_SSIG(accr_t, 15, int32_t)   // S      sum of 96 ternary x int8 <= 12,192
SNN_USIG(m17_t, 17, int32_t)    // S/dom  MI, MR, MBE < 2^17, BETA, RHO, BA, VTH, BE <= 2^16
SNN_SSIG(inp_t, 27, int64_t)    // S      requantised input current (MI < 2^17, SI >= 4)
SNN_SSIG(mem_t, 24, int32_t)    // S/sat  membrane Q.16, saturated to int24 (= D43 _q24)
SNN_USIG(ad_t, 23, int32_t)     // S/sat  adaptation a >= 0, saturated to 2^23 - 1
SNN_USIG(thr_t, 24, int32_t)    // S      VTH + rsr(BA a, 16) <= 2^16 + 2^23
SNN_SSIG(spk_t, 2, int32_t)     // S      ternary spike
SNN_SSIG(acce_t, 15, int32_t)   // S      sum of 96 ternary x int8
SNN_SSIG(oute_t, 24, int32_t)   // S/sat  e readout EMA Q.16, saturated to int24
}  // namespace ladt

void loco_adapter(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t cmd, uint32_t flags,
                  uint32_t* status);
