// F5 -- spiking Go2 walker `t2c_sp` (PopSAN 48x10 -> 128 -> 128 -> 128 -> 120 -> 12, T = 2, carried state) as an
// HLS IP, bit-exact with the Python integer golden model src/nmc/fpga/walker_int.py (archive/F5_walker_fpga).
//
// Interface (the snn_infer style): s_in, s_out AXI4-Stream (32-bit TDATA + TLAST); cmd, flags, status AXI4-Lite
// (bundle CTRL).
//   cmd = CMD_LOAD   s_in: HDR_WORDS header words (walker_int.HDR_FIELDS order), C[480] (int32), K[480],
//                    LUT[LUTN], B0[128], B1[128], B2[128], B3[120] (int32), BD[12] (int32), then int8 bytes packed
//                    4 per word, little-endian: WD[12][10], W0[480][128], W1[128][128], W2[128][128], W3[128][120]
//                    (pre-major: one row per presynaptic neuron, 4 postsynaptic weights per word).
//   cmd = CMD_STEP   s_in: 1 word flags (bit 0 = new episode: the carried state is read as 0), 24 words obs_q[48]
//                    (int16 pairs, low half = even index, TLAST on the last).
//                    s_out: OUT_WORDS words: ACT[12] (int16 sign-extended, Q.FA), spike counts over the T ticks
//                    (encoder, L0, L1, L2, L3), Fletcher checksums (sum_j (N - j) x_j mod 2^32) of the final
//                    encoder state V and of CUR, VOLT of each layer (TLAST on the last).
//   status = number of saturation events (encoder V, CUR, VOLT, ACT) since CMD_LOAD.
#pragma once
#include <cstdint>

#include "hls_shim.h"
#include "walker_types.h"

namespace wlk {
constexpr int N_OBS = 48;
constexpr int N_FIELD = 10;
constexpr int N_ENC = N_OBS * N_FIELD;  // 480
constexpr int N_H = 128;
constexpr int N_O = 120;                // output population: 12 actions x 10
constexpr int N_ACT = 12;
constexpr int OUT_POP = 10;
constexpr int T_MAX = 4;
constexpr int HDR_WORDS = 32;
constexpr int LUT_MAX = 2048;
constexpr int LANES = 4;                // int8 weights per 32-bit memory word = adders per cycle
constexpr int NW_H = N_H / LANES;       // 32 words per row of W0, W1, W2
constexpr int NW_O = N_O / LANES;       // 30 words per row of W3
constexpr int OUT_WORDS = N_ACT + 5 + 9;
constexpr int STEP_IN_WORDS = 1 + N_OBS / 2;

enum Cmd : uint32_t { CMD_LOAD = 0, CMD_STEP = 1 };
// header field order == walker_int.HDR_FIELDS
enum Hdr { H_MAGIC, H_VERSION, H_T, H_M, H_FZ, H_FE, H_SK, H_LUTN, H_THE, H_CUR_BITS, H_VOLT_BITS, H_TH0, H_TH1,
           H_TH2, H_TH3, H_MD, H_SD, H_FA, H_FX0, H_VENC_BITS = H_FX0 + 7 };
constexpr uint32_t MAGIC = 0x57414C4Bu;
}  // namespace wlk

void walker_infer(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t cmd, uint32_t flags,
                  uint32_t* status);
