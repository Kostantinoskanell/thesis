// SNN v2 inference core (+ ThreshAdapt) -- Vitis-HLS-style C++, bit-exact with the Python golden
// model src/nmc/fpga/fixed_point.py (archive/F1_fixed_point). See fpga/README.md.
//
// Interfaces
//   s_in, s_out : AXI4-Stream, 32-bit TDATA + TLAST (words below)
//   cmd, flags  : AXI4-Lite registers (bundle CTRL); status: AXI4-Lite read-back
//   cmd = CMD_LOAD      s_in: HDR_WORDS header words, 8 x 512 per-neuron constants
//                       (TH0[2][512], KA[2][512], Rstar[2][512], INV[2][512]),
//                       then int8 weights packed 4 per word, little-endian byte order:
//                       W0[512][105] (post-major), W1T[512 pre][512 post], W2T[512 pre][4]
//         = CMD_STEP     s_in: 1 word new_episode flag, 11 words direct_q[41] (uint8, packed 4/word),
//                       16 words near_q[32] (uint16, packed 2/word).
//                       s_out: 16 words events[64] (uint8 packed), 8 words S[4] (lo, hi),
//                       action, spikes_L0, spikes_L1, chk_L0, chk_L1, dchk_L0, dchk_L1 (TLAST)
//         = CMD_TA_RESET ThreshAdapt state back to its initial value (rbar = r*, dth = 0)
//         = CMD_EP_LOAD  s_in: EP_HDR_WORDS e-prop header words + psi LUT[lut_n] + VQ[2][512] + S1m[512]
//                       + K0m[512] + cq[8] + gq[8]; (re)initialises the shadow weights
//                       W_sh = Wq << G and the anchor copies from the CURRENT int8 weights
//         = CMD_LEARN    s_in: 4 words Lout[k] = delta (onehot - pi)_k in Q.16 (computed on the ARM
//                       from the 4 returned sums and its TD critic); uses the recordings of the
//                       last CMD_STEP; rank-1 e-prop update of W0 and the readout (shadow, anchor,
//                       clip, write-back of rsr(W_sh, G) as int8). s_out: 2 words checksum
//                       sum (idx+1) W_sh mod 2^32 of W0 and of the readout (TLAST)
//   flags bit 0 = ThreshAdapt on (update after every CMD_STEP)
//   status      = number of saturation events since CMD_LOAD (diagnostic)
//
// Register / memory widths (ap_int<N>), from the golden model's bounds with the int8 preset (mem_bits 32,
// out_bits 40, leak_bits 16, Fa 12). F4: applied to the C++ types -- snn_types.h is the authoritative table
// (with its header domain); the list below is the F1 summary:
//   weights int8; direct input uint8; nearness uint16; sigma-delta accumulator int18;
//   layer-0 held current int24; membranes int32 (saturating); adaptation uint15 (a <= 5, Fa 12);
//   thresholds int32; leak product int48; readout membrane int32; readout sum int40;
//   ThreshAdapt: rbar uint20 (Fr 16), dth int24 (Fd 24, |dth| <= 2^-2), 1/(T sigma) uint17.
#pragma once
#include <cstdint>

#include "hls_shim.h"
#include "snn_types.h"

namespace snn {
constexpr int N_IN = 105;
constexpr int N_DIRECT = 41;
constexpr int N_RAY = 32;
constexpr int N_H = 512;
constexpr int N_OUT = 4;
constexpr int T_MAX = 8;
constexpr int HDR_WORDS = 32;
constexpr int LANES = 16;  // time-multiplexing parallelism (accumulate lanes / array partition)

enum Cmd : uint32_t { CMD_LOAD = 0, CMD_STEP = 1, CMD_TA_RESET = 2, CMD_EP_LOAD = 3, CMD_LEARN = 4 };
constexpr int EP_HDR_WORDS = 24;
constexpr int LUT_MAX = 1024;
// e-prop header field order == scripts/f1_export_vectors.py EP_HDR
enum EpHdr { E_FS, E_G, E_FP, E_S2M, E_S2SH, E_S1SH, E_K0SH, E_K2M, E_K2SH, E_BQS, E_RQS, E_BAS, E_INVT,
             E_ANC, E_ANCF, E_WB0, E_WB2, E_QMAX, E_LUTN, E_T };

// header field order == scripts/f1_export_vectors.py HDR_FIELDS
enum Hdr {
    H_MAGIC, H_VERSION, H_NIN, H_NH, H_NOUT, H_T, H_F0, H_F1, H_F2, H_MEM_BITS, H_OUT_BITS,
    H_LEAK_BITS, H_FA, H_BQ, H_RQ, H_EV_UNIT, H_SD_K, H_NMAX, H_FR, H_FI, H_FZ, H_FD,
    H_ALPHA_SH, H_ETA_SH, H_LAM_SH, H_DMAX, H_ZMAX, H_WBITS, H_XBITS
};

constexpr int OUT_WORDS = 16 + 8 + 7;
constexpr int STEP_IN_WORDS = 1 + 11 + 16;
}  // namespace snn

void snn_core(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t cmd, uint32_t flags,
              uint32_t* status);
