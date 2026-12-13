// F2 plasticity engine -- ThreshAdapt (24-bit offsets, D29) + rank-1 e-prop with per-lane
// xorshift32 stochastic rounding (shadow-free write-back, D29 choice for a Zynq-7020).
// Vitis-HLS-style C++, bit-exact with src/nmc/fpga/plasticity_engine.py (PlasticEngineInt).
// See archive/F2_plasticity_engine/README.md and fpga/README.md.
//
// The engine is a SEPARATE IP next to the forward core (snn_core). It shares the forward core's
// memories through the second port of true-dual-port BRAMs (HLS: array arguments with
// `INTERFACE bram`), and has its own AXI4-Stream / AXI4-Lite interface like snn_core:
//
//   shared (port B)     W0[512][105] int8 (rw), W1T[512][512] int8 (r), W2T[512][4] int8 (rw),
//                       REC_V[2][T][512] membrane distance M - THR per tick (r), REC_Z1[T][512] (r),
//                       REC_X[105] input of the last decision (r), DTH[2][512] threshold offsets (w)
//   cmd = PE_LOAD       s_in: PE_HDR_WORDS header + TH0[2][512] + RSTAR[2][512] + INV[2][512]
//                       + LUT[lut_n] + VQ[2][512] + S1M[512] + K0M[512] + CQ[8] + GQ[8] + SEED[16];
//                       resets ThreshAdapt (R = r*, D = 0, DTH = 0), loads the lane RNGs and takes
//                       the anchor copies W0_anc / W2_anc from the CURRENT shared weights
//       = PE_TA_RESET   R = r*, D = 0, DTH = 0
//       = PE_LEARN      s_in: 4 words Lout[k] = delta (onehot - pi)_k, Q.16 (from the ARM), TLAST on
//                       the 4th. Uses the recordings of the last forward STEP (run with ThreshAdapt
//                       OFF in the forward core: the engine owns ThreshAdapt):
//                         1. counts c_lj = #{t : REC_V[l][t][j] > 0}          (2 x 512, T ticks)
//                         2. if flags bit 0: ThreshAdapt update -> D, DTH     (1024 neurons, II 1)
//                         3. if flags bit 1: e-prop signals (L1, per tick q, L0 = W1T . q, P, h, ebar)
//                            and SR write-back of W0 and the readout (LANES synapses per cycle)
//                       s_out: PE_OUT_WORDS words: dchk_L0, dchk_L1 (sum (j+1) D_j, 0 if TA off),
//                       chk_W0, chk_W2 (sum (n+1) w_n over the int8 arrays, W2 as [4][512]),
//                       n_changed_W0, n_changed_W2 (weights changed by this LEARN), rng_xor (TLAST)
//   status              number of LEARN commands since PE_LOAD
//
// Widths (ap_int<N>): TA as snn_core (rbar uint20, D int24, INV uint17); e-prop signals Q.16 (L1, q, P, h,
// zbar, ebar), psi LUT 1024 x uint17, lane RNG 16 x uint32. F4: applied to the C++ types, table and range
// evidence in snn_types.h / archive/F4_narrow_types. The anchor copies are the only extra large memories
// (W0_anc 53,760 B + W2_anc 2 KB).
// F4 output note: chk_W0 / chk_W2 are diagnostic full-memory passes (53.8k + 2k cycles per LEARN). They are
// computed by the IP only with -DSNN_DIAG; the synthesised default IP returns 0 in those two words (same word
// count and positions) and the testbench recomputes them from the memories (snn_system_diag_checksums).
#pragma once
#include <cstdint>

#include "hls_shim.h"
#include "snn_types.h"

namespace pe {
constexpr int N_IN = 105;
constexpr int N_H = 512;
constexpr int N_OUT = 4;
constexpr int T_MAX = 8;
constexpr int LANES = 16;
constexpr int LUT_MAX = 1024;
constexpr int PE_HDR_WORDS = 32;
constexpr int PE_OUT_WORDS = 7;
constexpr uint32_t PE_MAGIC = 0x50453032u;  // "PE02"

enum PeCmd : uint32_t { PE_LOAD = 0, PE_TA_RESET = 1, PE_LEARN = 2 };
// header field order == scripts/f2_export_vectors.py PE_HDR
enum PeHdr {
    P_MAGIC, P_VERSION, P_T, P_FR, P_FI, P_FZ, P_FD, P_ALPHA_SH, P_ETA_SH, P_LAM_SH, P_DMAX, P_ZMAX,
    P_FS, P_G, P_FP, P_S2M, P_S2SH, P_S1SH, P_K0SH, P_K2M, P_K2SH, P_BQS, P_RQS, P_BAS, P_INVT,
    P_ANC, P_ANCF, P_WB0, P_WB2, P_QMAX, P_LUTN, P_PAD
};
}  // namespace pe

void plast_engine(hls::stream<axis_word>& s_in, hls::stream<axis_word>& s_out, uint32_t cmd, uint32_t flags,
                  uint32_t* status, int8_t W0[pe::N_H][pe::N_IN], const int8_t W1T[pe::N_H][pe::N_H],
                  int8_t W2T[pe::N_H][pe::N_OUT], const snnt::recv_t REC_V[2][pe::T_MAX][pe::N_H],
                  const bool REC_Z1[pe::T_MAX][pe::N_H], const snnt::xq_t REC_X[pe::N_IN],
                  snnt::dth_t DTH[2][pe::N_H]);
