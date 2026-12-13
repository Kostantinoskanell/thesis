// F5 -- datapath widths of the spiking walker IP (walker_infer.cpp), in the F4 snn_types.h style.
//
// Reuses the snn_types.h machinery unchanged (default ap_int<W> build, -DSNN_WIDE int64 build, -DSNN_RANGE range
// checking build with `make range_walker`); only new type names are declared here, in namespace wlkt.
// Evidence per row (archive/F5_walker_fpga/README.md, width table):
//   S      structural: follows from the formats and the header domain checked at LOAD (walker_hdr_domain);
//   S/sat  structural because the value is saturated to the run-time width (status counts saturations);
//   S/dom  the bound is a loaded constant whose range LOAD checks in C-sim (SNN_DOMAIN).
//
// Header domain (walker_hdr_domain + the per-constant checks in load()):
//   T 1..4; M 0..6; FZ 4..10; FE 8..14; SK 1..40; LUTN 1..2048; 0 < THE < 2^FE; LUT 0..2^FE;
//   CUR_BITS, VOLT_BITS 8..18; VENC_BITS FE+1..20; 0 < TH_k < 2^(VOLT_BITS-1); |C| < 2^16; 0 <= K < 2^24; |B| < 2^(CUR_BITS-2);
//   0 < MD < 2^24; SD 1..40; |BD| < 2^31; FA 0..14.
#pragma once
#include "snn_types.h"

namespace wlkt {
using snnt::sw;
using snnt::uw;
SNN_SSIG(obs_t, 16, int32_t)     // S      observation word, int16 (host quantises to Q.FX with saturation)
SNN_SSIG(c_t, 17, int32_t)       // S/dom  encoder centre C, |C| < 2^16
SNN_USIG(k_t, 24, int32_t)       // S/dom  encoder gain K < 2^24 (DSP48E1 A port: 25 bit signed)
SNN_USIG(dabs_t, 17, int32_t)    // S      |obs - C| < 2^15 + 2^16 (DSP48E1 B port: 18 bit signed)
SNN_USIG(lidx_t, 11, int32_t)    // S      LUT index <= LUTN - 1 <= 2047
SNN_USIG(ae_t, 15, int32_t)      // S/dom  LUT entry <= 2^FE <= 2^14
SNN_USIG(venc_t, 20, int32_t)    // S/sat  encoder IF state, saturated to VENC_BITS <= 20 (the float encoder's V
                                 //        drifts by up to 1 - 0.99 per tick while an input sits at a field centre)
SNN_USIG(vencp_t, 21, int32_t)   // S      V + ae <= 2^20 - 1 + 2^14
SNN_SSIG(acc_t, 17, int32_t)     // S      sum of <= 480 int8 weights: |.| <= 60,960 < 2^16
SNN_SSIG(bias_t, 17, int32_t)    // S/dom  B_k, |B| < 2^(CUR_BITS-2) <= 2^16
SNN_SSIG(cur_t, 18, int32_t)     // S/sat  CUR saturated to CUR_BITS <= 18
SNN_SSIG(volt_t, 18, int32_t)    // S/sat  VOLT saturated to VOLT_BITS <= 18
SNN_SSIG(curp_t, 25, int64_t)    // S      rsr(CUR, 1) + (ACC << M) + B: 2^17 + 2^22 + 2^16 < 2^24 (M <= 6)
SNN_SSIG(voltp_t, 20, int64_t)   // S      rsr(3 VOLT, 2) + CUR: 3 2^17 / 4 + 2^17 < 2^19
SNN_USIG(th_t, 17, int32_t)      // S/dom  TH_k < 2^(VOLT_BITS-1) <= 2^17
SNN_SSIG(dacc_t, 14, int32_t)    // S      decoder sum <= 10 x T x 127 = 5,080 < 2^13
SNN_USIG(md_t, 24, int32_t)      // S/dom  MD < 2^24
SNN_SSIG(bd_t, 32, int32_t)      // S/dom  |BD| < 2^31
SNN_SSIG(dprod_t, 39, int64_t)   // S      DACC MD + BD: 5,080 x 2^24 + 2^31 < 2^38
SNN_SSIG(act_t, 16, int32_t)     // S/sat  ACT saturated to int16
SNN_USIG(nidx_t, 9, int32_t)     // S      neuron index 0..479
}  // namespace wlkt
