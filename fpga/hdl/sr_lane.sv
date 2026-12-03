// F2 -- one lane of the shadow-free stochastic-rounding weight write-back (D29, Zynq-7020).
// Hand-written SystemVerilog equivalent of sr_apply() in fpga/hls/plast_engine.cpp and of
// EPropSRInt._round_apply in src/nmc/fpga/plasticity_engine.py (bit-exact; RTL simulation
// check: scripts/f2_rtl_check.py).
//
//   t   = (w << G) + dw                                   sub-LSB update, G guard bits
//   t'  = t + rsr(((anc << G) - t) * ANC, ANCF)           elastic anchor (round-half-up shift)
//   s   = xorshift32(s)                                   per-lane random source (no multiplier)
//   wn  = clip(clip(w + ((t' - (w << G) + s[31:32-G]) >>> G), +-wb), +-qmax)
//
// One synapse per cycle when `en`; result registered (latency 1). The 34 x 18 anchor product
// maps to DSP48 slices; everything else is LUT/carry logic. For timing closure above ~100 MHz
// the multiply would be pipelined (2-3 stages); latency does not matter for the engine.
module sr_lane #(
    parameter int G    = 16,   // dither / guard bits (1..32)
    parameter int ANCF = 16    // anchor coefficient fraction bits
) (
    input  logic               clk,
    input  logic               seed_load,     // load `seed` into the xorshift register
    input  logic        [31:0] seed,          // must be non-zero
    input  logic               en,            // one synapse this cycle
    input  logic signed [7:0]  w,             // current int8 weight
    input  logic signed [7:0]  anc,           // anchor copy (int8)
    input  logic signed [31:0] dw,            // e-prop update in weight-LSB * 2^G units
    input  logic signed [17:0] anc_coef,      // ANC = rint(anchor * 2^ANCF)
    input  logic signed [9:0]  wb,            // weight bound (int8 units; 2 x max|W0| can exceed 127)
    input  logic signed [7:0]  qmax,          // int8 storage bound (127)
    output logic signed [7:0]  wn,            // new weight (valid the cycle after en)
    output logic               valid,
    output logic        [31:0] state          // RNG state (for checksums)
);
    function automatic logic [31:0] xorshift32(input logic [31:0] x);
        logic [31:0] y;
        y = x ^ (x << 13);
        y = y ^ (y >> 17);
        y = y ^ (y << 5);
        xorshift32 = y;
    endfunction

    // TW: width of the sub-LSB datapath; |dw| < 2^31 and G <= 24 keep every term in 34 bits
    localparam int TW = 34;
    logic        [31:0] s_next;
    logic signed [TW-1:0] wg, ag, t, diff, t2, d, u, sum, wsum, anc_term;
    logic signed [TW+17:0] prod;

    always_comb begin
        s_next   = xorshift32(state);
        wg       = TW'(w) <<< G;
        ag       = TW'(anc) <<< G;
        t        = wg + TW'(dw);
        diff     = ag - t;
        prod     = (TW+18)'(diff) * (TW+18)'(anc_coef);
        anc_term = TW'((prod + ((TW+18)'(1) <<< (ANCF - 1))) >>> ANCF);
        t2       = t + anc_term;
        d        = t2 - wg;
        u        = TW'({2'b00, s_next >> (32 - G)});
        sum      = (d + u) >>> G;
        wsum     = TW'(w) + sum;
        if (wsum > TW'(wb)) wsum = TW'(wb);
        if (wsum < -TW'(wb)) wsum = -TW'(wb);
        if (wsum > TW'(qmax)) wsum = TW'(qmax);
        if (wsum < -TW'(qmax)) wsum = -TW'(qmax);
    end

    always_ff @(posedge clk) begin
        valid <= en;
        if (seed_load) state <= seed;
        else if (en) begin
            state <= s_next;
            wn    <= 8'(wsum);
        end
    end
endmodule
