// I10 xsim testbench for the activity-annotated power runs (archive/I10_activity_power/PLAN.md).
// Drives the HLS IP (behavioural Verilog or the post-route funcsim netlist; same ports) with LOAD (params.hex) and
// then N_FRAMES back-to-back STEP transactions (frames.hex), compares every output word with expected.hex and
// prints per-frame latency (ap_start -> ap_done, cycles). Three $stop points delimit the SAIF windows for the Tcl
// script: (1) after LOAD = start of the STEP window, (2) after the last STEP = end of the window / start of the
// idle window, (3) after IDLE_CYCLES idle cycles (clock running, ap_start low).
`timescale 1ns / 1ps
module tb_i10;
    parameter string TV = "";
    parameter int P_WORDS = 47332;
    parameter int N_FRAMES = 64;
    parameter int IN_WORDS = 119;
    parameter int OUT_WORDS = 25;
    parameter int IDLE_CYCLES = 20000;
    parameter int MAX_FRAMES = 0;   // 0 = all

    logic ap_clk = 0, ap_rst = 1, ap_start = 0;
    wire ap_done, ap_idle, ap_ready;
    logic [31:0] s_in_TDATA = 0;
    logic s_in_TVALID = 0;
    wire s_in_TREADY;
    wire [31:0] s_out_TDATA;
    wire s_out_TVALID;
    logic s_out_TREADY = 1;
    logic [0:0] cmd = 0;

`ifdef I10_DENSE
    dense_core dut (
`else
    sstar_core dut (
`endif
        .ap_clk(ap_clk), .ap_rst_n(!ap_rst), .ap_start(ap_start), .ap_done(ap_done), .ap_idle(ap_idle),
        .ap_ready(ap_ready), .s_in_TDATA(s_in_TDATA), .s_in_TVALID(s_in_TVALID), .s_in_TREADY(s_in_TREADY),
        .s_out_TDATA(s_out_TDATA), .s_out_TVALID(s_out_TVALID), .s_out_TREADY(s_out_TREADY), .cmd(cmd));

    always #5 ap_clk = ~ap_clk;  // 10 ns

    logic [31:0] P[];
    logic [31:0] F[];
    logic [31:0] E[];
    logic [31:0] outbuf[$];
    longint cyc = 0;
    always @(posedge ap_clk) begin
        cyc <= cyc + 1;
        if (s_out_TVALID && s_out_TREADY) outbuf.push_back(s_out_TDATA);
    end

    task automatic transaction(input logic c, input int base, input int n, ref logic [31:0] src[], output longint lat);
        longint t0;
        @(negedge ap_clk);
        cmd = c;
        ap_start = 1;
        t0 = cyc;
        fork
            begin  // ap_start handshake
                do @(posedge ap_clk); while (!ap_ready);
                @(negedge ap_clk);
                ap_start = 0;
            end
            begin  // input stream
                for (int k = 0; k < n; k++) begin
                    s_in_TDATA = src[base + k];
                    s_in_TVALID = 1;
                    do @(posedge ap_clk); while (!s_in_TREADY);
                    @(negedge ap_clk);
                end
                s_in_TVALID = 0;
            end
            begin
                do @(posedge ap_clk); while (!ap_done);
            end
        join
        lat = cyc - t0;
    endtask

    initial begin
        int nf, bad, badf;
        longint lat, lat_sum, lat_min, lat_max, t_win0, t_win1;
        P = new[P_WORDS];
        F = new[N_FRAMES * IN_WORDS];
        E = new[N_FRAMES * OUT_WORDS];
        $readmemh({TV, "/params.hex"}, P);
        $readmemh({TV, "/frames.hex"}, F);
        $readmemh({TV, "/expected.hex"}, E);
        nf = (MAX_FRAMES > 0 && MAX_FRAMES < N_FRAMES) ? MAX_FRAMES : N_FRAMES;
        repeat (8) @(posedge ap_clk);
        @(negedge ap_clk);
        ap_rst = 0;
        repeat (4) @(posedge ap_clk);
        transaction(1'b0, 0, P_WORDS, P, lat);
        $display("I10TB LOAD done: %0d cycles", lat);
        repeat (4) @(posedge ap_clk);
        $stop;  // (1) SAIF window starts
        t_win0 = cyc;
        bad = 0; badf = 0; lat_sum = 0; lat_min = 1 << 40; lat_max = 0;
        for (int f = 0; f < nf; f++) begin
            int fb;
            outbuf.delete();
            transaction(1'b1, f * IN_WORDS, IN_WORDS, F, lat);
            lat_sum += lat;
            if (lat < lat_min) lat_min = lat;
            if (lat > lat_max) lat_max = lat;
            fb = 0;
            if (outbuf.size() != OUT_WORDS) begin
                $display("I10TB frame %0d: %0d output words, expected %0d", f, outbuf.size(), OUT_WORDS);
                fb = OUT_WORDS;
            end else begin
                for (int w = 0; w < OUT_WORDS; w++)
                    if (outbuf[w] !== E[f * OUT_WORDS + w]) begin
                        if (bad + fb < 10) $display("I10TB frame %0d word %0d: got %h expected %h", f, w, outbuf[w], E[f * OUT_WORDS + w]);
                        fb++;
                    end
            end
            bad += fb;
            badf += (fb > 0);
            $display("I10TB frame %0d latency %0d", f, lat);
        end
        t_win1 = cyc;
        $display("I10TB WINDOW frames %0d cycles %0d mean_latency %0.1f min %0d max %0d mismatching_words %0d mismatching_frames %0d",
                 nf, t_win1 - t_win0, real'(lat_sum) / nf, lat_min, lat_max, bad, badf);
        if (bad == 0) $display("I10TB PASS");
        else $display("I10TB FAIL");
        $stop;  // (2) window ends, idle window starts
        repeat (IDLE_CYCLES) @(posedge ap_clk);
        $display("I10TB IDLE cycles %0d", IDLE_CYCLES);
        $stop;  // (3) idle window ends
        $finish;
    end
endmodule
