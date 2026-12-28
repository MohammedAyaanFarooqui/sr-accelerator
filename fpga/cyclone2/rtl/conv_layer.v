module conv_layer #(
    parameter CIN   = 1,
    parameter K     = 5,
    parameter COUT  = 16,
    parameter P     = 4,        // MAC lanes = output channels computed in parallel
    parameter IMG_H = 16,
    parameter IMG_W = 16,
    parameter ACCW  = 20,
    parameter CB    = (CIN  > 1) ? $clog2(CIN)  : 1,   // derived: do not override
    parameter OCB   = (COUT > 1) ? $clog2(COUT) : 1    // derived: do not override
) (
    input  wire            clk,
    input  wire            rst,

    // configuration: load before start
    input  wire            w_we,
    input  wire [15:0]     w_addr,
    input  wire [7:0]      w_data,
    input  wire            b_we,
    input  wire [7:0]      b_addr,
    input  wire [23:0]     b_data,
    input  wire [14:0]     m0,
    input  wire [4:0]      shift,

    // input feature map write port
    input  wire            in_we,
    input  wire [9:0]      in_y,
    input  wire [9:0]      in_x,
    input  wire [CB-1:0]   in_c,
    input  wire [7:0]      in_data,

    // control
    input  wire            start,
    output wire            busy,
    output wire            done,

    // output stream: one value per clock whenever out_valid is 1
    output wire            out_valid,
    output wire [9:0]      out_y,
    output wire [9:0]      out_x,
    output wire [OCB-1:0]  out_c,
    output wire [7:0]      out_data
);
    localparam TAPS = CIN * K * K;
    localparam NG   = COUT / P;                         // channel groups per pixel
    localparam GB   = (NG > 1) ? $clog2(NG) : 1;
    localparam IDXW = (P  > 1) ? $clog2(P)  : 1;
    localparam RB   = $clog2(IMG_H);
    localparam XB   = $clog2(IMG_W);
    localparam [2:0] PAD = K / 2;
    localparam [9:0] HH  = IMG_H;
    localparam [9:0] WW  = IMG_W;
    // synthesis translate_off
    initial begin
        if (COUT % P != 0 || P >= TAPS) begin
            $display("conv_layer: need COUT %% P == 0 and P < TAPS (COUT=%0d P=%0d TAPS=%0d)",
                     COUT, P, TAPS);
            $finish;
        end
    end
    // synthesis translate_on
    // ---------------- weight and bias memories (loaded through the ports) ----------------
        // The loader still writes the flat layout: address = output_channel * TAPS + tap.
    // Here we split that address into (lane, address inside that lane's private memory).
    wire [15:0] w_o    = w_addr / TAPS;          // output channel
    wire [15:0] w_t    = w_addr % TAPS;          // tap number inside that channel
    wire [15:0] w_lane = w_o % P;                // which lane owns this channel
    wire [15:0] w_grp  = w_o / P;                // which pass (group) it belongs to
    wire [15:0] w_loc  = w_grp * TAPS + w_t;     // address inside the lane's memory
    wire [7:0]  b_lane = b_addr % P;
    wire [7:0]  b_grp  = b_addr / P;

    // ---------------- issue side: counters that walk pixel, group and tap ----------------
    reg           busy_r, running, issue_done, done_r;
    reg [9:0]     cy, cx;
    reg [GB-1:0]  cg;
    reg [CB-1:0]  cc;
    reg [2:0]     cky, ckx;
    reg [15:0]    tcnt;     // tap number inside the group: (cc*K + cky)*K + ckx
    reg [15:0]    gbase;    // cg * P * TAPS: where this group's weights start
    reg [7:0]     gP;       // cg * P: first output channel of this group

    wire last_k  = (ckx == K - 1);
    wire last_ky = (cky == K - 1);
    wire last_c  = (cc  == CIN - 1);
    wire last_t  = last_k & last_ky & last_c;
    wire first_t = (ckx == 0) & (cky == 0) & (cc == 0);
    wire last_g  = (cg == NG - 1);
    wire last_x  = (cx == IMG_W - 1);
    wire last_y  = (cy == IMG_H - 1);

    // ---------------- input memory: returns the tap one clock after the address ----------------
    wire [7:0] xdata;
    tapmem #(.RB(RB), .XB(XB), .CB(CB)) imem (
        .clk(clk),
        .wr_en(in_we), .wr_y(in_y), .wr_x(in_x), .wr_c(in_c), .wr_data(in_data),
        .y(cy), .x(cx), .ky(cky), .kx(ckx), .c(cc),
        .pad(PAD), .img_h(HH), .img_w(WW),
        .rd_data(xdata)
    );

    // ---------------- control signals delayed to match the one-cycle read latency ----------------
    reg       en_d, first_d, l1, l2;
    reg [9:0] i1_y, i1_x, i2_y, i2_x;
    reg [7:0] i1_gP, i2_gP;

    // ---------------- MAC lanes ----------------
    wire [P*ACCW-1:0] res_bus;          // each lane's held result
    genvar l;
    generate
        for (l = 0; l < P; l = l + 1) begin : lane
            reg  [7:0]             lw [0:NG*TAPS-1];   // this lane's weights only
            reg  [23:0]            lb [0:NG-1];        // this lane's biases only
            reg  [7:0]             wq;
            reg  signed [23:0]     bq;
            wire signed [ACCW-1:0] lane_acc;
            reg  signed [ACCW-1:0] res_l;

            always @(posedge clk) begin
                if (w_we && w_lane == l) lw[w_loc] <= w_data;
                if (b_we && b_lane == l) lb[b_grp] <= b_data;
                wq <= lw[gbase + tcnt];
                bq <= lb[cg];
                if (l2) res_l <= lane_acc;       // sums are final in this cycle
            end

            mac #(.ACCW(ACCW)) u_mac (
                .clk(clk), .rst(rst), .en(en_d), .first(first_d),
                .x(xdata), .w(wq), .bias(bq[ACCW-1:0]), .acc(lane_acc)
            );

            assign res_bus[l*ACCW +: ACCW] = res_l;
        end
    endgenerate

    // ---------------- feed the held results through one shared requantize unit ----------------
    reg              feeding;
    reg [IDXW-1:0]   rq_idx;
    reg [9:0]        cap_y, cap_x;
    reg [7:0]        cap_gP;
    reg              s1_valid, s2_valid;
    reg [9:0]        s1_y, s1_x, s2_y, s2_x;
    reg [7:0]        s1_c, s2_c;

    wire signed [ACCW-1:0] acc_sel = res_bus[rq_idx * ACCW +: ACCW];
    wire       rq_valid;
    wire [7:0] rq_y;

    requant #(.ACCW(ACCW)) u_rq (
        .clk(clk), .rst(rst),
        .valid_in(feeding), .acc(acc_sel), .m0(m0), .shift(shift),
        .valid_out(rq_valid), .y(rq_y)
    );

    // ---------------- sequencing ----------------
    always @(posedge clk) begin
        if (rst) begin
            busy_r <= 1'b0;  running <= 1'b0;  issue_done <= 1'b0;  done_r <= 1'b0;
            en_d <= 1'b0;    first_d <= 1'b0;  l1 <= 1'b0;           l2 <= 1'b0;
            feeding <= 1'b0; s1_valid <= 1'b0; s2_valid <= 1'b0;
        end else begin
            done_r <= 1'b0;

            // walk the taps; nothing here ever stalls
            if (start && !busy_r) begin
                busy_r <= 1'b1;  running <= 1'b1;  issue_done <= 1'b0;
                cy <= 0; cx <= 0; cg <= 0; cc <= 0; cky <= 0; ckx <= 0;
                tcnt <= 0; gbase <= 0; gP <= 0;
            end else if (running) begin
                ckx  <= last_k ? 3'd0 : ckx + 3'd1;
                tcnt <= last_t ? 16'd0 : tcnt + 16'd1;
                if (last_k)             cky <= last_ky ? 3'd0 : cky + 3'd1;
                if (last_k && last_ky)  cc  <= last_c  ? {CB{1'b0}} : cc + 1'b1;
                if (last_t) begin
                    gbase <= last_g ? 16'd0 : gbase + TAPS;
                    gP    <= last_g ? 8'd0  : gP + P;
                    cg    <= last_g ? {GB{1'b0}} : cg + 1'b1;
                    if (last_g) begin
                        cx <= last_x ? 10'd0 : cx + 10'd1;
                        if (last_x) begin
                            cy <= last_y ? 10'd0 : cy + 10'd1;
                            if (last_y) begin
                                running    <= 1'b0;
                                issue_done <= 1'b1;
                            end
                        end
                    end
                end
            end

            // line the control signals up with the data that arrives one cycle later
            en_d    <= running;
            first_d <= running & first_t;
            l1      <= running & last_t;
            i1_y <= cy;  i1_x <= cx;  i1_gP <= gP;
            l2      <= l1;
            i2_y <= i1_y; i2_x <= i1_x; i2_gP <= i1_gP;

            // when a group's sums are final, remember where they belong and start feeding them
            if (l2) begin
                feeding <= 1'b1;  rq_idx <= 0;
                cap_y <= i2_y;  cap_x <= i2_x;  cap_gP <= i2_gP;
            end else if (feeding) begin
                if (rq_idx == P - 1) feeding <= 1'b0;
                rq_idx <= rq_idx + 1'b1;
            end

            // carry pixel/channel labels alongside the requantize pipeline (2 stages)
            s1_valid <= feeding;  s1_y <= cap_y;  s1_x <= cap_x;  s1_c <= cap_gP + rq_idx;
            s2_valid <= s1_valid; s2_y <= s1_y;   s2_x <= s1_x;   s2_c <= s1_c;

            // finished when everything has been issued and the pipeline has drained
            if (busy_r && issue_done && !l1 && !l2 && !feeding && !s1_valid && !s2_valid) begin
                busy_r <= 1'b0;  issue_done <= 1'b0;  done_r <= 1'b1;
            end
        end
    end

    assign busy      = busy_r;
    assign done      = done_r;
    assign out_valid = rq_valid;
    assign out_data  = rq_y;
    assign out_y     = s2_y;
    assign out_x     = s2_x;
    assign out_c     = s2_c[OCB-1:0];
endmodule