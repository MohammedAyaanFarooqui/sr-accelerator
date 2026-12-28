module tapmem #(
    parameter RB = 4,     // log2 of the number of stored rows
    parameter XB = 5,     // log2 of the maximum image width
    parameter CB = 4      // log2 of the maximum channel count
) (
    input  wire          clk,

    // write port: one value per clock
    input  wire          wr_en,
    input  wire [9:0]    wr_y,
    input  wire [9:0]    wr_x,
    input  wire [CB-1:0] wr_c,
    input  wire [7:0]    wr_data,

    // read port: output pixel (y, x), tap (ky, kx) of channel c
    input  wire [9:0]    y,
    input  wire [9:0]    x,
    input  wire [2:0]    ky,
    input  wire [2:0]    kx,
    input  wire [CB-1:0] c,
    input  wire [2:0]    pad,      // kernel radius: 2 for 5x5, 1 for 3x3
    input  wire [9:0]    img_h,
    input  wire [9:0]    img_w,
    output wire [7:0]    rd_data   // valid one clock after the address is presented
);
    reg [7:0] mem [0:(1 << (RB + XB + CB)) - 1];

    // Input pixel coordinates, which can go negative at the top/left edges.
    wire signed [11:0] iy = $signed({2'b00, y}) + $signed({9'b0, ky}) - $signed({9'b0, pad});
    wire signed [11:0] ix = $signed({2'b00, x}) + $signed({9'b0, kx}) - $signed({9'b0, pad});

    wire oob = (iy < 12'sd0) || (iy >= $signed({2'b00, img_h})) ||
               (ix < 12'sd0) || (ix >= $signed({2'b00, img_w}));

    // Address = {row, column, channel}: the fields are concatenated, no multipliers.
    wire [RB+XB+CB-1:0] waddr = {wr_y[RB-1:0], wr_x[XB-1:0], wr_c};
    wire [RB+XB+CB-1:0] raddr = {iy[RB-1:0],   ix[XB-1:0],   c};

    reg [7:0] raw;
    reg       oob_q;

    always @(posedge clk) begin
        if (wr_en) mem[waddr] <= wr_data;
        raw   <= mem[raddr];
        oob_q <= oob;
    end

    assign rd_data = oob_q ? 8'd0 : raw;
endmodule