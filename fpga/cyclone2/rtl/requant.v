module requant #(
    parameter ACCW = 20,                 // accumulator width, from the worst-case bound
    parameter M0W  = 15,                 // m0 is a 15-bit unsigned integer
    parameter PW   = ACCW + M0W + 1      // product width: 36 bits
) (
    input  wire                   clk,
    input  wire                   rst,
    input  wire                   valid_in,
    input  wire signed [ACCW-1:0] acc,
    input  wire        [M0W-1:0]  m0,
    input  wire        [4:0]      shift,
    output reg                    valid_out,
    output reg         [7:0]      y
);
    // ---- Stage 1: multiply ----
    wire signed [M0W:0]  m0_s   = $signed({1'b0, m0});   // unsigned m0 -> positive signed
    wire signed [PW-1:0] prod_w = acc * m0_s;
    reg  signed [PW-1:0] prod;
    reg         [4:0]    shift_q;
    reg                  v1;

    // ---- Stage 2: round, shift, clamp ----
    wire signed [PW-1:0] one     = 1;
    wire signed [PW-1:0] half    = one <<< (shift_q - 5'd1);   // 1 << (shift-1)
    wire signed [PW-1:0] rounded = prod + half;
    wire signed [PW-1:0] shifted = rounded >>> shift_q;        // arithmetic shift
    wire        [7:0]    clamped = (shifted < 0)   ? 8'd0   :
                                   (shifted > 255) ? 8'd255 : shifted[7:0];

    always @(posedge clk) begin
        prod    <= prod_w;
        shift_q <= shift;
        y       <= clamped;
        if (rst) begin
            v1        <= 1'b0;
            valid_out <= 1'b0;
        end else begin
            v1        <= valid_in;
            valid_out <= v1;
        end
    end
endmodule