module mac #(
    parameter XW   = 8,     // activation width (unsigned)
    parameter WW   = 8,     // weight width (signed)
    parameter ACCW = 20     // accumulator width (signed), from the worst-case bound
) (
    input  wire                    clk,
    input  wire                    rst,
    input  wire                    en,      // take a product this cycle
    input  wire                    first,   // this product starts a new sum
    input  wire        [XW-1:0]    x,       // unsigned activation
    input  wire signed [WW-1:0]    w,       // signed weight
    input  wire signed [ACCW-1:0]  bias,    // loaded when first = 1
    output reg  signed [ACCW-1:0]  acc
);
    // A uint8 pixel is not a negative number, so prepend a 0 bit and then treat
    // it as signed. The product needs XW + WW + 1 bits.
    wire signed [XW+WW:0]  prod = $signed({1'b0, x}) * w;
    wire signed [ACCW-1:0] base = first ? bias : acc;

    always @(posedge clk) begin
        if (rst)     acc <= 0;
        else if (en) acc <= base + prod;
    end
endmodule