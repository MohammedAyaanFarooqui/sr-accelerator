module pe #(parameter W = 8, parameter ACC = 32) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  en,
    input  wire signed [W-1:0]   a_in,
    input  wire signed [W-1:0]   b_in,
    output reg  signed [W-1:0]   a_out,
    output reg  signed [W-1:0]   b_out,
    output reg  signed [ACC-1:0] acc
);
    always @(posedge clk) begin
        if (rst) begin
            a_out <= 0;
            b_out <= 0;
            acc   <= 0;
        end else if (en) begin
            acc   <= acc + a_in * b_in;
            a_out <= a_in;
            b_out <= b_in;
        end
    end
endmodule