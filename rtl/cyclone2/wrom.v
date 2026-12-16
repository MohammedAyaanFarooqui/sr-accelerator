module wrom #(
    parameter WIDTH = 32,      // 8 bits per lane x number of lanes
    parameter DEPTH = 576,     // words = (output channels / lanes) * taps
    parameter AW    = 10       // address bits, at least log2(DEPTH)
) (
    input  wire             clk,

    // write port: a whole word at a time
    input  wire             we,
    input  wire [AW-1:0]    waddr,
    input  wire [WIDTH-1:0] wdata,

    // read port: every lane's weight at once, valid one clock after raddr
    input  wire [AW-1:0]    raddr,
    output reg  [WIDTH-1:0] rdata
);
    (* ramstyle = "M4K, no_rw_check" *) reg [WIDTH-1:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        rdata <= mem[raddr];
    end
endmodule