`timescale 1ns/1ps
module tb_pe;
    reg clk = 0, rst = 1, en = 0;
    reg  signed [7:0]  a_in = 0, b_in = 0;
    wire signed [7:0]  a_out, b_out;
    wire signed [31:0] acc;

    pe dut (.clk(clk), .rst(rst), .en(en),
            .a_in(a_in), .b_in(b_in),
            .a_out(a_out), .b_out(b_out), .acc(acc));

    always #5 clk = ~clk;

    initial begin
        $dumpfile("pe.vcd");
        $dumpvars(0, tb_pe);

        #20 rst = 0; en = 1;
        a_in = 3;  b_in = 4;   #10;    // after next clock edge: acc = 12
        a_in = -2; b_in = 5;   #10;    // after next clock edge: acc = 12 - 10 = 2
        a_in = 0;  b_in = 0;   #10;    // adds 0, so acc stays 2

        $display("acc = %0d (expected 2)", acc);
        if (acc === 32'sd2) $display("PASS"); else $display("FAIL");
        $finish;
    end
endmodule