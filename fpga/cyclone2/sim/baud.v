`timescale 1ns/1ps
module baud;
 reg clk=0,rx=1,rst=1,send=0;
 wire tx,ready,valid;
 wire [7:0] data;
 reg [7:0] v=8'ha6;
 integer i;
 always #10 clk=~clk;
 uart u(clk,rst,rx,send,v,tx,ready,data,valid);
 initial begin
  #200 rst=0;
  #103 rx=0;
  for(i=0;i<8;i=i+1) begin #8680.556 rx=v[i]; end
  #8680.556 rx=1;
  wait(valid);
  if(data!==v) $fatal(1,"RX");
  @(negedge clk); send=1;
  @(negedge tx); @(negedge clk); send=0;
  #13020;
  for(i=0;i<8;i=i+1) begin
   if(tx!==v[i]) $fatal(1,"TX");
   #8680.556;
  end
  if(tx!==1) $fatal(1,"stop");
  $display("PASS 115200 baud"); $finish;
 end
 initial begin #250000; $fatal(1,"timeout"); end
endmodule
