`timescale 1ns/1ps
module tb;
 parameter N=8;
 reg clk=0,rx=1;
 wire tx,h,l,b;
 board_top #(.N(N)) dut(clk,rx,tx,h,l,b);
 always #10 clk=~clk;
 reg [7:0] request[0:3651],answer[0:1026];
 integer j;
 task put;
 input [7:0] v;
 integer i;
 begin
  @(negedge clk); rx=0;
  for(i=0;i<8;i=i+1) begin repeat(N) @(negedge clk); rx=v[i]; end
  repeat(N) @(negedge clk); rx=1; repeat(N-1) @(negedge clk);
 end
 endtask
 task get;
 input [7:0] v;
 integer i;
 reg [7:0] got;
 begin
  @(negedge tx);
  repeat(N+N/2) @(negedge clk);
  for(i=0;i<8;i=i+1) begin got[i]=tx; repeat(N) @(negedge clk); end
  if(got!==v || tx!==1) $fatal(1,"byte %d got %h need %h",j,got,v);
 end
 endtask
 initial begin
  $readmemh("sim/request.mem",request); $readmemh("sim/answer.mem",answer);
  repeat(160) @(posedge clk);
  for(j=0;j<3392;j=j+1) put(request[j]);
  get(6);
  if(l!==0) $fatal(1,"not loaded");
  for(j=3392;j<3651;j=j+1) put(request[j]);
  put(request[3651]^8'h01); get(21);
  for(j=3392;j<3652;j=j+1) put(request[j]);
  for(j=0;j<1027;j=j+1) get(answer[j]);
  $display("PASS model ACK, corrupt tile NAK, 1024 pixels and CRC"); $finish;
 end
 initial begin repeat(1600000+50000*N) @(posedge clk); $fatal(1,"timeout state %d",dut.state); end
endmodule
