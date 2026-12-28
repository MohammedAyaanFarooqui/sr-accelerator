// 8N1, LSB first. N = nearest integer clocks per bit.
module uart #(parameter N=25)(
 input wire clk,rst,rx,send,input wire [7:0] data,
 output wire tx,ready,output reg [7:0] received,output reg valid);
 reg meta,sync;
 reg [9:0] rc,tc,frame;
 reg [3:0] ri,ti;
 always @(posedge clk) begin
  meta<=rx; sync<=meta;
  valid<=0;
  if(rst) begin ri<=0; rc<=0; end
  else if(ri==0) begin
   if(!sync) begin ri<=1; rc<=N/2-1; end
  end else if(rc!=0) rc<=rc-1'b1;
  else begin
   rc<=N-1;
   if(ri==1) ri<=sync ? 0:2;
   else if(ri==10) begin valid<=sync; ri<=0; end
   else begin received<={sync,received[7:1]}; ri<=ri+1'b1; end
  end
 end
 assign ready=(ti==0);
 assign tx=ready ? 1'b1 : frame[0];
 always @(posedge clk) begin
  if(rst) ti<=0;
  else if(ready) begin
   if(send) begin frame<={1'b1,data,1'b0}; tc<=N-1; ti<=10; end
  end else if(tc!=0) tc<=tc-1'b1;
  else begin frame<={1'b1,frame[9:1]}; ti<=ti-1'b1; tc<=N-1; end
 end
endmodule
