module board_top #(parameter N=33)(
 input wire clk50,uart_rx,output wire uart_tx,heartbeat_n,loaded_n,busy_n);
 wire clk=clk50;
 reg [7:0] por=0;
 wire rst=!por[7];
 reg [24:0] ticks;
 always @(posedge clk) begin
  if(rst) por<=por+1'b1;
  if(rst) ticks<=0; else ticks<=ticks+1'b1;
 end
 assign heartbeat_n=~ticks[24];
 // CRC-16/CCITT-FALSE, high byte first on wire
 function [15:0] update;
  input [15:0] crc;
  input [7:0] d;
  integer k;
  begin
   update=crc^{d,8'b0};
   for(k=0;k<8;k=k+1)
    update=(update<<1)^(update[15]?16'h1021:16'h0000);
  end
 endfunction
 localparam SYNC=0,CMD=1,BODY=2,HI=3,LO=4,GO=5,RUN=6,ACK=7,NAK=8,DATA=9,TH=10,TL=11;
 reg [3:0] state;
 reg [11:0] pos;
 reg [15:0] crc;
 reg [7:0] hi;
 reg loaded,model,crop_reply;
 // C sends the central 16x16. T returns the entire 32x32.
 wire [4:0] crop_y = 5'd8 + {1'b0,pos[7:4]};
 wire [4:0] crop_x = 5'd8 + {1'b0,pos[3:0]};
 wire [9:0] reply_addr = crop_reply ? {crop_y,crop_x} : pos[9:0];
 reg [25:0] timer;
 wire [7:0] r;
 wire valid,ready;
 wire [7:0] q;
 wire [7:0] d=state==ACK?8'h06:state==NAK?8'h15:state==TH?crc[15:8]:state==TL?crc[7:0]:q;
 uart #(.N(N)) io(clk,rst,uart_rx,state>=ACK,d,uart_tx,ready,r,valid);
 assign loaded_n=!loaded;
 assign busy_n=(state==SYNC);
 wire write=state==BODY && valid;
 wire iw=write && !model;
 wire mw=write && model;
 wire done,pv;
 wire [10:0] y,x;
 wire [7:0] pixel;
 // synchronous output buffer. One full byte time between address changes
 // and each new UART transmission.
 reg [7:0] result [0:1023];
 reg [7:0] readback;
 `ifdef SHARED_CORE
 // The input is consumed before layer 3 writes any output. Reuse the
 // output RAM for the input to save a block on the EP2C5.
 wire [7:0] image_addr;
 wire image_read;
 always @(posedge clk) begin
  if(iw || pv) result[iw?{2'b0,pos[7:0]}:{y[4:0],x[4:0]}]<=iw?r:pixel;
  readback<=result[image_read?{2'b0,image_addr}:reply_addr];
 end
 `else
 always @(posedge clk) begin
  if(pv) result[{y[4:0],x[4:0]}]<=pixel;
  readback<=result[reply_addr];
 end
 `endif
 assign q=readback;
 // 3280 weights, then 36 signed 24-bit little-endian biases
 reg [15:0] low;
 reg [1:0] phase;
 reg [5:0] bi;
 always @(posedge clk) begin
  if(state==CMD) begin phase<=0; bi<=0; end
  else if(mw && pos>=3280) begin
   low<={r,low[15:8]};
   if(phase==2) begin phase<=0; bi<=bi+1'b1; end
   else phase<=phase+1'b1;
  end
 end
 wire ww=mw && pos<3280;
 wire bw=mw && pos>=3280 && phase==2;
 wire [1:0] sel=pos<3280 ? (pos<400?1:pos<2704?2:3) : (bi<16?1:bi<32?2:3);
 wire [15:0] wa=pos<400?pos:pos<2704?pos-400:pos-2704;
`ifdef SHARED_CORE
 shared_core core(.clk(clk),.rst(rst),.ww(ww),.wa(pos),.wd(r),.bw(bw),.bi(bi),.bd({r[3:0],low}),
 .iq(readback),.image_addr(image_addr),.image_read(image_read),.start(state==GO),.done(done),.pv(pv),.y(y),.x(x),.pixel(pixel));
`else
 sr_top core(.clk(clk),.rst(rst),.ld_sel(sel),.ld_w_we(ww),.ld_w_addr(wa),.ld_w_data(r),
 .ld_b_we(bw),.ld_b_addr({4'b0,bi[3:0]}),.ld_b_data({r,low}),
 .in_we(iw),.in_y({6'b0,pos[7:4]}),.in_x({6'b0,pos[3:0]}),.in_data(r),
 .start(state==GO),.busy(),.done(done),.pix_valid(pv),.pix_y(y),.pix_x(x),.pix_data(pixel));
`endif
 reg [10:0] pixels;
 always @(posedge clk) begin
  if(rst) begin state<=SYNC; loaded<=0; timer<=0; pos<=0; model<=0; crop_reply<=0; end
  else begin
   if(valid || state==SYNC || state>=ACK) timer<=0;
   else timer<=timer+1'b1;
   if(state==GO) pixels<=0;
   else if(pv) pixels<=pixels+1'b1;
   case(state)
    SYNC: if(valid && r==8'ha5) state<=CMD;
    CMD: if(valid) begin
     pos<=0; crc<=update(16'hffff,r);
     if(r==8'h4d) begin model<=1; loaded<=0; state<=BODY; end
     else if((r==8'h54 || r==8'h43) && loaded) begin
       model<=0; crop_reply<=(r==8'h43); state<=BODY;
     end
     else state<=NAK;
    end
    BODY: if(valid) begin
     crc<=update(crc,r); pos<=pos+1'b1;
     if(pos==(model?3387:255)) state<=HI;
    end
    HI: if(valid) begin hi<=r; state<=LO; end
    LO: if(valid) begin
     if(crc!={hi,r}) state<=NAK;
     else if(model) begin loaded<=1; state<=ACK; end
     else state<=GO;
    end
    GO: state<=RUN;
    RUN: if(done) begin pos<=0; crc<=16'hffff; state<=pixels==1024?ACK:NAK; end
    ACK: if(ready) state<=model?SYNC:DATA;
    NAK: if(ready) state<=SYNC;
    DATA: if(ready) begin
     crc<=update(crc,q);
     pos<=pos+1'b1;
     if(pos==(crop_reply ? 12'd255 : 12'd1023)) state<=TH;
    end
    TH: if(ready) state<=TL;
    TL: if(ready) state<=SYNC;
    default: state<=SYNC;
   endcase
   if(&timer) begin state<=SYNC; timer<=0; end
  end
 end
endmodule
