module shared_core(input wire clk,rst,ww,input wire [11:0] wa,input wire [7:0] wd,
 input wire bw,input wire [5:0] bi,input wire [19:0] bd,input wire [7:0] iq,
 output wire [7:0] image_addr,output wire image_read,input wire start,output reg done,output wire pv,
 output wire [10:0] y,x,output wire [7:0] pixel);
 `include "params.vh"
 // 1. Convert sequential OIHW writes into four output-channel banks.
 // wa=0 also restarts the counters after an interrupted upload.
 reg [9:0] next_addr;
 reg [1:0] next_lane;
 reg [7:0] next_k;
 wire [9:0] wr_addr = (wa==0) ? 10'd0 : next_addr;
 wire [1:0] wr_lane = (wa==0) ? 2'd0 : next_lane;
 wire [7:0] wr_k = (wa==0) ? 8'd0 : next_k;
 wire [7:0] last_k = (wa<400) ? 8'd24 : 8'd143;
 always @(posedge clk) begin
   if(rst) begin next_addr<=0; next_lane<=0; next_k<=0; end
   else if(ww) begin
     if(wr_k==last_k) begin
       next_k<=0;
       next_lane<=wr_lane+1'b1;
       // Replay the same addresses until all four filters are stored.
       if(wr_lane==3) next_addr<=wr_addr+1'b1;
       else next_addr<=wr_addr-last_k;
     end else begin
       next_k<=wr_k+1'b1;
       next_addr<=wr_addr+1'b1;
       next_lane<=wr_lane;
     end
   end
 end

 // 2. One activation read shared across four filters.
 reg [7:0] features[0:8191];
 reg [1:0] layer,oc_group,send_lane,write_lane;
 reg [3:0] row,col,ic;
 reg [2:0] ky,kx;
 reg [9:0] tap;
 reg [3:0] bias_group;
 reg [7:0] fq;
 reg pad,en,first;
 wire [2:0] radius=layer==0?2:1;
 wire [2:0] endk=layer==0?4:2;
 wire [5:0] yy={2'b0,row}+ky-radius;
 wire [5:0] xx={2'b0,col}+kx-radius;
 wire final_tap=kx==endk && ky==endk && (layer==0 || ic==15);
 wire [9:0] base=layer==0?0:layer==1?100:676;
 wire [3:0] bb=layer==0?0:layer==1?4:8;
 localparam IDLE=0, ISSUE=1, DRAIN=2, ROUND=3, WAIT_RQ=4;
 reg [2:0] state;
 wire [7:0] a=pad?0:layer==0?iq:fq;
 assign image_addr={yy[3:0],xx[3:0]};
 assign image_read=state==ISSUE && layer==0;
 wire valid;
 always @(posedge clk) begin
   if(valid && layer!=2)
     features[{layer[0],row,col,oc_group,write_lane}]<=pixel;
   fq<=features[{layer[1],yy[3:0],xx[3:0],ic}];
   pad<=|yy[5:4] || |xx[5:4];
   first<=ic==0 && ky==0 && kx==0;
 end

 // 3. Four independent dot products. Each bank has one sync read port.
 wire signed [19:0] sums [0:3];
 genvar g;
 generate
   for(g=0;g<4;g=g+1) begin : lanes
    wire bank_we = ww && (wr_lane == g);
wire [9:0] bank_addr = ww ? wr_addr : tap;

wire [7:0] wq;

altsyncram #(
    .intended_device_family("Cyclone II"),
    .operation_mode("SINGLE_PORT"),
    .ram_block_type("M4K"),

    .width_a(8),
    .widthad_a(10),
    .numwords_a(1024),

    .width_byteena_a(1),
    .outdata_reg_a("UNREGISTERED")

) u_weights (

    .clock0(clk),
    .clocken0(1'b1),
    .aclr0(1'b0),

    .address_a(bank_addr),
    .addressstall_a(1'b0),

    .data_a(wd),
    .wren_a(bank_we),
    .rden_a(1'b1),

    .byteena_a(1'b1),
    .q_a(wq)
);

(* ramstyle = "logic" *)
reg [19:0] biases[0:8];

reg [19:0] bq;

always @(posedge clk) begin

    if(bw && bi[1:0]==g)
        biases[bi[5:2]] <= bd;

    bq <= biases[bias_group];

end
     mac u_mac(.clk(clk),.rst(rst),.en(en),.first(first),.x(a),
               .w(wq),.bias(bq),.acc(sums[g]));
   end
 endgenerate

 // 4. Reuse the original two-stage requantizer and byte write port.
 wire [14:0] multiplier=layer==0?M0_1:layer==1?M0_2:M0_3;
 wire [4:0] shift=layer==0?SHIFT_1:layer==1?SHIFT_2:SHIFT_3;
 wire signed [19:0] selected_sum=sums[send_lane];
 requant u_rq(.clk(clk),.rst(rst),.valid_in(state==ROUND),
   .acc(selected_sum),.m0(multiplier),.shift(shift),.valid_out(valid),.y(pixel));
 assign pv=valid && layer==2;
 assign y={6'b0,row,write_lane[1]};
 assign x={6'b0,col,write_lane[0]};

 // 5. Issue all taps, drain the synchronous read, then send four sums.
 // write_lane follows valid output, independently of the input selector.
 always @(posedge clk) begin
   done<=0;
   en<=state==ISSUE;
   if(rst) begin
     state<=IDLE; en<=0; send_lane<=0; write_lane<=0;
     layer<=0; row<=0; col<=0; oc_group<=0; ic<=0;
     ky<=0; kx<=0; tap<=0; bias_group<=0;
   end else begin
     if(valid) write_lane<=write_lane+1'b1;
     case(state)
       IDLE: if(start) begin
         state<=ISSUE; layer<=0; row<=0; col<=0; oc_group<=0; ic<=0;
         ky<=0; kx<=0; tap<=0; bias_group<=0;
         send_lane<=0; write_lane<=0;
       end
       ISSUE: begin
         if(tap!=819) tap<=tap+1'b1;
         if(final_tap) begin state<=DRAIN; kx<=0; ky<=0; ic<=0; end
         else if(kx!=endk) kx<=kx+1'b1;
         else begin
           kx<=0;
           if(ky!=endk) ky<=ky+1'b1;
           else begin ky<=0; ic<=ic+1'b1; end
         end
       end
       DRAIN: begin send_lane<=0; state<=ROUND; end
       ROUND: begin
         send_lane<=send_lane+1'b1;
         if(send_lane==3) state<=WAIT_RQ;
       end
       WAIT_RQ: if(valid && write_lane==3) begin
         state<=ISSUE;
         if(layer!=2 && oc_group!=3) begin
           oc_group<=oc_group+1'b1;
           bias_group<=bias_group+1'b1;
         end else begin
           oc_group<=0; tap<=base; bias_group<=bb;
           col<=col+1'b1;
           if(col==15) begin
             row<=row+1'b1;
             if(row==15) begin
               if(layer==2) begin done<=1; state<=IDLE; end
               else begin
                 layer<=layer+1'b1;
                 tap<=layer==0?100:676;
                 bias_group<=layer==0?4:8;
               end
             end
           end
         end
       end
       default: state<=IDLE;
     endcase
   end
 end
endmodule
