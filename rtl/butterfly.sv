// Radix-2 DIT butterfly, bit-exact with fft.fixed_fft.butterfly (the Python model).
//
//   top = R[(t*2^F + W*b) / 2^SH],  bot = R[(t*2^F - W*b) / 2^SH],  F = BW-1
//   SH = F+1 when SCALE (divide by 2 per stage), else F.
//   R  = round half up (add 2^(SH-1), arithmetic shift) when ROUND, else floor.
//   bypass = 1 skips the multiplier (W = 1, which does not fit in Q1.(BW-1)).
//   Results saturate to B bits; ovf flags any saturation.
//
// All arithmetic is full precision in W = B + BW + 3 bits, so nothing wraps.

module requant #(
    parameter int W = 40,
    parameter int B = 16,
    parameter int SH = 16,
    parameter bit ROUND = 1
) (
    input  logic signed [W-1:0] v,
    output logic signed [B-1:0] q,
    output logic                ovf
);
    localparam logic signed [W-1:0] MAXV = (W'(1) <<< (B - 1)) - W'(1);
    localparam logic signed [W-1:0] MINV = -(W'(1) <<< (B - 1));
    logic signed [W-1:0] r;
    assign r   = ROUND ? ((v + (W'(1) <<< (SH - 1))) >>> SH) : (v >>> SH);
    assign ovf = (r > MAXV) || (r < MINV);
    assign q   = (r > MAXV) ? MAXV[B-1:0] : (r < MINV) ? MINV[B-1:0] : r[B-1:0];
endmodule


module butterfly #(
    parameter int B = 16,       // data word length
    parameter int BW = 16,      // twiddle word length
    parameter bit ROUND = 1,    // 1: round half up, 0: truncate (floor)
    parameter bit SCALE = 1     // 1: divide by 2 (forward FFT stage)
) (
    input  logic signed [B-1:0]  t_re, t_im, b_re, b_im,
    input  logic signed [BW-1:0] w_re, w_im,
    input  logic                 bypass,
    output logic signed [B-1:0]  top_re, top_im, bot_re, bot_im,
    output logic                 ovf
);
    localparam int F = BW - 1;
    localparam int SH = SCALE ? F + 1 : F;
    localparam int W = B + BW + 3;

    logic signed [W-1:0] p_re, p_im, ts_re, ts_im;
    logic [3:0] o;

    assign ts_re = W'(t_re) <<< F;
    assign ts_im = W'(t_im) <<< F;
    always_comb begin
        if (bypass) begin
            p_re = W'(b_re) <<< F;
            p_im = W'(b_im) <<< F;
        end else begin
            p_re = W'(b_re) * W'(w_re) - W'(b_im) * W'(w_im);
            p_im = W'(b_re) * W'(w_im) + W'(b_im) * W'(w_re);
        end
    end

    requant #(.W(W), .B(B), .SH(SH), .ROUND(ROUND)) q0 (.v(ts_re + p_re), .q(top_re), .ovf(o[0]));
    requant #(.W(W), .B(B), .SH(SH), .ROUND(ROUND)) q1 (.v(ts_im + p_im), .q(top_im), .ovf(o[1]));
    requant #(.W(W), .B(B), .SH(SH), .ROUND(ROUND)) q2 (.v(ts_re - p_re), .q(bot_re), .ovf(o[2]));
    requant #(.W(W), .B(B), .SH(SH), .ROUND(ROUND)) q3 (.v(ts_im - p_im), .q(bot_im), .ovf(o[3]));
    assign ovf = |o;
endmodule
