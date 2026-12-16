`timescale 1ns/1ps
// Generic signed integer MUL, low 32 bits. No ML-specific instruction or MAC.
// A combinational implementation for functional simulation, not a timing claim.
module integer_multiplier(input wire [31:0] a,b,output wire [31:0] result);
    wire signed [63:0] product=$signed(a)*$signed(b);
    assign result=product[31:0];
endmodule
