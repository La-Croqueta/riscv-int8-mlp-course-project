`timescale 1ns/1ps

module multiplier_tb;
    logic [31:0] a;
    logic [31:0] b;
    wire [31:0] result;

    integer_multiplier dut (.a(a), .b(b), .result(result));

    task automatic check_product(
        input logic [31:0] lhs,
        input logic [31:0] rhs,
        input logic [31:0] expected
    );
        a = lhs;
        b = rhs;
        #1;
        if (result !== expected)
            $fatal(1, "%h * %h returned %h, expected %h", a, b, result, expected);
    endtask

    initial begin
        check_product(32'h00000000, 32'hffffffff, 32'h00000000);
        check_product(32'h00000006, 32'h00000007, 32'h0000002a);
        check_product(32'hfffffffa, 32'h00000007, 32'hffffffd6);
        check_product(32'h00000007, 32'hfffffffa, 32'hffffffd6);
        check_product(32'hfffffffa, 32'hfffffff9, 32'h0000002a);
        check_product(32'h80000000, 32'hffffffff, 32'h80000000);
        check_product(32'h7fffffff, 32'h00000002, 32'hfffffffe);
        check_product(32'h00010000, 32'h00010000, 32'h00000000);
        $display("8/8 standalone MUL cases passed.");
        $finish;
    end
endmodule