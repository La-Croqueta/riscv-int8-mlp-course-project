"""Generate assembly for the fixed 64-6-10 integer MLP."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def kernel(shift,hardware):
    multiply='mul x10,x10,x11' if hardware else 'jal x1,software_multiply'
    code=f'''# Fixed 64-6-10 INT8 MLP. Only general RV32 subset operations are used.
# W1=0, W2=384, B1=448, B2=472; input=1024, hidden=1088.
# Accumulators=1104, logits=1136, predicted class=1180.
addi x8,x0,0
addi x12,x0,448
addi x13,x0,1088
addi x24,x0,1104
addi x6,x0,6
addi x19,x0,127
hidden_neuron:
lw x5,0(x12)
addi x9,x0,1024
addi x7,x0,64
hidden_dot:
lbu x10,0(x9)
lb x11,0(x8)
{multiply}
add x5,x5,x10
addi x9,x9,1
addi x8,x8,1
addi x7,x7,-1
bne x7,x0,hidden_dot
sw x5,0(x24)
blt x5,x0,hidden_zero
addi x5,x5,{1<<(shift-1)}
srai x5,x5,{shift}
bge x19,x5,hidden_store
addi x5,x0,127
jal x0,hidden_store
hidden_zero:
addi x5,x0,0
hidden_store:
sb x5,0(x13)
addi x13,x13,1
addi x24,x24,4
addi x12,x12,4
addi x6,x6,-1
bne x6,x0,hidden_neuron
addi x8,x0,384
addi x12,x0,472
addi x13,x0,1136
addi x6,x0,10
output_neuron:
lw x5,0(x12)
addi x9,x0,1088
addi x7,x0,6
output_dot:
lbu x10,0(x9)
lb x11,0(x8)
{multiply}
add x5,x5,x10
addi x9,x9,1
addi x8,x8,1
addi x7,x7,-1
bne x7,x0,output_dot
sw x5,0(x13)
addi x13,x13,4
addi x12,x12,4
addi x6,x6,-1
bne x6,x0,output_neuron
addi x8,x0,1136
lw x22,0(x8)
addi x23,x0,0
addi x6,x0,1
addi x7,x0,10
argmax:
addi x8,x8,4
lw x5,0(x8)
bge x22,x5,keep_best
add x22,x5,x0
add x23,x6,x0
keep_best:
addi x6,x6,1
bne x6,x7,argmax
sw x23,1180(x0)
ebreak
'''
    if not hardware:
        code+='''
# Multiply nonnegative input x10 by signed INT8 weight x11; x28-x30 scratch.
# Branches are data dependent; no special zero-skipping hardware is present.
software_multiply:
addi x28,x0,0
addi x29,x0,0
bge x11,x0,multiply_loop
sub x11,x0,x11
addi x29,x0,1
multiply_loop:
andi x30,x11,1
beq x30,x0,no_add
add x28,x28,x10
no_add:
slli x10,x10,1
srli x11,x11,1
bne x11,x0,multiply_loop
beq x29,x0,multiply_return
sub x28,x0,x28
multiply_return:
add x10,x28,x0
jalr x0,0(x1)
'''
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "ml/artifacts/model_int8.json")
    parser.add_argument("--out", type=Path, default=ROOT / "build/assembly")
    args = parser.parse_args()
    if args.out.exists() and not args.out.is_dir():
        parser.error("--out must be a directory")
    model = json.loads(args.model.read_text(encoding="utf-8"))
    if model["shape"] != [64, 6, 10] or not 1 <= model["hidden_shift"] <= 11:
        parser.error("the assembly requires a 64-6-10 model and a hidden shift of 1-11")
    args.out.mkdir(parents=True, exist_ok=True)
    for mode, hardware in (("mul", True), ("software", False)):
        program = args.out / f"mlp_int8_{mode}.s.txt"
        program.write_text(kernel(model["hidden_shift"], hardware), encoding="utf-8")
        print(program)


if __name__ == "__main__":
    main()
