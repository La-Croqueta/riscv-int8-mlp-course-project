# INT8 MLP on a RISC-V Course Core

**ECE3700J · Introduction to Computer Organization**

This project runs a 64 → 6 → 10 handwritten-digit classifier on a five-stage RV32 course core. It adds a generic integer `MUL` unit, quantizes a PyTorch model to INT8 weights and activations with INT32 biases and accumulators, and exports two assembly kernels for comparing hardware and software multiplication.

## Results

| Measurement | Result |
| --- | ---: |
| Host test accuracy on 360 Digits samples, FP32 → INT8 | 95.28% → 95.00% |
| Weight and bias payload | 1,840 B → 508 B |
| Integrated RTL runs matching the reference at every layer | 24/24 across 12 inputs |
| Functional RTL cycles, software multiply → `MUL` | 390,006 → 138,474 |

The cycle counts compare the same INT8 workload in simulation. [Training results](ml/results/training_summary.json) · [Per-sample RTL results](ml/results/rtl_summary.json)

## Run

Use Python 3.12 from the repository root. The reference checker and assembly exporter use the Python standard library.

```sh
python ml/check_reference.py
python ml/export_assembly.py --out build/assembly
```

To retrain, install PyTorch, NumPy and scikit-learn, then run `python ml/train_export.py --out build/retrained`. The standalone [MUL testbench](sim/multiplier_tb.sv) can run in an HDL simulator. The integrated cycle benchmark uses the original course RTL.

The 12 input vectors and labels are selected rows from [scikit-learn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), originally published as [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) by E. Alpaydin and C. Kaynak. The selected rows were converted to JSON and paired with project reference outputs. Dataset license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).