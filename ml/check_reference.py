"""Verify the archived fixed-point outputs with Python integer arithmetic."""

import argparse
import json
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def dense(inputs, weights, biases):
    return [
        bias + sum(x * w for x, w in zip(inputs, row, strict=True))
        for row, bias in zip(weights, biases, strict=True)
    ]


def run_model(pixels, model):
    accumulators = dense(pixels, model["w1"], model["b1"])
    shift = model["hidden_shift"]
    rounding = 1 << (shift - 1)
    hidden = [min((max(value, 0) + rounding) >> shift, 127) for value in accumulators]
    logits = dense(hidden, model["w2"], model["b2"])
    prediction = max(range(len(logits)), key=logits.__getitem__)
    return dict(hidden_acc=accumulators, hidden=hidden, logits=logits, prediction=prediction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ARTIFACTS / "model_int8.json")
    parser.add_argument("--samples", type=Path, default=ARTIFACTS / "samples.json")
    args = parser.parse_args()
    model = json.loads(args.model.read_text(encoding="utf-8"))
    samples = json.loads(args.samples.read_text(encoding="utf-8"))
    if not samples:
        parser.error("the sample file is empty")

    for sample in samples:
        for field, actual in run_model(sample["input"], model).items():
            if actual != sample[field]:
                raise SystemExit(
                    f"Dataset row {sample['dataset_index']}: {field} differs "
                    f"(expected {sample[field]}, got {actual})"
                )
    print(f"{len(samples)}/{len(samples)} integer reference cases matched at every layer.")


if __name__ == "__main__":
    main()