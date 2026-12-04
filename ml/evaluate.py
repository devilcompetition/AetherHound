"""Evaluate the detector: precision, recall and false-positive rate (Week 3).

Each trial is one simulated 10-second recording. NORMAL = hum only, COVERT =
hum plus a keyed tone. A trial counts as flagged when the detector raises an alert.

Usage:
    python evaluate.py --baseline
    python evaluate.py --model-dir models
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
from dataset import simulate_covert, simulate_normal  # noqa: E402
from detect import analyse, fit_baseline, load_autoencoder  # noqa: E402

RATE = 44100


def evaluate(reconstruct, norm, threshold, trials=20, amp=0.1):
    tp = fp = tn = fn = 0
    for i in range(trials):
        normal = simulate_normal(10, RATE, seed=1000 + i)
        covert = simulate_covert("SOS", 1000.0, 0.3, RATE, amp=amp, seed=2000 + i)
        if analyse(normal, RATE, reconstruct, norm, threshold)["alert"]:
            fp += 1
        else:
            tn += 1
        if analyse(covert, RATE, reconstruct, norm, threshold)["alert"]:
            tp += 1
        else:
            fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall, "fpr": fpr}


def main():
    ap = argparse.ArgumentParser(description="Evaluate the detector")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--model-dir", default=os.path.join(HERE, "models"))
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--amp", type=float, default=0.1, help="covert tone amplitude")
    args = ap.parse_args()

    if args.baseline:
        reconstruct, norm, thr = fit_baseline()
    else:
        reconstruct, norm, thr = load_autoencoder(args.model_dir)
    r = evaluate(reconstruct, norm, thr, args.trials, args.amp)
    print(f"Trials per class: {args.trials}, tone amplitude {args.amp}")
    print(f"TP {r['tp']}  FP {r['fp']}  TN {r['tn']}  FN {r['fn']}")
    print(f"Precision {r['precision']:.2f}  Recall {r['recall']:.2f}  "
          f"False-positive rate {r['fpr']:.2f}")


if __name__ == "__main__":
    main()
