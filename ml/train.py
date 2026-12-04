"""Train the autoencoder on NORMAL data only (Week 3).

Usage:
    python train.py --simulate 120
    python train.py --wav normal1.wav normal2.wav --epochs 60
Needs PyTorch: pip install torch
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "dsp"))
from autoencoder import Autoencoder  # noqa: E402
from dataset import N_BINS, Normalizer, frames_from_signal, simulate_normal  # noqa: E402
from detect import smooth_errors, threshold_from_errors  # noqa: E402
from spectrogram import load_wav  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Train the anomaly autoencoder")
    ap.add_argument("--wav", nargs="*", help="normal recordings")
    ap.add_argument("--simulate", type=float, default=0,
                    help="seconds of simulated normal hum to train on")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--fmin", type=float, default=50)
    ap.add_argument("--fmax", type=float, default=3000)
    ap.add_argument("--out", default=os.path.join(HERE, "models"))
    args = ap.parse_args()

    torch.manual_seed(0)
    signals = [load_wav(p) for p in (args.wav or [])]
    if args.simulate:
        signals.append((simulate_normal(args.simulate, 44100, seed=123), 44100))
    if not signals:
        raise SystemExit("Give --wav files or --simulate SECONDS")

    frames = np.concatenate(
        [frames_from_signal(x, r, args.fmin, args.fmax)[1] for x, r in signals])
    norm = Normalizer().fit(frames)
    X = torch.from_numpy(norm.transform(frames))
    print(f"Training on {len(X)} normal frames")

    model = Autoencoder(N_BINS)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    for epoch in range(args.epochs):
        perm = torch.randperm(len(X))
        total = 0.0
        for i in range(0, len(X), 256):
            batch = X[perm[i:i + 256]]
            opt.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch + 1:3d}  loss {total / len(X):.4f}")

    model.eval()
    with torch.no_grad():
        errs = ((X - model(X)) ** 2).mean(dim=1).numpy()
    thr = threshold_from_errors(smooth_errors(errs))

    os.makedirs(args.out, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.out, "autoencoder.pt"))
    norm.save(os.path.join(args.out, "norm.json"))
    import json
    with open(os.path.join(args.out, "threshold.json"), "w") as f:
        json.dump({"threshold": thr}, f)
    print(f"Saved model to {args.out}, threshold {thr:.4f}")


if __name__ == "__main__":
    main()
