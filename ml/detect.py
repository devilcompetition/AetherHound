"""Anomaly detection from reconstruction error (Week 3).

Usage:
    python detect.py ../data/samples/sim_sos.wav --baseline
    python detect.py recording.wav --model-dir models
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "dsp"))
sys.path.insert(0, os.path.join(HERE, "..", "cli"))
from baseline import PCAReconstructor  # noqa: E402
from dataset import (Normalizer, bin_centers, frames_from_signal,  # noqa: E402
                     simulate_normal)
from spectrogram import check_pattern, detect_segments, load_wav  # noqa: E402


def frame_errors(reconstruct, frames_norm):
    """Mean squared reconstruction error per frame."""
    return ((frames_norm - reconstruct(frames_norm)) ** 2).mean(axis=1)


def smooth_errors(errors, width=9):
    """Moving average over `width` frames. Removes single-frame noise spikes
    so that one keyed pulse becomes one clean segment."""
    kernel = np.ones(width) / width
    padded = np.pad(errors, width // 2, mode="edge")
    return np.convolve(padded, kernel, mode="valid")[:len(errors)]


def threshold_from_errors(errors, k=6.0):
    """Threshold from smoothed NORMAL errors: mean + k standard deviations."""
    return float(errors.mean() + k * errors.std())


def analyse(x, rate, reconstruct, norm, threshold, fmin=50.0, fmax=3000.0):
    """Run the full detector on a signal. Returns a result dict."""
    times, frames = frames_from_signal(x, rate, fmin, fmax)
    errors = smooth_errors(frame_errors(reconstruct, norm.transform(frames)))
    segments = detect_segments(errors, times, threshold=threshold)
    structured, groups = check_pattern(segments)
    flagged = errors > threshold
    freq = None
    if flagged.any():
        dev = np.abs(norm.transform(frames)[flagged]).mean(axis=0)
        freq = float(bin_centers(rate, fmin, fmax, frames.shape[1])[int(np.argmax(dev))])
    return {"alert": bool(structured), "segments": segments, "groups": groups,
            "frequency_hz": freq, "max_error": float(errors.max()),
            "threshold": threshold, "flagged_fraction": float(flagged.mean())}


def fit_baseline(seconds=60, rate=44100, fmin=50.0, fmax=3000.0):
    """Fit the PCA baseline on simulated normal hum. Returns the 3 parts."""
    x = simulate_normal(seconds, rate, seed=123)
    _, frames = frames_from_signal(x, rate, fmin, fmax)
    norm = Normalizer().fit(frames)
    model = PCAReconstructor().fit(norm.transform(frames))
    errs = smooth_errors(frame_errors(model.reconstruct, norm.transform(frames)))
    return model.reconstruct, norm, threshold_from_errors(errs)


def load_autoencoder(model_dir):
    """Load a trained PyTorch autoencoder. Returns the 3 parts."""
    import torch
    from autoencoder import Autoencoder
    norm = Normalizer.load(os.path.join(model_dir, "norm.json"))
    with open(os.path.join(model_dir, "threshold.json")) as f:
        threshold = json.load(f)["threshold"]
    model = Autoencoder()
    model.load_state_dict(torch.load(os.path.join(model_dir, "autoencoder.pt")))
    model.eval()

    def reconstruct(X):
        with torch.no_grad():
            return model(torch.from_numpy(X)).numpy()
    return reconstruct, norm, threshold


def main():
    ap = argparse.ArgumentParser(description="Reconstruction-error detector")
    ap.add_argument("wav")
    ap.add_argument("--model-dir", default=os.path.join(HERE, "models"))
    ap.add_argument("--baseline", action="store_true",
                    help="use the NumPy PCA baseline instead of PyTorch")
    ap.add_argument("--fmin", type=float, default=50)
    ap.add_argument("--fmax", type=float, default=3000)
    ap.add_argument("--log", default="logs/detections.csv")
    args = ap.parse_args()

    x, rate = load_wav(args.wav)
    if args.baseline:
        reconstruct, norm, thr = fit_baseline(rate=rate, fmin=args.fmin, fmax=args.fmax)
    else:
        reconstruct, norm, thr = load_autoencoder(args.model_dir)
    res = analyse(x, rate, reconstruct, norm, thr, args.fmin, args.fmax)

    print(f"Threshold {res['threshold']:.3f}, max error {res['max_error']:.3f}, "
          f"flagged frames {res['flagged_fraction'] * 100:.1f}%")
    for s, e in res["segments"]:
        print(f"  anomalous {s:6.2f}s -> {e:6.2f}s")
    if res["alert"]:
        from alerts import alert
        from logger import log_detection
        freq = res["frequency_hz"]
        alert(f"COVERT CHANNEL SUSPECTED near {freq:.0f} Hz")
        for s, e in res["segments"]:
            log_detection(args.log, s, freq, e - s, res["max_error"])
        print(f"Logged to {args.log}")
    else:
        print("No structured anomaly found.")


if __name__ == "__main__":
    main()
