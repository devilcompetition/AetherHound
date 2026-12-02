"""Slow-envelope analysis for fan-speed Morse (real recordings).

A CPU fan cannot switch on and off in milliseconds, so fan_pulse.py with
--unit 3 changes the noise level slowly (seconds). Looking for a single strong
tone, as waterfall.py does, misses this. Instead:
  1. measure the broadband sound level over time (dB, smoothed),
  2. slide the known Morse ON/OFF template over it and compute the Pearson
     correlation r at every start offset,
  3. report the best r and offset. Use --control with a recording made
     WITHOUT fan_pulse to see what a "no signal" r looks like.

Usage:
    python cli/envelope.py data/raw/sos_fan_95s.wav --unit 3 --control data/raw/normal_30s.wav
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "dsp"))
sys.path.insert(0, os.path.join(HERE, "..", "mock_malware"))
from morse import text_to_pattern  # noqa: E402
from spectrogram import compute_spectrogram, load_wav  # noqa: E402

ENV_RATE = 10  # envelope samples per second


def level_envelope(x, rate, fmin, fmax, smooth_s=0.5):
    """Broadband level in dB at ENV_RATE samples/s, lightly smoothed."""
    freqs, times, S = compute_spectrogram(x, rate)
    mask = (freqs >= fmin) & (freqs <= fmax)
    power = (10 ** (S[:, mask] / 10)).mean(axis=1)
    db = 10 * np.log10(power + 1e-12)
    # average frames into exact 1/ENV_RATE second bins (frame spacing is not
    # an integer divisor of the envelope rate, so bin by time, not by count)
    idx = np.floor(times * ENV_RATE).astype(int)
    counts = np.bincount(idx)
    env = np.bincount(idx, weights=db) / np.maximum(counts, 1)
    env = env[counts > 0]
    w = max(1, int(smooth_s * ENV_RATE))
    padded = np.pad(env, w // 2, mode="edge")
    return np.convolve(padded, np.ones(w) / w, mode="valid")[:len(env)]


def template(message, unit_s):
    """Morse ON(1)/OFF(0) series at ENV_RATE for the message."""
    out = []
    for is_on, units in text_to_pattern(message):
        out += [1.0 if is_on else 0.0] * int(round(units * unit_s * ENV_RATE))
    return np.array(out)


def best_match(env, tmpl):
    """Slide tmpl over env. Returns (best_r, best_offset_s, all_r)."""
    n = len(tmpl)
    if len(env) < n:
        raise SystemExit("Recording is shorter than the Morse pattern")
    t = tmpl - tmpl.mean()
    rs = []
    for k in range(len(env) - n + 1):
        w = env[k:k + n]
        w = w - w.mean()
        denom = np.sqrt((w ** 2).sum() * (t ** 2).sum()) + 1e-12
        rs.append(float((w * t).sum() / denom))
    rs = np.array(rs)
    i = int(rs.argmax())
    return float(rs[i]), i / ENV_RATE, rs


def ascii_plot(env, width=60):
    lo, hi = env.min(), env.max()
    for sec in range(0, len(env) // ENV_RATE):
        v = env[sec * ENV_RATE:(sec + 1) * ENV_RATE].mean()
        bar = int((v - lo) / (hi - lo + 1e-9) * width)
        print(f"{sec:4d}s {'#' * bar}")


def main():
    ap = argparse.ArgumentParser(description="Fan-speed Morse envelope matcher")
    ap.add_argument("wav")
    ap.add_argument("--message", default="SOS")
    ap.add_argument("--unit", type=float, default=3.0)
    ap.add_argument("--fmin", type=float, default=100)
    ap.add_argument("--fmax", type=float, default=8000)
    ap.add_argument("--control", help="recording WITHOUT the pulses, for comparison")
    ap.add_argument("--plot", action="store_true", help="print level vs time")
    args = ap.parse_args()

    tmpl = template(args.message, args.unit)
    x, rate = load_wav(args.wav)
    env = level_envelope(x, rate, args.fmin, args.fmax)
    r, off, _ = best_match(env, tmpl)
    print(f"{args.wav}: best match r = {r:.2f} at start offset {off:.1f}s "
          f"(level range {env.min():.1f} to {env.max():.1f} dB)")
    if args.plot:
        ascii_plot(env)
    if args.control:
        xc, rc = load_wav(args.control)
        envc = level_envelope(xc, rc, args.fmin, args.fmax)
        pad = len(tmpl) - len(envc)
        if pad > 0:  # control shorter than pattern: repeat it to fit
            envc = np.tile(envc, int(np.ceil(len(tmpl) / len(envc)) + 1))
        rcn, offc, _ = best_match(envc, tmpl)
        print(f"{args.control}: best match r = {rcn:.2f} (control, no pulses)")
        verdict = "clearly above" if r - rcn > 0.2 else "NOT clearly above"
        print(f"Recording is {verdict} the control (difference {r - rcn:+.2f}).")


if __name__ == "__main__":
    main()
