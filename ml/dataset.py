"""Feature extraction for the anomaly model (Week 3).

Each time frame of the spectrogram, restricted to a frequency band and averaged
into N_BINS bins, becomes one feature vector. The model is trained on "normal"
frames only, so frames containing a keyed covert tone reconstruct badly.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "dsp"))
sys.path.insert(0, os.path.join(HERE, "..", "mock_malware"))
from morse import text_to_pattern  # noqa: E402
from spectrogram import compute_spectrogram  # noqa: E402

N_BINS = 64


def frames_from_signal(x, rate, fmin=50.0, fmax=3000.0, n_bins=N_BINS):
    """Return (times, features[n_frames, n_bins]) in dB."""
    freqs, times, S = compute_spectrogram(x, rate)
    mask = (freqs >= fmin) & (freqs <= fmax)
    sub = S[:, mask]
    groups = np.array_split(np.arange(sub.shape[1]), n_bins)
    feats = np.stack([sub[:, g].mean(axis=1) for g in groups], axis=1)
    return times, feats.astype(np.float32)


def bin_centers(rate, fmin=50.0, fmax=3000.0, n_bins=N_BINS, n_fft=2048):
    """Centre frequency (Hz) of each feature bin, matching frames_from_signal."""
    freqs = np.fft.rfftfreq(n_fft, 1.0 / rate)
    sel = freqs[(freqs >= fmin) & (freqs <= fmax)]
    groups = np.array_split(np.arange(len(sel)), n_bins)
    return np.array([sel[g].mean() for g in groups])


class Normalizer:
    """Per-bin standardisation fitted on normal data only."""

    def fit(self, frames):
        self.mean = frames.mean(axis=0)
        self.std = frames.std(axis=0) + 1e-6
        return self

    def transform(self, frames):
        return ((frames - self.mean) / self.std).astype(np.float32)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"mean": self.mean.tolist(), "std": self.std.tolist()}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        n = cls()
        n.mean = np.array(d["mean"], dtype=np.float32)
        n.std = np.array(d["std"], dtype=np.float32)
        return n


def simulate_normal(seconds, rate=44100, seed=0):
    """Simulated normal server-room hum: steady tones plus broadband noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * rate)) / rate
    hum = 0.05 * np.sin(2 * np.pi * 120 * t) + 0.03 * np.sin(2 * np.pi * 240 * t)
    return (hum + 0.02 * rng.standard_normal(len(t))).astype(np.float32)


def simulate_covert(message="SOS", freq=1000.0, unit_s=0.3, rate=44100,
                    amp=0.1, seed=0, lead_s=1.0):
    """Normal hum plus a Morse-keyed tone (simulated covert channel)."""
    pattern = text_to_pattern(message)
    total = 2 * lead_s + sum(u for _, u in pattern) * unit_s
    x = simulate_normal(total, rate, seed)
    pos = int(lead_s * rate)
    for is_on, units in pattern:
        n = int(units * unit_s * rate)
        if is_on:
            t = np.arange(n) / rate
            x[pos:pos + n] += amp * np.sin(2 * np.pi * freq * t)
        pos += n
    return x
