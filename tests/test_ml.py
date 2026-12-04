"""Tests for the anomaly pipeline. Uses the NumPy PCA baseline, so no PyTorch needed."""
import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "ml"))

from dataset import simulate_covert, simulate_normal
from detect import analyse, fit_baseline

RATE = 44100


def _setup():
    return fit_baseline(seconds=30, rate=RATE)


def test_covert_signal_raises_alert():
    reconstruct, norm, thr = _setup()
    x = simulate_covert("SOS", 1000.0, 0.3, RATE, seed=7)
    res = analyse(x, RATE, reconstruct, norm, thr)
    assert res["alert"]
    assert abs(res["frequency_hz"] - 1000) < 100


def test_normal_hum_raises_no_alert():
    reconstruct, norm, thr = _setup()
    for seed in range(3):
        x = simulate_normal(10, RATE, seed=500 + seed)
        assert not analyse(x, RATE, reconstruct, norm, thr)["alert"]
