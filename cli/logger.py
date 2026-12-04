"""Append each detection to a CSV log with timestamp, frequency and duration."""
import csv
import os
from datetime import datetime

HEADER = ["logged_at", "offset_s", "frequency_hz", "duration_s", "score"]


def log_detection(path, offset_s, frequency_hz, duration_s, score):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(HEADER)
        w.writerow([datetime.now().isoformat(timespec="seconds"),
                    f"{offset_s:.2f}", f"{frequency_hz:.0f}",
                    f"{duration_s:.2f}", f"{score:.3f}"])
