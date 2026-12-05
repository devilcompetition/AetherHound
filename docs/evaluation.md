# Model Evaluation

This document records how the AetherHound detector was evaluated, what the
results were, and what they do and do not show. All numbers in the simulated
tables were produced with `ml/evaluate.py`. The real-recording result is from
one manual test.

## 1. What was evaluated

| Component | What it does |
|---|---|
| Feature extraction (`ml/dataset.py`) | Spectrogram frames reduced to 64 frequency bins in dB, normalised with statistics from normal data only |
| PCA baseline (`ml/baseline.py`) | Linear reconstruction model (8 components). A linear autoencoder is equivalent to PCA, so this is the baseline for the neural autoencoder |
| PyTorch autoencoder (`ml/autoencoder.py`, `ml/train.py`) | 64 -> 32 -> 8 -> 32 -> 64 network trained on normal frames only |
| Detector (`ml/detect.py`) | Per-frame reconstruction error, smoothed over 9 frames, thresholded at mean + 6 standard deviations of the normal training errors, then ON/OFF segments and a structured-pattern check (`check_pattern`) |

A recording raises an alert only when the anomalous segments form a structured
on/off pattern (few distinct durations), not for any single high-error frame.

## 2. Test setup (simulated data)

- **NORMAL** trial: 10 s of simulated server hum (steady 120 Hz and 240 Hz tones plus broadband noise).
- **COVERT** trial: the same hum plus a 1000 Hz tone keyed in Morse ("SOS", 0.3 s unit).
- 20 trials per class, with different random seeds from the training data.
- Training data (normal hum only, never any covert signal): the PCA baseline was fitted on 60 s of simulated hum (`ml/evaluate.py --baseline`), the PyTorch autoencoder on 120 s (`ml/train.py --simulate 120`). The two models therefore did not see exactly the same amount of data.
- Metrics are per recording: an alert on a COVERT trial is a true positive, an alert on a NORMAL trial is a false positive.

## 3. Results on simulated data (PCA baseline)

| Tone amplitude | TP | FP | TN | FN | Precision | Recall | False-positive rate |
|---|---|---|---|---|---|---|---|
| 0.10 (strong) | 20 | 0 | 20 | 0 | 1.00 | 1.00 | 0.00 |
| 0.05 | 20 | 0 | 20 | 0 | 1.00 | 1.00 | 0.00 |
| 0.02 (weak) | 14 | 0 | 20 | 6 | 1.00 | 0.70 | 0.00 |

Observations:

- The detector found every strong covert signal and raised no false alarm on 20 normal recordings.
- At the weakest amplitude tested (0.02), 6 of 20 covert signals were missed.
- The detected frequency was close to the real tone (about 1001 Hz for a 1000 Hz tone).
- Smoothing the error over several frames mattered: without it, a single keyed pulse was split into many short segments and the pattern was not recognised. This is the main false-positive/false-negative reduction step so far.

## 4. PyTorch autoencoder results

Training: `python ml/train.py --simulate 120` on 10,332 simulated normal frames,
40 epochs. Training loss went from 0.998 to 0.830 and the detection threshold
was 1.232. Evaluation: `python ml/evaluate.py` (20 NORMAL and 20 COVERT trials).

| Model | Tone amplitude | TP | FP | TN | FN | Precision | Recall | False-positive rate |
|---|---|---|---|---|---|---|---|---|
| PCA baseline | 0.10 | 20 | 0 | 20 | 0 | 1.00 | 1.00 | 0.00 |
| PyTorch autoencoder | 0.10 | 20 | 0 | 20 | 0 | 1.00 | 1.00 | 0.00 |
| PCA baseline | 0.02 | 14 | 0 | 20 | 6 | 1.00 | 0.70 | 0.00 |
| PyTorch autoencoder | 0.02 | 8 | 0 | 20 | 12 | 1.00 | 0.40 | 0.00 |

Both models detect strong covert signals with no false alarms. On the weakest
signal tested (amplitude 0.02) the autoencoder missed more signals (recall
0.40) than the PCA baseline (recall 0.70), so on this simulated data the
autoencoder is not better than the simple baseline.

Possible reasons, none of them verified:

- The simulated normal hum is mostly independent noise, so a nonlinear model has little structure to learn beyond what PCA already captures.
- The autoencoder may partly reconstruct the weak tone, which keeps its error below the threshold.
- Training length (40 epochs), bottleneck size (8) and the threshold multiplier (6 standard deviations) were not tuned, and the two models were trained on different amounts of data (60 s versus 120 s).

These results are on simulated data only.

## 5. Test on a real recording (laptop microphone)

Setup: 30 s of normal room sound and a 95 s recording made while
`mock_malware/fan_pulse.py --message SOS --unit 3` loaded the CPU, both with the
built-in laptop microphone.

| Method | Result |
|---|---|
| Tone detector (`cli/waterfall.py`) | Locked onto a constant 345 Hz tone present in both recordings. No structured pattern found in either |
| Slow-envelope matcher (`cli/envelope.py`) | Best correlation with the SOS pattern r = 0.08 (offset 3.5 s) for the fan recording, versus r = 0.18 for the 30 s control. Sound level range was only about 0.5 dB over 95 s |

**Conclusion:** the SOS pattern was not detected in the real recording.

Possible reasons (not verified):

- Fan speed follows CPU temperature slowly, so 3 s pulses may not change the fan noise.
- Laptop microphone noise suppression may remove steady fan noise.
- The microphone level was very low (about -67 dB).
- The 30 s control was shorter than the 81 s pattern, so it is not a perfectly fair comparison.

## 6. Limitations

- Results in section 3 are on simulated signals. They show that the pipeline logic works, not that it works on real server rooms.
- The real-recording test was a single run with a laptop microphone and no SDR or ultrasonic microphone. The covert channel was not detectable in that test.
- The RF channel was not tested (no SDR hardware). It is covered by research only.
- Thresholds (`k = 6`, smoothing width 9, `min_duration = 0.15 s`, `tol = 0.3`) were chosen on simulated data and may need tuning on real data.

## 7. Next steps

- Tune the autoencoder (more epochs, bottleneck size, threshold multiplier) and train both models on the same data, then repeat the weak-tone comparison.
- Test a sustained CPU load (for example 60 s) to check whether the fan noise changes in the recording at all.
- Repeat the real test with a different microphone and a pulse-free control of equal length.
