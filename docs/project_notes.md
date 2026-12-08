# AetherHound Project Report

**Air-Gapped RF & Acoustic Covert Channel Detector**
Infotact Solutions | Cyber Security Internship | Ref. ITS/CS/1215
Author: Mandodari Raju (branch `air2`) | Team: [add team names and roles]

---

## 1. Introduction

Air-gapped computers have no network connection, but malware running on them can
still leak data through physical side channels such as sound, radio emissions,
heat or light. A well-known example is changing the CPU load so that the cooling
fan speed, and therefore its noise, follows a Morse-like pattern that a nearby
microphone can pick up.

AetherHound is a software prototype that looks for such structured, non-random
signals in recorded audio. It contains a benign test signal generator, a signal
processing pipeline, an anomaly detector (PCA baseline and a PyTorch
autoencoder), a terminal visualisation, and alerting and logging.

## 2. Problem Statement

Standard network security tools cannot see data that leaves a machine through
physical channels. The goal is to detect, from the room's ambient signals, that
a machine is emitting an artificial, structured pattern, and to report when and
at what frequency it happened.

## 3. System Architecture

```
mic / simulated signal -> capture/ -> dsp/ -> ml/ (detector) -> cli/ (alerts + logs)
                                       ^
                       mock_malware/ (benign test signal)
```

| Folder | Role |
|---|---|
| `capture/` | `record_audio.py`: record microphone audio to WAV |
| `mock_malware/` | `morse.py`, `fan_pulse.py` (benign CPU-load pulser), `make_test_signal.py` (simulated tone) |
| `dsp/` | `spectrogram.py`: FFT spectrogram, peak frequency, ON/OFF segments, pattern check |
| `ml/` | `dataset.py`, `baseline.py` (PCA), `autoencoder.py`, `train.py`, `detect.py`, `evaluate.py` |
| `cli/` | `waterfall.py`, `envelope.py`, `alerts.py`, `logger.py` |
| `tests/` | 11 unit tests |

## 4. Hardware Setup

- Microphone: [laptop built-in microphone array, add model]
- Recording: 44,100 Hz, mono, 16-bit, `pyaudio`
- Computer: [add laptop model], Windows, Python 3.11
- No software defined radio (HackRF/RTL-SDR) and no ultrasonic microphone were
  available. The RF channel is therefore covered by research only; no RF signal
  was captured or analysed.

## 5. Methodology

### 5.1 Capture and test signals

`record_audio.py` records the microphone to a WAV file. `fan_pulse.py` generates
a known test signal by loading the CPU in a Morse pattern (it has a dry-run
mode and a 10-minute safety cap, and does not touch the network or any data).
Because real fan recordings were hard to obtain, `make_test_signal.py` and
`ml/dataset.py` also generate simulated signals: background hum and noise, plus
a Morse-keyed 1000 Hz tone standing in for the covert channel.

### 5.2 Digital signal processing

`dsp/spectrogram.py` loads the WAV file and computes a short-time FFT
(2048-sample Hann windows, hop 512) to get a spectrogram. It finds the strongest
frequency and measures the signal level in a band over time. The level is
thresholded into ON/OFF segments, and `check_pattern()` groups the ON durations:
a keyed signal such as Morse has only a few distinct durations (dots and
dashes), while random noise does not, so a structured pattern is reported.
Segments shorter than 0.15 s are ignored.

### 5.3 Anomaly detection

Each spectrogram frame is reduced to 64 frequency bins (in dB) and normalised
using statistics from normal data only (`ml/dataset.py`). Two models learn what
normal frames look like and reconstruct them:

- A NumPy PCA baseline (8 components). A linear autoencoder is equivalent to PCA.
- A PyTorch autoencoder, 64-32-8-32-64, trained on 10,332 simulated normal
  frames for 40 epochs (loss 0.998 to 0.830).

Frames the model reconstructs badly have a high reconstruction error. The error
is smoothed over 9 frames (so one pulse is not split into many pieces),
thresholded at the mean plus 6 standard deviations of the normal errors, and
converted to ON/OFF segments. An alert is raised only if the segments form a
structured pattern. Because fan speed changes slowly, `cli/envelope.py` also
provides a slow-envelope matcher: it slides the known Morse pattern over the
sound level and reports a correlation r.

### 5.4 Terminal interface, alerting and logging

`cli/waterfall.py` prints a colour waterfall (time down, frequency across) and
a detection summary. `cli/alerts.py` shows a red banner and a beep, and
`cli/logger.py` appends each detection (timestamp, frequency, duration, score)
to a CSV file.

## 6. Results and Evaluation

Full details are in `docs/evaluation.md`. Summary:

**Simulated data** (20 normal and 20 covert recordings of 10 s each):

| Model | Tone amplitude | Recall | False-positive rate |
|---|---|---|---|
| PCA baseline | 0.10 | 1.00 | 0.00 |
| PyTorch autoencoder | 0.10 | 1.00 | 0.00 |
| PCA baseline | 0.02 | 0.70 | 0.00 |
| PyTorch autoencoder | 0.02 | 0.40 | 0.00 |

On a simulated SOS signal the detector found 9 anomalous segments (3 short,
3 long, 3 short) near 1001 Hz for a 1000 Hz tone, raised the alert and wrote the
log. On the weakest tone the autoencoder missed more signals than the simple PCA
baseline, so it is not better on this simulated data.

**Real recording** (laptop microphone, 95 s with `fan_pulse.py` sending SOS at
3 s units, plus a 30 s normal recording): the SOS pattern was **not** detected.
The tone detector only found a constant 345 Hz tone present in both recordings,
and the envelope matcher gave r = 0.08 versus 0.18 for the control, with an
almost flat sound level.

## 7. Challenges and Limitations

- **Simulated versus real data:** all good results are on simulated signals.
- **Real recording not detected:** possible reasons, not verified: fan speed
  follows CPU temperature too slowly for 3 s pulses, laptop microphone noise
  suppression, and a very low microphone level.
- **No SDR or ultrasonic microphone:** the RF channel was not tested.
- **Thresholds** (error multiplier 6, smoothing width 9, minimum segment 0.15 s)
  were chosen on simulated data.
- **Autoencoder tuning** (epochs, bottleneck size) was not done, and the two
  models were trained on different amounts of simulated data.
- The detection log stores the recording's maximum error as the score for every
  segment, not a per-segment score.
- C++ acceleration of the DSP code, listed in the project plan, was not
  implemented. [Update this line if it is done before the final review.]

## 8. Conclusion and Future Work

The prototype shows that a keyed on/off pattern can be found automatically in a
simulated recording, raised as an alert and logged. It does not yet detect the
CPU-fan covert channel in a real laptop-microphone recording, so the central
claim is not proven on real data.

Future work: test a sustained CPU load and a different or dedicated microphone;
repeat the real test with an equally long pulse-free control; tune the
autoencoder and train both models on the same data; evaluate on real
server-room recordings; add per-segment scores; add RF capture with an SDR;
move the heavy DSP maths to C++.

## 9. References

The covert-channel techniques reviewed by the team (see the team research
write-up): Fansmitter, GSMem, AirHopper, DiskFiltration, BitWhisper, PowerHammer.
[Add full citations (authors, title, venue, year) from the research write-up.]

Libraries: NumPy, PyTorch, pyaudio, pytest.
