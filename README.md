# AutoEQ to FabFilter Pro-Q 4 Presets

This repository contains 8850 converted EQ presets for FabFilter Pro-Q 4.

Source for presets is [AutoEq](https://autoeq.app/) repository

- Search your headphone model in the list below
- Download preset file
- Drag it to FabFilter Pro-Q 4
- Enjoy!

[Presets List](./presets/README.md)
## Voice recording analysis (`analyze_voice.py`)

A companion tool that measures a voice recording (phone / VoIP / USB mic) and
derives a ready-to-dial FabFilter Pro-Q 4 chain from the measurements.

```bash
pip install numpy scipy soundfile
python3 analyze_voice.py voix.wav                      # full report
python3 analyze_voice.py voix.wav --ffp "Voix.ffp"     # + Pro-Q 4 preset
python3 analyze_voice.py voix.wav --json mesures.json  # + raw measurements
```

It reports:

- **Room resonances (200-600 Hz)** — measured on a comb-immune smoothed LTAS,
  because a 1/6-octave smoothing lets the F0 harmonic comb create false peaks
  every F0.
- **Nasality / harshness (1-4 kHz)** — measured on the LPC spectral envelope,
  which models the vocal tract and ignores harmonic excitation.
- **Sibilance (5-9 kHz)** — measured on the loudest high-frequency frames only
  (fricatives), with a de-esser threshold taken from those frames.
- **Low-end body vs. mud** and **air** — the air deficit is reported as
  *not measurable* when the source is band-limited (phone codec), rather than
  suggesting a boost that would only raise noise.
- **Pro-Q 4 mode per band** — static vs. Dynamic EQ vs. Spectral Dynamics,
  decided by the measured frame-to-frame variability of each resonance, with
  the threshold computed from the band's level distribution.

`tests/test_analyze_voice.py` validates the detector against a synthetic voice
with **known** planted defects (287 Hz room mode, 1850 Hz nasality, 6800 Hz
sibilance, 7.5 kHz codec limit) and checks the false-positive rate on a neutral
voice: 10/10 checks pass.

Note: `analyze_voice.py` reuses `converter.py` for `.ffp` output. Only static
bands are written to the preset — the `.ffp` format used here does not describe
dynamic parameters (range, threshold), which the report lists for manual entry.
