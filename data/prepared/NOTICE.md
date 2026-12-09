# Data notice

The files in this folder are derived from the **WIDEFT** corpus:

> Abu Bucker Siddik, Dawson Drake, Thomas Wilkinson, Phillip L. De Leon, Steven Sandoval, Margaret Campos (2020),
> "WIDEFT: A Corpus of Radio Frequency Signals for Wireless Device Fingerprint Research", Zenodo, v1.0.0,
> https://doi.org/10.5281/zenodo.4116383

licensed under the Creative Commons Attribution 4.0 International licence (CC BY 4.0),
https://creativecommons.org/licenses/by/4.0/. They are licensed under CC BY 4.0 too. The corpus's authors do not
endorse this example.

## Changes made

- Kept 30 of each capture's 100 bursts, evenly spaced by burst number (`prep/extract.py`). The burst files,
  named `.sc16`, were read as complex float32 (`cf32_le`), which is what they hold. 15 paths in `index.csv` that
  don't match the corpus's folder names were matched to the closest unlisted folder.
- From each burst, cut 8,192 samples (146 us at 56 MS/s) starting 512 samples before sample 5,000, where the corpus
  places the transmitter's switch-on; shifted it in frequency so that its power is centred, to the nearest MHz
  (`embed/embed.py: centre`); and kept 28 MHz around that by FFT: 4,096 complex samples at 28 MS/s
  (`embed/embed.py: window`). One burst too short for that start was cut from its last 8,192 samples instead.
- `center_hz` is the capture's centre frequency from `index.csv` (the receiver's tuning); `shift_hz` is the shift.
- Stored those samples as 16-bit integer pairs (`iq`) with one float32 `scale` per event: samples = iq * scale.
- Computed each event's level: log10 of its rms after the switch-on.
- Labels from `index.csv`: wireless type, make, model, band, protocol, unit number, device id, centre frequency;
  capture ids `c001`-`c147` in the index's order; event ids `<capture>_b<burst number>`.
- Roles: `library` for each capture's first 21 kept bursts by burst number, `test` for its last 9.

Nothing else is included; the raw bursts are not redistributed here.
