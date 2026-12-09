#!/usr/bin/env python3
"""Stage 1c: compute every event's samples from data/raw/ into data/prepared/ (committed).

    python prep/prepare.py

For each burst, the samples OmegaRF will be sent (embed.centre and embed.window: 146 us from just
before the switch-on, 28 MHz around the burst's channel), stored as 16-bit integer pairs with one scale per event (half the size
of float32, quantisation ~90 dB below the burst's peak). Also its level (log10 rms after the
switch-on, Stage 3's level-only reference), labels, and role: `library` for each capture's first
21 bursts in recording order, `test` for its last 9. Writes data/prepared/bursts.npz,
manifest.json and NOTICE.md. Everything after this stage reads only data/prepared/.
"""
from __future__ import annotations

import collections
import datetime
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from embed.embed import FS, FS_RAW, LEAD, N, N_RAW, PREFIX, PREPARED, centre, window
from prep.extract import read_bursts, raw_captures

LIBRARY = 21          # a capture's first 21 kept bursts (in recording order) are the library; the rest the test

NOTICE = """# Data notice

The files in this folder are derived from the **WIDEFT** corpus:

> Abu Bucker Siddik, Dawson Drake, Thomas Wilkinson, Phillip L. De Leon, Steven Sandoval, Margaret Campos (2020),
> "WIDEFT: A Corpus of Radio Frequency Signals for Wireless Device Fingerprint Research", Zenodo, v1.0.0,
> https://doi.org/10.5281/zenodo.4116383

licensed under the Creative Commons Attribution 4.0 International licence (CC BY 4.0),
https://creativecommons.org/licenses/by/4.0/. They are licensed under CC BY 4.0 too. The corpus's authors do not
endorse this example.

## Changes made

- Kept {bursts} of each capture's 100 bursts, evenly spaced by burst number (`prep/extract.py`). The burst files,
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
- Roles: `library` for each capture's first {library} kept bursts by burst number, `test` for its last {test}.

Nothing else is included; the raw bursts are not redistributed here.
"""


def main():
    caps = raw_captures()
    if not caps:
        sys.exit("no captures in data/raw/: run prep/extract.py (or use the committed data/prepared/)")
    cols = collections.defaultdict(list)
    info = {}
    on = LEAD * N // N_RAW                                    # the switch-on's sample in the event
    for c in caps:
        bursts, meta = read_bursts(c)
        g = meta["global"]
        info[c] = {k.removeprefix("wideft:"): v for k, v in g.items() if k.startswith("wideft:")}
        info[c]["center_hz"] = meta["captures"][0]["core:frequency"]
        for rank, (x, ann) in enumerate(zip(bursts, meta["annotations"])):
            shift = centre(x)
            s = window(x, shift)
            scale = np.abs(np.r_[s.real, s.imag]).max() / 32767
            cols["iq"].append(np.round(np.stack([s.real, s.imag], -1) / scale).astype("<i2"))
            cols["scale"].append(scale)
            cols["level"].append(np.log10(np.sqrt(np.mean(np.abs(s[on:]) ** 2))))
            cols["event"].append(f"{c}_b{ann['wideft:burst_id']:03d}")
            cols["capture"].append(c)
            cols["rank"].append(rank)
            cols["role"].append("library" if rank < LIBRARY else "test")
            for k in ("type", "model_key", "device_id", "unit"):
                cols[k].append(g[f"wideft:{k}"])
            cols["center_hz"].append(info[c]["center_hz"])
            cols["shift_hz"].append(shift)
    per = len(cols["event"]) // len(caps)
    arrays = {k: np.array(v, dtype=np.float32 if k in ("scale", "level") else None) for k, v in cols.items()}
    arrays["center_hz"] = arrays["center_hz"].astype(np.float64)
    arrays["shift_hz"] = arrays["shift_hz"].astype(np.float64)
    os.makedirs("data/prepared", exist_ok=True)
    np.savez_compressed(PREPARED, **arrays)
    sha = hashlib.sha256(open(PREPARED, "rb").read()).hexdigest()

    role = arrays["role"]
    units = collections.defaultdict(set)
    for c, m in info.items():
        units[m["model_key"]].add(m["device_id"])
    manifest = {
        "source": "WIDEFT, Zenodo v1.0.0, doi:10.5281/zenodo.4116383, CC BY 4.0",
        "file": os.path.basename(PREPARED), "sha256": sha, "made": datetime.date.today().isoformat(),
        "events": len(role), "captures": len(caps), "bursts_per_capture": per,
        "event": {"samples": N, "dtype_stored": "int16 pairs x scale", "dtype_sent": "cf32_le",
                  "sample_rate_hz": FS, "us": round(N / FS * 1e6, 2),
                  "cut_from": f"{N_RAW} samples at {FS_RAW / 1e6:g} MS/s from sample {PREFIX - LEAD}, 28 MHz around the burst"},
        "roles": {"library": {"events": int((role == "library").sum()), "rule": f"each capture's first {LIBRARY} bursts"},
                  "test": {"events": int((role == "test").sum()), "rule": f"each capture's last {per - LIBRARY} bursts"}},
        "per_type": dict(collections.Counter(m["type"] for m in info.values())),
        "models_with_several_units": {k: len(v) for k, v in sorted(units.items()) if len(v) > 1},
        "captures_index": {c: {k: m[k] for k in ("type", "make", "model", "unit", "band", "protocol", "device_id",
                                                  "center_hz", "model_key", "folder", "notes")} for c, m in info.items()},
    }
    json.dump(manifest, open("data/prepared/manifest.json", "w"), indent=1)
    with open("data/prepared/NOTICE.md", "w") as f:
        f.write(NOTICE.format(bursts=per, library=LIBRARY, test=per - LIBRARY))
    print(f"wrote {PREPARED}: {len(role)} events from {len(caps)} captures, {N} samples each, "
          f"{os.path.getsize(PREPARED) / 1e6:.1f} MB; manifest.json, NOTICE.md")
    for r in ("library", "test"):
        print(f"  {r:8s} {(role == r).sum():5d} events: bursts {'1-' + str(LIBRARY) if r == 'library' else str(LIBRARY + 1) + '-' + str(per)}"
              f" of each capture's {per}")
    print(f"  {len(manifest['models_with_several_units'])} models with 2+ units (the `unit` question): "
          f"{sum(manifest['models_with_several_units'].values())} units")


if __name__ == "__main__":
    main()
