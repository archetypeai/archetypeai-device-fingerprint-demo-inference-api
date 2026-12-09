#!/usr/bin/env python3
"""Stage 1b: check what Stage 0b wrote to data/raw/. Read-only, no API key.

    python prep/preflight_data.py

Structure (captures and devices against the corpus's README, bursts per capture, SigMF metadata,
recording order), samples (finite, unclipped, no duplicates, long enough for the event window),
signal (each burst above its noise prefix, in its strongest 1 MHz band; how much of it the
event's 28 MHz keeps once centred), and what Stage 3 relies on (models with several
units; captures whose packets change partway). Exit status is non-zero only on FAIL.
"""
from __future__ import annotations

import collections
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from embed.embed import FS as FS_EVENT, LEAD, N_RAW, PREFIX, centre
from prep.extract import FS, raw_captures, read_bursts
from report import Report

README_TYPES = {"Bluetooth": 81, "WiFi": 64, "Other": 2}      # the corpus's README, Table 1
README_DEVICES = 138


def snr_db(x: np.ndarray, nfft: int = 1024, band: int = 18) -> float:
    """Burst over noise in the burst's strongest ~1 MHz band (18 bins of 55 kHz), in dB.

    Over all 56 MHz a Bluetooth burst barely raises the power (its 1 MHz is lost in 56 MHz of
    noise), so the ratio is taken per band: the burst's spectrum against its noise prefix's.
    """
    def psd(s):
        s = s[: len(s) // nfft * nfft].reshape(-1, nfft)
        return (np.abs(np.fft.fft(s, axis=1)) ** 2).mean(0)
    ratio = psd(x[PREFIX:len(x) - PREFIX]) / psd(x[:PREFIX - 500])
    return float(10 * np.log10(np.convolve(ratio, np.ones(band) / band, "same").max()))


def kept(x: np.ndarray, nfft: int = 1024) -> float:
    """Share of the burst's power (over its noise) inside the 28 MHz the event keeps, after centring."""
    def psd(s):
        s = s[: len(s) // nfft * nfft].reshape(-1, nfft)
        return (np.abs(np.fft.fftshift(np.fft.fft(s, axis=1), axes=1)) ** 2).mean(0)
    excess = np.clip(psd(x[PREFIX:len(x) - PREFIX]) - psd(x[:PREFIX - LEAD]), 0, None)
    f = (np.arange(nfft) - nfft // 2) * FS / nfft
    return float(excess[np.abs(f - centre(x)) < FS_EVENT / 2].sum() / max(excess.sum(), 1e-30))


def main() -> int:
    r = Report("Stage 1b: data preflight (data/raw/)")
    caps = raw_captures()
    if not caps:
        r.add("FAIL", "captures", "none in data/raw/: run prep/extract.py")
        return r.finish()
    metas, lengths, hashes, rise, order_bad, bad_meta, share = {}, [], collections.Counter(), {}, [], [], []
    peak, nonfinite = 0.0, 0
    for c in caps:
        bursts, meta = read_bursts(c)
        g = meta["global"]
        metas[c] = g
        if g["core:datatype"] != "cf32_le" or g["core:sample_rate"] != FS or not meta["captures"][0].get("core:frequency"):
            bad_meta.append(c)
        ids = [a["wideft:burst_id"] for a in meta["annotations"]]
        if ids != sorted(ids) or len(set(ids)) != len(ids):
            order_bad.append(c)
        rise[c] = []
        for x in bursts:
            lengths.append((len(x), c))
            hashes[hashlib.sha1(x.tobytes()).hexdigest()] += 1
            nonfinite += int(not np.isfinite(x).all())
            peak = max(peak, float(np.abs(np.r_[x.real, x.imag]).max()))
            rise[c].append(snr_db(x))
            share.append((kept(x), c))

    per_type = collections.Counter(g["wideft:type"] for g in metas.values())
    r.check(dict(per_type) == README_TYPES, "captures per type", f"{len(caps)}: " + ", ".join(
        f"{k} {v}" for k, v in sorted(per_type.items())) + ", as in the corpus's README",
        f"{dict(per_type)}, README says {README_TYPES}")
    devices = {g["wideft:device_id"] for g in metas.values()}
    r.check(len(devices) == README_DEVICES, "devices", f"{len(devices)} device ids; "
            f"{len(caps) - len(devices)} captures are a device again in another radio mode",
            f"{len(devices)} device ids, README says {README_DEVICES}")
    nb = collections.Counter(len(read_bursts(c)[1]["annotations"]) for c in caps)
    src = collections.Counter(g["wideft:bursts_in_source"] for g in metas.values())
    r.check(len(nb) == 1, "bursts per capture", f"{next(iter(nb))} in every capture, from "
            + ", ".join(f"{k}" for k in src) + " in the source", f"uneven: {dict(nb)}")
    r.check(not bad_meta, "SigMF metadata", f"cf32_le, {FS / 1e6:g} MS/s, centre frequency, in every .sigmf-meta",
            f"wrong or missing in {bad_meta[:5]}")
    r.check(not order_bad, "bursts in recording order", "burst numbers increase in every capture",
            f"out of order in {order_bad[:5]}")

    r.check(not nonfinite, "finite samples", "every sample of every burst", f"{nonfinite} bursts with NaN or inf")
    r.check(peak < 0.99, "no clipping", f"largest |I| or |Q| {peak:.3f} (full scale 1.0)",
            f"largest |I| or |Q| {peak:.3f}: at full scale, bursts may be clipped", level="WARN")
    dup = sum(n - 1 for n in hashes.values() if n > 1)
    skipped = sum(g["wideft:repeats_skipped"] for g in metas.values())
    r.check(not dup, "no duplicate bursts", f"{len(lengths)} bursts, all different "
            f"({skipped} repeated files in the source skipped by Stage 0b)", f"{dup} duplicates")
    need = PREFIX - LEAD + N_RAW
    short = [(n, c) for n, c in lengths if n < need]
    r.check(not short, "long enough for the window", f"every burst >= {need:,} samples",
            f"{len(short)} shorter than {need:,} ({', '.join(f'{c}: {n:,}' for n, c in short)}): "
            "its window starts earlier, from its last 8,192 samples", level="WARN")
    r.add("INFO", "burst lengths", "after the switch-on, median " + ", ".join(
        f"{k} {np.median([n - 2 * PREFIX for n, c in lengths if metas[c]['wideft:type'] == k]) / FS * 1e6:.0f} us"
        for k in sorted(per_type)) + f"; the event keeps the first {(N_RAW - LEAD) / FS * 1e6:.0f} us")

    allrise = np.concatenate(list(rise.values()))
    weak = {c: sum(v < 10 for v in vals) for c, vals in rise.items() if sum(v < 10 for v in vals)}
    worst = ", ".join(f"{c} ({n})" for c, n in sorted(weak.items(), key=lambda kv: -kv[1])[:4])
    r.check(not weak, "bursts above their noise", f"in its strongest 1 MHz band every burst is >= 10 dB over its "
            f"noise prefix: min {allrise.min():.1f}, median {np.median(allrise):.1f} dB",
            f"{int((allrise < 10).sum())} bursts under 10 dB in {len(weak)} captures: {worst}", level="WARN")

    sh = np.array([v for v, _ in share])
    low = collections.Counter(c for v, c in share if v < 0.5)
    r.check(np.median(sh) > 0.8 and (sh < 0.5).mean() < 0.02, "burst inside its event's 28 MHz",
            f"after centring, the event keeps a median {np.median(sh):.0%} of a burst's power; "
            f"{int((sh < 0.5).sum())} bursts under half" + (f" (most in {', '.join(f'{c} ({n})' for c, n in low.most_common(3))})" if low else ""),
            f"median {np.median(sh):.0%} of a burst's power kept; {int((sh < 0.5).sum())} bursts under half: "
            "events would hold mostly noise", level="WARN")

    units = collections.defaultdict(set)
    for g in metas.values():
        units[g["wideft:model_key"]].add(g["wideft:device_id"])
    multi = {k: len(v) for k, v in units.items() if len(v) > 1}
    r.check(len(multi) >= 5, "models with several units", f"{len(multi)} models, {sum(multi.values())} units "
            f"(largest: {max(multi, key=multi.get)}, {max(multi.values())})", f"only {len(multi)}")
    changing = [c for c, g in metas.items() if any(w in g["wideft:notes"] for w in ("Single", "Multiple", "Long"))]
    r.add("INFO", "packets change within a capture", f"{len(changing)} captures (index.csv notes, e.g. "
          f"'{metas[changing[0]]['wideft:notes']}'): their test bursts can differ from their library ones")
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
