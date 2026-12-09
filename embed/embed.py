#!/usr/bin/env python3
"""Stage 2b: embed every prepared burst with OmegaRF on the Inference API.

    python embed/embed.py              # --batch 16; --force to embed again

One event is one burst's switch-on: 8,192 samples at 56 MS/s (146 us) from 512 samples before
the switch-on, which WIDEFT places at sample 5,000 of every burst. The recordings are 56 MHz wide
and a device's channel can sit anywhere in them (Bluetooth hops over 79 channels), so each burst
is first centred: `centre` finds where its power is, to the nearest MHz (the channel grid of both
Bluetooth and WiFi), and the burst is shifted there. Then 28 MHz around it is kept (FFT, keep
4,096 bins, inverse FFT): 4,096 complex samples at 28 MS/s, the same 146 us, under OmegaRF's
8,192-sample cap and three times faster to embed than 8,192. WiFi's 20 MHz and Bluetooth's
1 MHz fit inside. Rounding to whole MHz keeps each transmitter's small frequency error (tens of
kHz) in the event: it is part of the fingerprint.

Stage 1c (prep/prepare.py) computes the samples from data/raw/ into data/prepared/; this reads
only data/prepared/, so it runs on the committed data without the download. Each event is sent
as cf32_le with a TIME axis (1/28 MHz) and its capture's centre frequency (the receiver's tuning,
not the burst's channel: devices hop over channels, and a classifier should not name a device by
the channels it happens to use). Labels and roles are never sent. Progress is saved after every request to out/embed/bursts.partial.npy, so an
interrupted run picks up where it stopped; the result is out/embed/bursts.npz.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import omegarf_api as api

FS_RAW, N_RAW = 56e6, 8192           # the window cut from a burst
FS, N = 28e6, 4096                   # the event: the window's middle 28 MHz
PREFIX, LEAD = 5000, 512             # WIDEFT's switch-on sample; noise samples kept before it
PREPARED = "data/prepared/bursts.npz"
OUT, PART = "out/embed/bursts.npz", "out/embed/bursts.partial.npy"


def centre(x: np.ndarray, nfft: int = 1024) -> float:
    """Where the burst's power is, as an offset from the recording's centre, rounded to the nearest MHz.

    The burst's spectrum minus its noise prefix's (bins of 55 kHz); the strongest 1 MHz band; the
    power-weighted mean frequency within 10 MHz of it (WiFi's channel is 20 MHz wide).
    """
    def psd(s):
        s = s[: len(s) // nfft * nfft].reshape(-1, nfft)
        return (np.abs(np.fft.fftshift(np.fft.fft(s, axis=1), axes=1)) ** 2).mean(0)
    excess = np.clip(psd(x[PREFIX:len(x) - PREFIX]) - psd(x[:PREFIX - LEAD]), 0, None)
    f = (np.arange(nfft) - nfft // 2) * FS_RAW / nfft
    peak = f[np.argmax(np.convolve(excess, np.ones(18), "same"))]
    near = np.abs(f - peak) <= 10e6
    return float(np.round(np.sum(f[near] * excess[near]) / max(np.sum(excess[near]), 1e-30) / 1e6) * 1e6)


def window(x: np.ndarray, shift_hz: float) -> np.ndarray:
    """One burst -> the event's samples: 146 us from 512 samples before switch-on, 28 MHz around shift_hz."""
    start = min(PREFIX - LEAD, len(x) - N_RAW)           # one burst in the corpus is too short to start at 4,488
    seg = x[start:start + N_RAW] * np.exp(-2j * np.pi * shift_hz * np.arange(start, start + N_RAW) / FS_RAW)
    f = np.fft.fftshift(np.fft.fft(seg))
    mid = f[N_RAW // 2 - N // 2: N_RAW // 2 + N // 2]
    return (np.fft.ifft(np.fft.ifftshift(mid)) * (N / N_RAW)).astype(np.complex64)


def load_prepared() -> dict:
    """Stage 1c's file, with each event's samples back as complex64. Exits with a hint if it is missing."""
    if not os.path.exists(PREPARED):
        sys.exit(f"no {PREPARED}: run prep/prepare.py (needs data/raw/), or restore the committed file")
    d = dict(np.load(PREPARED))
    d["samples"] = (d["iq"][..., 0] + 1j * d["iq"][..., 1]).astype(np.complex64) * d["scale"][:, None]
    return d


def as_event(samples: np.ndarray, center_hz: float) -> dict:
    return api.iq_event(samples, FS, center_hz)


def build_events() -> tuple[list[dict], dict]:
    """Every event Stage 2b sends, in the prepared order, and the prepared data."""
    d = load_prepared()
    return [as_event(s, f) for s, f in zip(d["samples"], d["center_hz"])], d


def embed_all(events: list[dict], batch: int, done: np.ndarray) -> np.ndarray:
    """Embed from len(done) on, saving after every request; waits out a lost connection for up to an hour."""
    t0, start = time.time(), len(done)
    for i in range(start, len(events), batch):
        for attempt in range(60):
            try:
                e = api.embed(events[i:i + batch])
                break
            except (OSError, RuntimeError) as ex:
                if isinstance(ex, RuntimeError) and "HTTP 4" in str(ex):
                    raise                                   # refused: retrying won't help
                print(f"  no answer ({type(ex).__name__}); trying again in 60 s ({attempt + 1}/60)", flush=True)
                time.sleep(60)
        else:
            sys.exit("no answer for an hour: run again later, it picks up where it stopped")
        done = np.concatenate([done, e])
        np.save(PART, done)
        if (i // batch) % 20 == 19 or len(done) == len(events):
            rate = (time.time() - t0) / (len(done) - start)
            print(f"  {len(done)}/{len(events)} events, {time.time() - t0:.0f} s, "
                  f"about {(len(events) - len(done)) * rate / 60:.0f} min to go", flush=True)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batch", type=int, default=16, help=f"events per request (at most {api.MAX_EVENTS})")
    ap.add_argument("--force", action="store_true", help="embed again even if out/embed/ already holds the result")
    a = ap.parse_args()
    events, d = build_events()
    if os.path.exists(OUT) and not a.force:
        if list(np.load(OUT)["event"]) == list(d["event"]):
            print(f"kept {OUT}: already embedded, no API calls made (--force to embed again)")
            return
        sys.exit(f"{OUT} doesn't match {PREPARED}: rerun with --force to embed again")
    os.makedirs("out/embed", exist_ok=True)
    done = np.zeros((0, 1024), np.float32)
    if a.force:                                  # start over; an interrupted --force run then resumes without --force
        for p in (OUT, PART):
            if os.path.exists(p):
                os.remove(p)
    elif os.path.exists(PART):
        done = np.load(PART)
        if len(done) > len(events):
            sys.exit(f"{PART} is longer than the prepared events: delete it and run again")
    print(f"endpoint {api.endpoint()}  model {api.MODEL}", flush=True)
    print(f"{len(set(d['capture']))} captures -> {len(events)} events, {N} complex samples at {FS / 1e6:g} MS/s "
          f"({N / FS * 1e6:.0f} us each)" + (f"; resuming at {len(done)}" if len(done) else ""), flush=True)
    t0 = time.time()
    emb = embed_all(events, a.batch, done)
    np.savez(OUT, embedding=emb, event=d["event"], capture=d["capture"])
    os.remove(PART)
    print(f"wrote {OUT}: {emb.shape}, {(time.time() - t0) / max(len(events) - len(done), 1):.2f} s per event")


if __name__ == "__main__":
    main()
