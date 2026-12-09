#!/usr/bin/env python3
"""Stage 1a: look at the captures: counts, and pictures of bursts and of what an event keeps.

    python prep/look.py

Prints the captures per type, band and protocol, burst lengths, and the models with several
units. Draws out/inspect/bursts.png (one burst of four kinds of device, whole and as the event
cut from it) and out/inspect/units.png (three units of one model, switching on).
"""
from __future__ import annotations

import collections
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from embed.embed import FS, LEAD, N, N_RAW, PREFIX, centre, window
from prep.extract import FS as FS_RAW, raw_captures, read_bursts, read_meta


def spectrogram(ax, x, fs, nfft=256, t0=0.0, title=""):
    n = len(x) // nfft * nfft
    seg = x[:n].reshape(-1, nfft) * np.hanning(nfft)
    p = 10 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(seg, axis=1), axes=1)) ** 2 + 1e-20)
    ext = [t0 * 1e6, (t0 + n / fs) * 1e6, -fs / 2e6, fs / 2e6]
    ax.imshow(p.T, aspect="auto", origin="lower", extent=ext, cmap="magma", vmin=np.percentile(p, 30), vmax=p.max())
    ax.set_xlabel("time (us)"); ax.set_ylabel("frequency offset (MHz)"); ax.set_title(title, fontsize=9)


def main():
    caps = raw_captures()
    if not caps:
        sys.exit("no captures in data/raw/: run prep/extract.py")
    g = {c: read_meta(c)["global"] for c in caps}
    print(f"{len(caps)} captures of {len({m['wideft:device_id'] for m in g.values()})} devices; "
          f"{len(read_meta(caps[0])['annotations'])} bursts each; cf32_le at {FS_RAW / 1e6:g} MS/s")
    kinds = collections.Counter((m["wideft:type"], m["wideft:band"], m["wideft:protocol"]) for m in g.values())
    for (t, b, p), n in sorted(kinds.items()):
        print(f"  {t:10s} {b:8s} {p:9s} {n:3d} captures")
    units = collections.defaultdict(list)
    for c, m in g.items():
        units[m["wideft:model_key"]].append(c)
    multi = {k: v for k, v in units.items() if len({g[c]['wideft:device_id'] for c in v}) > 1}
    print(f"{len(multi)} models with several units (the `unit` question):")
    for k, v in sorted(multi.items(), key=lambda kv: -len(kv[1])):
        print(f"  {k:40s} {len(v)} units: {' '.join(v)}")

    os.makedirs("out/inspect", exist_ok=True)
    pick = {}
    for c, m in g.items():
        pick.setdefault((m["wideft:type"], m["wideft:band"]), c)
    rows = [pick[k] for k in [("Bluetooth", "2.4GHz"), ("WiFi", "2.4GHz"), ("WiFi", "5GHz"), ("Other", "sub-GHz")]]
    fig, ax = plt.subplots(len(rows), 2, figsize=(15, 3.2 * len(rows)), gridspec_kw={"width_ratios": [1.6, 1]})
    for i, c in enumerate(rows):
        bursts, meta = read_bursts(c)
        x, m = bursts[0], meta["global"]
        name = f"{c}: {m['wideft:type']} {m['wideft:make']} {m['wideft:model']}, {meta['captures'][0]['core:frequency'] / 1e9:.3f} GHz"
        spectrogram(ax[i, 0], x, FS_RAW, title=f"{name}: the whole burst file ({len(x) / FS_RAW * 1e6:.0f} us at 56 MS/s)")
        a, b = (PREFIX - LEAD) / FS_RAW * 1e6, (PREFIX - LEAD + N_RAW) / FS_RAW * 1e6
        ax[i, 0].axvspan(a, b, color="cyan", alpha=0.15, lw=0)
        ax[i, 0].axvline(PREFIX / FS_RAW * 1e6, color="cyan", lw=0.8, ls="--")
        shift = centre(x)
        ax[i, 0].axhspan((shift - FS / 2) / 1e6, (shift + FS / 2) / 1e6, xmin=0, xmax=0.006, color="cyan")
        spectrogram(ax[i, 1], window(x, shift), FS, nfft=128, t0=(PREFIX - LEAD) / FS_RAW,
                    title=f"the event: {N} samples at {FS / 1e6:g} MS/s ({N / FS * 1e6:.0f} us), "
                          f"28 MHz around {shift / 1e6:+.0f} MHz")
        ax[i, 1].axvline(PREFIX / FS_RAW * 1e6, color="cyan", lw=0.8, ls="--")
        ax[i, 0].set_ylim(-FS_RAW / 2e6, FS_RAW / 2e6)
    fig.suptitle("Left: a burst as the corpus stores it; dashed: the switch-on (sample 5,000); shaded and cyan bar: the time and the 28 MHz the event keeps")
    fig.tight_layout()
    fig.savefig("out/inspect/bursts.png", dpi=100)

    k = max((k for k in multi if 3 <= len(multi[k]) <= 4), key=lambda k: len(multi[k]))
    fig, ax = plt.subplots(1, len(multi[k]), figsize=(5 * len(multi[k]), 3.5), sharey=True)
    on = LEAD * N // N_RAW
    t = (np.arange(N) - on) / FS * 1e6
    for j, c in enumerate(multi[k]):
        for x in read_bursts(c)[0][:8]:
            s = window(x, centre(x))
            f0 = np.argmax(np.convolve(np.abs(np.fft.fft(s[on:])) ** 2, np.ones(32), "same"))
            y = s * np.exp(-2j * np.pi * f0 / len(s[on:]) * np.arange(N))          # strongest band to 0 Hz
            env = np.abs(np.convolve(y, np.ones(28) / 28, "same"))                  # ~1 MHz wide
            ax[j].plot(t, env / env[on + 200:].mean(), lw=0.7)
        ax[j].set_xlim(-5, 30); ax[j].set_xlabel("us from switch-on"); ax[j].set_title(f"{c}: unit {g[c]['wideft:unit']}")
    ax[0].set_ylabel("amplitude in its 1 MHz band (relative)")
    fig.suptitle(f"{k}: 8 bursts of each unit, switching on. Each unit repeats itself; the units differ only slightly")
    fig.tight_layout()
    fig.savefig("out/inspect/units.png", dpi=100)
    print("wrote out/inspect/bursts.png and units.png")


if __name__ == "__main__":
    main()
