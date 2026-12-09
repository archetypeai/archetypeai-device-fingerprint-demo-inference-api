#!/usr/bin/env python3
"""Stage 3c (optional): figures: from burst to embedding, and how many bursts per device are needed.

    python classify/explain.py

out/explain/1_burst_to_embedding.png  one burst of three devices: the event's samples (I and Q,
    and amplitude) around the switch-on, its spectrum, and the 1,024 numbers OmegaRF returns.
out/explain/2_bursts_needed.png       `device` accuracy on the test against the number of library
    bursts per capture the classifier is fitted on (its first 3, 7, 14 or all 21), with the
    readouts frozen by Stage 3a. Read it as a curve, not as more test scores: nothing is chosen
    from it.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from classify.classify import SETTINGS, SOURCES, load_set, predict
from embed.embed import FS, LEAD, N, N_RAW, load_prepared

COLORS = dict(zip(SOURCES, ("tab:purple", "tab:gray", "0.7")))


def burst_to_embedding(d, prep) -> None:
    picks = []
    for t in ("Bluetooth", "WiFi", "Other"):
        picks.append(int(np.where(prep["type"] == t)[0][0]))
    on = LEAD * N // N_RAW
    t_us = (np.arange(N) - on) / FS * 1e6
    fig, ax = plt.subplots(len(picks), 3, figsize=(18, 3.2 * len(picks)), gridspec_kw={"width_ratios": [1.3, 1, 1.3]})
    for i, j in enumerate(picks):
        s = prep["samples"][j]
        name = f"{prep['event'][j]}: {prep['model_key'][j]}"
        ax[i, 0].plot(t_us, s.real, lw=0.4, label="I (real)")
        ax[i, 0].plot(t_us, s.imag, lw=0.4, label="Q (imaginary)")
        ax[i, 0].plot(t_us, np.abs(s), lw=0.8, color="k", label="amplitude")
        ax[i, 0].axvline(0, color="r", ls="--", lw=0.8)
        ax[i, 0].set_xlim(-9, 40); ax[i, 0].set_xlabel("us from switch-on"); ax[i, 0].legend(fontsize=7, loc="upper right")
        ax[i, 0].set_title(f"{name}\nthe event's samples (first 49 of its 146 us)", fontsize=9)
        f = (np.arange(N) - N // 2) * FS / N / 1e6
        ax[i, 1].plot(f, 10 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(s))) ** 2 + 1e-20), lw=0.4)
        ax[i, 1].set_xlabel("MHz from the event's centre"); ax[i, 1].set_ylabel("dB")
        ax[i, 1].set_title("its spectrum (28 MHz)", fontsize=9)
        ax[i, 2].plot(d["features"]["OmegaRF"][j], lw=0.5, color="tab:purple")
        ax[i, 2].set_xlabel("embedding dimension"); ax[i, 2].set_title("OmegaRF's 1,024 numbers for it", fontsize=9)
    fig.tight_layout()
    fig.savefig("out/explain/1_burst_to_embedding.png", dpi=100)


def bursts_needed(d) -> None:
    st = json.load(open(SETTINGS))
    lib, tst = d["role"] == "library", d["role"] == "test"
    ks = (3, 7, 14, 21)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    print("device accuracy on the test, by library bursts per capture (frozen readouts):")
    for source in SOURCES:
        r = tuple(st["readouts"][source]["readout"])
        acc = []
        for k in ks:
            if r[0] == "knn" and k < r[1]:
                acc.append(np.nan)                    # kNN needs at least k examples
                continue
            true, pred = predict("device", r, d["features"][source], d, lib & (d["rank"] < k), tst)
            acc.append(float(np.mean(true == pred)))
        ax.plot(ks, acc, "o-", color=COLORS[source], label=source)
        print(f"  {source:32s}" + "  ".join(f"{k:2d}: {a:5.1%}" for k, a in zip(ks, acc)))
    ax.axhline(1 / len(set(d["capture"])), color="k", ls=":", label="chance")
    ax.set_xticks(ks); ax.set_xlabel("library bursts per capture used to fit"); ax.set_ylim(0, 1)
    ax.set_ylabel("which device? test accuracy"); ax.legend(fontsize=8)
    ax.set_title("How many bursts per device does the classifier need?", fontsize=10)
    fig.tight_layout()
    fig.savefig("out/explain/2_bursts_needed.png", dpi=110)


def main():
    if not os.path.exists(SETTINGS):
        sys.exit(f"no {SETTINGS}: run `python classify/classify.py select` first")
    os.makedirs("out/explain", exist_ok=True)
    d, prep = load_set(), load_prepared()
    burst_to_embedding(d, prep)
    bursts_needed(d)
    print("wrote out/explain/1_burst_to_embedding.png and 2_bursts_needed.png")


if __name__ == "__main__":
    main()
