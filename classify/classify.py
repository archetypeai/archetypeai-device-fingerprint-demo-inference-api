#!/usr/bin/env python3
"""Stage 3: name the transmitter from OmegaRF embeddings: choose settings on the library, score the test once.

    python classify/classify.py select      # cross-validation on the library; freezes out/classify/settings.json
    python classify/classify.py test        # the frozen settings, fitted on the library, scored once on the test

  device  which of the 147 captures sent this burst?             147 classes; chance 0.7%
  unit    which unit of its model? (14 models with 2-8 units)     one classifier per model; chance 33%

The encoder stays frozen; only a small readout is fitted on the embeddings, one per question: a
linear probe (logistic regression) or kNN. Roles come from Stage 1c: the library is each
capture's first 21 bursts, the test its last 9. `select` never reads a test event: it scores
each candidate by 3-fold cross-validation over blocks of 7 consecutive library bursts (train on
two blocks, score the third), so it too is scored on bursts recorded apart from its training.

Two references get the same readouts, tuned the same way, with no OmegaRF: the classic hand-made
input (the burst's log power spectrum and its amplitude over time, 1,024 numbers), and its level
alone (one number: in a chamber at a fixed distance, loudness says something about a device).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from embed.embed import OUT, load_prepared

QUESTIONS = ("device", "unit")
READOUTS = [("linear", c) for c in (0.01, 0.1, 1.0, 10.0)] + [("knn", k) for k in (1, 5, 10)]
BLOCK = 7                                       # library bursts per cross-validation fold
SETTINGS = "out/classify/settings.json"
SOURCES = ("OmegaRF", "baseline: spectrum + envelope", "level only")


def model(readout):
    kind, p = readout
    if kind == "linear":
        return make_pipeline(StandardScaler(), LogisticRegression(C=p, max_iter=3000))
    return KNeighborsClassifier(int(p), metric="cosine")


def describe(readout) -> str:
    return f"linear probe C={readout[1]:g}" if readout[0] == "linear" else f"kNN k={int(readout[1])}"


def baseline(samples: np.ndarray, parts: int = 512) -> np.ndarray:
    """The burst's log power spectrum (512 bands of 55 kHz) and amplitude over time (512 steps of 0.29 us)."""
    spec = np.log10(np.abs(np.fft.fftshift(np.fft.fft(samples, axis=1), axes=1)) ** 2 + 1e-20)
    env = np.abs(samples)
    n = len(samples)
    return np.c_[spec.reshape(n, parts, -1).mean(2), env.reshape(n, parts, -1).mean(2)]


def load_set() -> dict:
    """Embeddings and prepared events, aligned: features per source, labels, roles, ranks."""
    if not os.path.exists(OUT):
        sys.exit(f"no {OUT}: run Stage 2b (python embed/embed.py) first")
    emb = np.load(OUT)
    d = load_prepared()
    assert list(emb["event"]) == list(d["event"]), "embeddings and prepared events out of step: rerun Stage 2b"
    e = emb["embedding"] / np.linalg.norm(emb["embedding"], axis=1, keepdims=True)
    units = {}
    for k, dev in zip(d["model_key"], d["device_id"]):
        units.setdefault(k, set()).add(dev)
    return {"features": dict(zip(SOURCES, (e, baseline(d["samples"]), d["level"][:, None]))),
            "capture": d["capture"], "model_key": d["model_key"], "type": d["type"],
            "multi": np.array([len(units[k]) > 1 for k in d["model_key"]]),
            "role": d["role"], "rank": d["rank"], "event": d["event"]}


def predict(question, readout, x, d, train, score) -> tuple[np.ndarray, np.ndarray]:
    """Fit on `train`, predict `score`: one classifier (device) or one per model (unit). Returns (true, predicted)."""
    y = d["capture"]
    if question == "device":
        return y[score], model(readout).fit(x[train], y[train]).predict(x[score])
    true, pred = [], []
    for k in sorted(set(d["model_key"][d["multi"]])):
        m = d["model_key"] == k
        true.append(y[score & m])
        pred.append(model(readout).fit(x[train & m], y[train & m]).predict(x[score & m]))
    return np.concatenate(true), np.concatenate(pred)


def cv_accuracy(question, readout, x, d) -> float:
    lib = d["role"] == "library"
    block = d["rank"] // BLOCK
    true, pred = [], []
    for b in sorted(set(block[lib])):
        t, p = predict(question, readout, x, d, lib & (block != b), lib & (block == b))
        true.append(t); pred.append(p)
    return float(np.mean(np.concatenate(true) == np.concatenate(pred)))


def chance(d) -> dict:
    tst = d["role"] == "test"
    units = {k: len(set(d["capture"][d["model_key"] == k])) for k in set(d["model_key"][d["multi"]])}
    return {"device": 1 / len(set(d["capture"])),
            "unit": float(np.mean([1 / units[k] for k in d["model_key"][tst & d["multi"]]]))}


def select() -> None:
    d = load_set()
    lib = d["role"] == "library"
    print(f"select: library only ({lib.sum()} bursts), 3-fold CV over blocks of {BLOCK} consecutive bursts")
    print(f"  readouts {', '.join(describe(r) for r in READOUTS)}")
    table, settings = {}, {"rule": f"highest mean accuracy over {' and '.join(QUESTIONS)}; 3-fold CV over blocks of "
                                   f"{BLOCK} consecutive library bursts", "readouts": {}}
    for source in SOURCES:
        x = d["features"][source]
        for r in READOUTS:
            if source == "level only" and r[0] == "knn":
                continue                          # cosine distance between single numbers is meaningless
            table[(source, r)] = {q: cv_accuracy(q, r, x, d) for q in QUESTIONS}
            a = table[(source, r)]
            print(f"    {source:30s} {describe(r):20s}" + "  ".join(f"{q} {a[q]:6.1%}" for q in QUESTIONS), flush=True)
        r, a = max(((r, a) for (s, r), a in table.items() if s == source), key=lambda ra: np.mean(list(ra[1].values())))
        settings["readouts"][source] = {"readout": list(r), "library_cv": a}
        print(f"  {source}: best {describe(r)}  " + "  ".join(f"{q} {a[q]:.1%}" for q in QUESTIONS), flush=True)
    settings["chance"] = chance(d)
    settings["selection"] = {f"{s} | {describe(r)}": a for (s, r), a in table.items()}
    os.makedirs("out/classify", exist_ok=True)
    json.dump(settings, open(SETTINGS, "w"), indent=2)
    print(f"chosen and frozen -> {SETTINGS}")


def test() -> None:
    if not os.path.exists(SETTINGS):
        sys.exit(f"no {SETTINGS}: run `python classify/classify.py select` first")
    st = json.load(open(SETTINGS))
    d = load_set()
    lib, tst = d["role"] == "library", d["role"] == "test"
    ch = chance(d)
    print(f"test: fitted on {lib.sum()} library bursts (each capture's first 21), "
          f"scored once on {tst.sum()} test bursts (its last 9)")
    print(f"  {'':52s}" + "".join(f"{q:>10s}" for q in QUESTIONS))
    report, preds = {"settings": SETTINGS, "chance": ch, "results": {}}, {}
    for source in SOURCES:
        r = tuple(st["readouts"][source]["readout"])
        row = {}
        for q in QUESTIONS:
            true, pred = predict(q, r, d["features"][source], d, lib, tst)
            row[q] = float(np.mean(true == pred))
            preds[(source, q)] = (true, pred)
        t, p = preds[(source, "device")]
        row["device_by_type"] = {k: float(np.mean((t == p)[d["type"][tst] == k])) for k in ("Bluetooth", "WiFi")}
        report["results"][source] = {"readout": describe(r), **row}
        print(f"  {source + ' (' + describe(r) + ')':52s}" + "".join(f"{row[q]:>10.1%}" for q in QUESTIONS))
    print(f"  {'chance':52s}" + "".join(f"{ch[q]:>10.1%}" for q in QUESTIONS))
    om = report["results"]["OmegaRF"]["device_by_type"]
    bl = report["results"][SOURCES[1]]["device_by_type"]
    print("  device, by type: " + ", ".join(f"{k} OmegaRF {om[k]:.1%} vs baseline {bl[k]:.1%}" for k in om))
    per_model = {}
    for k in sorted(set(d["model_key"][d["multi"]])):
        sel = d["model_key"][tst & d["multi"]] == k
        per_model[k] = {s: float(np.mean((preds[(s, "unit")][0] == preds[(s, "unit")][1])[sel])) for s in SOURCES[:2]}
        per_model[k]["units"] = len(set(d["capture"][d["model_key"] == k]))
    report["unit_per_model"] = per_model
    json.dump(report, open("out/classify/test.json", "w"), indent=2)
    plot(d, report, preds)
    print("wrote out/classify/test.json and test.png")


def plot(d, report, preds) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(22, 6.5), gridspec_kw={"width_ratios": [0.8, 1.4, 1.0]})
    res, ch = report["results"], report["chance"]
    w = 0.27
    for i, s in enumerate(SOURCES):
        vals = [res[s][q] for q in QUESTIONS]
        bars = ax[0].bar(np.arange(2) + (i - 1) * w, vals, w, label=s, color=("tab:purple", "tab:gray", "0.8")[i])
        ax[0].bar_label(bars, [f"{v:.0%}" for v in vals], fontsize=8)
    for j, q in enumerate(QUESTIONS):
        ax[0].hlines(ch[q], j - 1.5 * w, j + 1.5 * w, colors="k", linestyles=":", label="chance" if j == 0 else None)
    ax[0].set_xticks(range(2), ["which device?\n(147 captures)", "which unit of its model?\n(14 models)"])
    ax[0].set_ylim(0, 1); ax[0].set_ylabel("test accuracy (scored once)"); ax[0].legend(fontsize=8)
    ax[0].set_title("Test: each capture's last 9 bursts")

    pm = report["unit_per_model"]
    keys = sorted(pm, key=lambda k: -pm[k]["OmegaRF"])
    y = np.arange(len(keys))
    ax[1].barh(y - 0.2, [pm[k]["OmegaRF"] for k in keys], 0.4, color="tab:purple", label="OmegaRF")
    ax[1].barh(y + 0.2, [pm[k][SOURCES[1]] for k in keys], 0.4, color="tab:gray", label=SOURCES[1])
    ax[1].scatter([1 / pm[k]["units"] for k in keys], y, marker="|", s=200, color="k", label="chance", zorder=3)
    ax[1].set_yticks(y, [f"{k} ({pm[k]['units']} units)" for k in keys], fontsize=8)
    ax[1].invert_yaxis(); ax[1].set_xlim(0, 1); ax[1].legend(fontsize=8, loc="lower right")
    ax[1].set_title("Which unit of its model? Test accuracy per model")

    k = max(pm, key=lambda k: pm[k]["units"])
    m = d["model_key"] == k
    xy = TSNE(2, perplexity=20, init="pca", random_state=0).fit_transform(d["features"]["OmegaRF"][m])
    caps, tst = d["capture"][m], d["role"][m] == "test"
    for c in sorted(set(caps)):
        ax[2].scatter(*xy[caps == c].T, s=14, label=c)
    ax[2].scatter(*xy[tst].T, s=50, facecolors="none", edgecolors="k", linewidths=0.5, label="test bursts (circled)")
    ax[2].legend(fontsize=7, ncol=2); ax[2].set_xticks([]); ax[2].set_yticks([])
    ax[2].set_title(f"OmegaRF embeddings, t-SNE:\n{k}, {pm[k]['units']} units", fontsize=10)
    fig.tight_layout()
    fig.savefig("out/classify/test.png", dpi=110)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["select", "test"])
    {"select": select, "test": test}[ap.parse_args().command]()


if __name__ == "__main__":
    main()
