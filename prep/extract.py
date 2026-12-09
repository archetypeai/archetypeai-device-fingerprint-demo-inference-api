#!/usr/bin/env python3
"""Stage 0b: read WIDEFT's bursts out of the zip and write one SigMF recording per capture.

    python prep/extract.py             # --bursts 30

WIDEFT has 147 captures (138 devices; some were recorded in more than one radio mode), each of
100 bursts in its own file, numbered in recording order. This keeps --bursts of them per capture,
evenly spaced over the 100, and writes data/raw/<capture>.sigmf-data with the bursts one after
another, plus a .sigmf-meta whose annotations say where each burst starts and ends.

Two things about the source the script handles:
- The burst files are named .sc16 (16-bit integer pairs) but hold 32-bit float pairs (cf32_le);
  read as integers they are noise. The script checks that every file reads as finite cf32.
- 15 paths in index.csv don't match their folder's spelling in the zip (for example "Harmon
  Kardon" for Harman_Kardon). Each is matched to the closest folder name no other index row names.
- 40 burst files repeat an earlier file of the same capture byte for byte (the same burst saved
  twice, under two numbers). Repeats are skipped before the bursts are chosen, so no burst can
  be in both the library and the test.
"""
from __future__ import annotations

import argparse
import collections
import csv
import difflib
import io
import json
import os
import zipfile

import numpy as np

ZIP = "data/download/WIDEFT.zip"
RAW = "data/raw"
FS = 56e6                    # samples per second, from the dataset's README
PREFIX = 5000                # noise samples the dataset keeps before each burst's switch-on


def hz(text: str) -> float:
    value, unit = text.split()
    return float(value) * {"GHz": 1e9, "MHz": 1e6}[unit]


def captures(z: zipfile.ZipFile) -> tuple[list[dict], dict[str, str]]:
    """index.csv as one dict per capture, each with its folder in the zip; and the folders renamed."""
    rows = list(csv.DictReader(io.StringIO(z.read("WIDEFT/index.csv").decode())))
    folders = collections.defaultdict(list)
    for n in z.namelist():
        if n.endswith(".sc16"):
            folders[n.rsplit("/", 1)[0] + "/"].append(n)
    listed = {r["PATH"].replace("*.sc16", "") for r in rows}
    renamed, out = {}, []
    for i, r in enumerate(rows, start=1):
        folder = r["PATH"].replace("*.sc16", "")
        if folder not in folders:
            spare = [d for d in folders if d not in listed and d not in renamed.values()]
            folder = difflib.get_close_matches(folder, spare, 1, 0.8)[0]
            renamed[r["PATH"].replace("*.sc16", "")] = folder
        kind = r["WIRELESS_TYPE"].replace("WiFI", "WiFi")
        band = "5GHz" if hz(r["CENTER_FREQUENCY"]) > 4e9 else ("2.4GHz" if hz(r["CENTER_FREQUENCY"]) > 2e9 else "sub-GHz")
        tail = folder.rstrip("/").rsplit("/", 1)[1]
        unit = tail.rsplit("_", 1)[1] if "_" in tail and tail.rsplit("_", 1)[1].isdigit() else "1"   # 2 folders lack it
        out.append({
            "capture": f"c{i:03d}", "device_id": int(r["DEVICE_ID"]), "type": kind, "band": band,
            "protocol": r["PROTOCOL"], "make": r["DEVICE_MAKE"], "model": r["DEVICE_MODEL"], "unit": int(unit),
            "center_hz": hz(r["CENTER_FREQUENCY"]), "notes": r["NOTES"], "folder": folder,
            "files": sorted(folders[folder], key=lambda n: int(n.rsplit("/", 1)[1].split(".")[0])),
        })
    return out, renamed


def model_key(c: dict) -> str:
    """Captures with the same key are units of one model, in one radio mode: the `unit` question."""
    return " ".join(x for x in (c["type"], c["make"], c["model"], c["band"], c["protocol"]) if x not in ("N/A", ""))


def read_meta(capture: str) -> dict:
    return json.load(open(f"{RAW}/{capture}.sigmf-meta"))


def read_bursts(capture: str) -> tuple[list[np.ndarray], dict]:
    """One capture's bursts as complex64 arrays, and its SigMF metadata."""
    meta = read_meta(capture)
    x = np.fromfile(f"{RAW}/{capture}.sigmf-data", dtype="<c8")
    return [x[a["core:sample_start"]: a["core:sample_start"] + a["core:sample_count"]] for a in meta["annotations"]], meta


def raw_captures() -> list[str]:
    return sorted(p.removesuffix(".sigmf-meta") for p in os.listdir(RAW) if p.endswith(".sigmf-meta")) \
        if os.path.isdir(RAW) else []


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bursts", type=int, default=30, help="bursts kept per capture, evenly spaced over its 100")
    a = ap.parse_args()
    if not os.path.exists(ZIP):
        raise SystemExit(f"no {ZIP}: run prep/download.py")
    z = zipfile.ZipFile(ZIP)
    caps, renamed = captures(z)
    for old, new in renamed.items():
        print(f"  index path {old} -> folder {new}")
    os.makedirs(RAW, exist_ok=True)
    wrote = kept = repeats = 0
    for c in caps:
        path = f"{RAW}/{c['capture']}"
        if os.path.exists(path + ".sigmf-meta"):
            kept += 1
            continue
        first, files = set(), []
        for n in c["files"]:                     # skip byte-identical repeats (same CRC and size)
            info = z.getinfo(n)
            if (info.CRC, info.file_size) not in first:
                first.add((info.CRC, info.file_size))
                files.append(n)
        repeats += len(c["files"]) - len(files)
        pick = np.linspace(0, len(files) - 1, a.bursts).round().astype(int)
        bursts, notes, start = [], [], 0
        for n in np.array(files)[pick]:
            x = np.frombuffer(z.read(n), dtype="<c8")
            if not np.isfinite(x).all() or np.abs(x).max() > 2:
                raise SystemExit(f"{n} doesn't read as cf32_le: the format assumption is wrong")
            bursts.append(x)
            notes.append({"core:sample_start": start, "core:sample_count": len(x), "core:label": "burst",
                          "wideft:burst_id": int(n.rsplit("/", 1)[1].split(".")[0])})
            start += len(x)
        np.concatenate(bursts).astype("<c8").tofile(path + ".sigmf-data")
        meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": FS, "core:version": "1.0.0",
                           "core:description": f"WIDEFT {c['folder']}: {a.bursts} of {len(files)} distinct bursts",
                           "core:license": "https://creativecommons.org/licenses/by/4.0/",
                           **{f"wideft:{k}": v for k, v in c.items() if k not in ("files", "center_hz")},
                           "wideft:model_key": model_key(c), "wideft:bursts_in_source": len(c["files"]),
                           "wideft:repeats_skipped": len(c["files"]) - len(files)},
                "captures": [{"core:sample_start": 0, "core:frequency": c["center_hz"]}],
                "annotations": notes}
        json.dump(meta, open(path + ".sigmf-meta", "w"), indent=1)
        wrote += 1
        if wrote % 20 == 0:
            print(f"  {wrote + kept}/{len(caps)} captures", flush=True)
    per = collections.Counter(c["type"] for c in caps)
    print(f"wrote {wrote} captures to {RAW}/ ({kept} already there): "
          + ", ".join(f"{k} {v}" for k, v in sorted(per.items())) + f"; {a.bursts} bursts each; skipped {repeats} repeated burst files")


if __name__ == "__main__":
    main()
