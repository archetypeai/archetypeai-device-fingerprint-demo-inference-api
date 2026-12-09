#!/usr/bin/env python3
"""Stage 2a: check the events Stage 2b would send, against OmegaRF's rules. Read-only, no API key.

    python embed/preflight_events.py            # --batch 16, as Stage 2b

Builds the events with the same function Stage 2b uses (embed.build_events), then checks what the
Inference API would refuse (400/413) or what would make a result misleading: samples per event
against the token cap, the TIME axis against the sample rate, bytes against shape and dtype,
finite values, the 16-bit storage against the samples it stands for, request size and event
count, the burst's switch-on inside every event, roles per capture, and Stage 2b's time.
Exit status is non-zero only on FAIL.
"""
from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import omegarf_api as api
from embed.embed import FS, LEAD, N, N_RAW, build_events
from report import Report

MAX_BODY = 2 * 1024 * 1024
SECONDS_PER_EVENT = 0.8              # measured on staging, December 2026, 4,096 samples, 16 events per request


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    r = Report(f"Stage 2a: event preflight (--batch {a.batch})")
    events, d = build_events()
    r.add("INFO", "events", f"{len(events)} from {len(set(d['capture']))} captures, {N} complex samples at "
          f"{FS / 1e6:g} MS/s each ({N / FS * 1e6:.0f} us)")

    shapes = {tuple(e["shape"]) for e in events}
    n = max(int(np.prod(s)) for s in shapes)
    r.check(n <= api.MAX_SAMPLES, "samples per event <= token cap", f"{n:,} of {api.MAX_SAMPLES:,} complex samples",
            f"{n:,} > {api.MAX_SAMPLES:,}: refused (400) unless truncate: true")
    axes = {json.dumps(e["axes"]) for e in events}
    ok_axes = all(len(e["axes"]) == len(e["shape"]) == 1 and e["axes"][0]["kind"] == "TIME" and e["axes"][0]["unit"] == "s"
                  and abs(e["axes"][0]["scale"] * FS - 1) < 1e-9 for e in events)
    r.check(ok_axes and len(axes) == 1, "TIME axis = 1 / sample rate", f"{1 / FS * 1e9:.2f} ns a sample in every event",
            f"{len(axes)} different axes; expected one TIME axis of {1 / FS:.3g} s")
    r.check({e["dtype"] for e in events} == {"cf32_le"}, "dtype", "cf32_le (complex float32 pairs)",
            f"{ {e['dtype'] for e in events} }")
    bad_bytes, nonfinite = 0, 0
    for e in events:
        raw = base64.b64decode(e["data"])
        if len(raw) != int(np.prod(e["shape"])) * 8:
            bad_bytes += 1
        elif not np.isfinite(np.frombuffer(raw, "<f4")).all():
            nonfinite += 1
    r.check(not bad_bytes, "bytes match shape x dtype", "every event", f"{bad_bytes} events")
    r.check(not nonfinite, "finite values", "every sample of every event", f"{nonfinite} events with NaN or inf")
    fc = collections.Counter(e["labels"]["fc_hz"] for e in events)
    r.check(all(f > 0 for f in fc) and {e["labels"]["bw_hz"] for e in events} == {FS}, "centre frequency, bandwidth",
            ", ".join(f"{f / 1e9:.3f} GHz {k}" for f, k in sorted(fc.items())) + f"; bandwidth {FS / 1e6:g} MHz",
            "missing or zero in some events")

    s = d["samples"]
    q_db = 10 * np.log10(np.mean((d["scale"] ** 2 / 12)) / np.mean(np.abs(s) ** 2))
    r.check(q_db < -50, "16-bit storage", f"rounding to 16 bits adds noise {-q_db:.0f} dB below the signal",
            f"rounding noise only {-q_db:.0f} dB below the signal")
    on = LEAD * N // N_RAW
    p = np.abs(s) ** 2
    rise = 10 * np.log10(p[:, on + 16:].mean(1) / p[:, : on - 16].mean(1))
    r.add("INFO", "switch-on inside every event", f"at sample {on} of {N}; power after it over power before, "
          f"all 28 MHz: median {np.median(rise):.1f} dB, {int((rise < 1).sum())} events under 1 dB "
          f"(narrow Bluetooth bursts barely raise the full band; Stage 1b checks them per 1 MHz)")

    batches = [events[i:i + a.batch] for i in range(0, len(events), a.batch)]
    sizes = [len(json.dumps({"model": api.MODEL, "events": b, "readout": "mean"})) for b in batches]
    r.check(a.batch <= api.MAX_EVENTS, "events per request", f"{a.batch} of {api.MAX_EVENTS}",
            f"{a.batch} > {api.MAX_EVENTS}: refused (400)")
    r.check(max(sizes) < MAX_BODY, "request body < 2 MiB", f"largest {max(sizes) / 1e6:.2f} MB of {MAX_BODY / 1e6:.2f}",
            f"largest {max(sizes) / 1e6:.2f} MB: refused before the model (413)")
    if a.batch > 16:
        r.add("WARN", "request time", f"{a.batch} events a request has timed out on staging (504); 16 has not")

    per = collections.Counter(zip(d["capture"], d["role"]))
    caps = sorted(set(d["capture"]))
    lib = {per[(c, "library")] for c in caps}
    tst = {per[(c, "test")] for c in caps}
    r.check(len(lib) == len(tst) == 1 and 0 not in lib | tst, "every capture in library and test",
            f"library {lib.pop()} and test {tst.pop()} bursts in each of {len(caps)} captures",
            f"uneven: library {sorted(lib)}, test {sorted(tst)}")
    r.add("INFO", "Stage 2b estimate", f"{len(batches)} requests, about {len(events) * SECONDS_PER_EVENT / 60:.0f} min "
          f"at {SECONDS_PER_EVENT} s an event")
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())
