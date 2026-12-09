#!/usr/bin/env python3
"""Stage 0a: download WIDEFT (2.05 GB) from Zenodo into data/download/ and check its md5.

    python prep/download.py            # --connections 8

Zenodo serves one connection at about 0.5 MB/s, so the file is fetched in 16 MB ranges over
several connections at once (about 5 min instead of over an hour). Each range is retried on
error. A complete file whose md5 matches is kept and not downloaded again.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import ssl
import time
import urllib.request

import certifi

RECORD, KEY = "4116383", "WIDEFT.zip"
OUT = f"data/download/{KEY}"
CHUNK = 16 << 20
SSL = ssl.create_default_context(cafile=certifi.where())


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--connections", type=int, default=8)
    a = ap.parse_args()
    meta = json.load(urllib.request.urlopen(f"https://zenodo.org/api/records/{RECORD}", context=SSL, timeout=60))
    f = next(x for x in meta["files"] if x["key"] == KEY)
    size, want = f["size"], f["checksum"].split(":")[1]
    if os.path.exists(OUT) and os.path.getsize(OUT) == size and md5(OUT) == want:
        print(f"kept {OUT}: already downloaded, md5 {want} OK")
        return
    url = urllib.request.urlopen(urllib.request.Request(f["links"]["self"], method="HEAD"), context=SSL).url
    os.makedirs("data/download", exist_ok=True)
    with open(OUT, "wb") as fh:
        fh.truncate(size)

    def get(offset: int) -> int:
        rng = f"bytes={offset}-{min(offset + CHUNK, size) - 1}"
        for attempt in range(8):
            try:
                req = urllib.request.Request(url, headers={"Range": rng})
                data = urllib.request.urlopen(req, context=SSL, timeout=120).read()
                with open(OUT, "r+b") as fh:
                    fh.seek(offset)
                    fh.write(data)
                return len(data)
            except OSError:
                time.sleep(2 ** attempt)
        raise SystemExit(f"range {rng} failed 8 times: check the connection and run again")

    print(f"downloading {KEY} ({size / 1e9:.2f} GB) from zenodo.org/records/{RECORD}, {a.connections} connections")
    t0, done, step = time.time(), 0, 256 << 20
    with cf.ThreadPoolExecutor(a.connections) as ex:
        for n in ex.map(get, range(0, size, CHUNK)):
            done += n
            if done % step < CHUNK or done == size:
                print(f"  {done / 1e9:.2f} / {size / 1e9:.2f} GB, {done / (time.time() - t0) / 1e6:.1f} MB/s", flush=True)
    got = md5(OUT)
    if got != want:
        raise SystemExit(f"md5 {got}, expected {want}: delete {OUT} and run again")
    print(f"wrote {OUT}: md5 {got} OK, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
