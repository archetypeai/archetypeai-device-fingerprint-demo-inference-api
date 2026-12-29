#!/usr/bin/env python3
"""Minimal stdlib-only client for OmegaRF on the Archetype AI Inference API.

Auth and endpoint come from the environment, with a local .env loaded if present:
ATAI_API_KEY, ATAI_API_ENDPOINT. One call, `embed(events)`, posts up to 32 RF events to
`POST /api/inference/signals/embeddings` and returns one vector per event, in order.
"""
from __future__ import annotations

import base64
import json
import ssl
import os
import time
import urllib.error
import urllib.request

import certifi
import numpy as np

SSL = ssl.create_default_context(cafile=certifi.where())
MODEL = "newton-omegarf:1.0-large"
MAX_EVENTS = 32            # per request
DEPTH = 24                # encoder blocks, for readout {"layers": {"blocks": [...]}}
MAX_SAMPLES = 8192         # complex samples per event: 2 per patch token, 4,096 tokens at most
RETRY = {429, 503, 504}


def load_dotenv(path: str = ".env") -> None:
    """Fill ATAI_* from .env. A variable already set in the shell wins."""
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip("'\"")
        if not os.environ.get(key.strip()):
            os.environ[key.strip()] = value


def endpoint() -> str:
    load_dotenv()
    base = os.environ.get("ATAI_API_ENDPOINT", "").rstrip("/")
    if not base or not os.environ.get("ATAI_API_KEY"):
        raise SystemExit("set ATAI_API_KEY and ATAI_API_ENDPOINT (in .env or the shell)")
    return base if base.endswith("/api") else base + "/api"


def iq_event(iq: np.ndarray, sample_rate_hz: float, center_hz: float) -> dict:
    """One complex baseband slice as an `array` event: cf32_le bytes, one TIME axis."""
    iq = np.ascontiguousarray(iq, dtype="<c8")
    return {
        "type": "array",
        "data": base64.b64encode(iq.tobytes()).decode(),
        "dtype": "cf32_le",
        "shape": [len(iq)],
        "axes": [{"kind": "TIME", "unit": "s", "scale": 1.0 / sample_rate_hz}],
        "labels": {"fc_hz": center_hz, "bw_hz": sample_rate_hz},
    }


def embed(events: list[dict], readout: str | dict = "mean", tries: int = 6) -> np.ndarray:
    """Embed up to MAX_EVENTS events; returns an (n, dim) float32 array. Retries 429/503/504."""
    assert 0 < len(events) <= MAX_EVENTS
    body = json.dumps({"model": MODEL, "inputs": [{"events": events}], "readout": readout}).encode()
    req = urllib.request.Request(
        endpoint() + "/inference/signals/embeddings", body,
        {"Authorization": f"Bearer {os.environ['ATAI_API_KEY']}", "Content-Type": "application/json"})
    for attempt in range(tries):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=300, context=SSL))
            return np.array([d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])],
                            dtype=np.float32)
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:500]
            if e.code not in RETRY or attempt == tries - 1:
                raise RuntimeError(f"HTTP {e.code}: {msg}") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt == tries - 1:
                raise
        time.sleep(2 ** attempt)
