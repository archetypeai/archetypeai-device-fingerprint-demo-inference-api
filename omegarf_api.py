#!/usr/bin/env python3
"""OmegaRF on the Archetype AI Inference API, on the official Python client.

Auth and endpoint come from the environment, with a local .env loaded if present:
ATAI_API_KEY, ATAI_API_ENDPOINT. One call, `embed(events)`, posts up to 32 RF events to
`POST /api/inference/signals/embeddings` and returns one vector per event, in order.
"""
from __future__ import annotations

import base64
import json
import os

import numpy as np
from archetypeai.api_client import ApiError, ArchetypeAI

MODEL = "newton-omegarf:1.0-large"
MAX_EVENTS = 32            # per request
DEPTH = 24                # encoder blocks, for readout {"layers": {"blocks": [...]}}
MAX_SAMPLES = 8192         # complex samples per event: 2 per patch token, 4,096 tokens at most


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
    """Embed up to MAX_EVENTS events; returns an (n, dim) float32 array.

    Embedding is safe to repeat, so the client retries 408/429/5xx and lost connections with
    backoff. What it gives up on is a RuntimeError; for a refusal it starts with "HTTP 4".
    """
    assert 0 < len(events) <= MAX_EVENTS
    base = endpoint()
    client = ArchetypeAI(os.environ["ATAI_API_KEY"], api_endpoint=base, client="agent_skills", num_retries=tries)
    body = json.dumps({"model": MODEL, "inputs": [{"events": events}], "readout": readout}).encode()
    try:
        r = client.requests_post(f"{base}/inference/signals/embeddings", data_payload=body,
                                 additional_headers={"Content-Type": "application/json"}, idempotent=True)
    except ApiError as e:
        raise RuntimeError(str(e)[:500]) from None
    return np.array([d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])], dtype=np.float32)
