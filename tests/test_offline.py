"""omegarf_api.embed(), with the network faked: what is sent, and how failures come back. No key needed."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import omegarf_api as api  # noqa: E402

EVENTS = [api.iq_event(np.ones(8, np.complex64), 1e6, 2.4e9)] * 2


def answer(status, body):
    r = requests.Response()
    r.status_code, r._content = status, json.dumps(body).encode()
    return r


@pytest.fixture
def post(monkeypatch):
    monkeypatch.setenv("ATAI_API_KEY", "k")
    monkeypatch.setenv("ATAI_API_ENDPOINT", "https://example.test")
    monkeypatch.setattr("time.sleep", lambda s: None)
    sent, answers = [], []

    def fake(url, data=None, headers=None, timeout=None, **_):
        sent.append((url, json.loads(data), headers))
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(requests, "post", fake)
    return sent, answers


OK = {"data": [{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]}


def test_request_and_order(post):
    sent, answers = post
    answers.append(answer(200, OK))
    assert api.embed(EVENTS).tolist() == [[1.0], [2.0]]
    url, body, headers = sent[0]
    assert url == "https://example.test/api/inference/signals/embeddings"
    assert body == {"model": api.MODEL, "inputs": [{"events": EVENTS}], "readout": "mean"}
    assert headers["X-Atai-Client"] == "agent_skills" and headers["Authorization"] == "Bearer k"


def test_busy_and_lost_connections_are_retried(post):
    sent, answers = post
    answers += [answer(503, {}), requests.ConnectionError("reset"), answer(200, OK)]
    assert len(api.embed(EVENTS)) == 2 and len(sent) == 3


def test_a_refusal_is_not_retried(post):
    sent, answers = post
    answers.append(answer(400, {"errors": [{"message": "item 1: too long"}]}))
    with pytest.raises(RuntimeError, match="^HTTP 400.*item 1"):
        api.embed(EVENTS)
    assert len(sent) == 1


def test_no_answer_is_not_a_refusal(post):
    _, answers = post
    answers += [requests.ConnectionError("reset")] * 2
    with pytest.raises(RuntimeError) as e:
        api.embed(EVENTS, tries=2)
    assert "HTTP 4" not in str(e.value)
