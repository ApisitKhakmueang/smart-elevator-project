import os
import sys
from pathlib import Path

import pytest

os.environ["ELEVATOR_POLICY"] = "eta-greedy"  # no model file needed
os.environ["STEP_DELAY"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402


@pytest.mark.parametrize("query, expected", [
    ("", 1), ("?load=1", 1), ("?load=2", 2), ("?load=4", 4),
    ("?load=3", 1), ("?load=abc", 1),  # anything else falls back to x1
])
def test_websocket_runs_at_requested_load(query, expected):
    with TestClient(server.app).websocket_connect(f"/ws/step{query}") as ws:
        assert ws.receive_json()["load"] == expected


def test_heavier_load_brings_more_passengers():
    def arrivals(load):
        env = server.new_simulation(load)
        for _ in range(200):
            env.step(server.policy(env))  # eta-greedy is a dispatch policy
        return env.total_arrivals

    assert arrivals(4) > 2 * arrivals(1)
