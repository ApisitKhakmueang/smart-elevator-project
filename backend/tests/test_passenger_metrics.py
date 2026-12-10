import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

from baselines import nearest_car_policy  # noqa: E402
from enviroment_final import SmartElevatorEnv  # noqa: E402

DOWN, STOP, UP = 0, 1, 2


def make_env():
    env = SmartElevatorEnv(arrival_probability=0.0)  # no random arrivals
    env.reset()  # elevators start at floors [0, 1, 3, 5, 7, 9]
    return env


def add_passenger(env, floor, going_up=True):
    idx = floor if going_up else floor + env.num_floors
    env.hall_calls[idx] += 1
    env.hall_queue[idx].append(env.current_step)
    env.total_arrivals += 1


def test_hall_wait_ride_and_journey_are_measured_per_passenger(monkeypatch):
    env = make_env()
    add_passenger(env, floor=0, going_up=True)

    # Car 0 sits at floor 0 pressing DOWN (blocked, doors shut) for 3 steps.
    for _ in range(3):
        env.step(np.array([DOWN, STOP, STOP, STOP, STOP, STOP]))

    monkeypatch.setattr(np.random, "randint", lambda lo, hi: 3)  # destination = floor 3
    _, _, _, _, info = env.step(np.full(6, STOP))
    assert info["total_boarded"] == 1
    assert info["avg_hall_wait"] == 3

    for _ in range(3):  # ride up 3 floors; drop-off is automatic at the destination
        _, _, _, _, info = env.step(np.array([UP, STOP, STOP, STOP, STOP, STOP]))

    assert info["total_delivered"] == 1
    assert info["avg_ride_time"] == 3
    assert info["avg_journey_time"] == 6


def test_max_hall_wait_includes_people_still_waiting():
    env = make_env()
    add_passenger(env, floor=5, going_up=False)
    for _ in range(4):  # nobody ever opens doors
        _, _, _, _, info = env.step(np.full(6, DOWN))
    assert info["total_boarded"] == 0
    assert info["max_hall_wait"] == 4


def test_tracking_stays_in_sync_with_counts_under_heavy_load():
    np.random.seed(0)
    env = SmartElevatorEnv(arrival_batches=4)
    env.reset()
    for _ in range(200):
        _, _, _, _, info = env.step(nearest_car_policy(env))
        assert [len(q) for q in env.hall_queue] == env.hall_calls.astype(int).tolist()
        assert [[len(r) for r in car] for car in env.car_riders] == env.car_calls.astype(int).tolist()
    assert info["total_arrivals"] == info["total_boarded"] + info["waiting_hall"]
    assert info["total_boarded"] == info["total_delivered"] + info["waiting_car"]
