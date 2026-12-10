import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

from dispatch_env import DOWN, STOP, UP, DispatchEnv, eta_greedy_assignment  # noqa: E402


def make_env():
    env = DispatchEnv(arrival_probability=0.0)
    env.reset()  # cars at floors [0, 1, 3, 5, 7, 9]
    return env


def call(env, floor, up=True):
    slot = floor if up else floor + env.num_floors
    env.hall_calls[slot] += 1
    env.hall_queue[slot].append(env.current_step)
    env.total_arrivals += 1
    return slot


def test_only_assigned_car_moves_to_hall_call():
    env = make_env()
    slot = call(env, floor=6, up=False)
    assignment = np.zeros(env.num_slots, dtype=int)
    assignment[slot] = 2  # car 2 at floor 3
    actions = env.low_level_actions(assignment)
    assert actions[2] == UP
    assert all(actions[i] == STOP for i in range(6) if i != 2)


def test_assigned_car_stops_to_load_and_passenger_is_picked_up():
    env = make_env()
    slot = call(env, floor=5, up=True)
    assignment = np.full(env.num_slots, 3)  # car 3 is at floor 5
    assert env.low_level_actions(assignment)[3] == STOP
    env.step(assignment)
    assert env.hall_calls[slot] == 0 and env.car_calls[3].sum() == 1


def test_full_car_does_not_stop_for_pickup():
    env = make_env()
    call(env, floor=5, up=True)
    env.car_calls[3][8] = 4  # car 3 full, heading to floor 8
    env.elevator_directions[3] = 1
    assert env.low_level_actions(np.full(env.num_slots, 3))[3] == UP


def test_scan_keeps_direction_before_reversing():
    env = make_env()
    env.elevator_positions[0] = 4
    env.elevator_directions[0] = -1
    env.car_calls[0][[2, 5]] = 1  # floor 5 is nearer, but car is going down
    assert env.low_level_actions(np.zeros(env.num_slots, dtype=int))[0] == DOWN


def test_eta_greedy_picks_closest_car_and_serves_everyone():
    env = make_env()
    slot = call(env, floor=8, up=False)
    assert eta_greedy_assignment(env)[slot] in (4, 5)  # cars at floors 7 and 9

    np.random.seed(0)
    env = DispatchEnv(arrival_batches=2)
    env.reset()
    for _ in range(200):
        _, reward, _, _, info = env.step(eta_greedy_assignment(env))
        assert reward <= 0
    assert info["total_delivered"] / info["total_arrivals"] > 0.9


def test_observation_matches_space():
    env = DispatchEnv(random_load=True)
    obs, _ = env.reset()
    for _ in range(50):
        obs, *_ = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)


def test_residual_rank_zero_reproduces_eta_greedy_exactly():
    from dispatch_env import ResidualDispatchEnv

    results = []
    for env_cls, act in [
        (DispatchEnv, eta_greedy_assignment),
        (ResidualDispatchEnv, lambda e: np.zeros(e.num_slots, dtype=int)),
    ]:
        np.random.seed(3)
        env = env_cls(arrival_batches=3)
        env.reset()
        for _ in range(200):
            *_, info = env.step(act(env))
        results.append((info["total_delivered"], info["sum_hall_wait"], info["total_energy"]))
    assert results[0] == results[1]


def test_residual_observation_matches_space():
    from dispatch_env import ResidualDispatchEnv

    env = ResidualDispatchEnv(random_load=True)
    obs, _ = env.reset()
    for _ in range(50):
        obs, *_ = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)
