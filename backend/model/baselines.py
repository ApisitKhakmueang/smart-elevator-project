"""Non-learning dispatch policies used as benchmarks for the PPO agent.

Every policy takes the raw (unwrapped) SmartElevatorEnv and returns an action
array of shape (num_elevators,) with values 0 = down, 1 = stop/open, 2 = up.
"""
import numpy as np

DOWN, STOP, UP = 0, 1, 2
CAPACITY = 4  # must match the loading limit in SmartElevatorEnv._clear_serviced_calls


def _move_towards(floor, target):
    if target == floor:
        return STOP
    return UP if target > floor else DOWN


def nearest_car_policy(env):
    """Collective-control heuristic.

    * A loaded car keeps going in its current direction to the next destination
      (SCAN), stopping on the way to pick up waiting people if it has room.
    * Empty cars are each assigned a different hall call: the nearest one not
      already claimed. Cars with nothing to do stay where they are.
    """
    n, num_floors = env.num_elevators, env.num_floors
    actions = np.full(n, STOP, dtype=int)
    hall = env.hall_calls
    open_calls = set(np.where((hall[:num_floors] > 0) | (hall[num_floors:] > 0))[0].tolist())

    empty_cars = []
    for i in range(n):
        floor = int(env.elevator_positions[i])
        load = env.car_calls[i].sum()
        if load == 0:
            empty_cars.append(i)
            continue

        dests = np.where(env.car_calls[i] > 0)[0]
        direction = env.elevator_directions[i]
        if direction >= 0:
            ahead = dests[dests >= floor]
            target = ahead.min() if len(ahead) else dests.max()
        else:
            ahead = dests[dests <= floor]
            target = ahead.max() if len(ahead) else dests.min()

        if floor in open_calls and load < CAPACITY:
            actions[i] = STOP  # pick up on the way
            open_calls.discard(floor)
        else:
            actions[i] = _move_towards(floor, target)

    for i in empty_cars:
        if not open_calls:
            break  # idle cars stay put (STOP)
        floor = int(env.elevator_positions[i])
        call = min(open_calls, key=lambda f: abs(f - floor))
        open_calls.discard(call)
        actions[i] = _move_towards(floor, call)

    return actions


def random_policy(env, rng=np.random.default_rng()):
    return rng.integers(0, 3, size=env.num_elevators)


POLICIES = {
    "nearest-car": nearest_car_policy,
    "random": random_policy,
}
