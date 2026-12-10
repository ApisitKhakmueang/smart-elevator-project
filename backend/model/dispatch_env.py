"""Dispatch-level environment: the agent assigns hall calls to cars.

Instead of steering 6 cars floor by floor (3^6 joint actions every step), the
agent answers one question per hall call: *which car should serve it?*
A fixed SCAN controller then drives every car to its assigned calls and its
passengers' destinations. This is how real group-control systems are split:
learning decides the assignment, deterministic logic does the driving.

The building simulation itself (arrivals, boarding, drop-off, metrics) is the
unchanged SmartElevatorEnv, so results are directly comparable with the
original PPO model and the baselines.
"""
import numpy as np
from gymnasium import spaces

from enviroment_final import SmartElevatorEnv

DOWN, STOP, UP = 0, 1, 2
CAPACITY = 4
LONG_WAIT = 10  # steps; waits beyond this are penalised extra (fairness)


class DispatchEnv(SmartElevatorEnv):
    def __init__(self, arrival_probability=0.20, arrival_batches=1, random_load=False, max_batches=4):
        super().__init__(arrival_probability, arrival_batches)
        self.random_load = random_load
        self.max_batches = max_batches
        n, num_floors = self.num_elevators, self.num_floors
        self.num_slots = 2 * num_floors  # slot s: floor s % F, going up if s < F else down

        self.action_space = spaces.MultiDiscrete([n] * self.num_slots)
        obs_size = 3 * n + n * num_floors + 2 * self.num_slots + self.num_slots * n
        self.observation_space = spaces.Box(low=-1.0, high=2.0, shape=(obs_size,), dtype=np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        if self.random_load:  # train across light to heavy traffic
            self.arrival_batches = np.random.randint(1, self.max_batches + 1)
        super().reset(seed=seed, options=options)
        return self.dispatch_obs(), {}

    def step(self, assignment):
        return self.step_low_level(self.low_level_actions(assignment), dispatch=True)

    def step_low_level(self, actions, dispatch=False):
        """Advance the building with per-car actions (used by non-dispatch policies too)."""
        _, _, terminated, truncated, info = super().step(actions)
        moves = int(np.sum(np.asarray(actions) != STOP))
        overdue = sum(max(0, self.current_step - t - LONG_WAIT) for q in self.hall_queue for t in q)
        reward = (
            -0.1 * (info["waiting_hall"] + info["waiting_car"])  # = total journey time (Little's law)
            - 0.01 * overdue                                     # discourage leaving anyone behind
            - 0.01 * moves                                       # energy
        )
        obs = self.dispatch_obs() if dispatch else self._get_observation()
        return obs, float(reward), terminated, truncated, info

    # --------------------------------------------------------------- controller
    def slot_floor(self, slot):
        return slot % self.num_floors

    def low_level_actions(self, assignment):
        """SCAN controller: drive each car to its assigned hall calls and car calls."""
        assignment = np.asarray(assignment)
        active = self.hall_calls > 0
        actions = np.full(self.num_elevators, STOP, dtype=int)

        for i in range(self.num_elevators):
            pos = int(self.elevator_positions[i])
            has_room = self.car_calls[i].sum() < CAPACITY
            hall_floors = {self.slot_floor(s) for s in np.where(active & (assignment == i))[0]}

            if has_room and pos in hall_floors:
                continue  # STOP: open doors and load

            targets = set(np.where(self.car_calls[i] > 0)[0].tolist())
            if has_room:
                targets |= hall_floors
            targets.discard(pos)
            if not targets:
                continue  # idle

            above = [t for t in targets if t > pos]
            below = [t for t in targets if t < pos]
            direction = self.elevator_directions[i]
            if direction > 0 and above:
                actions[i] = UP
            elif direction < 0 and below:
                actions[i] = DOWN
            else:  # stopped, or nothing left ahead: head for the nearest target
                nearest = min(targets, key=lambda t: (abs(t - pos), t))
                actions[i] = UP if nearest > pos else DOWN
        return actions

    def eta(self, car, floor):
        """Rough number of steps until `car` could reach `floor` under SCAN."""
        pos = int(self.elevator_positions[car])
        direction = self.elevator_directions[car]
        dests = np.where(self.car_calls[car] > 0)[0]
        if direction == 0 or len(dests) == 0 or (direction > 0) == (floor >= pos):
            steps = abs(floor - pos)
        else:  # call is behind: finish the current sweep, then come back
            turn = max(dests.max(), pos) if direction > 0 else min(dests.min(), pos)
            steps = abs(turn - pos) + abs(turn - floor)
        if self.car_calls[car].sum() >= CAPACITY:
            steps += self.num_floors  # full car cannot pick up soon
        return steps

    # -------------------------------------------------------------- observation
    def dispatch_obs(self):
        n, num_floors = self.num_elevators, self.num_floors
        load = self.car_calls.sum(axis=1)
        oldest = np.zeros(self.num_slots)
        eta = np.zeros((self.num_slots, n))
        for s in range(self.num_slots):
            if self.hall_queue[s]:
                oldest[s] = self.current_step - self.hall_queue[s][0]
                floor = self.slot_floor(s)
                eta[s] = [self.eta(i, floor) for i in range(n)]
        return np.concatenate((
            self.elevator_positions / (num_floors - 1),
            self.elevator_directions,
            load / CAPACITY,
            np.minimum(self.car_calls.flatten(), CAPACITY) / CAPACITY,
            np.minimum(self.hall_calls, 10) / 10,
            np.minimum(oldest, 100) / 50,
            eta.flatten() / (2 * num_floors),
        )).astype(np.float32)


def eta_greedy_assignment(env: DispatchEnv):
    """Baseline dispatcher: every hall call goes to the car with the lowest ETA."""
    assignment = np.zeros(env.num_slots, dtype=int)
    for s in np.where(env.hall_calls > 0)[0]:
        floor = env.slot_floor(s)
        assignment[s] = min(range(env.num_elevators), key=lambda i: env.eta(i, floor))
    return assignment
