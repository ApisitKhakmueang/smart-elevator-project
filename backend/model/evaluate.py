"""Benchmark the trained PPO agent against non-learning baselines.

All policies run on the same seeds and the same traffic loads. Metrics are
measured per passenger (see SmartElevatorEnv.passenger_metrics), in simulation
steps, where one step = one floor of travel.

Usage (from backend/):
    python model/evaluate.py                      # default: 100 episodes, loads 1x and 4x
    python model/evaluate.py --episodes 300 --loads 1 2 4
"""
import argparse
import sys
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR))

from baselines import POLICIES  # noqa: E402
from dispatch_env import DispatchEnv, ResidualDispatchEnv, eta_greedy_assignment  # noqa: E402

PPO_PATH = MODEL_DIR / "ppo_smart_elevator_final"
VECNORM_PATH = MODEL_DIR / "vec_normalize_final.pkl"
DISPATCH_PATH = MODEL_DIR / "ppo_dispatch.zip"
RESIDUAL_PATH = MODEL_DIR / "ppo_residual.zip"


class PPOPolicy:
    """Wraps the saved PPO model + observation normalisation for one raw env."""

    def __init__(self):
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import VecNormalize

        self.model = PPO.load(PPO_PATH, device="cpu")
        # Only the normalisation statistics are needed, not a live vec env.
        with open(VECNORM_PATH, "rb") as f:
            import pickle
            self.vecnorm: VecNormalize = pickle.load(f)
        self.vecnorm.training = False

    dispatch = False  # outputs per-car up/stop/down

    def __call__(self, env):
        obs = self.vecnorm.normalize_obs(env._get_observation()[None, :])
        action, _ = self.model.predict(obs, deterministic=True)
        return action[0]


class PPODispatchPolicy:
    """PPO agent that assigns hall calls to cars (see dispatch_env.py)."""
    dispatch = True
    env_cls = DispatchEnv

    def __init__(self, path=DISPATCH_PATH):
        from stable_baselines3 import PPO
        self.model = PPO.load(path, device="cpu")

    def __call__(self, env):
        action, _ = self.model.predict(env.dispatch_obs(), deterministic=True)
        return action


class PPOResidualPolicy(PPODispatchPolicy):
    """PPO agent choosing among the top-3 cars by ETA (see ResidualDispatchEnv)."""
    env_cls = ResidualDispatchEnv

    def __init__(self, path=RESIDUAL_PATH):
        super().__init__(path)


class Baseline:
    def __init__(self, fn, dispatch):
        self.fn, self.dispatch = fn, dispatch

    def __call__(self, env):
        return self.fn(env)


def run_episode(policy, seed, load):
    np.random.seed(seed)
    env_cls = getattr(policy, "env_cls", DispatchEnv)
    env = env_cls(arrival_batches=load)  # all share the SmartElevatorEnv simulation
    env.reset(seed=seed)
    step = env.step if policy.dispatch else env.step_low_level
    info = {}
    truncated = False
    while not truncated:
        _, _, _, truncated, info = step(policy(env))
    return info


def evaluate(policy, seeds, load):
    infos = [run_episode(policy, s, load) for s in seeds]
    total = lambda k: sum(i[k] for i in infos)  # noqa: E731
    boarded, delivered = max(total("total_boarded"), 1), max(total("total_delivered"), 1)
    return {
        # pooled over every passenger in every episode
        "hall_wait": total("sum_hall_wait") / boarded,
        "ride": total("sum_ride_time") / delivered,
        "journey": total("sum_journey_time") / delivered,
        "max_wait": np.mean([i["max_hall_wait"] for i in infos]),
        "served_pct": 100 * total("total_delivered") / max(total("total_arrivals"), 1),
        "left_over": np.mean([i["unserviced_people"] for i in infos]),
        "energy": np.mean([i["total_energy"] for i in infos]),
    }


COLUMNS = [
    ("hall_wait", "Avg hall wait", "{:.2f}"),
    ("ride", "Avg ride", "{:.2f}"),
    ("journey", "Avg journey", "{:.2f}"),
    ("max_wait", "Max wait/ep", "{:.1f}"),
    ("served_pct", "Delivered %", "{:.1f}"),
    ("left_over", "Left over", "{:.1f}"),
    ("energy", "Energy", "{:.0f}"),
]


def markdown_table(results):
    header = "| Policy | " + " | ".join(c[1] for c in COLUMNS) + " |"
    sep = "|---|" + "---:|" * len(COLUMNS)
    rows = [
        f"| {name} | " + " | ".join(fmt.format(m[key]) for key, _, fmt in COLUMNS) + " |"
        for name, m in results.items()
    ]
    return "\n".join([header, sep, *rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--loads", type=int, nargs="+", default=[1, 4],
                        help="traffic multipliers; 1 = training load (0.2 arrivals/step)")
    parser.add_argument("--no-ppo", action="store_true", help="skip the PPO models")
    args = parser.parse_args()

    policies = {}
    if not args.no_ppo:
        if RESIDUAL_PATH.exists():
            policies["PPO residual (newest)"] = PPOResidualPolicy()
        if DISPATCH_PATH.exists():
            policies["PPO dispatch (new)"] = PPODispatchPolicy()
        policies["PPO per-car (original)"] = PPOPolicy()
    policies["ETA-greedy dispatch"] = Baseline(eta_greedy_assignment, dispatch=True)
    policies.update({name: Baseline(fn, dispatch=False) for name, fn in POLICIES.items()})
    seeds = range(args.episodes)

    for load in args.loads:
        print(f"\n### Load x{load} ({0.2 * load:.1f} arrivals/step, {args.episodes} episodes x 200 steps)\n")
        results = {name: evaluate(p, seeds, load) for name, p in policies.items()}
        print(markdown_table(results))
    print("\nUnits: simulation steps (1 step = 1 floor of travel). Lower is better except Delivered %.")


if __name__ == "__main__":
    main()
