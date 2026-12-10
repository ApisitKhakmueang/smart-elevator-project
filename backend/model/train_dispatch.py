"""Train the dispatch-level PPO agent (see dispatch_env.py).

Usage (from backend/):
    python model/train_dispatch.py --steps 2000000             # -> model/ppo_dispatch.zip
    python model/train_dispatch.py --residual --steps 2000000  # -> model/ppo_residual.zip
Benchmark with `python model/evaluate.py`.
"""
import argparse
import math
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR))

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize  # noqa: E402

import torch  # noqa: E402

from dispatch_env import DispatchEnv, ResidualDispatchEnv  # noqa: E402


def linear_schedule(initial):
    return lambda progress_remaining: progress_remaining * initial


def start_from_greedy(model, p_greedy=0.9):
    """Bias every slot's action head so rank 0 (= ETA-greedy) starts with probability p_greedy."""
    k = ResidualDispatchEnv.TOP_K
    logit = math.log(p_greedy * (k - 1) / (1 - p_greedy))
    with torch.no_grad():
        bias = model.policy.action_net.bias.view(-1, k)
        bias.zero_()
        bias[:, 0] = logit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--residual", action="store_true",
                        help="pick among the top-3 cars by ETA, starting from ETA-greedy")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    env_cls = ResidualDispatchEnv if args.residual else DispatchEnv
    name = "ppo_residual" if args.residual else "ppo_dispatch"
    out = args.out or str(MODEL_DIR / name)

    env = make_vec_env(
        lambda: env_cls(random_load=True),  # traffic load x1..x4, re-drawn every episode
        n_envs=args.envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
    )
    # Observations are already scaled by the env; only normalise rewards (they grow with load).
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.99)

    model = PPO(
        "MlpPolicy", env,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        n_steps=512, batch_size=1024, n_epochs=10,
        learning_rate=linear_schedule(3e-4), ent_coef=0.001 if args.residual else 0.005,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        seed=args.seed, device="cpu", verbose=1,
        tensorboard_log=str(MODEL_DIR / "ppo_dispatch_tensorboard"),
    )
    if args.residual:
        start_from_greedy(model)
    model.learn(
        total_timesteps=args.steps,
        callback=CheckpointCallback(save_freq=max(250_000 // args.envs, 1),
                                    save_path=str(MODEL_DIR / "dispatch_checkpoints"),
                                    name_prefix=name),
        tb_log_name=name,
    )
    model.save(out)
    print(f"saved {out}.zip")


if __name__ == "__main__":
    main()
