"""Train the dispatch-level PPO agent (see dispatch_env.py).

Usage (from backend/):
    python model/train_dispatch.py --steps 2000000
Produces model/ppo_dispatch.zip; benchmark it with `python model/evaluate.py`.
"""
import argparse
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_DIR))

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize  # noqa: E402

from dispatch_env import DispatchEnv  # noqa: E402


def linear_schedule(initial):
    return lambda progress_remaining: progress_remaining * initial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(MODEL_DIR / "ppo_dispatch"))
    args = parser.parse_args()

    env = make_vec_env(
        lambda: DispatchEnv(random_load=True),  # traffic load x1..x4, re-drawn every episode
        n_envs=args.envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
    )
    # Observations are already scaled by the env; only normalise rewards (they grow with load).
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.99)

    model = PPO(
        "MlpPolicy", env,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        n_steps=512, batch_size=1024, n_epochs=10,
        learning_rate=linear_schedule(3e-4), ent_coef=0.005,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        seed=args.seed, device="cpu", verbose=1,
        tensorboard_log=str(MODEL_DIR / "ppo_dispatch_tensorboard"),
    )
    model.learn(
        total_timesteps=args.steps,
        callback=CheckpointCallback(save_freq=max(250_000 // args.envs, 1),
                                    save_path=str(MODEL_DIR / "dispatch_checkpoints"),
                                    name_prefix="ppo_dispatch"),
        tb_log_name="dispatch",
    )
    model.save(args.out)
    print(f"saved {args.out}.zip")


if __name__ == "__main__":
    main()
