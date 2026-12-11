"""WebSocket server that streams a live elevator simulation to the frontend.

Environment variables:
    ELEVATOR_POLICY  residual (default) | dispatch | original | eta-greedy | nearest-car
    STEP_DELAY       seconds between simulation steps (default 1.0)
"""
import asyncio
import os
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

MODEL_DIR = Path(__file__).resolve().parent / "model"
sys.path.insert(0, str(MODEL_DIR))

from baselines import nearest_car_policy  # noqa: E402
from dispatch_env import DispatchEnv, eta_greedy_assignment  # noqa: E402
from evaluate import Baseline, PPODispatchPolicy, PPOPolicy, PPOResidualPolicy  # noqa: E402

POLICIES = {
    "residual": ("PPO residual over ETA-greedy", PPOResidualPolicy),
    "dispatch": ("PPO dispatch", PPODispatchPolicy),
    "original": ("PPO per-car (original)", PPOPolicy),
    "eta-greedy": ("ETA-greedy dispatch", lambda: Baseline(eta_greedy_assignment, dispatch=True)),
    "nearest-car": ("Nearest-car heuristic", lambda: Baseline(nearest_car_policy, dispatch=False)),
}
POLICY_KEY = os.getenv("ELEVATOR_POLICY", "residual")
STEP_DELAY = float(os.getenv("STEP_DELAY", "1.0"))
POLICY_NAME, make_policy = POLICIES[POLICY_KEY]
policy = make_policy()  # load the model once; each connection gets its own simulation

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"])


LOADS = (1, 2, 4)  # traffic multipliers the frontend can pick; x1 = 0.2 arrivals/step


def parse_load(value):
    """Turn the ?load= query value into a supported multiplier (x1 if missing or invalid)."""
    try:
        load = int(value)
    except (TypeError, ValueError):
        return 1
    return load if load in LOADS else 1


def new_simulation(load=1):
    # every policy runs on the same building simulation (DispatchEnv subclasses SmartElevatorEnv)
    env = getattr(policy, "env_cls", DispatchEnv)(arrival_batches=load)
    env.reset()
    return env


def snapshot(env, step, total_score, action, reward, info, done):
    return {
        "step": step,
        "policy": POLICY_NAME,
        "load": int(env.arrival_batches),
        "total_score": float(total_score),
        "elevators": env.elevator_positions.tolist(),
        "directions": env.elevator_directions.tolist(),
        "hall_calls": env.hall_calls.tolist(),
        "car_calls": [c.tolist() for c in env.car_calls],
        "action": [int(a) for a in action],
        "reward": float(reward),
        "done": bool(done),
        # per-passenger metrics, in steps (1 step = 1 floor of travel)
        "metrics": {
            "avg_hall_wait": float(info["avg_hall_wait"]),
            "avg_ride_time": float(info["avg_ride_time"]),
            "avg_journey_time": float(info["avg_journey_time"]),
            "max_hall_wait": int(info["max_hall_wait"]),
            "total_arrivals": int(info["total_arrivals"]),
            "total_delivered": int(info["total_delivered"]),
            "waiting_hall": int(info["waiting_hall"]),
            "waiting_car": int(info["waiting_car"]),
            "energy": int(info["total_energy"]),
        },
    }


@app.websocket("/ws/step")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    load = parse_load(websocket.query_params.get("load"))
    print(f"Client connected, policy = {POLICY_NAME}, load = x{load}")
    env = new_simulation(load)
    total_score, step = 0.0, 0

    try:
        while True:
            action = policy(env)
            advance = env.step if policy.dispatch else env.step_low_level
            _, reward, _, truncated, info = advance(action)
            total_score += reward
            await websocket.send_json(snapshot(env, step, total_score, action, reward, info, truncated))

            if truncated:
                print(f"Episode done: delivered {info['total_delivered']}/{info['total_arrivals']}, "
                      f"avg journey {info['avg_journey_time']:.2f} steps")
                env = new_simulation(load)
                total_score, step = 0.0, 0
            else:
                step += 1
            await asyncio.sleep(STEP_DELAY)
    except WebSocketDisconnect:
        print("Client disconnected")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
