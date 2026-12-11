# Smart Elevator: RL Group Control

A reinforcement-learning dispatcher for a bank of 6 elevators serving 10 floors, with a live web dashboard.
A PPO agent decides **which car answers each hall call**. It is trained as a *residual* policy on top of an
ETA-greedy heuristic, and it beats that heuristic on average journey time at every traffic level tested.

## Results

Average over 200 simulated episodes of 200 steps each, per traffic level. Times are in simulation steps
(1 step = the time a car takes to travel one floor). Lower is better.

| Dispatcher | Journey time, x1 traffic | Journey time, x2 | Journey time, x4 | Longest wait (x4) | Delivered (x4) |
|---|---:|---:|---:|---:|---:|
| Original PPO (steers each car up/down/stop) | 15.84 | 19.94 | 26.06 | 138.7 | 48.3% |
| Nearest-car heuristic | 6.00 | 6.28 | 6.99 | 12.2 | 96.3% |
| ETA-greedy dispatch | 5.24 | 5.81 | 6.82 | 15.1 | 96.3% |
| PPO dispatch (learns assignments from scratch) | 5.69 | 6.12 | 7.11 | 16.3 | 96.4% |
| **PPO residual over ETA-greedy** | **5.11** | **5.63** | **6.49** | 13.8 | **96.6%** |

*Journey time* runs from pressing the hall button to arriving at the destination floor.
The x1 traffic level averages 0.2 new passengers per step, which is the original training load.

- Compared with the original end-to-end PPO agent, average journey time is **68% lower** at the training load,
  and the share of passengers delivered under 4x traffic rises from 48% to 97%.
- Compared with ETA-greedy, the residual agent is **2.5% / 3.1% / 4.8% faster** at x1 / x2 / x4. The gain comes
  mostly from shorter ride times. On 300 unseen seeds, a paired bootstrap gives a 95% CI for the difference of
  [-0.19, -0.05] steps at x1 and [-0.39, -0.21] steps at x4. The cost is about 1–9% more car movement than ETA-greedy.

To reproduce the table: `cd backend && python model/evaluate.py --episodes 200 --loads 1 2 4`

### Limitations

- The simulator is simplified: there is no door dwell time, and passengers can get off while a car passes their
  floor. The cost of a stop is close to zero, which narrows the gap any dispatcher can open over ETA-greedy.
- ETA-greedy is a simple baseline. Commercial group-control systems use richer cost functions, can reassign
  calls already given to a car, and detect traffic patterns such as the morning up-peak.

## How it works

### 1. Measuring wait time per passenger

The environment ([`enviroment_final.py`](backend/model/enviroment_final.py)) tracks every passenger from
arrival, to boarding, to drop-off. From this it reports hall wait, ride time, journey time and the longest
wait. The original metric only divided the total count of people waiting by the number delivered.

### 2. Splitting the decision from the driving

In the original design, PPO steered all six cars every step, choosing from 3^6 = 729 joint actions. It never
learned to go and fetch waiting passengers, and it kept cars moving 80% of the time.

[`dispatch_env.py`](backend/model/dispatch_env.py) splits the problem the way real group-control systems do:

- **Dispatcher (learned):** for each of the 20 hall calls (10 floors × up/down), choose which car serves it.
- **Car controller (fixed):** a SCAN controller drives each car to its assigned calls and its passengers'
  destinations. A car keeps its direction while there are targets ahead, then reverses.

The reward is the number of people in the system at each step (summed, this equals total journey time, by
Little's law), plus a penalty for any wait over 10 steps and a small penalty per car movement. Training draws
a random traffic level from x1 to x4 for each episode.

### 3. Residual policy over ETA-greedy

ETA-greedy sends each call to the car with the lowest estimated time of arrival. The estimate accounts for the
car's direction and the floors it must visit first. The residual agent instead picks, for each call, the
**1st, 2nd or 3rd** car by ETA. Rank 1 everywhere reproduces ETA-greedy exactly, and the policy is initialised
to choose rank 1 with 90% probability. Training therefore starts at heuristic level and only has to learn
*when* the closest car is the wrong choice, for example when that car is busy or when sending it would leave
part of the building uncovered.

## Architecture

```
Frontend (Next.js)  ── WebSocket /ws/step ──>  Backend (FastAPI)
  dashboard, wait metrics                        building simulation + dispatcher (PPO / baselines)
```

## Running it

Requirements: Python 3.10, Node.js 18+.

```bash
# backend
cd backend
pip install -r requirements.txt
python server.py                       # ws://localhost:8000/ws/step

# frontend (second terminal)
cd frontend
npm install
echo "NEXT_PUBLIC_BACKEND_WEBSOCKET=ws://127.0.0.1:8000" > .env.local
npm run dev                            # http://localhost:3000
```

Server options (environment variables):

| Variable | Default | Values |
|---|---|---|
| `ELEVATOR_POLICY` | `residual` | `residual`, `dispatch`, `original`, `eta-greedy`, `nearest-car` |
| `STEP_DELAY` | `1.0` | seconds between simulation steps |

Docker: `docker build -f backend/dockerfile -t smart-elevator backend && docker run -p 8080:8080 smart-elevator`

### Training and evaluation

```bash
cd backend
python model/train_dispatch.py --residual --steps 2000000   # -> model/ppo_residual.zip (~35 min on CPU)
python model/train_dispatch.py --steps 2000000              # -> model/ppo_dispatch.zip
python model/evaluate.py --episodes 200 --loads 1 2 4       # benchmark table
python -m pytest tests                                      # unit tests
```

## Project structure

```
backend/
├── server.py                  FastAPI WebSocket server
├── model/
│   ├── enviroment_final.py    building simulation (Gymnasium) + per-passenger metrics
│   ├── dispatch_env.py        dispatch / residual environments, SCAN controller, ETA-greedy
│   ├── baselines.py           nearest-car and random policies
│   ├── train_dispatch.py      PPO training for the dispatch agents
│   ├── evaluate.py            benchmark of all policies
│   ├── train_model.py         original per-car PPO training
│   ├── ppo_residual.zip       trained residual agent (default)
│   ├── ppo_dispatch.zip       trained dispatch agent
│   └── ppo_smart_elevator_final.zip, vec_normalize_final.pkl   original agent
└── tests/                     pytest suite
frontend/src/
├── components/ElevatorSystem.tsx   dashboard and metrics
├── components/ElevatorShaft.tsx    one elevator shaft
└── hook/useElevatorWebsocket.ts    WebSocket client
```

## Tech stack

Python, Gymnasium, Stable-Baselines3 (PPO), PyTorch, FastAPI, WebSocket, Next.js, React, TypeScript,
Tailwind CSS, Docker.

Started as the final project for 618487 Artificial Intelligence for Engineers.
