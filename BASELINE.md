# Rescue Run | recurrent policy

The current policy uses the original folder structure. The organizer template remains at the root. Run the trained agent via baseline/agent.py. The competition archive is submission.zip.

## Run locally

In PowerShell from this folder, use Python 3.11 and a virtual environment. Skip environment creation if you already have one.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.2.6 gymnasium==1.4.0 PyYAML==6.0.2
.\.venv\Scripts\python.exe package.py
.\.venv\Scripts\python.exe -m zipfile -l submission.zip
.\.venv\Scripts\python.exe evaluate_local.py --agent-file baseline/agent.py --seed-set val
.\.venv\Scripts\python.exe evaluate_local.py --agent-file baseline/agent.py --seed-set sample
```

The ZIP has agent.py and helpers.py at its root plus best_weights/model.bin and best_weights/config.json. Upload that file directly to the private dataset. Check the actual dataset version and any organizer rejection message. The earlier root-path rejection was never diagnosed. Local checks cannot certify remote acceptance.

## Method

The 32 LiDAR readings feed a circular one-dimensional convolution with four channels. A 16-unit GRU combines the encoded scan with telemetry and the previous command. It outputs adjustments to task scores and flight commands inside one neural actor. The original 31 coefficients initialize trainable linear skip connections. The teacher only runs during demonstration collection. There is no fallback controller. Engineered inputs still require organizer review under the learned-only rule.

The first stage collects demonstrations on 25 training maps and minimizes task classification and flight command errors. The second stage samples tasks and commands in the original Gymnasium environment and applies clipped PPO with a learned value estimate. Each update uses 15 complete episodes and four passes over the batch. The policy stores recurrent state per mission and resets it before a new map. The submission runs NumPy on CPU without loading PyTorch or the critic.

## Reproduce training

Training is optional. Use a clean runs directory to avoid mixing data from different experiments. The supplied model remains untouched. The tested setup was Python 3.12, CPU PyTorch 2.8.0, NumPy 2.3.5 and Gymnasium 1.4.0. Different software versions or hardware can change training results.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe train.py --workers 4
.\.venv\Scripts\python.exe refine.py --rounds 2 --workers 4
```

Use package.py --weights runs/ppo1 --output candidate.zip to build another archive. Substitute runs/ppo2 for the second checkpoint. For parallel evaluation use python bench.py --workers 4 --split val. The output defaults to runs/val.csv.

## Interpretation

reports/original.csv holds V2 validation. reports/val.csv and reports/sample.csv hold the selected V3 run. reports/refinement.txt compares checkpoints. These public maps have been used to compare policies so scores can be optimistic. Feasibility counts mandatory service without hard failure. It does not require every optional delivery. The policy learns from a teacher that usually climbs at maximum speed. Learning truly efficient altitude control remains an open question.

The supplied checkpoint is runs/ppo2. Use python package.py --weights runs/ppo2 --output candidate.zip after retraining to package the equivalent round.
