# Rescue Run | policy gradients from random initialization

This replaces the rejected structured controller. No old parameters, demonstrations, imitation, teacher actions, fallback controllers, scripted targets or scripted steering are used. The organizer decides eligibility. This project discloses both simplified pretraining environments so the author can review them.

## How to audit the submission

The four archive entries are agent.py, helpers.py, best_weights/model.bin and best_weights/config.json. The working source is in baseline/. The official root agent.py remains the starter template and is excluded by package.py. The binary is a NumPy archive of twelve ordinary float arrays, six per actor. Each actor is a three-layer MLP with 48 and 32 tanh hidden units. There are 5,908 trainable inference parameters. The critic is discarded.

1. helpers.py assigns each of the six official task rows and an empty HOLD token to the same neural scoring function. The pending mask matches the legal-action restriction of the V2 adapter. At evaluation, argmax selects the categorical mode. No hand-weighted task scores exist.
2. The flight actor receives the 32 raw normalized LiDAR values centered at one, normalized forward and vertical velocity and altitude, the selected row's first four entries, and the three previous commands. All three outputs are the tanh of the last dense layer. Input slicing is fixed. There is no distance threshold, steering equation, obstacle response rule or safety override.
3. agent.py loads the arrays locally using NumPy, then delegates conversion to the organizer's TrainingV2ActionAdapter. No training code runs during evaluation.

## How training works

- train.py runs PPO from random initialization on a vectorized single-goal flight environment. It simulates bounded acceleration, turning and vertical motion with three randomized cylinders of varying heights and radii. Reward measures distance progress, time, arrival, speed-related energy use, obstacle clearance and collisions. This training proxy is simpler than the official physics.
- export_policy.py initializes a second network independently. REINFORCE optimizes sampled categorical choices in randomized six-stop tours. In the second half of training, the policy can select a different target before reaching the end of a leg. The training environment approximates travel time and rewards early service and mandatory coverage. Simulated travel is a state transition, never an action label.
- refine.py uses joint PPO for both networks on the unchanged DroneRescueTrainingV2Env with the starter reward. It samples the target and continuous commands, stores pre-clipping Gaussian draws, and optimizes joint log probabilities with a learned value baseline. Recovery is disabled. Only train seeds are used for gradients. Both public splits informed comparison of finalists, so these estimates may be optimistic.
- bench.py calls the original local evaluator. reports/val.csv and reports/sample.csv contain the selected model's local scores. reports/original.csv is the previous pure RL validation run. No earlier rejected model score is presented as an eligible result.

## Local commands

Use Python 3.11 from the project root. The shipped model needs no retraining. For a clean install on Windows use the following commands.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.2.6 gymnasium==1.4.0 PyYAML==6.0.2
.\.venv\Scripts\python.exe package.py
.\.venv\Scripts\python.exe -m zipfile -l submission.zip
.\.venv\Scripts\python.exe evaluate_local.py --agent-file baseline/agent.py --seed-set val
.\.venv\Scripts\python.exe evaluate_local.py --agent-file baseline/agent.py --seed-set sample
```

## Retrain from scratch

Training requires CPU PyTorch. The actual run used Python 3.12, NumPy 2.3.5, Gymnasium 1.4.0 and PyTorch 2.8.0+cpu. Numerical differences may change results. Run from a clean working copy. Generated checkpoints only go to runs/.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe train.py --rounds 180 --batch 256
.\.venv\Scripts\python.exe export_policy.py
.\.venv\Scripts\python.exe refine.py --flight runs/flight180.pt --rounds 5 --workers 4
.\.venv\Scripts\python.exe package.py --weights runs/policy5 --output candidate.zip
```

The selected run used 2,949,120 flight proxy steps, 900 batches of 384 randomized routing tours and 75 official training episodes. We selected the joint PPO model by total feasible missions on the public validation and sample splits, breaking ties by pooled mean J. Only train seeds were used for gradient updates. Neither proxy is packaged at inference. The original actor architecture and inference source are unchanged from the previous pure RL version. No V2/V3 weights or teachers are involved. Confirm the organizers permit auxiliary training environments.

See reports/refinement.txt for the comparisons, training seeds and progress. Private leaderboard scores are unknown.
