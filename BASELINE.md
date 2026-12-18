# Rescue Run baseline

The current revision is V2. Git history preserves older versions. The trained policy is in baseline/. The root agent.py is the official starter template. Use the explicit agent path below.

## Windows setup
Run from the repository root with Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.2.6 gymnasium==1.4.0 PyYAML==6.0.2
.\.venv\Scripts\python.exe evaluate_local.py --agent-file baseline/agent.py --seed-set val
.\.venv\Scripts\python.exe evaluate_local.py --agent-file baseline/agent.py --seed-set sample
.\.venv\Scripts\python.exe package.py
```

The final command builds submission.zip from the 4 runtime files. Upload only that ZIP to the competition. To benchmark in parallel use python bench.py --split val --workers 4 with the same environment.

## Training
The 31 learned coefficients use task features, battery, damage, 32 LiDAR rays pooled into sectors and three smoothed sensor and steering features. The climb output remains saturated at maximum. Organizer compliance review still applies.

1. Run python train.py for five rounds of paired random search. The fixed 17 initial CEM values in train.py keep retraining independent of the current checkpoint. Each mirrored pair sees the same three maps. The entire search uses 75 distinct public training maps.
2. Run python refine.py. It calls export_policy.py to reconstruct candidates from the default training seed and logs, then tests eight variations on hard training maps. Use default seed 26 and runs/search for this pipeline.
3. Run python bench.py --folder runs/search/focus.npy --split val to compare your result.
4. Run python package.py --checkpoint runs/search/focus.npy --output candidate.zip to package a new run separately.

Training overwrites generated files in runs/search. The shipped model stays in baseline/best_weights. Training used Python 3.12 and NumPy 2.3.5. Retraining under different versions can change the result.

## Evaluation
reports/original.csv is the V1 validation reference. reports/val.csv and reports/sample.csv are V2 local results. Validation was used for selection. The selected policy achieved 30/30 feasible on validation and 23/25 on sample. Sample seeds 6003 and 6006 timed out without completing mandatory tasks. The alternative 10% blend did better on sample but worse on validation. Private scores remain unknown.
