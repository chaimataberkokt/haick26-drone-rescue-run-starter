# Update an existing V1 team clone

Run from the existing repository root in PowerShell. Download RescueRun-Changes.zip to Downloads. Start with a clean working tree and confirm that origin/dev contains V1. If your team uses main after merging V1, replace origin/dev with origin/main. Stop on errors.

```powershell
git status --short
git remote -v
git fetch origin
git branch -r
git switch --no-track -c feature/upgrade-policy origin/dev
Test-Path .\baseline\best_weights\model.bin
```

Continue only if True. This overwrites the 15 V1 files in the update. The original versions remain in the base commit.

```powershell
Expand-Archive -LiteralPath "$HOME\Downloads\RescueRun-Changes.zip" -DestinationPath . -Force
git status --short
git diff --stat
python package.py
python evaluate_local.py --agent-file baseline/agent.py --seed-set sample --max-seeds 1
```

Use your configured Python environment. Expect only M entries. If there are other changes, check them before staging. The ZIP is generated locally and ignored by Git.

```powershell
git add -u -- baseline package.py
git commit -m "Update the learned policy, weights and packaging"
git push -u origin feature/upgrade-policy
git add -u -- train.py refine.py export_policy.py bench.py
git commit -m "Use paired random search and refine steering on hard maps"
git push
git add -u -- reports BASELINE.md GIT_STEPS.md
git commit -m "Update validation results and reproduction instructions"
git push
git status -sb
git log --oneline -3
```

Open a pull request to the branch used as your base. No new repository or version-specific folders are needed.
