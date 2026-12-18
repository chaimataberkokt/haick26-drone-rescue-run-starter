# Update your V2 clone on Windows

Use the repo you pushed before. The update ZIP contains only replacements for the 15 tracked files from V2. Run each line separately in PowerShell. Stop on any error. Your working tree and index should be clean, and origin should be your team repo.

```powershell
git status --short
git remote -v
git fetch origin
git branch -r
git branch -r --contains 903b4fe
```

Choose a base containing V2. If your last PR is still open, start from origin/feature/upgrade-policy. If V2 is already merged, use origin/dev or origin/main as appropriate. A squash merge changes the commit ID, so check the files if needed. Use the same base for the PR. Do not create a new repository.

```powershell
$base = "origin/feature/upgrade-policy"
git switch --no-track -c feature/recurrent-policy $base
git show HEAD:baseline/best_weights/config.json
```

Check that the config says 31 parameters. The next command replaces V2 files in your working tree. Use only the changes archive.

```powershell
Expand-Archive -LiteralPath "$HOME\Downloads\RescueRun-V3-Changes.zip" -DestinationPath . -Force
git status --short
git diff --stat
python package.py
python -m zipfile -l submission.zip
python evaluate_local.py --agent-file baseline/agent.py --seed-set sample --max-seeds 1
```

Expect 15 modified files. If Python needs dependencies, see BASELINE.md. Review changes before staging. The generated archive is ignored by Git.

```powershell
git add -u -- baseline package.py
git commit -m "Deploy recurrent LiDAR policy and verify four-file packaging"
git push -u origin feature/recurrent-policy

git add -u -- train.py refine.py export_policy.py bench.py
git commit -m "Train from V2 demonstrations and fine-tune with recurrent PPO"
git push

git add -u -- reports BASELINE.md GIT_STEPS.md
git commit -m "Record local evaluation results and reproduction steps"
git push

git status -sb
git log --oneline -3
git diff --stat "$base...HEAD"
```

Open the PR against the base chosen above. Competition submission is separate. Upload only the tested submission.zip, with agent.py directly at its root.
