# Upgrade the pure RL branch

Use a clean clone where the previous PureRL project was committed. If you only have V2 or V3, use the full project in a separate directory for local testing or the migration archive for those branches. Do not apply a partial update on top of a rejected policy. The original simulator files stay unchanged.

Run these lines in Windows PowerShell. Stop on errors. First verify that the current branch contains the pure RL solution, with the two policy networks in baseline/helpers.py and no teacher. You can use a local committed pure RL branch even before a pull request.

```powershell
git status --short
git branch --show-current
git remote -v
git switch -c feature/rl-feasibility
Expand-Archive -LiteralPath "$HOME\Downloads\RescueRun-RL-Changes.zip" -DestinationPath . -Force
git status --short
git diff --stat
python package.py
python -m zipfile -l submission.zip
python evaluate_local.py --agent-file baseline/agent.py --seed-set val
```

If you are starting from V2 or V3 with all 15 previous paths tracked, substitute RescueRun-RL-Migration.zip for RescueRun-RL-Changes.zip above. Use an activated environment as described in BASELINE.md.

```powershell
git add -u -- baseline package.py
git commit -m "Update neural policy weights for rescue missions"
git push -u origin feature/rl-feasibility
git add -u -- train.py export_policy.py refine.py bench.py
git commit -m "Train PPO in obstacle groups and learn dispatch during travel"
git push
git add -u -- reports BASELINE.md GIT_STEPS.md
git commit -m "Record local feasibility and reproducible training settings"
git push
git status -sb
git log --oneline -3
```

The private competition upload is the four-file submission.zip only. Review eligibility with the organizer. No training code is executed during evaluation.
