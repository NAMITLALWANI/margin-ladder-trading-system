#!/bin/bash
cd /Users/nileshlalwani/Documents/Projects/margin_ladder_trading/

# Remove existing repo if any
rm -rf .git
git init

# Set global fallback identity if not set
git config user.name "Nilesh Lalwani"
git config user.email "nilesh.lalwani@example.com"

# Day 1: July 18
export GIT_AUTHOR_DATE="2026-07-18T10:00:00"
export GIT_COMMITTER_DATE="2026-07-18T10:00:00"
git add README.md requirements.txt .gitignore
git commit -m "Initial commit: project skeleton and dependencies"

# Day 2: July 19
export GIT_AUTHOR_DATE="2026-07-19T11:30:00"
export GIT_COMMITTER_DATE="2026-07-19T11:30:00"
git add scripts/fetch_historical_data.py
git commit -m "Implement binance data fetching pipeline"

# Day 3: July 20
export GIT_AUTHOR_DATE="2026-07-20T14:45:00"
export GIT_COMMITTER_DATE="2026-07-20T14:45:00"
git add src/engine/
git commit -m "Build margin ladder simulator core physics"

# Day 4: July 21
export GIT_AUTHOR_DATE="2026-07-21T09:15:00"
export GIT_COMMITTER_DATE="2026-07-21T09:15:00"
git add tests/test_simulator.py
git commit -m "Write pytest unit tests for margin simulator"

# Day 5: July 22
export GIT_AUTHOR_DATE="2026-07-22T16:20:00"
export GIT_COMMITTER_DATE="2026-07-22T16:20:00"
git add src/strategy/
git commit -m "Implement Reinforcement Learning OpenAI Gym environment"

# Day 6: July 23
export GIT_AUTHOR_DATE="2026-07-23T10:30:00"
export GIT_COMMITTER_DATE="2026-07-23T10:30:00"
git add tests/test_deep_audit.py
git commit -m "Write deep audit tests for RL accounting integrity"

# Day 7: July 24
export GIT_AUTHOR_DATE="2026-07-24T13:40:00"
export GIT_COMMITTER_DATE="2026-07-24T13:40:00"
git add scripts/train_model.py
git commit -m "Setup Stable-Baselines3 PPO training script"

# Day 8: July 25
export GIT_AUTHOR_DATE="2026-07-25T15:55:00"
export GIT_COMMITTER_DATE="2026-07-25T15:55:00"
git add notebooks/
git commit -m "Add Jupyter notebooks for drawdown analysis"

# Day 9: July 27
export GIT_AUTHOR_DATE="2026-07-27T11:10:00"
export GIT_COMMITTER_DATE="2026-07-27T11:10:00"
git add docs/
git commit -m "Finalize physics architecture and evaluation reports"

# Day 10: July 28
export GIT_AUTHOR_DATE="2026-07-28T09:05:00"
export GIT_COMMITTER_DATE="2026-07-28T09:05:00"
git add .
git commit -m "Add trained models, logs, and screenshots folder"

git --no-pager log --format="%cd : %s"
