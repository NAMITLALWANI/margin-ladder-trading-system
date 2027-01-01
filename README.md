# Risk-Managed Margin-Ladder Trading System

A reinforcement learning research project that trains a PPO agent to manage leveraged crypto positions with a **margin ladder**: adding margin in rungs as a trade moves against you, inside hard safety limits the model can never override.

The goal is **not** to predict short-term price direction. It is to learn disciplined rules for *when* and *how much* margin to add, based on patterns across many historical coins and crashes.

## How it works

| Part | What it does | Code |
| --- | --- | --- |
| Data pipeline | Downloads 1-minute candles for 12 crypto markets from Binance | `scripts/fetch_historical_data.py` |
| Exchange simulator | Isolated-margin positions with per-rung fees, tiered maintenance-margin liquidation and intra-candle wick checks, for longs and shorts | `src/engine/simulator.py` |
| RL environment | Gymnasium env; the action picks trade action × buffer level × stake size × direction | `src/strategy/rl_env.py` |
| Safety rules | Hard caps the agent cannot override: per-attempt margin cap, fast-crash exit, daily loss limit | `src/strategy/rules.py` |
| Training | PPO (Stable-Baselines3), 20M timesteps | `scripts/train_model.py` |
| Out-of-sample evaluation | Runs the frozen model on unseen and crash periods | `scripts/evaluate_oos.py` |

## Results

### In training (20M timesteps)

Across ~459k simulated trades in the training environment, the final checkpoint reached a **96.5% win rate** with **+19.6% mean net return per trade** on deployed margin, and survived every synthetic crash scenario. Full details: [docs/PPO7_20M_Benchmark_Report.md](docs/PPO7_20M_Benchmark_Report.md).

### Out of sample (the honest test)

On data the model never saw, performance dropped sharply:

| Window | Trades | Win rate | Median return | Liquidations |
| --- | ---: | ---: | ---: | ---: |
| Holdout, Jan–Jul 2026 | 2,093 | 15.6% | −2.1% | 6 |
| Terra/LUNA collapse, May 2022 | 2,240 | 16.2% | −3.5% | 179 |
| FTX insolvency, Nov 2022 | 2,244 | 17.8% | −3.1% | 95 |
| Bull run, Oct–Nov 2021 | 2,217 | 7.2% | −5.3% | 14 |

Source: [`logs/oos_evaluation/oos_results.json`](logs/oos_evaluation/oos_results.json).

**Takeaway:** the agent overfit its training environment. The gap between in-sample and out-of-sample results is the main finding so far, and the next iterations focus on closing it (walk-forward validation, regime-aware features, stricter reward design). The training history and the reward-exploitation bugs found along the way are documented in [`docs/training_history/`](docs/training_history/).

## Setup

```bash
pip install -r requirements.txt

# Fetch historical 1-minute data
python scripts/fetch_historical_data.py

# Train, then evaluate out of sample
python scripts/train_model.py
python scripts/evaluate_oos.py

# Explore drawdowns and the trained model
jupyter notebook notebooks/01_drawdown_analysis.ipynb

# Tests for the simulator and environment
pytest tests/
```

## Disclaimer

This is a research and learning project, not trading advice. Leveraged trading can lose more than the money you put in.
