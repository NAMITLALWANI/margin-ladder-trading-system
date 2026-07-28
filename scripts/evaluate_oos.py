#!/usr/bin/env python3
"""
Out-of-Sample Evaluation Script (v2 - Fixed & Instrumented)
============================================================
Correctly evaluates the frozen PPO_7 checkpoint on unseen data windows
by running COMPLETE episodes (no manual step hacking).

Each episode:
  1. Starts from a candle within the target holdout window
  2. Runs to natural termination (trade close / force-close / liquidation)
  3. Records all trade metrics

Progress is printed live via tqdm so you can track it in VS Code terminal.

Usage (run in VS Code integrated terminal):
  cd /Users/nileshlalwani/.gemini/antigravity-ide/scratch/margin_ladder_trading
  source .venv/bin/activate
  python3 -u scripts/evaluate_oos.py

  -u flag disables buffering so you see output immediately.
"""

import sys, os, glob, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from src.strategy.rl_env import MarginLadderEnv

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR         = os.path.join(os.path.dirname(__file__), '..', 'data')
LOG_DIR          = os.path.join(os.path.dirname(__file__), '..', 'logs')
OUTPUT_DIR       = os.path.join(os.path.dirname(__file__), '..', 'logs', 'oos_evaluation')
INITIAL_CAPITAL  = 10000.0

# Number of episodes to run per coin per window
# 200 episodes × 12 coins × 4 windows = ~9,600 total episodes
# Each episode is ~40-60 minutes of simulated trading
EPISODES_PER_COIN = 200

# In-sample training baseline (for comparison chart)
TRAINING_STATS = {
    "win_rate":      96.51,
    "mean_return":   19.64,
    "median_return": 20.46,
}

# Test windows — using explicit date slices from within each coin's dataset
TEST_WINDOWS = {
    "holdout_2026": {
        "description": "Holdout: Jan–Jul 2026 (unseen future regime)",
        "start": "2026-01-01",
        "end":   "2026-07-20",
    },
    "luna_crash_2022": {
        "description": "Black Swan: Terra/LUNA Collapse (May 5–15, 2022)",
        "start": "2022-05-05",
        "end":   "2022-05-15",
    },
    "ftx_crash_2022": {
        "description": "Black Swan: FTX Insolvency (Nov 5–15, 2022)",
        "start": "2022-11-05",
        "end":   "2022-11-15",
    },
    "bull_run_2021": {
        "description": "Bull Market: BTC $30k→$69k (Oct 1–Nov 10, 2021)",
        "start": "2021-10-01",
        "end":   "2021-11-10",
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_coins(data_dir: str) -> dict:
    files = sorted(glob.glob(os.path.join(data_dir, '*_1m_klines.parquet')))
    coins = {}
    for f in files:
        name = os.path.basename(f).replace('_1m_klines.parquet', '')
        df = pd.read_parquet(f)
        # Ensure we have a clean datetime index
        if not isinstance(df.index, pd.DatetimeIndex):
            # Try to convert the first datetime column
            for col in df.columns:
                if 'time' in col.lower() or 'date' in col.lower():
                    df.index = pd.to_datetime(df[col], utc=True)
                    break
            else:
                df.index = pd.to_datetime(df.index, utc=True)
        else:
            df.index = df.index.tz_localize('UTC') if df.index.tzinfo is None else df.index.tz_convert('UTC')
        coins[name] = df
    return coins


def extract_window(df: pd.DataFrame, start: str, end: str, lookback: int = 1440) -> pd.DataFrame | None:
    """Slice the DataFrame to the target window, including a lookback buffer for macro features."""
    start_dt = pd.Timestamp(start, tz='UTC')
    end_dt   = pd.Timestamp(end,   tz='UTC')

    mask = (df.index >= start_dt) & (df.index <= end_dt)
    if mask.sum() < 200:  # need at least 200 candles in the window
        return None

    first_pos = df.index.get_loc(df.index[mask][0])
    last_pos  = df.index.get_loc(df.index[mask][-1])
    buf_start = max(0, first_pos - lookback)

    sliced = df.iloc[buf_start : last_pos + 1].copy().reset_index(drop=True)
    # Track where the actual evaluation window starts (after lookback buffer)
    sliced._eval_start_idx = first_pos - buf_start  # store as attribute trick
    return sliced, (first_pos - buf_start)


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def run_episodes(
    model, vec_normalize,
    window_df: pd.DataFrame,
    eval_start_idx: int,
    coin_name: str,
    n_episodes: int,
) -> list:
    """
    Run n_episodes complete episodes starting from random positions
    within the evaluation window (not the lookback buffer).
    Returns a list of trade dicts.
    """
    env = MarginLadderEnv(
        data=window_df,
        coin_names=[coin_name],
        initial_capital=INITIAL_CAPITAL,
    )

    # Override the environment's min_start so episodes only start inside our eval window
    n = len(window_df)
    env_min_start = eval_start_idx
    env_max_start = max(eval_start_idx + 1, n - 1000)  # leave room for episode length

    trades = []

    for _ in range(n_episodes):
        obs, _ = env.reset()

        # Force episode start inside the holdout window
        start_idx = np.random.randint(env_min_start, max(env_min_start + 1, env_max_start))
        env.current_step = start_idx
        env.episode_start_step = start_idx
        env.simulator.reset()

        # Re-observe from the forced start
        obs = env._observe()
        if vec_normalize is not None:
            obs_norm = vec_normalize.normalize_obs(np.array(obs, dtype=np.float32))
        else:
            obs_norm = obs

        done = False
        while not done:
            action, _ = model.predict(obs_norm, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if vec_normalize is not None:
                obs_norm = vec_normalize.normalize_obs(np.array(obs, dtype=np.float32))
            else:
                obs_norm = obs

            if "trade_close" in info:
                t = info["trade_close"]
                t["coin"] = coin_name
                trades.append(t)

    return trades


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY & PLOTTING
# ─────────────────────────────────────────────────────────────────────────────

def compute_summary(trades: list, window_name: str, description: str) -> dict:
    if not trades:
        return {"window": window_name, "description": description, "total_trades": 0}

    returns = [t["return_pct"] for t in trades]
    wins = sum(1 for r in returns if r > 0)
    liqs = sum(1 for t in trades if t.get("return_pct", 0) <= -90)

    return {
        "window":        window_name,
        "description":   description,
        "total_trades":  len(trades),
        "win_rate":      wins / len(trades) * 100,
        "mean_return":   float(np.mean(returns)),
        "median_return": float(np.median(returns)),
        "max_return":    float(max(returns)),
        "min_return":    float(min(returns)),
        "liquidations":  liqs,
    }


def plot_summary(results: list, output_dir: str):
    valid = [r for r in results if r.get("total_trades", 0) > 0]
    if not valid:
        print("No valid results to plot.", flush=True)
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor('#1a1a2e')
    for ax in axes.flat:
        ax.set_facecolor('#16213e')
        ax.tick_params(colors='white')
        for label in (ax.get_xticklabels() + ax.get_yticklabels()):
            label.set_color('white')
        for spine in ax.spines.values():
            spine.set_color('#444')

    names = [r["window"].replace("_", "\n") for r in valid]

    # Win Rate
    ax = axes[0, 0]
    wrs = [r["win_rate"] for r in valid]
    cols = ['#00d2ff' if w >= 80 else '#ffa500' if w >= 60 else '#ff4444' for w in wrs]
    bars = ax.bar(names, wrs, color=cols, edgecolor='white', linewidth=0.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel('Win Rate (%)', color='white')
    ax.set_title('Win Rate by Market Regime', color='white')
    for bar, v in zip(bars, wrs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                f'{v:.1f}%', ha='center', va='bottom', color='white', fontsize=10, fontweight='bold')

    # Mean Return
    ax = axes[0, 1]
    mrs = [r["mean_return"] for r in valid]
    cols = ['#00ff88' if m > 0 else '#ff4444' for m in mrs]
    bars = ax.bar(names, mrs, color=cols, edgecolor='white', linewidth=0.5)
    ax.set_ylabel('Mean Return per Trade (%)', color='white')
    ax.set_title('Mean Return by Market Regime', color='white')
    ax.axhline(0, color='#888', linestyle='--', linewidth=0.7)
    for bar, v in zip(bars, mrs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (0.4 if v >= 0 else -1.2),
                f'{v:+.1f}%', ha='center', va='bottom', color='white', fontsize=10, fontweight='bold')

    # Trades & Liquidations
    ax = axes[1, 0]
    trades_count = [r["total_trades"] for r in valid]
    liqs_count   = [r.get("liquidations", 0) for r in valid]
    x = np.arange(len(names))
    w = 0.35
    ax.bar(x - w/2, trades_count, w, label='Total Trades', color='#00d2ff', edgecolor='white', linewidth=0.5)
    ax.bar(x + w/2, liqs_count,   w, label='Liquidations', color='#ff4444',  edgecolor='white', linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel('Count', color='white')
    ax.set_title('Trade Count & Liquidations', color='white')
    ax.legend(facecolor='#16213e', edgecolor='#444', labelcolor='white')

    # Training vs Holdout comparison
    ax = axes[1, 1]
    holdout = next((r for r in valid if 'holdout' in r['window']), None)
    if holdout:
        metrics = ['Win Rate', 'Mean Return', 'Median Return']
        train_vals = [TRAINING_STATS['win_rate'], TRAINING_STATS['mean_return'], TRAINING_STATS['median_return']]
        oos_vals   = [holdout['win_rate'],         holdout['mean_return'],         holdout['median_return']]
        x = np.arange(len(metrics)); w = 0.30
        ax.bar(x - w/2, train_vals, w, label='In-Sample (Training)', color='#00d2ff', edgecolor='white', linewidth=0.5)
        ax.bar(x + w/2, oos_vals,   w, label='Out-of-Sample (Holdout)', color='#ffa500',  edgecolor='white', linewidth=0.5)
        ax.set_xticks(x); ax.set_xticklabels(metrics)
        ax.set_ylabel('Percentage (%)', color='white')
        ax.set_title('Training vs. Out-of-Sample', color='white')
        ax.legend(facecolor='#16213e', edgecolor='#444', labelcolor='white')
    else:
        ax.text(0.5, 0.5, 'No holdout results', ha='center', va='center',
                color='#888', fontsize=14, transform=ax.transAxes)

    fig.suptitle('Out-of-Sample Evaluation  |  PPO_7 (20M Steps)', color='white',
                 fontsize=15, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(output_dir, 'oos_evaluation_summary.png')
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  Chart saved → {path}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Load model ──────────────────────────────────────────────────────────
    ckpt_dir  = os.path.join(LOG_DIR, "checkpoints")
    ckpts     = sorted(glob.glob(os.path.join(ckpt_dir, "ppo_margin_v5_*_steps.zip")))
    checkpoint = ckpts[-1]
    print(f"[MODEL] Loading: {os.path.basename(checkpoint)}", flush=True)
    model = PPO.load(checkpoint, device="cpu")

    # ── Load VecNormalize ───────────────────────────────────────────────────
    vec_norm_path = os.path.join(ckpt_dir, "vec_normalize.pkl")
    vec_normalize = None
    if os.path.exists(vec_norm_path):
        dummy_df = pd.DataFrame({
            'close': np.linspace(50000, 51000, 5000),
            'high':  np.linspace(50010, 51010, 5000),
            'low':   np.linspace(49990, 50990, 5000),
            'volume': np.ones(5000) * 1000,
            'coin':  ['BTCUSDT'] * 5000,
        })
        dummy_env = DummyVecEnv([lambda: MarginLadderEnv(data=dummy_df, coin_names=['BTCUSDT'])])
        vec_normalize = VecNormalize.load(vec_norm_path, dummy_env)
        vec_normalize.training = False
        vec_normalize.norm_reward = False
        print("[VecNorm] Loaded (eval mode)", flush=True)

    # ── Load coin data ───────────────────────────────────────────────────────
    print("\n[DATA] Loading coins...", flush=True)
    coins = load_coins(DATA_DIR)
    print(f"  Loaded {len(coins)} coins", flush=True)

    all_results = []

    for window_name, wcfg in TEST_WINDOWS.items():
        print(f"\n{'='*70}", flush=True)
        print(f"  WINDOW: {wcfg['description']}", flush=True)
        print(f"  Dates:  {wcfg['start']}  →  {wcfg['end']}", flush=True)
        print(f"{'='*70}", flush=True)

        all_trades = []

        for coin_name, full_df in sorted(coins.items()):
            result = extract_window(full_df, wcfg["start"], wcfg["end"])
            if result is None:
                print(f"  {coin_name:12s}: SKIPPED (no data in window)", flush=True)
                continue

            window_df, eval_start_idx = result
            if len(window_df) - eval_start_idx < 200:
                print(f"  {coin_name:12s}: SKIPPED (window too short)", flush=True)
                continue

            desc = f"  {coin_name:12s} [{window_name}]"
            coin_trades = []
            with tqdm(total=EPISODES_PER_COIN, desc=desc, ncols=90,
                      bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} eps [{elapsed}<{remaining}]') as pbar:
                # Run in small batches so tqdm updates frequently
                batch = 10
                for _ in range(EPISODES_PER_COIN // batch):
                    coin_trades.extend(run_episodes(
                        model, vec_normalize,
                        window_df, eval_start_idx,
                        coin_name, n_episodes=batch
                    ))
                    pbar.update(batch)

            returns = [t["return_pct"] for t in coin_trades]
            wins    = sum(1 for r in returns if r > 0) if returns else 0
            liqs    = sum(1 for t in coin_trades if t.get("return_pct", 0) <= -90)
            wr      = wins / len(returns) * 100 if returns else 0
            mr      = np.mean(returns) if returns else 0

            print(f"  {coin_name:12s}: {len(coin_trades):>4} trades | "
                  f"Win: {wr:5.1f}% | Mean: {mr:+6.2f}% | Liqs: {liqs}", flush=True)

            all_trades.extend(coin_trades)

        summary = compute_summary(all_trades, window_name, wcfg["description"])
        all_results.append(summary)

        if summary["total_trades"] > 0:
            print(f"\n  ── WINDOW TOTAL: {summary['total_trades']} trades | "
                  f"Win: {summary['win_rate']:.1f}% | "
                  f"Mean: {summary['mean_return']:+.2f}% | "
                  f"Liqs: {summary['liquidations']}", flush=True)

    # ── Save JSON ────────────────────────────────────────────────────────────
    json_path = os.path.join(OUTPUT_DIR, "oos_results.json")
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[RESULTS] Saved → {json_path}", flush=True)

    # ── Plot ─────────────────────────────────────────────────────────────────
    plot_summary(all_results, OUTPUT_DIR)

    # ── Final Table ──────────────────────────────────────────────────────────
    print(f"\n{'='*80}", flush=True)
    print(f"  FINAL OUT-OF-SAMPLE EVALUATION SUMMARY", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"{'Window':<25} {'Trades':>7} {'Win%':>7} {'Mean%':>8} {'Median%':>9} {'Liqs':>5}", flush=True)
    print(f"{'-'*25} {'-'*7} {'-'*7} {'-'*8} {'-'*9} {'-'*5}", flush=True)
    for r in all_results:
        if r.get("total_trades", 0) > 0:
            print(f"{r['window']:<25} {r['total_trades']:>7} "
                  f"{r['win_rate']:>6.1f}% {r['mean_return']:>+7.2f}% "
                  f"{r['median_return']:>+8.2f}% {r.get('liquidations',0):>5}", flush=True)
        else:
            print(f"{r['window']:<25}   (no data)", flush=True)

    holdout = next((r for r in all_results if 'holdout' in r['window'] and r.get('total_trades',0) > 0), None)
    if holdout:
        print(f"\n  {'Metric':<25} {'Training':>12} {'Holdout':>12} {'Delta':>10}", flush=True)
        print(f"  {'-'*25} {'-'*12} {'-'*12} {'-'*10}", flush=True)
        for metric, train_val, oos_val in [
            ('Win Rate (%)',       TRAINING_STATS['win_rate'],      holdout['win_rate']),
            ('Mean Return (%)',    TRAINING_STATS['mean_return'],    holdout['mean_return']),
            ('Median Return (%)',  TRAINING_STATS['median_return'],  holdout['median_return']),
        ]:
            delta = oos_val - train_val
            print(f"  {metric:<25} {train_val:>+11.2f}% {oos_val:>+11.2f}% {delta:>+9.2f}%", flush=True)

    print(f"\nDone. Run:  open logs/oos_evaluation/oos_evaluation_summary.png", flush=True)


if __name__ == "__main__":
    main()
