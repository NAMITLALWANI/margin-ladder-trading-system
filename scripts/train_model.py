import sys
import os
import glob
import argparse
from typing import List, Union, Callable
import pandas as pd
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
import torch
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    BaseCallback
)
from stable_baselines3.common.vec_env import VecNormalize

checkpoint_callback = CheckpointCallback(
    save_freq=62_500,  # 62.5k steps per env * 4 envs = 250,000 total timesteps
    save_path="./checkpoints",
    name_prefix="ppo_margin_v5"
)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.strategy.rl_env import MarginLadderEnv
from src.backtest.crash_evaluator import CrashEvaluatorCallback
from src.backtest.profit_tracker import ProfitTrackerCallback

class SaveVecNormalizeCallback(BaseCallback):
    def __init__(self, save_path: str, verbose=1):
        super().__init__(verbose)
        self.save_path = save_path
    def _on_step(self) -> bool:
        if self.num_timesteps % 250_000 == 0:
            self.training_env.save(self.save_path)
        return True

def linear_schedule(initial_value: float, final_value: float) -> Callable[[float], float]:
    """
    Linear learning rate schedule.
    progress_remaining goes from 1.0 (start) to 0.0 (end).
    """
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return func

def load_all_data(data_dir: str, train_only: bool = True) -> List[pd.DataFrame]:
    """
    Load all coin parquet files as a list of independent DataFrames.
    Keeping coins separate prevents episodes and crash windows from ever
    jumping across coin boundaries (which would cause false 99% liquidations).
    Reserves the last 260,000 candles (~6 months, Jan 2026 – Jul 2026) as a strict holdout.
    """
    files = sorted(glob.glob(os.path.join(data_dir, '*_1m_klines.parquet')))
    if not files:
        return []
    
    dfs = []
    for f in files:
        coin = os.path.basename(f).replace('_1m_klines.parquet', '')
        df = pd.read_parquet(f).reset_index(drop=True)
        df['coin'] = coin
        if train_only and len(df) > 300000:
            df = df.iloc[:-260000].reset_index(drop=True)  # Reserve last 6 months for OOS testing
        dfs.append(df)
        print(f"  Loaded {coin:12s}: {len(df):>9,} rows (training split)")
    
    total_rows = sum(len(d) for d in dfs)
    print(f"  Total training corpus: {total_rows:,} rows across {len(dfs)} independent coins")
    return dfs

def extract_crash_window(data: Union[List[pd.DataFrame], pd.DataFrame]) -> pd.DataFrame:
    """
    Fast vectorized extraction of the absolute worst 3000-minute drawdown window
    across all loaded coins. Runs in ~2 seconds instead of 1 hour.
    """
    dfs = data if isinstance(data, list) else [data]
    worst_overall_dd = -1.0
    worst_crash_df = None
    worst_coin = ""
    
    for df in dfs:
        if df.empty or len(df) < 3000:
            continue
        coin = df['coin'].iloc[0] if 'coin' in df.columns else "UNKNOWN"
        close = df['close']
        
        # Vectorized rolling max & drawdown over 3000 candles
        rolling_max = close.rolling(window=3000, min_periods=3000).max()
        drawdown = (rolling_max - close) / (rolling_max + 1e-10)
        worst_end_idx = int(drawdown.idxmax())
        worst_dd = float(drawdown.iloc[worst_end_idx])
        
        if worst_dd > worst_overall_dd:
            worst_overall_dd = worst_dd
            worst_coin = coin
            start_idx = max(0, worst_end_idx - 3000)
            worst_crash_df = df.iloc[start_idx:start_idx+3000].copy().reset_index(drop=True)
            
    print(f"  Absolute worst crash window found: {worst_coin} ({worst_overall_dd*100:.2f}% drawdown in 3000 mins)")
    return worst_crash_df if worst_crash_df is not None else pd.DataFrame()

def main():
    parser = argparse.ArgumentParser(description="Train Margin Ladder RL Agent")
    parser.add_argument("--resume", action="store_true", help="Resume training from latest checkpoint")
    args = parser.parse_args()

    print("=" * 60)
    print("  RL Agent Training: Margin Ladder Strategy (V5 Bidirectional One-Shot)")
    print("=" * 60)
    
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    log_dir  = os.path.join(os.path.dirname(__file__), '..', 'logs')
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(os.path.join(log_dir, "checkpoints"), exist_ok=True)
    checkpoint_callback.save_path = os.path.join(log_dir, "checkpoints")
    
    print("\nLoading training data (multi-coin boundary safe)...")
    dfs = load_all_data(data_dir)
    
    if not dfs:
        print("No data found. Generating dummy data for scaffold test...")
        prices = ([50000 + i*10 for i in range(500)]
                + [55000 - i*50 for i in range(500)]
                + [30000 + np.sin(i/10)*500 for i in range(500)])
        dfs = [pd.DataFrame({'close': prices, 'coin': ['DUMMY']*1500})]
    
    # Configure device: M2 Mac = mps, Nvidia = cuda, else cpu
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    
    print("\nInitializing environments (4 parallel workers)...")
    coin_list = [df['coin'].iloc[0] for df in dfs if 'coin' in df.columns]
    env = make_vec_env(lambda: MarginLadderEnv(data=dfs, coin_names=coin_list), n_envs=4)
    
    vec_norm_path = os.path.join(log_dir, "checkpoints", "vec_normalize.pkl")
    
    ckpts = glob.glob(os.path.join(log_dir, "checkpoints", "*.zip")) + glob.glob("./checkpoints/*.zip")
    if args.resume and ckpts and os.path.exists(vec_norm_path):
        print("\nLoading VecNormalize statistics...")
        env = VecNormalize.load(vec_norm_path, env)
        env.training = True
        env.norm_reward = True
    else:
        print("\nInitializing fresh VecNormalize wrapper (norm_obs, norm_reward, clip=10.0)...")
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0, gamma=0.999)

    print("\nInitializing PPO Agent (V5 Bidirectional Architecture)...")
    print("  • Network: [256, 256] hidden layers (16x capacity for 12 coins)")
    print("  • Gamma: 0.999 (11.5 hour half-life for patient ladder recovery)")
    print("  • Learning Rate: linear decay 3e-4 → 3e-5")

    ckpts = glob.glob(os.path.join(log_dir, "checkpoints", "*.zip")) + glob.glob("./checkpoints/*.zip")
    if args.resume and ckpts:
        latest_ckpt = max(ckpts, key=os.path.getmtime)
        print(f"\nResuming from checkpoint: {latest_ckpt}...")
        model = PPO.load(
            latest_ckpt,
            env=env,
            device=device,
            tensorboard_log=log_dir,
            custom_objects={
                'ent_coef': 0.01,
                'learning_rate': linear_schedule(3e-4, 3e-5),
                'clip_range_vf': 0.2,
                'max_grad_norm': 0.5,
            }
        )
        reset_timesteps = False
    else:
        if args.resume:
            print("\nNo checkpoints found to resume from. Starting fresh run...")
        model = PPO(
            "MlpPolicy",
            env,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
            verbose=1,
            learning_rate=linear_schedule(3e-4, 3e-5),
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.999,
            gae_lambda=0.95,
            clip_range=0.2,
            clip_range_vf=0.2,   # Hard shield around Value Network loss!
            max_grad_norm=0.5,   # Hard gradient clipping!
            ent_coef=0.01,      # Robust fixed entropy: high enough for rich ladder exploration, never drops to 0!
            tensorboard_log=log_dir,
            device=device,
        )
        reset_timesteps = True
    
    print("\nExtracting crash evaluation window...")
    crash_data = extract_crash_window(dfs)
    crash_callback = CrashEvaluatorCallback(crash_data=crash_data, eval_freq=50000, log_dir=log_dir)
    
    TOTAL_TIMESTEPS = 5_000_000  # ~days of training; increase to 20M for production
    print(f"\nStarting training: {TOTAL_TIMESTEPS:,} timesteps")
    print(f"TensorBoard: tensorboard --logdir {os.path.abspath(log_dir)}\n")

    profit_callback = ProfitTrackerCallback(
        chart_freq=100_000,
        log_dir=log_dir,
        verbose=1,
    )
    vec_norm_callback = SaveVecNormalizeCallback(save_path=vec_norm_path)

    callbacks = CallbackList([
        checkpoint_callback,
        vec_norm_callback,
        crash_callback,
        profit_callback,
    ])
    
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callbacks,
        progress_bar=True,
        reset_num_timesteps=reset_timesteps,
    )
    
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'ppo_ladder_agent_v5')
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)
    env.save(os.path.join(os.path.dirname(model_path), 'vec_normalize.pkl'))
    print(f"\nModel saved → {model_path}.zip")

if __name__ == "__main__":
    main()
