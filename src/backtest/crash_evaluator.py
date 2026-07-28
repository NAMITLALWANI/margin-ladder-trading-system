import os
import numpy as np
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback
from src.strategy.rl_env import MarginLadderEnv

class CrashEvaluatorCallback(BaseCallback):
    """
    Custom callback for evaluating the agent on isolated historical crashes
    during training to ensure it is learning to survive extreme conditions.
    """
    def __init__(self, crash_data: pd.DataFrame, eval_freq: int, log_dir: str, verbose: int = 1):
        super(CrashEvaluatorCallback, self).__init__(verbose)
        self.crash_data = crash_data
        self.eval_freq = eval_freq
        self.log_dir = log_dir
        self.best_survival_rate = -np.inf
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Isolated environment for crash testing
        self.eval_env = MarginLadderEnv(data=self.crash_data)

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            print(f"\\n--- Running Crash Resilience Evaluation at step {self.num_timesteps} ---")
            
            # Run one full episode over the crash data
            obs, _ = self.eval_env.reset()
            done = False
            total_reward = 0.0
            liquidated = False
            
            while not done:
                action, _states = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.eval_env.step(action)
                total_reward += reward
                done = terminated or truncated
                
                if info.get("reason") == "liquidation":
                    liquidated = True
            
            # Log results
            status = "FAILED (Liquidated)" if liquidated else "SURVIVED"
            print(f"Crash Eval Result: {status} | Total Reward: {total_reward:.2f}")
            
            # Write to log file
            report_path = os.path.join(self.log_dir, "crash_reports.txt")
            with open(report_path, "a") as f:
                f.write(f"Step {self.num_timesteps}: {status} | Reward: {total_reward:.2f}\n")
                
            # Log to TensorBoard if available
            if self.logger:
                self.logger.record("crash_eval/survived", 0.0 if liquidated else 1.0)
                self.logger.record("crash_eval/reward", total_reward)
                
        return True
