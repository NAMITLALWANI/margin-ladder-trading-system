"""
ProfitTrackerCallback
─────────────────────
Hooks into PPO training and collects every trade close event from the
info dict. At each chart_freq step it saves a dark-theme 4-panel figure to
logs/profit_charts/ and also prints a live summary line to the console.

All trade stats are also written to TensorBoard so you can watch them
live with:  tensorboard --logdir logs
"""
import os
import shutil
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class ProfitTrackerCallback(BaseCallback):
    """
    Tracks every closed trade during training and plots:
      1. Bar chart of return % per trade (last 300 trades)
      2. Cumulative return curve
      3. Rolling win rate (50-trade window)
      4. Return distribution histogram

    A 'latest.png' file is always kept up to date in logs/profit_charts/
    so you can open it at any time to see the current state.

    Console summary printed at each chart save:
      [CHART] Step 500,000 | Trades: 8,432 | Win: 61.2% |
              Mean: +2.34% | Best: +48.7% | Liqs: 312
    """

    def __init__(self, chart_freq: int = 100_000, log_dir: str = "logs", verbose: int = 1):
        super().__init__(verbose)
        self.chart_freq  = chart_freq
        self.log_dir     = log_dir
        self.chart_dir   = os.path.join(log_dir, "profit_charts")
        os.makedirs(self.chart_dir, exist_ok=True)

        # Per-trade records
        self.trade_returns     = []   # % return (negative for loss/liq)
        self.trade_capitals    = []   # account size after close
        self.trade_durations   = []   # minutes held
        self.trade_rungs       = []   # number of margin additions
        self.trade_deployments = []   # % of capital deployed

        self.win_count  = 0
        self.loss_count = 0
        self.liq_count  = 0

        self._last_chart_step = 0

    # ─────────────────────────────────────────────────────────────
    # Callback
    # ─────────────────────────────────────────────────────────────

    def _on_step(self) -> bool:
        # `infos` is a list of info dicts from each parallel env
        infos = self.locals.get("infos", [])
        for info in infos:
            tc = info.get("trade_close")
            if tc is None:
                continue

            ret = tc.get("return_pct", 0.0)
            self.trade_returns.append(ret)
            self.trade_capitals.append(tc.get("capital_after", 0.0))
            self.trade_durations.append(tc.get("duration_min", 0))
            self.trade_rungs.append(tc.get("rungs", 1))
            self.trade_deployments.append(tc.get("deployment_pct", 0.0))

            reason = info.get("reason", "")
            if reason in ("liquidation", "funding_liquidation", "partial_liq_cascade"):
                self.liq_count += 1
            elif ret >= 0:
                self.win_count += 1
            else:
                self.loss_count += 1

        # ── Log to TensorBoard every 2000 steps ──────────────────
        if self.num_timesteps % 2000 == 0 and self.trade_returns:
            recent = self.trade_returns[-200:]
            total  = self.win_count + self.loss_count + self.liq_count

            self.logger.record("profit/mean_return_pct",  float(np.mean(recent)))
            self.logger.record("profit/median_return_pct", float(np.median(recent)))
            self.logger.record("profit/max_return_pct",   float(np.max(recent)))
            self.logger.record("profit/win_rate",         self.win_count / max(1, total))
            self.logger.record("profit/liq_count",        self.liq_count)
            self.logger.record("profit/total_trades",     total)
            if self.trade_deployments:
                self.logger.record("profit/avg_deployment_pct", float(np.mean(self.trade_deployments[-200:])))
            if self.trade_rungs:
                self.logger.record("profit/avg_rungs", float(np.mean(self.trade_rungs[-200:])))
            self.logger.dump(self.num_timesteps)

        # ── Save chart ────────────────────────────────────────────
        if (self.num_timesteps - self._last_chart_step >= self.chart_freq
                and len(self.trade_returns) >= 20):
            self._save_chart()
            self._last_chart_step = self.num_timesteps

        return True

    # ─────────────────────────────────────────────────────────────
    # Chart
    # ─────────────────────────────────────────────────────────────

    def _save_chart(self):
        import matplotlib
        matplotlib.use("Agg")          # Non-interactive — safe for background training
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec

        BG   = "#0d1117"
        CARD = "#161b22"
        GREEN= "#3fb950"
        RED  = "#f85149"
        BLUE = "#58a6ff"
        GOLD = "#e3b341"
        PURP = "#bc8cff"
        TEXT = "#c9d1d9"

        returns     = np.array(self.trade_returns)
        capitals    = np.array(self.trade_capitals)
        deployments = np.array(self.trade_deployments)
        rungs       = np.array(self.trade_rungs)
        total       = self.win_count + self.loss_count + self.liq_count
        win_rate    = self.win_count / max(1, total) * 100

        fig = plt.figure(figsize=(16, 10), facecolor=BG)
        gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

        step_str = f"{self.num_timesteps:,}"
        fig.suptitle(
            f"Training Progress  |  Step {step_str}  |  "
            f"Trades: {total:,}  |  Win Rate: {win_rate:.1f}%  |  "
            f"Mean Return: {np.mean(returns):.2f}%  |  "
            f"Liquidations: {self.liq_count:,}",
            color=TEXT, fontsize=12, fontweight="bold", y=0.98
        )

        def style_ax(ax, title):
            ax.set_facecolor(CARD)
            ax.set_title(title, color=TEXT, fontsize=10, pad=6)
            ax.tick_params(colors=TEXT, labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#30363d")

        # ── Panel 1: Recent trade bars ────────────────────────────
        ax1 = fig.add_subplot(gs[0, :2])
        recent  = returns[-300:]
        colors  = [GREEN if r > 0 else RED for r in recent]
        ax1.bar(range(len(recent)), recent, color=colors, alpha=0.8, width=0.9)
        ax1.axhline(0,           color="#30363d", linewidth=0.8)
        ax1.axhline(np.mean(recent), color=GOLD, linewidth=1.2, linestyle="--",
                    label=f"Mean {np.mean(recent):.2f}%")
        ax1.legend(facecolor=CARD, labelcolor=TEXT, fontsize=8, framealpha=0.8)
        style_ax(ax1, "Return % per Trade (last 300)")
        ax1.set_xlabel("Trade #", color=TEXT, fontsize=8)
        ax1.set_ylabel("Return %", color=TEXT, fontsize=8)

        # ── Panel 2: Return distribution ─────────────────────────
        ax2 = fig.add_subplot(gs[0, 2])
        ax2.hist(returns, bins=60, color=PURP, alpha=0.75, edgecolor="none",
                 orientation="vertical")
        ax2.axvline(0,            color="#30363d", linewidth=0.8)
        ax2.axvline(np.mean(returns), color=GOLD,  linewidth=1.2, linestyle="--")
        ax2.axvline(np.median(returns), color=BLUE, linewidth=1.0, linestyle=":")
        style_ax(ax2, "Return Distribution")
        ax2.set_xlabel("Return %", color=TEXT, fontsize=8)
        ax2.set_ylabel("Count",    color=TEXT, fontsize=8)

        # ── Panel 3: Cumulative return ────────────────────────────
        ax3 = fig.add_subplot(gs[1, 0])
        cum = np.cumsum(returns)
        ax3.plot(cum, color=BLUE, linewidth=1.2, alpha=0.9)
        ax3.fill_between(range(len(cum)), cum, alpha=0.15, color=BLUE)
        ax3.axhline(0, color="#30363d", linewidth=0.8)
        style_ax(ax3, "Cumulative Return (sum of all %)")
        ax3.set_xlabel("Trade #", color=TEXT, fontsize=8)
        ax3.set_ylabel("Cumulative %", color=TEXT, fontsize=8)

        # ── Panel 4: Rolling win rate ─────────────────────────────
        ax4 = fig.add_subplot(gs[1, 1])
        w   = 50
        if len(returns) >= w:
            wr = [np.mean([1 if r > 0 else 0 for r in returns[max(0, i-w):i+1]])
                  for i in range(len(returns))]
            ax4.plot(wr, color=GREEN, linewidth=1.2)
            ax4.axhline(0.5, color=GOLD, linewidth=0.8, linestyle="--", alpha=0.6)
            ax4.set_ylim(0, 1)
        style_ax(ax4, f"Rolling Win Rate (window={w})")
        ax4.set_xlabel("Trade #", color=TEXT, fontsize=8)
        ax4.set_ylabel("Win Rate", color=TEXT, fontsize=8)

        # ── Panel 5: Avg deployment vs avg rungs ──────────────────
        ax5 = fig.add_subplot(gs[1, 2])
        if len(deployments) >= 10:
            # Scatter: deployment % vs return %
            sample_n = min(500, len(returns))
            idx = np.random.choice(len(returns), sample_n, replace=False)
            sc_colors = [GREEN if returns[i] > 0 else RED for i in idx]
            ax5.scatter(deployments[idx], returns[idx],
                        c=sc_colors, alpha=0.4, s=8)
            ax5.axhline(0, color="#30363d", linewidth=0.8)
        style_ax(ax5, "Deployment % vs Return % (sample)")
        ax5.set_xlabel("Capital Deployed %", color=TEXT, fontsize=8)
        ax5.set_ylabel("Return %",           color=TEXT, fontsize=8)

        # ── Save ──────────────────────────────────────────────────
        chart_path  = os.path.join(self.chart_dir, f"profit_{self.num_timesteps:09d}.png")
        latest_path = os.path.join(self.chart_dir, "latest.png")
        plt.savefig(chart_path,  dpi=110, bbox_inches="tight", facecolor=BG)
        shutil.copy(chart_path, latest_path)
        plt.close(fig)

        if self.verbose >= 1:
            best = np.max(returns) if len(returns) else 0
            print(
                f"\n[CHART] Step {self.num_timesteps:>10,} | "
                f"Trades: {total:,} | Win: {win_rate:.1f}% | "
                f"Mean: {np.mean(returns):+.2f}% | Best: {best:+.1f}% | "
                f"Liqs: {self.liq_count:,}\n"
                f"        → {latest_path}"
            )
