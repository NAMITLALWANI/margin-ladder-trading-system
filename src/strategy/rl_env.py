import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Optional, List, Union

from src.engine.simulator import LadderSimulator


class MarginLadderEnv(gym.Env):
    """
    RL environment for the Margin Ladder strategy — Architecture.

    es vs 
    ──────────────
    1. SHORT POSITIONS: Model can now go short (action dim 3: 0=Long, 1=Short).
    2. EPISODE TRUNCATION FIX: Open trades are force-closed at episode end so
       the model earns the reward it deserves (not 0.0).
    3. STRONGER ZOMBIE HOLD PENALTY: Exponentially growing penalties prevent
       44-hour holds. Hard force-close at 16h to enforce discipline.
    4. MACRO TREND CONTEXT: Added ret_4h (obs[15]) and ret_24h (obs[16]) so the
       model can distinguish dips from cliffs.
    5. PER-COIN LEVERAGE LIMITS: Simulator enforces coin-specific max leverage.
    6. SOFT STOP-LOSS: Extra step penalty when unrealized PnL < -15%.

    Action Space: MultiDiscrete([4, 10, 10, 2])
    ────────────────────────────────────────────
      Dim 0  trade_action:
        0 = Hold
        1 = Close 100%
        2 = Open / Add margin rung
        3 = Close 50% (partial take-profit)

      Dim 1  target_buffer_idx — desired liquidation distance:
        [1%, 2%, 4%, 7%, 12%, 18%, 25%, 35%, 50%, 70%]

      Dim 2  stake_idx — fraction of REMAINING capital:
        [1%, 2%, 3%, 5%, 8%, 13%, 21%, 34%, 55%, 89%]

      Dim 3  direction_idx (only used when opening first rung):
        0 = LONG  (profit when price rises)
        1 = SHORT (profit when price falls)

    Observation Space: Box(17,)
    ────────────────────────────
      [0]  norm_price          — price / episode_start_price
      [1]  ret_5m              — 5-minute return
      [2]  ret_30m             — 30-minute return
      [3]  ret_4h              — 4-hour return (macro trend direction)
      [4]  ret_24h             — 24-hour return (daily trend context)
      [5]  active_flag         — 1 if trade open, 0 if flat
      [6]  position_direction  — +1 if long, -1 if short, 0 if flat
      [7]  unrealized_pnl_pct  — net PnL as % of total_deployed
      [8]  deployed_pct        — total_deployed / total_capital
      [9]  current_buffer_pct  — distance to liquidation as fraction
      [10] remaining_pct       — remaining_capital / total_capital
      [11] trade_duration_norm — minutes in trade / 960 (16h hard cap)
      [12] rolling_vol         — 20-period std of 1m returns
      [13] volume_ratio        — current vol / 20-period avg
      [14] funding_rate        — current funding rate × 10000
      [15] cooldown_leverage   — negative in cooldown, positive = working leverage/50
      [16] rung_depth_norm     — rung_count / 25 (0=fresh, 1=at cap)
    """

    metadata = {'render_modes': ['human']}

    BUFFER_LEVELS = [0.01, 0.02, 0.04, 0.07, 0.12, 0.18, 0.25, 0.35, 0.50, 0.70]
    STAKE_LEVELS  = [0.01, 0.02, 0.03, 0.05, 0.08, 0.13, 0.21, 0.34, 0.55, 0.89]

    FUNDING_INTERVAL  = 480
    MAX_EPISODE_STEPS = 2880      # 48h max episode
    MAX_HOLD_CANDLES  = 960       # 16h hard force-close (prevents 44h zombie holds)
    VOL_WINDOW        = 20
    COOLDOWN_CANDLES  = 30
    HINDSIGHT_WINDOW  = 60
    BUFFER_DANGER     = 0.03
    INACTIVITY_KICK   = 360       # 6 hours idle = kicked out

    def __init__(
        self,
        data: Union[pd.DataFrame, List[pd.DataFrame]],
        coin_names: Optional[List[str]] = None,   # per-coin leverage limit
        initial_capital: float = 10000.0,
    ):
        super().__init__()
        self.initial_capital = initial_capital
        self.coin_names      = coin_names or []
        self.simulator       = LadderSimulator(initial_capital=initial_capital)

        if isinstance(data, list):
            self.data_list = [d.reset_index(drop=True) for d in data if not d.empty]
            self.data = self.data_list[0] if self.data_list else pd.DataFrame()
        else:
            self.data_list = [data.reset_index(drop=True)]
            self.data = self.data_list[0]

        self._has_mark = 'mark_price'   in self.data.columns
        self._has_fund = 'funding_rate' in self.data.columns
        self._has_vol  = 'volume'       in self.data.columns

        # 4 action dims — trade_action, buffer, stake, direction
        self.action_space = spaces.MultiDiscrete([4, 10, 10, 2])
        # 17 observations
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(17,), dtype=np.float32
        )

        self._reset_episode_state()

    def _reset_episode_state(self):
        self.current_step       = 0
        self.episode_start_step = 0
        self.trade_duration     = 0
        self.idle_duration      = 0
        self.steps_since_fund   = 0
        self.cooldown_remaining = 0
        self.hindsight_signal   = 0.0
        self.last_exit_price    = 0.0
        self.last_exit_step     = -9999
        self.last_exit_was_liq  = False
        self.last_entry_price   = 0.0

    # ─────────────────────────────────────────────────────────────
    # Data accessors
    # ─────────────────────────────────────────────────────────────

    def _price(self, s: int) -> float:
        return float(self.data.at[s, 'close'])

    def _mark(self, s: int) -> float:
        return float(self.data.at[s, 'mark_price']) if self._has_mark else self._price(s)

    def _funding(self, s: int) -> float:
        return float(self.data.at[s, 'funding_rate']) if self._has_fund else 0.0001

    def _volume(self, s: int) -> float:
        return float(self.data.at[s, 'volume']) if self._has_vol else 0.0

    def _return_n(self, s: int, n: int) -> float:
        if s < n:
            return 0.0
        p_now  = float(self.data.at[s,     'close'])
        p_prev = float(self.data.at[s - n, 'close'])
        return (p_now - p_prev) / p_prev if p_prev > 0 else 0.0

    def _rolling_vol(self, s: int) -> float:
        start  = max(0, s - self.VOL_WINDOW)
        window = self.data['close'].iloc[start:s + 1].values
        if len(window) < 2:
            return 0.0
        returns = np.diff(window) / (window[:-1] + 1e-10)
        return float(np.std(returns))

    def _vol_ratio(self, s: int) -> float:
        if not self._has_vol:
            return 1.0
        start  = max(0, s - self.VOL_WINDOW)
        window = self.data['volume'].iloc[start:s + 1].values
        avg    = window.mean()
        return float(window[-1] / avg) if avg > 0 else 1.0

    # ─────────────────────────────────────────────────────────────
    # Hindsight
    # ─────────────────────────────────────────────────────────────

    def _compute_hindsight(self, exit_price: float, exit_step: int,
                           entry_price: float, was_liquidation: bool) -> float:
        end = min(exit_step + self.HINDSIGHT_WINDOW, len(self.data) - 1)
        if end <= exit_step:
            return 0.0
        future_prices = self.data['close'].iloc[exit_step:end + 1].values
        if len(future_prices) < 2:
            return 0.0
        max_future = float(np.max(future_prices))
        min_future = float(np.min(future_prices))

        if was_liquidation:
            recovery_pct = (max_future - exit_price) / exit_price if exit_price > 0 else 0.0
            if recovery_pct > 0.02:
                return -min(3.0, recovery_pct * 30.0)
            else:
                further_drop = (exit_price - min_future) / exit_price if exit_price > 0 else 0.0
                return min(1.0, further_drop * 5.0)
        else:
            missed_upside   = (max_future - exit_price) / exit_price if exit_price > 0 else 0.0
            dodged_downside = (exit_price - min_future) / exit_price if exit_price > 0 else 0.0
            hindsight = 0.0
            if missed_upside > 0.03:
                hindsight -= min(2.0, missed_upside * 10.0)
            if dodged_downside > 0.02:
                hindsight += min(2.0, dodged_downside * 10.0)
            return hindsight

    def _update_hindsight_signal(self):
        steps_since_exit = self.current_step - self.last_exit_step
        if steps_since_exit == self.HINDSIGHT_WINDOW and self.last_exit_price > 0:
            self.hindsight_signal = self._compute_hindsight(
                self.last_exit_price, self.last_exit_step,
                self.last_entry_price, self.last_exit_was_liq,
            )
        elif steps_since_exit > self.HINDSIGHT_WINDOW * 2:
            self.hindsight_signal *= 0.95

    def _record_exit(self, exit_price: float, entry_price: float, was_liq: bool):
        self.last_exit_price   = exit_price
        self.last_exit_step    = self.current_step
        self.last_exit_was_liq = was_liq
        self.last_entry_price  = entry_price

    # ─────────────────────────────────────────────────────────────
    # Gym interface
    # ─────────────────────────────────────────────────────────────

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        # Pick a random dataset (coin) for this episode
        if len(self.data_list) > 1:
            idx        = int(self.np_random.integers(0, len(self.data_list)))
            self.data  = self.data_list[idx]
            self._has_mark = 'mark_price'   in self.data.columns
            self._has_fund = 'funding_rate' in self.data.columns
            self._has_vol  = 'volume'       in self.data.columns

        if 'coin' in self.data.columns and not self.data['coin'].empty:
            coin_name = str(self.data['coin'].iloc[0])
            self.simulator.set_coin(coin_name)
        elif self.coin_names and len(self.data_list) > 1 and idx < len(self.coin_names):
            self.simulator.set_coin(self.coin_names[idx])

        self.simulator.reset()
        self.simulator.total_capital = self.initial_capital  # Clean account per episode
        self._reset_episode_state()

        min_start = 1440 if len(self.data) > 1440 + self.MAX_EPISODE_STEPS else 0
        max_start = max(min_start, len(self.data) - self.MAX_EPISODE_STEPS - 1)
        start_step = int(self.np_random.integers(min_start, max_start)) if max_start > min_start else min_start
        self.current_step = start_step
        self.episode_start_step = start_step
        return self._observe(), {}

    def _observe(self) -> np.ndarray:
        s          = self.current_step
        ep_start_p = self._price(self.episode_start_step)
        price      = self._price(s)
        mark_price = self._mark(s)

        norm_price   = price / ep_start_p if ep_start_p > 0 else 1.0
        ret_5m       = self._return_n(s, 5)
        ret_30m      = self._return_n(s, 30)
        ret_4h       = self._return_n(s, 240)   # 4-hour macro trend
        ret_24h      = self._return_n(s, 1440)  # 24-hour daily trend
        rolling_vol  = self._rolling_vol(s)
        vol_ratio    = self._vol_ratio(s)
        fund_rate    = self._funding(s)

        active_flag  = 1.0 if self.simulator.is_active else 0.0
        direction    = float(self.simulator.direction) if self.simulator.is_active else 0.0  # +1 long, -1 short, 0 flat

        tc = max(1e-6, self.simulator.total_capital)
        if self.simulator.is_active and self.simulator.total_deployed > 0:
            td             = max(1e-6, self.simulator.total_deployed)
            upnl           = self.simulator.get_unrealized_pnl(mark_price)
            unrealized_pct = upnl / td
            deployed_pct   = self.simulator.total_deployed / tc
            buffer_pct     = self.simulator.current_buffer(mark_price)
        else:
            unrealized_pct = 0.0
            deployed_pct   = 0.0
            buffer_pct     = 1.0

        remaining_pct   = self.simulator.remaining_capital / tc
        duration_norm   = self.trade_duration / self.MAX_HOLD_CANDLES

        if self.cooldown_remaining > 0:
            cooldown_leverage = -(self.cooldown_remaining / self.COOLDOWN_CANDLES)
        elif self.simulator.is_active:
            cooldown_leverage = self.simulator.current_leverage / 50.0
        else:
            cooldown_leverage = 0.0

        obs = np.array([
            norm_price,
            ret_5m   * 100.0,
            ret_30m  * 100.0,
            ret_4h   * 100.0,        # 
            ret_24h  * 100.0,        # 
            active_flag,
            direction,               # 
            unrealized_pct * 10.0,
            deployed_pct,
            buffer_pct,
            remaining_pct,
            duration_norm,
            rolling_vol * 100.0,
            np.log1p(max(0.0, vol_ratio)),
            fund_rate * 10000.0,
            cooldown_leverage,
            self.simulator.rung_count / 25.0,   # rung depth (0=fresh, 1=cap)
        ], dtype=np.float32)

        obs = np.nan_to_num(obs, copy=False, nan=0.0, posinf=100.0, neginf=-100.0)
        obs = np.clip(obs, -100.0, 100.0)
        return obs

    def step(self, action):
        trade_action  = int(action[0])
        buffer_idx    = int(action[1])
        stake_idx     = int(action[2])
        direction_idx = int(action[3])   # 0=Long, 1=Short
        direction     = 1 if direction_idx == 0 else -1

        s          = self.current_step
        price      = self._price(s)
        mark_price = self._mark(s)
        volume     = self._volume(s)

        reward     = 0.0
        terminated = False
        truncated  = False
        info       = {}

        # Wick-Immunity check. Extract high/low for realistic intra-candle liquidations.
        high_price = float(self.data.at[s, 'high']) if 'high' in self.data.columns else mark_price
        low_price  = float(self.data.at[s, 'low'])  if 'low' in self.data.columns else mark_price

        extreme_price = mark_price
        if self.simulator.is_active:
            extreme_price = low_price if self.simulator.direction == 1 else high_price

        self._update_hindsight_signal()
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        # ── 1. Apply 8-hour funding ───────────────────────────────
        self.steps_since_fund += 1
        if self.steps_since_fund >= self.FUNDING_INTERVAL:
            td          = self.simulator.total_deployed
            tc          = self.simulator.total_capital
            rungs_used  = self.simulator.rung_count
            duration    = self.trade_duration
            entry_price = self.simulator.entry_price
            liq_by_funding = self.simulator.apply_funding(mark_price, self._funding(s))
            self.steps_since_fund = 0
            if liq_by_funding:
                self._record_exit(mark_price, entry_price, was_liq=True)
                self.cooldown_remaining = self.COOLDOWN_CANDLES
                info = {
                    "reason": "funding_liquidation",
                    "trade_close": {
                        "return_pct":     -100.0,
                        "capital_after":  self.simulator.total_capital,
                        "duration_min":   duration,
                        "rungs":          rungs_used,
                        "deployment_pct": (td / tc * 100.0) if tc > 1e-6 else 0.0,
                    }
                }
                self.trade_duration = 0
                self.current_step  += 1
                liq_reward = float(np.clip(-100.0 * (td / tc) - 2.0, -20.0, 20.0))
                return self._observe(), liq_reward, True, False, info

        # ── 2. Partial liquidation check ──────────────────────────
        if self.simulator.is_active:
            partial = self.simulator.check_partial_liquidation(extreme_price)
            if partial:
                if not self.simulator.is_active:
                    self._record_exit(extreme_price, self.last_entry_price, was_liq=True)
                    self.cooldown_remaining = self.COOLDOWN_CANDLES
                    self.trade_duration = 0
                    self.current_step  += 1
                    liq_reward = float(np.clip(-100.0 * (self.simulator.total_deployed / max(1e-6, self.simulator.total_capital)) - 2.0, -20.0, 20.0))
                    return self._observe(), liq_reward, True, False, {"reason": "partial_liq_cascade"}
                else:
                    reward -= 2.0
                    info["partial_liq"] = True

        # ── 3. Full liquidation check (direction-aware) ───────────
        if self.simulator.is_active and self.simulator.is_liquidated(extreme_price):
            td          = self.simulator.total_deployed
            tc          = self.simulator.total_capital
            lost_pct    = td / tc if tc > 1e-6 else 0.0
            rungs_used  = self.simulator.rung_count
            duration    = self.trade_duration
            entry_price = self.simulator.entry_price
            self.simulator.close_position(extreme_price)
            self._record_exit(extreme_price, entry_price, was_liq=True)
            self.cooldown_remaining = self.COOLDOWN_CANDLES
            self.trade_duration = 0
            info = {
                "reason": "liquidation",
                "trade_close": {
                    "return_pct":     -100.0,
                    "capital_after":  self.simulator.total_capital,
                    "duration_min":   duration,
                    "rungs":          rungs_used,
                    "deployment_pct": lost_pct * 100.0,
                }
            }
            self.current_step += 1
            liq_reward = float(np.clip(-100.0 * lost_pct - 2.0, -20.0, 20.0))
            return self._observe(), liq_reward, True, False, info

        # ── Time Decay Penalty ────────────────────────────────────
        if self.trade_duration > 240:
            reward -= 0.0002
        if self.trade_duration > 720:
            reward -= 0.0008
        if self.trade_duration >= self.MAX_HOLD_CANDLES:
            close_reward, _, close_info = self._close_position(mark_price, close_fraction=1.0)
            reward += close_reward
            info.update(close_info)
            info["reason"] = "max_duration"
            return self._observe(), reward, True, False, info

        # ── Update idle tracking ──────────────────────────────────
        if self.simulator.is_active:
            self.idle_duration = 0
        else:
            self.idle_duration += 1

        # ── Auto-Margin Safety Net (10% Liquidation Buffer) ───────
        if self.simulator.is_active and self.simulator.current_buffer(extreme_price) <= 0.10:
            trade_action = 2  # Override and force Add Margin Rung
            buffer_idx = 7    # Force 35% margin addition!
            stake_idx = 4     # Force 100% of available capital

        # ── 4. Agent action ───────────────────────────────────────
        if trade_action == 0:
            # HOLD (Zombie hold penalty applied above)
            pass

        elif trade_action == 1:
            # CLOSE 100%
            if self.simulator.is_active:
                reward, terminated, info = self._close_position(mark_price, close_fraction=1.0)

        elif trade_action == 2:
            # OPEN / ADD RUNG
            if self.cooldown_remaining > 0:
                reward -= 0.05   # Cannot trade during cooldown
            else:
                target_buffer = self.BUFFER_LEVELS[buffer_idx]
                stake_frac    = self.STAKE_LEVELS[stake_idx]

                price_range = (high_price - low_price) / price if price > 0 else 0.0
                # pass direction & price range for dynamic volatility slippage
                self.simulator.add_rung_for_buffer(
                    target_buffer_pct=target_buffer,
                    stake_fraction=stake_frac,
                    price=price,
                    candle_volume=volume,
                    direction=direction,
                    price_range=price_range,
                )

        elif trade_action == 3:
            # PARTIAL CLOSE (50%)
            if self.simulator.is_active:
                reward, terminated, info = self._close_position(mark_price, close_fraction=0.5)

        # ── 5. Hindsight injection ────────────────────────────────
        steps_since_exit = self.current_step - self.last_exit_step
        if steps_since_exit == self.HINDSIGHT_WINDOW and self.last_exit_price > 0:
            hindsight_reward = self._compute_hindsight(
                self.last_exit_price, self.last_exit_step,
                self.last_entry_price, self.last_exit_was_liq,
            )
            info["hindsight_reward"] = hindsight_reward
            # Do not add hindsight_reward to step reward (prevents artificial bribes on losing trades)

        # ── 6. Trade Duration Tracking (No Time Penalties) ────────
        # Pure Ladder Strategy. No forced closes, no duration penalties.
        if self.simulator.is_active:
            self.trade_duration += 1

        else:
            # Inactivity kick: 6 hours (360 candles) idle = truncate
            if self.idle_duration >= self.INACTIVITY_KICK:
                reward    -= 1.0
                truncated  = True
                info["reason"] = "inactivity_kick"

        # ── 7. Advance step ───────────────────────────────────────
        self.current_step += 1
        steps_elapsed = self.current_step - self.episode_start_step
        if self.current_step >= len(self.data) - 1 or steps_elapsed >= self.MAX_EPISODE_STEPS:
            # Force-close open position at episode end — model earns its reward!
            if self.simulator.is_active and not terminated:
                reward_close, _, close_info = self._close_position(mark_price, close_fraction=1.0)
                reward += reward_close
                info.update(close_info)
                info["reason"] = info.get("reason", "") + "_episode_end_close"
            truncated = True

        # ── 8. Integrity checks ───────────────────────────────────
        self.simulator.validate()
        if not np.isfinite(reward):
            reward = 0.0  # Safety: NaN reward becomes 0 instead of crashing
        reward = float(np.clip(reward, -20.0, 50.0))

        return self._observe(), reward, terminated, truncated, info

    # ─────────────────────────────────────────────────────────────
    # Close logic
    # ─────────────────────────────────────────────────────────────

    def _close_position(self, mark_price: float, close_fraction: float = 1.0):
        """
        Close a fraction (0.5 or 1.0) of the position.
        Reward is based on NET PnL after all fees (entry + exit + funding).
        Works for both LONG and SHORT positions.
        """
        td              = self.simulator.total_deployed
        tc              = self.simulator.total_capital
        deployment_frac = td / tc if tc > 1e-6 else 0.0
        rungs_used      = self.simulator.rung_count
        duration        = self.trade_duration
        entry_price     = self.simulator.entry_price

        if close_fraction >= 1.0:
            summary     = self.simulator.close_position(mark_price)
            net_pnl     = summary.get('net_pnl', 0.0)
            gross_pnl   = summary.get('gross_pnl', 0.0)
            pnl_pct     = gross_pnl / td if td > 1e-6 else 0.0
            net_pnl_pct = net_pnl / td   if td > 1e-6 else 0.0
            net_pnl_pct_tc = net_pnl / tc if tc > 1e-6 else 0.0

            # Pure symmetric economic PnL reward based on % change of TOTAL ACCOUNT CAPITAL
            reward  = float(np.clip(net_pnl_pct_tc * 100.0, -20.0, 50.0))
            self._record_exit(mark_price, entry_price, was_liq=False)
            self.trade_duration = 0
            terminated = True

            info = {
                "trade_close": {
                    "return_pct":     net_pnl_pct * 100.0,
                    "capital_after":  self.simulator.total_capital,
                    "duration_min":   duration,
                    "rungs":          rungs_used,
                    "deployment_pct": deployment_frac * 100.0,
                    "close_type":     "full",
                }
            }
            return reward, terminated, info

        else:
            # Partial close (50%)
            close_size       = self.simulator.position_size * close_fraction
            close_notional   = close_size * mark_price
            exit_fee         = close_notional * self.simulator.exit_fee
            funding_share    = self.simulator.funding_paid * close_fraction
            # Direction-aware gross partial PnL
            gross_partial    = ((mark_price - entry_price) * close_size
                                * self.simulator.direction)
            net_partial      = gross_partial - exit_fee - funding_share
            net_partial_pct  = net_partial / (td * close_fraction) if td > 1e-6 else 0.0
            net_partial_pct_tc = net_partial / tc if tc > 1e-6 else 0.0

            self.simulator.position_size    -= close_size
            released_margin                  = self.simulator.allocated_margin * close_fraction
            self.simulator.allocated_margin -= released_margin
            released_deployed                = self.simulator.total_deployed * close_fraction
            self.simulator.total_deployed   -= released_deployed
            self.simulator.total_capital    += net_partial
            self.simulator.fees_paid        += exit_fee

            # Pure symmetric partial PnL reward based on % change of TOTAL ACCOUNT CAPITAL
            reward  = float(np.clip(net_partial_pct_tc * 100.0, -20.0, 50.0))

            if self.simulator.position_size <= 0:
                self.simulator.reset()
                self._record_exit(mark_price, entry_price, was_liq=False)
                self.trade_duration = 0
                terminated = True
            else:
                terminated = False

            info = {}
            if terminated:
                info["trade_close"] = {
                    "return_pct":     net_partial_pct * 100.0,
                    "capital_after":  self.simulator.total_capital,
                    "duration_min":   duration,
                    "rungs":          rungs_used,
                    "deployment_pct": deployment_frac * 100.0,
                    "close_type":     "partial_50",
                }

            return reward, terminated, info
