import numpy as np
from typing import Dict, Optional


class LadderSimulator:
    """
    Core physics engine of the margin ladder strategy — Architecture.

    
    ─────────────────
    1. SHORT POSITIONS: Full bidirectional support. Longs profit when price rises,
       Shorts profit when price falls. Separate liquidation formulas for each.
    2. Per-coin maximum leverage: enforced via max_leverage parameter.
    3. Direction-aware funding: longs PAY funding when rate is positive,
       shorts RECEIVE funding when rate is positive (standard crypto perp mechanics).
    4. All PnL, liquidation, and buffer math correctly accounts for direction.

    Capital Model
    ─────────────
    First rung ≤ 5% of total capital (hard rule).
    Subsequent rungs can use up to 100% of remaining capital (all-in if desired).
    Max 25 rungs per trade.
    Min $5 USDT notional per order (CoinSwitch exchange floor).

    All exchange math:
      - Upfront fee deduction on every rung (0.05% entry, 0.05% exit)
      - Tiered MMR liquidation formula (0.40% / 1.00% / 2.50% / 5.00%)
      - Slippage: sqrt-law based on order notional vs candle volume
      - Funding rate every 480 candles (8 hours of 1m data)
      - Partial liquidation tier (25% forced at margin ratio < 0.48%)
      - Buffer-target API: computes required leverage from desired safety distance
    """

    MAINTENANCE_MARGIN_RATE  = 0.004   # 0.40% — CoinSwitch/Binance Tier 1
    PARTIAL_LIQ_THRESHOLD    = 0.0048  # margin ratio below which partial liq fires
    PARTIAL_LIQ_FEE          = 0.005   # 0.5% of notional charged on forced partial close
    SLIPPAGE_BASE            = 0.0003  # 0.03% minimum per market order
    INITIAL_RUNG_MAX_PCT     = 0.05    # First rung ≤ 5% of total capital
    MAX_RUNGS                = 25      # Hard cap — no trade may exceed 25 rungs
    # ── CoinSwitch Minimum Order Notional ────────────────────────────────────
    # CoinSwitch PRO: ~₹200 = ~$5 USDT minimum notional per order.
    # min_margin_per_rung = MIN_ORDER_NOTIONAL_USDT / leverage
    MIN_ORDER_NOTIONAL_USDT  = 5.0

    # ── Per-coin max leverage (CoinSwitch PRO approximate limits) ────────────
    COIN_MAX_LEVERAGE = {
        'BTCUSDT': 100, 'ETHUSDT': 100,
        'BNBUSDT':  50, 'SOLUSDT':  50, 'ADAUSDT':  50,
        'AVAXUSDT': 20, 'LTCUSDT':  20, 'DOTUSDT':  25,
        'LINKUSDT': 25, 'DOGEUSDT': 20, 'XRPUSDT':  20,
        'MATICUSDT':20,
    }
    DEFAULT_MAX_LEVERAGE = 20  # Conservative fallback for unknown coins

    def __init__(
        self,
        initial_capital: float = 10000.0,
        entry_fee: float = 0.0005,  # CoinSwitch PRO Futures taker fee (0.05%)
        exit_fee: float  = 0.0005,  # CoinSwitch PRO Futures taker fee (0.05%)
        coin: str = 'BTCUSDT',      # per-coin leverage limit enforcement
    ):
        self.initial_capital = initial_capital
        self.total_capital   = initial_capital
        self.entry_fee       = entry_fee
        self.exit_fee        = exit_fee
        self.coin            = coin
        self.max_leverage    = self.COIN_MAX_LEVERAGE.get(coin, self.DEFAULT_MAX_LEVERAGE)
        self.reset()

    # ─────────────────────────────────────────────────────────────
    # State management
    # ─────────────────────────────────────────────────────────────

    def reset(self):
        """Reset all per-trade state."""
        self.position_size     = 0.0
        self.entry_price       = 0.0
        self.allocated_margin  = 0.0    # Usable margin currently in the position
        self.total_deployed    = 0.0    # Gross capital committed this trade (incl. fees)
        self.realized_pnl      = 0.0
        self.fees_paid         = 0.0
        self.funding_paid      = 0.0    # Net funding paid (positive = cost, negative = received)
        self.is_active         = False
        self.partial_liq_count = 0
        self.rung_count        = 0
        self.direction         = 1      # 1 = LONG, -1 = SHORT

    @property
    def remaining_capital(self) -> float:
        """Capital not yet deployed in the current trade."""
        return max(0.0, self.total_capital - self.total_deployed)

    @property
    def current_leverage(self) -> float:
        """Effective working leverage of the active position."""
        if not self.is_active or self.allocated_margin <= 0 or self.position_size <= 0:
            return 1.0
        return (self.position_size * self.entry_price) / max(1e-6, self.allocated_margin)

    def set_coin(self, coin: str):
        """Update coin and its associated max leverage limit."""
        self.coin         = coin
        self.max_leverage = self.COIN_MAX_LEVERAGE.get(coin, self.DEFAULT_MAX_LEVERAGE)

    def get_mmr(self, leverage: float) -> float:
        """CoinSwitch / Crypto Futures Tiered Maintenance Margin Rate."""
        if leverage <= 10.0:
            return 0.004   # Tier 1: ≤ 10x (0.40% MMR)
        elif leverage <= 25.0:
            return 0.010   # Tier 2: 10x – 25x (1.00% MMR)
        elif leverage <= 50.0:
            return 0.025   # Tier 3: 25x – 50x (2.50% MMR)
        else:
            return 0.050   # Tier 4: > 50x up to 100x (5.00% MMR)

    def validate(self):
        """Raise if any internal state has gone NaN/Inf or inconsistent."""
        values = {
            "position_size":    self.position_size,
            "entry_price":      self.entry_price,
            "allocated_margin": self.allocated_margin,
            "total_deployed":   self.total_deployed,
            "realized_pnl":     self.realized_pnl,
            "fees_paid":        self.fees_paid,
            "funding_paid":     self.funding_paid,
            "total_capital":    self.total_capital,
        }
        for name, value in values.items():
            if not np.isfinite(value):
                raise RuntimeError(f"Simulator: {name} became {value}")
        if self.position_size < 0:
            raise RuntimeError("Simulator: negative position_size")

    # ─────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────

    def _slippage_price(
        self,
        price: float,
        notional: float,
        candle_volume: float = 0.0,
        price_range: float = 0.0
    ) -> float:
        """
        Dynamic Order Book Slippage Curve:
        Base Spread (0.05%) + Size Impact (sqrt-law) + Volatility Spread Expansion (up to 1.5% max).
        """
        base = 0.0005  # 0.05% base spread
        size_ratio  = notional / max(100.0, candle_volume) if candle_volume > 0 else 1.0
        size_impact = 0.001 * np.sqrt(min(100.0, size_ratio))
        vol_impact  = 0.2 * price_range if price > 0 else 0.0

        total_impact = min(0.015, base + size_impact + vol_impact)  # Cap at 1.5% max slippage

        # Long entry: pay higher; Short entry: pay lower
        return price * (1.0 + total_impact * self.direction)

    def _average_price(self, new_size: float, new_price: float) -> float:
        """Volume-weighted average entry price across all rungs."""
        if self.position_size <= 0:
            return new_price
        total_size  = self.position_size + new_size
        return (self.entry_price * self.position_size + new_price * new_size) / total_size

    # ─────────────────────────────────────────────────────────────
    # Leverage & buffer math
    # ─────────────────────────────────────────────────────────────

    def leverage_for_buffer(self, target_buffer_pct: float) -> float:
        """Compute required leverage to achieve the target liquidation buffer.
        Caps at per-coin max leverage (not global 100x)."""
        buffer = max(0.001, min(0.99, target_buffer_pct))
        denom  = (1.0 + self.entry_fee) - (1.0 - buffer) * (1.0 - 0.004)
        est_l  = max(1.0, 1.0 / denom) if denom > 0 else self.max_leverage
        mmr    = self.get_mmr(est_l)
        denom  = (1.0 + self.entry_fee) - (1.0 - buffer) * (1.0 - mmr)
        if denom <= 0:
            return float(self.max_leverage)
        # enforce per-coin max leverage ceiling
        return max(1.0, min(float(self.max_leverage), 1.0 / denom))

    def margin_to_restore_buffer(self, target_buffer_pct: float, current_price: float) -> float:
        """Minimum additional margin to push liquidation to target buffer distance."""
        if not self.is_active or self.position_size == 0:
            return 0.0
        if self.direction == 1:  # Long
            target_liq = current_price * (1.0 - target_buffer_pct)
        else:                    # Short: liq is ABOVE entry
            target_liq = current_price * (1.0 + target_buffer_pct)
        if target_liq <= 0:
            return 0.0
        mmr = self.get_mmr(self.current_leverage)
        if self.direction == 1:
            req_total  = (self.entry_price * self.position_size
                          - target_liq * self.position_size * (1.0 - mmr))
        else:
            req_total  = (target_liq * self.position_size * (1.0 + mmr)
                          - self.entry_price * self.position_size)
        additional = max(0.0, req_total - self.allocated_margin)
        return min(additional, self.remaining_capital)

    def current_buffer(self, current_price: float) -> float:
        """Distance of current liquidation price from current price, as a fraction."""
        if not self.is_active or current_price <= 0:
            return 1.0
        liq = self.get_liquidation_price()
        if self.direction == 1:  # Long: liq is below current
            return max(0.0, (current_price - liq) / current_price)
        else:                    # Short: liq is above current
            return max(0.0, (liq - current_price) / current_price)

    # ─────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────

    def add_margin_rung(
        self,
        price: float,
        margin_amount: float,
        leverage: float = 1.0,
        candle_volume: float = 0.0,
        direction: int = 1,   # 1=LONG, -1=SHORT (only used on first rung)
        price_range: float = 0.0,
    ):
        """
        Open or extend a leveraged position (long or short).
        """
        if self.rung_count >= self.MAX_RUNGS:
            return

        if self.rung_count == 0:
            self.direction    = direction
            max_first_rung    = self.total_capital * self.INITIAL_RUNG_MAX_PCT
            margin_amount     = min(margin_amount, max_first_rung)
        else:
            margin_amount = min(margin_amount, self.remaining_capital)

        if margin_amount <= 0:
            return

        leverage = min(leverage, float(self.max_leverage))
        notional_value = margin_amount * leverage

        if notional_value < self.MIN_ORDER_NOTIONAL_USDT:
            return  # Order rejected by exchange — notional too small

        fill_price    = self._slippage_price(price, notional_value, candle_volume, price_range)
        fee           = notional_value * self.entry_fee
        usable_margin = margin_amount - fee

        if usable_margin <= 0:
            return

        size_to_add           = notional_value / fill_price
        self.entry_price      = self._average_price(size_to_add, fill_price)
        self.position_size   += size_to_add
        self.allocated_margin+= usable_margin
        self.total_deployed  += margin_amount
        self.fees_paid       += fee
        self.is_active        = True
        self.rung_count      += 1

    def add_rung_for_buffer(
        self,
        target_buffer_pct: float,
        stake_fraction: float,
        price: float,
        candle_volume: float = 0.0,
        direction: int = 1,
        price_range: float = 0.0,
    ):
        """High-level buffer-target entry used by the RL env."""
        leverage = self.leverage_for_buffer(target_buffer_pct)
        stake    = self.remaining_capital * stake_fraction

        if self.is_active:
            restore = self.margin_to_restore_buffer(target_buffer_pct, price)
            margin  = max(stake, restore)
        else:
            margin  = stake

        self.add_margin_rung(
            price=price,
            margin_amount=margin,
            leverage=leverage,
            candle_volume=candle_volume,
            direction=direction,
            price_range=price_range,
        )

    def get_liquidation_price(self) -> float:
        """
        Direction-aware liquidation price.
        Long:  Liq = (Entry×Size − Margin) / (Size×(1−MMR))  [price falls to here]
        Short: Liq = (Entry×Size + Margin) / (Size×(1+MMR))  [price rises to here]
        """
        if self.position_size == 0:
            return 0.0
        mmr = self.get_mmr(self.current_leverage)
        if self.direction == 1:  # Long
            liq = ((self.entry_price * self.position_size - self.allocated_margin)
                   / (self.position_size * (1.0 - mmr)))
            return max(0.0, liq)
        else:  # Short
            liq = ((self.entry_price * self.position_size + self.allocated_margin)
                   / (self.position_size * (1.0 + mmr)))
            return max(0.0, liq)

    def check_partial_liquidation(self, mark_price: float) -> bool:
        """Force-close 25% of position when margin ratio enters danger zone."""
        if not self.is_active or self.position_size == 0:
            return False
        notional     = self.position_size * mark_price
        equity       = self.allocated_margin + self.get_unrealized_pnl(mark_price)
        margin_ratio = equity / notional if notional > 0 else 1.0
        if margin_ratio < self.PARTIAL_LIQ_THRESHOLD:
            size_to_close  = self.position_size * 0.25
            close_notional = size_to_close * mark_price
            penalty_fee    = close_notional * self.PARTIAL_LIQ_FEE
            self.position_size    -= size_to_close
            self.allocated_margin -= (close_notional * 0.25 + penalty_fee)
            self.fees_paid        += penalty_fee
            self.partial_liq_count+= 1
            if self.allocated_margin <= 0 or self.position_size <= 0:
                self.reset()
            return True
        return False

    def is_liquidated(self, mark_price: float) -> bool:
        """Direction-aware liquidation check."""
        if not self.is_active or self.position_size == 0:
            return False
        liq = self.get_liquidation_price()
        if self.direction == 1:   # Long: liquidated when price falls below liq
            return mark_price <= liq
        else:                     # Short: liquidated when price rises above liq
            return mark_price >= liq

    def apply_funding(self, mark_price: float, funding_rate: float) -> bool:
        """
        Direction-aware funding.
        Longs  PAY  when funding_rate > 0.  (deducted from margin)
        Shorts RECEIVE when funding_rate > 0. (added to margin)
        Returns True if position liquidated by funding.
        """
        if not self.is_active or self.position_size == 0:
            return False
        notional     = self.position_size * mark_price
        # Positive funding_rate: long pays, short receives
        funding_fee  = notional * funding_rate * self.direction
        self.funding_paid     += funding_fee
        self.allocated_margin -= funding_fee
        if self.allocated_margin <= 0:
            self.close_position(mark_price)
            return True
        return False

    def get_unrealized_pnl(self, current_price: float) -> float:
        """Direction-aware unrealized PnL."""
        if not self.is_active:
            return 0.0
        # Long:  profit when price rises above entry
        # Short: profit when price falls below entry
        return (current_price - self.entry_price) * self.position_size * self.direction

    def close_position(self, price: float) -> Dict:
        """Close position, update total_capital, return full trade summary."""
        if not self.is_active:
            return {}
        notional_value = self.position_size * price
        exit_fee       = notional_value * self.exit_fee
        self.fees_paid+= exit_fee
        gross_pnl      = self.get_unrealized_pnl(price)
        net_pnl        = gross_pnl - exit_fee - self.funding_paid
        # In isolated margin, maximum loss is strictly capped at committed collateral (total_deployed)
        net_pnl        = max(-self.total_deployed, net_pnl)
        self.realized_pnl  += net_pnl
        self.total_capital += net_pnl
        summary = {
            "entry_price":    self.entry_price,
            "exit_price":     price,
            "direction":      self.direction,
            "size":           self.position_size,
            "total_deployed": self.total_deployed,
            "gross_pnl":      gross_pnl,
            "fees":           self.fees_paid,
            "funding":        self.funding_paid,
            "net_pnl":        net_pnl,
            "partial_liqs":   self.partial_liq_count,
            "rungs":          self.rung_count,
            "capital_after":  self.total_capital,
        }
        self.reset()
        return summary
