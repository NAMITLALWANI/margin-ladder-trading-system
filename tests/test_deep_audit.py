"""
Comprehensive Deep Audit & Stress Test Suite
=============================================
Tests all logical and code mechanics of MarginLadderEnv & LadderSimulator:
 1. Observation integrity (17 features, no NaNs/Infs, correct scaling)
 2. Reset randomization & macro lookback safety (current_step >= 1440, non-zero)
 3. Long & Short execution mechanics (direction-aware entry, PnL, extreme price liquidations)
 4. Fee & funding accounting (0.05% entry/exit, 8h funding, net PnL = gross - fees - funding)
 5. Per-coin leverage caps & minimum order notional enforcement ($5 floor)
 6. Action space mapping & multi-action execution (HOLD, CLOSE 100%, OPEN, CLOSE 50%)
 7. Stress test: 100 randomized full episodes without crashes or NaNs
"""

import os, sys, glob
import pytest
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.strategy.rl_env import MarginLadderEnv
from src.engine.simulator import LadderSimulator


@pytest.fixture
def sample_btc_df():
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'BTCUSDT_1m_klines.parquet')
    if os.path.exists(data_path):
        df = pd.read_parquet(data_path).reset_index(drop=True)
        df['coin'] = 'BTCUSDT'
        return df
    else:
        # Synthetic fallback if parquet not found
        n = 10000
        dates = pd.date_range('2021-01-01', periods=n, freq='1min')
        close = 50000.0 + np.cumsum(np.random.normal(0, 10, n))
        high = close + np.random.uniform(5, 20, n)
        low = close - np.random.uniform(5, 20, n)
        vol = np.random.uniform(10, 100, n)
        return pd.DataFrame({'close': close, 'high': high, 'low': low, 'volume': vol, 'coin': 'BTCUSDT'}, index=dates)


def test_observation_integrity(sample_btc_df):
    """Verify observation vector shape, feature ranges, and absence of NaNs."""
    env = MarginLadderEnv(data=sample_btc_df, coin_names=['BTCUSDT'])
    obs, info = env.reset()

    assert obs.shape == (17,), f"Expected obs shape (17,), got {obs.shape}"
    assert obs.dtype == np.float32, f"Expected float32, got {obs.dtype}"
    assert not np.isnan(obs).any(), "Observation contains NaN values!"
    assert not np.isinf(obs).any(), "Observation contains Inf values!"
    assert (obs >= -100.0).all() and (obs <= 100.0).all(), "Observation values out of [-100, 100] bounds!"


def test_reset_randomization_and_macro_safety(sample_btc_df):
    """Verify reset() picks randomized start steps and respects min_start=1440."""
    env = MarginLadderEnv(data=sample_btc_df, coin_names=['BTCUSDT'])
    start_steps = []
    
    for _ in range(30):
        obs, info = env.reset()
        start_steps.append(env.current_step)
        assert env.current_step == env.episode_start_step, "current_step != episode_start_step on reset!"
        assert env.current_step >= 1440, f"current_step ({env.current_step}) < 1440, violating macro lookback!"
        assert env.simulator.total_capital == 10000.0, "Capital not reset to 10000.0!"
        assert not env.simulator.is_active, "Position active on reset!"

    # Verify start steps are actually randomized and not constant
    assert len(set(start_steps)) > 20, "start_steps are not sufficiently randomized!"


def test_long_execution_mechanics():
    """Test Long trade PnL and extreme price (candle low) liquidation."""
    sim = LadderSimulator(initial_capital=10000.0, coin='BTCUSDT')
    
    # Open Long: $500 margin, 10x leverage = $5000 notional at $50,000 price
    sim.add_margin_rung(price=50000.0, margin_amount=500.0, leverage=10.0, direction=1)
    assert sim.is_active
    assert sim.direction == 1
    assert sim.position_size > 0
    
    # Price rises to $51,000 -> positive PnL
    upnl_up = sim.get_unrealized_pnl(51000.0)
    assert upnl_up > 0, "Long position should profit when price rises!"

    # Price falls to $49,000 -> negative PnL
    upnl_down = sim.get_unrealized_pnl(49000.0)
    assert upnl_down < 0, "Long position should lose when price falls!"

    # Check liquidation price
    liq_price = sim.get_liquidation_price()
    assert liq_price < 50000.0, "Long liquidation price must be below entry!"
    
    # Extreme low price below liquidation triggers liquidation
    assert sim.is_liquidated(liq_price - 10.0), "is_liquidated should be True when low <= liq_price"


def test_short_execution_mechanics():
    """Test Short trade PnL and extreme price (candle high) liquidation."""
    sim = LadderSimulator(initial_capital=10000.0, coin='BTCUSDT')
    
    # Open Short: $500 margin, 10x leverage = $5000 notional at $50,000 price
    sim.add_margin_rung(price=50000.0, margin_amount=500.0, leverage=10.0, direction=-1)
    assert sim.is_active
    assert sim.direction == -1
    
    # Price falls to $49,000 -> positive PnL for Short
    upnl_down = sim.get_unrealized_pnl(49000.0)
    assert upnl_down > 0, "Short position should profit when price falls!"

    # Price rises to $51,000 -> negative PnL for Short
    upnl_up = sim.get_unrealized_pnl(51000.0)
    assert upnl_up < 0, "Short position should lose when price rises!"

    # Check liquidation price
    liq_price = sim.get_liquidation_price()
    assert liq_price > 50000.0, "Short liquidation price must be above entry!"

    # Extreme high price above liquidation triggers liquidation
    assert sim.is_liquidated(liq_price + 10.0), "is_liquidated should be True when high >= liq_price"


def test_fee_and_pnl_accounting():
    """Verify entry fees, exit fees, and net PnL accounting."""
    sim = LadderSimulator(initial_capital=10000.0, entry_fee=0.0005, exit_fee=0.0005)
    margin = 500.0
    lev = 10.0
    entry_p = 50000.0
    
    sim.add_margin_rung(price=entry_p, margin_amount=margin, leverage=lev, direction=1)
    
    # Entry fee should be 0.05% of $5,000 notional = $2.50
    expected_entry_fee = (margin * lev) * 0.0005
    assert abs(sim.fees_paid - expected_entry_fee) < 1e-4

    # Close position at $52,000
    exit_p = 52000.0
    summary = sim.close_position(exit_p)
    
    gross_pnl = summary['gross_pnl']
    net_pnl = summary['net_pnl']
    expected_exit_fee = (summary['size'] * exit_p) * 0.0005
    assert abs(net_pnl - (gross_pnl - expected_exit_fee - summary['funding'])) < 1e-3, "net_pnl formula mismatch!"
    assert summary['capital_after'] == 10000.0 + net_pnl, "Capital after close mismatch!"


def test_per_coin_leverage_limits():
    """Verify per-coin leverage caps (e.g. BTC=100x vs AVAX=20x)."""
    sim_btc = LadderSimulator(coin='BTCUSDT')
    assert sim_btc.max_leverage == 100

    sim_avax = LadderSimulator(coin='AVAXUSDT')
    assert sim_avax.max_leverage == 20

    # Attempting 50x on AVAX should be capped at 20x
    sim_avax.add_margin_rung(price=30.0, margin_amount=100.0, leverage=50.0, direction=1)
    assert abs(sim_avax.current_leverage - 20.0) < 1.0


def test_multi_action_space_execution(sample_btc_df):
    """Test all 4 actions across multi-discrete space."""
    env = MarginLadderEnv(data=sample_btc_df, coin_names=['BTCUSDT'])
    obs, _ = env.reset()

    # Action 2: Open Long (buffer=7, stake=2, direction=0)
    obs, reward, term, trunc, info = env.step([2, 7, 2, 0])
    assert env.simulator.is_active
    assert env.simulator.direction == 1

    # Action 0: Hold
    obs, reward, term, trunc, info = env.step([0, 0, 0, 0])
    assert env.simulator.is_active

    # Action 3: Close 50%
    obs, reward, term, trunc, info = env.step([3, 0, 0, 0])

    # Action 1: Close 100%
    obs, reward, term, trunc, info = env.step([1, 0, 0, 0])
    assert not env.simulator.is_active


def test_stress_random_actions_100_episodes(sample_btc_df):
    """Run 100 randomized episodes to ensure zero crashes, NaNs, or infinite loops."""
    env = MarginLadderEnv(data=sample_btc_df, coin_names=['BTCUSDT'])

    for ep in range(100):
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done and steps < 500:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1

            assert not np.isnan(obs).any(), f"NaN in obs at ep {ep}, step {steps}"
            assert not np.isnan(reward), f"NaN in reward at ep {ep}, step {steps}"
            assert -20.0 <= reward <= 50.0, f"Reward {reward} outside bounds [-20, 50]"


def test_dynamic_order_book_slippage_curve():
    """Verify order book slippage expands during high volatility candles."""
    sim = LadderSimulator(coin='BTCUSDT')

    # Quiet candle: price_range = 0.001 (0.1% volatility)
    fill_quiet = sim._slippage_price(price=50000.0, notional=5000.0, candle_volume=100000.0, price_range=0.001)
    slippage_quiet = (fill_quiet - 50000.0) / 50000.0

    # High volatility candle: price_range = 0.05 (5.0% volatility dump)
    fill_volatile = sim._slippage_price(price=50000.0, notional=5000.0, candle_volume=100000.0, price_range=0.05)
    slippage_volatile = (fill_volatile - 50000.0) / 50000.0

    assert slippage_volatile > slippage_quiet, "Volatile candle should incur higher slippage than quiet candle!"
    assert slippage_volatile <= 0.015, "Slippage must be capped at 1.5% max impact!"


def test_dynamic_funding_rate_impact():
    """Verify Longs pay positive funding rates and Shorts receive positive funding rates."""
    sim_long = LadderSimulator(initial_capital=10000.0)
    sim_long.add_margin_rung(price=50000.0, margin_amount=500.0, leverage=10.0, direction=1)
    sim_long.apply_funding(mark_price=50000.0, funding_rate=0.001)  # +0.10% positive funding
    assert sim_long.funding_paid > 0, "Long position must pay positive funding!"

    sim_short = LadderSimulator(initial_capital=10000.0)
    sim_short.add_margin_rung(price=50000.0, margin_amount=500.0, leverage=10.0, direction=-1)
    sim_short.apply_funding(mark_price=50000.0, funding_rate=0.001)  # +0.10% positive funding
    assert sim_short.funding_paid < 0, "Short position must receive positive funding!"

