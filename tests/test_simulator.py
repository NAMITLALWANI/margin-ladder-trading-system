import pytest
import sys
import os
import math
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.engine.simulator import LadderSimulator


def test_v5_long_position():
    sim = LadderSimulator(initial_capital=10000.0, entry_fee=0.0005, exit_fee=0.0005, coin='BTCUSDT')
    
    # First rung: $500 margin at $50,000 price, 10x leverage, LONG (direction=1)
    sim.add_margin_rung(price=50000.0, margin_amount=500.0, leverage=10.0, direction=1)
    
    assert sim.is_active
    assert sim.direction == 1
    assert sim.rung_count == 1
    assert sim.total_deployed == 500.0
    
    # Notional = 500 * 10 = $5000. Fee = 5000 * 0.0005 = $2.50. Usable margin = $497.50
    assert math.isclose(sim.fees_paid, 2.50)
    assert math.isclose(sim.allocated_margin, 497.50)
    
    # Price rises to $55,000 (+10%). Long profit!
    upnl = sim.get_unrealized_pnl(55000.0)
    assert upnl > 0.0
    
    # Close position
    summary = sim.close_position(55000.0)
    assert summary["net_pnl"] > 0.0
    assert not sim.is_active


def test_v5_short_position():
    sim = LadderSimulator(initial_capital=10000.0, entry_fee=0.0005, exit_fee=0.0005, coin='ETHUSDT')
    
    # First rung: $500 margin at $3,000 price, 10x leverage, SHORT (direction=-1)
    sim.add_margin_rung(price=3000.0, margin_amount=500.0, leverage=10.0, direction=-1)
    
    assert sim.is_active
    assert sim.direction == -1
    assert sim.rung_count == 1
    
    # Price falls to $2,700 (-10%). Short profit!
    upnl = sim.get_unrealized_pnl(2700.0)
    assert upnl > 0.0
    
    # Price rises to $3,300 (+10%). Short loss!
    upnl_loss = sim.get_unrealized_pnl(3300.0)
    assert upnl_loss < 0.0
    
    # Check liquidation price is ABOVE entry price for shorts
    liq = sim.get_liquidation_price()
    assert liq > 3000.0


def test_v5_min_notional_enforcement():
    sim = LadderSimulator(initial_capital=10000.0)
    
    # Try to open a tiny order: $0.10 margin at 10x leverage = $1.00 notional < $5.00 min
    sim.add_margin_rung(price=50000.0, margin_amount=0.10, leverage=10.0, direction=1)
    assert not sim.is_active
    assert sim.rung_count == 0  # Rejected!
    
    # Now open above min notional: $1.00 margin at 10x leverage = $10.00 notional > $5.00 min
    sim.add_margin_rung(price=50000.0, margin_amount=1.00, leverage=10.0, direction=1)
    assert sim.is_active
    assert sim.rung_count == 1  # Accepted!


def test_v5_per_coin_leverage_limit():
    # DOGE has a max leverage of 20x in V5 COIN_MAX_LEVERAGE
    sim = LadderSimulator(initial_capital=10000.0, coin='DOGEUSDT')
    
    # Request 100x leverage on DOGE
    sim.add_margin_rung(price=0.10, margin_amount=500.0, leverage=100.0, direction=1)
    
    # Effective leverage should be capped around 20x (slightly higher due to upfront fee deduction from margin)
    assert sim.current_leverage <= 20.5
