import pandas as pd
from typing import Dict
from src.engine.simulator import LadderSimulator
from src.strategy.rules import StrategyRulesEngine
from src.strategy.model import LadderModel

class BacktestEngine:
    def __init__(self, data: pd.DataFrame, initial_capital: float = 10000.0):
        """
        data: pd.DataFrame with OHLCV data. Index should be datetime.
        """
        self.data = data
        self.simulator = LadderSimulator(initial_capital=initial_capital)
        self.rules = StrategyRulesEngine(initial_capital=initial_capital)
        self.model = LadderModel()
        
        self.trade_log = []
        
    def run(self):
        """
        Walk-forward simulation through the data.
        """
        price_history = []
        
        for timestamp, row in self.data.iterrows():
            current_price = row['close']
            
            # Maintain 12-period price history for crash detection
            price_history.append(current_price)
            if len(price_history) > 12:
                price_history.pop(0)
                
            # 1. Update rules (e.g. check daily loss limits, reset if new day)
            # Simplification: we aren't tracking days strictly here, but we would in full version
            
            # 2. Check hard safety exits (Crash speed)
            if self.simulator.is_active:
                if self.rules.check_fast_crash_exit(price_history, current_price):
                    # Exit position immediately due to crash
                    summary = self.simulator.close_position(current_price)
                    summary['reason'] = 'fast_crash_exit'
                    summary['timestamp'] = timestamp
                    self.trade_log.append(summary)
                    continue
                    
                # 3. Check for Liquidation
                liq_price = self.simulator.get_liquidation_price()
                if current_price <= liq_price:
                    # Liquidated!
                    summary = self.simulator.close_position(liq_price)
                    summary['reason'] = 'liquidation'
                    summary['timestamp'] = timestamp
                    self.trade_log.append(summary)
                    continue
            
            # 4. Normal Strategy Logic
            # Pull pre-computed features for the current timestamp
            features = self.data.loc[timestamp].to_dict()
            
            if not self.simulator.is_active:
                # Ask model (which now uses the features dictionary seamlessly)
                suggestion = self.model.predict_action(features)
                if suggestion["action"] == "add_margin":
                    # Check Rules
                    allowed_margin = self.rules.check_new_rung(
                        self.simulator.allocated_margin, 
                        suggestion["suggested_margin"]
                    )
                    
                    if allowed_margin > 0:
                        self.simulator.add_margin_rung(
                            price=current_price, 
                            margin_amount=allowed_margin, 
                            leverage=suggestion["leverage"]
                        )
            else:
                # If active, close at 2% profit
                if self.simulator.get_unrealized_pnl(current_price) > (self.simulator.allocated_margin * 0.02):
                    summary = self.simulator.close_position(current_price)
                    summary['reason'] = 'take_profit'
                    summary['timestamp'] = timestamp
                    self.trade_log.append(summary)

        # Close any open positions at the end of backtest
        if self.simulator.is_active:
            summary = self.simulator.close_position(self.data.iloc[-1]['close'])
            summary['reason'] = 'end_of_backtest'
            summary['timestamp'] = self.data.index[-1]
            self.trade_log.append(summary)
            
        return pd.DataFrame(self.trade_log)

    def print_performance_report(self, results: pd.DataFrame):
        print(f"--- Backtest Performance ---")
        if results.empty:
            print("No trades executed.")
            return
            
        final_capital = self.simulator.total_capital
        print(f"Final Capital (Gross): {final_capital:.2f}")
        
        gross_profit = final_capital - self.simulator.total_capital # Wait, need initial capital.
        # Actually we should track initial capital
        initial_capital = self.rules.initial_capital
        gross_profit = final_capital - initial_capital
        
        # Indian Crypto Futures Tax Calculation (Business Income, No 1% TDS)
        # Assuming maximum 30% tax slab + 4% cess = 31.2% on net profits
        taxable_profit = max(0, gross_profit)
        tax_amount = taxable_profit * 0.312
        
        net_capital = initial_capital + gross_profit - tax_amount
        
        print(f"Gross Profit (After Fees & Funding): {gross_profit:.2f}")
        print(f"Estimated 31.2% Business Income Tax (Max Slab): {tax_amount:.2f}")
        print(f"Final Capital (Net of Tax): {net_capital:.2f}\\n")
        
        total_trades = len(results)
        wins = len(results[results['net_pnl'] > 0])
        win_rate = wins / total_trades if total_trades > 0 else 0
        
        print(f"Total Trades: {total_trades}")
        print(f"Win Rate: {win_rate:.2%}")
        
        liquidations = len(results[results['reason'] == 'liquidation'])
        print(f"Liquidations: {liquidations}")
        
        crash_exits = len(results[results['reason'] == 'fast_crash_exit'])
        print(f"Crash Exits: {crash_exits}")
        
        max_drawdown_trade = results['net_pnl'].min()
        print(f"Worst Trade PNL: {max_drawdown_trade:.2f}")
