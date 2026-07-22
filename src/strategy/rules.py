class StrategyRulesEngine:
    def __init__(self, initial_capital: float = 10000.0, per_attempt_cap_pct: float = 0.20, max_daily_loss_pct: float = 0.05):
        self.initial_capital = initial_capital
        self.per_attempt_cap = initial_capital * per_attempt_cap_pct
        self.max_daily_loss = initial_capital * max_daily_loss_pct
        self.current_daily_loss = 0.0
        
    def check_new_rung(self, current_allocated_margin: float, proposed_margin: float) -> float:
        """
        Returns the allowed margin to add. 
        If it exceeds per_attempt_cap, it trims it down.
        """
        if current_allocated_margin >= self.per_attempt_cap:
            return 0.0
            
        allowed = min(proposed_margin, self.per_attempt_cap - current_allocated_margin)
        return allowed
        
    def check_fast_crash_exit(self, price_history: list, current_price: float, drop_threshold_pct: float = 0.10) -> bool:
        """
        Safety net: If price moves too far, too fast, it exits.
        price_history is a list of recent closes (e.g., last 12 hours).
        If current price is drop_threshold_pct lower than the max in the window, trigger exit.
        """
        if not price_history:
            return False
            
        recent_max = max(price_history)
        drop = (recent_max - current_price) / recent_max
        
        if drop >= drop_threshold_pct:
            return True
        return False
        
    def check_daily_loss_limit(self) -> bool:
        """
        If we hit the daily loss ceiling, stop trading for the day.
        """
        return self.current_daily_loss >= self.max_daily_loss

    def update_daily_loss(self, realized_pnl: float):
        if realized_pnl < 0:
            self.current_daily_loss += abs(realized_pnl)
            
    def reset_daily_loss(self):
        self.current_daily_loss = 0.0
