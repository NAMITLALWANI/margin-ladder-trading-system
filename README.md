# Risk-Managed Margin-Ladder Trading System

This is the implementation of the Margin-Ladder Trading System as per the project plan.
The primary goal is NOT to predict short-term crypto direction, but to learn disciplined rules for when and how much margin to add during a ladder — based on patterns across many historical coins and crashes — with hard safety limits that no model output is ever allowed to override.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the data pipeline to fetch historical data:
   ```bash
   python scripts/fetch_historical_data.py
   ```

3. Analyze drawdowns in Jupyter:
   ```bash
   jupyter notebook notebooks/01_drawdown_analysis.ipynb
   ```

4. Run tests for the simulation engine:
   ```bash
   pytest tests/
   ```
