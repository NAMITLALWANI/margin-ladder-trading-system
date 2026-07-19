import os
import sys
import time
import datetime
import pandas as pd
from binance.client import Client

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
# These are the most liquid futures pairs on Binance.
# Covers large caps, mid caps, and highly volatile coins for diverse training data.
TARGET_COINS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "LTCUSDT",
    "MATICUSDT",
    "DOTUSDT",
    "NEARUSDT",
    "INJUSDT",
    "FTMUSDT",
]

START_DATE = "1 Jan, 2021"   # Captures 2021 bull, May 2021 crash, 2022 bear, FTX collapse
INTERVAL   = Client.KLINE_INTERVAL_1MINUTE
DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)

# ─────────────────────────────────────────────


def fetch_with_retry(fn, *args, retries=3, delay=5, **kwargs):
    """Wrapper that retries on network errors."""
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            print(f"    Attempt {attempt+1} failed: {e}. Retrying in {delay}s...")
            time.sleep(delay)
    raise RuntimeError(f"All {retries} attempts failed for {fn.__name__}")


def fetch_klines(client: Client, symbol: str) -> pd.DataFrame:
    print(f"  [OHLCV] Fetching 1m klines from {START_DATE}...")
    raw = fetch_with_retry(client.get_historical_klines, symbol, INTERVAL, START_DATE)
    
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore"
    ]
    df = pd.DataFrame(raw, columns=cols)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df.set_index("open_time", inplace=True)
    df = df[["open", "high", "low", "close", "volume", "quote_volume", "trades"]].astype(float)
    print(f"    → {len(df):,} rows | {df.index[0].date()} to {df.index[-1].date()}")
    return df


def fetch_mark_price_klines(client: Client, symbol: str) -> pd.DataFrame:
    """
    Fetch the COMPLETE historical mark price series.

    Binance returns a maximum of 1500 candles per request,
    so we paginate until the present.
    """

    print(f"  [MARK] Fetching complete mark price history...")

    start_ms = int(datetime.datetime(2021, 1, 1).timestamp() * 1000)

    all_rows = []
    requests = 0

    while True:

        batch = fetch_with_retry(
            client.futures_mark_price_klines,
            symbol=symbol,
            interval=INTERVAL,
            startTime=start_ms,
            limit=1500,
        )

        if not batch:
            break

        all_rows.extend(batch)
        requests += 1

        latest = pd.to_datetime(batch[-1][0], unit="ms")

        print(
            f"\r    Requests: {requests:5d} | "
            f"Rows: {len(all_rows):,} | "
            f"Current: {latest.strftime('%Y-%m-%d')}",
            end="",
            flush=True,
        )

        start_ms = batch[-1][0] + 1

        time.sleep(0.10)

        if len(batch) < 1500:
            break

    print()

    cols = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "ignore1",
        "close_time",
        "ignore2",
        "trades",
        "ignore3",
        "ignore4",
        "ignore5",
    ]

    df = pd.DataFrame(all_rows, columns=cols)

    df["open_time"] = pd.to_datetime(
        df["open_time"],
        unit="ms",
        utc=True,
    )

    df.set_index("open_time", inplace=True)

    df = (
        df[["close"]]
        .rename(columns={"close": "mark_price"})
        .astype(float)
    )

    print(
        f"    ✓ {len(df):,} mark price rows"
    )

    return df

def fetch_funding_rates(client: Client, symbol: str) -> pd.DataFrame:
    print(f"  [FUNDING] Fetching historical funding rates...")
    start_ms = int(datetime.datetime(2021, 1, 1).timestamp() * 1000)
    all_rates = []
    
    while True:
        batch = fetch_with_retry(
            client.futures_funding_rate,
            symbol=symbol, startTime=start_ms, limit=1000
        )
        if not batch:
            break
        all_rates.extend(batch)
        start_ms = batch[-1]["fundingTime"] + 1
        time.sleep(0.3)  # Rate limiting
        if len(batch) < 1000:
            break
    
    if not all_rates:
        return pd.DataFrame()
    
    df = pd.DataFrame(all_rates)
    df["fundingTime"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    df.set_index("fundingTime", inplace=True)
    df["fundingRate"] = df["fundingRate"].astype(float)
    print(f"    → {len(df):,} funding records")
    return df[["fundingRate"]].rename(
    columns={"fundingRate": "funding_rate"}
)


def main():
    print("=" * 60)
    print("  Multi-Coin Historical Data Downloader")
    print(f"  Coins: {len(TARGET_COINS)} | Interval: 1m | From: {START_DATE}")
    print("=" * 60)
    
    # Initialize public Binance client (no API key needed for historical OHLCV)
    client = Client()
    
    total_rows = 0
    for i, symbol in enumerate(TARGET_COINS, 1):
        print(f"\n[{i}/{len(TARGET_COINS)}] ─── {symbol} ───")
        
        # ── OHLCV ──────────────────────────────
        klines_path = os.path.join(DATA_DIR, f"{symbol}_1m_klines.parquet")
        if os.path.exists(klines_path):
            existing = pd.read_parquet(klines_path)
            print(f"  [SKIP] OHLCV already exists ({len(existing):,} rows).")
            total_rows += len(existing)
        else:
            df_klines = fetch_klines(client, symbol)
            
            # ── Mark Price ──
            try:
                df_mark = fetch_mark_price_klines(client, symbol)
                df_klines = df_klines.join(df_mark, how='left')
            except Exception as e:
                print(f"  [WARN] Mark price fetch failed: {e}. Will use close price.")
                df_klines['mark_price'] = df_klines['close']
            
            # ── Funding rate (merge at the nearest 8h timestamp) ──
            try:
                df_funding = fetch_funding_rates(client, symbol)
                if not df_funding.empty:
                    # Forward-fill funding rate every 8 hours into every 1m candle
                    df_klines = df_klines.join(df_funding, how='left')
                    df_klines['funding_rate'] = df_klines['funding_rate'].ffill().fillna(0.0001)
                    funding_path = os.path.join(DATA_DIR, f"{symbol}_funding.parquet")
                    df_funding.to_parquet(funding_path, compression="snappy")
            except Exception as e:
                print(f"  [WARN] Funding rate merge failed: {e}")
                df_klines['funding_rate'] = 0.0001  # Default 0.01%
            
            df_klines.to_parquet(klines_path, compression="snappy")
            print(f"    Saved → {klines_path}")
            total_rows += len(df_klines)
        
        # Rate limiting between coins
        if i < len(TARGET_COINS):
            print("  Sleeping 2s between coins to respect rate limits...")
            time.sleep(2)
    
    print("\n" + "=" * 60)
    print(f"  DONE. Total rows downloaded: {total_rows:,}")
    print(f"  Data saved to: {os.path.abspath(DATA_DIR)}")
    print("=" * 60)


if __name__ == "__main__":
    main()

