"""
Claude AI Trading Bot — Alpaca Markets
Works natively on Mac. Paper trading by default.

Install:
    pip install alpaca-py anthropic pandas numpy python-dotenv

.env file:
    ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxxxxx
    ALPACA_API_KEY=PKxxxxxxxxxxxxxxxx
    ALPACA_SECRET_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    ALPACA_BASE_URL=https://paper-api.alpaca.markets
"""

import os
import json
import time
import logging
import pandas as pd
import numpy as np
import anthropic
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

load_dotenv()

# ─────────────────────────────────────────────────────────
#  CONFIG — edit these
# ─────────────────────────────────────────────────────────

# Choose your market:
#   Stocks:  "AAPL", "SPY", "QQQ", "TSLA"
#   Crypto:  "BTC/USD", "ETH/USD"  (24/7 market — best for bots)
SYMBOL      = "BTC/USD"       # change to "SPY" for stocks
MARKET_TYPE = "crypto"        # "crypto" or "stock"

SLEEP_SECS  = 60 * 15         # analyze every 15 minutes
MIN_CONFIDENCE = 65            # skip trades below this %
BARS        = 60               # number of candles to analyze

# For crypto: how much USD to use per trade (e.g. $100)
# For stocks: how many shares (e.g. 1)
NOTIONAL    = 100              # USD amount per trade (crypto)
QTY         = 1                # shares per trade (stocks)

# ─────────────────────────────────────────────────────────
#  LOGGING
# ─────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("bot.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────
#  CLIENTS
# ─────────────────────────────────────────────────────────

API_KEY    = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")
BASE_URL   = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

trading_client = TradingClient(API_KEY, SECRET_KEY, paper=True)
claude_client  = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

if MARKET_TYPE == "crypto":
    data_client = CryptoHistoricalDataClient()
else:
    data_client = StockHistoricalDataClient(API_KEY, SECRET_KEY)

# ─────────────────────────────────────────────────────────
#  ACCOUNT INFO
# ─────────────────────────────────────────────────────────

def print_account():
    account = trading_client.get_account()
    log.info(f"Account: {account.id}")
    log.info(f"Cash:    ${float(account.cash):,.2f}")
    log.info(f"Portfolio value: ${float(account.portfolio_value):,.2f}")
    log.info(f"Paper trading: {account.status}")

# ─────────────────────────────────────────────────────────
#  MARKET DATA — fetch OHLCV candles
# ─────────────────────────────────────────────────────────

def get_candles() -> pd.DataFrame:
    end   = datetime.now(timezone.utc)
    start = end - timedelta(hours=BARS * 0.5)  # enough history

    if MARKET_TYPE == "crypto":
        req = CryptoBarsRequest(
            symbol_or_symbols=SYMBOL,
            timeframe=TimeFrame(15, TimeFrameUnit.Minute),
            start=start,
            end=end,
            limit=BARS,
        )
        bars = data_client.get_crypto_bars(req)
    else:
        req = StockBarsRequest(
            symbol_or_symbols=SYMBOL,
            timeframe=TimeFrame(15, TimeFrameUnit.Minute),
            start=start,
            end=end,
            limit=BARS,
        )
        bars = data_client.get_stock_bars(req)

    symbol_key = SYMBOL.replace("/", "")
    df = bars.df

    # Flatten multi-index if present
    if isinstance(df.index, pd.MultiIndex):
        df = df.xs(symbol_key, level=0) if symbol_key in df.index.get_level_values(0) else df.droplevel(0)

    df = df.rename(columns={"open":"open","high":"high","low":"low","close":"close","volume":"volume"})
    df = df[["open","high","low","close","volume"]].dropna()
    log.info(f"  Fetched {len(df)} candles for {SYMBOL}")
    return df

# ─────────────────────────────────────────────────────────
#  INDICATORS
# ─────────────────────────────────────────────────────────

def calc_indicators(df: pd.DataFrame) -> dict:
    close = df["close"]
    high  = df["high"]
    low   = df["low"]

    # RSI (14)
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rsi   = round(float(100 - 100 / (1 + gain.iloc[-1] / loss.iloc[-1])), 1)

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd  = round(float((ema12 - ema26).iloc[-1]), 4)
    sig   = round(float((ema12 - ema26).ewm(span=9, adjust=False).mean().iloc[-1]), 4)
    hist  = round(macd - sig, 4)

    # Moving averages
    ma20  = round(float(close.rolling(20).mean().iloc[-1]), 4)
    ma50  = round(float(close.rolling(50).mean().iloc[-1]), 4)

    # Bollinger Bands
    std      = float(close.rolling(20).std().iloc[-1])
    bb_upper = round(ma20 + 2 * std, 4)
    bb_lower = round(ma20 - 2 * std, 4)

    # ATR (14)
    tr  = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs()
    ], axis=1).max(axis=1)
    atr = round(float(tr.rolling(14).mean().iloc[-1]), 4)

    last      = round(float(close.iloc[-1]), 4)
    prev10    = round(float(close.iloc[-10]), 4)

    return {
        "last":      last,
        "high":      round(float(high.max()), 4),
        "low":       round(float(low.min()), 4),
        "rsi":       rsi,
        "macd":      macd,
        "macd_sig":  sig,
        "macd_hist": hist,
        "ma20":      ma20,
        "ma50":      ma50,
        "bb_upper":  bb_upper,
        "bb_lower":  bb_lower,
        "atr":       atr,
        "trend":     "up" if last > prev10 else "down",
        "ma_cross":  "golden" if ma20 > ma50 else "death",
    }

# ─────────────────────────────────────────────────────────
#  CLAUDE AI ANALYSIS
# ─────────────────────────────────────────────────────────

def ask_claude(ind: dict) -> dict:
    prompt = f"""You are a professional trading analyst. Analyze this live {SYMBOL} market data and return a precise trade signal.

SYMBOL: {SYMBOL}
TIMEFRAME: 15-minute candles
CURRENT PRICE: {ind['last']}
SESSION: High={ind['high']}  Low={ind['low']}
TREND (10-bar): {ind['trend']}

TECHNICAL INDICATORS:
- RSI(14):       {ind['rsi']}  {'→ OVERBOUGHT' if ind['rsi'] > 70 else '→ OVERSOLD' if ind['rsi'] < 30 else '→ neutral'}
- MACD:          {ind['macd']}  Signal: {ind['macd_sig']}  Hist: {ind['macd_hist']}  {'→ bullish' if ind['macd'] > ind['macd_sig'] else '→ bearish'}
- MA20 / MA50:   {ind['ma20']} / {ind['ma50']}  → {ind['ma_cross']} cross
- Bollinger:     Upper={ind['bb_upper']}  Lower={ind['bb_lower']}  {'→ above upper (overbought)' if ind['last'] > ind['bb_upper'] else '→ below lower (oversold)' if ind['last'] < ind['bb_lower'] else '→ inside bands'}
- ATR(14):       {ind['atr']}  (current volatility)

DECISION RULES:
- Signal BUY or SELL only when at least 3 indicators agree
- If mixed signals or uncertain → HOLD
- stop_loss must be at least 1x ATR away from entry
- take_profit must give minimum 1:2 risk/reward ratio
- confidence below 65 → always return HOLD

Respond ONLY with valid JSON, absolutely no extra text or markdown:
{{"signal":"BUY","entry":{ind['last']},"stop_loss":0.0,"take_profit":0.0,"confidence":75,"reason":"brief one sentence explanation"}}"""

    response = claude_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=250,
        messages=[{"role": "user", "content": prompt}]
    )

    raw = response.content[0].text.strip()
    # Clean any accidental markdown
    raw = raw.replace("```json", "").replace("```", "").strip()
    return json.loads(raw)

# ─────────────────────────────────────────────────────────
#  POSITION MANAGEMENT
# ─────────────────────────────────────────────────────────

def get_position():
    """Returns current position qty or 0 if none."""
    try:
        symbol_key = SYMBOL.replace("/", "")
        pos = trading_client.get_open_position(symbol_key)
        return float(pos.qty)
    except Exception:
        return 0.0

def close_position():
    """Close existing position before reversing."""
    try:
        symbol_key = SYMBOL.replace("/", "")
        trading_client.close_position(symbol_key)
        log.info(f"  Closed existing {SYMBOL} position")
        time.sleep(2)
    except Exception as e:
        log.warning(f"  Could not close position: {e}")

# ─────────────────────────────────────────────────────────
#  ORDER EXECUTION
# ─────────────────────────────────────────────────────────

def place_order(signal: dict):
    action = signal["signal"]

    if action == "HOLD":
        log.info(f"  → HOLD | {signal['reason']}")
        return

    if signal["confidence"] < MIN_CONFIDENCE:
        log.info(f"  → Skipped — confidence {signal['confidence']}% < {MIN_CONFIDENCE}%")
        return

    current_qty = get_position()

    # If already in same direction, skip
    if action == "BUY"  and current_qty > 0:
        log.info(f"  → Already LONG {SYMBOL}, skipping")
        return
    if action == "SELL" and current_qty < 0:
        log.info(f"  → Already SHORT {SYMBOL}, skipping")
        return

    # Close opposite position first
    if current_qty != 0:
        close_position()

    side = OrderSide.BUY if action == "BUY" else OrderSide.SELL

    # Build order — use notional for crypto, qty for stocks
    if MARKET_TYPE == "crypto":
        order_request = MarketOrderRequest(
            symbol=SYMBOL.replace("/", ""),
            notional=NOTIONAL,
            side=side,
            time_in_force=TimeInForce.GTC,
        )
    else:
        order_request = MarketOrderRequest(
            symbol=SYMBOL,
            qty=QTY,
            side=side,
            time_in_force=TimeInForce.DAY,
        )

    try:
        order = trading_client.submit_order(order_request)
        log.info(f"  → {action} order placed!")
        log.info(f"     Order ID:   {order.id}")
        log.info(f"     Symbol:     {SYMBOL}")
        log.info(f"     Side:       {action}")
        log.info(f"     Confidence: {signal['confidence']}%")
        log.info(f"     Entry:      ~{signal['entry']}")
        log.info(f"     Stop loss:  {signal['stop_loss']}")
        log.info(f"     Take profit:{signal['take_profit']}")
        log.info(f"     Reason:     {signal['reason']}")
    except Exception as e:
        log.error(f"  → Order FAILED: {e}")

# ─────────────────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────────────────

def main():
    log.info("=" * 55)
    log.info("  Claude AI Trading Bot — Alpaca Markets")
    log.info("=" * 55)
    print_account()
    log.info(f"  Symbol:     {SYMBOL}")
    log.info(f"  Timeframe:  M15")
    log.info(f"  Min confidence: {MIN_CONFIDENCE}%")
    log.info("=" * 55)

    cycle = 0
    while True:
        cycle += 1
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log.info(f"\n[Cycle #{cycle}] {now}")

        try:
            # 1. Fetch market data
            df  = get_candles()
            ind = calc_indicators(df)

            log.info(f"  Price: {ind['last']} | RSI={ind['rsi']} | MACD={ind['macd']} | Trend={ind['trend']} | MA cross={ind['ma_cross']}")

            # 2. Ask Claude for signal
            signal = ask_claude(ind)
            log.info(f"  Claude → {signal['signal']} | {signal['confidence']}% confidence")
            log.info(f"  Reason: {signal['reason']}")

            # 3. Execute if valid
            place_order(signal)

        except Exception as e:
            log.error(f"  Error in cycle: {e}", exc_info=True)

        log.info(f"  Sleeping {SLEEP_SECS // 60} min until next cycle...\n")
        time.sleep(SLEEP_SECS)


if __name__ == "__main__":
    main()