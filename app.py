import streamlit as st
import yfinance as yf
import pandas as pd
import ta
import requests
from datetime import datetime

st.set_page_config(page_title="Multi-Market Technical Screener", layout="wide")
st.title("🚀 Currency Pair / Commodity / All US Stocks Screener")

# ==========================================
# 1. Asset Pools & SEC All US Stocks Loader
# ==========================================
FOREX_LIST = [
    "EURUSD=X", "USDJPY=X", "GBPUSD=X", "AUDUSD=X", "USDCAD=X",
    "USDCHF=X", "NZDUSD=X", "EURJPY=X", "GBPJPY=X", "EURGBP=X",
    "AUDJPY=X", "USDMYR=X", "SGDMYR=X", "USDCNH=X", "USDHKD=X"
]

COMMODITY_LIST = [
    "GC=F",   # Gold
    "SI=F",   # Silver
    "CL=F",   # WTI Crude Oil
    "BZ=F",   # Brent Crude Oil
    "HG=F",   # Copper
    "NG=F",   # Natural Gas
    "PL=F",   # Platinum
    "PA=F",   # Palladium
    "ZC=F",   # Corn
    "ZW=F",   # Wheat
    "ZS=F"    # Soybean
]

@st.cache_data(ttl=86400)
def get_all_us_stocks():
    """Fetch all US stock tickers from SEC official JSON endpoint."""
    try:
        headers = {'User-Agent': 'MarketScreenerApp/1.0 (contact@example.com)'}
        url = "https://sec.gov"
        res = requests.get(url, headers=headers, timeout=10)
        data = res.json()
        tickers = [
            item['ticker'].replace('.', '-') 
            for item in data.values() 
            if item['ticker'].isalpha() or '.' in item['ticker']
        ]
        return list(dict.fromkeys(tickers))
    except Exception:
        return ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "BRK-B", "AVGO", "JPM"]

# ==========================================
# 2. Sidebar: Market Scope & Indicator Filters
# ==========================================
st.sidebar.header("🌍 1. Market Scope & Timeframe")
scan_forex = st.sidebar.checkbox("Include Currency Pairs (Forex)", value=True)
scan_commodity = st.sidebar.checkbox("Include Commodities", value=True)
scan_us_stocks = st.sidebar.checkbox("Include All US Stocks", value=True)

us_stock_limit = 200
all_us_tickers = []
if scan_us_stocks:
    all_us_tickers = get_all_us_stocks()
    st.sidebar.caption(f"SEC US Stocks Database: {len(all_us_tickers)} tickers loaded")
    us_stock_limit = st.sidebar.selectbox(
        "US Stocks Scan Scope (Sorted by Market Cap)",
        options=[100, 300, 500, 1000, 3000, len(all_us_tickers)],
        index=1,
        format_func=lambda x: f"All US Stocks ({x} tickers) - ~1-2 mins" if x > 3000 else f"Top {x} US Stocks"
    )

custom_symbols = st.sidebar.text_input("Custom Tickers (comma-separated)", placeholder="e.g., BTC-USD, PLTR, AMD")

timeframe = st.sidebar.selectbox(
    "Timeframe",
    options=["1d", "1h", "1wk"],
    index=0,
    help="1d = Daily, 1h = Hourly, 1wk = Weekly"
)

st.sidebar.markdown("---")
st.sidebar.header("🎛️ 2. Technical Indicator Filters (AND Logic)")

# Filter 1: RSI
use_rsi = st.sidebar.checkbox("Enable RSI Filter", value=True)
if use_rsi:
    rsi_period = st.sidebar.number_input("RSI Period", 2, 50, 14)
    rsi_min, rsi_max = st.sidebar.slider("RSI Range", 0, 100, (0, 35))
else:
    rsi_period = 14

# Filter 2: Moving Averages (SMA / EMA)
use_ma = st.sidebar.checkbox("Enable Moving Average (MA) Filter", value=True)
if use_ma:
    ma_type = st.sidebar.radio("MA Type", ["SMA", "EMA"], horizontal=True)
    ma_short = st.sidebar.number_input("Short MA Period", 5, 100, 20)
    ma_long = st.sidebar.number_input("Long MA Period", 20, 250, 50)
    ma_cond = st.sidebar.selectbox(
        "MA Condition",
        [
            "Bullish Alignment (Price > Short > Long)",
            "Bearish Alignment (Price < Short < Long)",
            "Golden Cross (Short crosses above Long)",
            "Death Cross (Short crosses below Long)",
            "Price Breakout above Short MA"
        ]
    )
else:
    ma_type, ma_short, ma_long = "SMA", 20, 50

# Filter 3: MACD
use_macd = st.sidebar.checkbox("Enable MACD Filter", value=False)
if use_macd:
    macd_cond = st.sidebar.selectbox(
        "MACD Condition",
        [
            "MACD Histogram > 0 (Bullish Momentum)",
            "MACD Histogram < 0 (Bearish Momentum)",
            "MACD Bullish Crossover (MACD > Signal)",
            "MACD Bearish Crossover (MACD < Signal)",
            "Bullish Crossover Above Zero Line"
        ]
    )

# Filter 4: Bollinger Bands
use_bb = st.sidebar.checkbox("Enable Bollinger Bands Filter", value=False)
if use_bb:
    bb_period = st.sidebar.number_input("BB Period", 5, 50, 20)
    bb_std = st.sidebar.number_input("Standard Deviation", 1.0, 4.0, 2.0, 0.5)
    bb_cond = st.sidebar.selectbox(
        "Bollinger Band Position",
        ["Above Upper Band", "Below Lower Band", "Above Middle Band", "Below Middle Band"]
    )
else:
    bb_period, bb_std = 20, 2.0

# Filter 5: Price, Change % & Volume
use_price_vol = st.sidebar.checkbox("Enable Price / Change % / Volume Filter", value=False)
if use_price_vol:
    min_price = st.sidebar.number_input("Min Stock Price (USD)", 0.0, 1000.0, 5.0, 1.0)
    min_pct = st.sidebar.number_input("Min Absolute Change (%)", 0.0, 50.0, 1.0, 0.5)
    vol_mult = st.sidebar.number_input("Volume > 20-Period Avg Multiplier (0 to ignore)", 0.0, 20.0, 1.5, 0.5)

st.sidebar.markdown("---")
st.sidebar.header("🔔 3. Discord Alert (Optional)")
discord_webhook = st.sidebar.text_input("Discord Webhook URL", type="password")

# ==========================================
# 3. Batch Calculation Engine
# ==========================================
def classify_symbol(sym):
    if sym in FOREX_LIST or sym.endswith("=X"):
        return "Currency Pair"
    if sym in COMMODITY_LIST or sym.endswith("=F"):
        return "Commodity"
    return "US Stock"

def evaluate_dataframe(sym, df):
    try:
        df = df.dropna(subset=['Close'])
        if len(df) < max(ma_long, bb_period, 30):
            return None

        close = df['Close']
        volume = df['Volume'] if 'Volume' in df.columns else pd.Series(0, index=df.index)

        curr_price = float(close.iloc[-1])
        prev_price = float(close.iloc[-2])
        pct_change = ((curr_price - prev_price) / prev_price) * 100

        # Pre-filter by Price, % Change & Volume
        if use_price_vol:
            if classify_symbol(sym) == "US Stock" and curr_price < min_price:
                return None
            if abs(pct_change) < min_pct:
                return None
            if vol_mult > 0 and classify_symbol(sym) == "US Stock":
                avg_vol = volume.iloc[-21:-1].mean()
                if avg_vol > 0 and volume.iloc[-1] < avg_vol * vol_mult:
                    return None

        # Calculate RSI
        rsi_series = ta.momentum.RSIIndicator(close=close, window=rsi_period).rsi()
        curr_rsi = float(rsi_series.iloc[-1])
        if use_rsi and not (rsi_min <= curr_rsi <= rsi_max):
            return None

        # Calculate Moving Averages
        if ma_type == "EMA":
            ma_s_series = ta.trend.EMAIndicator(close=close, window=ma_short).ema_indicator()
            ma_l_series = ta.trend.EMAIndicator(close=close, window=ma_long).ema_indicator()
        else:
            ma_s_series = ta.trend.SMAIndicator(close=close, window=ma_short).sma_indicator()
            ma_l_series = ta.trend.SMAIndicator(close=close, window=ma_long).sma_indicator()

        curr_ma_s, prev_ma_s = float(ma_s_series.iloc[-1]), float(ma_s_series.iloc[-2])
        curr_ma_l, prev_ma_l = float(ma_l_series.iloc[-1]), float(ma_l_series.iloc[-2])

        if use_ma:
            if ma_cond == "Bullish Alignment (Price > Short > Long)" and not (curr_price > curr_ma_s > curr_ma_l):
                return None
            elif ma_cond == "Bearish Alignment (Price < Short < Long)" and not (curr_price < curr_ma_s < curr_ma_l):
                return None
            elif ma_cond == "Golden Cross (Short crosses above Long)" and not (prev_ma_s <= prev_ma_l and curr_ma_s > curr_ma_l):
                return None
            elif ma_cond == "Death Cross (Short crosses below Long)" and not (prev_ma_s >= prev_ma_l and curr_ma_s < curr_ma_l):
                return None
            elif ma_cond == "Price Breakout above Short MA" and not (prev_price <= prev_ma_s and curr_price > curr_ma_s):
                return None

        # Calculate MACD
        macd_ind = ta.trend.MACD(close=close)
        curr_macd = float(macd_ind.macd().iloc[-1])
        curr_diff = float(macd_ind.macd_diff().iloc[-1])
        prev_diff = float(macd_ind.macd_diff().iloc[-2])

        if use_macd:
            if macd_cond == "MACD Histogram > 0 (Bullish Momentum)" and curr_diff <= 0:
                return None
            elif macd_cond == "MACD Histogram < 0 (Bearish Momentum)" and curr_diff >= 0:
                return None
            elif macd_cond == "MACD Bullish Crossover (MACD > Signal)" and not (prev_diff <= 0 and curr_diff > 0):
                return None
            elif macd_cond == "MACD Bearish Crossover (MACD < Signal)" and not (prev_diff >= 0 and curr_diff < 0):
                return None
            elif macd_cond == "Bullish Crossover Above Zero Line" and not (prev_diff <= 0 and curr_diff > 0 and curr_macd > 0):
                return None

        # Calculate Bollinger Bands
        bb_ind = ta.volatility.BollingerBands(close=close, window=bb_period, window_dev=bb_std)
        bb_h = float(bb_ind.bollinger_hband().iloc[-1])
        bb_m = float(bb_ind.bollinger_mavg().iloc[-1])
        bb_l = float(bb_ind.bollinger_lband().iloc[-1])

        if use_bb:
            if bb_cond == "Above Upper Band" and curr_price <= bb_h:
                return None
            elif bb_cond == "Below Lower Band" and curr_price >= bb_l:
                return None
            elif bb_cond == "Above Middle Band" and curr_price <= bb_m:
                return None
            elif bb_cond == "Below Middle Band" and curr_price >= bb_m:
                return None

        return {
            "Category": classify_symbol(sym),
