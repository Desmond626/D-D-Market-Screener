import streamlit as st
import yfinance as yf
import pandas as pd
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
# 2. Pure Pandas Technical Indicator Helpers
# ==========================================
def calc_rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def calc_macd(close, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def calc_bb(close, period=20, std_dev=2.0):
    mid = close.rolling(window=period).mean()
    std = close.rolling(window=period).std()
    upper = mid + (std * std_dev)
    lower = mid - (std * std_dev)
    return upper, mid, lower

# ==========================================
# 3. Sidebar: Market Scope & Indicator Filters
# ==========================================
st.sidebar.header("🌍 1. Market Scope & Timeframe")
scan_forex = st.sidebar.checkbox("Include Currency Pairs (Forex)", value=True)
scan_commodity = st.sidebar.checkbox("Include Commodities", value=True)
scan_us_stocks = st.sidebar.checkbox("Include All US Stocks", value=True)

us_stock_limit = 200
all_us_tickers = list()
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
# 4. Batch Calculation Engine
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

        if use_price_vol:
            if classify_symbol(sym) == "US Stock" and curr_price < min_price:
                return None
            if abs(pct_change) < min_pct:
                return None
            if vol_mult > 0 and classify_symbol(sym) == "US Stock":
                avg_vol = volume.iloc[-21:-1].mean()
                if avg_vol > 0 and volume.iloc[-1] < avg_vol * vol_mult:
                    return None

        rsi_series = calc_rsi(close, rsi_period)
        curr_rsi = float(rsi_series.iloc[-1])
        if pd.isna(curr_rsi) or (use_rsi and not (rsi_min <= curr_rsi <= rsi_max)):
            return None

        if ma_type == "EMA":
            ma_s_series = close.ewm(span=ma_short, adjust=False).mean()
            ma_l_series = close.ewm(span=ma_long, adjust=False).mean()
        else:
            ma_s_series = close.rolling(window=ma_short).mean()
            ma_l_series = close.rolling(window=ma_long).mean()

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

        macd_line, _, macd_hist = calc_macd(close)
        curr_macd = float(macd_line.iloc[-1])
        curr_diff = float(macd_hist.iloc[-1])
        prev_diff = float(macd_hist.iloc[-2])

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

        bb_upper, bb_mid, bb_lower = calc_bb(close, bb_period, bb_std)
        bb_h = float(bb_upper.iloc[-1])
        bb_m = float(bb_mid.iloc[-1])
        bb_l = float(bb_lower.iloc[-1])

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
            "Ticker": sym,
            "Last Price": round(curr_price, 4),
            "Change (%)": round(pct_change, 2),
            f"RSI({rsi_period})": round(curr_rsi, 2),
            f"{ma_type}{ma_short}": round(curr_ma_s, 4),
            f"{ma_type}{ma_long}": round(curr_ma_l, 4),
            "MACD Hist": round(curr_diff, 4),
            "BB Status": "Above Upper" if curr_price > bb_h else ("Below Lower" if curr_price < bb_l else "Inside Bands")
        }
    except Exception:
        return None

def send_to_discord(webhook_url, df_results):
    if not webhook_url:
        st.warning("Please enter your Discord Webhook URL in the sidebar first.")
        return
    top_df = df_results.head(25)
    lines = [f"🚨 **Market Screener Alert ({timeframe})** - {len(df_results)} matched (Showing top {len(top_df)}):"]
    for _, r in top_df.iterrows():
        lines.append(f"• `[{r['Category']}]` **{r['Ticker']}** | Price: `{r['Last Price']}` ({r['Change (%)']}%) | RSI: `{r[f'RSI({rsi_period})']}`")
    res = requests.post(webhook_url, json={"content": "\n".join(lines)})
    if res.status_code in (200, 204):
        st.success("✅ Successfully sent results to Discord!")
    else:
        st.error(f"❌ Failed to send alert. Status code: {res.status_code}")

# ==========================================
# 5. Main Execution & Results Display
# ==========================================
target_symbols = list()
if scan_forex:
    target_symbols.extend(FOREX_LIST)
if scan_commodity:
    target_symbols.extend(COMMODITY_LIST)
if scan_us_stocks:
    target_symbols.extend(all_us_tickers[:us_stock_limit])
if custom_symbols.strip():
    target_symbols.extend([s.strip().upper() for s in custom_symbols.split(",") if s.strip()])

target_symbols = list(dict.fromkeys(target_symbols))

st.info(f"📋 Total Assets Selected: **{len(target_symbols)}** | Timeframe: **{timeframe}**")

if st.button("🚀 Run Market Screener", type="primary"):
    if not target_symbols:
        st.warning("Please select at least one asset category in the sidebar.")
    else:
        results = list()
        batch_size = 100
        total_batches = (len(target_symbols) + batch_size - 1) // batch_size
        period_map = {"1h": "1mo", "1d": "1y", "1wk": "2y"}
        dl_period = period_map.get(timeframe, "1y")

        progress_bar = st.progress(0)
        status_text = st.empty()

        for b_idx in range(total_batches):
            batch_syms = target_symbols[b_idx * batch_size : (b_idx + 1) * batch_size]
            status_text.text(f"Downloading & analyzing batch {b_idx + 1}/{total_batches} ({len(batch_syms)} tickers)...")

            try:
                data = yf.download(
                    batch_syms,
                    period=dl_period,
                    interval=timeframe,
                    group_by='ticker',
                    threads=True,
                    progress=False
                )

                for sym in batch_syms:
                    if len(batch_syms) == 1:
                        df_sym = data
                    else:
                        if sym not in data.columns.get_level_values(0):
                            continue
                        df_sym = data[sym]

                    res = evaluate_dataframe(sym, df_sym)
                    if res:
                        results.append(res)
            except Exception:
                pass

            progress_bar.progress((b_idx + 1) / total_batches)

        status_text.empty()
        progress_bar.empty()

        if results:
            res_df = pd.DataFrame(results)
            st.success(f"🎉 Scan Complete! Found **{len(res_df)}** matching assets:")

            tab_all, tab_fx, tab_com, tab_us = st.tabs([
                f"All ({len(res_df)})",
                f"Currency Pairs ({len(res_df[res_df['Category']=='Currency Pair'])})",
                f"Commodities ({len(res_df[res_df['Category']=='Commodity'])})",
                f"US Stocks ({len(res_df[res_df['Category']=='US Stock'])})"
            ])
            with tab_all:
                st.dataframe(res_df, use_container_width=True)
            with tab_fx:
                st.dataframe(res_df[res_df['Category'] == 'Currency Pair'], use_container_width=True)
            with tab_com:
                st.dataframe(res_df[res_df['Category'] == 'Commodity'], use_container_width=True)
            with tab_us:
                st.dataframe(res_df[res_df['Category'] == 'US Stock'], use_container_width=True)

            st.session_state['last_results'] = res_df
        else:
            st.warning("No assets matched your filter criteria. Try relaxing the indicator settings.")

if 'last_results' in st.session_state and not st.session_state['last_results'].empty:
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📨 Send Results to Discord"):
            send_to_discord(discord_webhook, st.session_state['last_results'])
    with col2:
        csv = st.session_state['last_results'].to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download CSV", data=csv, file_name="screener_results.csv", mime="text/csv")
