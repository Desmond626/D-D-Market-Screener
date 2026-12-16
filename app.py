import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests
from datetime import datetime

st.set_page_config(page_title="Multi-Asset Custom Indicator Screener", layout="wide")

# ==========================================
# Header & Top Navigation Styling
# ==========================================
st.title("📊 Multi-Asset Custom Indicator Screener")
st.caption("Custom Technical Indicator Filtering · US Stocks / Forex / Commodities · Free Live")
st.markdown("---")

# ==========================================
# 1. Asset Lists & SEC All US Stocks Loader
# ==========================================
CURRENCIES = ["EUR", "USD", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF"]

STRENGTH_PAIRS = [
    "EURUSD=X", "GBPUSD=X", "AUDUSD=X", "NZDUSD=X", "USDCAD=X", "USDCHF=X", "USDJPY=X",
    "EURGBP=X", "EURJPY=X", "EURCHF=X", "EURAUD=X", "EURCAD=X", "EURNZD=X",
    "GBPJPY=X", "GBPCHF=X", "GBPAUD=X", "GBPCAD=X", "GBPNZD=X",
    "AUDJPY=X", "AUDCAD=X", "AUDCHF=X", "AUDNZD=X",
    "NZDJPY=X", "NZDCAD=X", "NZDCHF=X",
    "CADJPY=X", "CADCHF=X", "CHFJPY=X"
]

FOREX_LIST = [
    "EURUSD=X", "USDJPY=X", "GBPUSD=X", "AUDUSD=X", "USDCAD=X",
    "USDCHF=X", "NZDUSD=X", "EURJPY=X", "GBPJPY=X", "EURGBP=X",
    "AUDJPY=X", "USDMYR=X", "SGDMYR=X", "USDCNH=X", "USDHKD=X"
]

COMMODITY_LIST = [
    "GC=F", "SI=F", "CL=F", "BZ=F", "HG=F", "NG=F", "PL=F", "PA=F", "ZC=F", "ZW=F", "ZS=F"
]

@st.cache_data(ttl=86400)
def get_all_us_stocks():
    try:
        headers = {'User-Agent': 'MarketScreenerApp/1.0 (contact@example.com)'}
        url = "https://www.sec.gov/files/company_tickers.json"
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
# 2. Currency Strength Matrix (0 - 100)
# ==========================================
@st.cache_data(ttl=60)
def compute_strength_matrix():
    try:
        data = yf.download(STRENGTH_PAIRS, period="1mo", interval="1d", group_by="ticker", threads=True, progress=False)
        windows = {"Intraday (1D)": 1, "Short (3D)": 3, "Swing (7D)": 7, "Trend (14D)": 14}
        raw_scores = {c: {w: [] for w in windows} for c in CURRENCIES}

        for pair in STRENGTH_PAIRS:
            if pair not in data.columns.get_level_values(0):
                continue
            close = data[pair]['Close'].dropna()
            if len(close) < 16:
                continue
            base, quote = pair[:3], pair[3:6]
            for label, days in windows.items():
                pct = ((float(close.iloc[-1]) - float(close.iloc[-1 - days])) / float(close.iloc[-1 - days])) * 100
                if base in raw_scores:
                    raw_scores[base][label].append(pct)
                if quote in raw_scores:
                    raw_scores[quote][label].append(-pct)

        matrix_rows = []
        for c in CURRENCIES:
            row = {"Currency": c}
            for label in windows:
                vals = raw_scores[c][label]
                row[label] = np.mean(vals) if vals else 0.0
            matrix_rows.append(row)

        df_mat = pd.DataFrame(matrix_rows).set_index("Currency")
        for label in windows:
            col_min, col_max = df_mat[label].min(), df_mat[label].max()
            if col_max > col_min:
                df_mat[label] = ((df_mat[label] - col_min) / (col_max - col_min) * 100).round(1)
            else:
                df_mat[label] = 50.0
        return df_mat.sort_values(by="Intraday (1D)", ascending=False)
    except Exception:
        return pd.DataFrame()

col_m1, col_m2 = st.columns([4, 1])
with col_m1:
    st.subheader("⚡ Strength Matrix (0 - 100)")
with col_m2:
    if st.button("🔄 Refresh Matrix"):
        compute_strength_matrix.clear()

df_strength = compute_strength_matrix()
if not df_strength.empty:
    st.dataframe(
        df_strength.style.background_gradient(cmap="RdYlGn", vmin=0, vmax=100).format("{:.1f}"),
        use_container_width=True
    )
    st.caption("Scores are normalized on a 0–100 scale across EUR, USD, GBP, JPY, AUD, NZD, CAD, and CHF.")
else:
    st.warning("Unable to load Currency Strength Matrix right now. Click Refresh Matrix to retry.")

st.markdown("---")

# ==========================================
# 3. Pure Pandas Indicators (RSI, MACD, MA, BB, ADX)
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
    return macd_line, signal_line, macd_line - signal_line

def calc_bb(close, period=20, std_dev=2.0):
    mid = close.rolling(window=period).mean()
    std = close.rolling(window=period).std()
    return mid + (std * std_dev), mid, mid - (std * std_dev)

def calc_adx(df, period=14):
    high, low, close = df['High'], df['Low'], df['Close']
    plus_dm = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    plus_dm = np.where(plus_dm > minus_dm, plus_dm, 0.0)
    minus_dm = np.where(minus_dm > plus_dm, minus_dm, 0.0)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    plus_di = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1/period, min_periods=period, adjust=False).mean() / atr)
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1/period, min_periods=period, adjust=False).mean() / atr)
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
    return dx.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
# ==========================================
# 4. Active View Switcher & Inline Filter Toolbar
# ==========================================
st.info("💡 **Custom Filter Tip:** Configure **Filters** in the screener toolbar below to combine RSI, MACD, EMA/SMA, Bollinger Bands, or ADX.")

active_view = st.radio(
    "Active View:",
    options=["🇺🇸 US Stocks Screener", "💱 Forex Pairs Screener", "🪙 Commodities & Metals"],
    horizontal=True
)

with st.expander("🎛️ Filters & Screener Toolbar (Click to Expand / Collapse)", expanded=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        timeframe = st.selectbox("Timeframe", ["1d", "1h", "1wk"], index=0)
    with c2:
        if active_view == "🇺🇸 US Stocks Screener":
            all_us_tickers = get_all_us_stocks()
            us_limit = st.selectbox(
                "US Stocks Scope",
                [100, 300, 500, 1000, len(all_us_tickers)],
                index=1,
                format_func=lambda x: f"All US Stocks ({x})" if x > 1000 else f"Top {x} US Stocks"
            )
        else:
            us_limit = 0
            st.text_input("Market Pool", value=active_view, disabled=True)
    with c3:
        custom_tickers = st.text_input("Extra Custom Tickers", placeholder="e.g., BTC-USD, PLTR")

    f1, f2, f3, f4, f5 = st.columns(5)
    with f1:
        use_rsi = st.checkbox("RSI Filter", value=True)
        rsi_period = st.number_input("RSI Period", 2, 50, 14)
        rsi_min, rsi_max = st.slider("RSI Range", 0, 100, (0, 35))
    with f2:
        use_ma = st.checkbox("EMA / SMA Filter", value=True)
        ma_type = st.selectbox("MA Type", ["EMA", "SMA"])
        ma_short = st.number_input("Short MA", 5, 100, 20)
        ma_long = st.number_input("Long MA", 20, 250, 50)
        ma_cond = st.selectbox("MA Rule", ["Price > Short > Long", "Price < Short < Long", "Golden Cross", "Death Cross"])
    with f3:
        use_macd = st.checkbox("MACD Filter", value=False)
        macd_cond = st.selectbox("MACD Rule", ["Hist > 0 (Bullish)", "Hist < 0 (Bearish)", "Bullish Crossover", "Bearish Crossover"])
    with f4:
        use_bb = st.checkbox("Bollinger Bands", value=False)
        bb_period = st.number_input("BB Period", 5, 50, 20)
        bb_cond = st.selectbox("BB Position", ["Above Upper", "Below Lower", "Above Mid", "Below Mid"])
    with f5:
        use_adx = st.checkbox("ADX Trend Filter", value=False)
        adx_period = st.number_input("ADX Period", 5, 50, 14)
        adx_min = st.number_input("Min ADX Strength", 0, 100, 25)

    discord_webhook = st.text_input("🔔 Discord Webhook URL (Optional)", type="password")

# ==========================================
# 5. Screener Evaluation & Execution Engine
# ==========================================
def evaluate_ticker(sym, df):
    try:
        df = df.dropna(subset=['Close', 'High', 'Low'])
        if len(df) < max(ma_long, bb_period, adx_period * 2, 30):
            return None

        close = df['Close']
        curr_price = float(close.iloc[-1])
        prev_price = float(close.iloc[-2])
        pct_change = ((curr_price - prev_price) / prev_price) * 100

        curr_rsi = float(calc_rsi(close, rsi_period).iloc[-1])
        if pd.isna(curr_rsi) or (use_rsi and not (rsi_min <= curr_rsi <= rsi_max)):
            return None

        if ma_type == "EMA":
            ma_s = close.ewm(span=ma_short, adjust=False).mean()
            ma_l = close.ewm(span=ma_long, adjust=False).mean()
        else:
            ma_s = close.rolling(window=ma_short).mean()
            ma_l = close.rolling(window=ma_long).mean()

        c_ms, p_ms = float(ma_s.iloc[-1]), float(ma_s.iloc[-2])
        c_ml, p_ml = float(ma_l.iloc[-1]), float(ma_l.iloc[-2])

        if use_ma:
            if ma_cond == "Price > Short > Long" and not (curr_price > c_ms > c_ml):
                return None
            elif ma_cond == "Price < Short < Long" and not (curr_price < c_ms < c_ml):
                return None
            elif ma_cond == "Golden Cross" and not (p_ms <= p_ml and c_ms > c_ml):
                return None
            elif ma_cond == "Death Cross" and not (p_ms >= p_ml and c_ms < c_ml):
                return None

        _, _, macd_hist = calc_macd(close)
        c_diff, p_diff = float(macd_hist.iloc[-1]), float(macd_hist.iloc[-2])
        if use_macd:
            if macd_cond == "Hist > 0 (Bullish)" and c_diff <= 0:
                return None
            elif macd_cond == "Hist < 0 (Bearish)" and c_diff >= 0:
                return None
            elif macd_cond == "Bullish Crossover" and not (p_diff <= 0 and c_diff > 0):
                return None
            elif macd_cond == "Bearish Crossover" and not (p_diff >= 0 and c_diff < 0):
                return None

        bb_u, bb_m, bb_l = calc_bb(close, bb_period, 2.0)
        u_val, m_val, l_val = float(bb_u.iloc[-1]), float(bb_m.iloc[-1]), float(bb_l.iloc[-1])
        if use_bb:
            if bb_cond == "Above Upper" and curr_price <= u_val:
                return None
            elif bb_cond == "Below Lower" and curr_price >= l_val:
                return None
            elif bb_cond == "Above Mid" and curr_price <= m_val:
                return None
            elif bb_cond == "Below Mid" and curr_price >= m_val:
                return None

        curr_adx = float(calc_adx(df, adx_period).iloc[-1])
        if use_adx and (pd.isna(curr_adx) or curr_adx < adx_min):
            return None

        return {
            "Ticker": sym,
            "Last Price": round(curr_price, 4),
            "Change (%)": round(pct_change, 2),
            f"RSI({rsi_period})": round(curr_rsi, 2),
            f"{ma_type}{ma_short}": round(c_ms, 4),
            f"{ma_type}{ma_long}": round(c_ml, 4),
            "MACD Hist": round(c_diff, 4),
            f"ADX({adx_period})": round(curr_adx, 2),
            "BB Status": "Above Upper" if curr_price > u_val else ("Below Lower" if curr_price < l_val else "Inside")
        }
    except Exception:
        return None

target_list = []
if active_view == "🇺🇸 US Stocks Screener":
    target_list.extend(all_us_tickers[:us_limit])
elif active_view == "💱 Forex Pairs Screener":
    target_list.extend(FOREX_LIST)
else:
    target_list.extend(COMMODITY_LIST)

if custom_tickers.strip():
    target_list.extend([x.strip().upper() for x in custom_tickers.split(",") if x.strip()])
target_list = list(dict.fromkeys(target_list))

if st.button(f"🚀 Run {active_view} ({len(target_list)} Assets)", type="primary"):
    results = []
    batch_size = 100
    batches = (len(target_list) + batch_size - 1) // batch_size
    period_map = {"1h": "1mo", "1d": "1y", "1wk": "2y"}
    prog = st.progress(0)
    status = st.empty()

    for i in range(batches):
        b_syms = target_list[i * batch_size : (i + 1) * batch_size]
        status.text(f"Scanning batch {i + 1}/{batches} ({len(b_syms)} tickers)...")
        try:
            raw_data = yf.download(b_syms, period=period_map[timeframe], interval=timeframe, group_by="ticker", threads=True, progress=False)
            for sym in b_syms:
                df_s = raw_data if len(b_syms) == 1 else (raw_data[sym] if sym in raw_data.columns.get_level_values(0) else pd.DataFrame())
                res = evaluate_ticker(sym, df_s)
                if res:
                    results.append(res)
        except Exception:
            pass
        prog.progress((i + 1) / batches)

    status.empty()
    prog.empty()

    if results:
        st.session_state['screener_df'] = pd.DataFrame(results)
        st.success(f"🎉 Found {len(results)} matching assets in {active_view}!")
    else:
        st.session_state['screener_df'] = pd.DataFrame()
        st.warning("No assets matched your filter criteria.")

if 'screener_df' in st.session_state and not st.session_state['screener_df'].empty:
    st.dataframe(st.session_state['screener_df'], use_container_width=True)
    col_a, col_b = st.columns(2)
    with col_a:
        csv_bytes = st.session_state['screener_df'].to_csv(index=False).encode("utf-8")
        st.download_button("📥 Export CSV", data=csv_bytes, file_name="screener_output.csv", mime="text/csv")
    with col_b:
        if st.button("📨 Send Alert to Discord"):
            if not discord_webhook:
                st.warning("Enter Discord Webhook URL in the toolbar above.")
            else:
                top_rows = st.session_state['screener_df'].head(25)
                msg = [f"🚨 **{active_view} ({timeframe})** - {len(st.session_state['screener_df'])} matches:"]
                for _, r in top_rows.iterrows():
                    msg.append(f"• **{r['Ticker']}** | Price: `{r['Last Price']}` ({r['Change (%)']}%) | RSI: `{r[f'RSI({rsi_period})']}` | ADX: `{r[f'ADX({adx_period})']}`")
                resp = requests.post(discord_webhook, json={"content": "\n".join(msg)})
                if resp.status_code in (200, 204):
                    st.success("✅ Sent to Discord!")
                else:
                    st.error(f"❌ Discord error: {resp.status_code}")
