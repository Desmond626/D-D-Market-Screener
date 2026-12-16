import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests
import time

st.set_page_config(page_title="Multi-Timeframe Pro Screener", layout="wide")

st.title("📊 Multi-Asset & Multi-Timeframe Pro Screener")
st.caption("Live Currency Strength Meter (M15/H1/H4/D1) · Cross-Timeframe Screener · TradingView Charts")
st.markdown("---")

CURRENCIES = ["EUR", "USD", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF"]

CURRENCY_COLORS = {
    "EUR": "#2962FF",
    "USD": "#F23645",
    "GBP": "#00BCD4",
    "JPY": "#E040FB",
    "AUD": "#FF9800",
    "NZD": "#9C27B0",
    "CAD": "#4CAF50",
    "CHF": "#81C784",
}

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
    "AUDJPY=X", "EURAUD=X", "EURCAD=X", "EURCHF=X", "EURNZD=X",
    "GBPAUD=X", "GBPCAD=X", "GBPCHF=X", "GBPNZD=X", "AUDCAD=X",
    "AUDCHF=X", "AUDNZD=X", "NZDCAD=X", "NZDCHF=X", "NZDJPY=X",
    "CADJPY=X", "CADCHF=X", "CHFJPY=X", "USDMYR=X", "SGDMYR=X"
]

COMMODITY_LIST = [
    "GC=F", "SI=F", "CL=F", "BZ=F", "HG=F", "NG=F", "PL=F", "PA=F", "ZC=F", "ZW=F", "ZS=F"
]

@st.cache_data(ttl=86400)
def get_all_us_stocks():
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

def calc_rsi_series(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))
@st.cache_data(ttl=30)
def get_live_csm_data():
    try:
        df_15m = yf.download(STRENGTH_PAIRS, period="5d", interval="15m", group_by="ticker", threads=True, progress=False)
        df_1h = yf.download(STRENGTH_PAIRS, period="2mo", interval="1h", group_by="ticker", threads=True, progress=False)

        tf_scores = {c: {"M15": list(), "H1": list(), "H4": list(), "D1": list()} for c in CURRENCIES}
        hist_curves = {tf: {c: list() for c in CURRENCIES} for tf in ["M15", "H1", "H4", "D1"]}

        for pair in STRENGTH_PAIRS:
            base, quote = pair[:3], pair[3:6]
            if pair in df_15m.columns.get_level_values(0):
                c15 = df_15m[pair]['Close'].dropna()
                if len(c15) > 30:
                    rsi_15 = calc_rsi_series(c15, 14).dropna()
                    if len(rsi_15) >= 40:
                        val_m15 = float(rsi_15.iloc[-1])
                        tf_scores[base]["M15"].append(val_m15)
                        tf_scores[quote]["M15"].append(100.0 - val_m15)
                        hist_curves["M15"][base].append(rsi_15.iloc[-48:])
                        hist_curves["M15"][quote].append(100.0 - rsi_15.iloc[-48:])

            if pair in df_1h.columns.get_level_values(0):
                c1h = df_1h[pair]['Close'].dropna()
                if len(c1h) > 30:
                    rsi_1h = calc_rsi_series(c1h, 14).dropna()
                    if len(rsi_1h) >= 40:
                        val_h1 = float(rsi_1h.iloc[-1])
                        tf_scores[base]["H1"].append(val_h1)
                        tf_scores[quote]["H1"].append(100.0 - val_h1)
                        hist_curves["H1"][base].append(rsi_1h.iloc[-48:])
                        hist_curves["H1"][quote].append(100.0 - rsi_1h.iloc[-48:])

                c4h = c1h.resample("4h").last().dropna()
                if len(c4h) > 20:
                    rsi_4h = calc_rsi_series(c4h, 14).dropna()
                    if len(rsi_4h) >= 30:
                        val_h4 = float(rsi_4h.iloc[-1])
                        tf_scores[base]["H4"].append(val_h4)
                        tf_scores[quote]["H4"].append(100.0 - val_h4)
                        hist_curves["H4"][base].append(rsi_4h.iloc[-40:])
                        hist_curves["H4"][quote].append(100.0 - rsi_4h.iloc[-40:])

                cd1 = c1h.resample("1D").last().dropna()
                if len(cd1) > 16:
                    rsi_d1 = calc_rsi_series(cd1, 14).dropna()
                    if len(rsi_d1) >= 20:
                        val_d1 = float(rsi_d1.iloc[-1])
                        tf_scores[base]["D1"].append(val_d1)
                        tf_scores[quote]["D1"].append(100.0 - val_d1)
                        hist_curves["D1"][base].append(rsi_d1.iloc[-30:])
                        hist_curves["D1"][quote].append(100.0 - rsi_d1.iloc[-30:])

        rows = list()
        for c in CURRENCIES:
            rows.append({
                "Currency": c,
                "M15": round(np.mean(tf_scores[c]["M15"]), 2) if tf_scores[c]["M15"] else 50.0,
                "H1": round(np.mean(tf_scores[c]["H1"]), 2) if tf_scores[c]["H1"] else 50.0,
                "H4": round(np.mean(tf_scores[c]["H4"]), 2) if tf_scores[c]["H4"] else 50.0,
                "D1": round(np.mean(tf_scores[c]["D1"]), 2) if tf_scores[c]["D1"] else 50.0,
            })
        df_matrix = pd.DataFrame(rows).set_index("Currency")

        curve_dfs = {}
        for tf in ["M15", "H1", "H4", "D1"]:
            c_dict = {}
            for c in CURRENCIES:
                if hist_curves[tf][c]:
                    c_dict[c] = pd.concat(hist_curves[tf][c], axis=1).mean(axis=1).round(2)
            curve_dfs[tf] = pd.DataFrame(c_dict).dropna()

        return df_matrix, curve_dfs
    except Exception:
        return pd.DataFrame(), {}

csm_hdr1, csm_hdr2, csm_hdr3 = st.columns([3, 1, 1])
with csm_hdr1:
    st.subheader("⚡ Currency Strength Meter (M15 · H1 · H4 · D1)")
with csm_hdr2:
    auto_refresh = st.checkbox("🔴 Live Auto-Refresh (60s)", value=False)
with csm_hdr3:
    if st.button("🔄 Refresh Now"):
        get_live_csm_data.clear()

df_csm, curve_dfs = get_live_csm_data()

col_mat, col_chart = st.columns([1.05, 1.95])
with col_mat:
    st.markdown("**Strength Matrix (0 - 100)**")
    if not df_csm.empty:
        def style_csm_cells(val):
            if val >= 60:
                return "background-color: #0d7a5f; color: white; font-weight: bold;"
            elif val >= 52:
                return "background-color: #8c9e2a; color: white; font-weight: bold;"
            elif val >= 45:
                return "background-color: #c28e1d; color: white; font-weight: bold;"
            else:
                return "background-color: #b81d38; color: white; font-weight: bold;"

        st.dataframe(df_csm.style.map(style_csm_cells).format("{:.2f}"), use_container_width=True, height=345)
    else:
        st.info("Loading Strength Matrix...")

with col_chart:
    ch_top1, ch_top2 = st.columns([2, 1.5])
    with ch_top1:
        st.markdown("**Currency Relative Strength Curve (0 - 100)**")
    with ch_top2:
        selected_csm_tf = st.radio("Curve Timeframe", ["M15", "H1", "H4", "D1"], index=1, horizontal=True, label_visibility="collapsed")

    df_active_curve = curve_dfs.get(selected_csm_tf, pd.DataFrame())
    if not df_active_curve.empty:
        fig_csm = go.Figure()
        last_ts = df_active_curve.index[-1]
        first_ts = df_active_curve.index[0]
        time_span = last_ts - first_ts

        latest_vals = {c: float(df_active_curve[c].iloc[-1]) for c in CURRENCIES if c in df_active_curve.columns}
        sorted_currs = sorted(latest_vals.items(), key=lambda x: x[1], reverse=True)

        label_y_positions = {}
        prev_y = 999.0
        for c, val in sorted_currs:
            adj_y = min(val, prev_y - 2.6)
            label_y_positions[c] = adj_y
            prev_y = adj_y

        for c, val in sorted_currs:
            color = CURRENCY_COLORS.get(c, "#FFFFFF")
            fig_csm.add_trace(go.Scatter(
                x=df_active_curve.index,
                y=df_active_curve[c],
                mode="lines",
                name=f"{c} {val:.2f}",
                line=dict(color=color, width=2.2)
            ))
            fig_csm.add_annotation(
                x=last_ts + time_span * 0.015,
                y=label_y_positions[c],
                text=f"<b>{c} {val:.2f}</b>",
                showarrow=False,
                xanchor="left",
                font=dict(color=color, size=12)
            )

        fig_csm.update_layout(
            height=330,
            margin=dict(l=10, r=95, t=10, b=20),
            xaxis=dict(range=[first_ts, last_ts + time_span * 0.16], showgrid=True, gridcolor="rgba(255,255,255,0.08)"),
            yaxis=dict(range=[20, 80], showgrid=True, gridcolor="rgba(255,255,255,0.08)"),
            showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            hovermode="x unified"
        )
        st.plotly_chart(fig_csm, use_container_width=True)
    else:
        st.info("Loading Strength Curve...")

st.markdown("---")
def compute_indicator_value(df, ind_type, period):
    close = df['Close']
    high = df['High']
    low = df['Low']

    if ind_type == "Price (Close)":
        return close
    elif ind_type == "EMA":
        return close.ewm(span=period, adjust=False).mean()
    elif ind_type == "SMA":
        return close.rolling(window=period).mean()
    elif ind_type == "RSI":
        return calc_rsi_series(close, period)
    elif ind_type == "MACD Line":
        return close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    elif ind_type == "MACD Signal":
        macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
        return macd.ewm(span=9, adjust=False).mean()
    elif ind_type == "MACD Hist":
        macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
        sig = macd.ewm(span=9, adjust=False).mean()
        return macd - sig
    elif ind_type == "BB Upper":
        mid = close.rolling(window=period).mean()
        return mid + 2.0 * close.rolling(window=period).std()
    elif ind_type == "BB Lower":
        mid = close.rolling(window=period).mean()
        return mid - 2.0 * close.rolling(window=period).std()
    elif ind_type == "ADX":
        plus_dm = high.diff().clip(lower=0)
        minus_dm = (-low.diff()).clip(lower=0)
        plus_dm = np.where(plus_dm > minus_dm, plus_dm, 0.0)
        minus_dm = np.where(minus_dm > plus_dm, minus_dm, 0.0)
        tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
        p_di = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1/period, min_periods=period, adjust=False).mean() / atr)
        m_di = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1/period, min_periods=period, adjust=False).mean() / atr)
        dx = (abs(p_di - m_di) / (p_di + m_di)) * 100
        return dx.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    return close

def check_single_rule(df, rule):
    s_left = compute_indicator_value(df, rule["left_ind"], rule["left_period"]).dropna()
    if len(s_left) < 3:
        return False, None
    curr_l, prev_l = float(s_left.iloc[-1]), float(s_left.iloc[-2])

    if rule["op"] == "Price Support On (Bounce / Touch)":
        s_ma = compute_indicator_value(df, rule["right_ind"], rule["right_period"]).dropna()
        if len(s_ma) < 3:
            return False, None
        ma_val = float(s_ma.iloc[-1])
        c_close, c_low = float(df['Close'].iloc[-1]), float(df['Low'].iloc[-1])
        dist_pct = (c_close - ma_val) / ma_val * 100
        touched_or_near = (c_low <= ma_val * 1.0015 and c_close >= ma_val) or (0.0 <= dist_pct <= 0.35)
        return touched_or_near, round(ma_val, 5)

    if rule["right_mode"] == "Fixed Value":
        target = float(rule["fixed_val"])
        if rule["op"] == ">":
            return curr_l > target, round(curr_l, 4)
        elif rule["op"] == "<":
            return curr_l < target, round(curr_l, 4)
        elif rule["op"] == "Crosses Above":
            return (prev_l <= target and curr_l > target), round(curr_l, 4)
        elif rule["op"] == "Crosses Below":
            return (prev_l >= target and curr_l < target), round(curr_l, 4)
    else:
        s_right = compute_indicator_value(df, rule["right_ind"], rule["right_period"]).dropna()
        if len(s_right) < 3:
            return False, None
        curr_r, prev_r = float(s_right.iloc[-1]), float(s_right.iloc[-2])
        if rule["op"] == ">":
            return curr_l > curr_r, f"{round(curr_l, 5)} > {round(curr_r, 5)}"
        elif rule["op"] == "<":
            return curr_l < curr_r, f"{round(curr_l, 5)} < {round(curr_r, 5)}"
        elif rule["op"] == "Crosses Above":
            return (prev_l <= prev_r and curr_l > curr_r), f"{round(curr_l, 5)} x> {round(curr_r, 5)}"
        elif rule["op"] == "Crosses Below":
            return (prev_l >= prev_r and curr_l < curr_r), f"{round(curr_l, 5)} x< {round(curr_r, 5)}"
    return False, None

st.subheader("🎛️ Multi-Timeframe Custom Indicator Screener (AND Logic)")

active_view = st.radio(
    "Active Market View:",
    options=["💱 Forex Pairs Screener", "🪙 Commodities & Metals", "🇺🇸 US Stocks Screener"],
    horizontal=True
)

c_m1, c_m2 = st.columns([2, 2])
with c_m1:
    if active_view == "🇺🇸 US Stocks Screener":
        all_us_tickers = get_all_us_stocks()
        us_limit = st.selectbox("US Stocks Scan Limit", [100, 300, 500, 1000], index=0)
    else:
        us_limit = 0
        st.text_input("Selected Asset Pool", value=active_view, disabled=True)
with c_m2:
    custom_tickers = st.text_input("Extra Custom Tickers (comma-separated)", placeholder="e.g., BTC-USD, XAUUSD=X, NVDA")

if "mtf_rules" not in st.session_state:
    st.session_state.mtf_rules = [
        {"tf": "15m", "left_ind": "Price (Close)", "left_period": 1, "op": "Price Support On (Bounce / Touch)", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
        {"tf": "15m", "left_ind": "EMA", "left_period": 50, "op": ">", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
        {"tf": "1h", "left_ind": "EMA", "left_period": 18, "op": ">", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 50, "fixed_val": 0.0},
        {"tf": "1h", "left_ind": "SMA", "left_period": 50, "op": ">", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    ]

btn_col1, btn_col2, _ = st.columns([1.2, 1.2, 4])
with btn_col1:
    if st.button("➕ Add Condition Rule"):
        st.session_state.mtf_rules.append(
            {"tf": "1h", "left_ind": "RSI", "left_period": 14, "op": "<", "right_mode": "Fixed Value", "right_ind": "SMA", "right_period": 50, "fixed_val": 30.0}
        )
with btn_col2:
    if st.button("🗑️ Clear All Rules"):
        st.session_state.mtf_rules = list()

IND_OPTIONS = ["Price (Close)", "EMA", "SMA", "RSI", "MACD Line", "MACD Signal", "MACD Hist", "BB Upper", "BB Lower", "ADX"]
TF_OPTIONS = ["15m", "1h", "4h", "1d", "1wk"]
OP_OPTIONS = [">", "<", "Crosses Above", "Crosses Below", "Price Support On (Bounce / Touch)"]

rules_to_remove = list()
for idx, r in enumerate(st.session_state.mtf_rules):
    with st.container():
        cols = st.columns([1.0, 1.4, 0.9, 1.8, 1.1, 1.4, 0.9, 0.5])
        r["tf"] = cols[0].selectbox("Timeframe", TF_OPTIONS, index=TF_OPTIONS.index(r["tf"]), key=f"tf_{idx}")
        r["left_ind"] = cols[1].selectbox("Indicator A", IND_OPTIONS, index=IND_OPTIONS.index(r["left_ind"]), key=f"li_{idx}")
        r["left_period"] = cols[2].number_input("Period A", 1, 500, int(r["left_period"]), key=f"lp_{idx}")
        r["op"] = cols[3].selectbox("Condition", OP_OPTIONS, index=OP_OPTIONS.index(r["op"]), key=f"op_{idx}")

        if r["op"] == "Price Support On (Bounce / Touch)":
            r["right_mode"] = "Indicator"
            cols[4].text_input("Target", value="Support MA", disabled=True, key=f"rm_disp_{idx}")
        else:
            r["right_mode"] = cols[4].selectbox("Compare To", ["Indicator", "Fixed Value"], index=0 if r["right_mode"] == "Indicator" else 1, key=f"rm_{idx}")

        if r["right_mode"] == "Indicator":
            r["right_ind"] = cols[5].selectbox("Indicator B", IND_OPTIONS, index=IND_OPTIONS.index(r["right_ind"]), key=f"ri_{idx}")
            r["right_period"] = cols[6].number_input("Period B", 1, 500, int(r["right_period"]), key=f"rp_{idx}")
        else:
            r["fixed_val"] = cols[5].number_input("Value", -10000.0, 100000.0, float(r["fixed_val"]), key=f"fv_{idx}")
            cols[6].write("")

        if cols[7].button("❌", key=f"del_{idx}"):
            rules_to_remove.append(idx)

if rules_to_remove:
    for i in sorted(rules_to_remove, reverse=True):
        st.session_state.mtf_rules.pop(i)
    st.rerun()

discord_webhook = st.text_input("🔔 Discord Webhook URL (Optional)", type="password")
def fetch_tf_data(tickers, tf):
    if tf == "15m":
        return yf.download(tickers, period="1mo", interval="15m", group_by="ticker", threads=True, progress=False), False
    elif tf == "30m":
        return yf.download(tickers, period="1mo", interval="30m", group_by="ticker", threads=True, progress=False), False
    elif tf == "1h":
        return yf.download(tickers, period="3mo", interval="1h", group_by="ticker", threads=True, progress=False), False
    elif tf == "4h":
        return yf.download(tickers, period="6mo", interval="1h", group_by="ticker", threads=True, progress=False), True
    elif tf == "1d":
        return yf.download(tickers, period="2y", interval="1d", group_by="ticker", threads=True, progress=False), False
    else:
        return yf.download(tickers, period="5y", interval="1wk", group_by="ticker", threads=True, progress=False), False

def extract_sym_df(raw_data, sym, total_syms, resample_4h=False):
    if raw_data is None or raw_data.empty:
        return pd.DataFrame()
    if isinstance(raw_data.columns, pd.MultiIndex):
        if sym in raw_data.columns.get_level_values(0):
            df_s = raw_data[sym].copy()
        elif sym in raw_data.columns.get_level_values(1):
            df_s = raw_data.xs(sym, axis=1, level=1).copy()
        else:
            df_s = raw_data.copy()
            df_s.columns = df_s.columns.get_level_values(0)
    else:
        df_s = raw_data.copy()

    if isinstance(df_s.columns, pd.MultiIndex):
        df_s.columns = df_s.columns.get_level_values(0)
    if 'Close' not in df_s.columns:
        return pd.DataFrame()

    df_s = df_s.dropna(subset=['Close'])
    if resample_4h and not df_s.empty:
        agg_dict = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        df_s = df_s.resample("4h").agg(agg_dict).dropna()
    return df_s

target_list = list()
if active_view == "💱 Forex Pairs Screener":
    target_list.extend(FOREX_LIST)
elif active_view == "🪙 Commodities & Metals":
    target_list.extend(COMMODITY_LIST)
else:
    target_list.extend(all_us_tickers[:us_limit])

if custom_tickers.strip():
    target_list.extend([x.strip().upper() for x in custom_tickers.split(",") if x.strip()])
target_list = list(dict.fromkeys(target_list))

if st.button(f"🚀 Run Multi-Timeframe Scan ({len(target_list)} Assets)", type="primary"):
    if not st.session_state.mtf_rules:
        st.warning("Please add at least one condition rule above.")
    else:
        required_tfs = list(dict.fromkeys([r["tf"] for r in st.session_state.mtf_rules]))
        tf_data_cache = {}
        prog = st.progress(0)
        status = st.empty()

        for idx_tf, tf in enumerate(required_tfs):
            status.text(f"Fetching {tf} market data for {len(target_list)} assets...")
            raw, need_4h = fetch_tf_data(target_list, tf)
            tf_data_cache[tf] = (raw, need_4h)
            prog.progress((idx_tf + 1) / (len(required_tfs) + 1))

        status.text("Evaluating cross-timeframe rules...")
        matched_rows = list()
        for sym in target_list:
            all_passed = True
            row_info = {"Ticker": sym}

            for r_idx, rule in enumerate(st.session_state.mtf_rules):
                tf = rule["tf"]
                raw_d, need_4h = tf_data_cache[tf]
                df_sym = extract_sym_df(raw_d, sym, len(target_list), need_4h)
                if df_sym.empty:
                    all_passed = False
                    break

                if "Last Price" not in row_info:
                    row_info["Last Price"] = round(float(df_sym['Close'].iloc[-1]), 5)

                passed, detail = check_single_rule(df_sym, rule)
                if not passed:
                    all_passed = False
                    break
                col_label = f"[{tf}] {rule['left_ind']}({rule['left_period']}) {rule['op']}"
                row_info[col_label] = detail

            if all_passed:
                matched_rows.append(row_info)

        prog.progress(1.0)
        status.empty()
        prog.empty()

        if matched_rows:
            st.session_state['mtf_results'] = pd.DataFrame(matched_rows)
            st.success(f"🎉 Found {len(matched_rows)} assets matching ALL {len(st.session_state.mtf_rules)} cross-timeframe rules!")
        else:
            st.session_state['mtf_results'] = pd.DataFrame()
            st.warning("No assets matched all cross-timeframe rules simultaneously.")

if 'mtf_results' in st.session_state and not st.session_state['mtf_results'].empty:
    res_df = st.session_state['mtf_results']
    matched_tickers = res_df['Ticker'].tolist()

    top_bar1, top_bar2, top_bar3 = st.columns([2, 2.5, 1.5])
    with top_bar1:
        chart_tf = st.radio("Chart Timeframe (All Charts)", ["15m", "30m", "1h", "4h", "1d"], index=0, horizontal=True)
    with top_bar2:
        show_mas = st.multiselect("Overlay Moving Averages", ["EMA 18", "EMA 50", "SMA 50", "SMA 200"], default=["EMA 18", "EMA 50", "SMA 200"])
    with top_bar3:
        cols_per_row = st.selectbox("Charts per Row", [1, 2], index=1)

    act_c1, act_c2, _ = st.columns([1.2, 1.2, 4])
    with act_c1:
        csv_data = res_df.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download CSV", data=csv_data, file_name="mtf_screener_results.csv", mime="text/csv")
    with act_c2:
        if st.button("📨 Send to Discord"):
            if not discord_webhook:
                st.warning("Please enter Discord Webhook URL above.")
            else:
                lines = [f"🚨 **Multi-Timeframe Screener Alert ({active_view})** - {len(res_df)} matches:"]
                for _, r in res_df.head(25).iterrows():
                    lines.append(f"• **{r['Ticker']}** | Price: `{r['Last Price']}`")
                resp = requests.post(discord_webhook, json={"content": "\n".join(lines)})
                if resp.status_code in (200, 204):
                    st.success("✅ Sent to Discord!")
                else:
                    st.error(f"❌ Discord Error: {resp.status_code}")

    st.markdown("---")

    # Batch download chart data for all matched tickers at once
    raw_all_charts, need_4h_all = fetch_tf_data(matched_tickers, chart_tf)

    for i in range(0, len(matched_tickers), cols_per_row):
        row_cols = st.columns(cols_per_row)
        for j in range(cols_per_row):
            if i + j >= len(matched_tickers):
                break
            sym = matched_tickers[i + j]
            row_record = res_df[res_df['Ticker'] == sym].iloc[0]
            df_c = extract_sym_df(raw_all_charts, sym, len(matched_tickers), need_4h_all)

            with row_cols[j]:
                if not df_c.empty:
                    df_plot = df_c.tail(100).copy()
                    fig_candle = go.Figure()
                    fig_candle.add_trace(go.Candlestick(
                        x=df_plot.index,
                        open=df_plot['Open'],
                        high=df_plot['High'],
                        low=df_plot['Low'],
                        close=df_plot['Close'],
                        increasing_line_color="#089981",
                        decreasing_line_color="#F23645",
                        name=sym
                    ))

                    ma_styles = {
                        "EMA 18": (df_c['Close'].ewm(span=18, adjust=False).mean(), "#2962FF"),
                        "EMA 50": (df_c['Close'].ewm(span=50, adjust=False).mean(), "#FF9800"),
                        "SMA 50": (df_c['Close'].rolling(50).mean(), "#E040FB"),
                        "SMA 200": (df_c['Close'].rolling(200).mean(), "#FFFFFF"),
                    }
                    for ma_name in show_mas:
                        series_ma, color_ma = ma_styles[ma_name]
                        fig_candle.add_trace(go.Scatter(
                            x=df_plot.index,
                            y=series_ma.reindex(df_plot.index),
                            mode="lines",
                            name=ma_name,
                            line=dict(color=color_ma, width=1.5)
                        ))

                    last_close = float(df_plot['Close'].iloc[-1])
                    fig_candle.add_hline(y=last_close, line_dash="dot", line_color="#F23645", annotation_text=f"{last_close:.5f}")

                    fig_candle.update_layout(
                        title=f"{sym} · {chart_tf} (Last: {row_record['Last Price']})",
                        height=420,
                        xaxis_rangeslider_visible=False,
                        xaxis=dict(type="category", nticks=8, showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
                        yaxis=dict(side="right", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
                        plot_bgcolor="#131722",
                        paper_bgcolor="#131722",
                        font=dict(color="#D1D4DC"),
                        margin=dict(l=10, r=55, t=40, b=20),
                        hovermode="x unified"
                    )
                    st.plotly_chart(fig_candle, use_container_width=True, key=f"chart_{sym}_{chart_tf}")
                else:
                    st.warning(f"No chart data available for {sym} on {chart_tf}.")

if auto_refresh:
    time.sleep(60)
    get_live_csm_data.clear()
    st.rerun()
