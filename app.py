import io
import json
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplfinance as mpf

st.set_page_config(page_title="Multi-Timeframe Pro Screener", layout="wide")
st.title("📊 Multi-Asset & Multi-Timeframe Pro Screener")
st.caption("Live Currency Strength Meter (M15/H1/H4/D1) · Cross-Timeframe Screener · TradingView Charts")
st.markdown("---")

CURRENCIES = ["EUR", "USD", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF"]
CURRENCY_COLORS = {
    "EUR": "#2962FF", "USD": "#F23645", "GBP": "#00BCD4", "JPY": "#E040FB",
    "AUD": "#FF9800", "NZD": "#9C27B0", "CAD": "#4CAF50", "CHF": "#81C784"
}
STRENGTH_PAIRS = [
    "EURUSD=X", "GBPUSD=X", "AUDUSD=X", "NZDUSD=X", "USDCAD=X", "USDCHF=X", "USDJPY=X",
    "EURGBP=X", "EURJPY=X", "EURCHF=X", "EURAUD=X", "EURCAD=X", "EURNZD=X",
    "GBPJPY=X", "GBPCHF=X", "GBPAUD=X", "GBPCAD=X", "GBPNZD=X",
    "AUDJPY=X", "AUDCAD=X", "AUDCHF=X", "AUDNZD=X",
    "NZDJPY=X", "NZDCAD=X", "NZDCHF=X", "CADJPY=X", "CADCHF=X", "CHFJPY=X"
]
FOREX_LIST = STRENGTH_PAIRS[:]
COMMODITY_LIST = ["GC=F", "SI=F", "CL=F", "BZ=F", "HG=F", "NG=F", "PL=F", "PA=F", "ZC=F", "ZW=F", "ZS=F"]


@st.cache_data(ttl=86400)
def get_all_us_stocks():
    try:
        headers = {"User-Agent": "MarketScreenerApp/1.0 (contact@example.com)"}
        url = "https://sec.gov"
        res = requests.get(url, headers=headers, timeout=10)
        tickers = [v["ticker"].replace(".", "-") for v in res.json().values() if v["ticker"].isalpha() or "." in v["ticker"]]
        return list(dict.fromkeys(tickers))
    except Exception:
        return ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "BRK-B", "AVGO", "JPM"]


def calc_rsi_series(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100 - (100 / (1 + (gain / loss)))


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
                c15 = df_15m[pair]["Close"].dropna()
                if len(c15) > 30:
                    r15 = calc_rsi_series(c15, 14).dropna()
                    if len(r15) >= 40:
                        v = float(r15.iloc[-1])
                        tf_scores[base]["M15"].append(v)
                        tf_scores[quote]["M15"].append(100.0 - v)
                        hist_curves["M15"][base].append(r15.iloc[-48:])
                        hist_curves["M15"][quote].append(100.0 - r15.iloc[-48:])

            if pair in df_1h.columns.get_level_values(0):
                c1h = df_1h[pair]["Close"].dropna()
                for tf_name, ser, bars in [("H1", c1h, 48), ("H4", c1h.resample("4h").last().dropna(), 40), ("D1", c1h.resample("1D").last().dropna(), 30)]:
                    if len(ser) > 16:
                        r = calc_rsi_series(ser, 14).dropna()
                        if len(r) >= 20:
                            v = float(r.iloc[-1])
                            tf_scores[base][tf_name].append(v)
                            tf_scores[quote][tf_name].append(100.0 - v)
                            hist_curves[tf_name][base].append(r.iloc[-bars:])
                            hist_curves[tf_name][quote].append(100.0 - r.iloc[-bars:])

        rows = [{"Currency": c, **{tf: round(np.mean(tf_scores[c][tf]), 2) if tf_scores[c][tf] else 50.0 for tf in ["M15", "H1", "H4", "D1"]}} for c in CURRENCIES]
        curve_dfs = {tf: pd.DataFrame({c: pd.concat(hist_curves[tf][c], axis=1).mean(axis=1).round(2) for c in CURRENCIES if hist_curves[tf][c]}).dropna() for tf in ["M15", "H1", "H4", "D1"]}
        return pd.DataFrame(rows).set_index("Currency"), curve_dfs
    except Exception:
        return pd.DataFrame(), {}


def build_csm_figure(df_ac):
    fig_csm = go.Figure()
    last_ts, first_ts = df_ac.index[-1], df_ac.index[0]
    span = last_ts - first_ts
    sorted_c = sorted({c: float(df_ac[c].iloc[-1]) for c in CURRENCIES if c in df_ac.columns}.items(), key=lambda x: x[1], reverse=True)
    prev_y = 999.0
    for c, val in sorted_c:
        adj_y = min(val, prev_y - 2.6)
        prev_y = adj_y
        clr = CURRENCY_COLORS.get(c, "#FFFFFF")
        fig_csm.add_trace(go.Scatter(x=df_ac.index, y=df_ac[c], mode="lines", name=f"{c} {val:.2f}", line=dict(color=clr, width=2.2)))
        fig_csm.add_annotation(x=last_ts + span * 0.015, y=adj_y, text=f"<b>{c} {val:.2f}</b>", showarrow=False, xanchor="left", font=dict(color=clr, size=12))
    fig_csm.update_layout(height=330, margin=dict(l=10, r=95, t=10, b=20), xaxis=dict(range=[first_ts, last_ts + span * 0.16], showgrid=True, gridcolor="rgba(255,255,255,0.08)"), yaxis=dict(range=[20, 80], showgrid=True, gridcolor="rgba(255,255,255,0.08)"), showlegend=False, plot_bgcolor="#131722", paper_bgcolor="#131722", font=dict(color="#D1D4DC"), hovermode="x unified")
    return fig_csm


def build_csm_discord_snapshot(df_mat, df_ac, tf_label):
    fig, (ax_tbl, ax_line) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.8]}, facecolor="#131722")
    fig.suptitle(f"Currency Strength Meter (M15 · H1 · H4 · D1) | Curve: {tf_label}", color="white", fontsize=13, fontweight="bold")

    ax_tbl.axis("off")
    cell_text = [[idx] + [f"{df_mat.loc[idx, c]:.2f}" for c in ["M15", "H1", "H4", "D1"]] for idx in df_mat.index]
    cell_colors = list()
    for idx in df_mat.index:
        row_c = ["#1e222d"]
        for c in ["M15", "H1", "H4", "D1"]:
            v = df_mat.loc[idx, c]
            row_c.append("#0d7a5f" if v >= 60 else ("#8c9e2a" if v >= 52 else ("#c28e1d" if v >= 45 else "#b81d38")))
        cell_colors.append(row_c)

    tbl = ax_tbl.table(cellText=cell_text, colLabels=["Currency", "M15", "H1", "H4", "D1"], cellColours=cell_colors, colColours=["#1e222d"] * 5, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.45)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#2a2e39")
        cell.get_text().set_color("white")
        if r == 0 or c == 0:
            cell.get_text().set_weight("bold")

    ax_line.set_facecolor("#131722")
    x_vals = np.arange(len(df_ac))
    sorted_c = sorted({c: float(df_ac[c].iloc[-1]) for c in CURRENCIES if c in df_ac.columns}.items(), key=lambda x: x[1], reverse=True)
    prev_y = 999.0
    for c, val in sorted_c:
        clr = CURRENCY_COLORS.get(c, "#FFFFFF")
        ax_line.plot(x_vals, df_ac[c].values, color=clr, linewidth=2)
        adj_y = min(val, prev_y - 2.3)
        prev_y = adj_y
        ax_line.text(len(df_ac) - 0.5, adj_y, f" {c} {val:.2f}", color=clr, fontsize=9.5, fontweight="bold", va="center")

    ax_line.set_xlim(0, len(df_ac) + 7)
    ax_line.set_ylim(20, 80)
    ax_line.grid(True, color="#2a2e39", linestyle="--", linewidth=0.6)
    ax_line.tick_params(colors="#d1d4dc", labelsize=8)
    for spine in ax_line.spines.values():
        spine.set_color("#2a2e39")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=160, facecolor="#131722")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


csm_h1, csm_h2, csm_h3 = st.columns([3, 1, 1])
with csm_h1:
    st.subheader("⚡ Currency Strength Meter (M15 · H1 · H4 · D1)")
with csm_h2:
    auto_refresh = st.checkbox("🔴 Live Auto-Refresh (60s)", value=False)
with csm_h3:
    if st.button("🔄 Refresh Now"):
        get_live_csm_data.clear()

df_csm, curve_dfs = get_live_csm_data()
col_mat, col_chart = st.columns([1.05, 1.95])
with col_mat:
    st.markdown("**Strength Matrix (0 - 100)**")
    if not df_csm.empty:
        def style_csm(val):
            bg = "#0d7a5f" if val >= 60 else ("#8c9e2a" if val >= 52 else ("#c28e1d" if val >= 45 else "#b81d38"))
            return f"background-color: {bg}; color: white; font-weight: bold;"
        st.dataframe(df_csm.style.map(style_csm).format("{:.2f}"), use_container_width=True, height=345)

with col_chart:
    ch1, ch2 = st.columns([2, 1.5])
    ch1.markdown("**Currency Relative Strength Curve (0 - 100)**")
    sel_csm_tf = ch2.radio("Curve TF", ["M15", "H1", "H4", "D1"], index=1, horizontal=True, label_visibility="collapsed")
    df_ac = curve_dfs.get(sel_csm_tf, pd.DataFrame())
    if not df_ac.empty:
        st.plotly_chart(build_csm_figure(df_ac), use_container_width=True)

st.markdown("---")


def compute_ind(df, ind, period):
    c, h, l = df["Close"], df["High"], df["Low"]
    if ind == "Price (Close)":
        return c
    if ind == "EMA":
        return c.ewm(span=period, adjust=False).mean()
    if ind == "SMA":
        return c.rolling(window=period).mean()
    if ind == "RSI":
        return calc_rsi_series(c, period)
    if ind == "MACD Line":
        return c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    if ind == "MACD Signal":
        return (c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()).ewm(span=9, adjust=False).mean()
    if ind == "MACD Hist":
        m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        return m - m.ewm(span=9, adjust=False).mean()
    if ind == "BB Upper":
        return c.rolling(period).mean() + 2.0 * c.rolling(period).std()
    if ind == "BB Lower":
        return c.rolling(period).mean() - 2.0 * c.rolling(period).std()
    if ind == "ADX":
        pdm = np.where(h.diff().clip(lower=0) > (-l.diff()).clip(lower=0), h.diff().clip(lower=0), 0.0)
        mdm = np.where((-l.diff()).clip(lower=0) > h.diff().clip(lower=0), (-l.diff()).clip(lower=0), 0.0)
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        pdi = 100 * (pd.Series(pdm, index=df.index).ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr)
        mdi = 100 * (pd.Series(mdm, index=df.index).ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr)
        return ((abs(pdi - mdi) / (pdi + mdi)) * 100).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return c


def check_rule(df, r):
    sl = compute_ind(df, r["left_ind"], r["left_period"]).dropna()
    if len(sl) < 3:
        return False, None
    cl, pl = float(sl.iloc[-1]), float(sl.iloc[-2])
    if r["op"] == "Price Support On (Bounce / Touch)":
        sma = compute_ind(df, r["right_ind"], r["right_period"]).dropna()
        if len(sma) < 3:
            return False, None
        mv, cc, clo = float(sma.iloc[-1]), float(df["Close"].iloc[-1]), float(df["Low"].iloc[-1])
        ok = (clo <= mv * 1.0015 and cc >= mv) or (0.0 <= (cc - mv) / mv * 100 <= 0.35)
        return ok, round(mv, 5)
    if r["right_mode"] == "Fixed Value":
        t = float(r["fixed_val"])
        ops = {">": cl > t, "<": cl < t, "Crosses Above": pl <= t and cl > t, "Crosses Below": pl >= t and cl < t}
        return ops.get(r["op"], False), round(cl, 4)
    sr = compute_ind(df, r["right_ind"], r["right_period"]).dropna()
    if len(sr) < 3:
        return False, None
    cr, pr = float(sr.iloc[-1]), float(sr.iloc[-2])
    ops = {">": cl > cr, "<": cl < cr, "Crosses Above": pl <= pr and cl > cr, "Crosses Below": pl >= pr and cl < cr}
    return ops.get(r["op"], False), f"{round(cl, 5)} vs {round(cr, 5)}"


st.subheader("🎛️ Multi-Timeframe Custom Indicator Screener (AND Logic)")
active_view = st.radio("Active Market View:", ["💱 Forex Pairs Screener", "🪙 Commodities & Metals", "🇺🇸 US Stocks Screener"], horizontal=True)

cm1, cm2 = st.columns(2)
with cm1:
    if active_view == "🇺🇸 US Stocks Screener":
        all_us = get_all_us_stocks()
        us_limit = st.selectbox("US Stocks Scan Limit", [100, 300, 500, 1000], index=0)
    else:
        us_limit = 0
        all_us = []
        st.text_input("Selected Asset Pool", value=active_view, disabled=True)
with cm2:
    custom_tickers = st.text_input("Extra Custom Tickers (comma-separated)", placeholder="e.g., BTC-USD, XAUUSD=X, NVDA")

if "mtf_rules" not in st.session_state:
    st.session_state.mtf_rules = [
        {"tf": "15m", "left_ind": "Price (Close)", "left_period": 1, "op": "Price Support On (Bounce / Touch)", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
        {"tf": "15m", "left_ind": "EMA", "left_period": 50, "op": ">", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
        {"tf": "1h", "left_ind": "EMA", "left_period": 18, "op": ">", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 50, "fixed_val": 0.0},
        {"tf": "1h", "left_ind": "SMA", "left_period": 50, "op": ">", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    ]

b1, b2, _ = st.columns([1.2, 1.2, 4])
if b1.button("➕ Add Condition Rule"):
    st.session_state.mtf_rules.append({"tf": "1h", "left_ind": "RSI", "left_period": 14, "op": "<", "right_mode": "Fixed Value", "right_ind": "SMA", "right_period": 50, "fixed_val": 30.0})
if b2.button("🗑️ Clear All Rules"):
    st.session_state.mtf_rules = list()

IND_OPTS = ["Price (Close)", "EMA", "SMA", "RSI", "MACD Line", "MACD Signal", "MACD Hist", "BB Upper", "BB Lower", "ADX"]
TF_OPTS = ["15m", "1h", "4h", "1d", "1wk"]
OP_OPTS = [">", "<", "Crosses Above", "Crosses Below", "Price Support On (Bounce / Touch)"]

del_idx = list()
for idx, r in enumerate(st.session_state.mtf_rules):
    cols = st.columns([1.0, 1.4, 0.9, 1.8, 1.1, 1.4, 0.9, 0.5])
    r["tf"] = cols[0].selectbox("Timeframe", TF_OPTS, index=TF_OPTS.index(r["tf"]), key=f"tf_{idx}")
    r["left_ind"] = cols[1].selectbox("Indicator A", IND_OPTS, index=IND_OPTS.index(r["left_ind"]), key=f"li_{idx}")
    r["left_period"] = cols[2].number_input("Period A", 1, 500, int(r["left_period"]), key=f"lp_{idx}")
    r["op"] = cols[3].selectbox("Condition", OP_OPTS, index=OP_OPTS.index(r["op"]), key=f"op_{idx}")
    if r["op"] == "Price Support On (Bounce / Touch)":
        r["right_mode"] = "Indicator"
        cols[4].text_input("Target", value="Support MA", disabled=True, key=f"rmd_{idx}")
    else:
        r["right_mode"] = cols[4].selectbox("Compare To", ["Indicator", "Fixed Value"], index=0 if r["right_mode"] == "Indicator" else 1, key=f"rm_{idx}")
    if r["right_mode"] == "Indicator":
        r["right_ind"] = cols[5].selectbox("Indicator B", IND_OPTS, index=IND_OPTS.index(r["right_ind"]), key=f"ri_{idx}")
        r["right_period"] = cols[6].number_input("Period B", 1, 500, int(r["right_period"]), key=f"rp_{idx}")
    else:
        r["fixed_val"] = cols[5].number_input("Value", -10000.0, 100000.0, float(r["fixed_val"]), key=f"fv_{idx}")
    if cols[7].button("❌", key=f"del_{idx}"):
        del_idx.append(idx)

if del_idx:
    for i in sorted(del_idx, reverse=True):
        st.session_state.mtf_rules.pop(i)
    st.rerun()

discord_webhook = st.text_input("🔔 Discord Webhook URL (Optional Manual/Web Alert)", type="password")

target_list = FOREX_LIST[:] if active_view == "💱 Forex Pairs Screener" else (COMMODITY_LIST[:] if active_view == "🪙 Commodities & Metals" else all_us[:us_limit])
if custom_tickers.strip():
    target_list.extend([x.strip().upper() for x in custom_tickers.split(",") if x.strip()])
target_list = [t for t in dict.fromkeys(target_list) if "MYR" not in t.upper()]

auto_col1, auto_col2 = st.columns([2, 2])
with auto_col1:
    auto_scan_5m = st.checkbox("⏱️ Auto-Scan & Push CSM + 15m Chart (New Only)", value=False)
with auto_col2:
    run_manual = st.button(f"🚀 Run Multi-Timeframe Scan ({len(target_list)} Assets)", type="primary")


def fetch_tf_data(tickers, tf):
    p_map = {"15m": ("1mo", "15m", False), "30m": ("1mo", "30m", False), "1h": ("3mo", "1h", False), "4h": ("6mo", "1h", True), "1d": ("2y", "1d", False), "1wk": ("5y", "1wk", False)}
    p, iv, r4 = p_map.get(tf, ("3mo", "1h", False))
    return yf.download(tickers, period=p, interval=iv, group_by="ticker", threads=True, progress=False), r4


def extract_sym_df(raw, sym, resample_4h=False):
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        if sym in raw.columns.get_level_values(0):
            df_s = raw[sym].copy()
        elif sym in raw.columns.get_level_values(1):
            df_s = raw.xs(sym, axis=1, level=1).copy()
        else:
            df_s = raw.copy()
            df_s.columns = df_s.columns.get_level_values(0)
    else:
        df_s = raw.copy()
    if isinstance(df_s.columns, pd.MultiIndex):
        df_s.columns = df_s.columns.get_level_values(0)
    if "Close" not in df_s.columns:
        return pd.DataFrame()
    df_s = df_s.dropna(subset=["Close"])
    if resample_4h and not df_s.empty:
        df_s = df_s.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    return df_s


def build_candle_fig(sym, df_c, chart_tf, last_p, show_mas):
    df_p = df_c.tail(90).copy()
    clean_name = sym.replace("=X", "").replace("=F", "")
    fig = go.Figure(data=[go.Candlestick(x=df_p.index, open=df_p["Open"], high=df_p["High"], low=df_p["Low"], close=df_p["Close"], increasing_line_color="#089981", decreasing_line_color="#F23645", name=clean_name)])
    ma_map = {"EMA 18": (df_c["Close"].ewm(span=18, adjust=False).mean(), "#2962FF"), "EMA 50": (df_c["Close"].ewm(span=50, adjust=False).mean(), "#FF9800"), "SMA 50": (df_c["Close"].rolling(50).mean(), "#E040FB"), "SMA 200": (df_c["Close"].rolling(200).mean(), "#FFFFFF")}
    for m in show_mas:
        fig.add_trace(go.Scatter(x=df_p.index, y=ma_map[m][0].reindex(df_p.index), mode="lines", name=m, line=dict(color=ma_map[m][1], width=1.5)))
    lc = float(df_p["Close"].iloc[-1])
    fig.add_hline(y=lc, line_dash="dot", line_color="#F23645", annotation_text=f"{lc:.5f}")
    fig.update_layout(title=f"{clean_name} · {chart_tf} (Last: {last_p})", height=400, xaxis_rangeslider_visible=False, xaxis=dict(type="category", nticks=8, showgrid=True, gridcolor="rgba(255,255,255,0.06)"), yaxis=dict(side="right", showgrid=True, gridcolor="rgba(255,255,255,0.06)"), plot_bgcolor="#131722", paper_bgcolor="#131722", font=dict(color="#D1D4DC"), margin=dict(l=10, r=55, t=40, b=20), hovermode="x unified")
    return fig


def render_mpf_candle_png(sym, df_c, tf_label, last_p, mas_to_show):
    df_p = df_c.tail(80).copy()
    clean_name = sym.replace("=X", "").replace("=F", "")
    add_plots = list()
    ma_defs = {
        "EMA 18": (df_c["Close"].ewm(span=18, adjust=False).mean(), "#2962FF"),
        "EMA 50": (df_c["Close"].ewm(span=50, adjust=False).mean(), "#FF9800"),
        "SMA 50": (df_c["Close"].rolling(50).mean(), "#E040FB"),
        "SMA 200": (df_c["Close"].rolling(200).mean(), "#FFFFFF"),
    }
    for m in mas_to_show:
        if m in ma_defs:
            ser, clr = ma_defs[m]
            aligned = ser.reindex(df_p.index)
            if aligned.notna().sum() > 2:
                add_plots.append(mpf.make_addplot(aligned, color=clr, width=1.2))

    mc = mpf.make_marketcolors(up="#089981", down="#F23645", edge="inherit", wick="inherit", volume="in")
    s = mpf.make_mpf_style(base_mpf_style="nightclouds", marketcolors=mc, facecolor="#131722", figcolor="#131722", gridcolor="#2a2e39")

    buf = io.BytesIO()
    kwargs = dict(type="candle", style=s, title=f"{clean_name} · {tf_label} (Last: {last_p})", ylabel="", figsize=(9, 4.5), tight_layout=True, savefig=dict(fname=buf, dpi=150, facecolor="#131722"))
    if add_plots:
        kwargs["addplot"] = add_plots
    mpf.plot(df_p, **kwargs)
    plt.close("all")
    buf.seek(0)
    return buf.getvalue()


def push_visual_report_to_discord(webhook_url, items_to_send, mas_to_show=None):
    if not webhook_url or not webhook_url.strip() or not items_to_send:
        return
    webhook_url = webhook_url.strip()
    if mas_to_show is None:
        mas_to_show = ["EMA 18", "EMA 50", "SMA 200"]

    sig_key = "|".join([f"{x['Ticker']}:{x['Last Price']}" for x in items_to_send[:15]])
    now_ts = time.time()
    last_push = st.session_state.get("_last_discord_push", ("", 0.0))
    if last_push[0] == sig_key and (now_ts - last_push[1]) < 60:
        return
    st.session_state["_last_discord_push"] = (sig_key, now_ts)

    lines = [f"• **{x['Ticker']}** | Price: `{x['Last Price']}`" for x in items_to_send[:15]]
    requests.post(webhook_url, json={"content": "🚨 **Screener Signal (New Matches):**\n" + "\n".join(lines)}, timeout=20)
    time.sleep(0.5)

    try:
        if not df_csm.empty and not df_ac.empty:
            csm_png = build_csm_discord_snapshot(df_csm, df_ac, sel_csm_tf)
            header_payload = {"content": f"📊 **Currency Strength Meter ({sel_csm_tf})** · Matches: **{len(items_to_send)}**"}
            requests.post(webhook_url, data={"payload_json": json.dumps(header_payload)}, files={"file": ("csm_meter.png", csm_png, "image/png")}, timeout=30)
            time.sleep(0.7)
    except Exception as e:
        st.error(f"CSM Image Error: {e}")

    tickers_batch = [x["Ticker"] for x in items_to_send[:15]]
    raw_15m, _ = fetch_tf_data(tickers_batch, "15m")

    for item in items_to_send[:15]:
        sym = item["Ticker"]
        clean_name = sym.replace("=X", "").replace("=F", "")
        df_15 = extract_sym_df(raw_15m, sym, False)
        try:
            msg_payload = {"content": f"🎯 **{clean_name}** (`{sym}`) | Last Price: `{item['Last Price']}` · Attached: `15m` Chart"}
            if not df_15.empty:
                png_15 = render_mpf_candle_png(sym, df_15, "15m", item["Last Price"], mas_to_show)
                requests.post(
                    webhook_url,
                    data={"payload_json": json.dumps(msg_payload)},
                    files={"file": (f"{clean_name}_15m.png", png_15, "image/png")},
                    timeout=30,
                )
            else:
                requests.post(webhook_url, json=msg_payload, timeout=20)
            time.sleep(0.7)
        except Exception as e:
            st.error(f"Chart Error ({clean_name}): {e}")


def execute_scan_and_alert(is_auto=False):
    if not st.session_state.mtf_rules:
        st.warning("Please add at least one condition rule above.")
        return
    req_tfs = list(dict.fromkeys([r["tf"] for r in st.session_state.mtf_rules]))
    tf_cache = {}
    prog, status = st.progress(0), st.empty()
    for i, tf in enumerate(req_tfs):
        status.text(f"Fetching {tf} data for {len(target_list)} assets...")
        tf_cache[tf] = fetch_tf_data(target_list, tf)
        prog.progress((i + 1) / (len(req_tfs) + 1))

    matched = list()
    for sym in target_list:
        ok_all, info = True, {"Ticker": sym}
        for rule in st.session_state.mtf_rules:
            raw_d, n4h = tf_cache[rule["tf"]]
            dfs = extract_sym_df(raw_d, sym, n4h)
            if dfs.empty:
                ok_all = False
                break
            if "Last Price" not in info:
                info["Last Price"] = round(float(dfs["Close"].iloc[-1]), 5)
                info["Bar Time"] = str(dfs.index[-1])
            passed, _ = check_rule(dfs, rule)
            if not passed:
                ok_all = False
                break
        if ok_all:
            matched.append(info)

    prog.empty()
    status.empty()
    st.session_state["mtf_results"] = pd.DataFrame(matched) if matched else pd.DataFrame()

    if is_auto and matched and discord_webhook and discord_webhook.strip():
        if "active_pushed_tickers" not in st.session_state:
            st.session_state["active_pushed_tickers"] = set()
        current_tickers = {item["Ticker"] for item in matched}
        new_hits = [item for item in matched if item["Ticker"] not in st.session_state["active_pushed_tickers"]]
        st.session_state["active_pushed_tickers"] = current_tickers
        if new_hits:
            with st.spinner("Rendering CSM + 15m Charts and sending new matches to Discord..."):
                push_visual_report_to_discord(discord_webhook, new_hits)
            st.toast(f"📨 Sent CSM + {len(new_hits)} new products (15m chart) to Discord!")


if run_manual or auto_scan_5m:
    execute_scan_and_alert(is_auto=auto_scan_5m)


@st.cache_data(ttl=60)
def get_cached_charts(tickers_tuple, tf):
    return fetch_tf_data(list(tickers_tuple), tf)


if "mtf_results" in st.session_state and not st.session_state["mtf_results"].empty:
    res_df = st.session_state["mtf_results"]
    matched_tickers = res_df["Ticker"].tolist()
    st.success(f"🎉 Found {len(matched_tickers)} matching assets! (Last updated: {time.strftime('%H:%M:%S')})")

    tb1, tb2, tb3 = st.columns([2, 2.5, 1.5])
    chart_tf = tb1.radio("Chart Timeframe", ["15m", "30m", "1h", "4h", "1d"], index=0, horizontal=True)
    show_mas = tb2.multiselect("Moving Averages", ["EMA 18", "EMA 50", "SMA 50", "SMA 200"], default=["EMA 18", "EMA 50", "SMA 200"])
    cols_per_row = tb3.selectbox("Charts per Row", [1, 2], index=1)

    ac1, ac2, ac3 = st.columns([1.2, 1.6, 3.2])
    ac1.download_button("📥 Download CSV", data=res_df.to_csv(index=False).encode("utf-8"), file_name="screener_results.csv", mime="text/csv")
    if ac2.button("📨 Send CSM + 15m Charts to Discord"):
        if not discord_webhook or not discord_webhook.strip():
            st.warning("Enter Discord Webhook URL above.")
        else:
            with st.spinner("Generating CSM + 15m Chart images for Discord..."):
                push_visual_report_to_discord(discord_webhook, res_df.to_dict("records"), mas_to_show=show_mas)
            st.success("✅ Sent Currency Strength Meter + 15m Charts!")
    max_charts = ac3.slider("Max Charts to Render", 2, 30, min(12, max(2, len(matched_tickers))))

    st.markdown("---")
    disp_tickers = matched_tickers[:max_charts]
    raw_charts, n4h_charts = get_cached_charts(tuple(disp_tickers), chart_tf)
    rows = [disp_tickers[i:i + cols_per_row] for i in range(0, len(disp_tickers), cols_per_row)]
    for row_syms in rows:
        grid_cols = st.columns(cols_per_row)
        for idx, sym in enumerate(row_syms):
            df_c = extract_sym_df(raw_charts, sym, n4h_charts)
            with grid_cols[idx]:
                if not df_c.empty:
                    last_p = round(float(df_c["Close"].iloc[-1]), 5)
                    st.plotly_chart(build_candle_fig(sym, df_c, chart_tf, last_p, show_mas), use_container_width=True)
                else:
                    st.info(f"No {chart_tf} chart data for {sym}")

if auto_scan_5m:
    time.sleep(300)
    st.rerun()
elif auto_refresh:
    time.sleep(60)
    st.rerun()
