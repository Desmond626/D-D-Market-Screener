import io
import json
import os
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplfinance as mpf

# ================= 基础配置 =================
MYT_TZ = ZoneInfo("Asia/Kuala_Lumpur")
STATE_FILE = "push_state.json"

S1_WEBHOOK = os.environ.get("DISCORD_SCREENER1_WEBHOOK", "").strip()
S2_WEBHOOK = os.environ.get("DISCORD_SCREENER2_WEBHOOK", "").strip()
ECO_WEBHOOK = os.environ.get("DISCORD_ECO_WEBHOOK", "").strip()

CURRENCIES = ["EUR", "USD", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF"]
CURRENCY_COLORS = {
    "EUR": "#2962FF", "USD": "#F23645", "GBP": "#00BCD4", "JPY": "#E040FB",
    "AUD": "#FF9800", "NZD": "#9C27B0", "CAD": "#4CAF50", "CHF": "#81C784"
}
FLAG_MAP = {
    "USD": "🇺🇸", "EUR": "🇪🇺", "GBP": "🇬🇧", "JPY": "🇯🇵",
    "AUD": "🇦🇺", "NZD": "🇳🇿", "CAD": "🇨🇦", "CHF": "🇨🇭", "CNY": "🇨🇳"
}
FOREX_LIST = [
    "EURUSD=X", "GBPUSD=X", "AUDUSD=X", "NZDUSD=X", "USDCAD=X", "USDCHF=X", "USDJPY=X",
    "EURGBP=X", "EURJPY=X", "EURCHF=X", "EURAUD=X", "EURCAD=X", "EURNZD=X",
    "GBPJPY=X", "GBPCHF=X", "GBPAUD=X", "GBPCAD=X", "GBPNZD=X",
    "AUDJPY=X", "AUDCAD=X", "AUDCHF=X", "AUDNZD=X",
    "NZDJPY=X", "NZDCAD=X", "NZDCHF=X", "CADJPY=X", "CADCHF=X", "CHFJPY=X"
]
MA_OPTS = ["EMA 6", "EMA 18", "EMA 20", "EMA 50", "SMA 200"]

# 财经新闻推送级别：Medium, High, Holiday
ALLOWED_ECO_IMPACTS = {"medium", "high", "holiday"}

# ================= 与 app.py 完全一致的默认筛选规则 =================
DEFAULT_LONG_RULES_1 = [
    {"tf": "15m", "left_ind": "EMA", "left_period": 50, "op": ">", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "15m", "left_ind": "Price (Close)", "left_period": 1, "op": "Price Support On (Bounce / Touch)", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "15m", "left_ind": "Price (Close)", "left_period": 2, "op": "Previously Tested Support", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 6, "op": ">", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 18, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 18, "op": ">", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "Price (Close)", "left_period": 1, "op": "Price Support On (Bounce / Touch)", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 6, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "Price (Close)", "left_period": 1, "op": "Price Support On (Bounce / Touch)", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 18, "fixed_val": 0.0},
]

DEFAULT_SHORT_RULES_1 = [
    {"tf": "15m", "left_ind": "EMA", "left_period": 50, "op": "<", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "15m", "left_ind": "Price (Close)", "left_period": 1, "op": "Rejected by Resistance", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "15m", "left_ind": "Price (Close)", "left_period": 2, "op": "Previously Tested Support", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 6, "op": "<", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 18, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 18, "op": "<", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "Price (Close)", "left_period": 1, "op": "Rejected on EMA 6 / EMA 18", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 6, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "Price (Close)", "left_period": 1, "op": "Rejected on EMA 6 / EMA 18", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 18, "fixed_val": 0.0},
]

DEFAULT_LONG_RULES_2 = [
    {"tf": "30m", "left_ind": "EMA", "left_period": 50, "op": ">", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "30m", "left_ind": "Price (Close)", "left_period": 1, "op": "Support on EMA 20", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "30m", "left_ind": "Price (Close)", "left_period": 1, "op": "Price Support On (Bounce / Touch)", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 6, "op": ">", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 20, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 20, "op": ">", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "Price (Close)", "left_period": 1, "op": "Support on EMA 20", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 20, "fixed_val": 0.0},
]

DEFAULT_SHORT_RULES_2 = [
    {"tf": "30m", "left_ind": "EMA", "left_period": 50, "op": "<", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "30m", "left_ind": "Price (Close)", "left_period": 1, "op": "Rejected by Resistance", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "30m", "left_ind": "Price (Close)", "left_period": 1, "op": "Previously Tested Resistance", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 6, "op": "<", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 20, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 20, "op": "<", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "Price (Close)", "left_period": 1, "op": "Rejected on EMA 20", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 20, "fixed_val": 0.0},
]


# ================= 状态读写（去重记忆） =================
def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "s1_sent_long": [], "s1_sent_short": [], "s1_last_30m_slot": "",
        "s2_sent_long": [], "s2_sent_short": [], "s2_last_30m_slot": "",
        "eco_sent": [],
    }


def save_state(state):
    state["eco_sent"] = state.get("eco_sent", [])[-300:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


# ================= 行情与指标工具 =================
def to_myt_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    dt_idx = pd.to_datetime(out.index)
    if getattr(dt_idx, "tz", None) is None:
        out.index = dt_idx.tz_localize("UTC").tz_convert(MYT_TZ)
    else:
        out.index = dt_idx.tz_convert(MYT_TZ)
    return out


def calc_rsi_series(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100 - (100 / (1 + (gain / loss)))


def fetch_tf_data(tickers, tf):
    p_map = {
        "15m": ("1mo", "15m", False),
        "30m": ("1mo", "30m", False),
        "1h": ("3mo", "1h", False),
        "4h": ("6mo", "1h", True),
        "1d": ("2y", "1d", False),
    }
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
    return to_myt_df(df_s)


def get_csm_data():
    df_15m = yf.download(FOREX_LIST, period="5d", interval="15m", group_by="ticker", threads=True, progress=False)
    df_1h = yf.download(FOREX_LIST, period="2mo", interval="1h", group_by="ticker", threads=True, progress=False)
    tf_scores = {c: {"M15": [], "H1": [], "H4": [], "D1": []} for c in CURRENCIES}
    hist_curves = {tf: {c: [] for c in CURRENCIES} for tf in ["M15", "H1", "H4", "D1"]}

    for pair in FOREX_LIST:
        base, quote = pair[:3], pair[3:6]
        if isinstance(df_15m.columns, pd.MultiIndex) and pair in df_15m.columns.get_level_values(0):
            c15 = to_myt_df(df_15m[pair])["Close"].dropna()
            if len(c15) > 30:
                r15 = calc_rsi_series(c15, 14).dropna()
                if len(r15) >= 40:
                    v = float(r15.iloc[-1])
                    tf_scores[base]["M15"].append(v)
                    tf_scores[quote]["M15"].append(100.0 - v)
                    hist_curves["M15"][base].append(r15.iloc[-48:])
                    hist_curves["M15"][quote].append(100.0 - r15.iloc[-48:])

        if isinstance(df_1h.columns, pd.MultiIndex) and pair in df_1h.columns.get_level_values(0):
            c1h = to_myt_df(df_1h[pair])["Close"].dropna()
            for tf_name, ser, bars in [
                ("H1", c1h, 48),
                ("H4", c1h.resample("4h").last().dropna(), 40),
                ("D1", c1h.resample("1D").last().dropna(), 30),
            ]:
                if len(ser) > 16:
                    r = calc_rsi_series(ser, 14).dropna()
                    if len(r) >= 20:
                        v = float(r.iloc[-1])
                        tf_scores[base][tf_name].append(v)
                        tf_scores[quote][tf_name].append(100.0 - v)
                        hist_curves[tf_name][base].append(r.iloc[-bars:])
                        hist_curves[tf_name][quote].append(100.0 - r.iloc[-bars:])

    rows = [
        {"Currency": c, **{tf: round(float(np.mean(tf_scores[c][tf])), 2) if tf_scores[c][tf] else 50.0 for tf in ["M15", "H1", "H4", "D1"]}}
        for c in CURRENCIES
    ]
    curve_dfs = {
        tf: pd.DataFrame({c: pd.concat(hist_curves[tf][c], axis=1).mean(axis=1).round(2) for c in CURRENCIES if hist_curves[tf][c]}).dropna()
        for tf in ["M15", "H1", "H4", "D1"]
    }
    return pd.DataFrame(rows).set_index("Currency"), curve_dfs


def build_csm_discord_snapshot(df_mat, df_ac, tf_label="H1"):
    df_plot = to_myt_df(df_ac)
    fig, (ax_tbl, ax_line) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.8]}, facecolor="#131722")
    fig.suptitle(f"Currency Strength Meter (M15 · H1 · H4 · D1) | Curve: {tf_label} · MYT", color="white", fontsize=13, fontweight="bold")
    ax_tbl.axis("off")
    cell_text = [[idx] + [f"{df_mat.loc[idx, c]:.2f}" for c in ["M15", "H1", "H4", "D1"]] for idx in df_mat.index]
    cell_colors = []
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
    for (_, _), cell in tbl.get_celld().items():
        cell.set_edgecolor("#2a2e39")
        cell.get_text().set_color("white")
    ax_line.set_facecolor("#131722")
    x_vals = np.arange(len(df_plot))
    sorted_c = sorted({c: float(df_plot[c].iloc[-1]) for c in CURRENCIES if c in df_plot.columns}.items(), key=lambda x: x[1], reverse=True)
    prev_y = 999.0
    for c, val in sorted_c:
        clr = CURRENCY_COLORS.get(c, "#FFFFFF")
        ax_line.plot(x_vals, df_plot[c].values, color=clr, linewidth=2)
        adj_y = min(val, prev_y - 2.3)
        prev_y = adj_y
        ax_line.text(len(df_plot) - 0.5, adj_y, f" {c} {val:.2f}", color=clr, fontsize=9.5, fontweight="bold", va="center")
    ax_line.set_xlim(0, len(df_plot) + 7)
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


def compute_ind(df, ind, period):
    c = df["Close"]
    if ind == "Price (Close)":
        return c
    if ind == "EMA":
        return c.ewm(span=period, adjust=False).mean()
    if ind == "SMA":
        return c.rolling(window=period).mean()
    if ind == "RSI":
        return calc_rsi_series(c, period)
    return c


def check_rule(df, r):
    sl = compute_ind(df, r["left_ind"], r["left_period"]).dropna()
    if len(sl) < 3:
        return False
    cl, pl = float(sl.iloc[-1]), float(sl.iloc[-2])
    op = r["op"]
    cc, ch, clo = float(df["Close"].iloc[-1]), float(df["High"].iloc[-1]), float(df["Low"].iloc[-1])

    if op == "Price Support On (Bounce / Touch)":
        sma = compute_ind(df, r["right_ind"], r["right_period"]).dropna()
        if len(sma) < 3:
            return False
        mv = float(sma.iloc[-1])
        return bool((clo <= mv * 1.0015 and cc >= mv) or (0.0 <= (cc - mv) / mv * 100 <= 0.35))

    if op == "Previously Tested Support":
        sma = compute_ind(df, r["right_ind"], r["right_period"]).dropna()
        if len(sma) < 10:
            return False
        win_l = df["Low"].iloc[-15:-1]
        win_m = sma.reindex(win_l.index).dropna()
        if win_m.empty:
            return False
        aligned_l = win_l.reindex(win_m.index)
        return bool(((aligned_l <= win_m * 1.002) & (df["Close"].reindex(win_m.index) >= win_m * 0.998)).any())

    if op == "Support on EMA 6 / EMA 18":
        e6 = df["Close"].ewm(span=6, adjust=False).mean()
        e18 = df["Close"].ewm(span=18, adjust=False).mean()
        m6, m18 = float(e6.iloc[-1]), float(e18.iloc[-1])
        ok6 = (clo <= m6 * 1.002 and cc >= m6 * 0.999) or (0.0 <= (cc - m6) / m6 * 100 <= 0.25)
        ok18 = (clo <= m18 * 1.002 and cc >= m18 * 0.999) or (0.0 <= (cc - m18) / m18 * 100 <= 0.25)
        return bool(ok6 or ok18)

    if op == "Support on EMA 20":
        e20 = df["Close"].ewm(span=20, adjust=False).mean()
        m20 = float(e20.iloc[-1])
        return bool((clo <= m20 * 1.002 and cc >= m20 * 0.999) or (0.0 <= (cc - m20) / m20 * 100 <= 0.25))

    if op == "Rejected by Resistance":
        sma = compute_ind(df, r["right_ind"], r["right_period"]).dropna()
        if len(sma) < 3:
            return False
        mv = float(sma.iloc[-1])
        return bool((ch >= mv * 0.9985 and cc <= mv * 1.001) or (-0.35 <= (cc - mv) / mv * 100 <= 0.0))

    if op == "Previously Tested Resistance":
        sma = compute_ind(df, r["right_ind"], r["right_period"]).dropna()
        if len(sma) < 10:
            return False
        win_h = df["High"].iloc[-15:-1]
        win_m = sma.reindex(win_h.index).dropna()
        if win_m.empty:
            return False
        aligned_h = win_h.reindex(win_m.index)
        return bool(((aligned_h >= win_m * 0.998) & (df["Close"].reindex(win_m.index) <= win_m * 1.002)).any())

    if op == "Rejected on EMA 6 / EMA 18":
        e6 = df["Close"].ewm(span=6, adjust=False).mean()
        e18 = df["Close"].ewm(span=18, adjust=False).mean()
        m6, m18 = float(e6.iloc[-1]), float(e18.iloc[-1])
        ok6 = (ch >= m6 * 0.998 and cc <= m6 * 1.001) or (-0.25 <= (cc - m6) / m6 * 100 <= 0.0)
        ok18 = (ch >= m18 * 0.998 and cc <= m18 * 1.001) or (-0.25 <= (cc - m18) / m18 * 100 <= 0.0)
        return bool(ok6 or ok18)

    if op == "Rejected on EMA 20":
        e20 = df["Close"].ewm(span=20, adjust=False).mean()
        m20 = float(e20.iloc[-1])
        return bool((ch >= m20 * 0.998 and cc <= m20 * 1.001) or (-0.25 <= (cc - m20) / m20 * 100 <= 0.0))

    if r["right_mode"] == "Fixed Value":
        t = float(r["fixed_val"])
        ops = {">": cl > t, "<": cl < t, "Crosses Above": pl <= t and cl > t, "Crosses Below": pl >= t and cl < t}
        return bool(ops.get(op, False))

    sr = compute_ind(df, r["right_ind"], r["right_period"]).dropna()
    if len(sr) < 3:
        return False
    cr, pr = float(sr.iloc[-1]), float(sr.iloc[-2])
    ops = {">": cl > cr, "<": cl < cr, "Crosses Above": pl <= pr and cl > cr, "Crosses Below": pl >= pr and cl < cr}
    return bool(ops.get(op, False))


def run_side_rules(rules_list, tf_cache):
    out = []
    for sym in FOREX_LIST:
        ok_all, info = True, {"Ticker": sym}
        for rule in rules_list:
            raw_d, n4h = tf_cache[rule["tf"]]
            dfs = extract_sym_df(raw_d, sym, n4h)
            if dfs.empty:
                ok_all = False
                break
            if "Last Price" not in info:
                info["Last Price"] = round(float(dfs["Close"].iloc[-1]), 5)
            if not check_rule(dfs, rule):
                ok_all = False
                break
        if ok_all:
            out.append(info)
    return out


def render_mpf_candle_png(sym, df_c, tf_label, last_p, side_tag, screener_num):
    df_p = to_myt_df(df_c).tail(80).copy()
    clean_name = sym.replace("=X", "")
    add_plots = []
    ma_defs = {
        "EMA 6": (df_p["Close"].ewm(span=6, adjust=False).mean(), "#00E5FF"),
        "EMA 18": (df_p["Close"].ewm(span=18, adjust=False).mean(), "#2962FF"),
        "EMA 20": (df_p["Close"].ewm(span=20, adjust=False).mean(), "#AB47BC"),
        "EMA 50": (df_p["Close"].ewm(span=50, adjust=False).mean(), "#FF9800"),
        "SMA 200": (df_p["Close"].rolling(200).mean(), "#FFFFFF"),
    }
    for m in MA_OPTS:
        ser, clr = ma_defs[m]
        if ser.notna().sum() > 2:
            add_plots.append(mpf.make_addplot(ser, color=clr, width=1.2))
    mc = mpf.make_marketcolors(up="#089981", down="#F23645", edge="inherit", wick="inherit", volume="in")
    s = mpf.make_mpf_style(base_mpf_style="nightclouds", marketcolors=mc, facecolor="#131722", figcolor="#131722", gridcolor="#2a2e39")
    buf = io.BytesIO()
    kwargs = dict(
        type="candle", style=s,
        title=f"[S{screener_num}·{side_tag}] {clean_name} · {tf_label} (Last: {last_p}) · MYT",
        ylabel="", figsize=(9, 4.5), tight_layout=True,
        savefig=dict(fname=buf, dpi=150, facecolor="#131722"),
    )
    if add_plots:
        kwargs["addplot"] = add_plots
    mpf.plot(df_p, **kwargs)
    plt.close("all")
    buf.seek(0)
    return buf.getvalue()


def push_discord_matches(webhook_url, screener_num, side_label, items, mode_label, slot_str, df_csm, df_ac, chart_tf, tf_cache):
    if not webhook_url or not items:
        return
    lines = [f"• **{x['Ticker']}** | Price: `{x['Last Price']}`" for x in items[:15]]
    requests.post(
        webhook_url,
        json={"content": f"🚨 **[Screener-{screener_num} · {side_label}] {mode_label} ({slot_str} MYT) · Chart: `{chart_tf}`:**\n" + "\n".join(lines)},
        timeout=20,
    )
    time.sleep(0.5)

    if not df_csm.empty and not df_ac.empty:
        csm_png = build_csm_discord_snapshot(df_csm, df_ac, "H1")
        requests.post(
            webhook_url,
            data={"payload_json": json.dumps({"content": f"📊 **Currency Strength Meter (H1) · S{screener_num}·{side_label} · {slot_str} MYT**"})},
            files={"file": ("csm_meter.png", csm_png, "image/png")},
            timeout=30,
        )
        time.sleep(0.6)

    raw_chart, n4h_chart = tf_cache[chart_tf]
    for item in items[:15]:
        sym = item["Ticker"]
        clean_name = sym.replace("=X", "")
        df_chart = extract_sym_df(raw_chart, sym, n4h_chart)
        if not df_chart.empty:
            lp = round(float(df_chart["Close"].iloc[-1]), 5)
            png_chart = render_mpf_candle_png(sym, df_chart, chart_tf, lp, side_label, screener_num)
            requests.post(
                webhook_url,
                data={"payload_json": json.dumps({"content": f"🎯 **[S{screener_num}·{side_label}] {clean_name}** | Last: `{lp}` · `{chart_tf}` · {slot_str} MYT"})},
                files={"file": (f"{clean_name}_{chart_tf}.png", png_chart, "image/png")},
                timeout=30,
            )
            time.sleep(0.6)


# ================= 财经新闻推送（TradingView 实时 Actual + Forex Factory 备用） =================
def fetch_economic_events():
    cur_utc = datetime.now(ZoneInfo("UTC"))
    start_dt = (cur_utc - timedelta(days=cur_utc.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    end_dt = start_dt + timedelta(days=7)

    tv_url = "https://economic-calendar.tradingview.com/events"
    params = {
        "from": start_dt.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "to": end_dt.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "countries": "US,EU,GB,JP,AU,NZ,CA,CH,CN",
    }
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Origin": "https://www.tradingview.com",
        "Referer": "https://www.tradingview.com/",
    }

    try:
        r = requests.get(tv_url, params=params, headers=headers, timeout=15)
        r.raise_for_status()
        raw_list = r.json().get("result", [])
        events = []
        imp_map = {-1: "low", 0: "medium", 1: "high"}
        for item in raw_list:
            date_str = item.get("date", "")
            try:
                dt_obj = datetime.fromisoformat(date_str.replace("Z", "+00:00")).astimezone(MYT_TZ)
            except Exception:
                continue

            unit = item.get("unit") or ""

            def _fmt(v):
                if v is None or v == "":
                    return "-"
                return f"{v}{unit}" if unit and not str(v).endswith(unit) else str(v)

            raw_imp = item.get("importance", -1)
            impact = imp_map.get(raw_imp, "low")
            title = item.get("title", "")
            if "holiday" in title.lower():
                impact = "holiday"

            events.append({
                "title": title,
                "country": item.get("currency") or item.get("country") or "ALL",
                "date_dt": dt_obj,
                "day_key": dt_obj.strftime("%Y-%m-%d"),
                "time_12h": dt_obj.strftime("%I:%M %p %d/%m"),
                "impact": impact,
                "forecast": _fmt(item.get("forecast")),
                "actual": _fmt(item.get("actual")),
                "previous": _fmt(item.get("previous")),
            })
        if events:
            events.sort(key=lambda x: x["date_dt"])
            return events
    except Exception as e:
        print(f"[ECO] TradingView fetch failed, fallback to Forex Factory: {e}")

    # 备用：Forex Factory JSON（仅排期/Forecast/Previous）
    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    r.raise_for_status()
    events = []
    for item in r.json():
        try:
            dt_obj = datetime.fromisoformat(item["date"].replace("Z", "+00:00")).astimezone(MYT_TZ)
        except Exception:
            continue
        events.append({
            "title": item.get("title", ""),
            "country": item.get("country", "ALL"),
            "date_dt": dt_obj,
            "day_key": dt_obj.strftime("%Y-%m-%d"),
            "time_12h": dt_obj.strftime("%I:%M %p %d/%m"),
            "impact": (item.get("impact") or "Low").lower(),
            "forecast": item.get("forecast") or "-",
            "actual": item.get("actual") or "-",
            "previous": item.get("previous") or "-",
        })
    events.sort(key=lambda x: x["date_dt"])
    return events


def run_eco_alerts(state, cur_dt):
    if not ECO_WEBHOOK:
        print("[ECO] No webhook configured, skipping.")
        return
    try:
        events = fetch_economic_events()
    except Exception as e:
        print(f"[ECO] fetch error: {e}")
        return

    sent_set = set(state.get("eco_sent", []))
    for e in events:
        if e["impact"] not in ALLOWED_ECO_IMPACTS:
            continue
        diff_min = (e["date_dt"] - cur_dt).total_seconds() / 60.0
        flag = FLAG_MAP.get(e["country"], "🌐")
        badge = {"high": "🔴 HIGH", "medium": "🟠 MEDIUM", "low": "🟢 LOW", "holiday": "🏝️ HOLIDAY"}.get(e["impact"], e["impact"].upper())

        # 发布前 30 / 15 / 5 分钟
        for bucket in (30, 15, 5):
            if (bucket - 4.0) <= diff_min <= (bucket + 1.5):
                key = f"{e['day_key']}|{e['title']}|{e['country']}|{bucket}"
                if key not in sent_set:
                    msg = (
                        f"⏰ **News Alert — In ~{int(round(diff_min))} Minutes**\n"
                        f"{badge} | {flag} **{e['country']}** — **{e['title']}**\n"
                        f"Time: `{e['time_12h']} MYT`\n"
                        f"Forecast: `{e['forecast']}` | Previous: `{e['previous']}` | Actual: `{e['actual']}`"
                    )
                    requests.post(ECO_WEBHOOK, json={"content": msg}, timeout=15)
                    sent_set.add(key)
                    time.sleep(0.4)

        # 发布当下 0 分钟（带 Actual；若数据延迟尚未出炉，最多等待至发布后 15 分钟）
        if -15.0 <= diff_min <= 0.8:
            key0 = f"{e['day_key']}|{e['title']}|{e['country']}|0"
            if key0 not in sent_set:
                has_actual = e["actual"] not in ("", "-", None)
                # 假日/讲话通常无 actual，直接发送；普通数据若暂无 actual 且未超过 12 分钟，先等下一轮
                if has_actual or e["impact"] == "holiday" or diff_min < -12.0:
                    msg0 = (
                        f"📢 **NEWS RELEASED NOW — Actual Result**\n"
                        f"{badge} | {flag} **{e['country']}** — **{e['title']}**\n"
                        f"Time: `{e['time_12h']} MYT`\n"
                        f"**Actual:** **`{e['actual']}`** | Forecast: `{e['forecast']}` | Previous: `{e['previous']}`"
                    )
                    requests.post(ECO_WEBHOOK, json={"content": msg0}, timeout=15)
                    sent_set.add(key0)
                    time.sleep(0.4)

    state["eco_sent"] = list(sent_set)


def process_screener(screener_num, prefix, webhook, long_rules, short_rules, chart_tf, slot_5m, slot_30m, state, tf_cache, df_csm, df_ac):
    if not webhook:
        print(f"[S{screener_num}] No webhook configured, skipping.")
        return

    long_res = run_side_rules(long_rules, tf_cache)
    short_res = run_side_rules(short_rules, tf_cache)
    cur_long_syms = {x["Ticker"] for x in long_res}
    cur_short_syms = {x["Ticker"] for x in short_res}

    prev_long = set(state.get(f"{prefix}_sent_long", []))
    prev_short = set(state.get(f"{prefix}_sent_short", []))
    last_30m = state.get(f"{prefix}_last_30m_slot", "")

    # 30 分钟整点推送全量（All Matches）
    if slot_30m != last_30m:
        print(f"[S{screener_num}] 30-Min All Matches triggered ({slot_30m})")
        if long_res:
            push_discord_matches(webhook, screener_num, "LONG", long_res, "30-Min All Matches", slot_30m, df_csm, df_ac, chart_tf, tf_cache)
        if short_res:
            push_discord_matches(webhook, screener_num, "SHORT", short_res, "30-Min All Matches", slot_30m, df_csm, df_ac, chart_tf, tf_cache)
        state[f"{prefix}_last_30m_slot"] = slot_30m
    else:
        # 5 分钟推送新增（New Matches Only）
        new_long = [x for x in long_res if x["Ticker"] not in prev_long]
        new_short = [x for x in short_res if x["Ticker"] not in prev_short]
        print(f"[S{screener_num}] 5-Min New Matches ({slot_5m}) -> LONG+{len(new_long)}, SHORT+{len(new_short)}")
        if new_long:
            push_discord_matches(webhook, screener_num, "LONG", new_long, "5-Min New Matches Only", slot_5m, df_csm, df_ac, chart_tf, tf_cache)
        if new_short:
            push_discord_matches(webhook, screener_num, "SHORT", new_short, "5-Min New Matches Only", slot_5m, df_csm, df_ac, chart_tf, tf_cache)

    state[f"{prefix}_sent_long"] = sorted(list(cur_long_syms))
    state[f"{prefix}_sent_short"] = sorted(list(cur_short_syms))


def main():
    cur_dt = datetime.now(MYT_TZ)
    slot_5m = cur_dt.strftime("%Y-%m-%d %H:") + f"{(cur_dt.minute // 5) * 5:02d}"
    slot_30m = cur_dt.strftime("%Y-%m-%d %H:") + f"{(cur_dt.minute // 30) * 30:02d}"
    print(f"=== Run at {cur_dt.strftime('%Y-%m-%d %H:%M:%S MYT')} | 5m={slot_5m} | 30m={slot_30m} ===")

    state = load_state()

    # 1. 财经新闻提醒（30 / 15 / 5 / 0 min Actual）
    run_eco_alerts(state, cur_dt)

    # 2. 拉取行情与强弱仪数据（S1 和 S2 共用一次拉取，更快）
    tf_cache = {
        "15m": fetch_tf_data(FOREX_LIST, "15m"),
        "30m": fetch_tf_data(FOREX_LIST, "30m"),
        "1h": fetch_tf_data(FOREX_LIST, "1h"),
    }
    df_csm, curve_dfs = get_csm_data()
    df_ac = curve_dfs.get("H1", pd.DataFrame())

    # 3. Screener 1（15m 图）
    process_screener(1, "s1", S1_WEBHOOK, DEFAULT_LONG_RULES_1, DEFAULT_SHORT_RULES_1, "15m", slot_5m, slot_30m, state, tf_cache, df_csm, df_ac)

    # 4. Screener 2（30m 图）
    process_screener(2, "s2", S2_WEBHOOK, DEFAULT_LONG_RULES_2, DEFAULT_SHORT_RULES_2, "30m", slot_5m, slot_30m, state, tf_cache, df_csm, df_ac)

    save_state(state)
    print("=== Done ===")


if __name__ == "__main__":
    main()
