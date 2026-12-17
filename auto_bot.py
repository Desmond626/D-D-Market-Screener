import io
import json
import os
import time
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplfinance as mpf

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK")
STATE_FILE = "sent_signals.json"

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
PAIRS = [
    "EURUSD=X", "USDJPY=X", "GBPUSD=X", "AUDUSD=X", "USDCAD=X",
    "USDCHF=X", "NZDUSD=X", "EURJPY=X", "GBPJPY=X", "EURGBP=X",
    "AUDJPY=X", "EURAUD=X", "EURCAD=X", "EURCHF=X", "EURNZD=X",
    "GBPAUD=X", "GBPCAD=X", "GBPCHF=X", "GBPNZD=X", "AUDCAD=X",
    "AUDCHF=X", "AUDNZD=X", "NZDCAD=X", "NZDCHF=X", "NZDJPY=X",
    "CADJPY=X", "CADCHF=X", "CHFJPY=X", "GC=F", "CL=F"
]


def load_sent_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return set(data.get("active_symbols", []))
        except Exception:
            return set()
    return set()


def save_sent_state(active_symbols):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump({"active_symbols": sorted(list(active_symbols))}, f, indent=2)


def calc_rsi_series(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100 - (100 / (1 + (gain / loss)))


def get_csm_data():
    df_15m = yf.download(STRENGTH_PAIRS, period="5d", interval="15m", group_by="ticker", threads=True, progress=False)
    df_1h = yf.download(STRENGTH_PAIRS, period="2mo", interval="1h", group_by="ticker", threads=True, progress=False)
    tf_scores = {c: {"M15": [], "H1": [], "H4": [], "D1": []} for c in CURRENCIES}
    hist_m15 = {c: [] for c in CURRENCIES}

    for pair in STRENGTH_PAIRS:
        base, quote = pair[:3], pair[3:6]
        if isinstance(df_15m.columns, pd.MultiIndex) and pair in df_15m.columns.get_level_values(0):
            c15 = df_15m[pair]["Close"].dropna()
            if len(c15) > 30:
                r15 = calc_rsi_series(c15, 14).dropna()
                if len(r15) >= 48:
                    v = float(r15.iloc[-1])
                    tf_scores[base]["M15"].append(v)
                    tf_scores[quote]["M15"].append(100.0 - v)
                    hist_m15[base].append(r15.iloc[-48:])
                    hist_m15[quote].append(100.0 - r15.iloc[-48:])

        if isinstance(df_1h.columns, pd.MultiIndex) and pair in df_1h.columns.get_level_values(0):
            c1h = df_1h[pair]["Close"].dropna()
            for tf_name, ser in [("H1", c1h), ("H4", c1h.resample("4h").last().dropna()), ("D1", c1h.resample("1D").last().dropna())]:
                if len(ser) > 16:
                    r = calc_rsi_series(ser, 14).dropna()
                    if len(r) >= 20:
                        v = float(r.iloc[-1])
                        tf_scores[base][tf_name].append(v)
                        tf_scores[quote][tf_name].append(100.0 - v)

    rows = [
        {"Currency": c, **{tf: round(float(np.mean(tf_scores[c][tf])), 2) if tf_scores[c][tf] else 50.0 for tf in ["M15", "H1", "H4", "D1"]}}
        for c in CURRENCIES
    ]
    df_mat = pd.DataFrame(rows).set_index("Currency")
    df_curve = pd.DataFrame({
        c: pd.concat(hist_m15[c], axis=1).mean(axis=1).round(2)
        for c in CURRENCIES if hist_m15[c]
    }).dropna()
    return df_mat, df_curve


def build_csm_png(df_mat, df_ac):
    fig, (ax_tbl, ax_line) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.8]}, facecolor="#131722")
    fig.suptitle("Currency Strength Meter (M15 · H1 · H4 · D1) | Curve: M15", color="white", fontsize=13, fontweight="bold")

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


def render_15m_png(sym, df_15, last_price):
    df_p = df_15.tail(80).copy()
    clean_name = sym.replace("=X", "").replace("=F", "")
    add_plots = []
    ma_defs = {
        "EMA 18": (df_15["Close"].ewm(span=18, adjust=False).mean(), "#2962FF"),
        "EMA 50": (df_15["Close"].ewm(span=50, adjust=False).mean(), "#FF9800"),
        "SMA 200": (df_15["Close"].rolling(200).mean(), "#FFFFFF"),
    }
    for _, (ser, clr) in ma_defs.items():
        aligned = ser.reindex(df_p.index)
        if aligned.notna().sum() > 2:
            add_plots.append(mpf.make_addplot(aligned, color=clr, width=1.2))

    mc = mpf.make_marketcolors(up="#089981", down="#F23645", edge="inherit", wick="inherit", volume="in")
    s = mpf.make_mpf_style(base_mpf_style="nightclouds", marketcolors=mc, facecolor="#131722", figcolor="#131722", gridcolor="#2a2e39")

    buf = io.BytesIO()
    kwargs = dict(
        type="candle",
        style=s,
        title=f"{clean_name} · 15m (Last: {last_price:.5f})",
        ylabel="",
        figsize=(9, 4.5),
        tight_layout=True,
        savefig=dict(fname=buf, dpi=150, facecolor="#131722"),
    )
    if add_plots:
        kwargs["addplot"] = add_plots
    mpf.plot(df_p, **kwargs)
    plt.close("all")
    buf.seek(0)
    return buf.getvalue()


def run_bot():
    if not WEBHOOK_URL:
        return

    d15 = yf.download(PAIRS, period="1mo", interval="15m", group_by="ticker", threads=True, progress=False)
    d1h = yf.download(PAIRS, period="3mo", interval="1h", group_by="ticker", threads=True, progress=False)

    current_hits = {}
    for sym in PAIRS:
        try:
            df15 = d15[sym].dropna(subset=["Close"])
            df1h = d1h[sym].dropna(subset=["Close"])
            if len(df15) < 205 or len(df1h) < 205:
                continue

            c15, l15 = float(df15["Close"].iloc[-1]), float(df15["Low"].iloc[-1])
            ema50_15 = float(df15["Close"].ewm(span=50, adjust=False).mean().iloc[-1])
            sma200_15 = float(df15["Close"].rolling(200).mean().iloc[-1])

            ema18_1h = float(df1h["Close"].ewm(span=18, adjust=False).mean().iloc[-1])
            sma50_1h = float(df1h["Close"].rolling(50).mean().iloc[-1])
            sma200_1h = float(df1h["Close"].rolling(200).mean().iloc[-1])

            dist_pct = (c15 - ema50_15) / ema50_15 * 100
            cond_15m_support = (l15 <= ema50_15 * 1.0015 and c15 >= ema50_15) or (0.0 <= dist_pct <= 0.35)
            cond_15m_trend = ema50_15 > sma200_15
            cond_1h_trend = ema18_1h > sma50_1h > sma200_1h

            if cond_15m_support and cond_15m_trend and cond_1h_trend:
                current_hits[sym] = {
                    "price": c15,
                    "ema50": ema50_15,
                    "df15": df15,
                }
        except Exception:
            continue

    prev_sent = load_sent_state()
    current_set = set(current_hits.keys())
    # 只保留新出现符合条件的产品；如果某个产品脱离条件后再重新进入，也会视为新信号
    new_symbols = [sym for sym in PAIRS if sym in current_hits and sym not in prev_sent]

    # 更新状态为当前符合条件的产品集合（旧产品不再重复推，脱离条件的产品移出）
    save_sent_state(current_set)

    if not new_symbols:
        return

    lines = [f"• **{s}** | Price: `{current_hits[s]['price']:.5f}` | 15m EMA50: `{current_hits[s]['ema50']:.5f}`" for s in new_symbols]
    summary_msg = f"🆕 **5-Min New Screener Matches ({len(new_symbols)} New):**\n" + "\n".join(lines)

    try:
        df_mat, df_curve = get_csm_data()
        if not df_mat.empty and not df_curve.empty:
            csm_png = build_csm_png(df_mat, df_curve)
            requests.post(
                WEBHOOK_URL,
                data={"payload_json": json.dumps({"content": summary_msg})},
                files={"file": ("csm_meter.png", csm_png, "image/png")},
                timeout=30,
            )
        else:
            requests.post(WEBHOOK_URL, json={"content": summary_msg}, timeout=20)
        time.sleep(0.7)
    except Exception:
        requests.post(WEBHOOK_URL, json={"content": summary_msg}, timeout=20)

    for sym in new_symbols[:15]:
        clean_name = sym.replace("=X", "").replace("=F", "")
        info = current_hits[sym]
        try:
            png_15 = render_15m_png(sym, info["df15"], info["price"])
            payload = {"content": f"🎯 **{clean_name}** (`{sym}`) | Last Price: `{info['price']:.5f}` · Attached: `15m` Chart"}
            requests.post(
                WEBHOOK_URL,
                data={"payload_json": json.dumps(payload)},
                files={"file": (f"{clean_name}_15m.png", png_15, "image/png")},
                timeout=30,
            )
            time.sleep(0.7)
        except Exception:
            continue


if __name__ == "__main__":
    run_bot()
```[cite: 2]

---

### 2. 修改 `cron_5m.yml`（装好画图依赖，并把 `sent_signals.json` 写回仓库实现跨轮次去重）

```yaml
name: 5-Min Discord Market Screener
on:
  schedule:
    - cron: '*/5 * * * 1-5'
  workflow_dispatch:

permissions:
  contents: write

jobs:
  scan:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - run: pip install yfinance pandas numpy matplotlib mplfinance requests
      - env:
          DISCORD_WEBHOOK: ${{ secrets.DISCORD_WEBHOOK }}
        run: python auto_bot.py
      - name: Save deduplication state
        run: |
          if [ -f sent_signals.json ]; then
            git config user.name "github-actions[bot]"
            git config user.email "github-actions[bot]@users.noreply.github.com"
            git add sent_signals.json
            git diff --staged --quiet || (git commit -m "chore: update sent screener signals [skip ci]" && git push)
          fi
```[cite: 1, 2, 3]

---

### 3. 修改 `app.py`（去掉 1h 图推送 + 仅推新产品 + 未填 Webhook 时绝不推送）

把 `app.py` 中 `push_visual_report_to_discord`、`execute_scan_and_alert` 以及相关按钮/勾选框文案替换成下面这段（其余部分保持不变）：

```python
def push_visual_report_to_discord(webhook_url, items_to_send, mas_to_show=None):
    # 未输入 Webhook URL 时直接返回，绝不推送
    if not webhook_url or not webhook_url.strip() or not items_to_send:
        return
    webhook_url = webhook_url.strip()
    if mas_to_show is None:
        mas_to_show = ["EMA 18", "EMA 50", "SMA 200"]

    try:
        if not df_csm.empty and not df_ac.empty:
            csm_png = build_csm_discord_snapshot(df_csm, df_ac, sel_csm_tf)
            header_payload = {"content": f"📊 **Currency Strength Meter ({sel_csm_tf})** · New Matches: **{len(items_to_send)}**"}
            requests.post(webhook_url, data={"payload_json": json.dumps(header_payload)}, files={"file": ("csm_meter.png", csm_png, "image/png")}, timeout=30)
            time.sleep(0.6)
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
```[cite: 4]

同时把自动扫描和手动推送按钮区域改成：

```python
with auto_col1:
    auto_scan_5m = st.checkbox("⏱️ Auto-Scan & Push CSM + 15m Chart (New Only)", value=False)
with auto_col2:
    run_manual = st.button(f"🚀 Run Multi-Timeframe Scan ({len(target_list)} Assets)", type="primary")
