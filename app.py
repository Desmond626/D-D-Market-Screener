import io
import json
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplfinance as mpf

MYT_TZ = ZoneInfo("Asia/Kuala_Lumpur")

st.set_page_config(page_title="Forex Multi-Timeframe Screener", layout="wide")

st.markdown(
    """
<style>
.screener-banner-1 {
    background: linear-gradient(90deg, rgba(13, 122, 95, 0.22), rgba(24, 34, 48, 0.65));
    border-left: 5px solid #089981;
    padding: 10px 14px;
    border-radius: 8px;
    margin-bottom: 10px;
}
.screener-banner-2 {
    background: linear-gradient(90deg, rgba(41, 98, 255, 0.22), rgba(24, 28, 48, 0.65));
    border-left: 5px solid #448AFF;
    padding: 10px 14px;
    border-radius: 8px;
    margin-bottom: 10px;
}
.pos-calc-banner {
    background: linear-gradient(90deg, rgba(255, 152, 0, 0.20), rgba(28, 30, 42, 0.72));
    border-left: 5px solid #FF9800;
    padding: 10px 14px;
    border-radius: 8px;
    margin-bottom: 10px;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.pos-calc-block) {
    background-color: rgba(24, 26, 36, 0.85);
    border: 1.5px solid rgba(255, 152, 0, 0.48) !important;
    border-radius: 14px !important;
    padding: 14px 16px 18px 16px !important;
    margin-bottom: 24px !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.screener-block-1) {
    background-color: rgba(16, 28, 32, 0.72);
    border: 1.5px solid rgba(8, 153, 129, 0.55) !important;
    border-radius: 14px !important;
    padding: 14px 16px 18px 16px !important;
    margin-bottom: 24px !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.screener-block-2) {
    background-color: rgba(20, 24, 42, 0.76);
    border: 1.5px solid rgba(68, 138, 255, 0.58) !important;
    border-radius: 14px !important;
    padding: 14px 16px 18px 16px !important;
    margin-top: 12px !important;
    margin-bottom: 24px !important;
}
.ps-result-box {
    background-color: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 6px;
    padding: 8px 12px;
    text-align: right;
    font-family: monospace;
    font-size: 15px;
    font-weight: 700;
    color: #E6EDF3;
    min-height: 38px;
}
.ps-dir-badge {
    border-radius: 8px;
    padding: 8px 12px;
    text-align: center;
    font-size: 15px;
    font-weight: 700;
    margin-top: 26px;
    min-height: 40px;
}
.ps-label {
    font-size: 14px;
    font-weight: 600;
    color: #C9D1D9;
    padding-top: 8px;
}
</style>
""",
    unsafe_allow_html=True,
)

# ================= 顶部导航栏 =================
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Tools"

nav_title_col, nav_btn1, nav_btn2 = st.columns([3.5, 1.0, 1.25])
with nav_title_col:
    st.title("📊 Forex Multi-Timeframe Screener")
with nav_btn1:
    st.write("")
    if st.button(
        "🛠️ Tools",
        type="primary" if st.session_state["active_page"] == "Tools" else "secondary",
        use_container_width=True,
    ):
        st.session_state["active_page"] = "Tools"
        st.rerun()
with nav_btn2:
    st.write("")
    if st.button(
        "📅 Economic Calendar",
        type="primary" if st.session_state["active_page"] == "Calendar" else "secondary",
        use_container_width=True,
    ):
        st.session_state["active_page"] = "Calendar"
        st.rerun()

st.caption("Position Size Calculator · Live Currency Strength Meter (M15/H1/H4/D1) · Dual Long & Short Screeners · Live Sessions & Economic Calendar · Timezone: MYT (UTC+8)")
st.markdown("---")

CURRENCIES = ["EUR", "USD", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF"]
CURRENCY_COLORS = {
    "EUR": "#2962FF", "USD": "#F23645", "GBP": "#00BCD4", "JPY": "#E040FB",
    "AUD": "#FF9800", "NZD": "#9C27B0", "CAD": "#4CAF50", "CHF": "#81C784"
}
FLAG_MAP = {
    "USD": "🇺🇸", "EUR": "🇪🇺", "GBP": "🇬🇧", "JPY": "🇯🇵",
    "AUD": "🇦🇺", "NZD": "🇳🇿", "CAD": "🇨🇦", "CHF": "🇨🇭",
    "CNY": "🇨🇳", "ALL": "🌐"
}
STRENGTH_PAIRS = [
    "EURUSD=X", "GBPUSD=X", "AUDUSD=X", "NZDUSD=X", "USDCAD=X", "USDCHF=X", "USDJPY=X",
    "EURGBP=X", "EURJPY=X", "EURCHF=X", "EURAUD=X", "EURCAD=X", "EURNZD=X",
    "GBPJPY=X", "GBPCHF=X", "GBPAUD=X", "GBPCAD=X", "GBPNZD=X",
    "AUDJPY=X", "AUDCAD=X", "AUDCHF=X", "AUDNZD=X",
    "NZDJPY=X", "NZDCAD=X", "NZDCHF=X", "CADJPY=X", "CADCHF=X", "CHFJPY=X"
]
FOREX_LIST = STRENGTH_PAIRS[:]
CLEAN_PAIRS = [p.replace("=X", "") for p in FOREX_LIST]

IND_OPTS = ["Price (Close)", "EMA", "SMA", "RSI"]
TF_OPTS = ["15m", "30m", "1h", "4h", "1d", "1wk"]
CHART_TF_OPTS = ["15m", "30m", "1h", "4h", "1d"]
MA_OPTS = ["EMA 6", "EMA 18", "EMA 20", "EMA 50", "SMA 200"]
OP_OPTS = [
    ">", "<", "Crosses Above", "Crosses Below",
    "Price Support On (Bounce / Touch)", "Previously Tested Support",
    "Support on EMA 6 / EMA 18", "Support on EMA 20",
    "Rejected by Resistance", "Previously Tested Resistance",
    "Rejected on EMA 6 / EMA 18", "Rejected on EMA 20"
]
LEVEL_TARGET_OPS = {
    "Price Support On (Bounce / Touch)", "Previously Tested Support",
    "Support on EMA 6 / EMA 18", "Support on EMA 20",
    "Rejected by Resistance", "Previously Tested Resistance",
    "Rejected on EMA 6 / EMA 18", "Rejected on EMA 20"
}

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


def get_secret(key: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(key, default))
    except Exception:
        return default


def now_myt() -> datetime:
    return datetime.now(MYT_TZ)


def to_myt_index(idx: pd.Index) -> pd.Index:
    dt_idx = pd.to_datetime(idx)
    if getattr(dt_idx, "tz", None) is None:
        return dt_idx.tz_localize("UTC").tz_convert(MYT_TZ)
    return dt_idx.tz_convert(MYT_TZ)


def to_myt_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    out.index = to_myt_index(out.index)
    return out


# ================= Live Market Session（深色 Render 风格 + 跨午夜双段修复 + 实时自动更新）=================
def render_live_sessions(cur_dt: datetime):
    axis_labels = [
        "1am", "2am", "3am", "4am", "5am", "6am", "7am", "8am", "9am", "10am", "11am", "12pm",
        "1pm", "2pm", "3pm", "4pm", "5pm", "6pm", "7pm", "8pm", "9pm", "10pm", "11pm", "12am"
    ]
    axis_html = "".join([f"<span>{lbl}</span>" for lbl in axis_labels])

    sessions_meta = [
        {"id": "sydney", "name": "Sydney", "tz": "Australia/Sydney", "start": 5.0, "end": 14.0},
        {"id": "tokyo", "name": "Tokyo", "tz": "Asia/Tokyo", "start": 8.0, "end": 17.0},
        {"id": "london", "name": "London", "tz": "Europe/London", "start": 16.0, "end": 25.0},
        {"id": "newyork", "name": "New York", "tz": "America/New_York", "start": 21.0, "end": 30.0},
    ]

    now_h = cur_dt.hour + cur_dt.minute / 60.0 + cur_dt.second / 3600.0
    now_pct = max(0.0, min(100.0, (now_h / 24.0) * 100.0))

    rows_html = ""
    for s in sessions_meta:
        st_h, en_h = s["start"], s["end"]
        local_t = cur_dt.astimezone(ZoneInfo(s["tz"])).strftime("%-I:%M%p local").lower()
        is_open = (st_h <= now_h < en_h) or (en_h > 24 and now_h < (en_h - 24))
        bar_cls = "sess-bar sess-open" if is_open else "sess-bar sess-closed"

        segments = []
        if en_h > 24.0:
            segments.append((0.0, en_h - 24.0))
            segments.append((st_h, 24.0))
        else:
            segments.append((st_h, en_h))

        bars_html = ""
        for seg_s, seg_e in segments:
            left_p = (seg_s / 24.0) * 100.0
            width_p = ((seg_e - seg_s) / 24.0) * 100.0
            label_html = (
                f"<b>{s['name']}</b>&nbsp;&nbsp;<span class='time-{s['id']}'>{local_t}</span>"
                if (seg_e - seg_s) >= 2.5
                else f"<b>{s['name'][:3]}</b>"
            )
            bars_html += (
                f"<div class='{bar_cls} bar-{s['id']}' style='left:{left_p:.2f}%;width:{width_p:.2f}%;'>"
                f"{label_html}</div>"
            )
        rows_html += f"<div class='sess-row'>{bars_html}</div>"

    sessions_json = json.dumps(sessions_meta)
    html = f"""
    <style>
      body {{ margin:0; padding:0; background:transparent; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; }}
      .sess-wrap {{ border: 1px solid #2b354a; border-radius: 10px; overflow: hidden; background: #0f141e; }}
      .sess-header {{ background: #17233a; color: #f0f4f8; font-weight: 700; font-size: 16px; padding: 12px 16px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #24324d; }}
      .sess-axis {{ background: #1c2841; color: #d1d9e6; display: grid; grid-template-columns: repeat(24, 1fr); text-align: center; padding: 8px 0; font-size: 11.5px; font-weight: 600; border-bottom: 1px solid #283552; }}
      .sess-body {{ position: relative; padding: 36px 0 20px 0; background: #0e121b; }}
      .sess-now-line {{ position: absolute; top: 0; bottom: 0; width: 2.5px; background: #00c853; z-index: 4; transform: translateX(-50%); box-shadow: 0 0 8px rgba(0, 200, 83, 0.55); }}
      .sess-now-label {{ position: absolute; top: 6px; transform: translateX(-50%); background: #00897b; color: #ffffff; font-size: 12px; font-weight: 700; padding: 3px 9px; border-radius: 999px; white-space: nowrap; z-index: 6; box-shadow: 0 2px 8px rgba(0,0,0,0.45); font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }}
      .sess-row {{ position: relative; height: 36px; margin: 10px 0; z-index: 3; }}
      .sess-bar {{ position: absolute; top: 0; height: 34px; display: flex; align-items: center; justify-content: center; font-size: 13px; border-radius: 6px; white-space: nowrap; overflow: hidden; font-weight: 600; }}
      .sess-open {{ background: #00897b; color: #ffffff; border: 1px solid #00a896; }}
      .sess-closed {{ background: #242d3d; color: #e2e8f0; border: 1px solid #38445c; }}
    </style>
    <div class="sess-wrap">
      <div class="sess-header">
        <span>Sessions (12H · 1am–12am)</span>
        <span id="hdr-myt-time" style="font-size:12.5px;color:#94a3b8;font-weight:600;">{cur_dt.strftime('%I:%M:%S %p')} MYT</span>
      </div>
      <div class="sess-axis">{axis_html}</div>
      <div class="sess-body">
        <div id="sess-now-label" class="sess-now-label" style="left:{now_pct:.2f}%;">{cur_dt.strftime('%I:%M:%S %p')} MYT</div>
        <div id="sess-now-line" class="sess-now-line" style="left:{now_pct:.2f}%;"></div>
        {rows_html}
      </div>
    </div>
    <script>
      const SESSIONS = {sessions_json};
      function fmtLocalTime(date, tz) {{
        const s = new Intl.DateTimeFormat('en-US', {{ timeZone: tz, hour: 'numeric', minute: '2-digit', hour12: true }}).format(date);
        return s.replace(' ', '').toLowerCase() + ' local';
      }}
      function updateSessions() {{
        const now = new Date();
        const mytParts = new Intl.DateTimeFormat('en-US', {{ timeZone: 'Asia/Kuala_Lumpur', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }}).formatToParts(now);
        const hh = parseInt(mytParts.find(p => p.type === 'hour').value, 10) % 24;
        const mm = parseInt(mytParts.find(p => p.type === 'minute').value, 10);
        const ss = parseInt(mytParts.find(p => p.type === 'second').value, 10);
        const mytStr = new Intl.DateTimeFormat('en-US', {{ timeZone: 'Asia/Kuala_Lumpur', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: true }}).format(now) + ' MYT';

        const nowH = hh + mm / 60 + ss / 3600;
        const pct = Math.max(2, Math.min(98, (nowH / 24) * 100));
        const line = document.getElementById('sess-now-line');
        const lbl = document.getElementById('sess-now-label');
        const hdr = document.getElementById('hdr-myt-time');
        if (line) line.style.left = pct.toFixed(3) + '%';
        if (lbl) {{ lbl.style.left = pct.toFixed(3) + '%'; lbl.textContent = mytStr; }}
        if (hdr) hdr.textContent = mytStr;

        SESSIONS.forEach(s => {{
          const isOpen = (s.start <= nowH && nowH < s.end) || (s.end > 24 && nowH < (s.end - 24));
          document.querySelectorAll('.time-' + s.id).forEach(tEl => tEl.textContent = fmtLocalTime(now, s.tz));
          document.querySelectorAll('.bar-' + s.id).forEach(bEl => {{
            bEl.className = 'sess-bar ' + (isOpen ? 'sess-open' : 'sess-closed') + ' bar-' + s.id;
          }});
        }});
      }}
      updateSessions();
      setInterval(updateSessions, 1000);
    </script>
    """
    components.html(html, height=320, scrolling=False)


# ================= Economic Calendar 模块（TradingView 实时 Actual + Forex Factory 备用）=================
@st.cache_data(ttl=180)
def fetch_economic_calendar():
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
        imp_map = {-1: "Low", 0: "Medium", 1: "High"}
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
            impact = imp_map.get(raw_imp, "Low")
            title = item.get("title", "")
            if "holiday" in title.lower():
                impact = "Holiday"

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
            return events, None
    except Exception:
        pass

    # 备用：Forex Factory JSON（不含 actual，仅保障排期可用）
    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        r.raise_for_status()
        data = r.json()
        events = []
        for item in data:
            dt_str = item.get("date", "")
            try:
                dt_obj = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(MYT_TZ)
            except Exception:
                continue
            events.append({
                "title": item.get("title", ""),
                "country": item.get("country", "ALL"),
                "date_dt": dt_obj,
                "day_key": dt_obj.strftime("%Y-%m-%d"),
                "time_12h": dt_obj.strftime("%I:%M %p %d/%m"),
                "impact": item.get("impact", "Low"),
                "forecast": item.get("forecast") or "-",
                "actual": item.get("actual") or "-",
                "previous": item.get("previous") or "-",
            })
        events.sort(key=lambda x: x["date_dt"])
        return events, None
    except Exception as e:
        return [], str(e)


def format_countdown(target_dt: datetime, now_dt: datetime):
    diff_sec = (target_dt - now_dt).total_seconds()
    if diff_sec <= 0:
        return "Expired", True
    hrs = int(diff_sec // 3600)
    mins = int((diff_sec % 3600) // 60)
    secs = int(diff_sec % 60)
    return f"⏱ {hrs:02d}:{mins:02d}:{secs:02d}", False


def get_event_explanation(title: str, country: str, impact: str):
    t = (title or "").lower()
    ccy = (country or "ALL").upper()
    if "holiday" in t:
        return (
            f"A bank or public holiday in {ccy}. Major domestic banks and financial institutions are closed, "
            f"which typically reduces liquidity and trading volume for {ccy} pairs during this session.",
            f"{ccy} Central Bank / Government",
            "Annual",
        )
    if "gdp" in t or "gross domestic product" in t:
        return (
            f"Gross Domestic Product measures the total value of all goods and services produced by {ccy}. "
            f"It is considered a broad measure of economic activity and health. A rising trend has a positive (bullish) "
            f"effect on {ccy}, while a falling trend is seen as negative (bearish).",
            "National Statistics Agency",
            "Quarterly",
        )
    if "cpi" in t or "inflation" in t or "pce" in t:
        return (
            f"Tracks changes in the price level of a basket of consumer goods and services. As a primary gauge of inflation, "
            f"a higher-than-expected reading raises expectations of tighter monetary policy and is generally bullish for {ccy}, "
            f"while a lower reading tends to be bearish.",
            "Bureau of Labor / Statistics",
            "Monthly",
        )
    if "non-farm" in t or "nonfarm" in t or "nfp" in t or "employment" in t or "payrolls" in t:
        return (
            f"Measures the change in the number of employed people. Job creation is a leading indicator of consumer spending "
            f"and overall economic momentum. Stronger-than-expected readings are typically bullish for {ccy}.",
            "Labor Department / Statistics Bureau",
            "Monthly",
        )
    if "unemployment" in t or "jobless" in t:
        return (
            f"Measures the percentage of the total workforce that is unemployed and actively seeking work, or new unemployment claims. "
            f"Lower-than-expected readings indicate a tighter labor market and are generally bullish for {ccy}.",
            "Labor Department",
            "Weekly / Monthly",
        )
    if "rate" in t or "fomc" in t or "ecb" in t or "boe" in t or "boj" in t or "rba" in t or "rbnz" in t or "boc" in t or "snb" in t:
        return (
            f"Central bank monetary policy decision and interest rate statement for {ccy}. Interest rates are the primary driver "
            f"of currency valuation: a hawkish tone or rate hike is typically bullish for {ccy}, while a dovish tone or cut is bearish.",
            f"{ccy} Central Bank",
            "Scheduled Meeting",
        )
    if "pmi" in t or "ism" in t:
        return (
            f"Purchasing Managers' Index surveys business executives on new orders, production, and employment. "
            f"A reading above 50.0 signals expansion (bullish for {ccy}), while below 50.0 signals contraction (bearish).",
            "S&P Global / ISM",
            "Monthly",
        )
    if "retail sales" in t:
        return (
            f"Measures the total value of sales at the retail level, serving as a key gauge of consumer spending. "
            f"A higher-than-forecast reading is typically bullish for {ccy}.",
            "Census / Statistics Bureau",
            "Monthly",
        )
    imp_txt = (impact or "Low").capitalize()
    return (
        f"Economic release for {ccy} ({imp_txt} impact). Compare the Actual value against Forecast and Previous: "
        f"stronger-than-expected economic data generally supports {ccy}, while weaker readings tend to weigh on it.",
        f"{ccy} Official Agency",
        "Scheduled",
    )


def impact_bars_html(impact: str) -> str:
    imp = (impact or "").lower()
    if imp == "high":
        return "<span class='eco-bars' title='High Impact'><span class='eco-bar' style='height:6px;background:#F23645;'></span><span class='eco-bar' style='height:11px;background:#F23645;'></span><span class='eco-bar' style='height:16px;background:#F23645;'></span></span>"
    if imp == "medium":
        return "<span class='eco-bars' title='Medium Impact'><span class='eco-bar' style='height:6px;background:#FF9800;'></span><span class='eco-bar' style='height:11px;background:#FF9800;'></span><span class='eco-bar' style='height:16px;background:#3a3f4b;'></span></span>"
    if imp == "holiday":
        return "<span style='display:inline-block;margin-right:8px;font-size:16px;vertical-align:middle;' title='Holiday'>🏝️</span>"
    return "<span class='eco-bars' title='Low Impact'><span class='eco-bar' style='height:6px;background:#089981;'></span><span class='eco-bar' style='height:11px;background:#3a3f4b;'></span><span class='eco-bar' style='height:16px;background:#3a3f4b;'></span></span>"


def check_and_send_eco_discord(events: list, cur_dt: datetime, webhook_url: str, allowed_impacts: set):
    if not webhook_url or not webhook_url.strip():
        return 0, None
    if "eco_sent_alerts" not in st.session_state:
        st.session_state["eco_sent_alerts"] = set()
    webhook_url = webhook_url.strip()
    sent_count = 0
    last_err = None

    need_refresh = False
    for e in events:
        imp = (e["impact"] or "low").lower()
        if imp not in allowed_impacts:
            continue
        diff_min = (e["date_dt"] - cur_dt).total_seconds() / 60.0
        key0 = f"{e['day_key']}|{e['title']}|{e['country']}|0"
        if (-15.0 <= diff_min <= 0.8) and (key0 not in st.session_state["eco_sent_alerts"]):
            need_refresh = True
            break

    if need_refresh:
        fetch_economic_calendar.clear()
        fresh_events, _ = fetch_economic_calendar()
        if fresh_events:
            events = fresh_events
            st.session_state["eco_last_events"] = fresh_events

    for e in events:
        imp = (e["impact"] or "low").lower()
        if imp not in allowed_impacts:
            continue
        diff_min = (e["date_dt"] - cur_dt).total_seconds() / 60.0
        flag = FLAG_MAP.get(e["country"], "🌐")
        imp_badge = {"high": "🔴 HIGH", "medium": "🟠 MEDIUM", "low": "🟢 LOW", "holiday": "🏝️ HOLIDAY"}.get(imp, imp.upper())

        for bucket in (30, 15, 5):
            if (bucket - 4.0) <= diff_min <= (bucket + 1.5):
                key = f"{e['day_key']}|{e['title']}|{e['country']}|{bucket}"
                if key in st.session_state["eco_sent_alerts"]:
                    continue
                msg = (
                    f"⏰ **News Alert — In ~{int(round(diff_min))} Minutes**\n"
                    f"{imp_badge} | {flag} **{e['country']}** — **{e['title']}**\n"
                    f"Time: `{e['time_12h']} MYT`\n"
                    f"Forecast: `{e['forecast']}` | Previous: `{e['previous']}` | Actual: `{e['actual']}`"
                )
                try:
                    resp = requests.post(webhook_url, json={"content": msg}, timeout=15)
                    if resp.status_code in (200, 204):
                        st.session_state["eco_sent_alerts"].add(key)
                        sent_count += 1
                    else:
                        last_err = f"HTTP {resp.status_code}: {resp.text[:120]}"
                    time.sleep(0.3)
                except Exception as ex:
                    last_err = str(ex)

        if -15.0 <= diff_min <= 0.8:
            key0 = f"{e['day_key']}|{e['title']}|{e['country']}|0"
            if key0 not in st.session_state["eco_sent_alerts"]:
                actual_val = e["actual"] if e["actual"] not in ("", None) else "-"
                has_actual = actual_val not in ("", "-", None)
                if has_actual or imp == "holiday" or diff_min < -12.0:
                    msg0 = (
                        f"📢 **NEWS RELEASED NOW — Actual Result**\n"
                        f"{imp_badge} | {flag} **{e['country']}** — **{e['title']}**\n"
                        f"Time: `{e['time_12h']} MYT`\n"
                        f"**Actual:** **`{actual_val}`** | Forecast: `{e['forecast']}` | Previous: `{e['previous']}`"
                    )
                    try:
                        resp = requests.post(webhook_url, json={"content": msg0}, timeout=15)
                        if resp.status_code in (200, 204):
                            st.session_state["eco_sent_alerts"].add(key0)
                            sent_count += 1
                        else:
                            last_err = f"HTTP {resp.status_code}: {resp.text[:120]}"
                        time.sleep(0.3)
                    except Exception as ex:
                        last_err = str(ex)

    return sent_count, last_err


def render_economic_calendar_page():
    cur_dt = now_myt()
    render_live_sessions(cur_dt)
    st.markdown("---")

    hdr_l, hdr_r = st.columns([4, 1])
    with hdr_l:
        st.subheader(f"📅 Economic Calendar · {cur_dt.strftime('%A, %d/%m/%Y')} (MYT)")
    with hdr_r:
        if st.button("🔄 Refresh Calendar", use_container_width=True):
            fetch_economic_calendar.clear()
            st.rerun()

    events, err = fetch_economic_calendar()
    if events:
        st.session_state["eco_last_events"] = events
    elif st.session_state.get("eco_last_events"):
        events = st.session_state["eco_last_events"]
        st.info("ℹ️ 数据源暂被限流，已自动显示上一次缓存的财经日历数据。")
    elif err:
        st.warning(f"无法连接到财经日历数据源 ({err})，请稍后点击 Refresh Calendar 重试。")
        return

    default_eco_wh = get_secret("DISCORD_ECO_WEBHOOK", "")
    eco_discord_on = False
    with st.expander("🔔 Send to Discord (30 / 15 / 5 min before & 0 min Actual)", expanded=True):
        dc1, dc2, dc3 = st.columns([2.2, 1.0, 0.9])
        eco_webhook = dc1.text_input("Discord Webhook URL", value=default_eco_wh, type="password", key="eco_discord_webhook")
        eco_discord_on = dc2.checkbox("🔔 Enable Auto Alerts", value=False, key="eco_discord_enable")
        test_btn = dc3.button("🧪 Test Discord", use_container_width=True, key="eco_test_discord")

        ic_d1, ic_d2, ic_d3, ic_d4 = st.columns(4)
        d_hol = ic_d1.checkbox("🏝️ Holiday", value=True, key="eco_d_hol")
        d_low = ic_d2.checkbox("🟢 Low", value=False, key="eco_d_low")
        d_med = ic_d3.checkbox("🟠 Medium", value=True, key="eco_d_med")
        d_high = ic_d4.checkbox("🔴 High", value=True, key="eco_d_high")
        discord_impacts = set()
        if d_hol:
            discord_impacts.add("holiday")
        if d_low:
            discord_impacts.add("low")
        if d_med:
            discord_impacts.add("medium")
        if d_high:
            discord_impacts.add("high")

        if test_btn:
            if not eco_webhook.strip():
                st.warning("请先填入 Discord Webhook URL。")
            else:
                try:
                    r = requests.post(
                        eco_webhook.strip(),
                        json={"content": f"✅ **Economic Calendar Webhook 测试成功** ({cur_dt.strftime('%H:%M:%S MYT')})"},
                        timeout=15,
                    )
                    if r.status_code in (200, 204):
                        st.success("✅ 测试消息已发送到 Discord，请去频道查看！")
                    else:
                        st.error(f"发送失败：HTTP {r.status_code} - {r.text[:150]}")
                except Exception as ex:
                    st.error(f"发送异常：{ex}")

        if eco_discord_on and eco_webhook.strip():
            sent_n, send_err = check_and_send_eco_discord(events, cur_dt, eco_webhook, discord_impacts)
            if send_err:
                st.error(f"Discord 推送报错：{send_err}")
            elif sent_n > 0:
                st.success(f"✅ 刚刚已推送 {sent_n} 条新闻提醒到 Discord！")
            st.caption(f"🟢 后台自动监控中（30 / 15 / 5 分钟前 + 发布当下 Actual）· 每 30 秒检查一次 · 上次检查：`{cur_dt.strftime('%H:%M:%S MYT')}` · 已发送提醒数：`{len(st.session_state.get('eco_sent_alerts', set()))}`")

    today_key = cur_dt.strftime("%Y-%m-%d")
    monday = cur_dt - timedelta(days=cur_dt.weekday())
    week_days = [monday + timedelta(days=i) for i in range(5)]

    if "eco_selected_day" not in st.session_state:
        st.session_state["eco_selected_day"] = today_key

    day_cols = st.columns(6)
    with day_cols[0]:
        if st.button("📍 Today", use_container_width=True, type="primary" if st.session_state["eco_selected_day"] == today_key else "secondary"):
            st.session_state["eco_selected_day"] = today_key
            st.rerun()
    for i, d_obj in enumerate(week_days):
        dk = d_obj.strftime("%Y-%m-%d")
        lbl = d_obj.strftime("%a %d")
        with day_cols[i + 1]:
            if st.button(lbl, key=f"eco_day_{dk}", use_container_width=True, type="primary" if st.session_state["eco_selected_day"] == dk else "secondary"):
                st.session_state["eco_selected_day"] = dk
                st.rerun()

    f_col1, f_col2, f_col3 = st.columns([2.2, 1.5, 1.3])
    with f_col1:
        st.markdown("**Impact**")
        ic1, ic2, ic3, ic4 = st.columns(4)
        show_hol = ic1.checkbox("🏝️ Holidays", value=True, key="eco_imp_hol")
        show_low = ic2.checkbox("🟢 Low", value=True, key="eco_imp_low")
        show_med = ic3.checkbox("🟠 Medium", value=True, key="eco_imp_med")
        show_high = ic4.checkbox("🔴 High", value=True, key="eco_imp_high")
    with f_col2:
        st.markdown("**Visibility**")
        hide_past = st.checkbox("Hide past news", value=False, key="eco_hide_past")
    with f_col3:
        all_ccys = ["All"] + sorted(list({e["country"] for e in events if e["country"]}))
        sel_ccy = st.selectbox("Instrument", all_ccys, key="eco_ccy")

    allowed_impacts = set()
    if show_hol:
        allowed_impacts.add("holiday")
    if show_low:
        allowed_impacts.add("low")
    if show_med:
        allowed_impacts.add("medium")
    if show_high:
        allowed_impacts.add("high")

    filtered = []
    for e in events:
        if e["day_key"] != st.session_state["eco_selected_day"]:
            continue
        if (e["impact"] or "low").lower() not in allowed_impacts:
            continue
        if sel_ccy != "All" and e["country"] != sel_ccy:
            continue
        _, is_exp = format_countdown(e["date_dt"], cur_dt)
        if hide_past and is_exp:
            continue
        filtered.append(e)

    if not filtered:
        st.info("该筛选条件下暂无新闻事件。")
    else:
        list_style = (
            "<style>"
            "body{margin:0;padding:0;background:transparent;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;}"
            ".eco-hdr-row{display:grid;grid-template-columns:2.4fr 0.9fr 1.4fr 0.8fr 0.8fr 0.8fr;gap:8px;padding:12px 14px;background:#1e222d;color:#9da5b4;font-weight:600;font-size:13.5px;border-radius:10px 10px 0 0;border-bottom:1px solid #2a2e39;}"
            ".eco-item{background:#131722;border-bottom:1px solid #222631;}"
            ".eco-item summary{list-style:none;cursor:pointer;display:grid;grid-template-columns:2.4fr 0.9fr 1.4fr 0.8fr 0.8fr 0.8fr;gap:8px;align-items:center;padding:12px 14px;color:#E6EDF3;font-size:14px;}"
            ".eco-item summary::-webkit-details-marker{display:none;}"
            ".eco-item summary:hover{background:rgba(255,255,255,0.05);}"
            ".eco-expired{opacity:0.45;}"
            ".eco-detail-box{display:grid;grid-template-columns:2fr 1fr;gap:18px;padding:14px 18px 16px 28px;background:#181c28;border-top:1px dashed #2a2e39;color:#C9D1D9;font-size:13.5px;line-height:1.55;}"
            ".eco-meta{display:grid;grid-template-columns:110px 1fr;row-gap:6px;font-size:13px;}"
            ".eco-meta b{color:#E6EDF3;}"
            ".eco-bars{display:inline-flex;align-items:flex-end;gap:2px;margin-right:10px;height:16px;vertical-align:middle;}"
            ".eco-bar{width:4px;border-radius:1px;display:inline-block;}"
            ".eco-countdown{color:#448AFF;font-weight:600;font-size:12.5px;font-family:monospace;}"
            ".eco-expired-txt{color:#8b949e;font-size:12px;}"
            ".eco-actual{font-weight:700;color:#00E5FF;}"
            "</style>"
        )

        rows_html = ""
        for e in filtered:
            cd_text, is_exp = format_countdown(e["date_dt"], cur_dt)
            exp_cls = " eco-expired" if is_exp else ""
            target_ms = int(e["date_dt"].timestamp() * 1000)
            cd_html = (
                f"<span class='eco-cd {'eco-expired-txt' if is_exp else 'eco-countdown'}' "
                f"data-ts='{target_ms}'>{cd_text}</span>"
            )
            flag = FLAG_MAP.get(e["country"], "🌐")
            actual_val = e["actual"]
            actual_html = f"<span class='eco-actual'>{actual_val}</span>" if actual_val not in ("", "-") else "-"
            desc, src, freq = get_event_explanation(e["title"], e["country"], e["impact"])
            rows_html += (
                f"<details class='eco-item{exp_cls}'>"
                f"<summary>"
                f"<span>{impact_bars_html(e['impact'])}<b>{e['title']}</b> <span style='color:#6e7681;font-size:11px;'>▾</span></span>"
                f"<span>{flag} <b>{e['country']}</b></span>"
                f"<span><div style='font-weight:700;'>{e['time_12h']}</div><div>{cd_html}</div></span>"
                f"<span>{e['forecast']}</span>"
                f"<span>{actual_html}</span>"
                f"<span>{e['previous']}</span>"
                f"</summary>"
                f"<div class='eco-detail-box'>"
                f"<div>{desc}</div>"
                f"<div class='eco-meta'>"
                f"<b>Source:</b><span>{src}</span>"
                f"<b>Frequency:</b><span>{freq}</span>"
                f"<b>Release:</b><span>{e['time_12h']} MYT</span>"
                f"</div>"
                f"</div>"
                f"</details>"
            )

        hdr_html = (
            "<div class='eco-hdr-row'>"
            "<span>Description:</span>"
            "<span>Instrument:</span>"
            "<span>Date / Countdown (12H MYT):</span>"
            "<span>Forecast:</span>"
            "<span>Actual:</span>"
            "<span>Previous:</span>"
            "</div>"
        )

        js_timer = (
            "<script>"
            "function updateCountdowns() {"
            "  const now = Date.now();"
            "  document.querySelectorAll('.eco-cd').forEach(el => {"
            "    const ts = parseInt(el.getAttribute('data-ts'), 10);"
            "    const diff = Math.floor((ts - now) / 1000);"
            "    if (diff <= 0) {"
            "      el.textContent = 'Expired';"
            "      el.className = 'eco-cd eco-expired-txt';"
            "      const item = el.closest('.eco-item');"
            "      if (item) item.classList.add('eco-expired');"
            "    } else {"
            "      const h = String(Math.floor(diff / 3600)).padStart(2, '0');"
            "      const m = String(Math.floor((diff % 3600) / 60)).padStart(2, '0');"
            "      const s = String(diff % 60).padStart(2, '0');"
            "      el.textContent = '⏱ ' + h + ':' + m + ':' + s;"
            "    }"
            "  });"
            "}"
            "updateCountdowns();"
            "setInterval(updateCountdowns, 1000);"
            "</script>"
        )

        est_height = max(240, min(1400, 75 + len(filtered) * 66 + 120))
        components.html(list_style + hdr_html + rows_html + js_timer, height=est_height, scrolling=True)
        st.caption("点击任意新闻行可展开/收起指标说明（FXStreet 风格）· 倒计时已启用浏览器实时每秒更新 · Source: TradingView (fallback: Forex Factory) · Cached 3 min · Discord alerts fire at 30 / 15 / 5 min before release & 0 min Actual.")

    if eco_discord_on and st.session_state.get("eco_discord_webhook", "").strip():
        time.sleep(30)
        st.rerun()


# ================= 原有工具函数 =================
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
    except Exception:
        return pd.DataFrame(), {}


@st.cache_data(ttl=60)
def get_live_pair_price(pair_clean: str):
    ticker = f"{pair_clean}=X"
    try:
        df = yf.download(ticker, period="5d", interval="15m", progress=False)
        if df is not None and not df.empty:
            close_ser = df["Close"]
            if isinstance(close_ser, pd.DataFrame):
                close_ser = close_ser.iloc[:, 0]
            close_ser = close_ser.dropna()
            if not close_ser.empty:
                return float(close_ser.iloc[-1])
    except Exception:
        pass
    return None


@st.cache_data(ttl=120)
def get_quote_to_usd_rate(quote: str, pair_clean: str, entry_price: float) -> float:
    quote = quote.upper()
    if quote == "USD":
        return 1.0
    if pair_clean.startswith("USD") and entry_price > 0:
        return 1.0 / entry_price
    direct_ticker = f"{quote}USD=X"
    inv_ticker = f"USD{quote}=X"
    try:
        d = yf.download(direct_ticker, period="5d", interval="1h", progress=False)
        if d is not None and not d.empty and "Close" in d.columns:
            c = d["Close"].iloc[:, 0] if isinstance(d["Close"], pd.DataFrame) else d["Close"]
            val = float(c.dropna().iloc[-1])
            if val > 0:
                return val
    except Exception:
        pass
    try:
        d2 = yf.download(inv_ticker, period="5d", interval="1h", progress=False)
        if d2 is not None and not d2.empty and "Close" in d2.columns:
            c2 = d2["Close"].iloc[:, 0] if isinstance(d2["Close"], pd.DataFrame) else d2["Close"]
            val2 = float(c2.dropna().iloc[-1])
            if val2 > 0:
                return 1.0 / val2
    except Exception:
        pass
    return 1.0


def parse_opt_float(s: str):
    if s is None:
        return None
    cleaned = str(s).replace(",", "").strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _apply_live_price_to_pair(pair_clean: str):
    quote = pair_clean[3:6]
    pip_size = 0.01 if quote == "JPY" else 0.0001
    decimals = 3 if quote == "JPY" else 5
    live_p = get_live_pair_price(pair_clean)
    if live_p is not None and live_p > 0:
        sl_p = live_p - 30.0 * pip_size
        st.session_state["ps_entry"] = f"{live_p:.{decimals}f}"
        st.session_state["ps_sl"] = f"{sl_p:.{decimals}f}"
        st.session_state["ps_last_pair"] = pair_clean


def render_position_sizer():
    with st.container(border=True):
        st.markdown("<div class='pos-calc-block'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='pos-calc-banner'><h3 style='margin:0;'>🧮 Position Size Calculator (Auto Reverse Calculation)</h3></div>",
            unsafe_allow_html=True,
        )

        if "ps_mode" not in st.session_state:
            st.session_state["ps_mode"] = "risk_usd"
        if "ps_pair" not in st.session_state:
            st.session_state["ps_pair"] = "USDJPY"
        if "ps_tp" not in st.session_state:
            st.session_state["ps_tp"] = ""
        if "ps_equity" not in st.session_state:
            st.session_state["ps_equity"] = ""
        if "ps_risk_pct" not in st.session_state:
            st.session_state["ps_risk_pct"] = ""
        if "ps_risk_usd" not in st.session_state:
            st.session_state["ps_risk_usd"] = "50"
        if "ps_lots" not in st.session_state:
            st.session_state["ps_lots"] = ""

        if st.session_state.get("ps_last_pair") != st.session_state["ps_pair"]:
            _apply_live_price_to_pair(st.session_state["ps_pair"])

        if "ps_entry" not in st.session_state:
            st.session_state["ps_entry"] = ""
        if "ps_sl" not in st.session_state:
            st.session_state["ps_sl"] = ""

        def _on_pair_change():
            _apply_live_price_to_pair(st.session_state["ps_pair"])

        def _mark_mode(m):
            st.session_state["ps_mode"] = m

        top_l, top_r = st.columns([1.2, 1.3])
        with top_l:
            c_pair, c_dir = st.columns([1.3, 1.0])
            pair = c_pair.selectbox("Currency Pair", CLEAN_PAIRS, key="ps_pair", on_change=_on_pair_change)

            entry_str = st.text_input("Entry Price", placeholder="Auto-filled live price", key="ps_entry")
            sl_str = st.text_input("Stop-Loss Price", placeholder="Auto-filled live - 30 pips", key="ps_sl")
            tp_str = st.text_input("Target Price / Take Profit (Optional)", placeholder="Leave blank if no TP", key="ps_tp")
            equity_str = st.text_input("Account Equity (Capital, USD)", placeholder="Optional e.g., 10000", key="ps_equity")

            entry = parse_opt_float(entry_str)
            sl = parse_opt_float(sl_str)
            tp = parse_opt_float(tp_str)
            equity = parse_opt_float(equity_str)

            if entry is not None and sl is not None:
                if entry > sl:
                    direction = "Long"
                    dir_html = "<div class='ps-dir-badge' style='background:rgba(8,153,129,0.22);border:1px solid #089981;color:#26a69a;'>🟢 Auto: LONG</div>"
                elif entry < sl:
                    direction = "Short"
                    dir_html = "<div class='ps-dir-badge' style='background:rgba(242,54,69,0.22);border:1px solid #F23645;color:#ef5350;'>🔴 Auto: SHORT</div>"
                else:
                    direction = "-"
                    dir_html = "<div class='ps-dir-badge' style='background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.16);color:#8b949e;'>—</div>"
            else:
                direction = "-"
                dir_html = "<div class='ps-dir-badge' style='background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.16);color:#8b949e;'>—</div>"

            c_dir.markdown(dir_html, unsafe_allow_html=True)

        risk_pct_in = parse_opt_float(st.session_state.get("ps_risk_pct", ""))
        risk_usd_in = parse_opt_float(st.session_state.get("ps_risk_usd", ""))
        lots_in = parse_opt_float(st.session_state.get("ps_lots", ""))

        quote = pair[3:6]
        pip_size = 0.01 if quote == "JPY" else 0.0001
        sl_dist = abs(entry - sl) if (entry is not None and sl is not None and abs(entry - sl) > 0) else None
        tp_dist = abs(tp - entry) if (entry is not None and tp is not None and abs(tp - entry) > 0) else None
        q_to_usd = get_quote_to_usd_rate(quote, pair, entry if entry else 0.0)
        risk_per_lot_usd = (100000.0 * sl_dist * q_to_usd) if (sl_dist is not None and q_to_usd > 0) else None
        reward_per_lot_usd = (100000.0 * tp_dist * q_to_usd) if (tp_dist is not None and q_to_usd > 0) else None

        res_risk_pct = None
        res_risk_usd = None
        res_lots = None
        res_reward_usd = None
        res_rr = None

        mode = st.session_state.get("ps_mode", "risk_usd")
        if mode == "lots" and lots_in is not None and risk_per_lot_usd:
            res_lots = lots_in
            res_risk_usd = res_lots * risk_per_lot_usd
            res_risk_pct = (res_risk_usd / equity * 100.0) if (equity and equity > 0) else None
        elif mode == "risk_pct" and risk_pct_in is not None and equity and equity > 0 and risk_per_lot_usd:
            res_risk_pct = risk_pct_in
            res_risk_usd = equity * (res_risk_pct / 100.0)
            res_lots = res_risk_usd / risk_per_lot_usd
        elif mode == "risk_usd" and risk_usd_in is not None and risk_per_lot_usd:
            res_risk_usd = risk_usd_in
            res_lots = res_risk_usd / risk_per_lot_usd
            res_risk_pct = (res_risk_usd / equity * 100.0) if (equity and equity > 0) else None
        else:
            if risk_usd_in is not None and risk_per_lot_usd:
                res_risk_usd = risk_usd_in
                res_lots = res_risk_usd / risk_per_lot_usd
                res_risk_pct = (res_risk_usd / equity * 100.0) if (equity and equity > 0) else None
            elif risk_pct_in is not None and equity and equity > 0 and risk_per_lot_usd:
                res_risk_pct = risk_pct_in
                res_risk_usd = equity * (res_risk_pct / 100.0)
                res_lots = res_risk_usd / risk_per_lot_usd
            elif lots_in is not None and risk_per_lot_usd:
                res_lots = lots_in
                res_risk_usd = res_lots * risk_per_lot_usd
                res_risk_pct = (res_risk_usd / equity * 100.0) if (equity and equity > 0) else None

        if res_lots is not None and reward_per_lot_usd is not None:
            res_reward_usd = res_lots * reward_per_lot_usd
            if res_risk_usd and res_risk_usd > 0:
                res_rr = res_reward_usd / res_risk_usd

        with top_r:
            h_lbl, h_in, h_res = st.columns([1.15, 1.1, 1.1])
            h_lbl.markdown("**Field**")
            h_in.markdown("<div style='text-align:center;font-weight:700;'>Input</div>", unsafe_allow_html=True)
            h_res.markdown("<div style='text-align:center;font-weight:700;'>Result</div>", unsafe_allow_html=True)

            r1_l, r1_i, r1_r = st.columns([1.15, 1.1, 1.1])
            r1_l.markdown("<div class='ps-label'>Risk, %:</div>", unsafe_allow_html=True)
            r1_i.text_input("Risk, % Input", key="ps_risk_pct", label_visibility="collapsed", placeholder="e.g., 1.00", on_change=_mark_mode, args=("risk_pct",))
            r1_r.markdown(f"<div class='ps-result-box'>{f'{res_risk_pct:.2f}%' if res_risk_pct is not None else '-'}</div>", unsafe_allow_html=True)

            r2_l, r2_i, r2_r = st.columns([1.15, 1.1, 1.1])
            r2_l.markdown("<div class='ps-label'>Risk, USD:</div>", unsafe_allow_html=True)
            r2_i.text_input("Risk, USD Input", key="ps_risk_usd", label_visibility="collapsed", placeholder="e.g., 50", on_change=_mark_mode, args=("risk_usd",))
            r2_r.markdown(f"<div class='ps-result-box'>{f'{res_risk_usd:,.2f}' if res_risk_usd is not None else '-'}</div>", unsafe_allow_html=True)

            r3_l, r3_i, r3_r = st.columns([1.15, 1.1, 1.1])
            r3_l.markdown("<div class='ps-label'>Reward, USD:</div>", unsafe_allow_html=True)
            r3_i.markdown(f"<div class='ps-result-box'>{f'{res_reward_usd:,.2f}' if res_reward_usd is not None else '-'}</div>", unsafe_allow_html=True)
            r3_r.markdown(f"<div class='ps-result-box'>{f'{res_reward_usd:,.2f}' if res_reward_usd is not None else '-'}</div>", unsafe_allow_html=True)

            r4_l, r4_i, r4_r = st.columns([1.15, 1.1, 1.1])
            r4_l.markdown("<div class='ps-label'>Reward / Risk:</div>", unsafe_allow_html=True)
            r4_i.markdown("<div style='padding-top:8px;color:#8b949e;text-align:center;'>—</div>", unsafe_allow_html=True)
            r4_r.markdown(f"<div class='ps-result-box'>{f'{res_rr:.2f}' if res_rr is not None else '-'}</div>", unsafe_allow_html=True)

            r5_l, r5_i, r5_r = st.columns([1.15, 1.1, 1.1])
            r5_l.markdown("<div class='ps-label'>Position size (Lots):</div>", unsafe_allow_html=True)
            r5_i.text_input("Position Size Input", key="ps_lots", label_visibility="collapsed", placeholder="Reverse calc", on_change=_mark_mode, args=("lots",))
            lots_display = f"{res_lots:.2f}" if res_lots is not None else "-"
            r5_r.markdown(f"<div class='ps-result-box' style='border-color:#FF9800;color:#FFD54F;'>{lots_display}</div>", unsafe_allow_html=True)

        if sl_dist is not None and risk_per_lot_usd is not None:
            sl_pips = sl_dist / pip_size
            pip_val_lot = 100000.0 * pip_size * q_to_usd
            st.caption(
                f"📏 **{pair} ({direction})** · SL Distance: `{sl_pips:.1f} pips` · "
                f"Pip Value / 1.00 Lot: `${pip_val_lot:.4f}` · "
                f"Active Driver: `{mode}` · "
                f"Calculated Lots: **`{res_lots:.2f}`**" if res_lots is not None else
                f"📏 **{pair} ({direction})** · SL Distance: `{sl_pips:.1f} pips` · Fill Risk %, Risk USD, or Position Size to auto-calculate."
            )
        else:
            st.caption("ℹ️ Enter valid **Entry Price** and **Stop-Loss Price** to calculate position size.")


def build_csm_figure(df_ac):
    df_plot = to_myt_df(df_ac)
    fig_csm = go.Figure()
    last_ts, first_ts = df_plot.index[-1], df_plot.index[0]
    span = last_ts - first_ts
    sorted_c = sorted({c: float(df_plot[c].iloc[-1]) for c in CURRENCIES if c in df_plot.columns}.items(), key=lambda x: x[1], reverse=True)
    prev_y = 999.0
    for c, val in sorted_c:
        adj_y = min(val, prev_y - 2.6)
        prev_y = adj_y
        clr = CURRENCY_COLORS.get(c, "#FFFFFF")
        fig_csm.add_trace(go.Scatter(x=df_plot.index, y=df_plot[c], mode="lines", name=f"{c} {val:.2f}", line=dict(color=clr, width=2.2)))
        fig_csm.add_annotation(x=last_ts + span * 0.015, y=adj_y, text=f"<b>{c} {val:.2f}</b>", showarrow=False, xanchor="left", font=dict(color=clr, size=12))
    fig_csm.update_layout(
        height=330,
        margin=dict(l=10, r=95, t=10, b=20),
        xaxis=dict(range=[first_ts, last_ts + span * 0.16], showgrid=True, gridcolor="rgba(255,255,255,0.08)"),
        yaxis=dict(range=[20, 80], showgrid=True, gridcolor="rgba(255,255,255,0.08)"),
        showlegend=False,
        plot_bgcolor="#131722",
        paper_bgcolor="#131722",
        font=dict(color="#D1D4DC"),
        hovermode="x unified",
    )
    return fig_csm


def build_csm_discord_snapshot(df_mat, df_ac, tf_label):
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
    return to_myt_df(df_s)


def build_candle_fig(sym, df_c, chart_tf, last_p, show_mas, side_tag, screener_num):
    df_p = to_myt_df(df_c).tail(90).copy()
    clean_name = sym.replace("=X", "")
    fig = go.Figure(data=[go.Candlestick(
        x=df_p.index, open=df_p["Open"], high=df_p["High"], low=df_p["Low"], close=df_p["Close"],
        increasing_line_color="#089981", decreasing_line_color="#F23645", name=clean_name
    )])
    ma_map = {
        "EMA 6": (df_p["Close"].ewm(span=6, adjust=False).mean(), "#00E5FF"),
        "EMA 18": (df_p["Close"].ewm(span=18, adjust=False).mean(), "#2962FF"),
        "EMA 20": (df_p["Close"].ewm(span=20, adjust=False).mean(), "#AB47BC"),
        "EMA 50": (df_p["Close"].ewm(span=50, adjust=False).mean(), "#FF9800"),
        "SMA 200": (df_p["Close"].rolling(200).mean(), "#FFFFFF"),
    }
    for m in show_mas:
        if m in ma_map:
            fig.add_trace(go.Scatter(x=df_p.index, y=ma_map[m][0], mode="lines", name=m, line=dict(color=ma_map[m][1], width=1.5)))
    lc = float(df_p["Close"].iloc[-1])
    fig.add_hline(y=lc, line_dash="dot", line_color="#F23645", annotation_text=f"{lc:.5f}")
    fig.update_layout(
        title=f"[S{screener_num}·{side_tag}] {clean_name} · {chart_tf} (Last: {last_p}) · MYT",
        height=360,
        xaxis_rangeslider_visible=False,
        xaxis=dict(type="category", nticks=7, showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(side="right", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
        plot_bgcolor="#131722",
        paper_bgcolor="#131722",
        font=dict(color="#D1D4DC"),
        margin=dict(l=10, r=55, t=40, b=20),
        hovermode="x unified",
    )
    return fig


def render_mpf_candle_png(sym, df_c, tf_label, last_p, mas_to_show, side_tag, screener_num):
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
    for m in (mas_to_show or []):
        if m in ma_defs:
            ser, clr = ma_defs[m]
            if ser.notna().sum() > 2:
                add_plots.append(mpf.make_addplot(ser, color=clr, width=1.2))
    mc = mpf.make_marketcolors(up="#089981", down="#F23645", edge="inherit", wick="inherit", volume="in")
    s = mpf.make_mpf_style(base_mpf_style="nightclouds", marketcolors=mc, facecolor="#131722", figcolor="#131722", gridcolor="#2a2e39")
    buf = io.BytesIO()
    kwargs = dict(
        type="candle", style=s, title=f"[S{screener_num}·{side_tag}] {clean_name} · {tf_label} (Last: {last_p}) · MYT",
        ylabel="", figsize=(9, 4.5), tight_layout=True, savefig=dict(fname=buf, dpi=150, facecolor="#131722")
    )
    if add_plots:
        kwargs["addplot"] = add_plots
    mpf.plot(df_p, **kwargs)
    plt.close("all")
    buf.seek(0)
    return buf.getvalue()


def push_discord_matches(webhook_url, screener_num, side_label, items, mode_label, slot_str, df_csm, df_ac, sel_csm_tf, chart_tf="15m", mas_to_show=None):
    if not webhook_url or not webhook_url.strip() or not items:
        return
    webhook_url = webhook_url.strip()
    chart_tf = chart_tf if chart_tf in CHART_TF_OPTS else "15m"
    mas_to_show = mas_to_show if mas_to_show is not None else MA_OPTS

    lines = [f"• **{x['Ticker']}** | Price: `{x['Last Price']}`" for x in items[:15]]
    requests.post(
        webhook_url,
        json={"content": f"🚨 **[Screener-{screener_num} · {side_label}] {mode_label} ({slot_str} MYT) · Chart: `{chart_tf}`:**\n" + "\n".join(lines)},
        timeout=20,
    )
    time.sleep(0.5)
    if not df_csm.empty and not df_ac.empty:
        csm_png = build_csm_discord_snapshot(df_csm, df_ac, sel_csm_tf)
        requests.post(
            webhook_url,
            data={"payload_json": json.dumps({"content": f"📊 **Currency Strength Meter ({sel_csm_tf}) · S{screener_num}·{side_label} · {slot_str} MYT**"})},
            files={"file": ("csm_meter.png", csm_png, "image/png")},
            timeout=30,
        )
        time.sleep(0.7)
    tickers_batch = [x["Ticker"] for x in items[:15]]
    raw_chart, n4h_chart = fetch_tf_data(tickers_batch, chart_tf)
    for item in items[:15]:
        sym = item["Ticker"]
        clean_name = sym.replace("=X", "")
        df_chart = extract_sym_df(raw_chart, sym, n4h_chart)
        if not df_chart.empty:
            lp = round(float(df_chart["Close"].iloc[-1]), 5)
            png_chart = render_mpf_candle_png(sym, df_chart, chart_tf, lp, mas_to_show, side_label, screener_num)
            requests.post(
                webhook_url,
                data={"payload_json": json.dumps({"content": f"🎯 **[S{screener_num}·{side_label}] {clean_name}** | Last: `{lp}` · `{chart_tf}` · {slot_str} MYT"})},
                files={"file": (f"{clean_name}_{chart_tf}.png", png_chart, "image/png")},
                timeout=30,
            )
            time.sleep(0.7)


def run_side_rules(rules_list, tf_cache, target_list):
    if not rules_list:
        return []
    out = []
    for sym in target_list:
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


def init_screener_state(prefix, default_long, default_short):
    if f"{prefix}_saved_long" not in st.session_state:
        st.session_state[f"{prefix}_saved_long"] = [dict(x) for x in default_long]
    if f"{prefix}_saved_short" not in st.session_state:
        st.session_state[f"{prefix}_saved_short"] = [dict(x) for x in default_short]
    if f"{prefix}_active_side" not in st.session_state:
        st.session_state[f"{prefix}_active_side"] = "LONG"
    if f"{prefix}_rules" not in st.session_state:
        st.session_state[f"{prefix}_rules"] = [dict(x) for x in st.session_state[f"{prefix}_saved_long"]]
    if f"{prefix}_version" not in st.session_state:
        st.session_state[f"{prefix}_version"] = 0
    if f"{prefix}_feedback" not in st.session_state:
        st.session_state[f"{prefix}_feedback"] = "Ready · Default LONG Setup loaded"
    if f"{prefix}_sent_long" not in st.session_state:
        st.session_state[f"{prefix}_sent_long"] = set()
    if f"{prefix}_sent_short" not in st.session_state:
        st.session_state[f"{prefix}_sent_short"] = set()
    if f"{prefix}_slot_5m" not in st.session_state:
        st.session_state[f"{prefix}_slot_5m"] = ""
    if f"{prefix}_slot_30m" not in st.session_state:
        st.session_state[f"{prefix}_slot_30m"] = ""
    if f"{prefix}_chart_tf" not in st.session_state:
        st.session_state[f"{prefix}_chart_tf"] = "30m" if prefix == "s2" else "15m"


init_screener_state("s1", DEFAULT_LONG_RULES_1, DEFAULT_SHORT_RULES_1)
init_screener_state("s2", DEFAULT_LONG_RULES_2, DEFAULT_SHORT_RULES_2)


@st.cache_data(ttl=60)
def get_cached_charts(tickers_tuple, tf):
    return fetch_tf_data(list(tickers_tuple), tf)


def render_screener_block(screener_num: int, prefix: str, default_long: list, default_short: list, current_myt: datetime, slot_5m: str, slot_30m: str, df_csm, df_ac, sel_csm_tf):
    banner_cls = "screener-banner-1" if screener_num == 1 else "screener-banner-2"
    marker_cls = "screener-block-1" if screener_num == 1 else "screener-block-2"

    with st.container(border=True):
        st.markdown(f"<div class='{marker_cls}'></div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='{banner_cls}'><h3 style='margin:0;'>🎛️ Multi-Timeframe Custom Indicator Screener - {screener_num}</h3></div>",
            unsafe_allow_html=True,
        )

        mode_col1, mode_col2, mode_col3, mode_col4, mode_col5, mode_col6 = st.columns([1.15, 1.15, 1.25, 1.25, 1.3, 1.3])
        with mode_col1:
            if st.button("🟢 Load LONG", key=f"{prefix}_load_long", use_container_width=True):
                st.session_state[f"{prefix}_active_side"] = "LONG"
                st.session_state[f"{prefix}_rules"] = [dict(x) for x in st.session_state[f"{prefix}_saved_long"]]
                st.session_state[f"{prefix}_version"] += 1
                st.session_state[f"{prefix}_feedback"] = f"✅ Loaded LONG Setup ({len(st.session_state[f'{prefix}_rules'])} rules) at {now_myt().strftime('%H:%M:%S')} MYT"
                st.toast(f"S{screener_num}: Loaded LONG Setup!", icon="🟢")
                st.rerun()
        with mode_col2:
            if st.button("🔴 Load SHORT", key=f"{prefix}_load_short", use_container_width=True):
                st.session_state[f"{prefix}_active_side"] = "SHORT"
                st.session_state[f"{prefix}_rules"] = [dict(x) for x in st.session_state[f"{prefix}_saved_short"]]
                st.session_state[f"{prefix}_version"] += 1
                st.session_state[f"{prefix}_feedback"] = f"✅ Loaded SHORT Setup ({len(st.session_state[f'{prefix}_rules'])} rules) at {now_myt().strftime('%H:%M:%S')} MYT"
                st.toast(f"S{screener_num}: Loaded SHORT Setup!", icon="🔴")
                st.rerun()
        with mode_col3:
            if st.button("↺ Default LONG", key=f"{prefix}_default_long", use_container_width=True):
                st.session_state[f"{prefix}_saved_long"] = [dict(x) for x in default_long]
                st.session_state[f"{prefix}_rules"] = [dict(x) for x in default_long]
                st.session_state[f"{prefix}_active_side"] = "LONG"
                st.session_state[f"{prefix}_version"] += 1
                st.session_state[f"{prefix}_feedback"] = f"↺ Restored Default LONG ({len(default_long)} rules) at {now_myt().strftime('%H:%M:%S')} MYT"
                st.toast(f"S{screener_num}: Restored Default LONG!", icon="🟢")
                st.rerun()
        with mode_col4:
            if st.button("↺ Default SHORT", key=f"{prefix}_default_short", use_container_width=True):
                st.session_state[f"{prefix}_saved_short"] = [dict(x) for x in default_short]
                st.session_state[f"{prefix}_rules"] = [dict(x) for x in default_short]
                st.session_state[f"{prefix}_active_side"] = "SHORT"
                st.session_state[f"{prefix}_version"] += 1
                st.session_state[f"{prefix}_feedback"] = f"↺ Restored Default SHORT ({len(default_short)} rules) at {now_myt().strftime('%H:%M:%S')} MYT"
                st.toast(f"S{screener_num}: Restored Default SHORT!", icon="🔴")
                st.rerun()
        with mode_col5:
            if st.button("💾 Save LONG Setup", key=f"{prefix}_save_long", use_container_width=True):
                st.session_state[f"{prefix}_saved_long"] = [dict(x) for x in st.session_state[f"{prefix}_rules"]]
                st.session_state[f"{prefix}_active_side"] = "LONG"
                st.session_state[f"{prefix}_feedback"] = f"💾 Saved LONG Setup ({len(st.session_state[f'{prefix}_rules'])} rules) at {now_myt().strftime('%H:%M:%S')} MYT"
                st.toast(f"S{screener_num}: Saved LONG Setup!", icon="💾")
                st.rerun()
        with mode_col6:
            if st.button("💾 Save SHORT Setup", key=f"{prefix}_save_short", use_container_width=True):
                st.session_state[f"{prefix}_saved_short"] = [dict(x) for x in st.session_state[f"{prefix}_rules"]]
                st.session_state[f"{prefix}_active_side"] = "SHORT"
                st.session_state[f"{prefix}_feedback"] = f"💾 Saved SHORT Setup ({len(st.session_state[f'{prefix}_rules'])} rules) at {now_myt().strftime('%H:%M:%S')} MYT"
                st.toast(f"S{screener_num}: Saved SHORT Setup!", icon="💾")
                st.rerun()

        side_badge = "🟢 LONG" if st.session_state[f"{prefix}_active_side"] == "LONG" else "🔴 SHORT"
        st.info(
            f"**Screener-{screener_num} Mode:** {side_badge}  |  "
            f"**Saved LONG Rules:** {len(st.session_state[f'{prefix}_saved_long'])}  |  "
            f"**Saved SHORT Rules:** {len(st.session_state[f'{prefix}_saved_short'])}  |  "
            f"**Last Action:** {st.session_state[f'{prefix}_feedback']}"
        )

        custom_tickers = st.text_input(
            "Extra Forex Tickers (comma-separated)",
            placeholder="e.g., EURUSD=X, GBPJPY=X",
            key=f"{prefix}_custom_tickers",
        )

        b1, b2, _ = st.columns([1.2, 1.2, 4])
        if b1.button("➕ Add Condition Rule", key=f"{prefix}_add_rule"):
            st.session_state[f"{prefix}_rules"].append(
                {"tf": "30m", "left_ind": "Price (Close)", "left_period": 1, "op": "Support on EMA 20", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 20, "fixed_val": 0.0}
            )
            st.session_state[f"{prefix}_version"] += 1
            st.session_state[f"{prefix}_feedback"] = f"➕ Added rule at {now_myt().strftime('%H:%M:%S')} MYT"
            st.rerun()
        if b2.button("🗑️ Clear All Rules", key=f"{prefix}_clear_rules"):
            st.session_state[f"{prefix}_rules"] = list()
            st.session_state[f"{prefix}_version"] += 1
            st.session_state[f"{prefix}_feedback"] = f"🗑️ Cleared rules at {now_myt().strftime('%H:%M:%S')} MYT"
            st.rerun()

        rv = st.session_state[f"{prefix}_version"]
        del_idx = list()
        for idx, r in enumerate(st.session_state[f"{prefix}_rules"]):
            cols = st.columns([1.0, 1.4, 0.9, 2.1, 1.1, 1.3, 0.9, 0.5])
            r["tf"] = cols[0].selectbox("Timeframe", TF_OPTS, index=TF_OPTS.index(r["tf"]) if r["tf"] in TF_OPTS else 0, key=f"{prefix}_tf_{rv}_{idx}")
            r["left_ind"] = cols[1].selectbox("Indicator A", IND_OPTS, index=IND_OPTS.index(r["left_ind"]) if r["left_ind"] in IND_OPTS else 0, key=f"{prefix}_li_{rv}_{idx}")
            r["left_period"] = cols[2].number_input("Period A", 1, 500, int(r["left_period"]), key=f"{prefix}_lp_{rv}_{idx}")
            r["op"] = cols[3].selectbox("Condition", OP_OPTS, index=OP_OPTS.index(r["op"]) if r["op"] in OP_OPTS else 0, key=f"{prefix}_op_{rv}_{idx}")
            if r["op"] in LEVEL_TARGET_OPS:
                r["right_mode"] = "Indicator"
                cols[4].text_input("Target", value="Level/MA", disabled=True, key=f"{prefix}_rmd_{rv}_{idx}")
            else:
                r["right_mode"] = cols[4].selectbox("Compare To", ["Indicator", "Fixed Value"], index=0 if r["right_mode"] == "Indicator" else 1, key=f"{prefix}_rm_{rv}_{idx}")
            if r["right_mode"] == "Indicator":
                r["right_ind"] = cols[5].selectbox("Indicator B", IND_OPTS, index=IND_OPTS.index(r["right_ind"]) if r["right_ind"] in IND_OPTS else 0, key=f"{prefix}_ri_{rv}_{idx}")
                r["right_period"] = cols[6].number_input("Period B", 1, 500, int(r["right_period"]), key=f"{prefix}_rp_{rv}_{idx}")
            else:
                r["fixed_val"] = cols[5].number_input("Value", -10000.0, 100000.0, float(r["fixed_val"]), key=f"{prefix}_fv_{rv}_{idx}")
            if cols[7].button("❌", key=f"{prefix}_del_{rv}_{idx}"):
                del_idx.append(idx)

        if del_idx:
            for i in sorted(del_idx, reverse=True):
                st.session_state[f"{prefix}_rules"].pop(i)
            st.session_state[f"{prefix}_version"] += 1
            st.rerun()

        default_scr_wh = get_secret(f"DISCORD_SCREENER{screener_num}_WEBHOOK", "")
        discord_webhook = st.text_input("🔔 Discord Webhook URL (Optional Manual/Web Alert)", value=default_scr_wh, type="password", key=f"{prefix}_webhook")

        target_list = FOREX_LIST[:]
        if custom_tickers.strip():
            target_list.extend([x.strip().upper() for x in custom_tickers.split(",") if x.strip()])
        target_list = [t for t in dict.fromkeys(target_list) if "MYR" not in t.upper()]

        sel_col1, sel_col2, auto_5m_col, auto_30m_col, scan_col = st.columns([0.75, 0.75, 2.05, 2.05, 1.5])
        run_long_filter = sel_col1.checkbox("LONG", value=True, key=f"{prefix}_chk_long")
        run_short_filter = sel_col2.checkbox("SHORT", value=True, key=f"{prefix}_chk_short")
        auto_discord_5m = auto_5m_col.checkbox("🔔 Send to Discord every 5 min (New Matches Only)", value=False, key=f"{prefix}_auto_5m")
        auto_discord_30m = auto_30m_col.checkbox("🕒 Send to Discord every 30 min (All Matches)", value=False, key=f"{prefix}_auto_30m")
        run_manual = scan_col.button(f"🚀 Run Scan ({len(target_list)} Forex Pairs)", type="primary", key=f"{prefix}_run_scan")

        default_chart_tf = "30m" if screener_num == 2 else "15m"
        selected_chart_tf = st.session_state.get(f"{prefix}_chart_tf", default_chart_tf)
        if selected_chart_tf not in CHART_TF_OPTS:
            selected_chart_tf = default_chart_tf
        selected_mas = st.session_state.get(f"{prefix}_mas", MA_OPTS)

        due_30m = bool(auto_discord_30m and discord_webhook.strip() and slot_30m != st.session_state[f"{prefix}_slot_30m"])
        due_5m = bool(auto_discord_5m and discord_webhook.strip() and slot_5m != st.session_state[f"{prefix}_slot_5m"])

        if run_manual or due_30m or due_5m:
            sides_to_run = []
            if run_long_filter:
                sides_to_run.append(("LONG", st.session_state[f"{prefix}_saved_long"]))
            if run_short_filter:
                sides_to_run.append(("SHORT", st.session_state[f"{prefix}_saved_short"]))

            if not sides_to_run:
                if run_manual:
                    st.warning("Please check at least one of LONG or SHORT before scanning.")
            else:
                all_tfs = []
                for _, rlist in sides_to_run:
                    all_tfs.extend([r["tf"] for r in rlist])
                req_tfs = list(dict.fromkeys(all_tfs))
                tf_cache = {tf: fetch_tf_data(target_list, tf) for tf in req_tfs}

                long_res = run_side_rules(st.session_state[f"{prefix}_saved_long"], tf_cache, target_list) if run_long_filter else []
                short_res = run_side_rules(st.session_state[f"{prefix}_saved_short"], tf_cache, target_list) if run_short_filter else []

                st.session_state[f"{prefix}_results"] = {
                    "LONG": long_res,
                    "SHORT": short_res,
                    "enabled_sides": [s for s, _ in sides_to_run],
                    "scanned_at": current_myt.strftime("%H:%M:%S MYT"),
                }

                cur_long_syms = {x["Ticker"] for x in long_res}
                cur_short_syms = {x["Ticker"] for x in short_res}

                if due_30m:
                    st.session_state[f"{prefix}_slot_30m"] = slot_30m
                    st.session_state[f"{prefix}_slot_5m"] = slot_5m
                    st.session_state[f"{prefix}_sent_long"] = cur_long_syms
                    st.session_state[f"{prefix}_sent_short"] = cur_short_syms
                    if run_long_filter and long_res:
                        push_discord_matches(discord_webhook, screener_num, "LONG", long_res, "30-Min All Matches", slot_30m, df_csm, df_ac, sel_csm_tf, selected_chart_tf, selected_mas)
                    if run_short_filter and short_res:
                        push_discord_matches(discord_webhook, screener_num, "SHORT", short_res, "30-Min All Matches", slot_30m, df_csm, df_ac, sel_csm_tf, selected_chart_tf, selected_mas)
                elif due_5m:
                    st.session_state[f"{prefix}_slot_5m"] = slot_5m
                    new_long = [x for x in long_res if x["Ticker"] not in st.session_state[f"{prefix}_sent_long"]]
                    new_short = [x for x in short_res if x["Ticker"] not in st.session_state[f"{prefix}_sent_short"]]
                    st.session_state[f"{prefix}_sent_long"] = cur_long_syms
                    st.session_state[f"{prefix}_sent_short"] = cur_short_syms
                    if run_long_filter and new_long:
                        push_discord_matches(discord_webhook, screener_num, "LONG", new_long, "5-Min New Matches Only", slot_5m, df_csm, df_ac, sel_csm_tf, selected_chart_tf, selected_mas)
                    if run_short_filter and new_short:
                        push_discord_matches(discord_webhook, screener_num, "SHORT", new_short, "5-Min New Matches Only", slot_5m, df_csm, df_ac, sel_csm_tf, selected_chart_tf, selected_mas)

        res_bundle = st.session_state.get(f"{prefix}_results")
        if res_bundle:
            enabled = res_bundle.get("enabled_sides", [])
            long_items = res_bundle.get("LONG", [])
            short_items = res_bundle.get("SHORT", [])
            both_enabled = ("LONG" in enabled) and ("SHORT" in enabled)

            st.markdown("---")
            tb1, tb2 = st.columns([2, 3])
            chart_tf = tb1.radio("Chart Timeframe", CHART_TF_OPTS, index=CHART_TF_OPTS.index(selected_chart_tf), horizontal=True, key=f"{prefix}_chart_tf")
            show_mas = tb2.multiselect(
                "Moving Averages",
                MA_OPTS,
                default=[m for m in selected_mas if m in MA_OPTS],
                key=f"{prefix}_mas",
            )

            def render_side_charts(side_name, items):
                badge_color = "#089981" if side_name == "LONG" else "#F23645"
                st.markdown(f"<h4 style='color:{badge_color};'>{'🟢' if side_name == 'LONG' else '🔴'} Screener-{screener_num} {side_name} ({len(items)})</h4>", unsafe_allow_html=True)
                if not items:
                    st.info(f"No {side_name} charts.")
                    return
                syms = [x["Ticker"] for x in items[:12]]
                raw_c, n4h_c = get_cached_charts(tuple(syms), chart_tf)
                for item in items[:12]:
                    sym = item["Ticker"]
                    df_c = extract_sym_df(raw_c, sym, n4h_c)
                    if not df_c.empty:
                        lp = round(float(df_c["Close"].iloc[-1]), 5)
                        st.plotly_chart(build_candle_fig(sym, df_c, chart_tf, lp, show_mas, side_name, screener_num), use_container_width=True)

            st.markdown("---")
            if both_enabled:
                c_left, c_div, c_right = st.columns([10, 0.15, 10])
                with c_left:
                    render_side_charts("LONG", long_items)
                with c_div:
                    st.markdown("<div style='border-left: 2px solid #888; height: 1400px; margin: auto;'></div>", unsafe_allow_html=True)
                with c_right:
                    render_side_charts("SHORT", short_items)
            elif "LONG" in enabled:
                render_side_charts("LONG", long_items)
            elif "SHORT" in enabled:
                render_side_charts("SHORT", short_items)

        return bool(auto_discord_5m or auto_discord_30m)


# ================= 页面路由 =================
if st.session_state["active_page"] == "Calendar":
    render_economic_calendar_page()
else:
    render_position_sizer()
    st.markdown("---")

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
        ch1.markdown("**Currency Relative Strength Curve (0 - 100) · MYT**")
        sel_csm_tf = ch2.radio("Curve TF", ["M15", "H1", "H4", "D1"], index=1, horizontal=True, label_visibility="collapsed")
        df_ac = curve_dfs.get(sel_csm_tf, pd.DataFrame())
        if not df_ac.empty:
            st.plotly_chart(build_csm_figure(df_ac), use_container_width=True)

    st.markdown("---")

    current_myt = now_myt()
    slot_5m = current_myt.strftime("%Y-%m-%d %H:") + f"{(current_myt.minute // 5) * 5:02d}"
    slot_30m = current_myt.strftime("%Y-%m-%d %H:") + f"{(current_myt.minute // 30) * 30:02d}"

    any_auto_1 = render_screener_block(1, "s1", DEFAULT_LONG_RULES_1, DEFAULT_SHORT_RULES_1, current_myt, slot_5m, slot_30m, df_csm, df_ac, sel_csm_tf)
    any_auto_2 = render_screener_block(2, "s2", DEFAULT_LONG_RULES_2, DEFAULT_SHORT_RULES_2, current_myt, slot_5m, slot_30m, df_csm, df_ac, sel_csm_tf)

    if any_auto_1 or any_auto_2:
        cur = now_myt()
        next_min = ((cur.minute // 5) + 1) * 5
        next_run = cur.replace(minute=0, second=1, microsecond=0) + pd.Timedelta(minutes=next_min)
        sleep_sec = max(5.0, min(300.0, (next_run - cur).total_seconds()))
        time.sleep(sleep_sec)
        st.rerun()
    elif auto_refresh:
        time.sleep(60)
        st.rerun()
