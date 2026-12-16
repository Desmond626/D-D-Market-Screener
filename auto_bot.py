import os
import yfinance as yf
import pandas as pd
import requests

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK")
PAIRS = [
    "EURUSD=X", "USDJPY=X", "GBPUSD=X", "AUDUSD=X", "USDCAD=X",
    "USDCHF=X", "NZDUSD=X", "EURJPY=X", "GBPJPY=X", "EURGBP=X",
    "AUDJPY=X", "EURAUD=X", "EURCAD=X", "EURCHF=X", "EURNZD=X",
    "GBPAUD=X", "GBPCAD=X", "GBPCHF=X", "GBPNZD=X", "AUDCAD=X",
    "AUDCHF=X", "AUDNZD=X", "NZDCAD=X", "NZDCHF=X", "NZDJPY=X",
    "CADJPY=X", "CADCHF=X", "CHFJPY=X", "GC=F", "CL=F"
]

def run_bot():
    if not WEBHOOK_URL:
        return
    d15 = yf.download(PAIRS, period="1mo", interval="15m", group_by="ticker", threads=True, progress=False)
    d1h = yf.download(PAIRS, period="3mo", interval="1h", group_by="ticker", threads=True, progress=False)
    hits = list()

    for sym in PAIRS:
        try:
            df15 = d15[sym].dropna(subset=['Close'])
            df1h = d1h[sym].dropna(subset=['Close'])
            if len(df15) < 205 or len(df1h) < 205:
                continue

            c15, l15 = float(df15['Close'].iloc[-1]), float(df15['Low'].iloc[-1])
            ema50_15 = float(df15['Close'].ewm(span=50, adjust=False).mean().iloc[-1])
            sma200_15 = float(df15['Close'].rolling(200).mean().iloc[-1])

            ema18_1h = float(df1h['Close'].ewm(span=18, adjust=False).mean().iloc[-1])
            sma50_1h = float(df1h['Close'].rolling(50).mean().iloc[-1])
            sma200_1h = float(df1h['Close'].rolling(200).mean().iloc[-1])

            dist_pct = (c15 - ema50_15) / ema50_15 * 100
            cond_15m_support = (l15 <= ema50_15 * 1.0015 and c15 >= ema50_15) or (0.0 <= dist_pct <= 0.35)
            cond_15m_trend = ema50_15 > sma200_15
            cond_1h_trend = ema18_1h > sma50_1h > sma200_1h

            if cond_15m_support and cond_15m_trend and cond_1h_trend:
                hits.append(f"• **{sym}** | Price: `{c15:.5f}` | 15m EMA50: `{ema50_15:.5f}`")
        except Exception:
            continue

    if hits:
        msg = "🚨 **5-Min Cloud Screener Signal (15m Support + 1h Alignment):**\n" + "\n".join(hits)
        requests.post(WEBHOOK_URL, json={"content": msg})

if __name__ == "__main__":
    run_bot()
