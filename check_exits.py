import json
import os
import pandas as pd
import requests
import yfinance as yf

BOT_TOKEN = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
CHAT_ID = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()


def send_telegram(message):
    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram credentials missing.")
        return

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": message,
        "parse_mode": "Markdown"
    }
    res = requests.post(url, json=payload, timeout=10)
    print(f"Telegram status: {res.status_code} | Response: {res.text}")


def check_positions():
    if not os.path.exists("positions.json"):
        print("No positions.json found.")
        return

    with open("positions.json", "r") as f:
        positions = json.load(f)

    if not positions:
        print("Positions list is empty.")
        return

    tickers = sorted(list({
        (pos["symbol"].strip().upper() if pos["symbol"].strip().upper().endswith(".NS")
         else f"{pos['symbol'].strip().upper()}.NS")
        for pos in positions if pos.get("symbol")
    }))

    if not tickers:
        print("No valid tickers found in positions.json.")
        return

    # Batch download all tracked position tickers in a single HTTP request
    raw_data = yf.download(tickers, period="1y", group_by="ticker", progress=False)

    alerts = []
    for pos in positions:
        sym = pos["symbol"].strip().upper().replace(".NS", "")
        ticker = f"{sym}.NS"
        entry = float(pos["entry"])
        qty = int(pos["qty"])
        rule = pos["rule"]
        custom_val = pos.get("custom_val")

        try:
            df = raw_data if len(tickers) == 1 else raw_data[ticker]
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna()

            if len(df) < 20:
                print(f"Not enough historical data for {sym}.")
                continue

            close = float(df["Close"].iloc[-1])
            ema10 = float(df["Close"].ewm(span=10, adjust=False).mean().iloc[-1])
            ema20 = float(df["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
            ema50 = float(df["Close"].ewm(span=50, adjust=False).mean().iloc[-1])
            sma200 = float(df["Close"].rolling(200).mean().iloc[-1]) if len(df) >= 200 else 0.0

            triggered = False
            reason = ""

            if rule == "EMA_10" and close < ema10:
                triggered = True
                reason = f"Closed below *10-Day EMA* (₹{ema10:.2f})"
            elif rule == "EMA_20" and close < ema20:
                triggered = True
                reason = f"Closed below *20-Day EMA* (₹{ema20:.2f})"
            elif rule == "EMA_50" and close < ema50:
                triggered = True
                reason = f"Closed below *50-Day EMA* (₹{ema50:.2f})"
            elif rule == "SMA_200" and sma200 > 0 and close < sma200:
                triggered = True
                reason = f"Closed below *200-Day SMA* (₹{sma200:.2f})"
            elif rule == "HARD_SL" and custom_val and close <= float(custom_val):
                triggered = True
                reason = f"Hit *Hard Stop-Loss* (₹{float(custom_val):.2f})"

            if triggered:
                pnl = (close - entry) * qty
                pnl_pct = ((close - entry) / entry) * 100
                alerts.append(
                    f"🚨 *EXIT ALERT: {sym}*\n"
                    f"• Close: *₹{close:.2f}*\n"
                    f"• Trigger: {reason}\n"
                    f"• P&L: *₹{pnl:+.2f} ({pnl_pct:+.2f}%)*"
                )
        except Exception as e:
            print(f"Error checking {sym}: {e}")

    if alerts:
        full_msg = "📊 *NSE Position Watchdog Report*\n\n" + "\n\n".join(alerts)
        send_telegram(full_msg)
    else:
        print("All positions are above their exit levels.")


if __name__ == "__main__":
    check_positions()
