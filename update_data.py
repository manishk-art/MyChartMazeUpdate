import io
import json
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import yfinance as yf


def get_nse_universe():
    """Dynamically fetches NSE index constituents from Wikipedia + custom_tickers.json."""
    symbols = set()

    # 1. Load user's custom tickers added from the website
    if os.path.exists("custom_tickers.json"):
        try:
            with open("custom_tickers.json", "r") as f:
                for s in json.load(f):
                    clean = str(s).strip().upper()
                    if clean:
                        symbols.add(clean if clean.endswith(".NS") else f"{clean}.NS")
        except Exception as e:
            print(f"Note reading custom_tickers.json: {e}")

    # 2. Fetch live Nifty 50 & Nifty Next 50 from Wikipedia
    wiki_urls = [
        "https://en.wikipedia.org/wiki/NIFTY_50",
        "https://en.wikipedia.org/wiki/NIFTY_Next_50"
    ]
    headers = {"User-Agent": "MyChartMazeBot/1.0"}
    for url in wiki_urls:
        try:
            res = requests.get(url, headers=headers, timeout=15)
            tables = pd.read_html(io.StringIO(res.text))
            for tbl in tables:
                cols = [str(c).lower() for c in tbl.columns]
                if "symbol" in cols:
                    sym_col = tbl.columns[cols.index("symbol")]
                    for s in tbl[sym_col].dropna():
                        clean = str(s).strip().upper().replace(".NS", "")
                        if clean.isalnum() or "-" in clean or "&" in clean:
                            symbols.add(f"{clean}.NS")
        except Exception as e:
            print(f"Wiki fetch note for {url}: {e}")

    print(f"Dynamically loaded {len(symbols)} stocks.")
    return sorted(list(symbols))


NSE_STOCKS = get_nse_universe()

SECTORS = {
    "Nifty Auto": "^CNXAUTO",
    "Nifty IT": "^CNXIT",
    "Nifty Bank": "^NSEBANK",
    "Nifty PSU Bank": "^CNXPSUBANK",
    "Nifty Private Bank": "NIFTY_PVT_BANK.NS",
    "Nifty Financial Services": "NIFTY_FIN_SERVICE.NS",
    "Nifty Pharma": "^CNXPHARMA",
    "Nifty Healthcare": "NIFTY_HEALTHCARE.NS",
    "Nifty Metal": "^CNXMETAL",
    "Nifty FMCG": "^CNXFMCG",
    "Nifty Energy": "^CNXENERGY",
    "Nifty Realty": "^CNXREALTY",
    "Nifty Media": "^CNXMEDIA",
    "Nifty Infra": "^CNXINFRA",
    "Nifty Commodities": "^CNXCMDT",
    "Nifty Consumption": "^CNXCONSUM",
    "Nifty PSE": "^CNXPSE",
    "Nifty Midcap 100": "NIFTY_MIDCAP_100.NS",
    "Nifty Smallcap 100": "^CNXSC"
}


def analyze_stock(df, nifty_ret_3m, symbol):
    """Computes technical indicators and setups for a single ticker DataFrame."""
    df = df.dropna()
    if len(df) < 65:
        return None

    close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2])
    pct_change = ((close - prev_close) / prev_close) * 100

    ema10 = float(df["Close"].ewm(span=10, adjust=False).mean().iloc[-1])
    ema20 = float(df["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(df["Close"].ewm(span=50, adjust=False).mean().iloc[-1])
    sma200 = float(df["Close"].rolling(200).mean().iloc[-1]) if len(df) >= 200 else 0.0

    vol = float(df["Volume"].iloc[-1])
    avg_vol20 = float(df["Volume"].rolling(20).mean().iloc[-1])
    rel_vol = round(vol / avg_vol20, 2) if avg_vol20 > 0 else 0.0

    high_52w = float(df["High"].rolling(252, min_periods=1).max().iloc[-1])
    dist_52w = round(((close - high_52w) / high_52w) * 100, 2)
    range_5d = ((float(df["High"].iloc[-5:].max()) - float(df["Low"].iloc[-5:].min())) / close) * 100

    stock_ret_3m = (close / float(df["Close"].iloc[-63]) - 1) * 100
    rs_score = round(stock_ret_3m - nifty_ret_3m, 2)

    setups = []
    if sma200 > 0 and close > ema20 > ema50 > sma200:
        setups.append("Stage 2 Uptrend")
    if range_5d < 4.5 and close > ema20:
        setups.append("Tight Setup")
    if rel_vol > 1.8 and pct_change > 2.0:
        setups.append("Volume Breakout")
    if dist_52w > -5.0:
        setups.append("Near 52W High")

    return {
        "symbol": symbol,
        "close": round(close, 2),
        "change_pct": round(pct_change, 2),
        "ema10": round(ema10, 2),
        "ema20": round(ema20, 2),
        "ema50": round(ema50, 2),
        "sma200": round(sma200, 2),
        "rel_vol": rel_vol,
        "dist_52w_pct": dist_52w,
        "rs_vs_nifty": rs_score,
        "setups": setups
    }


def run_screener():
    print(f"Downloading NSE data for {len(NSE_STOCKS)} stocks...")
    nifty = yf.download("^NSEI", period="2y", progress=False)
    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = nifty.columns.get_level_values(0)
    nifty = nifty.dropna()
    nifty_ret_3m = (nifty["Close"].iloc[-1] / nifty["Close"].iloc[-63] - 1) * 100

    data = yf.download(NSE_STOCKS, period="1y", group_by="ticker", progress=False)
    results = []
    above_20, above_50, above_200, valid_200_count = 0, 0, 0, 0

    for ticker in NSE_STOCKS:
        try:
            stock_info = analyze_stock(data[ticker], nifty_ret_3m, ticker.replace(".NS", ""))
            if not stock_info:
                continue

            results.append(stock_info)
            close = stock_info["close"]
            if close > stock_info["ema20"]:
                above_20 += 1
            if close > stock_info["ema50"]:
                above_50 += 1
            if stock_info["sma200"] > 0:
                valid_200_count += 1
                if close > stock_info["sma200"]:
                    above_200 += 1
        except Exception as e:
            print(f"Skipping {ticker}: {e}")

    valid_count = len(results)
    breadth = {
        "total_scanned": valid_count,
        "above_20ema_pct": round((above_20 / valid_count) * 100, 1) if valid_count else 0,
        "above_50ema_pct": round((above_50 / valid_count) * 100, 1) if valid_count else 0,
        "above_200sma_pct": round((above_200 / valid_200_count) * 100, 1) if valid_200_count else 0,
    }

    # Batch download all sector indices in 1 HTTP call instead of 19 sequential calls
    sector_rrg = []
    nifty_weekly = nifty["Close"].resample("W-FRI").last().dropna()
    sector_tickers = list(SECTORS.values())
    sector_data = yf.download(sector_tickers, period="2y", group_by="ticker", progress=False)

    for name, sym in SECTORS.items():
        try:
            sdf = sector_data[sym].dropna()
            sec_weekly = sdf["Close"].resample("W-FRI").last().dropna()

            common_idx = sec_weekly.index.intersection(nifty_weekly.index)
            sec_w = sec_weekly.loc[common_idx]
            nif_w = nifty_weekly.loc[common_idx]
            if len(sec_w) < 30:
                continue

            rs_line = (sec_w / nif_w) * 100
            rs_ratio_raw = (rs_line / rs_line.rolling(12).mean()) * 100
            rs_ratio_smooth = rs_ratio_raw.ewm(span=6, adjust=False).mean()

            rs_mom_raw = (rs_ratio_smooth / rs_ratio_smooth.shift(4)) * 100
            rs_mom_smooth = rs_mom_raw.ewm(span=5, adjust=False).mean()

            tail = []
            for offset in [-6, -5, -4, -3, -2, -1]:
                r_val = float(rs_ratio_smooth.iloc[offset])
                m_val = float(rs_mom_smooth.iloc[offset])
                if not (np.isnan(r_val) or np.isnan(m_val)):
                    tail.append({"x": round(r_val, 2), "y": round(m_val, 2)})

            if not tail:
                continue

            rs_ratio = tail[-1]["x"]
            rs_mom = tail[-1]["y"]
            quadrant = (
                "Leading" if rs_ratio >= 100 and rs_mom >= 100 else
                "Weakening" if rs_ratio >= 100 and rs_mom < 100 else
                "Lagging" if rs_ratio < 100 and rs_mom < 100 else
                "Improving"
            )
            sector_rrg.append({
                "sector": name.replace("Nifty ", ""),
                "rs_ratio": rs_ratio,
                "rs_momentum": rs_mom,
                "quadrant": quadrant,
                "tail": tail
            })
        except Exception as e:
            print(f"Skipping sector {name}: {e}")

    return results, breadth, sector_rrg


def fetch_ipos():
    """Fetches live, upcoming, and recent Indian IPOs from public JSON endpoints."""
    print("Fetching Indian IPO data...")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://investorgain.com"
    }
    ipos = []

    # Primary: InvestorGain live IPO & GMP JSON feed
    try:
        api_url = "https://investorgain.com"
        res = requests.get(api_url, headers=headers, timeout=15)
        if res.status_code == 200:
            rows = res.json().get("reportTableData", [])
            for r in rows[:20]:
                raw_name = str(r.get("Name", "") or r.get("IPO", ""))
                comp = raw_name.split(">")[-2].split("<")[0].strip() if "<a" in raw_name else raw_name.strip()
                if not comp:
                    continue
                clean_sym = "".join(ch for ch in comp.upper() if ch.isalnum())[:12]
                gmp_val = str(r.get("GMP", "-")).split("<")[0].strip()
                sub_val = str(r.get("Sub", "-")).split("<")[0].strip()
                gmp_sub = f"{gmp_val} ({sub_val})" if sub_val not in ("-", "", "None") else gmp_val

                ipos.append({
                    "company": comp,
                    "symbol": clean_sym,
                    "status": str(r.get("Status", "Active / Upcoming")).split("<")[0].strip() or "Active",
                    "open_date": str(r.get("Open", "-")).strip(),
                    "close_date": str(r.get("Close", "-")).strip(),
                    "price_band": str(r.get("Price", "TBA")).strip(),
                    "subscription_times": gmp_sub or "-"
                })
            if ipos:
                print(f"Loaded {len(ipos)} Indian IPOs from InvestorGain JSON API.")
                return ipos
    except Exception as e:
        print(f"InvestorGain JSON API note: {e}")

    # Fallback: BSE India Public Issues JSON API (cloud-friendly)
    try:
        bse_url = "https://bseindia.com"
        res = requests.get(bse_url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://bseindia.com"}, timeout=15)
        if res.status_code == 200:
            for item in res.json().get("Table", [])[:20]:
                comp = str(item.get("Scrip_Name", "")).strip()
                if not comp:
                    continue
                ipos.append({
                    "company": comp,
                    "symbol": "".join(ch for ch in comp.upper() if ch.isalnum())[:12],
                    "status": str(item.get("Status", "Open / Upcoming")).strip(),
                    "open_date": str(item.get("Start_Dt", "-")).strip(),
                    "close_date": str(item.get("End_Dt", "-")).strip(),
                    "price_band": str(item.get("Offer_Price", "TBA")).strip(),
                    "subscription_times": "-"
                })
            if ipos:
                print(f"Loaded {len(ipos)} Indian IPOs from BSE API.")
                return ipos
    except Exception as e:
        print(f"BSE IPO fallback note: {e}")

    return ipos


def update_single_stock(symbol):
    """Fast-path: scans only 1 stock and merges it into existing market_data.json."""
    clean = symbol.strip().upper().replace(".NS", "")
    ticker = f"{clean}.NS"
    print(f"Fast single-stock scan for {ticker}...")

    nifty = yf.download("^NSEI", period="1y", progress=False)
    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = nifty.columns.get_level_values(0)
    nifty = nifty.dropna()
    nifty_ret_3m = (nifty["Close"].iloc[-1] / nifty["Close"].iloc[-63] - 1) * 100

    df = yf.download(ticker, period="1y", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    new_entry = analyze_stock(df, nifty_ret_3m, clean)
    if not new_entry:
        print(f"Insufficient data for {ticker}")
        return

    existing = {"market_breadth": {}, "sector_rrg": [], "stocks": [], "ipos": []}
    if os.path.exists("market_data.json"):
        with open("market_data.json", "r") as f:
            existing = json.load(f)

    stocks = [s for s in existing.get("stocks", []) if s.get("symbol") != clean]
    stocks.append(new_entry)
    stocks.sort(key=lambda x: x["symbol"])

    existing["stocks"] = stocks
    existing["last_updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if "total_scanned" in existing.get("market_breadth", {}):
        existing["market_breadth"]["total_scanned"] = len(stocks)

    with open("market_data.json", "w") as f:
        json.dump(existing, f, indent=2)
    print(f"Merged {clean} into market_data.json in fast mode!")


if __name__ == "__main__":
    target = (os.environ.get("TARGET_TICKER") or "").strip()
    if target:
        update_single_stock(target)
    else:
        stocks, breadth, sectors = run_screener()
        ipos = fetch_ipos()

        output = {
            "last_updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "market_breadth": breadth,
            "sector_rrg": sectors,
            "stocks": stocks,
            "ipos": ipos
        }

        with open("market_data.json", "w") as f:
            json.dump(output, f, indent=2)
        print(f"Saved market_data.json with {len(stocks)} stocks and {len(sectors)} sectors!")
