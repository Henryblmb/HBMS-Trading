#!/usr/bin/env python3
"""
HBMS Trading Screener v6.3 – SP500/DAX/HSI Edition
Fast Polygon OHLC/snapshot data, yfinance fallbacks for unsupported symbols.
"""

import argparse, base64, datetime, html, io, json, math, os, re, time, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote
import numpy as np
import pandas as pd
import yfinance as yf
import requests
from pathlib import Path
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

requests.packages.urllib3.disable_warnings(requests.packages.urllib3.exceptions.InsecureRequestWarning)
warnings.filterwarnings("ignore", message="Skipping features without any observed values")


def load_dotenv(path=".env"):
    env_path = Path(path)
    if not env_path.is_absolute():
        env_path = Path(__file__).resolve().parent / env_path
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv()

POLYGON_API_KEY = os.getenv("POLYGON_API_KEY", "").strip()
EODHD_API_KEY = os.getenv("EODHD_API_KEY", "").strip()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
GITHUB_REPO  = "Henryblmb/HBMS-Trading"
GITHUB_FILE  = "data.json"
WASHED_OUT_HISTORY_FILE = "washed_out_bottom_picker_history.json"
MAX_WORKERS = int(os.getenv("SCREENER_WORKERS", "16"))

HY_BREADTH_SYMBOLS = [
    "HYG", "JNK", "SJNK", "SHYG", "USHY", "HYLB", "SPHY", "ANGL",
    "FALN", "HYLS", "PHB", "HYGH", "HYHG", "BKLN", "SRLN", "FTSL",
    "LQD", "VCIT", "VCSH", "IGSB", "IGIB", "EMB",
]

RETURN_HISTOGRAM_SYMBOLS = [
    {"t": "SPY", "n": "S&P 500 ETF", "g": "Index ETF"},
    {"t": "QQQ", "n": "Nasdaq 100 ETF", "g": "Index ETF"},
    {"t": "DIA", "n": "Dow Jones ETF", "g": "Index ETF"},
    {"t": "IWM", "n": "Russell 2000 ETF", "g": "Index ETF"},
    {"t": "GLD", "n": "SPDR Gold Shares", "g": "Commodity ETF"},
    {"t": "SLV", "n": "iShares Silver Trust", "g": "Commodity ETF"},
    {"t": "XLK", "n": "Technology Select Sector", "g": "Sector ETF"},
    {"t": "XLE", "n": "Energy Select Sector", "g": "Sector ETF"},
    {"t": "XLF", "n": "Financials Select Sector", "g": "Sector ETF"},
    {"t": "XLI", "n": "Industrials Select Sector", "g": "Sector ETF"},
    {"t": "XLV", "n": "Health Care Select Sector", "g": "Sector ETF"},
    {"t": "XLY", "n": "Consumer Discretionary", "g": "Sector ETF"},
    {"t": "XLP", "n": "Consumer Staples", "g": "Sector ETF"},
    {"t": "XLU", "n": "Utilities Select Sector", "g": "Sector ETF"},
    {"t": "XLB", "n": "Materials Select Sector", "g": "Sector ETF"},
    {"t": "XLRE", "n": "Real Estate Select Sector", "g": "Sector ETF"},
    {"t": "XLC", "n": "Communication Services", "g": "Sector ETF"},
    {"t": "SOXX", "n": "iShares Semiconductor ETF", "g": "Semiconductors"},
    {"t": "SMH", "n": "VanEck Semiconductor ETF", "g": "Semiconductors"},
    {"t": "^SOX", "n": "PHLX Semiconductor Index", "g": "Semiconductors"},
    {"t": "IGV", "n": "Expanded Tech-Software ETF", "g": "Industry ETF"},
    {"t": "XBI", "n": "Biotech ETF", "g": "Industry ETF"},
    {"t": "KRE", "n": "Regional Banking ETF", "g": "Industry ETF"},
    {"t": "IYR", "n": "US Real Estate ETF", "g": "Industry ETF"},
    {"t": "XME", "n": "Metals & Mining ETF", "g": "Industry ETF"},
    {"t": "OIH", "n": "Oil Services ETF", "g": "Industry ETF"},
    {"t": "XRT", "n": "Retail ETF", "g": "Industry ETF"},
]

DAILY_CHANGE_SYMBOLS = [
    {"t": "SPY", "n": "S&P 500 ETF", "g": "Index ETF"},
    {"t": "QQQ", "n": "Nasdaq 100 ETF", "g": "Index ETF"},
    {"t": "IWM", "n": "Russell 2000 ETF", "g": "Index ETF"},
    {"t": "DIA", "n": "Dow Jones ETF", "g": "Index ETF"},
]

WASHED_OUT_HORIZONS = {
    "1M": 21,
    "3M": 63,
    "6M": 126,
    "9M": 189,
    "12M": 252,
}
WASHED_OUT_TARGET_WIN_RATE = 90.0
WASHED_OUT_MODEL_MIN_EVENTS = 10

# ─── HB Research US Technology Momentum ──────────────────────────────
# Public PTF framework: technology relative strength, score-weighted names and
# quarterly reconstitution.  This is a transparent *shadow model*, not a claim
# to reproduce Nasdaq Dorsey Wright's proprietary Point & Figure score.
PTF_HOLDINGS_API = (
    "https://dng-api.invesco.com/cache/v1/accounts/en_US/shareclasses/"
    "46137V811/holdings/fund?idType=cusip&productType=ETF"
)
PTF_MODEL_CORE_TICKERS = {
    "AAPL", "ADBE", "ADI", "ADP", "ADSK", "AMAT", "AMD", "ANET", "APH", "APP", "AVGO",
    "CDNS", "CRWD", "CRM", "CSCO", "CSGP", "DELL", "DDOG", "FICO", "FTNT", "GLW", "GDDY",
    "GOOG", "GOOGL", "HPE", "HPQ", "IBM", "INTC", "INTU", "KEYS", "KLAC", "LRCX", "MCHP",
    "META", "MPWR", "MRVL", "MSFT", "MSI", "MU", "NOW", "NTAP", "NVDA", "NXPI", "ON", "ORCL",
    "PANW", "PLTR", "PTC", "QCOM", "ROP", "SMCI", "SNPS", "STX", "SWKS", "TER", "TRMB",
    "TTD", "TTWO", "TXN", "TYL", "VRSN", "WDAY", "WDC", "ZBRA", "AMZN", "NFLX",
}
PTF_MODEL_LOOKBACKS = ((63, 0.20, "3m"), (126, 0.30, "6m"), (252, 0.50, "12m"))
PTF_MODEL_TOP_N = 30
PTF_MODEL_FALLBACK_TICKERS = [
    "MU", "SNDK", "KLAC", "WDC", "STX", "AXTI", "WULF", "PENG", "LRCX", "AMD", "AEHR", "AAOI",
    "DELL", "AMAT", "SMTC", "DOCN", "ICHR", "FORM", "TER", "ATEX", "ACMR", "LSCC", "AMKR", "MTSI",
    "APPS", "UCTT", "CRDO", "MRVL", "ON", "RIOT", "PDFS", "POWI", "ADEA", "DGII", "ACLS", "CEVA",
]



class PolygonClient:
    BASE = "https://api.polygon.io"

    def __init__(self, api_key):
        self.api_key = api_key
        self.session = requests.Session()

    @property
    def enabled(self):
        return bool(self.api_key)

    def get(self, path, params=None, retries=3, timeout=25):
        if not self.enabled:
            return None
        params = dict(params or {})
        params["apiKey"] = self.api_key
        url = self.BASE + path
        for attempt in range(retries):
            try:
                r = self.session.get(url, params=params, timeout=timeout)
                if r.status_code == 429 and attempt < retries - 1:
                    time.sleep(1.5 + attempt * 2)
                    continue
                if r.status_code >= 400:
                    if attempt < retries - 1 and r.status_code in (408, 429, 500, 502, 503, 504):
                        time.sleep(1 + attempt * 2)
                        continue
                    return None
                return r.json()
            except Exception:
                if attempt < retries - 1:
                    time.sleep(1 + attempt * 2)
        return None

    def get_url(self, url, retries=3, timeout=30):
        if not self.enabled:
            return None
        sep = "&" if "?" in url else "?"
        if "apiKey=" not in url:
            url = f"{url}{sep}apiKey={self.api_key}"
        for attempt in range(retries):
            try:
                r = self.session.get(url, timeout=timeout)
                if r.status_code == 429 and attempt < retries - 1:
                    time.sleep(1.5 + attempt * 2)
                    continue
                if r.status_code >= 400:
                    if attempt < retries - 1 and r.status_code in (408, 429, 500, 502, 503, 504):
                        time.sleep(1 + attempt * 2)
                        continue
                    return None
                return r.json()
            except Exception:
                if attempt < retries - 1:
                    time.sleep(1 + attempt * 2)
        return None

    def aggs(self, ticker, years=2, multiplier=1, timespan="day"):
        end = datetime.date.today()
        start = end - datetime.timedelta(days=int(years * 370) + 10)
        path = f"/v2/aggs/ticker/{quote(ticker, safe=':')}/range/{multiplier}/{timespan}/{start}/{end}"
        data = self.get(path, {"adjusted": "true", "sort": "asc", "limit": 50000})
        rows = (data or {}).get("results") or []
        if not rows:
            return None
        df = pd.DataFrame(rows)
        df["Date"] = pd.to_datetime(df["t"], unit="ms").dt.tz_localize(None)
        df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
        if "Volume" not in df.columns:
            df["Volume"] = 0
        return df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].sort_index()

    def dividends(self, ticker, start_date, end_date):
        if not self.enabled:
            return []
        params = {
            "ticker": ticker,
            "ex_dividend_date.gte": str(start_date),
            "ex_dividend_date.lte": str(end_date),
            "sort": "ex_dividend_date",
            "order": "asc",
            "limit": 1000,
        }
        data = self.get("/v3/reference/dividends", params, timeout=30)
        rows = list((data or {}).get("results") or [])
        next_url = (data or {}).get("next_url")
        while next_url:
            data = self.get_url(next_url, timeout=30)
            rows.extend((data or {}).get("results") or [])
            next_url = (data or {}).get("next_url")
        return rows

    def reference_tickers(self, market="stocks", active=True, ticker_type="CS", limit=1000):
        if not self.enabled:
            return []
        params = {
            "market": market,
            "active": str(active).lower(),
            "limit": limit,
            "sort": "ticker",
            "order": "asc",
        }
        if ticker_type:
            params["type"] = ticker_type
        data = self.get("/v3/reference/tickers", params, timeout=30)
        rows = list((data or {}).get("results") or [])
        next_url = (data or {}).get("next_url")
        while next_url:
            data = self.get_url(next_url, timeout=30)
            rows.extend((data or {}).get("results") or [])
            next_url = (data or {}).get("next_url")
        return rows

    def full_stock_snapshots(self, tickers):
        snapshots = {}
        clean = [polygon_stock_symbol(t) for t in tickers if polygon_stock_symbol(t)]
        if not clean:
            data = self.get(
                "/v2/snapshot/locale/us/markets/stocks/tickers",
                {"include_otc": "false"},
                timeout=45,
            )
            for row in (data or {}).get("tickers") or []:
                if row.get("ticker"):
                    snapshots[row["ticker"]] = row
            return snapshots
        for i in range(0, len(clean), 250):
            chunk = clean[i:i + 250]
            data = self.get(
                "/v2/snapshot/locale/us/markets/stocks/tickers",
                {"tickers": ",".join(chunk), "include_otc": "false"},
                timeout=30,
            )
            for row in (data or {}).get("tickers") or []:
                if row.get("ticker"):
                    snapshots[row["ticker"]] = row
        return snapshots


POLYGON = PolygonClient(POLYGON_API_KEY)
STOCK_SNAPSHOTS = {}
STOCK_RECENT_CLOSES = {}


class EODHDClient:
    BASE = "https://eodhd.com/api"

    def __init__(self, api_key):
        self.api_key = api_key
        self.session = requests.Session()

    @property
    def enabled(self):
        return bool(self.api_key)

    def eod_history(self, symbols, years=5, period="d", start_date=None, end_date=None):
        if not self.enabled:
            return None, "none"
        end = end_date or datetime.date.today()
        start = start_date or (end - datetime.timedelta(days=int(years * 370) + 10))
        for symbol in symbols:
            try:
                url = f"{self.BASE}/eod/{quote(symbol)}"
                params = {
                    "api_token": self.api_key,
                    "fmt": "json",
                    "period": period,
                    "order": "a",
                    "from": str(start),
                    "to": str(end),
                }
                r = self.session.get(url, params=params, timeout=30)
                if r.status_code >= 400:
                    continue
                data = r.json()
                if not isinstance(data, list) or not data:
                    continue
                df = pd.DataFrame(data)
                if "date" not in df.columns or "close" not in df.columns:
                    continue
                close_col = "adjusted_close" if "adjusted_close" in df.columns else "close"
                df["Date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
                df["Close"] = pd.to_numeric(df[close_col], errors="coerce")
                if "open" in df.columns:
                    df["Open"] = pd.to_numeric(df["open"], errors="coerce")
                else:
                    df["Open"] = df["Close"]
                if "high" in df.columns:
                    df["High"] = pd.to_numeric(df["high"], errors="coerce")
                else:
                    df["High"] = df["Close"]
                if "low" in df.columns:
                    df["Low"] = pd.to_numeric(df["low"], errors="coerce")
                else:
                    df["Low"] = df["Close"]
                df["Volume"] = pd.to_numeric(df.get("volume", 0), errors="coerce").fillna(0)
                df = df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).sort_index()
                if len(df) >= 200:
                    return df, f"eodhd:{symbol}"
            except Exception:
                continue
        return None, "none"

    def intraday_history(self, symbols, years=20, interval="1h", start_date=None, end_date=None):
        if not self.enabled:
            return None, "none"
        end = end_date or datetime.date.today()
        max_days = 7600 if interval == "1h" else (600 if interval == "5m" else 120)
        lookback_days = min(int(years * 365.25) + 10, max_days)
        start = start_date or (end - datetime.timedelta(days=lookback_days))
        start_ts = int(datetime.datetime.combine(start, datetime.time.min, tzinfo=datetime.timezone.utc).timestamp())
        end_ts = int(datetime.datetime.combine(end + datetime.timedelta(days=1), datetime.time.min, tzinfo=datetime.timezone.utc).timestamp())
        for symbol in symbols:
            try:
                url = f"{self.BASE}/intraday/{quote(symbol)}"
                params = {
                    "api_token": self.api_key,
                    "fmt": "json",
                    "interval": interval,
                    "from": start_ts,
                    "to": end_ts,
                }
                r = self.session.get(url, params=params, timeout=45)
                if r.status_code >= 400:
                    continue
                data = r.json()
                if not isinstance(data, list) or not data:
                    continue
                df = pd.DataFrame(data)
                if "datetime" not in df.columns:
                    continue
                df["Date"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce").dt.tz_convert(None)
                for src, dst in (("open", "Open"), ("high", "High"), ("low", "Low"), ("close", "Close")):
                    df[dst] = pd.to_numeric(df.get(src), errors="coerce")
                df["Volume"] = pd.to_numeric(df.get("volume", 0), errors="coerce").fillna(0)
                df = df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).sort_index()
                if len(df) >= 200:
                    return df, f"eodhd_intraday_{interval}:{symbol}"
            except Exception:
                continue
        return None, "none"

    def commodity_history(self, code, years=10, interval="daily", start_date=None, end_date=None):
        if not self.enabled:
            return None, "none"
        end = end_date or datetime.date.today()
        start = start_date or (end - datetime.timedelta(days=int(years * 370) + 10))
        try:
            url = f"{self.BASE}/commodities/historical/{quote(code)}"
            params = {
                "api_token": self.api_key,
                "fmt": "json",
                "interval": interval,
                "from": str(start),
                "to": str(end),
            }
            r = self.session.get(url, params=params, timeout=30)
            if r.status_code >= 400:
                return None, "none"
            payload = r.json()
            data = payload.get("data") if isinstance(payload, dict) else payload
            if not isinstance(data, list) or not data:
                return None, "none"
            df = pd.DataFrame(data)
            if "date" not in df.columns or "value" not in df.columns:
                return None, "none"
            df["Date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
            df["Close"] = pd.to_numeric(df["value"], errors="coerce")
            df = df.set_index("Date")[["Close"]].dropna().sort_index()
            return df, f"eodhd_commodity:{code}"
        except Exception:
            return None, "none"

    def options_eod(self, symbol, start_date, end_date, exp_from=None, exp_to=None, limit=1000, offset=0, compact=True, option_type="put"):
        if not self.enabled:
            return []
        try:
            url = f"{self.BASE}/mp/unicornbay/options/eod"
            params = {
                "api_token": self.api_key,
                "filter[underlying_symbol]": symbol,
                "filter[tradetime_from]": str(start_date),
                "filter[tradetime_to]": str(end_date),
                "page[limit]": str(limit),
                "page[offset]": str(offset),
            }
            if option_type:
                params["filter[type]"] = option_type
            if compact:
                params["compact"] = "1"
            if exp_from:
                params["filter[exp_date_from]"] = str(exp_from)
            if exp_to:
                params["filter[exp_date_to]"] = str(exp_to)
            r = self.session.get(url, params=params, timeout=45)
            if r.status_code >= 400:
                return []
            payload = r.json()
            rows = payload.get("data") if isinstance(payload, dict) else payload
            if not isinstance(rows, list):
                return []
            fields = payload.get("meta", {}).get("fields", []) if isinstance(payload, dict) else []
            if compact and fields:
                parsed = []
                for row in rows:
                    if isinstance(row, list):
                        parsed.append({fields[i]: row[i] for i in range(min(len(fields), len(row)))})
                    elif isinstance(row, dict):
                        parsed.append(row.get("attributes", row))
                return parsed
            return [row.get("attributes", row) for row in rows if isinstance(row, dict)]
        except Exception:
            return []


EODHD = EODHDClient(EODHD_API_KEY)


def yf_history(ticker_obj, period, interval, retries=3):
    for attempt in range(retries):
        try:
            df = ticker_obj.history(period=period, interval=interval, auto_adjust=True)
            if df is not None and not df.empty and len(df) > 0:
                return df
            if attempt < retries - 1:
                time.sleep(2 + attempt * 3)
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 + attempt * 3)
            else:
                raise e
    return None


def yahoo_chart_history(symbol, range_="20y", interval="1d", retries=3):
    encoded = quote(symbol, safe="")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}"
    params = {"range": range_, "interval": interval, "includePrePost": "false"}
    headers = {"User-Agent": "Mozilla/5.0"}
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=30)
            r.raise_for_status()
            payload = r.json()
            result = (payload.get("chart", {}).get("result") or [None])[0]
            if not result:
                raise ValueError(f"empty Yahoo chart result for {symbol}")
            timestamps = result.get("timestamp") or []
            quote_data = (result.get("indicators", {}).get("quote") or [None])[0] or {}
            if not timestamps or not quote_data:
                raise ValueError(f"missing Yahoo chart quote data for {symbol}")
            idx = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(None).normalize()
            df = pd.DataFrame({
                "Open": quote_data.get("open", []),
                "High": quote_data.get("high", []),
                "Low": quote_data.get("low", []),
                "Close": quote_data.get("close", []),
                "Volume": quote_data.get("volume", [0] * len(timestamps)),
            }, index=idx)
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.dropna(subset=["Close"]).sort_index()
            if not df.empty:
                return df
        except Exception:
            if attempt < retries - 1:
                time.sleep(2 + attempt * 3)
            else:
                raise
    return None


def has_flat_close_history(df, lookback=60):
    if df is None or df.empty or "Close" not in df.columns:
        return True
    vals = pd.to_numeric(df["Close"], errors="coerce").dropna().tail(lookback)
    return len(vals) >= 20 and vals.nunique() <= 2


def vix_index_history(symbols, range_="20y", interval="1d"):
    for sym in symbols:
        try:
            df = yahoo_chart_history(sym, range_, interval)
            if df is not None and not df.empty and not has_flat_close_history(df):
                print(f"  {symbols[0]} Yahoo chart ({sym}): {round(float(df['Close'].iloc[-1]), 2)} ({len(df)} days)")
                return df
        except Exception as e:
            print(f"  {sym} Yahoo chart: {e}")
    for sym in symbols:
        try:
            df = yf_history(yf.Ticker(sym), range_, interval)
            if df is not None and not df.empty and not has_flat_close_history(df):
                print(f"  {symbols[0]} yfinance ({sym}): {round(float(df['Close'].iloc[-1]), 2)} ({len(df)} days)")
                return df
            print(f"  {sym}: flat or no data")
        except Exception as e:
            print(f"  {sym}: {e}")
    return None


INDEX_MAP = {
    "^GSPC": "I:SPX",
    "^NDX": "I:NDX",
    "^DJI": "I:DJI",
    "^RUT": "I:RUT",
}


def polygon_stock_symbol(ticker):
    if any(x in ticker for x in ("^", "=", ".DE", ".PA", ".SS")):
        return None
    return ticker.replace("-", ".")


def polygon_symbol(ticker):
    if ticker in INDEX_MAP:
        return INDEX_MAP[ticker]
    if ticker.endswith("=X") and len(ticker) == 8:
        return "C:" + ticker.replace("=X", "")
    return polygon_stock_symbol(ticker)


def yf_df(symbol, period="2y", interval="1d"):
    df = yf_history(yf.Ticker(symbol), period, interval)
    if df is None or df.empty:
        return None
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    return df[keep].dropna(subset=["Close"]).copy()


def eodhd_symbols_for_ticker(ticker):
    """Return the EODHD notation for each market represented in the screener."""
    ticker = str(ticker or "").strip().upper()
    if ticker.endswith(".DE"):
        return [f"{ticker[:-3]}.XETRA"]
    if ticker.endswith(".HK"):
        return [ticker]
    if "." not in ticker:
        return [f"{ticker}.US"]
    return [ticker]


def fetch_ptf_holdings():
    """Fetch the latest issuer-published PTF equity holdings for the live model universe."""
    fallback = [{"t": ticker, "n": ticker, "g": "PTF"} for ticker in PTF_MODEL_FALLBACK_TICKERS]
    try:
        response = requests.get(PTF_HOLDINGS_API, headers={"User-Agent": "HBMS Research"}, timeout=25)
        response.raise_for_status()
        payload = response.json()
        holdings = []
        for row in payload.get("holdings") or []:
            ticker = str(row.get("ticker") or "").strip().upper()
            security_type = str(row.get("securityTypeCode") or "").upper()
            if not ticker or security_type not in {"COM", "ADR"}:
                continue
            holdings.append({
                "t": ticker,
                "n": str(row.get("issuerName") or ticker).strip(),
                "g": "PTF",
                "ptf_weight": float(row.get("percentageOfTotalNetAssets") or 0.0),
            })
        if len(holdings) >= 25:
            print(f"  PTF official holdings loaded: {len(holdings)} · as of {payload.get('effectiveDate', '—')}")
            return holdings, str(payload.get("effectiveDate") or ""), "invesco"
    except Exception as e:
        print(f"  PTF official holdings API failed → fallback: {e}")
    return fallback, "", "fallback"


def dedupe_universe(rows):
    """Keep the first row for existing dashboard constituents and append new PTF names."""
    seen = set()
    out = []
    for row in rows:
        ticker = str(row.get("t") or "").upper()
        if not ticker or ticker in seen:
            continue
        seen.add(ticker)
        out.append(row)
    return out


def ptf_style_weights(scores):
    """Public-style score weighting with transparent concentration guards."""
    weights = scores.astype(float) - float(scores.min()) + 0.15
    weights = weights.clip(lower=0)
    weights /= weights.sum()
    for _ in range(15):
        weights = weights.clip(upper=0.08)
        big = weights > 0.05
        if weights[big].sum() > 0.25:
            weights.loc[big] *= 0.25 / weights[big].sum()
        residual = 1.0 - weights.sum()
        available = weights < 0.08 - 1e-9
        if abs(residual) < 1e-10 or not available.any():
            break
        weights.loc[available] += residual * weights.loc[available] / weights.loc[available].sum()
    return weights / weights.sum()


def ptf_style_model_payload(history_items, stock_results, ptf_holdings, official_as_of, official_source):
    """Build the live transparent technology-momentum shadow ranking from dashboard histories."""
    live = {str(row.get("ticker") or "").upper(): row for row in stock_results}
    official = {str(row.get("t") or "").upper(): float(row.get("ptf_weight") or 0.0) for row in ptf_holdings}
    candidates = PTF_MODEL_CORE_TICKERS | set(official)
    series = {}
    for item in history_items:
        ticker = str(item.get("ticker") or "").upper()
        if ticker not in candidates:
            continue
        rows = item.get("rows") or []
        values = []
        for row in rows:
            if not isinstance(row, list) or len(row) < 4 or row[3] is None:
                continue
            try:
                values.append((pd.Timestamp(row[0]).normalize(), float(row[3])))
            except (TypeError, ValueError):
                continue
        if len(values) < 253:
            continue
        close = pd.Series(dict(values), dtype=float).sort_index()
        quote = live.get(ticker) or {}
        live_price = quote.get("price")
        if live_price is not None and float(live_price) > 0:
            close.iloc[-1] = float(live_price)
        series[ticker] = close

    spy_hist, spy_source = history_df("SPY", years=2, period="2y")
    if spy_hist is None or len(spy_hist) < 253:
        return {"status": "unavailable", "reason": "SPY benchmark history unavailable"}
    spy = spy_hist["Close"].astype(float).dropna().sort_index()
    # Cached dashboard dates are timezone-naive while vendor histories may be
    # UTC-aware. Align both at the trading-date level before joining returns.
    spy.index = pd.DatetimeIndex(pd.to_datetime(spy.index))
    if spy.index.tz is not None:
        spy.index = spy.index.tz_localize(None)
    spy.index = spy.index.normalize()
    spy = spy[~spy.index.duplicated(keep="last")]
    if "SPY" in live and live["SPY"].get("price"):
        spy.iloc[-1] = float(live["SPY"]["price"])
    eligible = {}
    for ticker, close in series.items():
        aligned = pd.concat([close.rename("stock"), spy.rename("spy")], axis=1).dropna()
        if len(aligned) < 253:
            continue
        row = {}
        for lookback, _, label in PTF_MODEL_LOOKBACKS:
            row[label] = float(aligned.stock.iloc[-1] / aligned.stock.iloc[-lookback - 1] - aligned.spy.iloc[-1] / aligned.spy.iloc[-lookback - 1])
        eligible[ticker] = row
    if len(eligible) < 20:
        return {"status": "unavailable", "reason": f"Only {len(eligible)} eligible technology histories"}

    frame = pd.DataFrame(eligible).T
    score = pd.Series(0.0, index=frame.index)
    for _, weight, label in PTF_MODEL_LOOKBACKS:
        score += frame[label].rank(pct=True) * weight
    selected = score.nlargest(min(PTF_MODEL_TOP_N, len(score)))
    weights = ptf_style_weights(selected)
    latest_date = min(series[ticker].index[-1] for ticker in selected.index)
    holdings = []
    for rank, ticker in enumerate(weights.sort_values(ascending=False).index, 1):
        holdings.append({
            "rank": rank,
            "ticker": ticker,
            "weight": round(float(weights[ticker]) * 100, 2),
            "score": round(float(score[ticker]) * 100, 1),
            "excess_3m": round(float(frame.loc[ticker, "3m"]) * 100, 2),
            "excess_6m": round(float(frame.loc[ticker, "6m"]) * 100, 2),
            "excess_12m": round(float(frame.loc[ticker, "12m"]) * 100, 2),
            "in_ptf": ticker in official,
            "ptf_weight": round(official.get(ticker, 0.0), 2) if ticker in official else None,
        })
    today = datetime.date.today()
    quarter_starts = [datetime.date(today.year, month, 1) for month in (1, 4, 7, 10)]
    next_rebalance = next((date for date in quarter_starts if date > today), datetime.date(today.year + 1, 1, 1))
    overlap = sum(1 for row in holdings if row["in_ptf"])
    return {
        "status": "ok",
        "as_of": str(pd.Timestamp(latest_date).date()),
        "benchmark_source": spy_source,
        "official_holdings_as_of": official_as_of or None,
        "official_source": official_source,
        "universe_count": len(eligible),
        "selected_count": len(holdings),
        "official_holdings_count": len(official),
        "overlap_count": overlap,
        "next_quarterly_rebalance": str(next_rebalance),
        "method": "Daily 3M/6M/12M excess-return ranking vs SPY (20%/30%/50%); score weighted shadow portfolio.",
        "holdings": holdings,
    }


def history_df(symbol, years=2, period="2y"):
    pt = polygon_symbol(symbol)
    if pt:
        df = POLYGON.aggs(pt, years=years)
        if df is not None and len(df) >= 20:
            return df, "polygon"
    if EODHD.enabled:
        df, source = EODHD.eod_history(eodhd_symbols_for_ticker(symbol), years=years)
        if df is not None and len(df) >= 20:
            return df, source
    df = yf_df(symbol, period=period)
    if df is not None and len(df) >= 20:
        return df, "yfinance"
    return None, "none"


def snapshot_price(symbol, fallback_price):
    pt = polygon_stock_symbol(symbol)
    snap = STOCK_SNAPSHOTS.get(pt or "")
    if not snap:
        return fallback_price, None
    price = None
    for block in ("min", "day", "lastTrade"):
        b = snap.get(block) or {}
        price = b.get("c") or b.get("p")
        if price:
            break
    prev = (snap.get("prevDay") or {}).get("c")
    return float(price or fallback_price), float(prev) if prev else None


def fetch_current_sp500():
    csv_urls = [
        "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
        "https://datahub.io/core/s-and-p-500-companies/r/constituents.csv",
    ]
    for url in csv_urls:
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=25, verify=False)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            rows = []
            for _, row in df.iterrows():
                ticker = str(row.get("Symbol", "")).strip().replace(".", "-")
                name = str(row.get("Security", row.get("Name", ticker))).strip()
                if ticker:
                    rows.append({"t": ticker, "n": name, "g": "SP500"})
            if len(rows) >= 450:
                print(f"  Current S&P 500 loaded from CSV: {len(rows)} symbols")
                return rows
        except Exception as e:
            print(f"  S&P 500 CSV source failed: {e}")
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        df = tables[0]
        rows = []
        for _, row in df.iterrows():
            ticker = str(row.get("Symbol", "")).strip().replace(".", "-")
            name = str(row.get("Security", ticker)).strip()
            if ticker:
                rows.append({"t": ticker, "n": name, "g": "SP500"})
        if len(rows) >= 450:
            print(f"  Current S&P 500 loaded: {len(rows)} symbols")
            return rows
        print(f"  S&P 500 dynamic list too small ({len(rows)}) -> fallback")
    except Exception as e:
        print(f"  S&P 500 dynamic list failed -> fallback: {e}")
    return get_sp500()


def get_sp500():
    return [
        {"t":"AAPL","n":"Apple","g":"SP500"},{"t":"MSFT","n":"Microsoft","g":"SP500"},
        {"t":"NVDA","n":"Nvidia","g":"SP500"},{"t":"AMZN","n":"Amazon","g":"SP500"},
        {"t":"META","n":"Meta","g":"SP500"},{"t":"GOOGL","n":"Alphabet","g":"SP500"},
        {"t":"TSLA","n":"Tesla","g":"SP500"},{"t":"JPM","n":"JPMorgan","g":"SP500"},
        {"t":"GS","n":"Goldman Sachs","g":"SP500"},{"t":"WFC","n":"Wells Fargo","g":"SP500"},
        {"t":"BAC","n":"Bank of America","g":"SP500"},{"t":"MS","n":"Morgan Stanley","g":"SP500"},
        {"t":"ADBE","n":"Adobe","g":"SP500"},{"t":"AMD","n":"AMD","g":"SP500"},
        {"t":"INTC","n":"Intel","g":"SP500"},{"t":"XOM","n":"Exxon Mobil","g":"SP500"},
        {"t":"PFE","n":"Pfizer","g":"SP500"},{"t":"NFLX","n":"Netflix","g":"SP500"},
        {"t":"COIN","n":"Coinbase","g":"SP500"},{"t":"SNOW","n":"Snowflake","g":"SP500"},
        {"t":"TTD","n":"Trade Desk","g":"SP500"},{"t":"DIS","n":"Disney","g":"SP500"},
        {"t":"UBER","n":"Uber","g":"SP500"},{"t":"CRM","n":"Salesforce","g":"SP500"},
        {"t":"INTU","n":"Intuit","g":"SP500"},{"t":"KO","n":"Coca-Cola","g":"SP500"},
        {"t":"PEP","n":"PepsiCo","g":"SP500"},{"t":"MCD","n":"McDonald's","g":"SP500"},
        {"t":"NKE","n":"Nike","g":"SP500"},{"t":"SBUX","n":"Starbucks","g":"SP500"},
        {"t":"V","n":"Visa","g":"SP500"},{"t":"MA","n":"Mastercard","g":"SP500"},
        {"t":"PYPL","n":"PayPal","g":"SP500"},{"t":"SHOP","n":"Shopify","g":"SP500"},
        {"t":"DUOL","n":"Duolingo","g":"SP500"},{"t":"UNH","n":"UnitedHealth","g":"SP500"},
        {"t":"LLY","n":"Eli Lilly","g":"SP500"},{"t":"ABBV","n":"AbbVie","g":"SP500"},
        {"t":"MRK","n":"Merck","g":"SP500"},{"t":"CVX","n":"Chevron","g":"SP500"},
        {"t":"OXY","n":"Occidental","g":"SP500"},{"t":"CAT","n":"Caterpillar","g":"SP500"},
        {"t":"DE","n":"John Deere","g":"SP500"},{"t":"BA","n":"Boeing","g":"SP500"},
        {"t":"RTX","n":"Raytheon","g":"SP500"},{"t":"LMT","n":"Lockheed Martin","g":"SP500"},
        {"t":"AMAT","n":"Applied Materials","g":"SP500"},{"t":"AVGO","n":"Broadcom","g":"SP500"},
        {"t":"QCOM","n":"Qualcomm","g":"SP500"},{"t":"PLTR","n":"Palantir","g":"SP500"},
        {"t":"DDOG","n":"Datadog","g":"SP500"},{"t":"NET","n":"Cloudflare","g":"SP500"},
        {"t":"ARM","n":"ARM Holdings","g":"SP500"},{"t":"MU","n":"Micron","g":"SP500"},
        {"t":"CRWD","n":"CrowdStrike","g":"SP500"},{"t":"PANW","n":"Palo Alto","g":"SP500"},
        {"t":"NOW","n":"ServiceNow","g":"SP500"},{"t":"WDAY","n":"Workday","g":"SP500"},
        {"t":"MMM","n":"3M","g":"SP500"},{"t":"ABT","n":"Abbott","g":"SP500"},
        {"t":"ACN","n":"Accenture","g":"SP500"},{"t":"AXP","n":"American Express","g":"SP500"},
        {"t":"BLK","n":"BlackRock","g":"SP500"},{"t":"BX","n":"Blackstone","g":"SP500"},
        {"t":"C","n":"Citigroup","g":"SP500"},{"t":"COF","n":"Capital One","g":"SP500"},
        {"t":"COST","n":"Costco","g":"SP500"},{"t":"DHR","n":"Danaher","g":"SP500"},
        {"t":"EMR","n":"Emerson Electric","g":"SP500"},{"t":"F","n":"Ford","g":"SP500"},
        {"t":"GM","n":"General Motors","g":"SP500"},{"t":"HD","n":"Home Depot","g":"SP500"},
        {"t":"HON","n":"Honeywell","g":"SP500"},{"t":"IBM","n":"IBM","g":"SP500"},
        {"t":"JNJ","n":"Johnson & Johnson","g":"SP500"},{"t":"KKR","n":"KKR","g":"SP500"},
        {"t":"LOW","n":"Lowe's","g":"SP500"},{"t":"LULU","n":"Lululemon","g":"SP500"},
        {"t":"MDT","n":"Medtronic","g":"SP500"},{"t":"MRNA","n":"Moderna","g":"SP500"},
        {"t":"MSCI","n":"MSCI Inc","g":"SP500"},{"t":"NEE","n":"NextEra Energy","g":"SP500"},
        {"t":"ORCL","n":"Oracle","g":"SP500"},{"t":"PG","n":"Procter & Gamble","g":"SP500"},
        {"t":"REGN","n":"Regeneron","g":"SP500"},{"t":"SPGI","n":"S&P Global","g":"SP500"},
        {"t":"SYK","n":"Stryker","g":"SP500"},{"t":"TGT","n":"Target","g":"SP500"},
        {"t":"TJX","n":"TJX Companies","g":"SP500"},{"t":"TMO","n":"Thermo Fisher","g":"SP500"},
        {"t":"TXN","n":"Texas Instruments","g":"SP500"},{"t":"UNP","n":"Union Pacific","g":"SP500"},
        {"t":"UPS","n":"UPS","g":"SP500"},{"t":"VRTX","n":"Vertex Pharma","g":"SP500"},
        {"t":"VZ","n":"Verizon","g":"SP500"},{"t":"WMT","n":"Walmart","g":"SP500"},
        {"t":"ZTS","n":"Zoetis","g":"SP500"},{"t":"BRK-B","n":"Berkshire Hathaway","g":"SP500"},
        {"t":"AOS","n":"A.O. Smith","g":"SP500"},{"t":"AES","n":"AES Corp","g":"SP500"},
        {"t":"AFL","n":"Aflac","g":"SP500"},{"t":"A","n":"Agilent","g":"SP500"},
        {"t":"APD","n":"Air Products","g":"SP500"},{"t":"ABNB","n":"Airbnb","g":"SP500"},
        {"t":"ALB","n":"Albemarle","g":"SP500"},{"t":"ARE","n":"Alexandria RE","g":"SP500"},
        {"t":"ALGN","n":"Align Tech","g":"SP500"},{"t":"ALL","n":"Allstate","g":"SP500"},
        {"t":"MO","n":"Altria","g":"SP500"},{"t":"AMCR","n":"Amcor","g":"SP500"},
        {"t":"AEE","n":"Ameren","g":"SP500"},{"t":"AAL","n":"American Airlines","g":"SP500"},
        {"t":"AEP","n":"American Electric","g":"SP500"},{"t":"AIG","n":"American Intl Group","g":"SP500"},
        {"t":"AMT","n":"American Tower","g":"SP500"},{"t":"AWK","n":"American Water","g":"SP500"},
        {"t":"AMP","n":"Ameriprise","g":"SP500"},{"t":"AME","n":"AMETEK","g":"SP500"},
        {"t":"AMGN","n":"Amgen","g":"SP500"},{"t":"APH","n":"Amphenol","g":"SP500"},
        {"t":"ADI","n":"Analog Devices","g":"SP500"},{"t":"ANSS","n":"Ansys","g":"SP500"},
        {"t":"AON","n":"Aon","g":"SP500"},{"t":"APA","n":"APA Corp","g":"SP500"},
        {"t":"APTV","n":"Aptiv","g":"SP500"},{"t":"ACGL","n":"Arch Capital","g":"SP500"},
        {"t":"ADM","n":"Archer-Daniels","g":"SP500"},{"t":"ANET","n":"Arista Networks","g":"SP500"},
        {"t":"AJG","n":"Arthur J Gallagher","g":"SP500"},{"t":"AIZ","n":"Assurant","g":"SP500"},
        {"t":"T","n":"AT&T","g":"SP500"},{"t":"ATO","n":"Atmos Energy","g":"SP500"},
        {"t":"ADSK","n":"Autodesk","g":"SP500"},{"t":"ADP","n":"ADP","g":"SP500"},
        {"t":"AZO","n":"AutoZone","g":"SP500"},{"t":"AVB","n":"AvalonBay","g":"SP500"},
        {"t":"AVY","n":"Avery Dennison","g":"SP500"},{"t":"AXON","n":"Axon Enterprise","g":"SP500"},
        {"t":"BKR","n":"Baker Hughes","g":"SP500"},{"t":"BALL","n":"Ball Corp","g":"SP500"},
        {"t":"BK","n":"BNY Mellon","g":"SP500"},{"t":"BAX","n":"Baxter Intl","g":"SP500"},
        {"t":"BDX","n":"Becton Dickinson","g":"SP500"},{"t":"BBY","n":"Best Buy","g":"SP500"},
        {"t":"BIIB","n":"Biogen","g":"SP500"},{"t":"BSX","n":"Boston Scientific","g":"SP500"},
        {"t":"BMY","n":"Bristol-Myers","g":"SP500"},{"t":"BR","n":"Broadridge","g":"SP500"},
        {"t":"BRO","n":"Brown & Brown","g":"SP500"},{"t":"BLDR","n":"Builders FirstSource","g":"SP500"},
        {"t":"BG","n":"Bunge Global","g":"SP500"},{"t":"CDNS","n":"Cadence Design","g":"SP500"},
        {"t":"CPT","n":"Camden Property","g":"SP500"},{"t":"CPB","n":"Campbell Soup","g":"SP500"},
        {"t":"CAH","n":"Cardinal Health","g":"SP500"},{"t":"KMX","n":"CarMax","g":"SP500"},
        {"t":"CCL","n":"Carnival","g":"SP500"},{"t":"CARR","n":"Carrier Global","g":"SP500"},
        {"t":"CBOE","n":"Cboe Global","g":"SP500"},{"t":"CBRE","n":"CBRE Group","g":"SP500"},
        {"t":"CDW","n":"CDW Corp","g":"SP500"},{"t":"CNC","n":"Centene","g":"SP500"},
        {"t":"CNP","n":"CenterPoint","g":"SP500"},{"t":"CF","n":"CF Industries","g":"SP500"},
        {"t":"SCHW","n":"Charles Schwab","g":"SP500"},{"t":"CHTR","n":"Charter Comm","g":"SP500"},
        {"t":"CMG","n":"Chipotle","g":"SP500"},{"t":"CB","n":"Chubb","g":"SP500"},
        {"t":"CHD","n":"Church & Dwight","g":"SP500"},{"t":"CI","n":"Cigna","g":"SP500"},
        {"t":"CINF","n":"Cincinnati Financial","g":"SP500"},{"t":"CTAS","n":"Cintas","g":"SP500"},
        {"t":"CSCO","n":"Cisco","g":"SP500"},{"t":"CFG","n":"Citizens Financial","g":"SP500"},
        {"t":"CLX","n":"Clorox","g":"SP500"},{"t":"CME","n":"CME Group","g":"SP500"},
        {"t":"CMS","n":"CMS Energy","g":"SP500"},{"t":"CTSH","n":"Cognizant","g":"SP500"},
        {"t":"CL","n":"Colgate-Palmolive","g":"SP500"},{"t":"CMCSA","n":"Comcast","g":"SP500"},
        {"t":"COP","n":"ConocoPhillips","g":"SP500"},{"t":"ED","n":"Consolidated Edison","g":"SP500"},
        {"t":"STZ","n":"Constellation Brands","g":"SP500"},{"t":"CEG","n":"Constellation Energy","g":"SP500"},
        {"t":"CPRT","n":"Copart","g":"SP500"},{"t":"GLW","n":"Corning","g":"SP500"},
        {"t":"CTVA","n":"Corteva","g":"SP500"},{"t":"CSGP","n":"CoStar Group","g":"SP500"},
        {"t":"CTRA","n":"Coterra Energy","g":"SP500"},{"t":"CCI","n":"Crown Castle","g":"SP500"},
        {"t":"CSX","n":"CSX","g":"SP500"},{"t":"CMI","n":"Cummins","g":"SP500"},
        {"t":"CVS","n":"CVS Health","g":"SP500"},{"t":"DECK","n":"Deckers Outdoor","g":"SP500"},
        {"t":"DAL","n":"Delta Air Lines","g":"SP500"},{"t":"DVN","n":"Devon Energy","g":"SP500"},
        {"t":"DXCM","n":"Dexcom","g":"SP500"},{"t":"FANG","n":"Diamondback Energy","g":"SP500"},
        {"t":"DLR","n":"Digital Realty","g":"SP500"},{"t":"DFS","n":"Discover Financial","g":"SP500"},
        {"t":"DG","n":"Dollar General","g":"SP500"},{"t":"DLTR","n":"Dollar Tree","g":"SP500"},
        {"t":"D","n":"Dominion Energy","g":"SP500"},{"t":"DPZ","n":"Domino's","g":"SP500"},
        {"t":"DOV","n":"Dover","g":"SP500"},{"t":"DHI","n":"D.R. Horton","g":"SP500"},
        {"t":"DTE","n":"DTE Energy","g":"SP500"},{"t":"DUK","n":"Duke Energy","g":"SP500"},
        {"t":"DD","n":"DuPont","g":"SP500"},{"t":"ETN","n":"Eaton","g":"SP500"},
        {"t":"EBAY","n":"eBay","g":"SP500"},{"t":"ECL","n":"Ecolab","g":"SP500"},
        {"t":"EIX","n":"Edison Intl","g":"SP500"},{"t":"EW","n":"Edwards Lifesciences","g":"SP500"},
        {"t":"EA","n":"Electronic Arts","g":"SP500"},{"t":"ELV","n":"Elevance Health","g":"SP500"},
        {"t":"EMN","n":"Eastman Chemical","g":"SP500"},{"t":"ENPH","n":"Enphase Energy","g":"SP500"},
        {"t":"ETR","n":"Entergy","g":"SP500"},{"t":"EOG","n":"EOG Resources","g":"SP500"},
        {"t":"EQT","n":"EQT Corp","g":"SP500"},{"t":"EFX","n":"Equifax","g":"SP500"},
        {"t":"EQIX","n":"Equinix","g":"SP500"},{"t":"EQR","n":"Equity Residential","g":"SP500"},
        {"t":"ESS","n":"Essex Property","g":"SP500"},{"t":"EL","n":"Estee Lauder","g":"SP500"},
        {"t":"ETSY","n":"Etsy","g":"SP500"},{"t":"EXC","n":"Exelon","g":"SP500"},
        {"t":"EXPE","n":"Expedia","g":"SP500"},{"t":"EXR","n":"Extra Space Storage","g":"SP500"},
        {"t":"FFIV","n":"F5","g":"SP500"},{"t":"FICO","n":"Fair Isaac","g":"SP500"},
        {"t":"FAST","n":"Fastenal","g":"SP500"},{"t":"FRT","n":"Federal Realty","g":"SP500"},
        {"t":"FDX","n":"FedEx","g":"SP500"},{"t":"FIS","n":"Fidelity Natl Info","g":"SP500"},
        {"t":"FITB","n":"Fifth Third","g":"SP500"},{"t":"FSLR","n":"First Solar","g":"SP500"},
        {"t":"FE","n":"FirstEnergy","g":"SP500"},{"t":"FI","n":"Fiserv","g":"SP500"},
        {"t":"FTNT","n":"Fortinet","g":"SP500"},{"t":"FTV","n":"Fortive","g":"SP500"},
        {"t":"FCX","n":"Freeport-McMoRan","g":"SP500"},{"t":"GRMN","n":"Garmin","g":"SP500"},
        {"t":"IT","n":"Gartner","g":"SP500"},{"t":"GE","n":"GE Aerospace","g":"SP500"},
        {"t":"GEHC","n":"GE HealthCare","g":"SP500"},{"t":"GEV","n":"GE Vernova","g":"SP500"},
        {"t":"GNRC","n":"Generac","g":"SP500"},{"t":"GD","n":"General Dynamics","g":"SP500"},
        {"t":"GIS","n":"General Mills","g":"SP500"},{"t":"GPC","n":"Genuine Parts","g":"SP500"},
        {"t":"GILD","n":"Gilead Sciences","g":"SP500"},{"t":"GPN","n":"Global Payments","g":"SP500"},
        {"t":"HAL","n":"Halliburton","g":"SP500"},{"t":"HIG","n":"Hartford Financial","g":"SP500"},
        {"t":"HAS","n":"Hasbro","g":"SP500"},{"t":"HCA","n":"HCA Healthcare","g":"SP500"},
        {"t":"HSY","n":"Hershey","g":"SP500"},{"t":"HES","n":"Hess","g":"SP500"},
        {"t":"HPE","n":"HP Enterprise","g":"SP500"},{"t":"HLT","n":"Hilton","g":"SP500"},
        {"t":"HOLX","n":"Hologic","g":"SP500"},{"t":"HRL","n":"Hormel Foods","g":"SP500"},
        {"t":"HST","n":"Host Hotels","g":"SP500"},{"t":"HWM","n":"Howmet Aerospace","g":"SP500"},
        {"t":"HPQ","n":"HP Inc","g":"SP500"},{"t":"HUBB","n":"Hubbell","g":"SP500"},
        {"t":"HUM","n":"Humana","g":"SP500"},{"t":"HBAN","n":"Huntington Bancshares","g":"SP500"},
        {"t":"HII","n":"Huntington Ingalls","g":"SP500"},{"t":"IEX","n":"IDEX Corp","g":"SP500"},
        {"t":"IDXX","n":"IDEXX Labs","g":"SP500"},{"t":"ITW","n":"Illinois Tool Works","g":"SP500"},
        {"t":"INCY","n":"Incyte","g":"SP500"},{"t":"IR","n":"Ingersoll Rand","g":"SP500"},
        {"t":"PODD","n":"Insulet","g":"SP500"},{"t":"ICE","n":"Intercontinental Exch","g":"SP500"},
        {"t":"IFF","n":"Intl Flavors","g":"SP500"},{"t":"IP","n":"Intl Paper","g":"SP500"},
        {"t":"ISRG","n":"Intuitive Surgical","g":"SP500"},{"t":"IVZ","n":"Invesco","g":"SP500"},
        {"t":"INVH","n":"Invitation Homes","g":"SP500"},{"t":"IQV","n":"IQVIA","g":"SP500"},
        {"t":"IRM","n":"Iron Mountain","g":"SP500"},{"t":"JKHY","n":"Jack Henry","g":"SP500"},
        {"t":"J","n":"Jacobs Solutions","g":"SP500"},{"t":"JCI","n":"Johnson Controls","g":"SP500"},
        {"t":"K","n":"Kellanova","g":"SP500"},{"t":"KVUE","n":"Kenvue","g":"SP500"},
        {"t":"KDP","n":"Keurig Dr Pepper","g":"SP500"},{"t":"KEY","n":"KeyCorp","g":"SP500"},
        {"t":"KEYS","n":"Keysight","g":"SP500"},{"t":"KMB","n":"Kimberly-Clark","g":"SP500"},
        {"t":"KIM","n":"Kimco Realty","g":"SP500"},{"t":"KMI","n":"Kinder Morgan","g":"SP500"},
        {"t":"KLAC","n":"KLA Corp","g":"SP500"},{"t":"KHC","n":"Kraft Heinz","g":"SP500"},
        {"t":"KR","n":"Kroger","g":"SP500"},{"t":"LHX","n":"L3Harris","g":"SP500"},
        {"t":"LH","n":"Labcorp","g":"SP500"},{"t":"LRCX","n":"Lam Research","g":"SP500"},
        {"t":"LW","n":"Lamb Weston","g":"SP500"},{"t":"LVS","n":"Las Vegas Sands","g":"SP500"},
        {"t":"LDOS","n":"Leidos","g":"SP500"},{"t":"LEN","n":"Lennar","g":"SP500"},
        {"t":"LIN","n":"Linde","g":"SP500"},{"t":"LYV","n":"Live Nation","g":"SP500"},
        {"t":"L","n":"Loews","g":"SP500"},{"t":"LYB","n":"LyondellBasell","g":"SP500"},
        {"t":"MTB","n":"M&T Bank","g":"SP500"},{"t":"MRO","n":"Marathon Oil","g":"SP500"},
        {"t":"MPC","n":"Marathon Petroleum","g":"SP500"},{"t":"MAR","n":"Marriott Intl","g":"SP500"},
        {"t":"MMC","n":"Marsh McLennan","g":"SP500"},{"t":"MLM","n":"Martin Marietta","g":"SP500"},
        {"t":"MAS","n":"Masco","g":"SP500"},{"t":"MTCH","n":"Match Group","g":"SP500"},
        {"t":"MKC","n":"McCormick","g":"SP500"},{"t":"MCK","n":"McKesson","g":"SP500"},
        {"t":"MET","n":"MetLife","g":"SP500"},{"t":"MTD","n":"Mettler-Toledo","g":"SP500"},
        {"t":"MGM","n":"MGM Resorts","g":"SP500"},{"t":"MCHP","n":"Microchip Tech","g":"SP500"},
        {"t":"MAA","n":"Mid-America Apt","g":"SP500"},{"t":"MHK","n":"Mohawk Industries","g":"SP500"},
        {"t":"MOH","n":"Molina Healthcare","g":"SP500"},{"t":"TAP","n":"Molson Coors","g":"SP500"},
        {"t":"MDLZ","n":"Mondelez Intl","g":"SP500"},{"t":"MPWR","n":"Monolithic Power","g":"SP500"},
        {"t":"MNST","n":"Monster Beverage","g":"SP500"},{"t":"MCO","n":"Moody's","g":"SP500"},
        {"t":"MOS","n":"Mosaic","g":"SP500"},{"t":"MSI","n":"Motorola Solutions","g":"SP500"},
        {"t":"NDAQ","n":"Nasdaq Inc","g":"SP500"},{"t":"NTAP","n":"NetApp","g":"SP500"},
        {"t":"NEM","n":"Newmont","g":"SP500"},{"t":"NI","n":"NiSource","g":"SP500"},
        {"t":"NOC","n":"Northrop Grumman","g":"SP500"},{"t":"NCLH","n":"Norwegian Cruise","g":"SP500"},
        {"t":"NRG","n":"NRG Energy","g":"SP500"},{"t":"NUE","n":"Nucor","g":"SP500"},
        {"t":"NVR","n":"NVR Inc","g":"SP500"},{"t":"NXPI","n":"NXP Semiconductors","g":"SP500"},
        {"t":"ORLY","n":"O'Reilly Auto","g":"SP500"},{"t":"ODFL","n":"Old Dominion Freight","g":"SP500"},
        {"t":"OMC","n":"Omnicom","g":"SP500"},{"t":"ON","n":"ON Semiconductor","g":"SP500"},
        {"t":"OKE","n":"ONEOK","g":"SP500"},{"t":"OTIS","n":"Otis Worldwide","g":"SP500"},
        {"t":"PCAR","n":"PACCAR","g":"SP500"},{"t":"PKG","n":"Packaging Corp","g":"SP500"},
        {"t":"PARA","n":"Paramount Global","g":"SP500"},{"t":"PH","n":"Parker Hannifin","g":"SP500"},
        {"t":"PAYX","n":"Paychex","g":"SP500"},{"t":"PAYC","n":"Paycom Software","g":"SP500"},
        {"t":"PNR","n":"Pentair","g":"SP500"},{"t":"PCG","n":"PG&E","g":"SP500"},
        {"t":"PM","n":"Philip Morris","g":"SP500"},{"t":"PSX","n":"Phillips 66","g":"SP500"},
        {"t":"PNW","n":"Pinnacle West","g":"SP500"},{"t":"PNC","n":"PNC Financial","g":"SP500"},
        {"t":"POOL","n":"Pool Corp","g":"SP500"},{"t":"PPG","n":"PPG Industries","g":"SP500"},
        {"t":"PPL","n":"PPL Corp","g":"SP500"},{"t":"PFG","n":"Principal Financial","g":"SP500"},
        {"t":"PGR","n":"Progressive","g":"SP500"},{"t":"PLD","n":"Prologis","g":"SP500"},
        {"t":"PRU","n":"Prudential Financial","g":"SP500"},{"t":"PEG","n":"Public Service Ent","g":"SP500"},
        {"t":"PTC","n":"PTC Inc","g":"SP500"},{"t":"PSA","n":"Public Storage","g":"SP500"},
        {"t":"PHM","n":"PulteGroup","g":"SP500"},{"t":"QRVO","n":"Qorvo","g":"SP500"},
        {"t":"PWR","n":"Quanta Services","g":"SP500"},{"t":"DGX","n":"Quest Diagnostics","g":"SP500"},
        {"t":"RL","n":"Ralph Lauren","g":"SP500"},{"t":"RJF","n":"Raymond James","g":"SP500"},
        {"t":"O","n":"Realty Income","g":"SP500"},{"t":"REG","n":"Regency Centers","g":"SP500"},
        {"t":"RF","n":"Regions Financial","g":"SP500"},{"t":"RSG","n":"Republic Services","g":"SP500"},
        {"t":"RMD","n":"ResMed","g":"SP500"},{"t":"ROK","n":"Rockwell Automation","g":"SP500"},
        {"t":"ROL","n":"Rollins","g":"SP500"},{"t":"ROP","n":"Roper Technologies","g":"SP500"},
        {"t":"ROST","n":"Ross Stores","g":"SP500"},{"t":"RCL","n":"Royal Caribbean","g":"SP500"},
        {"t":"SBAC","n":"SBA Communications","g":"SP500"},{"t":"SLB","n":"Schlumberger","g":"SP500"},
        {"t":"STX","n":"Seagate Tech","g":"SP500"},{"t":"SRE","n":"Sempra","g":"SP500"},
        {"t":"SHW","n":"Sherwin-Williams","g":"SP500"},{"t":"SJM","n":"Smucker","g":"SP500"},
        {"t":"SNPS","n":"Synopsys","g":"SP500"},{"t":"SO","n":"Southern Company","g":"SP500"},
        {"t":"SPG","n":"Simon Property","g":"SP500"},{"t":"SWKS","n":"Skyworks","g":"SP500"},
        {"t":"SNA","n":"Snap-on","g":"SP500"},{"t":"STT","n":"State Street","g":"SP500"},
        {"t":"STLD","n":"Steel Dynamics","g":"SP500"},{"t":"STE","n":"Steris","g":"SP500"},
        {"t":"SWK","n":"Stanley Black Decker","g":"SP500"},{"t":"SYF","n":"Synchrony Financial","g":"SP500"},
        {"t":"SYY","n":"Sysco","g":"SP500"},{"t":"TMUS","n":"T-Mobile","g":"SP500"},
        {"t":"TEL","n":"TE Connectivity","g":"SP500"},{"t":"TDY","n":"Teledyne Tech","g":"SP500"},
        {"t":"TER","n":"Teradyne","g":"SP500"},{"t":"TXT","n":"Textron","g":"SP500"},
        {"t":"TSCO","n":"Tractor Supply","g":"SP500"},{"t":"TT","n":"Trane Technologies","g":"SP500"},
        {"t":"TDG","n":"TransDigm","g":"SP500"},{"t":"TRV","n":"Travelers","g":"SP500"},
        {"t":"TRGP","n":"Targa Resources","g":"SP500"},{"t":"TFC","n":"Truist Financial","g":"SP500"},
        {"t":"TYL","n":"Tyler Technologies","g":"SP500"},{"t":"TSN","n":"Tyson Foods","g":"SP500"},
        {"t":"USB","n":"US Bancorp","g":"SP500"},{"t":"UDR","n":"UDR Inc","g":"SP500"},
        {"t":"ULTA","n":"Ulta Beauty","g":"SP500"},{"t":"UAL","n":"United Airlines","g":"SP500"},
        {"t":"URI","n":"United Rentals","g":"SP500"},{"t":"UHS","n":"Universal Health","g":"SP500"},
        {"t":"VLO","n":"Valero Energy","g":"SP500"},{"t":"VTR","n":"Ventas","g":"SP500"},
        {"t":"VRSN","n":"VeriSign","g":"SP500"},{"t":"VRSK","n":"Verisk Analytics","g":"SP500"},
        {"t":"VTRS","n":"Viatris","g":"SP500"},{"t":"VST","n":"Vistra","g":"SP500"},
        {"t":"VMC","n":"Vulcan Materials","g":"SP500"},{"t":"GWW","n":"W.W. Grainger","g":"SP500"},
        {"t":"WAB","n":"Wabtec","g":"SP500"},{"t":"WBA","n":"Walgreens Boots","g":"SP500"},
        {"t":"WBD","n":"Warner Bros Discovery","g":"SP500"},{"t":"WEC","n":"WEC Energy","g":"SP500"},
        {"t":"WELL","n":"Welltower","g":"SP500"},{"t":"WST","n":"West Pharmaceutical","g":"SP500"},
        {"t":"WDC","n":"Western Digital","g":"SP500"},{"t":"WY","n":"Weyerhaeuser","g":"SP500"},
        {"t":"WMB","n":"Williams Companies","g":"SP500"},{"t":"WTW","n":"Willis Towers Watson","g":"SP500"},
        {"t":"WYNN","n":"Wynn Resorts","g":"SP500"},{"t":"XEL","n":"Xcel Energy","g":"SP500"},
        {"t":"XYL","n":"Xylem","g":"SP500"},{"t":"YUM","n":"Yum! Brands","g":"SP500"},
        {"t":"ZBRA","n":"Zebra Technologies","g":"SP500"},{"t":"ZBH","n":"Zimmer Biomet","g":"SP500"},
    ]

def get_dax():
    return [
        {"t":"ADS.DE","n":"Adidas","g":"DAX"},{"t":"AIR.DE","n":"Airbus","g":"DAX"},
        {"t":"ALV.DE","n":"Allianz","g":"DAX"},{"t":"BAS.DE","n":"BASF","g":"DAX"},
        {"t":"BAYN.DE","n":"Bayer","g":"DAX"},{"t":"BEI.DE","n":"Beiersdorf","g":"DAX"},
        {"t":"BMW.DE","n":"BMW","g":"DAX"},{"t":"BNR.DE","n":"Brenntag","g":"DAX"},
        {"t":"CBK.DE","n":"Commerzbank","g":"DAX"},{"t":"CON.DE","n":"Continental","g":"DAX"},
        {"t":"1COV.DE","n":"Covestro","g":"DAX"},{"t":"DTG.DE","n":"Daimler Truck","g":"DAX"},
        {"t":"DBK.DE","n":"Deutsche Bank","g":"DAX"},{"t":"DB1.DE","n":"Deutsche Boerse","g":"DAX"},
        {"t":"DHL.DE","n":"DHL Group","g":"DAX"},{"t":"DTE.DE","n":"Deutsche Telekom","g":"DAX"},
        {"t":"EOAN.DE","n":"E.ON","g":"DAX"},{"t":"FRE.DE","n":"Fresenius","g":"DAX"},
        {"t":"HNR1.DE","n":"Hannover Rueck","g":"DAX"},{"t":"HEI.DE","n":"Heidelberg Materials","g":"DAX"},
        {"t":"HEN3.DE","n":"Henkel","g":"DAX"},{"t":"IFX.DE","n":"Infineon","g":"DAX"},
        {"t":"MBG.DE","n":"Mercedes-Benz","g":"DAX"},{"t":"MRK.DE","n":"Merck KGaA","g":"DAX"},
        {"t":"MTX.DE","n":"MTU Aero Engines","g":"DAX"},{"t":"MUV2.DE","n":"Munich Re","g":"DAX"},
        {"t":"P911.DE","n":"Porsche AG","g":"DAX"},{"t":"PAH3.DE","n":"Porsche SE","g":"DAX"},
        {"t":"QIA.DE","n":"Qiagen","g":"DAX"},{"t":"RHM.DE","n":"Rheinmetall","g":"DAX"},
        {"t":"RWE.DE","n":"RWE","g":"DAX"},{"t":"SAP.DE","n":"SAP","g":"DAX"},
        {"t":"SRT3.DE","n":"Sartorius","g":"DAX"},{"t":"SIE.DE","n":"Siemens","g":"DAX"},
        {"t":"ENR.DE","n":"Siemens Energy","g":"DAX"},{"t":"SHL.DE","n":"Siemens Healthineers","g":"DAX"},
        {"t":"SY1.DE","n":"Symrise","g":"DAX"},{"t":"VOW3.DE","n":"Volkswagen","g":"DAX"},
        {"t":"VNA.DE","n":"Vonovia","g":"DAX"},{"t":"ZAL.DE","n":"Zalando","g":"DAX"},
    ]

def get_hsi():
    def yahoo_hk(code):
        return f"{int(code):04d}.HK"

    fallback = [
        "00001","00002","00003","00005","00006","00011","00012","00016","00017","00027","00066","00101",
        "00175","00241","00267","00288","00291","00316","00322","00386","00388","00669","00688","00700",
        "00762","00823","00836","00857","00868","00881","00939","00941","00960","00968","00981","00992",
        "01024","01038","01044","01088","01093","01099","01109","01113","01177","01209","01211","01299",
        "01378","01398","01810","01818","01876","01928","01929","01997","02015","02020","02057","02269",
        "02313","02318","02319","02331","02333","02382","02388","02628","02688","02899","03328","03690",
        "03692","03968","03988","06030","06098","06618","06690","06862","09618","09626","09633","09863",
        "09868","09888","09961","09988","09999",
    ]
    try:
        url = "https://www.aastocks.com/en/stocks/market/index/hk-index-con.aspx?index=HSI"
        txt = requests.get(url, headers={"User-Agent":"Mozilla/5.0"}, timeout=20).text
        codes = sorted(set(__import__("re").findall(r"\\b(\\d{5})\\.HK\\b", txt)))
        if len(codes) >= 70:
            print(f"  Hang Seng constituents loaded: {len(codes)} symbols")
            return [{"t": yahoo_hk(c), "n": f"{c}.HK", "g": "HSI"} for c in codes]
    except Exception as e:
        print(f"  HSI dynamic list failed -> fallback: {e}")
    print(f"  Hang Seng fallback list: {len(fallback)} symbols")
    return [{"t": yahoo_hk(c), "n": f"{c}.HK", "g": "HSI"} for c in fallback]

def get_trending_assets():
    return [
        {"t":"^GSPC","n":"S&P 500","g":"Index"},{"t":"^NDX","n":"Nasdaq 100","g":"Index"},
        {"t":"^DJI","n":"Dow Jones","g":"Index"},{"t":"^RUT","n":"Russell 2000","g":"Index"},
        {"t":"^GDAXI","n":"DAX 40","g":"Index"},{"t":"^FTSE","n":"FTSE 100","g":"Index"},
        {"t":"^FCHI","n":"CAC 40","g":"Index"},{"t":"^STOXX50E","n":"Euro Stoxx 50","g":"Index"},
        {"t":"^N225","n":"Nikkei 225","g":"Index"},{"t":"^HSI","n":"Hang Seng","g":"Index"},
        {"t":"000300.SS","n":"CSI 300","g":"Index"},{"t":"^AXJO","n":"ASX 200","g":"Index"},
        {"t":"^BSESN","n":"Sensex India","g":"Index"},{"t":"^KS11","n":"Kospi Korea","g":"Index"},
        {"t":"EURUSD=X","n":"EUR/USD","g":"Forex"},{"t":"GBPUSD=X","n":"GBP/USD","g":"Forex"},
        {"t":"USDJPY=X","n":"USD/JPY","g":"Forex"},{"t":"AUDUSD=X","n":"AUD/USD","g":"Forex"},
        {"t":"USDCHF=X","n":"USD/CHF","g":"Forex"},{"t":"USDCAD=X","n":"USD/CAD","g":"Forex"},
        {"t":"NZDUSD=X","n":"NZD/USD","g":"Forex"},{"t":"EURGBP=X","n":"EUR/GBP","g":"Forex"},
        {"t":"EURJPY=X","n":"EUR/JPY","g":"Forex"},{"t":"GBPJPY=X","n":"GBP/JPY","g":"Forex"},
        {"t":"AUDJPY=X","n":"AUD/JPY","g":"Forex"},{"t":"USDSGD=X","n":"USD/SGD","g":"Forex"},
        {"t":"GC=F","n":"Gold","g":"Metall"},{"t":"SI=F","n":"Silver","g":"Metall"},
        {"t":"PL=F","n":"Platinum","g":"Metall"},{"t":"PA=F","n":"Palladium","g":"Metall"},
        {"t":"CL=F","n":"WTI Oil","g":"Rohstoff"},{"t":"BZ=F","n":"Brent Oil","g":"Rohstoff"},
        {"t":"NG=F","n":"Natural Gas","g":"Rohstoff"},{"t":"HG=F","n":"Copper","g":"Rohstoff"},
    ]

def get_sectors():
    return [
        {"t":"XLK",  "n":"Technology",      "s":"Tech"},
        {"t":"XLV",  "n":"Healthcare",       "s":"Healthcare"},
        {"t":"XLRE", "n":"Real Estate",      "s":"Real Estate"},
        {"t":"XLE",  "n":"Energy",           "s":"Energy"},
        {"t":"XLP",  "n":"Consumer Staples", "s":"Consumer Staples"},
        {"t":"GLD",  "n":"Gold",             "s":"Gold"},
        {"t":"SLV",  "n":"Silver",           "s":"Silver"},
        {"t":"XLF",  "n":"Financials",       "s":"Finance"},
        {"t":"IGV",  "n":"Software",         "s":"Software"},
        {"t":"XLI",  "n":"Industrials",      "s":"Industrial"},
        {"t":"SPY",  "n":"S&P 500",          "s":"Benchmark"},
    ]

# ─── CALCULATIONS ────────────────────────────────────────────────
def calc_rsi(closes, period=14):
    if len(closes) < period + 2:
        return None
    closes = np.array(closes, dtype=float)
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    ag = np.mean(gains[:period])
    al = np.mean(losses[:period])
    for i in range(period, len(gains)):
        ag = (ag * (period - 1) + gains[i]) / period
        al = (al * (period - 1) + losses[i]) / period
    if al == 0:
        return 100.0
    return round(100 - 100 / (1 + ag / al), 1)


def calc_rsi_series(closes, period=14):
    closes = np.array(closes, dtype=float)
    out = [None] * len(closes)
    if len(closes) < period + 2:
        return out
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    ag = float(np.mean(gains[:period]))
    al = float(np.mean(losses[:period]))
    out[period] = 100.0 if al == 0 else round(100 - 100 / (1 + ag / al), 2)
    for i in range(period, len(gains)):
        ag = (ag * (period - 1) + gains[i]) / period
        al = (al * (period - 1) + losses[i]) / period
        out[i + 1] = 100.0 if al == 0 else round(100 - 100 / (1 + ag / al), 2)
    return out

def calc_ma_score(hist_daily):
    if hist_daily is None or len(hist_daily) < 20:
        return None, None
    closes = pd.Series(hist_daily["Close"].values, dtype=float)
    price  = float(closes.iloc[-1])
    n      = len(closes)
    emas = {
        10:  float(closes.ewm(span=10,  adjust=False).mean().iloc[-1]) if n >= 10  else None,
        20:  float(closes.ewm(span=20,  adjust=False).mean().iloc[-1]) if n >= 20  else None,
        50:  float(closes.ewm(span=50,  adjust=False).mean().iloc[-1]) if n >= 50  else None,
        100: float(closes.ewm(span=100, adjust=False).mean().iloc[-1]) if n >= 100 else None,
        200: float(closes.ewm(span=200, adjust=False).mean().iloc[-1]) if n >= 200 else None,
    }
    above = sum(1 for e in emas.values() if e is not None and price > e)
    below = sum(1 for e in emas.values() if e is not None and price < e)
    if above + below == 0:
        return 0, "neutral"
    score = max(-5, min(5, above - below))
    return score, "bullish" if score > 0 else ("bearish" if score < 0 else "neutral")

def is_in_golden_pocket(price, high, low):
    if high <= low or price <= 0:
        return False, 0
    fib_pos = (high - price) / (high - low) * 100
    return (61.8 <= fib_pos <= 65.0), round(fib_pos, 2)

def pct_change(closes, periods):
    if len(closes) <= periods:
        return None
    return round(float((closes.iloc[-1] / closes.iloc[-periods - 1] - 1) * 100), 2)


def last_ema(closes, span):
    return float(closes.ewm(span=span, adjust=False).mean().iloc[-1]) if len(closes) >= span else None


def process_stock(stock):
    t = stock["t"]; n = stock["n"]; g = stock["g"]
    try:
        hist_d, source = history_df(t, years=2, period="2y")
        if hist_d is None or len(hist_d) < 20:
            return None
        hist_d = hist_d.dropna(subset=["Close"])
        close_d = hist_d["Close"].astype(float)
        if len(close_d) < 2:
            return None
        if pd.Timestamp(close_d.index[-1]).date() < datetime.date.today() - datetime.timedelta(days=7):
            print(f"  ERROR {t}: latest stock price is stale ({close_d.index[-1]})")
            return None
        # Reuse this already fetched series when extending the full-history
        # MA files. Otherwise their old cache would remain frozen indefinitely.
        STOCK_RECENT_CLOSES[t] = close_d.copy()
        price, prev_close = snapshot_price(t, float(close_d.iloc[-1]))
        if price <= 0:
            return None
        chg_pct = round(float((price / (prev_close or close_d.iloc[-2]) - 1) * 100), 2)
        hist_52w = hist_d.tail(252) if len(hist_d) >= 252 else hist_d
        hi52 = round(float(max(hist_52w["High"].max(), price)), 4)
        lo52 = round(float(hist_52w["Low"].min()), 4)
        year_start = datetime.datetime(datetime.datetime.now().year, 1, 1)
        ytd = hist_d[hist_d.index >= str(year_start.date())]
        hi_ytd = round(float(max(ytd["High"].max(), price)), 4) if not ytd.empty else hi52
        lo_ytd = round(float(ytd["Low"].min()), 4) if not ytd.empty else lo52
        d_closes = close_d.tolist()
        rsi_d = calc_rsi(d_closes[-80:]) if len(d_closes) >= 16 else None
        weekly = close_d.resample("W-FRI").last().dropna()
        rsi_w = calc_rsi(weekly.tolist()[-80:]) if len(weekly) >= 16 else None
        in_gp_52w, fib_52w = is_in_golden_pocket(price, hi52, lo52)
        in_gp_ytd, fib_ytd = is_in_golden_pocket(price, hi_ytd, lo_ytd)
        e10, e20, e50 = last_ema(close_d, 10), last_ema(close_d, 20), last_ema(close_d, 50)
        e100, e200 = last_ema(close_d, 100), last_ema(close_d, 200)
        ma_ext = {}
        live_close = close_d.copy()
        live_close.iloc[-1] = price
        for ma_len in (50, 200):
            if len(live_close) >= ma_len + 40:
                ma = live_close.rolling(ma_len).mean()
                dist = ((live_close / ma) - 1) * 100
                vals = dist.dropna().astype(float)
                if len(vals) >= 60:
                    cur = float(vals.iloc[-1])
                    mean = float(vals.mean())
                    sigma = float(vals.std(ddof=1))
                    pctile = float((vals <= cur).sum() / len(vals) * 100)
                    ma_ext[str(ma_len)] = {
                        "dist": round(cur, 4),
                        "z": round((cur - mean) / sigma, 4) if sigma > 0 else None,
                        "pctile": round(pctile, 2),
                        "mean": round(mean, 4),
                        "sigma": round(sigma, 4) if sigma > 0 else None,
                        "obs": int(len(vals)),
                    }
        return {
            "ticker": t, "name": n, "group": g,
            "price": round(price, 4), "chg": chg_pct,
            "chg_1w": pct_change(close_d, 5), "chg_1m": pct_change(close_d, 21),
            "chg_3m": pct_change(close_d, 63),
            "hi52": hi52, "lo52": lo52, "hi_ytd": hi_ytd, "lo_ytd": lo_ytd,
            "fib_52w": fib_52w, "fib_ytd": fib_ytd,
            "in_gp_52w": in_gp_52w, "in_gp_ytd": in_gp_ytd,
            "rsi_weekly": rsi_w, "rsi_daily": rsi_d,
            "dist_from_hi": round((hi52 - price) / hi52 * 100, 1) if hi52 > 0 else None,
            "above_10":  bool(e10 and price > e10),
            "above_20":  bool(e20 and price > e20),
            "above_50":  bool(e50 and price > e50),
            "above_100": bool(e100 and price > e100),
            "above_200": bool(e200 and price > e200),
            "ma_ext": ma_ext,
            "source": source,
        }
    except Exception as e:
        print(f"  ERROR {t}: {e}")
        return None


def process_ma_stock_history(stock):
    t = stock["t"]; n = stock["n"]; g = stock["g"]
    try:
        cache_path = Path("ma_stock_history") / ma_stock_history_filename(t)
        cached_rows = None
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                cached_rows = cached.get("rows") if isinstance(cached, dict) else None
            except (OSError, ValueError, TypeError):
                pass
        recent = STOCK_RECENT_CLOSES.get(t)
        source = "recent_stock_history"
        if recent is None or recent.empty:
            hist_d, source = history_df(t, years=2, period="2y")
            if hist_d is None or hist_d.empty:
                return None
            recent = hist_d["Close"].astype(float)
        recent = recent.copy().dropna()
        recent.index = pd.to_datetime(recent.index).tz_localize(None).normalize()
        recent = recent[recent > 0].sort_index()
        if recent.empty or recent.index[-1].date() < datetime.date.today() - datetime.timedelta(days=7):
            print(f"  ERROR MA history {t}: recent closes are stale")
            return None
        if isinstance(cached_rows, list) and len(cached_rows) >= 260:
            cached_close = pd.Series({pd.Timestamp(r[0]): float(r[3]) for r in cached_rows
                                      if isinstance(r, list) and len(r) > 3 and r[3] is not None}, dtype=float)
            cached_close = cached_close[cached_close > 0].sort_index()
            overlap = cached_close.index.intersection(recent.index)
            if not overlap.empty:
                first = recent.index[0]
                scale = float(recent.loc[overlap[0]] / cached_close.loc[overlap[0]])
                if not np.isfinite(scale) or not 0.01 < scale < 100:
                    raise ValueError(f"implausible cache adjustment factor: {scale}")
                old_part = cached_close[cached_close.index < first] * scale
                close = pd.concat([old_part, recent]).sort_index()
                source = "cached_history+" + source
            else:
                close = recent
        else:
            close = recent
        if len(close) < 260:
            return None
        frame = pd.DataFrame(index=close.index)
        for ma_len in (20, 50, 200):
            ma = close.rolling(ma_len).mean()
            frame[f"dist{ma_len}"] = ((close / ma) - 1) * 100
        frame = frame.dropna(how="all")
        rows = []
        for dt, row in frame.iterrows():
            d50 = row.get("dist50")
            d200 = row.get("dist200")
            d20 = row.get("dist20")
            close_val = close.get(dt)
            rows.append([
                str(dt.date()),
                round(float(d50), 2) if pd.notna(d50) else None,
                round(float(d200), 2) if pd.notna(d200) else None,
                round(float(close_val), 4) if pd.notna(close_val) else None,
                round(float(d20), 2) if pd.notna(d20) else None,
            ])
        return {"ticker": t, "name": n, "group": g, "rows": rows, "source": source}
    except Exception as e:
        print(f"  ERROR MA history {t}: {e}")
        return None


def ma_stock_history_filename(ticker):
    return re.sub(r"[^A-Z0-9-]", "_", str(ticker or "").upper()) + ".json"


def _return_252_stats(dated_prices, windows):
    """Return trailing 252-trading-day log-return distribution stats by history window."""
    if len(dated_prices) < 253:
        return {}
    frame = pd.DataFrame(dated_prices, columns=["date", "close"])
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna().drop_duplicates("date", keep="last").sort_values("date")
    frame = frame[frame["close"] > 0]
    if len(frame) < 253:
        return {}
    frame["log_return"] = np.log(frame["close"] / frame["close"].shift(252)) * 100.0
    latest_date = frame["date"].iloc[-1]
    current = frame["log_return"].iloc[-1]
    if not np.isfinite(current):
        return {}
    out = {}
    for label, years in windows.items():
        sample = frame.dropna(subset=["log_return"])
        if years:
            cutoff = latest_date - pd.DateOffset(years=years)
            sample = sample[sample["date"] >= cutoff]
        vals = sample["log_return"].astype(float)
        if len(vals) < 60:
            continue
        mean = float(vals.mean())
        sigma = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        if not np.isfinite(sigma) or sigma <= 0:
            continue
        current_pct = float((vals <= float(current)).sum() / len(vals) * 100.0)
        normalization = float((math.exp((mean - float(current)) / 100.0) - 1.0) * 100.0)
        out[label] = {
            "current": round(float(current), 4),
            "mean": round(mean, 4),
            "sigma": round(sigma, 4),
            "z": round((float(current) - mean) / sigma, 4),
            "pctile": round(current_pct, 2),
            "normalization": round(normalization, 4),
            "obs": int(len(vals)),
            "start": str(sample["date"].iloc[0].date()),
            "end": str(sample["date"].iloc[-1].date()),
        }
    return out


def ma_stock_history_stats(history_items, stock_results, generated):
    live = {str(s.get("ticker", "")).upper(): s for s in stock_results if s.get("ticker")}
    stats_items = []
    gen_date = str(generated or "")[:10]
    windows = {
        "max": None,
        "20Y": 20,
        "10Y": 10,
        "5Y": 5,
        "1Y": 1,
    }
    for item in history_items:
        ticker = str(item.get("ticker", "")).upper()
        stock = live.get(ticker, {})
        ma_out = {}
        dated_prices = []
        for r in item.get("rows", []):
            if len(r) > 3 and r[3] is not None:
                try:
                    dated_prices.append((str(r[0]), float(r[3])))
                except (TypeError, ValueError):
                    pass
        if dated_prices and stock.get("price") is not None:
            try:
                live_price = float(stock["price"])
                if live_price > 0:
                    last_date = dated_prices[-1][0]
                    dated_prices[-1] = (last_date, live_price)
                    if gen_date and gen_date > last_date:
                        dated_prices.append((gen_date, live_price))
            except (TypeError, ValueError):
                pass
        return_252 = _return_252_stats(dated_prices, windows)
        for ma_len, idx in (("50", 1), ("200", 2)):
            dated_vals = []
            for r in item.get("rows", []):
                if len(r) > idx and r[idx] is not None and np.isfinite(float(r[idx])):
                    dated_vals.append((str(r[0]), float(r[idx])))
            live_dist = ((stock.get("ma_ext") or {}).get(ma_len) or {}).get("dist")
            if dated_vals and live_dist is not None and np.isfinite(float(live_dist)):
                last_row = next(
                    (r for r in reversed(item.get("rows", [])) if len(r) > idx and r[idx] is not None),
                    None,
                )
                live_dist = float(live_dist)
                if gen_date and last_row and gen_date > str(last_row[0]):
                    dated_vals.append((gen_date, live_dist))
                else:
                    dated_vals = dated_vals[:-1] + [(str(last_row[0]), live_dist)]
            ma_stats = {}
            end_date = dated_vals[-1][0] if dated_vals else None
            for label, years in windows.items():
                vals = dated_vals
                if years and end_date:
                    cutoff = datetime.datetime.strptime(end_date, "%Y-%m-%d").date()
                    cutoff = cutoff.replace(year=cutoff.year - years)
                    vals = [(d, v) for d, v in dated_vals if d >= str(cutoff)]
                clean_vals = [v for _, v in vals]
                if len(clean_vals) >= 60:
                    arr = pd.Series(clean_vals, dtype=float).dropna()
                    sigma = float(arr.std(ddof=1))
                    if sigma > 0 and live_dist is not None and np.isfinite(float(live_dist)):
                        mean = float(arr.mean())
                        pctile = float((arr <= float(live_dist)).sum() / len(arr) * 100)
                        ma_stats[label] = {
                            "mean": round(mean, 4),
                            "sigma": round(sigma, 4),
                            "z": round((float(live_dist) - mean) / sigma, 4),
                            "pctile": round(pctile, 2),
                            "obs": int(len(arr)),
                        }
            if ma_stats:
                ma_out[ma_len] = ma_stats
        stats_items.append({"ticker": ticker, "name": item.get("name") or ticker, "ma": ma_out, "return252": return_252})
    return stats_items


def process_trending(asset):
    t = asset["t"]; n = asset["n"]; g = asset["g"]
    try:
        hist_d, source = history_df(t, years=2, period="2y")
        if hist_d is None or len(hist_d) < 20:
            return None
        close_d = hist_d["Close"].dropna().astype(float)
        if len(close_d) < 2:
            return None
        price, prev_close = snapshot_price(t, float(close_d.iloc[-1]))
        if price <= 0:
            return None
        chg_pct = round(float((price / (prev_close or close_d.iloc[-2]) - 1) * 100), 2)
        hist_52w = hist_d.tail(252) if len(hist_d) >= 252 else hist_d
        score, trend = calc_ma_score(hist_d)
        return {
            "ticker": t, "name": n, "group": g,
            "price": round(price, 4), "chg": chg_pct,
            "chg_1w": pct_change(close_d, 5), "chg_1m": pct_change(close_d, 21),
            "chg_3m": pct_change(close_d, 63),
            "hi52": round(float(max(hist_52w["High"].max(), price)), 4),
            "lo52": round(float(hist_52w["Low"].min()), 4),
            "score": score, "trend": trend,
            "ema10": round(last_ema(close_d, 10), 4) if last_ema(close_d, 10) else None,
            "ema20": round(last_ema(close_d, 20), 4) if last_ema(close_d, 20) else None,
            "ema50": round(last_ema(close_d, 50), 4) if last_ema(close_d, 50) else None,
            "ema100": round(last_ema(close_d, 100), 4) if last_ema(close_d, 100) else None,
            "ema200": round(last_ema(close_d, 200), 4) if last_ema(close_d, 200) else None,
            "source": source,
        }
    except Exception as e:
        print(f"  ERROR Trending {t}: {e}")
        return None


def process_sector(stock):
    t = stock["t"]; n = stock["n"]; s = stock["s"]
    try:
        hist, source = history_df(t, years=2, period="2y")
        if hist is None or len(hist) < 20:
            return None
        closes = hist["Close"].dropna().astype(float)
        if len(closes) < 20:
            return None
        price, prev_close = snapshot_price(t, float(closes.iloc[-1]))
        year_start = datetime.datetime(datetime.datetime.now().year, 1, 1)
        ytd = hist[hist.index >= str(year_start.date())]
        chg_ytd = round(float((price / ytd["Close"].iloc[0] - 1) * 100), 2) if not ytd.empty else None
        dates = []
        if s == "Benchmark":
            idx_list = hist.index.strftime("%Y-%m-%d").tolist()
            dates = idx_list[-252:] if len(idx_list) >= 252 else idx_list
        return {
            "ticker": t, "name": n, "sector": s, "price": round(price, 4),
            "chg_1d": round(float((price / (prev_close or closes.iloc[-2]) - 1) * 100), 2),
            "chg_1w": pct_change(closes, 5), "chg_1m": pct_change(closes, 21),
            "chg_3m": pct_change(closes, 63), "chg_6m": pct_change(closes, 126),
            "chg_ytd": chg_ytd,
            "closes": closes.tolist(),
            "dates": dates,
            "source": source,
        }
    except Exception as e:
        print(f"  ERROR Sector {t}: {e}")
        return None

# ─── DUAL RRG WITH TAILS ─────────────────────────────────────────
def calc_rrg_series(sc, spy_c, window, sma_period, tail_len=10):
    mn = min(len(sc), len(spy_c))
    if mn < sma_period * 3:
        return None, None, "unknown", []
    sc_w = sc[-window:] if len(sc) >= window else sc
    spy_w = spy_c[-window:] if len(spy_c) >= window else spy_c
    mn2 = min(len(sc_w), len(spy_w))
    if mn2 < sma_period * 2:
        return None, None, "unknown", []
    sc_w = sc_w[-mn2:]
    spy_w = spy_w[-mn2:]
    rs = sc_w / spy_w * 100
    rs_sma = pd.Series(rs).rolling(sma_period).mean().values
    valid = rs_sma != 0
    rs_r = np.where(valid, rs / rs_sma * 100, np.nan)
    rs_rsma = pd.Series(rs_r).rolling(sma_period).mean().values
    valid2 = rs_rsma != 0
    rs_m = np.where(valid2, rs_r / rs_rsma * 100, np.nan)
    ok = ~(np.isnan(rs_r) | np.isnan(rs_m))
    if ok.sum() == 0:
        return None, None, "unknown", []
    valid_r = rs_r[ok]
    valid_m = rs_m[ok]
    n_valid = len(valid_r)
    tail_indices = list(range(max(0, n_valid - tail_len), n_valid))
    tail = [[round(float(valid_r[i]), 2), round(float(valid_m[i]), 2)] for i in tail_indices]
    r = round(float(valid_r[-1]), 2)
    m = round(float(valid_m[-1]), 2)
    if r >= 100 and m >= 100:   q = "leading"
    elif r >= 100 and m < 100:  q = "weakening"
    elif r < 100 and m < 100:   q = "lagging"
    else:                       q = "improving"
    return r, m, q, tail

def calc_rrg(sectors):
    spy = next((s for s in sectors if s["ticker"] == "SPY"), None)
    if not spy or not spy.get("closes"):
        return sectors
    spy_c = np.array(spy["closes"], dtype=float)
    for sec in sectors:
        if sec["ticker"] == "SPY":
            sec["rrg_12m"] = {"rs_ratio": 100.0, "rs_momentum": 100.0, "quadrant": "benchmark", "tail": []}
            sec["rrg_3m"]  = {"rs_ratio": 100.0, "rs_momentum": 100.0, "quadrant": "benchmark", "tail": []}
            sec["quadrant"] = "benchmark"; sec["agreement"] = True
            sec["diverging"] = False; sec["q_12m"] = "benchmark"; sec["q_3m"] = "benchmark"
            continue
        if not sec.get("closes"):
            sec["rrg_12m"] = {}; sec["rrg_3m"] = {}
            sec["quadrant"] = "unknown"; sec["agreement"] = False
            sec["diverging"] = False; sec["q_12m"] = "unknown"; sec["q_3m"] = "unknown"
            continue
        sc = np.array(sec["closes"], dtype=float)
        r12, m12, q12, tail12 = calc_rrg_series(sc, spy_c, 252, 10, tail_len=20)
        r3,  m3,  q3,  tail3  = calc_rrg_series(sc, spy_c, 66,  5,  tail_len=10)
        sec["rrg_12m"] = {"rs_ratio": r12, "rs_momentum": m12, "quadrant": q12, "tail": tail12}
        sec["rrg_3m"]  = {"rs_ratio": r3,  "rs_momentum": m3,  "quadrant": q3,  "tail": tail3}
        agreement = (q12 == q3) and q12 not in ("unknown", "benchmark")
        diverging = not agreement and q12 not in ("unknown", "benchmark") and q3 not in ("unknown", "benchmark")
        sec["quadrant"]  = q12 if q12 not in ("unknown", "benchmark") else q3
        sec["agreement"] = agreement; sec["diverging"] = diverging
        sec["q_12m"] = q12; sec["q_3m"] = q3
    for sec in sectors:
        sec.pop("closes", None)
    return sectors

# ─── BREADTH ─────────────────────────────────────────────────────
def calc_breadth(stock_results):
    sp    = [s for s in stock_results if s.get("group") == "SP500"]
    total = len(sp)
    if total == 0:
        return {}
    advancing = declining = new_highs = new_lows = 0
    above_10 = above_20 = above_50 = above_100 = above_200 = 0
    for s in sp:
        chg   = s.get("chg",   0)
        hi52  = s.get("hi52",  0)
        lo52  = s.get("lo52",  0)
        price = s.get("price", 0)
        if chg > 0:   advancing += 1
        elif chg < 0: declining += 1
        if hi52 > 0 and price >= hi52 * 0.985: new_highs += 1
        if lo52 > 0 and price <= lo52 * 1.015: new_lows  += 1
        if s.get("above_10"):  above_10  += 1
        if s.get("above_20"):  above_20  += 1
        if s.get("above_50"):  above_50  += 1
        if s.get("above_100"): above_100 += 1
        if s.get("above_200"): above_200 += 1
    def pct(n): return round(n / total * 100, 1) if total > 0 else 0
    ad_ratio = advancing / (advancing + declining) if (advancing + declining) > 0 else 0.5
    nh_pct   = round(new_highs / total * 100, 2)
    nl_pct   = round(new_lows  / total * 100, 2)
    hindenburg_active = (nh_pct > 2.2 and nl_pct > 2.2)
    result = {
        "pct_above_10":  pct(above_10),  "pct_above_20":  pct(above_20),
        "pct_above_50":  pct(above_50),  "pct_above_100": pct(above_100),
        "pct_above_200": pct(above_200),
        "new_highs": new_highs, "new_lows": new_lows,
        "nh_pct": nh_pct, "nl_pct": nl_pct,
        "advancing": advancing, "declining": declining,
        "ad_ratio": round(ad_ratio, 4),
        "mclellan": 0,
        "zweig_ratio":  round(ad_ratio, 4),
        "zweig_active": ad_ratio > 0.615,
        "zweig_setup":  ad_ratio < 0.40,
        "hindenburg_active": hindenburg_active,
        "hindenburg_nh_pct": nh_pct, "hindenburg_nl_pct": nl_pct,
        "universe_size": total,
        "calculated_from": "SP500 universe (EMAs)",
    }
    print(f"  Breadth: {advancing}↑ {declining}↓ | "
          f"200D:{pct(above_200)}% 50D:{pct(above_50)}% 20D:{pct(above_20)}% | "
          f"NH:{new_highs} NL:{new_lows} | Zweig:{round(ad_ratio,3)}")
    return result

# ─── INSIDER TRADING ─────────────────────────────────────────────
def fetch_insider_trades(sp500_list, lookback_days=14, min_value=50000):
    import csv, io
    trades  = []
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Accept": "text/csv,text/plain,*/*",
    }
    sp_tickers = {s["t"] for s in sp500_list if "." not in s["t"]}
    endpoints = [
        (f"http://openinsider.com/screener?s=&o=&pl=50&ph=&ll=&lh="
         f"&fd={lookback_days}&fdr=&td=0&tdr=&fdlyl=&fdlyh=&daysago="
         f"&xp=1&vl=&vh=&ocl=&och=&sic1=-1&sicl=100&sich=9999"
         f"&grp=0&nfl=&nfh=&nil=&nih=&nol=&noh=&v2l=&v2h=&oc2l=&oc2h="
         f"&sortcol=0&cnt=300&action=1&format=csv", "BUY"),
        (f"http://openinsider.com/screener?s=&o=&pl=50&ph=&ll=&lh="
         f"&fd={lookback_days}&fdr=&td=0&tdr=&fdlyl=&fdlyh=&daysago="
         f"&xs=1&vl=&vh=&ocl=&och=&sic1=-1&sicl=100&sich=9999"
         f"&grp=0&nfl=&nfh=&nil=&nih=&nol=&noh=&v2l=&v2h=&oc2l=&oc2h="
         f"&sortcol=0&cnt=300&action=1&format=csv", "SELL"),
    ]
    def parse_num(s):
        if not s: return 0.0
        s = s.strip().replace("$","").replace(",","").replace("+","")
        if not s or s == "-": return 0.0
        try:
            mult = 1
            if s.endswith("K"): mult = 1_000;     s = s[:-1]
            if s.endswith("M"): mult = 1_000_000; s = s[:-1]
            return float(s) * mult
        except: return 0.0
    for url, txn_type in endpoints:
        try:
            r = requests.get(url, headers=headers, timeout=20)
            print(f"  OpenInsider {txn_type}: HTTP {r.status_code}, {len(r.content)} bytes")
            if r.status_code != 200: continue
            content = r.text
            reader = csv.reader(io.StringIO(content))
            rows   = list(reader)
            print(f"  Parsed {len(rows)} CSV rows")
            if len(rows) < 2: continue
            count_before = len(trades)
            for row in rows[1:]:
                try:
                    if len(row) < 12: continue
                    if row[0].strip().lower() in ('x', '', 'filing date'): continue
                    if len(row) >= 13 and row[0].strip() in ('X', ''):
                        off = 1
                    else:
                        off = 0
                    filed   = row[off + 0].strip() if len(row) > off+0 else ""
                    traded  = row[off + 1].strip() if len(row) > off+1 else ""
                    ticker  = row[off + 2].strip().upper() if len(row) > off+2 else ""
                    company = row[off + 3].strip() if len(row) > off+3 else ""
                    insider = row[off + 4].strip() if len(row) > off+4 else ""
                    title   = row[off + 5].strip() if len(row) > off+5 else ""
                    price   = parse_num(row[off + 7]) if len(row) > off+7 else 0
                    qty     = int(parse_num(row[off + 8])) if len(row) > off+8 else 0
                    owned   = int(parse_num(row[off + 9])) if len(row) > off+9 else 0
                    val     = int(parse_num(row[off + 11])) if len(row) > off+11 else int(price*qty)
                    if not ticker or len(ticker) > 6: continue
                    if not insider: continue
                    if abs(val) < min_value: continue
                    if ticker not in sp_tickers: continue
                    trades.append({
                        "ticker": ticker, "company": company[:60],
                        "date": traded[:10], "filed": filed[:10],
                        "insider": insider[:50], "role": title[:40],
                        "type": txn_type, "shares": abs(qty),
                        "price": round(price, 2), "value": abs(val),
                        "owned_after": abs(owned), "cik": 0,
                    })
                except Exception: continue
            added = len(trades) - count_before
            print(f"  → {added} SP500 {txn_type} trades added")
            time.sleep(2.0)
        except Exception as e:
            print(f"  OpenInsider {txn_type} error: {e}")
    trades.sort(key=lambda x: x["value"], reverse=True)
    buys  = sum(1 for t in trades if t["type"] == "BUY")
    sells = sum(1 for t in trades if t["type"] == "SELL")
    print(f"  Insider total: {len(trades)} — {buys} buys / {sells} sells")
    return trades[:150]

# ─── GITHUB UPLOAD ───────────────────────────────────────────────
def upload_text_to_github(repo_path, content, message=None):
    if not GITHUB_TOKEN:
        print("  GitHub upload skipped: set GITHUB_TOKEN env var")
        return False
    url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{repo_path}"
    headers = {"Authorization": f"token {GITHUB_TOKEN}", "Accept": "application/vnd.github.v3+json"}
    r = requests.get(url, headers=headers, timeout=25)
    sha = r.json().get("sha") if r.status_code == 200 else None
    payload = {
        "message": message or f"Update {repo_path} {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "content": base64.b64encode(content.encode()).decode(),
    }
    if sha: payload["sha"] = sha
    r2 = requests.put(url, headers=headers, json=payload, timeout=180)
    if r2.status_code in [200, 201]:
        print(f"  GitHub upload OK: {repo_path}"); return True
    print(f"  GitHub error: {r2.status_code} {r2.text[:500]}"); return False


def upload_to_github(data_json):
    return upload_text_to_github(GITHUB_FILE, data_json)

# ─── MARKET INDICATORS ───────────────────────────────────────────
def chart_history(symbol, years=1, period="1y", limit=260):
    hist, source = history_df(symbol, years=years, period=period)
    if hist is None or hist.empty or "Close" not in hist.columns:
        return []
    rows = []
    hist = hist.sort_index()
    if limit:
        hist = hist.tail(limit)
    for idx, row in hist.iterrows():
        close = row.get("Close")
        if pd.isna(close):
            continue
        rows.append({
            "date": str(pd.Timestamp(idx).date()),
            "close": round(float(close), 4),
            "source": source,
        })
    return rows


def rows_from_history_df(hist, source, limit=None):
    if hist is None or hist.empty or "Close" not in hist.columns:
        return []
    rows = []
    hist = hist.sort_index()
    if limit:
        hist = hist.tail(limit)
    for idx, row in hist.iterrows():
        close = row.get("Close")
        if pd.isna(close):
            continue
        item = {
            "date": str(pd.Timestamp(idx).date()),
            "close": round(float(close), 4),
            "source": source,
        }
        for src_col, out_key in (("Open", "open"), ("High", "high"), ("Low", "low")):
            val = row.get(src_col)
            if val is not None and not pd.isna(val):
                item[out_key] = round(float(val), 4)
        rows.append(item)
    return rows


def return_histogram_payload(symbols=None, years=25):
    payload = {}
    for meta in symbols or RETURN_HISTOGRAM_SYMBOLS:
        symbol = meta["t"]
        try:
            hist = yf_df(symbol, period="max", interval="1d")
            source = "yfinance:max" if hist is not None and not hist.empty else "none"
            if hist is None or hist.empty or len(hist) < 120:
                hist, source = history_df(symbol, years=years, period="max")
            if hist is None or hist.empty or "Close" not in hist.columns:
                continue
            close = hist["Close"].astype(float).dropna().sort_index()
            if close.empty:
                continue
            monthly = close.resample("ME").last().dropna()
            returns = monthly.pct_change().dropna() * 100
            if len(returns) < 24:
                continue
            rows = []
            for idx, val in returns.items():
                rows.append({
                    "date": str(pd.Timestamp(idx).date()),
                    "ret": round(float(val), 4),
                })
            vals = returns.astype(float)
            mean = float(vals.mean())
            sigma = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            last_price = float(close.iloc[-1])
            prev_close = float(close.iloc[-2]) if len(close) > 1 else last_price
            payload[symbol] = {
                "ticker": symbol,
                "name": meta.get("n", symbol),
                "group": meta.get("g", "ETF"),
                "source": source,
                "frequency": "monthly",
                "start": str(pd.Timestamp(returns.index[0]).date()),
                "end": str(pd.Timestamp(returns.index[-1]).date()),
                "last_price": round(last_price, 4),
                "last_day_chg": round((last_price / prev_close - 1) * 100, 2) if prev_close else None,
                "mean": round(mean, 4),
                "sigma": round(sigma, 4),
                "plus_2sigma": round(mean + 2 * sigma, 4),
                "minus_2sigma": round(mean - 2 * sigma, 4),
                "observations": int(len(rows)),
                "returns": rows,
            }
        except Exception as e:
            print(f"  Return histogram {symbol}: {e}")
    return payload


def daily_change_payload(symbols=None, years=25, limit=6500):
    payload = {}
    for meta in symbols or DAILY_CHANGE_SYMBOLS:
        symbol = meta["t"]
        try:
            hist = yf_df(symbol, period="max", interval="1d")
            source = "yfinance:max" if hist is not None and not hist.empty else "none"
            if hist is None or hist.empty or len(hist) < 120:
                hist, source = history_df(symbol, years=years, period="max")
            if hist is None or hist.empty or "Close" not in hist.columns:
                continue
            close = hist["Close"].astype(float).dropna().sort_index()
            if len(close) < 60:
                continue
            daily_ret = close.pct_change().dropna() * 100
            rows = []
            for idx, ret in daily_ret.tail(limit).items():
                px = close.loc[idx]
                if pd.isna(px):
                    continue
                rows.append({
                    "date": str(pd.Timestamp(idx).date()),
                    "close": round(float(px), 4),
                    "ret": round(float(ret), 4),
                })
            vals = daily_ret.astype(float)
            mean = float(vals.mean())
            sigma = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            last_price = float(close.iloc[-1])
            prev_close = float(close.iloc[-2]) if len(close) > 1 else last_price
            payload[symbol] = {
                "ticker": symbol,
                "name": meta.get("n", symbol),
                "group": meta.get("g", "ETF"),
                "source": source,
                "frequency": "daily",
                "start": str(pd.Timestamp(daily_ret.index[0]).date()),
                "end": str(pd.Timestamp(daily_ret.index[-1]).date()),
                "last_price": round(last_price, 4),
                "last_day_chg": round((last_price / prev_close - 1) * 100, 2) if prev_close else None,
                "mean": round(mean, 4),
                "sigma": round(sigma, 4),
                "plus_2sigma": round(mean + 2 * sigma, 4),
                "minus_2sigma": round(mean - 2 * sigma, 4),
                "observations": int(len(rows)),
                "returns": rows,
            }
        except Exception as e:
            print(f"  Daily change {symbol}: {e}")
    return payload


def ma_distance_payload(symbols=None):
    payload = {}
    for meta in symbols or RETURN_HISTOGRAM_SYMBOLS:
        symbol = meta["t"]
        try:
            hist = yf_df(symbol, period="max", interval="1d")
            source = "yfinance:max" if hist is not None and not hist.empty else "none"
            if hist is None or hist.empty or len(hist) < 260:
                hist, source = history_df(symbol, years=years, period="max")
            if hist is None or hist.empty or "Close" not in hist.columns:
                continue
            close = hist["Close"].astype(float).dropna().sort_index()
            if len(close) < 260:
                continue
            ma50 = close.rolling(50).mean()
            ma200 = close.rolling(200).mean()
            rows = []
            for idx, px in close.items():
                m50 = ma50.loc[idx]
                m200 = ma200.loc[idx]
                item = {
                    "date": str(pd.Timestamp(idx).date()),
                    "close": round(float(px), 4),
                }
                if pd.notna(m50) and m50:
                    item["ma50"] = round(float(m50), 4)
                    item["dist50"] = round((float(px) / float(m50) - 1) * 100, 4)
                if pd.notna(m200) and m200:
                    item["ma200"] = round(float(m200), 4)
                    item["dist200"] = round((float(px) / float(m200) - 1) * 100, 4)
                if "dist50" in item or "dist200" in item:
                    rows.append(item)
            if len(rows) < 120:
                continue
            payload[symbol] = {
                "ticker": symbol,
                "name": meta.get("n", symbol),
                "group": meta.get("g", "ETF"),
                "source": source,
                "start": rows[0]["date"],
                "end": rows[-1]["date"],
                "last_price": round(float(close.iloc[-1]), 4),
                "rows": rows,
            }
        except Exception as e:
            print(f"  MA distance {symbol}: {e}")
    return payload


def _safe_float(value):
    try:
        if value is None:
            return None
        val = float(value)
        if not np.isfinite(val):
            return None
        return val
    except Exception:
        return None


def vix_sd_payload(years=20):
    hist = None
    source = "none"
    if EODHD.enabled:
        hist, source = EODHD.intraday_history(["VIX.INDX"], years=years, interval="1h")
        if hist is not None and not hist.empty:
            source = f"{source}_daily_high"
        else:
            hist, source = EODHD.eod_history(["VIX.INDX"], years=years)
    if hist is None or hist.empty:
        hist = yf_df("^VIX", period=f"{years}y", interval="1d")
        source = "yfinance:^VIX" if hist is not None and not hist.empty else "none"
    if hist is None or hist.empty or "Close" not in hist.columns:
        return [], {
            "current_vix": None,
            "current_sd": None,
            "current_sd_clamped": None,
            "signal": False,
            "threshold_vix": 35,
            "source": source,
        }

    rows = []
    hist = hist.sort_index()
    vix_ohlc = pd.DataFrame(index=pd.to_datetime(hist.index).normalize())
    vix_ohlc["close"] = pd.to_numeric(hist["Close"], errors="coerce")
    vix_ohlc["open"] = pd.to_numeric(hist["Open"] if "Open" in hist.columns else hist["Close"], errors="coerce")
    vix_ohlc["high"] = pd.to_numeric(hist["High"] if "High" in hist.columns else hist["Close"], errors="coerce")
    vix_ohlc["low"] = pd.to_numeric(hist["Low"] if "Low" in hist.columns else hist["Close"], errors="coerce")
    vix_ohlc = vix_ohlc.groupby(vix_ohlc.index).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
    }).dropna(subset=["close"])
    for idx, row in vix_ohlc.iterrows():
        close = float(row["close"])
        open_v = float(row["open"]) if np.isfinite(row["open"]) else close
        high = float(row["high"]) if np.isfinite(row["high"]) else close
        low = float(row["low"]) if np.isfinite(row["low"]) else close
        vix = max(open_v, high, close)
        if not np.isfinite(vix) or vix <= 0:
            continue
        sd = (float(vix) - 20.0) / 8.0
        sd_clamped = max(-2.0, min(7.0, sd))
        rows.append({
            "date": str(pd.Timestamp(idx).date()),
            "vix": round(float(vix), 2),
            "vix_open": round(open_v, 2),
            "vix_high": round(high, 2),
            "vix_low": round(low, 2),
            "vix_close": round(close, 2),
            "sd": round(sd, 2),
            "sd_clamped": round(sd_clamped, 2),
            "signal": bool(vix >= 35.0),
            "source": source,
            "interval": "1h" if "daily_high" in source else "1d",
            "method": "daily_open_high_close_stress",
        })

    current = rows[-1] if rows else {}
    return rows, {
        "current_vix": current.get("vix"),
        "current_sd": current.get("sd"),
        "current_sd_clamped": current.get("sd_clamped"),
        "signal": bool(current.get("signal")),
        "threshold_vix": 35,
        "source": source,
        "interval": current.get("interval"),
        "method": current.get("method"),
    }


def vix_realized_vol_payload(sp500_hist, vix_rows, rv_window=20):
    if sp500_hist is None or sp500_hist.empty or not vix_rows:
        return [], {
            "current_vix": None,
            "current_rv20": None,
            "current_premium": None,
            "current_ratio": None,
            "signal": False,
            "rv_window": rv_window,
        }

    closes = sp500_hist.sort_index()["Close"].dropna().astype(float)
    returns = np.log(closes / closes.shift(1))
    rv = returns.rolling(rv_window).std() * np.sqrt(252) * 100
    rv_df = pd.DataFrame({
        "spx": closes,
        "rv20": rv,
    })
    rv_df.index = pd.to_datetime(rv_df.index).normalize()
    rv_df = rv_df[~rv_df.index.duplicated(keep="last")]

    vix_df = pd.DataFrame(vix_rows)
    if vix_df.empty or "date" not in vix_df.columns or "vix" not in vix_df.columns:
        return [], {}
    vix_df["Date"] = pd.to_datetime(vix_df["date"], errors="coerce")
    vix_df["vix"] = pd.to_numeric(vix_df["vix"], errors="coerce")
    vix_df = vix_df.dropna(subset=["Date", "vix"]).set_index("Date").sort_index()
    vix_df.index = pd.to_datetime(vix_df.index).normalize()
    vix_df = vix_df[~vix_df.index.duplicated(keep="last")]

    merged = pd.concat([rv_df, vix_df[["vix"]]], axis=1, join="inner").dropna()
    rows = []
    for idx, row in merged.iterrows():
        rv20 = float(row["rv20"])
        vix = float(row["vix"])
        if not np.isfinite(rv20) or not np.isfinite(vix) or rv20 <= 0 or vix <= 0:
            continue
        premium = vix - rv20
        ratio = vix / rv20
        rows.append({
            "date": str(pd.Timestamp(idx).date()),
            "spx": round(float(row["spx"]), 4),
            "vix": round(vix, 2),
            "rv20": round(rv20, 2),
            "premium": round(premium, 2),
            "ratio": round(ratio, 3),
            "signal": bool(premium >= 10 and ratio >= 1.25),
        })

    current = rows[-1] if rows else {}
    return rows, {
        "current_vix": current.get("vix"),
        "current_rv20": current.get("rv20"),
        "current_premium": current.get("premium"),
        "current_ratio": current.get("ratio"),
        "signal": bool(current.get("signal")),
        "rv_window": rv_window,
        "signal_rule": "VIX - RV20 >= 10 and VIX/RV20 >= 1.25",
    }


def vix_spike_payload(years=20):
    hist = None
    source = "none"
    if EODHD.enabled:
        hist, source = EODHD.eod_history(["VIX.INDX"], years=years)
    if hist is None or hist.empty:
        hist = yf_df("^VIX", period=f"{years}y", interval="1d")
        source = "yfinance:^VIX" if hist is not None and not hist.empty else "none"
    if hist is None or hist.empty or "Close" not in hist.columns:
        return [], {"source": source, "status": "unavailable"}

    hist = hist.sort_index()
    vix_ohlc = pd.DataFrame(index=pd.to_datetime(hist.index).normalize())
    vix_ohlc["close"] = pd.to_numeric(hist["Close"], errors="coerce")
    vix_ohlc["open"] = pd.to_numeric(hist["Open"] if "Open" in hist.columns else hist["Close"], errors="coerce")
    vix_ohlc["high"] = pd.to_numeric(hist["High"] if "High" in hist.columns else hist["Close"], errors="coerce")
    vix_ohlc["low"] = pd.to_numeric(hist["Low"] if "Low" in hist.columns else hist["Close"], errors="coerce")
    vix_ohlc = vix_ohlc.groupby(vix_ohlc.index).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
    }).dropna(subset=["close"])
    vix_ohlc["vix"] = vix_ohlc[["open", "high", "close"]].max(axis=1)
    prev_close = vix_ohlc["close"].shift(1)
    close_pct = vix_ohlc["close"].pct_change() * 100.0
    stress_pct = (vix_ohlc["vix"] / prev_close - 1.0) * 100.0
    vix_ohlc["chg_pct"] = np.where(stress_pct > close_pct, stress_pct, close_pct)
    vix_ohlc["chg_abs"] = np.where(
        stress_pct > close_pct,
        vix_ohlc["vix"] - prev_close,
        vix_ohlc["close"].diff(),
    )
    df = vix_ohlc.dropna(subset=["chg_pct", "chg_abs"])
    rows = []
    for idx, row in df.iterrows():
        chg = float(row["chg_pct"])
        rows.append({
            "date": str(pd.Timestamp(idx).date()),
            "vix": round(float(row["vix"]), 2),
            "vix_open": round(float(row["open"]), 2),
            "vix_high": round(float(row["high"]), 2),
            "vix_low": round(float(row["low"]), 2),
            "vix_close": round(float(row["close"]), 2),
            "chg_pct": round(chg, 3),
            "chg_abs": round(float(row["chg_abs"]), 3),
            "method": "max_open_high_close_vs_prior_close",
        })

    vals = np.array([r["chg_pct"] for r in rows], dtype=float)
    current = rows[-1] if rows else {}
    return rows, {
        "source": source,
        "status": "available" if rows else "unavailable",
        "current_date": current.get("date"),
        "current_vix": current.get("vix"),
        "current_chg_pct": current.get("chg_pct"),
        "current_chg_abs": current.get("chg_abs"),
        "upper_95": round(float(np.nanpercentile(vals, 95)), 3) if len(vals) else None,
        "lower_5": round(float(np.nanpercentile(vals, 5)), 3) if len(vals) else None,
        "observations": len(rows),
        "years": years,
    }


def eodhd_sp500_history(years=10, display_start="2016-01-01"):
    # Fetch pre-display warmup so visible weekly calculations start with real values.
    display_dt = datetime.datetime.strptime(display_start, "%Y-%m-%d").date()
    warmup_start = display_dt - datetime.timedelta(days=220)
    hist, source = EODHD.eod_history(["GSPC.INDX", "SPY.US"], years=years, start_date=warmup_start)
    if hist is not None and not hist.empty:
        visible = hist[hist.index >= pd.Timestamp(display_start)]
        return rows_from_history_df(visible, source), hist, source
    fallback_rows = chart_history("SPY", years=years, period=f"{years}y", limit=None)
    if fallback_rows:
        df = pd.DataFrame(fallback_rows)
        df["Date"] = pd.to_datetime(df["date"])
        df["Close"] = pd.to_numeric(df["close"], errors="coerce")
        df = df.set_index("Date")[["Close"]].dropna()
        visible_rows = [r for r in fallback_rows if r.get("date", "") >= display_start]
        return visible_rows, df, "polygon_fallback"
    return [], None, "none"


def date_partial_week(weekly, last_observation):
    """Label an in-progress weekly bar with its last actual trading date."""
    if not weekly.empty and weekly.index[-1].date() > pd.Timestamp(last_observation).date():
        weekly = weekly.copy()
        weekly.index = weekly.index[:-1].append(pd.DatetimeIndex([pd.Timestamp(last_observation)]))
    return weekly


def weekly_rows_from_history_df(hist, source, display_start="2006-01-01"):
    if hist is None or hist.empty or "Close" not in hist.columns:
        return []
    closes = hist["Close"].astype(float).dropna().sort_index()
    weekly = date_partial_week(closes.resample("W-FRI").last().dropna(), closes.index[-1])
    rows = []
    for idx, close in weekly.items():
        date_s = str(pd.Timestamp(idx).date())
        if date_s >= display_start:
            rows.append({"date": date_s, "close": round(float(close), 4), "source": source})
    return rows


def sp500_weekly_rsi_payload(hist, source, display_start="2016-01-01"):
    if hist is None or hist.empty or "Close" not in hist.columns:
        return [], [], {"status": "unavailable", "source": source}
    closes = hist["Close"].astype(float).dropna().sort_index()
    weekly = date_partial_week(closes.resample("W-FRI").last().dropna(), closes.index[-1])
    rsi_values = calc_rsi_series(weekly.tolist(), 14)
    weekly_rows = []
    for idx, close, rsi in zip(weekly.index, weekly.values, rsi_values):
        weekly_rows.append({
            "date": str(pd.Timestamp(idx).date()),
            "close": round(float(close), 4),
            "rsi": None if rsi is None else round(float(rsi), 2),
        })
    weekly_rows = [row for row in weekly_rows if row["date"] >= display_start]

    signals = []
    start = None
    for i, row in enumerate(weekly_rows):
        rsi = row["rsi"]
        if rsi is None:
            continue
        if start is None and rsi < 40:
            start = i
        if start is not None and rsi >= 60:
            start_row = weekly_rows[start]
            signals.append({
                "start_index": start,
                "confirm_index": i,
                "start_date": start_row["date"],
                "confirm_date": row["date"],
                "start_rsi": start_row["rsi"],
                "confirm_rsi": row["rsi"],
                "start_close": start_row["close"],
                "confirm_close": row["close"],
            })
            start = None

    last_week = next((r for r in reversed(weekly_rows) if r["rsi"] is not None), None)
    last_signal = signals[-1] if signals else None
    if last_week is None:
        status = "unavailable"
    elif start is not None:
        status = "setup"
    elif last_signal and last_signal["confirm_date"] == last_week["date"]:
        status = "confirmed"
    elif last_week["rsi"] >= 60:
        status = "bullish"
    elif last_week["rsi"] < 40:
        status = "oversold"
    else:
        status = "neutral"

    return weekly_rows, signals, {
        "status": status,
        "source": source,
        "weekly_rsi": None if last_week is None else last_week["rsi"],
        "weekly_date": None if last_week is None else last_week["date"],
        "last_signal": last_signal,
        "active_setup_start": None if start is None else weekly_rows[start],
    }


def bt20_breadth_payload(years=30, display_start="1996-01-01"):
    start_date = datetime.date.today() - datetime.timedelta(days=int(years * 366))
    hist, source = EODHD.eod_history(["S5TW.INDX"], years=years, start_date=start_date)
    if hist is None or hist.empty or "Close" not in hist.columns:
        return [], [], {"status": "unavailable", "source": source}

    closes = hist["Close"].astype(float).dropna().sort_index()
    rows = []
    for idx, val in closes.items():
        date_s = str(pd.Timestamp(idx).date())
        if date_s < display_start:
            continue
        rows.append({"date": date_s, "value": round(float(val), 2), "source": source})

    signals = []
    setup_idx = None
    for i, row in enumerate(rows):
        val = row["value"]
        if setup_idx is None:
            if val < 15:
                setup_idx = i
            continue
        if val < rows[setup_idx]["value"]:
            setup_idx = i
        if i - setup_idx > 15:
            setup_idx = i if val < 15 else None
            continue
        if val >= 80:
            start = rows[setup_idx]
            signals.append({
                "start_index": setup_idx,
                "confirm_index": i,
                "start_date": start["date"],
                "confirm_date": row["date"],
                "start_value": start["value"],
                "confirm_value": row["value"],
            })
            setup_idx = None

    last = rows[-1] if rows else None
    last_signal = signals[-1] if signals else None
    if last is None:
        status = "unavailable"
    elif setup_idx is not None:
        status = "setup"
    elif last_signal and last_signal["confirm_date"] == last["date"]:
        status = "confirmed"
    elif last["value"] >= 80:
        status = "thrust_zone"
    elif last["value"] <= 15:
        status = "oversold"
    else:
        status = "neutral"

    return rows, signals, {
        "status": status,
        "source": source,
        "current": None if last is None else last["value"],
        "current_date": None if last is None else last["date"],
        "last_signal": last_signal,
        "active_setup_start": None if setup_idx is None else rows[setup_idx],
    }


def bt50_weekly_breadth_payload(years=30, display_start="1996-01-01"):
    start_date = datetime.date.today() - datetime.timedelta(days=int(years * 366))
    hist, source = EODHD.eod_history(["S5FI.INDX"], years=years, start_date=start_date)
    if hist is None or hist.empty or "Close" not in hist.columns:
        return [], [], {"status": "unavailable", "source": source}

    closes = hist["Close"].astype(float).dropna().sort_index()
    weekly = closes.resample("W-FRI").last().dropna()
    rows = []
    for idx, val in weekly.items():
        date_s = str(pd.Timestamp(idx).date())
        if date_s >= display_start:
            rows.append({"date": date_s, "value": round(float(val), 2), "source": source})

    signals = []
    setup_idx = None
    for i, row in enumerate(rows):
        val = row["value"]
        if setup_idx is None:
            if val < 10:
                setup_idx = i
            continue
        if val < rows[setup_idx]["value"]:
            setup_idx = i
        if i - setup_idx > 12:
            setup_idx = i if val < 10 else None
            continue
        if val >= 80:
            start = rows[setup_idx]
            signals.append({
                "start_index": setup_idx,
                "confirm_index": i,
                "start_date": start["date"],
                "confirm_date": row["date"],
                "start_value": start["value"],
                "confirm_value": row["value"],
            })
            setup_idx = None

    last = rows[-1] if rows else None
    last_signal = signals[-1] if signals else None
    if last is None:
        status = "unavailable"
    elif setup_idx is not None:
        status = "setup"
    elif last_signal and last_signal["confirm_date"] == last["date"]:
        status = "confirmed"
    elif last["value"] >= 80:
        status = "thrust_zone"
    elif last["value"] <= 10:
        status = "oversold"
    else:
        status = "neutral"

    return rows, signals, {
        "status": status,
        "source": source,
        "current": None if last is None else last["value"],
        "current_date": None if last is None else last["date"],
        "last_signal": last_signal,
        "active_setup_start": None if setup_idx is None else rows[setup_idx],
    }


def ma_breadth_compression_payload(years=30, display_start="1996-01-01", change_days=5, z_window=252):
    symbols = {
        "20d": "S5TW.INDX",
        "50d": "S5FI.INDX",
        "200d": "S5TH.INDX",
    }
    start_date = datetime.date.today() - datetime.timedelta(days=int(years * 366))
    series = {}
    sources = {}
    for key, sym in symbols.items():
        hist, source = EODHD.eod_history([sym], years=years, start_date=start_date)
        sources[key] = source
        if hist is None or hist.empty or "Close" not in hist.columns:
            continue
        closes = hist["Close"].astype(float).dropna().sort_index()
        series[key] = closes

    if not series:
        return [], {"status": "unavailable", "source": sources}

    df = pd.concat(series.values(), axis=1, join="outer", sort=False).sort_index().ffill()
    df.columns = list(series.keys())
    df = df.dropna(how="all")
    rows = []
    for key in list(series.keys()):
        df[f"chg_{key}"] = df[key] - df[key].shift(change_days)
        roll = df[f"chg_{key}"].rolling(z_window, min_periods=126)
        df[f"z_{key}"] = (df[f"chg_{key}"] - roll.mean()) / roll.std()

    for idx, row in df.iterrows():
        date_s = str(pd.Timestamp(idx).date())
        if date_s < display_start:
            continue
        out = {"date": date_s}
        for key in ["20d", "50d", "200d"]:
            if key in df.columns and pd.notna(row.get(key)):
                out[f"pct_{key}"] = round(float(row[key]), 2)
            if pd.notna(row.get(f"chg_{key}")):
                out[f"chg_{key}"] = round(float(row[f"chg_{key}"]), 2)
            if pd.notna(row.get(f"z_{key}")) and np.isfinite(row[f"z_{key}"]):
                out[f"z_{key}"] = round(float(row[f"z_{key}"]), 2)
        rows.append(out)

    last = rows[-1] if rows else None
    latest_key = "50d"
    latest_z = None if not last else last.get(f"z_{latest_key}")
    if latest_z is None:
        status = "unavailable"
    elif latest_z >= 2:
        status = "expansion"
    elif latest_z <= -2:
        status = "compression"
    else:
        status = "neutral"

    return rows, {
        "status": status,
        "source": sources,
        "current_date": None if last is None else last["date"],
        "change_days": change_days,
        "z_window": z_window,
        "default_metric": latest_key,
        "current_pct": None if last is None else last.get(f"pct_{latest_key}"),
        "current_change": None if last is None else last.get(f"chg_{latest_key}"),
        "current_z": latest_z,
        "start_date": rows[0]["date"] if rows else None,
        "observations": len(rows),
    }


def ma_breadth_compression_from_stock_histories(history_items, years=30, change_days=5, z_window=252):
    cutoff = pd.Timestamp(datetime.date.today() - datetime.timedelta(days=int(years * 366)))
    counts = {}
    for item in history_items or []:
        rows = item.get("rows") or []
        if not rows:
            continue
        dates, closes = [], []
        for r in rows:
            if len(r) < 4 or r[0] is None or r[3] is None:
                continue
            try:
                dt = pd.Timestamp(r[0])
                if dt < cutoff:
                    continue
                close = float(r[3])
                if close <= 0:
                    continue
                dates.append(dt)
                closes.append(close)
            except Exception:
                continue
        if len(closes) < 260:
            continue
        s = pd.Series(closes, index=pd.DatetimeIndex(dates)).sort_index()
        for ma_len, key in [(20, "20d"), (50, "50d"), (200, "200d")]:
            ma = s.rolling(ma_len).mean()
            above = (s > ma) & ma.notna()
            valid = ma.notna()
            for dt, is_valid in valid.items():
                if not bool(is_valid):
                    continue
                d = str(pd.Timestamp(dt).date())
                bucket = counts.setdefault(d, {"date": d, "n_20d": 0, "a_20d": 0, "n_50d": 0, "a_50d": 0, "n_200d": 0, "a_200d": 0})
                bucket[f"n_{key}"] += 1
                if bool(above.loc[dt]):
                    bucket[f"a_{key}"] += 1

    if not counts:
        return [], {"status": "unavailable", "source": "current_sp500_constituent_histories"}

    base_rows = []
    for d in sorted(counts):
        bucket = counts[d]
        out = {"date": d}
        for key in ["20d", "50d", "200d"]:
            n = bucket.get(f"n_{key}", 0)
            if n >= 100:
                out[f"pct_{key}"] = round(bucket.get(f"a_{key}", 0) / n * 100, 2)
                out[f"universe_{key}"] = int(n)
        if any(k.startswith("pct_") for k in out):
            base_rows.append(out)

    df = pd.DataFrame(base_rows).set_index(pd.to_datetime([r["date"] for r in base_rows])).sort_index()
    for key in ["20d", "50d", "200d"]:
        col = f"pct_{key}"
        if col not in df:
            continue
        df[f"chg_{key}"] = df[col] - df[col].shift(change_days)
        roll = df[f"chg_{key}"].rolling(z_window, min_periods=126)
        df[f"z_{key}"] = (df[f"chg_{key}"] - roll.mean()) / roll.std()

    rows = []
    for _, row in df.iterrows():
        out = {"date": row["date"]}
        for key in ["20d", "50d", "200d"]:
            for prefix in ["pct", "chg", "z"]:
                col = f"{prefix}_{key}"
                if col in row and pd.notna(row[col]) and np.isfinite(row[col]):
                    out[col] = round(float(row[col]), 2)
            ucol = f"universe_{key}"
            if ucol in row and pd.notna(row[ucol]):
                out[ucol] = int(row[ucol])
        rows.append(out)

    last = rows[-1] if rows else None
    latest_key = "50d"
    latest_z = None if not last else last.get(f"z_{latest_key}")
    if latest_z is None:
        status = "unavailable"
    elif latest_z >= 2:
        status = "expansion"
    elif latest_z <= -2:
        status = "compression"
    else:
        status = "neutral"

    return rows, {
        "status": status,
        "source": "current_sp500_constituent_histories",
        "method": "Current S&P 500 constituents; survivorship-biased breadth history",
        "current_date": None if last is None else last["date"],
        "change_days": change_days,
        "z_window": z_window,
        "default_metric": latest_key,
        "current_pct": None if last is None else last.get(f"pct_{latest_key}"),
        "current_change": None if last is None else last.get(f"chg_{latest_key}"),
        "current_z": latest_z,
        "start_date": rows[0]["date"] if rows else None,
        "observations": len(rows),
    }


def sp500_new_lows_from_stock_histories(history_items, stock_results, display_start="2006-01-01", lookback=252, smooth=10, threshold=4.0):
    sp500_tickers = {
        str(row.get("ticker", "")).upper()
        for row in (stock_results or [])
        if row.get("group") == "SP500" and row.get("ticker")
    }
    counts = {}
    for item in history_items or []:
        ticker = str(item.get("ticker", "")).upper()
        if ticker not in sp500_tickers:
            continue
        dates, closes = [], []
        for r in item.get("rows") or []:
            if len(r) < 4 or r[0] is None or r[3] is None:
                continue
            try:
                close = float(r[3])
                if close <= 0:
                    continue
                dates.append(pd.Timestamp(r[0]))
                closes.append(close)
            except Exception:
                continue
        if len(closes) < lookback:
            continue
        s = pd.Series(closes, index=pd.DatetimeIndex(dates)).sort_index()
        roll_low = s.rolling(lookback, min_periods=max(80, lookback // 2)).min()
        valid = roll_low.notna()
        at_low = (s <= roll_low * 1.0001) & valid
        for dt, is_valid in valid.items():
            if not bool(is_valid) or str(pd.Timestamp(dt).date()) < display_start:
                continue
            d = str(pd.Timestamp(dt).date())
            bucket = counts.setdefault(d, {"date": d, "universe": 0, "new_lows": 0})
            bucket["universe"] += 1
            if bool(at_low.loc[dt]):
                bucket["new_lows"] += 1

    base_rows = []
    for d in sorted(counts):
        bucket = counts[d]
        universe = bucket["universe"]
        if universe < 100:
            continue
        new_lows = bucket["new_lows"]
        base_rows.append({
            "date": d,
            "new_lows": int(new_lows),
            "universe": int(universe),
            "pct": round(new_lows / universe * 100, 2),
        })
    if not base_rows:
        return [], {
            "status": "unavailable",
            "source": "current_sp500_constituent_histories",
            "method": "10D SMA of percent of current S&P 500 constituents at 12-month closing lows",
        }

    df = pd.DataFrame(base_rows)
    df["avg10"] = df["pct"].rolling(smooth, min_periods=1).mean()
    rows = []
    for _, row in df.iterrows():
        rows.append({
            "date": row["date"],
            "new_lows": int(row["new_lows"]),
            "universe": int(row["universe"]),
            "pct": round(float(row["pct"]), 2),
            "avg10": round(float(row["avg10"]), 2),
            "signal": bool(row["avg10"] > threshold),
        })

    last = rows[-1]
    return rows, {
        "status": "stress" if last["avg10"] > threshold else "normal",
        "source": "current_sp500_constituent_histories",
        "method": "10D SMA of percent of current S&P 500 constituents at 12-month closing lows; survivorship-biased",
        "current_date": last["date"],
        "current_pct": last["pct"],
        "current_avg10": last["avg10"],
        "current_new_lows": last["new_lows"],
        "current_universe": last["universe"],
        "lookback_days": lookback,
        "smooth_days": smooth,
        "threshold": threshold,
        "start_date": rows[0]["date"],
        "observations": len(rows),
    }


def sp500_new_highs_from_stock_histories(history_items, stock_results, display_start="2006-01-01", lookback=252, smooth=10, threshold=15.0):
    sp500_tickers = {
        str(row.get("ticker", "")).upper()
        for row in (stock_results or [])
        if row.get("group") == "SP500" and row.get("ticker")
    }
    counts = {}
    for item in history_items or []:
        ticker = str(item.get("ticker", "")).upper()
        if ticker not in sp500_tickers:
            continue
        dates, closes = [], []
        for r in item.get("rows") or []:
            if len(r) < 4 or r[0] is None or r[3] is None:
                continue
            try:
                close = float(r[3])
                if close <= 0:
                    continue
                dates.append(pd.Timestamp(r[0]))
                closes.append(close)
            except Exception:
                continue
        if len(closes) < lookback:
            continue
        s = pd.Series(closes, index=pd.DatetimeIndex(dates)).sort_index()
        roll_high = s.rolling(lookback, min_periods=max(80, lookback // 2)).max()
        valid = roll_high.notna()
        at_high = (s >= roll_high * 0.9999) & valid
        for dt, is_valid in valid.items():
            if not bool(is_valid) or str(pd.Timestamp(dt).date()) < display_start:
                continue
            d = str(pd.Timestamp(dt).date())
            bucket = counts.setdefault(d, {"date": d, "universe": 0, "new_highs": 0})
            bucket["universe"] += 1
            if bool(at_high.loc[dt]):
                bucket["new_highs"] += 1

    base_rows = []
    for d in sorted(counts):
        bucket = counts[d]
        universe = bucket["universe"]
        if universe < 100:
            continue
        new_highs = bucket["new_highs"]
        base_rows.append({
            "date": d,
            "new_highs": int(new_highs),
            "universe": int(universe),
            "pct": round(new_highs / universe * 100, 2),
        })
    if not base_rows:
        return [], {
            "status": "unavailable",
            "source": "current_sp500_constituent_histories",
            "method": "10D SMA of percent of current S&P 500 constituents at 12-month closing highs",
        }

    df = pd.DataFrame(base_rows)
    df["avg10"] = df["pct"].rolling(smooth, min_periods=1).mean()
    rows = []
    for _, row in df.iterrows():
        rows.append({
            "date": row["date"],
            "new_highs": int(row["new_highs"]),
            "universe": int(row["universe"]),
            "pct": round(float(row["pct"]), 2),
            "avg10": round(float(row["avg10"]), 2),
            "signal": bool(row["avg10"] > threshold),
        })

    last = rows[-1]
    return rows, {
        "status": "expansion" if last["avg10"] > threshold else "normal",
        "source": "current_sp500_constituent_histories",
        "method": "10D SMA of percent of current S&P 500 constituents at 12-month closing highs; survivorship-biased",
        "current_date": last["date"],
        "current_pct": last["pct"],
        "current_avg10": last["avg10"],
        "current_new_highs": last["new_highs"],
        "current_universe": last["universe"],
        "lookback_days": lookback,
        "smooth_days": smooth,
        "threshold": threshold,
        "start_date": rows[0]["date"],
        "observations": len(rows),
    }


def zweig_breadth_thrust_from_stock_histories(history_items, years=30, display_start="2008-01-01", lower=0.40, upper=0.615, window=10, min_gap=42):
    source = "current_sp500_constituent_histories"
    method = "Algorithmic fallback own-version Zweig Breadth Thrust over 10D EMA of S&P 500 constituent advancing/(advancing+declining); current S&P 500 constituent history is survivorship-biased"
    rows = []

    if EODHD.enabled:
        try:
            display_dt = datetime.datetime.strptime(display_start, "%Y-%m-%d").date()
            warmup_start = display_dt - datetime.timedelta(days=120)
            adv_hist, adv_source = EODHD.eod_history(["ADVN.INDX"], years=years, start_date=warmup_start)
            dec_hist, dec_source = EODHD.eod_history(["DECN.INDX"], years=years, start_date=warmup_start)
            if adv_hist is not None and dec_hist is not None and not adv_hist.empty and not dec_hist.empty:
                df = pd.DataFrame({
                    "advancing": adv_hist["Close"].astype(float),
                    "declining": dec_hist["Close"].astype(float),
                }).dropna().sort_index()
                df = df[(df["advancing"] >= 0) & (df["declining"] >= 0)]
                df["universe"] = df["advancing"] + df["declining"]
                df = df[df["universe"] > 0]
                df["ratio"] = df["advancing"] / df["universe"]
                df["zbt"] = df["ratio"].ewm(span=10, adjust=False).mean()
                visible = df[df.index >= pd.Timestamp(display_start)]
                rows = [{
                    "date": str(pd.Timestamp(idx).date()),
                    "advancing": int(round(row["advancing"])),
                    "declining": int(round(row["declining"])),
                    "universe": int(round(row["universe"])),
                    "ratio": round(float(row["ratio"]), 4),
                    "zbt": round(float(row["zbt"]), 4),
                } for idx, row in visible.iterrows()]
                if rows:
                    source = f"{adv_source}+{dec_source}"
                    method = "Classic Zweig Breadth Thrust over 10D EMA of NYSE advancing issues divided by advancing plus declining issues; signal confirms when the EMA moves from <= lower to >= upper within the window"
        except Exception:
            rows = []

    if rows:
        base_rows = []
    else:
        base_rows = None
    cutoff = pd.Timestamp(datetime.date.today() - datetime.timedelta(days=int(years * 366)))
    if base_rows is None:
        counts = {}
        for item in history_items or []:
            item_rows = item.get("rows") or []
            series = []
            for r in item_rows:
                if len(r) < 4 or r[0] is None or r[3] is None:
                    continue
                try:
                    dt = pd.Timestamp(r[0])
                    close = float(r[3])
                    if close <= 0:
                        continue
                    series.append((dt, close))
                except Exception:
                    continue
            if len(series) < 260:
                continue
            s = pd.Series([x[1] for x in series], index=pd.DatetimeIndex([x[0] for x in series])).sort_index()
            chg = s.diff()
            for dt, val in chg.items():
                if pd.isna(val) or dt < cutoff:
                    continue
                d = str(pd.Timestamp(dt).date())
                bucket = counts.setdefault(d, {"date": d, "advancing": 0, "declining": 0})
                if val > 0:
                    bucket["advancing"] += 1
                elif val < 0:
                    bucket["declining"] += 1

        base_rows = []
        for d in sorted(counts):
            bucket = counts[d]
            total = bucket["advancing"] + bucket["declining"]
            if total < 100 or d < display_start:
                continue
            base_rows.append({
                "date": d,
                "advancing": int(bucket["advancing"]),
                "declining": int(bucket["declining"]),
                "universe": int(total),
                "ratio": bucket["advancing"] / total,
            })
        if not base_rows:
            return [], [], {"status": "unavailable", "source": source}

        df = pd.DataFrame(base_rows)
        df["zbt"] = df["ratio"].ewm(span=10, adjust=False).mean()
        rows = []
        for _, row in df.iterrows():
            rows.append({
                "date": row["date"],
                "advancing": int(row["advancing"]),
                "declining": int(row["declining"]),
                "universe": int(row["universe"]),
                "ratio": round(float(row["ratio"]), 4),
                "zbt": round(float(row["zbt"]), 4),
            })

    signals = []
    setup_idx = None
    last_signal_idx = -100000
    for i, row in enumerate(rows):
        val = row["zbt"]
        if val <= lower:
            setup_idx = i
            continue
        if setup_idx is None:
            continue
        if i - setup_idx > window:
            setup_idx = None
            continue
        if val >= upper:
            if i - last_signal_idx >= min_gap:
                signals.append({
                    "start_index": setup_idx,
                    "confirm_index": i,
                    "start_date": rows[setup_idx]["date"],
                    "confirm_date": row["date"],
                    "start_value": rows[setup_idx]["zbt"],
                    "confirm_value": row["zbt"],
                })
                last_signal_idx = i
            setup_idx = None

    last = rows[-1] if rows else None
    last_signal = signals[-1] if signals else None
    if last is None:
        status = "unavailable"
    elif setup_idx is not None:
        status = "setup"
    elif last_signal and last_signal["confirm_date"] == last["date"]:
        status = "confirmed"
    elif last["zbt"] >= upper:
        status = "thrust_zone"
    elif last["zbt"] <= lower:
        status = "washout"
    else:
        status = "neutral"

    return rows, signals, {
        "status": status,
        "source": source,
        "method": method + "; setup window refreshes on every new <= lower reading",
        "lower": lower,
        "upper": upper,
        "window_days": window,
        "min_gap_days": min_gap,
        "current": None if last is None else last["zbt"],
        "current_ratio": None if last is None else last["ratio"],
        "current_date": None if last is None else last["date"],
        "last_signal": last_signal,
        "active_setup_start": None if setup_idx is None else rows[setup_idx],
        "start_date": rows[0]["date"] if rows else None,
        "observations": len(rows),
    }


def spy_binary_returns_payload(spy_rows, roc_windows=(1, 2, 3, 5, 10, 20, 40, 60), scale=3):
    dates, closes = [], []
    for r in spy_rows or []:
        try:
            close = float(r.get("close"))
            if close <= 0:
                continue
            dates.append(pd.Timestamp(r.get("date")))
            closes.append(close)
        except Exception:
            continue
    if len(closes) < max(260, max(roc_windows) + 20):
        return [], [], {"status": "unavailable", "source": "sp500_history_rsi"}

    close = pd.Series(closes, index=pd.DatetimeIndex(dates)).sort_index()
    close = close[~close.index.duplicated(keep="last")]
    df = pd.DataFrame({"spy": close})
    parts = []
    for window in roc_windows:
        parts.append(np.sign(df["spy"].pct_change(window)).rename(f"roc_{window}"))
    signals_frame = pd.concat(parts, axis=1)
    df["value"] = signals_frame.sum(axis=1, min_count=len(roc_windows)) * scale
    df["ma20"] = df["value"].rolling(20, min_periods=10).mean()
    df["raw"] = df["value"]

    rows = []
    for idx, row in df.dropna(subset=["value"]).iterrows():
        val = float(row["value"])
        state = "accumulation" if val > 0 else "distribution" if val < 0 else "neutral"
        rows.append({
            "date": str(pd.Timestamp(idx).date()),
            "spy": round(float(row["spy"]), 4),
            "value": round(val, 2),
            "raw": round(float(row["raw"]), 2),
            "ma20": None if pd.isna(row.get("ma20")) else round(float(row["ma20"]), 2),
            "state": state,
        })

    signals = []
    setup_low = False
    last_signal_i = -10_000
    for i, row in enumerate(rows):
        val = row.get("ma20")
        prev = rows[i - 1].get("ma20") if i > 0 else val
        if val is None or prev is None:
            continue
        val = float(val)
        prev = float(prev)
        if val <= -18:
            setup_low = True
        if prev <= 0 < val:
            if setup_low and i - last_signal_i >= 21:
                signals.append({"date": row["date"], "confirm_date": row["date"], "type": "bull", "value": row["value"], "spy": row["spy"]})
                last_signal_i = i
            setup_low = False

    latest = rows[-1] if rows else {}
    return rows, signals, {
        "status": latest.get("state", "unavailable"),
        "source": "sp500_history_rsi",
        "method": "SPY combined ROC windows in binary form",
        "roc_windows": list(roc_windows),
        "scale": scale,
        "current_value": latest.get("value"),
        "current_raw": latest.get("raw"),
        "current_date": latest.get("date"),
        "last_signal": signals[-1] if signals else None,
        "observations": len(rows),
    }


def coinmetrics_btc_priceusd(start_time="2010-01-01"):
    url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    params = {
        "assets": "btc",
        "metrics": "PriceUSD",
        "frequency": "1d",
        "start_time": start_time,
        "page_size": 10000,
    }
    out = []
    try:
        while url:
            r = requests.get(url, params=params if not out else None, timeout=30)
            r.raise_for_status()
            payload = r.json()
            out.extend(payload.get("data", []))
            url = payload.get("next_page_url")
            params = None
    except Exception:
        return pd.Series(dtype=float)
    if not out:
        return pd.Series(dtype=float)
    df = pd.DataFrame(out)
    if "time" not in df.columns or "PriceUSD" not in df.columns:
        return pd.Series(dtype=float)
    s = pd.to_numeric(df["PriceUSD"], errors="coerce")
    s.index = pd.to_datetime(df["time"], errors="coerce").dt.tz_localize(None).dt.normalize()
    s = s.dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


def btc_binary_xl_payload(display_start="2010-01-01", roc_windows=(1, 2, 3, 5, 10, 20, 40, 60, 90, 120, 180, 365), scale=15):
    close = coinmetrics_btc_priceusd(display_start)
    source = "coinmetrics:btc.PriceUSD"
    yf_close = pd.Series(dtype=float)
    hist = yf_history(yf.Ticker("BTC-USD"), "max", "1d")
    if hist is not None and not hist.empty and "Close" in hist.columns:
        yf_close = hist["Close"].astype(float).dropna()
        yf_close.index = pd.to_datetime(yf_close.index).tz_localize(None).normalize()
        yf_close = yf_close[~yf_close.index.duplicated(keep="last")].sort_index()
    if close.empty:
        close = yf_close
        source = "yfinance:BTC-USD"
    elif not yf_close.empty:
        extra = yf_close[yf_close.index > close.index.max()]
        if not extra.empty:
            close = pd.concat([close, extra]).sort_index()
            source = "coinmetrics:btc.PriceUSD + yfinance:BTC-USD latest"
    close = close[close.index >= pd.Timestamp(display_start)]
    if len(close) < max(500, max(roc_windows) + 20):
        return [], [], {"status": "unavailable", "source": source}

    df = pd.DataFrame({"btc": close})
    parts = []
    for window in roc_windows:
        parts.append(np.sign(df["btc"].pct_change(window)).rename(f"roc_{window}"))
    signals_frame = pd.concat(parts, axis=1)
    df["value"] = signals_frame.sum(axis=1, min_count=len(roc_windows)) * scale
    df["ma20"] = df["value"].rolling(20, min_periods=10).mean()
    df["raw"] = df["value"]

    rows = []
    for idx, row in df.dropna(subset=["value"]).iterrows():
        val = float(row["value"])
        state = "accumulation" if val > 0 else "distribution" if val < 0 else "neutral"
        rows.append({
            "date": str(pd.Timestamp(idx).date()),
            "btc": round(float(row["btc"]), 4),
            "value": round(val, 2),
            "raw": round(float(row["raw"]), 2),
            "ma20": None if pd.isna(row.get("ma20")) else round(float(row["ma20"]), 2),
            "state": state,
        })

    signals = []
    setup_low = False
    last_signal_i = -10_000
    for i, row in enumerate(rows):
        val = row.get("ma20")
        prev = rows[i - 1].get("ma20") if i > 0 else val
        if val is None or prev is None:
            continue
        val = float(val)
        prev = float(prev)
        if val <= -110:
            setup_low = True
        if prev <= 0 < val:
            if setup_low and i - last_signal_i >= 60:
                signals.append({"date": row["date"], "confirm_date": row["date"], "type": "bull", "value": row["value"], "btc": row["btc"]})
                last_signal_i = i
            setup_low = False

    latest = rows[-1] if rows else {}
    return rows, signals, {
        "status": latest.get("state", "unavailable"),
        "source": source,
        "method": "BTC-USD combined ROC windows in binary XL form",
        "roc_windows": list(roc_windows),
        "scale": scale,
        "current_value": latest.get("value"),
        "current_raw": latest.get("raw"),
        "current_date": latest.get("date"),
        "last_signal": signals[-1] if signals else None,
        "observations": len(rows),
    }


def gold_binary_payload(display_start="2000-01-01", roc_windows=(1, 2, 3, 5, 10, 20, 40, 60), scale=3):
    hist = yf_df("GC=F", period="max", interval="1d")
    source = "yfinance:GC=F"
    if hist is None or hist.empty or "Close" not in hist.columns:
        hist = yf_df("GLD", period="max", interval="1d")
        source = "yfinance:GLD"
    if hist is None or hist.empty or "Close" not in hist.columns:
        return [], [], {"status": "unavailable", "source": source}

    close = hist["Close"].astype(float).dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    close = close[~close.index.duplicated(keep="last")].sort_index()
    close = close[close.index >= pd.Timestamp(display_start)]
    if len(close) < max(260, max(roc_windows) + 20):
        return [], [], {"status": "unavailable", "source": source}

    df = pd.DataFrame({"gold": close})
    parts = []
    for window in roc_windows:
        parts.append(np.sign(df["gold"].pct_change(window)).rename(f"roc_{window}"))
    signals_frame = pd.concat(parts, axis=1)
    df["value"] = signals_frame.sum(axis=1, min_count=len(roc_windows)) * scale
    df["ma20"] = df["value"].rolling(20, min_periods=10).mean()
    df["raw"] = df["value"]

    rows = []
    for idx, row in df.dropna(subset=["value"]).iterrows():
        val = float(row["value"])
        state = "accumulation" if val > 0 else "distribution" if val < 0 else "neutral"
        rows.append({
            "date": str(pd.Timestamp(idx).date()),
            "gold": round(float(row["gold"]), 4),
            "value": round(val, 2),
            "raw": round(float(row["raw"]), 2),
            "ma20": None if pd.isna(row.get("ma20")) else round(float(row["ma20"]), 2),
            "state": state,
        })

    signals = []
    setup_low = False
    last_signal_i = -10_000
    for i, row in enumerate(rows):
        val = row.get("ma20")
        prev = rows[i - 1].get("ma20") if i > 0 else val
        if val is None or prev is None:
            continue
        val = float(val)
        prev = float(prev)
        if val <= -18:
            setup_low = True
        if prev <= 0 < val:
            if setup_low and i - last_signal_i >= 21:
                signals.append({"date": row["date"], "confirm_date": row["date"], "type": "bull", "value": row["value"], "gold": row["gold"]})
                last_signal_i = i
            setup_low = False

    latest = rows[-1] if rows else {}
    return rows, signals, {
        "status": latest.get("state", "unavailable"),
        "source": source,
        "method": "Gold combined ROC windows in binary form",
        "roc_windows": list(roc_windows),
        "scale": scale,
        "current_value": latest.get("value"),
        "current_raw": latest.get("raw"),
        "current_date": latest.get("date"),
        "last_signal": signals[-1] if signals else None,
        "observations": len(rows),
    }


def oil_market_payload(sp500_hist=None, years=10, display_start="2016-01-01"):
    wti = brent = None
    wti_source = brent_source = "none"
    try:
        fred_url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILWTICO,DCOILBRENTEU"
        fred = pd.read_csv(fred_url)
        fred["Date"] = pd.to_datetime(fred["observation_date"]).dt.tz_localize(None)
        fred = fred.replace(".", np.nan)
        fred["DCOILWTICO"] = pd.to_numeric(fred["DCOILWTICO"], errors="coerce")
        fred["DCOILBRENTEU"] = pd.to_numeric(fred["DCOILBRENTEU"], errors="coerce")
        fred = fred.set_index("Date").sort_index()
        wti = fred[["DCOILWTICO"]].rename(columns={"DCOILWTICO": "Close"}).dropna()
        brent = fred[["DCOILBRENTEU"]].rename(columns={"DCOILBRENTEU": "Close"}).dropna()
        wti_source = "fred:DCOILWTICO"
        brent_source = "fred:DCOILBRENTEU"
    except Exception:
        pass
    if wti is None or wti.empty:
        wti, wti_source = EODHD.commodity_history("WTI", years=years, interval="daily", start_date=datetime.date(2016, 1, 1))
    if brent is None or brent.empty:
        brent, brent_source = EODHD.commodity_history("BRENT", years=years, interval="daily", start_date=datetime.date(2016, 1, 1))
    if wti is None or wti.empty:
        fallback = yf_df("CL=F", period="10y")
        if fallback is not None and not fallback.empty:
            wti = fallback[["Close"]].copy()
            wti_source = "yfinance:CL=F"
    if brent is None or brent.empty:
        fallback = yf_df("BZ=F", period="10y")
        if fallback is not None and not fallback.empty:
            brent = fallback[["Close"]].copy()
            brent_source = "yfinance:BZ=F"

    cl_curve_rows, cl_curve_status = cl1_cl2_curve_payload(sp500_hist=sp500_hist)
    rows = []
    if wti is not None and not wti.empty:
        w = wti["Close"].astype(float).dropna().sort_index()
        s = None
        if sp500_hist is not None and not sp500_hist.empty and "Close" in sp500_hist.columns:
            s = sp500_hist["Close"].astype(float).dropna().sort_index()
        merged = pd.DataFrame({"wti": w})
        if brent is not None and not brent.empty:
            merged["brent"] = brent["Close"].astype(float).dropna().sort_index()
        if s is not None and not s.empty:
            merged["sp500"] = s
        merged = merged.ffill().dropna(subset=["wti"])
        merged.index = pd.to_datetime(merged.index)
        if getattr(merged.index, "tz", None) is not None:
            merged.index = merged.index.tz_localize(None)
        merged = merged[merged.index >= pd.Timestamp(display_start)]
        for idx, r in merged.iterrows():
            item = {
                "date": str(pd.Timestamp(idx).date()),
                "wti": round(float(r["wti"]), 4),
                "source": wti_source,
            }
            if pd.notna(r.get("brent")):
                item["brent"] = round(float(r["brent"]), 4)
                item["wti_brent_spread"] = round(float(r["wti"] - r["brent"]), 4)
            if pd.notna(r.get("sp500")):
                item["sp500"] = round(float(r["sp500"]), 4)
            rows.append(item)

    if cl_curve_rows:
        return cl_curve_rows, cl_curve_status

    latest = rows[-1] if rows else {}
    return rows, {
        "source": wti_source,
        "brent_source": brent_source,
        "current_wti": latest.get("wti"),
        "current_brent": latest.get("brent"),
        "current_spread": latest.get("wti_brent_spread"),
        "current_date": latest.get("date"),
        "spread_label": "WTI - Brent",
    }


def gold_silver_ratio_payload(display_start="2000-01-01", rolling_window=156):
    gold = yf_df("GC=F", period="max", interval="1d")
    silver = yf_df("SI=F", period="max", interval="1d")
    source = "yfinance:GC=F/SI=F"
    if gold is None or gold.empty or silver is None or silver.empty:
        return [], {"source": source, "status": "unavailable"}

    gold = gold.copy()
    silver = silver.copy()
    gold.index = pd.to_datetime(gold.index).tz_localize(None)
    silver.index = pd.to_datetime(silver.index).tz_localize(None)
    merged = pd.DataFrame({
        "gold": gold["Close"].astype(float).dropna().sort_index(),
        "silver": silver["Close"].astype(float).dropna().sort_index(),
    }).ffill().dropna()
    merged = merged[merged["silver"] > 0]
    if merged.empty:
        return [], {"source": source, "status": "unavailable"}

    weekly = date_partial_week(merged.resample("W-FRI").last().dropna(), merged.index[-1])
    weekly["ratio"] = weekly["gold"] / weekly["silver"]
    weekly = weekly[weekly.index >= pd.Timestamp(display_start)]
    static_mean = float(weekly["ratio"].mean()) if not weekly.empty else None
    static_sigma = float(weekly["ratio"].std(ddof=1)) if len(weekly) > 1 else None
    weekly["rolling_mean"] = weekly["ratio"].rolling(rolling_window, min_periods=max(26, rolling_window // 3)).mean()
    weekly["rolling_sigma"] = weekly["ratio"].rolling(rolling_window, min_periods=max(26, rolling_window // 3)).std(ddof=1)

    def sigma_pack(ratio, mean, sigma):
        if mean is None or sigma is None or not sigma or pd.isna(mean) or pd.isna(sigma):
            return {"mean": None, "sigma": None, "z": None, "signal": None, "status": "unavailable"}
        z = (ratio - mean) / sigma
        if z >= 2:
            status, signal = "plus2_extreme", "plus2"
        elif z >= 1:
            status, signal = "plus1_high", None
        elif z <= -2:
            status, signal = "minus2_extreme", "minus2"
        elif z <= -1:
            status, signal = "minus1_low", None
        else:
            status, signal = "mean_zone", None
        return {"mean": float(mean), "sigma": float(sigma), "z": float(z), "signal": signal, "status": status}

    rows = []
    for idx, row in weekly.iterrows():
        ratio = float(row["ratio"])
        rolling = sigma_pack(ratio, row.get("rolling_mean"), row.get("rolling_sigma"))
        static = sigma_pack(ratio, static_mean, static_sigma)
        item = {
            "date": str(pd.Timestamp(idx).date()),
            "ratio": round(ratio, 4),
            "gold": round(float(row["gold"]), 4),
            "silver": round(float(row["silver"]), 4),
            "rolling_mean": round(rolling["mean"], 4) if rolling["mean"] is not None else None,
            "rolling_sigma": round(rolling["sigma"], 4) if rolling["sigma"] is not None else None,
            "rolling_z": round(rolling["z"], 4) if rolling["z"] is not None else None,
            "rolling_signal": rolling["signal"],
            "static_z": round(static["z"], 4) if static["z"] is not None else None,
            "static_signal": static["signal"],
        }
        rows.append(item)

    latest = rows[-1] if rows else {}
    rolling_latest = sigma_pack(
        latest.get("ratio"),
        latest.get("rolling_mean"),
        latest.get("rolling_sigma"),
    ) if latest else {"status": "unavailable", "z": None}
    static_latest = sigma_pack(latest.get("ratio"), static_mean, static_sigma) if latest else {"status": "unavailable", "z": None}
    return rows, {
        "source": source,
        "status": rolling_latest["status"],
        "current_ratio": latest.get("ratio"),
        "current_date": latest.get("date"),
        "rolling_window": rolling_window,
        "rolling_mean": latest.get("rolling_mean"),
        "rolling_sigma": latest.get("rolling_sigma"),
        "rolling_z_score": round(rolling_latest["z"], 4) if rolling_latest["z"] is not None else None,
        "rolling_status": rolling_latest["status"],
        "static_mean": round(static_mean, 4) if static_mean is not None else None,
        "static_sigma": round(static_sigma, 4) if static_sigma is not None else None,
        "static_z_score": round(static_latest["z"], 4) if static_latest["z"] is not None else None,
        "static_status": static_latest["status"],
    }


FORWARD_PE_SEED_TEXT = """
Apr 2026 21.54
Mar 2026 20.85
Feb 2026 21.97
Jan 2026 22.17
Dec 2025 22.70
Nov 2025 22.72
Oct 2025 22.69
Sep 2025 22.89
Aug 2025 22.11
Jul 2025 21.70
Jun 2025 22.15
May 2025 21.11
Apr 2025 19.88
Mar 2025 20.95
Feb 2025 22.23
Jan 2025 22.55
Dec 2024 22.88
Nov 2024 23.47
Oct 2024 22.19
Sep 2024 23.61
Aug 2024 23.14
Jul 2024 22.62
Jun 2024 22.91
May 2024 22.14
Apr 2024 21.12
Mar 2024 22.31
Feb 2024 21.64
Jan 2024 20.58
Dec 2023 20.91
Nov 2023 20.03
Oct 2023 18.39
Sep 2023 19.39
Aug 2023 20.38
Jul 2023 20.75
Jun 2023 20.45
May 2023 19.21
Apr 2023 19.16
Mar 2023 19.07
Feb 2023 18.43
Jan 2023 18.92
Dec 2022 18.12
Nov 2022 19.25
Oct 2022 18.27
Sep 2022 17.08
Aug 2022 18.83
Jul 2022 19.67
Jun 2022 18.74
May 2022 20.46
Apr 2022 20.46
Mar 2022 22.80
Feb 2022 22.01
Jan 2022 22.72
Dec 2021 23.23
Nov 2021 22.26
Oct 2021 22.45
Sep 2021 20.83
Aug 2021 21.87
Jul 2021 21.25
Jun 2021 20.26
May 2021 19.82
Apr 2021 19.72
Mar 2021 18.91
Feb 2021 18.14
Jan 2021 17.68
Dec 2020 19.63
Nov 2020 18.92
Oct 2020 17.09
Sep 2020 18.99
Aug 2020 19.76
Jul 2020 18.47
Jun 2020 20.44
May 2020 20.08
Apr 2020 19.21
Mar 2020 20.93
Feb 2020 23.92
Jan 2020 26.12
Dec 2019 25.95
Nov 2019 25.23
Oct 2019 24.40
Sep 2019 23.55
Aug 2019 23.15
Jul 2019 23.58
Jun 2019 21.03
May 2019 19.67
Apr 2019 21.06
Mar 2019 17.88
Feb 2019 17.56
Jan 2019 17.06
Dec 2018 16.24
Nov 2018 17.88
Oct 2018 17.57
Sep 2018 18.69
Aug 2018 18.61
Jul 2018 18.06
Jun 2018 17.60
May 2018 17.52
Apr 2018 17.15
Mar 2018 17.26
Feb 2018 17.74
Jan 2018 18.46
Dec 2017 17.61
Nov 2017 17.44
Oct 2017 16.97
Sep 2017 17.79
Aug 2017 17.45
Jul 2017 17.44
Jun 2017 18.16
May 2017 18.08
Apr 2017 17.87
Mar 2017 18.81
Feb 2017 18.81
Jan 2017 18.14
Dec 2016 18.71
Nov 2016 18.38
Oct 2016 17.77
Sep 2016 18.54
Aug 2016 18.56
Jul 2016 18.58
Jun 2016 18.72
May 2016 18.70
Apr 2016 18.42
Mar 2016 19.21
Feb 2016 18.02
Jan 2016 18.10
Dec 2015 19.97
Nov 2015 20.33
Oct 2015 20.32
Sep 2015 19.38
Aug 2015 19.91
Jul 2015 21.24
Jun 2015 20.73
May 2015 21.18
Apr 2015 20.96
Mar 2015 20.40
Feb 2015 20.76
Jan 2015 19.68
Dec 2014 19.59
Nov 2014 19.68
Oct 2014 19.20
Sep 2014 18.05
Aug 2014 18.33
Jul 2014 17.67
Jun 2014 17.42
May 2014 17.10
Apr 2014 16.74
Mar 2014 16.42
Feb 2014 16.31
Jan 2014 15.63
Dec 2013 16.00
Nov 2013 15.63
Oct 2013 15.20
Sep 2013 14.90
Aug 2013 14.47
Jul 2013 14.94
Jun 2013 14.62
May 2013 14.85
Apr 2013 14.54
Mar 2013 14.49
Feb 2013 13.99
Jan 2013 13.84
Dec 2012 13.83
Nov 2012 13.73
Oct 2012 13.69
Sep 2012 14.38
Aug 2012 14.04
Jul 2012 13.77
Jun 2012 13.73
May 2012 13.20
Apr 2012 14.09
Mar 2012 14.42
Feb 2012 13.98
Jan 2012 13.43
Dec 2011 12.80
Nov 2011 12.69
Oct 2011 12.75
Sep 2011 11.36
Aug 2011 12.24
Jul 2011 12.98
Jun 2011 13.34
May 2011 13.59
Apr 2011 13.77
Mar 2011 13.62
Feb 2011 13.64
Jan 2011 13.22
Dec 2010 13.17
Nov 2010 12.36
Oct 2010 12.39
Sep 2010 12.44
Aug 2010 11.44
Jul 2010 12.01
Jun 2010 11.75
May 2010 12.42
Apr 2010 13.53
Mar 2010 13.83
Feb 2010 13.07
Jan 2010 12.70
Dec 2009 13.99
Nov 2009 13.74
Oct 2009 13.00
Sep 2009 14.31
Aug 2009 13.81
Jul 2009 13.37
Jun 2009 13.78
May 2009 13.77
Apr 2009 12.95
Feb 2009 14.66
Dec 2008 22.21
Oct 2008 23.89
Aug 2008 32.03
Jun 2008 30.56
Apr 2008 32.47
Feb 2008 26.88
Jan 2008 29.23
"""


def parse_forward_pe_rows(text):
    month_map = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}
    rows = {}
    for mon, year, val in re.findall(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{4})\s+(-?\d+(?:\.\d+)?)\b", text or ""):
        date = datetime.date(int(year), month_map[mon], 1)
        pe = float(val)
        if 0 < pe < 80:
            rows[str(date)] = {"date": str(date), "pe": round(pe, 2)}
    return [rows[k] for k in sorted(rows)]


def fetch_trendonify_forward_pe():
    url = "https://trendonify.com/united-states/stock-market/forward-pe-ratio"
    try:
        r = requests.get(url, timeout=25, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code >= 400 or "Just a moment" in r.text:
            return []
        return parse_forward_pe_rows(r.text)
    except Exception:
        return []


def fetch_stockmarket_forward_pe_current():
    try:
        r = requests.get("https://www.stockmarketperatio.com/", timeout=25, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code >= 400:
            return None
        m_val = re.search(r'id=["\']forwardPE["\'][^>]*>\s*([0-9.]+)\s*<', r.text)
        m_date = re.search(r'Data as of\s+(\d{4}-\d{2}-\d{2})', r.text)
        if not (m_val and m_date):
            return None
        dt = pd.Timestamp(m_date.group(1)).date().replace(day=1)
        val = float(m_val.group(1))
        if 0 < val < 80:
            return {"date": str(dt), "pe": round(val, 2), "source": "stockmarketperatio"}
    except Exception:
        return None
    return None


def parse_multpl_monthly_rows(text, value_key, min_value=0, max_value=50000):
    month_map = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}
    plain = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    rows = {}
    for mon, day, year, val in re.findall(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2}),\s+(\d{4})\s+[\s†]*([0-9][0-9,]*(?:\.\d+)?)\b", plain):
        date = datetime.date(int(year), month_map[mon], 1)
        value = float(val.replace(",", ""))
        if min_value < value < max_value and str(date) not in rows:
            rows[str(date)] = {"date": str(date), value_key: round(value, 2)}
    return [rows[k] for k in sorted(rows)]


def cached_market_rows(key):
    """Keep the last verified series when a third-party source is unavailable."""
    try:
        previous = json.loads(Path("data.json").read_text(encoding="utf-8"))
        rows = (previous.get("market") or {}).get(key)
        if isinstance(rows, list) and rows:
            print(f"  {key}: source unavailable; keeping {len(rows)} cached observations through {rows[-1].get('date')}")
            return rows
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return []


def fetch_multpl_pe_ratio_history():
    url = "https://www.multpl.com/s-p-500-pe-ratio/table/by-month"
    try:
        r = requests.get(url, timeout=25, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code >= 400:
            return cached_market_rows("pe_ratio_history")
        rows = parse_multpl_monthly_rows(r.text, "pe", min_value=0, max_value=50)
        rows = [r for r in rows if r["date"] >= "1980-01-01"]
        return rows or cached_market_rows("pe_ratio_history")
    except Exception:
        return cached_market_rows("pe_ratio_history")


def fetch_multpl_sp500_monthly_prices():
    url = "https://www.multpl.com/s-p-500-historical-prices/table/by-month"
    try:
        r = requests.get(url, timeout=25, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code >= 400:
            return cached_market_rows("sp500_monthly_price_history")
        rows = parse_multpl_monthly_rows(r.text, "close", min_value=0, max_value=50000)
        rows = [r for r in rows if r["date"] >= "1980-01-01"]
        return rows or cached_market_rows("sp500_monthly_price_history")
    except Exception:
        return cached_market_rows("sp500_monthly_price_history")


def pe_status_payload(rows, source):
    if not rows:
        return {"source": source, "status": "unavailable"}

    dates = pd.to_datetime([r["date"] for r in rows])
    vals = np.array([float(r["pe"]) for r in rows], dtype=float)
    latest = rows[-1]
    latest_dt = pd.Timestamp(latest["date"])

    def period_stats(years):
        start = latest_dt - pd.DateOffset(years=years)
        sample = vals[dates >= start]
        if len(sample) == 0:
            return {"avg": None, "median": None, "min": None, "max": None, "obs": 0}
        rank = float((sample <= float(latest["pe"])).sum() / len(sample) * 100)
        return {
            "avg": round(float(np.mean(sample)), 2),
            "median": round(float(np.median(sample)), 2),
            "min": round(float(np.min(sample)), 2),
            "max": round(float(np.max(sample)), 2),
            "percentile": round(rank, 1),
            "obs": int(len(sample)),
        }

    avg20 = period_stats(20)
    pe = float(latest["pe"])
    ref = avg20.get("median") or avg20.get("avg") or float(np.median(vals))
    status = "expensive" if pe >= ref * 1.25 else "above_average" if pe >= ref * 1.08 else "cheap" if pe <= ref * 0.82 else "fair_value"
    return {
        "source": source,
        "status": status,
        "current_pe": round(pe, 2),
        "current_date": latest["date"],
        "start_date": rows[0]["date"],
        "observations": len(rows),
        "avg_5y": period_stats(5),
        "avg_10y": period_stats(10),
        "avg_20y": avg20,
        "avg_all": round(float(np.mean(vals)), 2),
        "median_all": round(float(np.median(vals)), 2),
    }


def pe_ratio_payload():
    rows = fetch_multpl_pe_ratio_history()
    source = "Multpl monthly S&P 500 trailing P/E"
    if rows and rows[-1]["date"] < datetime.date.today().replace(day=1).isoformat():
        source += f" (last available: {rows[-1]['date']})"
    return rows, pe_status_payload(rows, source)


def forward_pe_payload():
    rows = fetch_trendonify_forward_pe()
    source = "Trendonify"
    if len(rows) < 100:
        rows = parse_forward_pe_rows(FORWARD_PE_SEED_TEXT)
        source = "Trendonify seed + StockMarketPERatio current fallback"

    current = fetch_stockmarket_forward_pe_current()
    if current:
        by_date = {r["date"]: dict(r) for r in rows}
        latest_seed_date = max(by_date) if by_date else ""
        # Keep the Trendonify seed for overlapping months; use the free current feed only to extend.
        if current["date"] > latest_seed_date:
            by_date[current["date"]] = current
            rows = [by_date[k] for k in sorted(by_date)]

    if not rows:
        return [], {"source": source, "status": "unavailable"}

    return rows, pe_status_payload(rows, source)


def cl_contract_symbol(year, month):
    codes = {1: "F", 2: "G", 3: "H", 4: "J", 5: "K", 6: "M", 7: "N", 8: "Q", 9: "U", 10: "V", 11: "X", 12: "Z"}
    return f"CL{codes[month]}{str(year)[-2:]}.NYM"


def add_months_date(date_obj, months):
    y = date_obj.year + (date_obj.month - 1 + months) // 12
    m = (date_obj.month - 1 + months) % 12 + 1
    return datetime.date(y, m, 1)


def cl1_cl2_curve_payload(sp500_hist=None):
    today = datetime.date.today()
    candidates = []
    for offset in range(0, 10):
        d = add_months_date(today, offset)
        candidates.append(cl_contract_symbol(d.year, d.month))

    usable = []
    for sym in candidates:
        try:
            hist = yf_df(sym, period="18mo", interval="1d")
            if hist is None or hist.empty or "Close" not in hist.columns or len(hist) < 120:
                continue
            last_date = pd.Timestamp(hist.index[-1]).date()
            if (today - last_date).days > 14:
                continue
            usable.append((sym, hist[["Close"]].copy()))
            if len(usable) >= 2:
                break
        except Exception:
            continue

    if len(usable) < 2:
        return [], {}

    (cl1_sym, cl1), (cl2_sym, cl2) = usable[0], usable[1]
    cl1.index = pd.to_datetime(cl1.index).tz_localize(None).normalize()
    cl2.index = pd.to_datetime(cl2.index).tz_localize(None).normalize()
    merged = pd.DataFrame({
        "cl1": cl1["Close"].astype(float).dropna().sort_index(),
        "cl2": cl2["Close"].astype(float).dropna().sort_index(),
    })
    if sp500_hist is not None and not sp500_hist.empty and "Close" in sp500_hist.columns:
        merged["sp500"] = sp500_hist["Close"].astype(float).dropna().sort_index()
    merged = merged.ffill().dropna(subset=["cl1", "cl2"])
    start = pd.Timestamp(today - datetime.timedelta(days=370))
    merged = merged[merged.index >= start]
    # Use CL2 - CL1 so negative values mean backwardation/front-month premium.
    merged["cl1_cl2_spread"] = merged["cl2"] - merged["cl1"]

    rows = []
    for idx, r in merged.iterrows():
        item = {
            "date": str(pd.Timestamp(idx).date()),
            "cl1": round(float(r["cl1"]), 4),
            "cl2": round(float(r["cl2"]), 4),
            "cl1_cl2_spread": round(float(r["cl1_cl2_spread"]), 4),
            "cl1_symbol": cl1_sym,
            "cl2_symbol": cl2_sym,
            "source": f"yfinance:{cl1_sym}/{cl2_sym}",
        }
        if pd.notna(r.get("sp500")):
            item["sp500"] = round(float(r["sp500"]), 4)
        rows.append(item)

    latest = rows[-1] if rows else {}
    return rows, {
        "source": f"yfinance:{cl1_sym}/{cl2_sym}",
        "current_cl1": latest.get("cl1"),
        "current_cl2": latest.get("cl2"),
        "current_spread": latest.get("cl1_cl2_spread"),
        "current_date": latest.get("date"),
        "spread_label": "CL2 - CL1",
        "cl1_symbol": cl1_sym,
        "cl2_symbol": cl2_sym,
    }


def dividend_adjusted_history(symbol, years=25, period="max", limit=260):
    hist, source = history_df(symbol, years=years, period=period)
    if hist is None or hist.empty or "Close" not in hist.columns:
        return []
    hist = hist.sort_index().dropna(subset=["Close"])
    if len(hist) < 2:
        return []

    start_date = pd.Timestamp(hist.index[0]).date()
    end_date = pd.Timestamp(hist.index[-1]).date()
    div_by_date = {}

    pt = polygon_stock_symbol(symbol)
    if pt and POLYGON.enabled:
        for row in POLYGON.dividends(pt, start_date, end_date):
            ex_date = row.get("ex_dividend_date")
            cash = row.get("cash_amount")
            if not ex_date or cash is None:
                continue
            key = str(ex_date)[:10]
            div_by_date[key] = div_by_date.get(key, 0.0) + float(cash)

    if not div_by_date:
        try:
            divs = yf.Ticker(symbol).dividends
            for idx, val in divs.items():
                d = pd.Timestamp(idx).tz_localize(None).date()
                if start_date <= d <= end_date:
                    key = str(d)
                    div_by_date[key] = div_by_date.get(key, 0.0) + float(val)
            if div_by_date:
                source = f"{source}+yfinance_dividends"
        except Exception:
            pass
    elif source == "polygon":
        source = "polygon_total_return"

    closes = hist["Close"].astype(float)
    wealth = []
    prev_close = float(closes.iloc[0])
    tr_value = prev_close
    for i, (idx, close) in enumerate(closes.items()):
        close = float(close)
        if i == 0:
            wealth.append(tr_value)
            prev_close = close
            continue
        div = div_by_date.get(str(pd.Timestamp(idx).date()), 0.0)
        if prev_close > 0:
            tr_value *= (close + div) / prev_close
        else:
            tr_value = close
        wealth.append(tr_value)
        prev_close = close

    out = hist.copy()
    out["Close"] = wealth
    rows = []
    for idx, row in out.tail(limit).iterrows():
        close = row.get("Close")
        if pd.isna(close):
            continue
        rows.append({
            "date": str(pd.Timestamp(idx).date()),
            "close": round(float(close), 4),
            "source": source,
            "dividend_adjusted": bool(div_by_date),
        })
    return rows


def high_yield_nhnl_history(limit=260):
    series = []
    for symbol in HY_BREADTH_SYMBOLS:
        hist, _source = history_df(symbol, years=2, period="2y")
        if hist is None or hist.empty or "Close" not in hist.columns or len(hist) < 120:
            continue
        close = hist["Close"].astype(float).dropna()
        if len(close) < 120:
            continue
        close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
        close = close[~close.index.duplicated(keep="last")].sort_index()
        roll_hi = close.rolling(252, min_periods=80).max()
        roll_lo = close.rolling(252, min_periods=80).min()
        df = pd.DataFrame({
            f"{symbol}_nh": close >= roll_hi * 0.995,
            f"{symbol}_nl": close <= roll_lo * 1.005,
            f"{symbol}_ok": roll_hi.notna() & roll_lo.notna(),
        }, index=close.index)
        series.append(df)

    if not series:
        return [], {"raw": None, "scaled": None, "new_highs": 0, "new_lows": 0, "universe": 0}

    merged = pd.concat(series, axis=1, join="outer", sort=False).sort_index().ffill()
    rows = []
    def is_true_value(value):
        return pd.notna(value) and bool(value) is True

    for idx, row in merged.iterrows():
        ok_cols = [c for c in merged.columns if c.endswith("_ok")]
        ok = [c[:-3] for c in ok_cols if is_true_value(row.get(c, False))]
        if not ok:
            continue
        nh = sum(1 for base in ok if is_true_value(row.get(base + "_nh", False)))
        nl = sum(1 for base in ok if is_true_value(row.get(base + "_nl", False)))
        raw = nh - nl
        universe = len(ok)
        scaled = round(raw / universe * 500, 1) if universe else 0
        rows.append({
            "date": str(pd.Timestamp(idx).date()),
            "raw": int(raw),
            "scaled": scaled,
            "new_highs": int(nh),
            "new_lows": int(nl),
            "universe": int(universe),
        })

    rows = rows[-limit:]
    current = rows[-1] if rows else {"raw": None, "scaled": None, "new_highs": 0, "new_lows": 0, "universe": 0}
    return rows, current


def rsp_spy_breadth_payload(display_start="2004-01-01"):
    def close_series(symbol):
        hist = yf_history(yf.Ticker(symbol), "max", "1d")
        source = f"yfinance:{symbol}"
        if hist is None or hist.empty or "Close" not in hist.columns:
            hist, source = history_df(symbol, years=25, period="max")
        if hist is None or hist.empty or "Close" not in hist.columns:
            return pd.Series(dtype=float), source
        close = hist["Close"].astype(float).dropna()
        close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
        close = close[~close.index.duplicated(keep="last")].sort_index()
        return close, source

    rsp, rsp_source = close_series("RSP")
    spy, spy_source = close_series("SPY")
    if rsp.empty or spy.empty:
        return [], [], {"status": "unavailable", "source": f"{rsp_source}/{spy_source}"}

    df = pd.DataFrame({"rsp": rsp, "spy": spy}).dropna()
    df = df[df.index >= pd.Timestamp(display_start)]
    if len(df) < 260:
        return [], [], {"status": "unavailable", "source": f"{rsp_source}/{spy_source}"}

    raw_ratio = df["rsp"] / df["spy"]
    ratio = raw_ratio / raw_ratio.iloc[0] * 100.0
    ma50 = ratio.rolling(50, min_periods=30).mean()
    ma200 = ratio.rolling(200, min_periods=120).mean()
    chg63 = ratio.pct_change(63) * 100.0
    mean252 = ratio.rolling(252, min_periods=126).mean()
    std252 = ratio.rolling(252, min_periods=126).std(ddof=1)
    z252 = (ratio - mean252) / std252.replace(0, np.nan)

    rows = []
    states = []
    for idx in df.index:
        r = ratio.loc[idx]
        m50 = ma50.loc[idx]
        m200 = ma200.loc[idx]
        c63 = chg63.loc[idx]
        z = z252.loc[idx]
        score = 50
        if pd.notna(m50):
            score += 20 if r >= m50 else -20
        if pd.notna(m200):
            score += 25 if r >= m200 else -25
        if pd.notna(c63):
            score += 15 if c63 >= 0 else -15
        score = int(max(0, min(100, score)))
        state = "bull" if score >= 70 else "bear" if score <= 30 else "neutral"
        states.append(state)
        rows.append({
            "date": str(pd.Timestamp(idx).date()),
            "rsp": round(float(df.loc[idx, "rsp"]), 4),
            "spy": round(float(df.loc[idx, "spy"]), 4),
            "ratio": round(float(r), 4),
            "ma50": None if pd.isna(m50) else round(float(m50), 4),
            "ma200": None if pd.isna(m200) else round(float(m200), 4),
            "chg_63d": None if pd.isna(c63) else round(float(c63), 2),
            "z_252d": None if pd.isna(z) else round(float(z), 2),
            "score": score,
            "state": state,
        })

    signals = []
    active_state = "neutral"
    candidate_state = None
    candidate_streak = 0
    last_signal_i = -10_000
    for i, row in enumerate(rows):
        strict_state = "neutral"
        score = row.get("score")
        chg = row.get("chg_63d")
        z = row.get("z_252d")
        if score is not None and chg is not None and z is not None:
            if score >= 85 and chg >= 1.0 and z >= 0.5:
                strict_state = "bull"
            elif score <= 15 and chg <= -1.0 and z <= -0.5:
                strict_state = "bear"
        if strict_state != candidate_state:
            candidate_state = strict_state
            candidate_streak = 1
        else:
            candidate_streak += 1
        if strict_state != "neutral" and strict_state != active_state and candidate_streak >= 10 and i - last_signal_i >= 252:
            signals.append({
                "date": row["date"],
                "confirm_date": row["date"],
                "type": strict_state,
                "score": row["score"],
                "ratio": row["ratio"],
                "chg_63d": row["chg_63d"],
                "z_252d": row["z_252d"],
            })
            last_signal_i = i
            active_state = strict_state

    latest = rows[-1] if rows else {}
    return rows, signals, {
        "status": latest.get("state", "unavailable"),
        "source": f"{rsp_source}/{spy_source}",
        "current_ratio": latest.get("ratio"),
        "current_score": latest.get("score"),
        "current_chg_63d": latest.get("chg_63d"),
        "current_z_252d": latest.get("z_252d"),
        "current_date": latest.get("date"),
        "last_signal": signals[-1] if signals else None,
        "signal_method": "strict regime starts: score extreme, 3M relative move and 252D z-score aligned for 10 trading days, 252-day cooldown",
    }


def washed_out_rsi(series, n=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def washed_out_zscore(series, window=252):
    roll = series.rolling(window, min_periods=max(30, window // 2))
    return (series - roll.mean()) / roll.std().replace(0, np.nan)


def washed_out_pct_rank_low(series, window=756):
    def rank_last(x):
        if len(x) < 50 or pd.isna(x[-1]):
            return np.nan
        return stats.percentileofscore(x, x[-1], kind="rank") / 100.0
    return series.rolling(window, min_periods=126).apply(rank_last, raw=True)


def washed_out_pct_rank_high(series, window=756):
    low = washed_out_pct_rank_low(series, window)
    return 1 - low


def washed_out_non_overlapping_rows(df, mask, cooldown=63):
    rows = []
    last_i = -10_000
    work = df.copy().reset_index(names="date")
    mask_values = mask.reindex(df.index).fillna(False).to_numpy()
    fwd_cols = [f"fwd_{days}d" for days in WASHED_OUT_HORIZONS.values()]
    for i, ok in enumerate(mask_values):
        if i - last_i < cooldown:
            continue
        if ok:
            row = work.iloc[i]
            if all(pd.notna(row.get(col)) for col in fwd_cols):
                rows.append(row)
                last_i = i
    return pd.DataFrame(rows)


def washed_out_horizon_stats(rows, base):
    out = {}
    for label, days in WASHED_OUT_HORIZONS.items():
        col = f"fwd_{days}d"
        sample = rows[col].dropna() * 100 if rows is not None and not rows.empty and col in rows else pd.Series(dtype=float)
        baseline = base[col].dropna() * 100 if base is not None and not base.empty and col in base else pd.Series(dtype=float)
        pval = np.nan
        if len(sample) >= 2 and len(baseline):
            pval = stats.ttest_1samp(sample, baseline.mean(), nan_policy="omit").pvalue
        out[label] = {
            "n": int(len(sample)),
            "avg": None if not len(sample) else round(float(sample.mean()), 2),
            "median": None if not len(sample) else round(float(sample.median()), 2),
            "win_rate": None if not len(sample) else round(float((sample > 0).mean() * 100), 1),
            "baseline_avg": None if not len(baseline) else round(float(baseline.mean()), 2),
            "baseline_win_rate": None if not len(baseline) else round(float((baseline > 0).mean() * 100), 1),
            "p_value_vs_baseline_mean": None if pd.isna(pval) else round(float(pval), 4),
        }
    return out


WASHED_OUT_FEATURES = [
    "washed_out_score", "rsi14", "rsi5",
    "breadth20", "breadth50", "breadth200",
    "vix", "vix_z252", "vix_5d_chg", "vix_vix3m_ratio", "vix_spy_rv20_ratio",
    "dist_ma20", "dist_ma50", "dist_ma200",
    "below_ma20", "below_ma50", "below_ma200",
    "dd_3m", "dd_12m", "hyg_spy_ret20", "hyg_spy_z252",
    "ret_21d", "ret_63d",
]


def washed_out_walk_forward_ml(df, target_col):
    cols = [c for c in WASHED_OUT_FEATURES if c in df.columns]
    work = df[cols + [target_col]].dropna(subset=[target_col]).copy()
    work["target"] = (work[target_col] > 0).astype(int)
    work = work.loc[work.index >= "1997-01-01"]
    min_train = 1000
    if len(work) < min_train + 200 or work["target"].nunique() < 2:
        return None, pd.Series(index=df.index, dtype=float)

    probs = pd.Series(index=work.index, dtype=float)
    for i in range(min_train, len(work), 21):
        train = work.iloc[:i]
        test = work.iloc[i:i + 21]
        if train["target"].nunique() < 2 or test.empty:
            continue
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ])
        model.fit(train[cols], train["target"])
        probs.loc[test.index] = model.predict_proba(test[cols])[:, 1]

    valid_idx = probs.dropna().index
    valid = work.loc[valid_idx] if len(valid_idx) else pd.DataFrame()
    prob_valid = probs.dropna()
    metrics = None
    if not prob_valid.empty and valid["target"].nunique() >= 2:
        metrics = {
            "auc": round(float(roc_auc_score(valid["target"], prob_valid)), 3),
            "brier": round(float(brier_score_loss(valid["target"], prob_valid)), 3),
            "accuracy_50": round(float(accuracy_score(valid["target"], prob_valid >= 0.5)), 3),
            "observations": int(len(prob_valid)),
            "positive_rate": round(float(valid["target"].mean() * 100), 1),
        }

    final_model = RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=20,
        max_features="sqrt",
        random_state=42,
        class_weight="balanced_subsample",
    )
    pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", final_model)])
    train_all = work.dropna(subset=["target"])
    pipe.fit(train_all[cols], train_all["target"])
    latest_prob = pd.Series(pipe.predict_proba(df[cols])[:, 1], index=df.index)
    if metrics is not None:
        metrics["latest_probability"] = round(float(latest_prob.dropna().iloc[-1] * 100), 1)
        importances = pipe.named_steps["clf"].feature_importances_
        metrics["top_features"] = [
            {"feature": cols[i], "importance": round(float(importances[i]), 4)}
            for i in np.argsort(importances)[::-1][:8]
        ]
    return metrics, latest_prob


def washed_out_threshold_table(df):
    rows = []
    fwd_cols = [f"fwd_{days}d" for days in WASHED_OUT_HORIZONS.values()]
    base = df.dropna(subset=fwd_cols)
    for threshold in [60, 65, 70, 75, 80, 85, 90]:
        mask = (df["washed_out_score"] >= threshold) & (df["feature_coverage"] >= 60)
        events = washed_out_non_overlapping_rows(df, mask, cooldown=63)
        stat = washed_out_horizon_stats(events, base)
        row = {"threshold": threshold, "events": int(len(events))}
        wins = []
        for label in WASHED_OUT_HORIZONS:
            row[f"avg_{label}"] = stat[label]["avg"]
            row[f"wr_{label}"] = stat[label]["win_rate"]
            if stat[label]["win_rate"] is not None:
                wins.append(stat[label]["win_rate"])
        row["min_wr"] = None if not wins else round(float(min(wins)), 1)
        rows.append(row)
    return rows


def washed_out_choose_model_signal(df):
    prob_cols = [f"ml_prob_{label.lower()}_positive" for label in WASHED_OUT_HORIZONS]
    if any(col not in df.columns for col in prob_cols):
        return {"status": "unavailable", "threshold": None, "events": pd.DataFrame(), "stats": {}, "candidates": []}
    fwd_cols = [f"fwd_{days}d" for days in WASHED_OUT_HORIZONS.values()]
    base = df.dropna(subset=fwd_cols)
    best = None
    candidates = []
    for threshold in range(50, 91):
        mask = (df[prob_cols] >= threshold).all(axis=1)
        events = washed_out_non_overlapping_rows(df, mask, cooldown=63)
        if events.empty:
            continue
        stat = washed_out_horizon_stats(events, base)
        wins = [stat[label]["win_rate"] for label in WASHED_OUT_HORIZONS if stat[label]["win_rate"] is not None]
        min_wr = None if not wins else round(float(min(wins)), 1)
        candidate = {"threshold": threshold, "events": int(len(events)), "min_wr": min_wr}
        candidates.append(candidate)
        if len(events) >= WASHED_OUT_MODEL_MIN_EVENTS and min_wr is not None and min_wr >= WASHED_OUT_TARGET_WIN_RATE:
            if best is None or threshold > best["threshold"]:
                best = {"threshold": threshold, "events": events, "stats": stat, "min_wr": min_wr}
    if best is not None:
        return {
            "status": "target_met",
            "threshold": best["threshold"],
            "events": best["events"],
            "stats": best["stats"],
            "candidates": candidates,
        }
    if candidates:
        fallback = max(candidates, key=lambda x: (x["min_wr"] or 0, x["events"], x["threshold"]))
        events = washed_out_non_overlapping_rows(df, (df[prob_cols] >= fallback["threshold"]).all(axis=1), cooldown=63)
        return {
            "status": "no_90pct_threshold",
            "threshold": fallback["threshold"],
            "events": events,
            "stats": washed_out_horizon_stats(events, base),
            "candidates": candidates,
        }
    return {"status": "unavailable", "threshold": None, "events": pd.DataFrame(), "stats": {}, "candidates": candidates}


def washed_out_bottom_picker_payload(display_start="2006-01-01"):
    start_date = datetime.date.today() - datetime.timedelta(days=int(35 * 366))
    sources = {}
    frames = {}
    spy_hist, spy_source = EODHD.eod_history(["SPY.US", "GSPC.INDX"], years=35, start_date=start_date)
    sources["spy"] = spy_source
    if spy_hist is None or spy_hist.empty:
        return {
            "status": {"state": "unavailable", "source": sources},
            "history": [],
            "signals": [],
            "score_stats": {},
            "thresholds": [],
            "ml": {},
            "model_signal": {},
        }
    frames["spy"] = spy_hist
    for key, symbols in {
        "vix": ["VIX.INDX"],
        "vix3m": ["VIX3M.INDX"],
        "hyg": ["HYG.US"],
        "breadth20": ["S5TW.INDX"],
        "breadth50": ["S5FI.INDX"],
        "breadth200": ["S5TH.INDX"],
    }.items():
        hist, source = EODHD.eod_history(symbols, years=35, start_date=start_date)
        sources[key] = source
        if hist is not None and not hist.empty:
            frames[key] = hist

    spy = frames["spy"].sort_index()
    data = pd.DataFrame(index=spy.index)
    data["spy_close"] = spy["Close"].astype(float)
    data["spy_open"] = spy.get("Open", spy["Close"]).astype(float)
    data["spy_high"] = spy.get("High", spy["Close"]).astype(float)
    data["spy_low"] = spy.get("Low", spy["Close"]).astype(float)
    for key in ["vix", "vix3m", "hyg", "breadth20", "breadth50", "breadth200"]:
        if key in frames and "Close" in frames[key].columns:
            data[key] = frames[key]["Close"].astype(float).reindex(data.index).ffill()

    close = data["spy_close"]
    data["ret_1d"] = close.pct_change()
    data["ret_21d"] = close.pct_change(21)
    data["ret_63d"] = close.pct_change(63)
    for _, days in WASHED_OUT_HORIZONS.items():
        data[f"fwd_{days}d"] = close.shift(-days) / close - 1
    for n in [20, 50, 200]:
        ma = close.rolling(n, min_periods=max(10, n // 2)).mean()
        data[f"ma{n}"] = ma
        data[f"dist_ma{n}"] = close / ma - 1
        data[f"below_ma{n}"] = (close < ma).astype(float)
    data["rsi14"] = washed_out_rsi(close, 14)
    data["rsi5"] = washed_out_rsi(close, 5)
    data["dd_3m"] = close / close.rolling(63, min_periods=21).max() - 1
    data["dd_12m"] = close / close.rolling(252, min_periods=126).max() - 1
    data["realized_vol20"] = data["ret_1d"].rolling(20, min_periods=15).std() * np.sqrt(252) * 100
    if "vix" in data:
        data["vix_z252"] = washed_out_zscore(data["vix"], 252)
        data["vix_5d_chg"] = data["vix"].pct_change(5)
        data["vix_spy_rv20_ratio"] = data["vix"] / data["realized_vol20"]
    if "vix3m" in data:
        data["vix_vix3m_ratio"] = data["vix"] / data["vix3m"]
    if "hyg" in data:
        data["hyg_spy_ratio"] = data["hyg"] / data["spy_close"]
        data["hyg_spy_ret20"] = data["hyg_spy_ratio"].pct_change(20)
        data["hyg_spy_z252"] = washed_out_zscore(data["hyg_spy_ratio"], 252)

    score_parts = []
    for col in ["rsi14", "rsi5", "breadth20", "breadth50", "breadth200", "dist_ma20", "dist_ma50", "dist_ma200", "dd_3m", "dd_12m", "hyg_spy_ret20", "hyg_spy_z252"]:
        if col in data:
            part = washed_out_pct_rank_high(data[col], 756)
            data[f"wash_{col}"] = part
            score_parts.append(part)
    for col in ["vix", "vix_z252", "vix_5d_chg", "vix_vix3m_ratio", "vix_spy_rv20_ratio"]:
        if col in data:
            part = washed_out_pct_rank_low(data[col], 756)
            data[f"wash_{col}"] = part
            score_parts.append(part)
    if not score_parts:
        return {"status": {"state": "unavailable", "source": sources}, "history": [], "signals": [], "score_stats": {}, "thresholds": [], "ml": {}, "model_signal": {}}

    data["washed_out_score"] = pd.concat(score_parts, axis=1).mean(axis=1) * 100
    data["feature_coverage"] = pd.concat(score_parts, axis=1).notna().mean(axis=1) * 100
    data["score_signal"] = (data["washed_out_score"] >= 80) & (data["feature_coverage"] >= 60)

    ml_models = {}
    for label, days in WASHED_OUT_HORIZONS.items():
        metrics, probs = washed_out_walk_forward_ml(data, f"fwd_{days}d")
        ml_models[label] = metrics or {}
        data[f"ml_prob_{label.lower()}_positive"] = probs * 100

    model_signal = washed_out_choose_model_signal(data)
    model_events = model_signal.get("events", pd.DataFrame())
    fwd_cols = [f"fwd_{days}d" for days in WASHED_OUT_HORIZONS.values()]
    base = data.dropna(subset=fwd_cols)
    score_events = washed_out_non_overlapping_rows(data, data["score_signal"], cooldown=63)
    score_stats = washed_out_horizon_stats(score_events, base)
    thresholds = washed_out_threshold_table(data)

    history = []
    visible = data[data.index >= pd.Timestamp(display_start)].copy()
    for idx, row in visible.iterrows():
        if pd.isna(row.get("spy_close")) or pd.isna(row.get("washed_out_score")):
            continue
        item = {
            "date": str(pd.Timestamp(idx).date()),
            "close": round(float(row["spy_close"]), 4),
            "score": round(float(row["washed_out_score"]), 2),
            "coverage": round(float(row.get("feature_coverage", np.nan)), 1) if pd.notna(row.get("feature_coverage")) else None,
        }
        for col in ["rsi14", "breadth20", "breadth50", "breadth200", "vix", "vix_vix3m_ratio", "hyg_spy_ret20", "dist_ma20", "dist_ma50", "dist_ma200", "dd_3m", "dd_12m"]:
            if col in row and pd.notna(row[col]):
                val = float(row[col])
                if col.startswith(("dist_", "dd_", "hyg_spy")):
                    val *= 100
                item[col] = round(val, 2)
        for label in WASHED_OUT_HORIZONS:
            col = f"ml_prob_{label.lower()}_positive"
            if col in row and pd.notna(row[col]):
                item[col] = round(float(row[col]), 1)
        history.append(item)

    signals = []
    if model_events is not None and not model_events.empty:
        for _, row in model_events.tail(50).iterrows():
            item = {
                "date": str(pd.Timestamp(row["date"]).date()),
                "score": round(float(row.get("washed_out_score", np.nan)), 2) if pd.notna(row.get("washed_out_score")) else None,
            }
            for label, days in WASHED_OUT_HORIZONS.items():
                fwd = row.get(f"fwd_{days}d")
                prob = row.get(f"ml_prob_{label.lower()}_positive")
                item[f"fwd_{label}"] = None if pd.isna(fwd) else round(float(fwd) * 100, 2)
                item[f"ml_{label}"] = None if pd.isna(prob) else round(float(prob), 1)
            signals.append(item)

    latest = data.dropna(subset=["washed_out_score"]).iloc[-1]
    latest_idx = data.dropna(subset=["washed_out_score"]).index[-1]
    prob_cols = [f"ml_prob_{label.lower()}_positive" for label in WASHED_OUT_HORIZONS]
    latest_probs = [latest.get(col) for col in prob_cols if pd.notna(latest.get(col))]
    threshold = model_signal.get("threshold")
    active = bool(threshold is not None and len(latest_probs) == len(prob_cols) and min(latest_probs) >= threshold)
    state = "active" if active else "neutral"

    return {
        "status": {
            "state": state,
            "current_date": str(pd.Timestamp(latest_idx).date()),
            "score": round(float(latest["washed_out_score"]), 1),
            "coverage": round(float(latest.get("feature_coverage", np.nan)), 1) if pd.notna(latest.get("feature_coverage")) else None,
            "min_ml_probability": None if not latest_probs else round(float(min(latest_probs)), 1),
            "model_threshold": threshold,
            "target_win_rate": WASHED_OUT_TARGET_WIN_RATE,
            "model_signal_status": model_signal.get("status"),
            "model_signal_events": int(len(model_events)) if model_events is not None else 0,
            "source": sources,
        },
        "history": history,
        "signals": signals,
        "score_stats": score_stats,
        "thresholds": thresholds,
        "ml": ml_models,
        "model_signal": {
            "status": model_signal.get("status"),
            "threshold": threshold,
            "events": int(len(model_events)) if model_events is not None else 0,
            "stats": model_signal.get("stats", {}),
            "candidates": model_signal.get("candidates", []),
        },
    }


def fetch_market_indicators():
    result = {
        "vix": None, "vix_sma20": None,
        "vix3m": None, "vix9d": None,
        "vix_spread": None, "pc_ratio": None,
        "vix_history": [],
        "vix_sd_history": [],
        "vix_sd_current": {},
        "vix_realized_vol_history": [],
        "vix_realized_vol_current": {},
        "vix_spike_history": [],
        "vix_spike_status": {},
        "spy_history": [],
        "sp500_history": [],
        "sp500_history_20y": [],
        "sp500_history_rsi": [],
        "sp500_ema_weekly_history": [],
        "sp500_rsi_weekly": [],
        "sp500_rsi_signals": [],
        "sp500_rsi_status": {},
        "bt20_history": [],
        "bt20_signals": [],
        "bt20_status": {},
        "bt50_sp500_history": [],
        "bt50_history": [],
        "bt50_signals": [],
        "bt50_status": {},
        "zweig_breadth_thrust_history": [],
        "zweig_breadth_thrust_signals": [],
        "zweig_breadth_thrust_status": {},
        "ma_breadth_compression": [],
        "ma_breadth_compression_status": {},
        "binary_accumulation_history": [],
        "binary_accumulation_signals": [],
        "binary_accumulation_status": {},
        "btc_binary_xl_history": [],
        "btc_binary_xl_signals": [],
        "btc_binary_xl_status": {},
        "gold_binary_history": [],
        "gold_binary_signals": [],
        "gold_binary_status": {},
        "rsp_spy_breadth_history": [],
        "rsp_spy_breadth_signals": [],
        "rsp_spy_breadth_status": {},
        "hyg_history": [],
        "hyg_price": None,
        "hyg_nhnl_history": [],
        "hyg_nhnl_current": {},
        "oil_history": [],
        "oil_status": {},
        "gold_silver_ratio_history": [],
        "gold_silver_ratio_status": {},
        "forward_pe_history": [],
        "forward_pe_status": {},
        "pe_ratio_history": [],
        "pe_ratio_status": {},
        "sp500_monthly_price_history": [],
        "return_histograms": {},
        "daily_change_history": {},
        "ma_distance": {},
        "pc_total_history": [],
        "pc_equity_history": [],
        "washed_out_bottom_picker": {},
    }
    vix_hist = None
    v3m_hist = None

    sp500_rows, sp500_hist, sp500_source = eodhd_sp500_history(years=10)
    sp500_ema_rows, sp500_ema_hist, sp500_ema_source = eodhd_sp500_history(years=20, display_start="2006-01-01")
    sp500_20y_rows, sp500_20y_hist, sp500_20y_source = eodhd_sp500_history(years=20, display_start="2006-01-01")
    sp500_rsi_rows, sp500_rsi_hist, sp500_rsi_source = eodhd_sp500_history(years=35, display_start="1994-01-01")
    weekly_rsi, rsi_signals, rsi_status = sp500_weekly_rsi_payload(sp500_rsi_hist, sp500_rsi_source, display_start="1994-01-01")
    bt20_rows, bt20_signals, bt20_status = bt20_breadth_payload(years=30)
    bt50_rows, bt50_signals, bt50_status = bt50_weekly_breadth_payload(years=30)
    rsp_spy_rows, rsp_spy_signals, rsp_spy_status = rsp_spy_breadth_payload()
    result["spy_history"] = sp500_rows
    result["sp500_history"] = sp500_rows
    result["sp500_history_20y"] = sp500_20y_rows
    result["sp500_history_rsi"] = sp500_rsi_rows
    result["sp500_ema_weekly_history"] = weekly_rows_from_history_df(sp500_ema_hist, sp500_ema_source, display_start="2006-01-01")
    result["bt50_sp500_history"] = weekly_rows_from_history_df(sp500_rsi_hist, sp500_rsi_source, display_start="1996-01-01")
    result["sp500_rsi_weekly"] = weekly_rsi
    result["sp500_rsi_signals"] = rsi_signals
    result["sp500_rsi_status"] = rsi_status
    result["bt20_history"] = bt20_rows
    result["bt20_signals"] = bt20_signals
    result["bt20_status"] = bt20_status
    result["bt50_history"] = bt50_rows
    result["bt50_signals"] = bt50_signals
    result["bt50_status"] = bt50_status
    result["binary_accumulation_history"], result["binary_accumulation_signals"], result["binary_accumulation_status"] = spy_binary_returns_payload(sp500_rsi_rows)
    result["btc_binary_xl_history"], result["btc_binary_xl_signals"], result["btc_binary_xl_status"] = btc_binary_xl_payload()
    result["gold_binary_history"], result["gold_binary_signals"], result["gold_binary_status"] = gold_binary_payload()
    result["ma_breadth_compression"], result["ma_breadth_compression_status"] = ma_breadth_compression_payload(years=30)
    result["rsp_spy_breadth_history"] = rsp_spy_rows
    result["rsp_spy_breadth_signals"] = rsp_spy_signals
    result["rsp_spy_breadth_status"] = rsp_spy_status
    result["vix_sd_history"], result["vix_sd_current"] = vix_sd_payload(years=20)
    result["vix_realized_vol_history"], result["vix_realized_vol_current"] = vix_realized_vol_payload(
        sp500_20y_hist,
        result["vix_sd_history"],
        rv_window=20,
    )
    result["vix_spike_history"], result["vix_spike_status"] = vix_spike_payload(years=20)
    result["oil_history"], result["oil_status"] = oil_market_payload(sp500_hist, years=10)
    result["gold_silver_ratio_history"], result["gold_silver_ratio_status"] = gold_silver_ratio_payload()
    result["forward_pe_history"], result["forward_pe_status"] = forward_pe_payload()
    result["pe_ratio_history"], result["pe_ratio_status"] = pe_ratio_payload()
    result["sp500_monthly_price_history"] = fetch_multpl_sp500_monthly_prices()
    result["hyg_history"] = dividend_adjusted_history("HYG", years=25, period="max")
    hyg_price_history = chart_history("HYG", years=1, period="1y")
    if hyg_price_history:
        result["hyg_price"] = hyg_price_history[-1]["close"]
    result["hyg_nhnl_history"], result["hyg_nhnl_current"] = high_yield_nhnl_history()
    result["return_histograms"] = return_histogram_payload()
    result["daily_change_history"] = daily_change_payload()
    result["ma_distance"] = ma_distance_payload()
    result["washed_out_bottom_picker"] = washed_out_bottom_picker_payload()
    print(f"  S&P/EODHD history: {len(result['sp500_history'])} days ({sp500_source})")
    print(f"  S&P weekly EMA history: {len(result['sp500_ema_weekly_history'])} weeks ({sp500_ema_source})")
    print(f"  S&P 20Y weekly history: {len(result['bt50_sp500_history'])} weeks ({sp500_20y_source})")
    print(f"  S&P weekly RSI: {len(result['sp500_rsi_weekly'])} weeks | signals: {len(result['sp500_rsi_signals'])}")
    print(f"  S&P 20D breadth: {len(result['bt20_history'])} days | signals: {len(result['bt20_signals'])}")
    print(f"  S&P 50D weekly breadth: {len(result['bt50_history'])} weeks | signals: {len(result['bt50_signals'])}")
    print(f"  SPY binary returns: {len(result['binary_accumulation_history'])} days | value: {result['binary_accumulation_status'].get('current_value')}")
    print(f"  BTC binary XL: {len(result['btc_binary_xl_history'])} days | value: {result['btc_binary_xl_status'].get('current_value')}")
    print(f"  Gold binary: {len(result['gold_binary_history'])} days | value: {result['gold_binary_status'].get('current_value')}")
    print(f"  MA breadth compression: {len(result['ma_breadth_compression'])} days | z: {result['ma_breadth_compression_status'].get('current_z')}")
    print(f"  RSP/SPY breadth: {len(result['rsp_spy_breadth_history'])} days | score: {result['rsp_spy_breadth_status'].get('current_score')}")
    print(f"  VIX SD history: {len(result['vix_sd_history'])} days | SD: {result['vix_sd_current'].get('current_sd')}")
    print(f"  VIX vs RV20 history: {len(result['vix_realized_vol_history'])} days | premium: {result['vix_realized_vol_current'].get('current_premium')}")
    print(f"  VIX spike history: {len(result['vix_spike_history'])} days | change: {result['vix_spike_status'].get('current_chg_pct')}%")
    print(f"  Oil history: {len(result['oil_history'])} days | spread: {result['oil_status'].get('current_spread')}")
    print(f"  Gold/Silver ratio: {len(result['gold_silver_ratio_history'])} weeks | ratio: {result['gold_silver_ratio_status'].get('current_ratio')}")
    print(f"  Forward P/E history: {len(result['forward_pe_history'])} months | PE: {result['forward_pe_status'].get('current_pe')}")
    print(f"  P/E ratio history: {len(result['pe_ratio_history'])} months | PE: {result['pe_ratio_status'].get('current_pe')}")
    print(f"  S&P monthly price history: {len(result['sp500_monthly_price_history'])} months")
    print(f"  HYG total-return history: {len(result['hyg_history'])} days")
    print(f"  HYG NH-NL history: {len(result['hyg_nhnl_history'])} days")
    print(f"  Return histograms: {len(result['return_histograms'])} symbols")
    print(f"  Daily change history: {len(result['daily_change_history'])} symbols")
    print(f"  MA distance: {len(result['ma_distance'])} symbols")
    wobp_status = result["washed_out_bottom_picker"].get("status", {})
    print(f"  Washed-out bottom picker: score {wobp_status.get('score')} | state {wobp_status.get('state')} | model {wobp_status.get('model_signal_status')}")

    vix_hist = None
    v3m_hist = None

    # ── VIX 30D ──────────────────────────────────────────────────
    try:
        vix_hist = vix_index_history(["^VIX"], "20y", "1d")
        if vix_hist is not None and not vix_hist.empty:
            result["vix"] = round(float(vix_hist["Close"].iloc[-1]), 2)
            if len(vix_hist) >= 20:
                result["vix_sma20"] = round(float(vix_hist["Close"].tail(20).mean()), 2)
            print(f"  VIX: {result['vix']} ({len(vix_hist)} days)")
    except Exception as e:
        print(f"  VIX error: {e}")

    # ── VIX3M ────────────────────────────────────────────────────
    v3m_hist = vix_index_history(["^VIX3M", "VXMT", "^VXV"], "20y", "1d")
    if v3m_hist is not None and not v3m_hist.empty:
        result["vix3m"] = round(float(v3m_hist["Close"].iloc[-1]), 2)
        print(f"  VIX3M: {result['vix3m']}")

    # ── VIX9D ────────────────────────────────────────────────────
    h9 = vix_index_history(["^VIX9D", "^VXST"], "1mo", "1d")
    if h9 is not None and not h9.empty:
        result["vix9d"] = round(float(h9["Close"].iloc[-1]), 2)
        print(f"  VIX9D: {result['vix9d']}")

    # ── Spread ───────────────────────────────────────────────────
    if result["vix"] and result["vix3m"]:
        result["vix_spread"] = round(result["vix3m"] - result["vix"], 2)

    # ── VIX History ──────────────────────────────────────────────
    if vix_hist is not None and not vix_hist.empty:
        vix_s = vix_hist[["Open", "High", "Low", "Close"]].copy()
        vix_s.index = pd.to_datetime(vix_s.index).normalize()
        vix_s = vix_s.rename(columns={"Open": "vix_open", "High": "vix_high", "Low": "vix_low", "Close": "vix_close"})
        vix_s["vix"] = vix_s["vix_close"]
        if v3m_hist is not None and not v3m_hist.empty:
            v3m_s = v3m_hist[["Open", "High", "Low", "Close"]].copy()
            v3m_s.index = pd.to_datetime(v3m_s.index).normalize()
            v3m_s = v3m_s.rename(columns={"Open": "vix3m_open", "High": "vix3m_high", "Low": "vix3m_low", "Close": "vix3m_close"})
            v3m_s["vix3m"] = v3m_s["vix3m_close"]
            merged = pd.concat([vix_s, v3m_s], axis=1, join="inner", sort=False).dropna()
            if len(merged) < 10:
                merged = pd.concat([vix_s, v3m_s], axis=1, join="outer", sort=False).ffill().dropna()
        else:
            df = vix_s.copy()
            df["vix3m"] = df["vix"].rolling(20).mean() + df["vix"].rolling(20).std()
            df["vix3m_open"] = df["vix3m"]
            merged = df.dropna()
        merged["spread"] = merged["vix3m"] - merged["vix"]
        result["vix_history"] = [
            {"date": str(i.date()), "vix": round(float(r["vix"]),2),
             "vix_open": round(float(r["vix_open"]),2),
             "vix_high": round(float(r["vix_high"]),2),
             "vix_low": round(float(r["vix_low"]),2),
             "vix_close": round(float(r["vix_close"]),2),
             "vix3m": round(float(r["vix3m"]),2),
             "vix3m_open": round(float(r["vix3m_open"]),2),
             "vix3m_high": round(float(r["vix3m_high"]),2) if "vix3m_high" in r else round(float(r["vix3m"]),2),
             "vix3m_low": round(float(r["vix3m_low"]),2) if "vix3m_low" in r else round(float(r["vix3m"]),2),
             "vix3m_close": round(float(r["vix3m_close"]),2) if "vix3m_close" in r else round(float(r["vix3m"]),2),
             "spread": round(float(r["spread"]),2)}
            for i, r in merged.iterrows()
        ]
        print(f"  VIX history: {len(result['vix_history'])} days | Spread: {result['vix_spread']}")

    # ── EODHD VIX override: yfinance can occasionally return stale/flat index history.
    if EODHD.enabled:
        try:
            e_vix, e_vix_src = EODHD.eod_history(["VIX.INDX"], years=20)
            e_v3m, e_v3m_src = EODHD.eod_history(["VIX3M.INDX"], years=20)
            e_v9d, e_v9d_src = EODHD.eod_history(["VIX9D.INDX"], years=1)
            if e_vix is not None and not e_vix.empty:
                vix_hist = e_vix
                result["vix"] = round(float(e_vix["Close"].iloc[-1]), 2)
                if len(e_vix) >= 20:
                    result["vix_sma20"] = round(float(e_vix["Close"].tail(20).mean()), 2)
                print(f"  VIX EODHD: {result['vix']} ({len(e_vix)} days)")
            if e_v3m is not None and not e_v3m.empty:
                v3m_hist = e_v3m
                result["vix3m"] = round(float(e_v3m["Close"].iloc[-1]), 2)
                print(f"  VIX3M EODHD: {result['vix3m']} ({len(e_v3m)} days)")
            if e_v9d is not None and not e_v9d.empty:
                result["vix9d"] = round(float(e_v9d["Close"].iloc[-1]), 2)
                print(f"  VIX9D EODHD: {result['vix9d']} ({len(e_v9d)} days)")
            if result["vix"] and result["vix3m"]:
                result["vix_spread"] = round(result["vix3m"] - result["vix"], 2)
            if vix_hist is not None and not vix_hist.empty and v3m_hist is not None and not v3m_hist.empty:
                vix_s = vix_hist[["Open", "High", "Low", "Close"]].copy()
                vix_s.index = pd.to_datetime(vix_s.index).normalize()
                vix_s = vix_s.rename(columns={"Open": "vix_open", "High": "vix_high", "Low": "vix_low", "Close": "vix_close"})
                vix_s["vix"] = vix_s["vix_close"]
                v3m_s = v3m_hist[["Open", "High", "Low", "Close"]].copy()
                v3m_s.index = pd.to_datetime(v3m_s.index).normalize()
                v3m_s = v3m_s.rename(columns={"Open": "vix3m_open", "High": "vix3m_high", "Low": "vix3m_low", "Close": "vix3m_close"})
                v3m_s["vix3m"] = v3m_s["vix3m_close"]
                merged = pd.concat([vix_s, v3m_s], axis=1, join="inner", sort=False).dropna()
                merged["spread"] = merged["vix3m"] - merged["vix"]
                result["vix_history"] = [
                    {"date": str(i.date()), "vix": round(float(r["vix"]), 2),
                     "vix_open": round(float(r["vix_open"]), 2),
                     "vix_high": round(float(r["vix_high"]), 2),
                     "vix_low": round(float(r["vix_low"]), 2),
                     "vix_close": round(float(r["vix_close"]), 2),
                     "vix3m": round(float(r["vix3m"]), 2),
                     "vix3m_open": round(float(r["vix3m_open"]), 2),
                     "vix3m_high": round(float(r["vix3m_high"]), 2),
                     "vix3m_low": round(float(r["vix3m_low"]), 2),
                     "vix3m_close": round(float(r["vix3m_close"]), 2),
                     "spread": round(float(r["spread"]), 2)}
                    for i, r in merged.iterrows()
                ]
                print(f"  VIX history EODHD: {len(result['vix_history'])} days | Spread: {result['vix_spread']}")
        except Exception as e:
            print(f"  VIX EODHD error: {e}")

    # ── Put/Call Ratio — CBOE direct API (primary) ───────────────
    import csv, io

    def _cboe_pc(url, label):
        """Fetch P/C history directly from CBOE JSON API."""
        try:
            r = requests.get(url, headers={
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
                "Accept": "application/json,text/plain,*/*",
                "Referer": "https://www.cboe.com/",
            }, timeout=15)
            print(f"  CBOE {label}: HTTP {r.status_code}")
            if r.status_code != 200:
                return []
            data = r.json()
            # CBOE format: {"data": {"timestamp": [...], "close": [...]}}
            ts  = data.get("data", {}).get("timestamp", [])
            cls = data.get("data", {}).get("close", [])
            if not ts or not cls:
                # Try alternate key structures
                rows = data.get("data", [])
                if isinstance(rows, list) and rows:
                    hist = []
                    for row in rows:
                        try:
                            d = str(row.get("date","") or row.get("timestamp",""))[:10]
                            v = float(row.get("close", 0) or row.get("value", 0))
                            if d and 0.05 < v < 10.0:
                                hist.append({"date": d, "val": round(v,3)})
                        except: continue
                    hist.sort(key=lambda x: x["date"])
                    return hist[-130:]
                return []
            hist = []
            for d, v in zip(ts, cls):
                try:
                    date_s = str(d)[:10]
                    fv = float(v)
                    if date_s and 0.05 < fv < 10.0:
                        hist.append({"date": date_s, "val": round(fv, 3)})
                except: continue
            hist.sort(key=lambda x: x["date"])
            print(f"  CBOE {label}: {len(hist)} points, last={hist[-1]['val'] if hist else '—'}")
            return hist[-130:]
        except Exception as e:
            print(f"  CBOE {label} error: {e}")
            return []

    cboe_pairs = [
        ("https://cdn.cboe.com/api/global/us_indices/daily_prices/PCR_TOTAL_DATA.json",  "pc_total_history",  True),
        ("https://cdn.cboe.com/api/global/us_indices/daily_prices/PCR_EQUITY_DATA.json", "pc_equity_history", False),
    ]
    for url, hist_key, is_total in cboe_pairs:
        label = "Total" if is_total else "Equity"
        hist = _cboe_pc(url, f"P/C {label}")
        if hist:
            result[hist_key] = hist
            if is_total:
                result["pc_ratio"] = hist[-1]["val"]
        time.sleep(0.5)

    # ── stooq + yfinance fallback (only if CBOE failed) ─────────
    if not result["pc_total_history"]:
        print("  P/C: CBOE failed → trying stooq/yfinance fallback")
        d_end   = datetime.datetime.now().strftime("%Y%m%d")
        d_start = (datetime.datetime.now() - datetime.timedelta(days=200)).strftime("%Y%m%d")
        stooq_headers_fb = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
            "Accept": "text/csv,text/plain,*/*",
        }
        stooq_pairs = [
            (f"https://stooq.com/q/d/l/?s=%5Epcr&d1={d_start}&d2={d_end}&i=d",  "pc_total_history",  True),
            (f"https://stooq.com/q/d/l/?s=%5Epcre&d1={d_start}&d2={d_end}&i=d", "pc_equity_history", False),
        ]
        for url, hist_key, is_total in stooq_pairs:
            label = "Total" if is_total else "Equity"
            try:
                r = requests.get(url, headers=stooq_headers_fb, timeout=20)
                print(f"  stooq P/C {label}: HTTP {r.status_code}, {len(r.text)} chars")
                if r.status_code != 200:
                    continue
                preview = r.text[:200].replace('\n',' | ')
                print(f"  Preview: {preview!r}")
                # Parse - try DictReader then positional
                lines = r.text.strip().splitlines()
                history = []
                if len(lines) >= 2:
                    # Positional: stooq CSV is Date,Open,High,Low,Close,Volume
                    for line in lines[1:]:
                        parts = line.split(",")
                        if len(parts) < 5: continue
                        try:
                            dv = parts[0].strip()
                            cv = parts[4].strip()
                            if len(dv) < 8 or cv.lower() in ("","null","n/d"): continue
                            val = round(float(cv), 3)
                            if 0.05 < val < 10.0:
                                history.append({"date": dv[:10], "val": val})
                        except: continue
                history.sort(key=lambda x: x["date"])
                history = history[-130:]
                if history:
                    result[hist_key] = history
                    if is_total: result["pc_ratio"] = history[-1]["val"]
                    print(f"  stooq P/C {label}: {history[-1]['val']} ({len(history)} days) ✓")
                else:
                    print(f"  stooq P/C {label}: 0 valid rows")
                time.sleep(0.8)
            except Exception as e:
                print(f"  stooq P/C {label} error: {e}")

        # yfinance last resort
        if not result["pc_total_history"]:
            print("  P/C: stooq failed → skipping noisy Yahoo symbols (^PCALL/^PCEALL are unavailable)")
        if False and not result["pc_total_history"]:
            for sym, hist_key, is_total in [("^PCALL","pc_total_history",True),("^PCEALL","pc_equity_history",False)]:
                try:
                    tk  = yf.Ticker(sym)
                    hdf = yf_history(tk, "7mo", "1d")
                    if hdf is not None and not hdf.empty:
                        closes = hdf["Close"].dropna()
                        hist = [{"date": str(pd.Timestamp(d).date()), "val": round(float(v),3)}
                                for d, v in zip(closes.index, closes.values) if 0.05 < float(v) < 10.0]
                        hist = hist[-130:]
                        if hist:
                            result[hist_key] = hist
                            if is_total: result["pc_ratio"] = hist[-1]["val"]
                            print(f"  yfinance {sym}: {hist[-1]['val']} ({len(hist)} days) ✓")
                        else:
                            print(f"  yfinance {sym}: no valid values")
                    else:
                        print(f"  yfinance {sym}: no data")
                except Exception as e:
                    print(f"  yfinance {sym}: {e}")

    if not result["pc_total_history"]:
        print("  P/C: all sources failed — charts will be empty")
    else:
        print(f"  P/C final: Total={len(result['pc_total_history'])} pts, "
              f"Equity={len(result['pc_equity_history'])} pts, "
              f"Current={result.get('pc_ratio','—')}")

    return result

def clean_nans(obj):
    import math
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: clean_nans(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_nans(v) for v in obj]
    return obj


def run_parallel(label, items, fn, item_name):
    results = []
    done = 0
    total = len(items)
    print(f"\n{label} ({total} items, workers={MAX_WORKERS})...")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(fn, item): item for item in items}
        for fut in as_completed(futures):
            item = futures[fut]
            done += 1
            try:
                row = fut.result()
            except Exception as e:
                row = None
                print(f"  ERROR {item.get('t', item_name)}: {e}")
            if row:
                results.append(row)
            if done == total or done % 25 == 0:
                print(f"  {done:>4}/{total:<4} done · {len(results)} OK")
    return results


def assert_universe_coverage(label, universe, results):
    """Refuse to overwrite the live dashboard with a partial market universe."""
    expected = {}
    observed = {}
    for item in universe:
        group = str(item.get("g", "unknown"))
        expected[group] = expected.get(group, 0) + 1
    for item in results:
        group = str(item.get("group", "unknown"))
        observed[group] = observed.get(group, 0) + 1

    problems = []
    sp500_expected = expected.get("SP500", 0)
    if sp500_expected < 450:
        problems.append(f"SP500 universe has only {sp500_expected} symbols (minimum 450)")
    for group, total in expected.items():
        completed = observed.get(group, 0)
        # PTF membership can change intraday and individual small-cap constituents
        # occasionally have a delayed vendor response. Keep the core dashboard
        # protected by the usual 90% rule without letting one rotating ETF sleeve
        # block an otherwise complete refresh.
        minimum = math.ceil(total * (0.70 if group == "PTF" else 0.90))
        if completed < minimum:
            problems.append(f"{group}: {completed}/{total} completed (minimum {minimum})")
    if problems:
        detail = "; ".join(problems)
        raise RuntimeError(
            f"{label} coverage check failed — refusing to write or publish partial data: {detail}"
        )
    print(f"  {label} coverage check passed: " + ", ".join(
        f"{group} {observed.get(group, 0)}/{total}" for group, total in expected.items()
    ))


def refresh_snapshots(universe, sectors, trending):
    global STOCK_SNAPSHOTS
    tickers = [x["t"] for x in universe] + [x["t"] for x in sectors] + [x["t"] for x in trending]
    if not POLYGON.enabled:
        print("  Polygon disabled: set POLYGON_API_KEY env var")
        STOCK_SNAPSHOTS = {}
        return
    print("\n[0/5] Polygon snapshots (15m delayed if plan uses delayed data)...")
    STOCK_SNAPSHOTS = POLYGON.full_stock_snapshots(tickers)
    print(f"  Snapshots loaded: {len(STOCK_SNAPSHOTS)}")


def run_once(upload=True, include_insider=True):
    print("=" * 55)
    print(f"  HBMS Screener v6.3 SP500/DAX/HSI – {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("  Current S&P 500 + DAX 40 + Hang Seng constituents")
    print("=" * 55)

    secs = get_sectors()
    assets = get_trending_assets()
    sp500 = fetch_current_sp500()
    dax = get_dax()
    hsi = get_hsi()
    ptf_holdings, ptf_holdings_as_of, ptf_holdings_source = fetch_ptf_holdings()
    universe = dedupe_universe(sp500 + dax + hsi + ptf_holdings)
    refresh_snapshots(universe, secs, assets)
    print(f"  Universe: {len(sp500)} S&P 500 + {len(dax)} DAX + {len(hsi)} HSI + {len(ptf_holdings)} PTF = {len(universe)}")

    sector_raw = run_parallel("[1/5] Sectors (Dual RRG 12M + 3M)", secs, process_sector, "sector")
    sectors = calc_rrg(sector_raw)
    agree = [s for s in sectors if s.get("agreement") and s["ticker"] != "SPY"]
    diverge = [s for s in sectors if s.get("diverging")]
    print(f"  RRG agreement: {len(agree)} · diverging: {len(diverge)}")

    trending_results = run_parallel("[2/5] Trending Assets", assets, process_trending, "asset")
    stock_results = run_parallel("[3/5] Stocks (S&P 500, DAX, HSI)", universe, process_stock, "stock")
    ma_stock_universe = universe
    ma_stock_history = run_parallel("[3b/5] MA Distance Stock History (S&P 500, DAX, HSI)", ma_stock_universe, process_ma_stock_history, "ma_history")
    assert_universe_coverage("Stock", universe, stock_results)
    assert_universe_coverage("MA history", ma_stock_universe, ma_stock_history)

    print("\n[4/5] Market Breadth...")
    breadth = calc_breadth(stock_results)

    print("\n[4b/5] Market Indicators (VIX + P/C)...")
    market_indicators = fetch_market_indicators()
    ma_breadth_rows, ma_breadth_status = ma_breadth_compression_from_stock_histories(ma_stock_history, years=30)
    market_indicators["ma_breadth_compression"] = ma_breadth_rows
    market_indicators["ma_breadth_compression_status"] = ma_breadth_status
    zbt_rows, zbt_signals, zbt_status = zweig_breadth_thrust_from_stock_histories(ma_stock_history, years=30)
    market_indicators["zweig_breadth_thrust_history"] = zbt_rows
    market_indicators["zweig_breadth_thrust_signals"] = zbt_signals
    market_indicators["zweig_breadth_thrust_status"] = zbt_status
    new_lows_rows, new_lows_status = sp500_new_lows_from_stock_histories(ma_stock_history, stock_results)
    market_indicators["new_lows_52w_history"] = new_lows_rows
    market_indicators["new_lows_52w_status"] = new_lows_status
    new_highs_rows, new_highs_status = sp500_new_highs_from_stock_histories(ma_stock_history, stock_results)
    market_indicators["new_highs_52w_history"] = new_highs_rows
    market_indicators["new_highs_52w_status"] = new_highs_status
    market_indicators["ptf_style_model"] = ptf_style_model_payload(
        ma_stock_history,
        stock_results,
        ptf_holdings,
        ptf_holdings_as_of,
        ptf_holdings_source,
    )

    insider_trades = []
    if include_insider:
        print("\n[5/5] Insider Trades (OpenInsider.com)...")
        insider_trades = fetch_insider_trades(sp500)
    else:
        print("\n[5/5] Insider Trades skipped")

    in_gp = [r for r in stock_results if r["in_gp_52w"] or r["in_gp_ytd"]]
    os_w = [r for r in stock_results if r["rsi_weekly"] and r["rsi_weekly"] <= 35]
    sources = {}
    for row in stock_results + trending_results + sectors:
        src = row.get("source", "unknown")
        sources[src] = sources.get(src, 0) + 1

    print("\n" + "=" * 55)
    print(f"  Stocks:        {len(stock_results):>4}")
    print(f"  Insider Trades:{len(insider_trades):>4}")
    print(f"  Trending:      {len(trending_results):>4}")
    print(f"  Golden Pocket: {len(in_gp):>4}")
    print(f"  RSI W<35:      {len(os_w):>4}")
    print(f"  RRG Agree:     {len(agree):>4}")
    print(f"  RRG Diverge:   {len(diverge):>4}")
    print(f"  Sources:       {sources}")
    print("=" * 55)

    output = {
        "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "total": len(stock_results),
        "stocks": stock_results,
        "trending": trending_results,
        "sectors": sectors,
        "breadth": breadth,
        "market": market_indicators,
        "insider": insider_trades,
        "meta": {
            "sp500_count": len(sp500),
            "dax_count": len(dax),
            "hsi_count": len(hsi),
        },
    }

    washed_out_history_json = None
    wobp = output.get("market", {}).get("washed_out_bottom_picker", {})
    if isinstance(wobp, dict) and isinstance(wobp.get("history"), list) and wobp["history"]:
        full_history = wobp["history"]
        compact_history = [row for row in full_history if str(row.get("date", "")) >= "2018-01-01"]
        wobp["history"] = compact_history
        wobp["history_file"] = WASHED_OUT_HISTORY_FILE
        wobp["full_history_start"] = full_history[0].get("date")
        wobp["full_history_end"] = full_history[-1].get("date")
        washed_out_history = clean_nans({
            "generated": output["generated"],
            "rows": full_history,
        })
        washed_out_history_json = json.dumps(washed_out_history, ensure_ascii=False, separators=(",", ":"))
        Path(WASHED_OUT_HISTORY_FILE).write_text(washed_out_history_json, encoding="utf-8")
        print(f"Saved: {WASHED_OUT_HISTORY_FILE} ({len(washed_out_history_json) // 1024} KB, {len(full_history)} rows)")

    output = clean_nans(output)
    data_json = json.dumps(output, ensure_ascii=False, indent=2)
    Path("data.json").write_text(data_json, encoding="utf-8")
    print(f"\nSaved: data.json ({len(data_json) // 1024} KB)")
    ma_stats = clean_nans({
        "generated": output["generated"],
        "years": "max",
        "stocks": ma_stock_history_stats(ma_stock_history, stock_results, output["generated"]),
    })
    ma_stats_json = json.dumps(ma_stats, ensure_ascii=False, separators=(",", ":"))
    Path("ma_stock_stats.json").write_text(ma_stats_json, encoding="utf-8")
    hist_dir = Path("ma_stock_history")
    hist_dir.mkdir(exist_ok=True)
    written = 0
    for item in ma_stock_history:
        ticker = str(item.get("ticker", "")).upper()
        if not ticker:
            continue
        payload = clean_nans({
            "ticker": ticker,
            "name": item.get("name") or ticker,
            "rows": item.get("rows") or [],
            "source": item.get("source"),
        })
        (hist_dir / ma_stock_history_filename(ticker)).write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        written += 1
    print(f"Saved: ma_stock_stats.json ({len(ma_stats_json) // 1024} KB)")
    print(f"Saved: ma_stock_history/*.json ({written} files)")
    if upload:
        upload_to_github(data_json)
        if washed_out_history_json:
            upload_text_to_github(WASHED_OUT_HISTORY_FILE, washed_out_history_json)
    else:
        print("  GitHub upload skipped by --no-upload")
    print("Done!")


def refresh_washed_out_only(upload=True):
    data_path = Path("data.json")
    if not data_path.exists():
        data_path = Path(__file__).resolve().parent / "data.json"
    output = json.loads(data_path.read_text(encoding="utf-8"))
    output.setdefault("market", {})
    payload = washed_out_bottom_picker_payload(display_start="2006-01-01")
    full_history = payload.get("history") or []
    washed_out_history_json = None
    if full_history:
        compact_history = [row for row in full_history if str(row.get("date", "")) >= "2018-01-01"]
        payload["history"] = compact_history
        payload["history_file"] = WASHED_OUT_HISTORY_FILE
        payload["full_history_start"] = full_history[0].get("date")
        payload["full_history_end"] = full_history[-1].get("date")
        washed_out_history = clean_nans({
            "generated": output.get("generated") or datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "rows": full_history,
        })
        washed_out_history_json = json.dumps(washed_out_history, ensure_ascii=False, separators=(",", ":"))
        Path(WASHED_OUT_HISTORY_FILE).write_text(washed_out_history_json, encoding="utf-8")
        print(f"Saved: {WASHED_OUT_HISTORY_FILE} ({len(washed_out_history_json) // 1024} KB, {len(full_history)} rows)")
    output["market"]["washed_out_bottom_picker"] = payload
    output = clean_nans(output)
    data_json = json.dumps(output, ensure_ascii=False, separators=(",", ":"))
    Path("data.json").write_text(data_json, encoding="utf-8")
    website_data = Path(__file__).resolve().parent / "data.json"
    if website_data.parent.exists():
        website_data.write_text(data_json, encoding="utf-8")
    print(f"Saved: data.json ({len(data_json) // 1024} KB)")
    if upload:
        ok = upload_to_github(data_json)
        if washed_out_history_json:
            ok = upload_text_to_github(WASHED_OUT_HISTORY_FILE, washed_out_history_json) and ok
        return ok
    print("  GitHub upload skipped by --no-upload")
    return True


def refresh_ptf_style_only(upload=True):
    """Refresh the HB Research US Technology Momentum panel without rerunning the full dashboard."""
    data_path = Path("data.json")
    if not data_path.exists():
        data_path = Path(__file__).resolve().parent / "data.json"
    output = json.loads(data_path.read_text(encoding="utf-8"))
    history_items = []
    for path in sorted((Path(__file__).resolve().parent / "ma_stock_history").glob("*.json")):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(item, dict) and item.get("ticker") and isinstance(item.get("rows"), list):
                history_items.append(item)
        except (OSError, ValueError, TypeError):
            continue
    ptf_holdings, ptf_as_of, ptf_source = fetch_ptf_holdings()
    output.setdefault("market", {})
    output["market"]["ptf_style_model"] = ptf_style_model_payload(
        history_items,
        output.get("stocks") or [],
        ptf_holdings,
        ptf_as_of,
        ptf_source,
    )
    output = clean_nans(output)
    # Keep the repository data file stable and reviewable when this targeted
    # refresh only adds one model payload.
    data_json = json.dumps(output, ensure_ascii=False, indent=2)
    Path("data.json").write_text(data_json, encoding="utf-8")
    print(f"Saved: data.json ({len(data_json) // 1024} KB) · HB Research US Technology Momentum refreshed")
    if upload:
        return upload_to_github(data_json)
    print("  GitHub upload skipped by --no-upload")
    return True


# ─── MAIN ────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loop", action="store_true", help="run forever and refresh every --interval seconds")
    parser.add_argument("--interval", type=int, default=900, help="loop refresh interval in seconds")
    parser.add_argument("--no-upload", action="store_true", help="write local data.json but do not upload")
    parser.add_argument("--upload-only", action="store_true", help="upload existing local data.json without refreshing data")
    parser.add_argument("--upload-file", help="upload a local website file to the same path on GitHub")
    parser.add_argument("--refresh-washed-out-only", action="store_true", help="refresh only washed-out bottom picker data/history")
    parser.add_argument("--refresh-ptf-style-only", action="store_true", help="refresh only the HB Research US Technology Momentum panel")
    parser.add_argument("--skip-insider", action="store_true", help="skip slower OpenInsider scrape")
    args = parser.parse_args()

    if args.refresh_washed_out_only:
        ok = refresh_washed_out_only(upload=not args.no_upload)
        raise SystemExit(0 if ok else 1)

    if args.refresh_ptf_style_only:
        ok = refresh_ptf_style_only(upload=not args.no_upload)
        raise SystemExit(0 if ok else 1)

    if args.upload_file:
        local_path = Path(args.upload_file)
        if not local_path.exists():
            local_path = Path(__file__).resolve().parent / args.upload_file
        repo_path = local_path.name
        ok = upload_text_to_github(repo_path, local_path.read_text(encoding="utf-8"))
        raise SystemExit(0 if ok else 1)

    if args.upload_only:
        data_path = Path("data.json")
        if not data_path.exists():
            data_path = Path(__file__).resolve().parent / "data.json"
        data_json = data_path.read_text(encoding="utf-8")
        ok = upload_to_github(data_json)
        raise SystemExit(0 if ok else 1)

    while True:
        run_once(upload=not args.no_upload, include_insider=not args.skip_insider)
        if not args.loop:
            break
        print(f"\nSleeping {args.interval}s until next refresh...")
        time.sleep(args.interval)

if __name__ == "__main__":
    main()
