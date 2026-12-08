"""Daily prices for each SPAC around its vote (free source: Yahoo Finance via yfinance).

1. Read the tickers in use *at the time of the vote* from each 8-K cover page
   (share, warrant, unit, right), not today's ticker.
2. Download full daily history per ticker once (cached), undo Yahoo's split adjustment,
   and reject series that do not look like a SPAC around the vote.
3. Write data/price_request.csv (ready for a WRDS/CRSP or Bloomberg pull) and
   data/prices.csv (long format: adsh, security, ticker, date, close).

Yahoo mostly keeps securities that still trade, so coverage is survivor-biased.
"""
import re
import warnings

import pandas as pd
import yfinance as yf

import sec
from config import DATA, DATASET_CSV, RAW
from textutil import html_to_text

warnings.filterwarnings("ignore")
YAHOO_DIR = RAW / "yahoo"
YAHOO_DIR.mkdir(exist_ok=True)
MANUAL_DIR = RAW / "nasdaq"          # optional hand-downloaded warrant CSVs from nasdaq.com
MANUAL_DIR.mkdir(exist_ok=True)
REQUEST_CSV = DATA / "price_request.csv"
PRICES_CSV = DATA / "prices.csv"
DAYS_BEFORE, DAYS_AFTER = 45, 60       # +60 calendar days covers a [0,+20] trading-day window after the 8-K
EXCHANGE = re.compile(r"nasdaq|stock exchange|nyse", re.I)
SYMBOL = re.compile(r"^[A-Z]{1,6}(?:[ .\-]?(?:U|UN|WS|WT|W|R|RT))?$")


def cover_tickers(text: str) -> dict:
    """{'share': 'ABCD', 'warrant': 'ABCDW', ...} from the 8-K cover's Section 12(b) table."""
    m = re.search(r"Trading\s*Symbol", text, re.I)
    if not m:
        return {}
    end = re.search(r"Indicate\s+by\s+check\s+mark", text[m.end():], re.I)
    block = text[m.end(): m.end() + (end.start() if end else 3000)]
    paras = [re.sub(r"\s+", " ", p).strip() for p in block.split("\n\n") if p.strip()]
    out = {}
    for i in range(2, len(paras)):
        sym, desc = paras[i - 1], paras[i - 2].lower()
        if not EXCHANGE.search(paras[i]) or not SYMBOL.match(sym):
            continue
        if desc.startswith("unit"):
            kind = "unit"
        elif "warrant" in desc:
            kind = "warrant"
        elif desc.startswith("right"):
            kind = "right"
        else:
            kind = "share"
        out.setdefault(kind, sym)
    return out


def to_yahoo(sym: str, kind: str) -> str:
    """NYSE-style 'ABC.U' / 'ABC WS' -> Yahoo 'ABC-UN' / 'ABC-WT'; Nasdaq 'ABCW' stays."""
    base = re.split(r"[ .\-]", sym)[0]
    if base == sym:
        return sym
    return base + {"unit": "-UN", "warrant": "-WT", "right": "-RI"}.get(kind, "")


def history(ticker: str) -> pd.DataFrame:
    """Full daily history with split adjustment removed; cached as CSV ('' file = no data)."""
    path = YAHOO_DIR / f"{ticker}.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"]) if path.stat().st_size else pd.DataFrame()
    try:
        h = yf.Ticker(ticker).history(start="2020-06-01", auto_adjust=False, actions=True)
    except Exception:
        h = pd.DataFrame()
    if h.empty or "Close" not in h:
        path.write_text("")
        return pd.DataFrame()
    h.index = h.index.tz_localize(None).normalize()
    splits = h["Stock Splits"].replace(0, 1.0)
    # Yahoo's Close is split-adjusted; multiply back by every split that happened later
    later = splits[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    out = pd.DataFrame({"date": h.index, "close": (h["Close"] * later).values})
    out.to_csv(path, index=False)
    return out


def manual_history(sym: str) -> pd.DataFrame:
    """Daily history saved by hand from nasdaq.com ('Download historical data') as
    data/raw/nasdaq/<SYMBOL>.csv with columns Date, Close/Last, ... and prices like '$0.12'."""
    path = MANUAL_DIR / f"{re.sub(r'[ .]', '', sym)}.csv"
    if not path.exists():
        return pd.DataFrame()
    h = pd.read_csv(path)
    close = h["Close/Last"].astype(str).str.replace("$", "", regex=False).astype(float)
    return pd.DataFrame({"date": pd.to_datetime(h["Date"], format="%m/%d/%Y"), "close": close}).sort_values("date")


def main():
    df = pd.read_csv(DATASET_CSV)
    df = df[df.redemption_pct.notna()]
    req, rows = [], []
    for _, ev in df.iterrows():
        tick = cover_tickers(html_to_text(sec.get(ev.url_8k)))
        vote = pd.Timestamp(ev.v_meeting_date if isinstance(ev.v_meeting_date, str) else ev.vote_date)
        start, end = vote - pd.Timedelta(days=DAYS_BEFORE), vote + pd.Timedelta(days=DAYS_AFTER)
        req.append({"adsh": ev.adsh, "cik": ev.cik, "company": ev.company, "vote_date": vote.date(),
                    "start": start.date(), "end": end.date(), **{f"{k}_ticker": v for k, v in tick.items()}})
        for kind, sym in tick.items():
            h = history(to_yahoo(sym, kind))
            if kind == "warrant" and len(manual_history(sym)) > len(h):
                h = manual_history(sym)          # Yahoo has no warrant history; use the hand download
            if h.empty:
                continue
            w = h[(h.date >= start) & (h.date <= end)]
            pre = w[w.date < vote]
            if pre.empty:
                continue
            last = pre.close.iloc[-1]
            # a recycled ticker or a broken series will not look like a SPAC before its vote
            ok = 5 <= last <= 20 if kind in ("share", "unit") else 0 < last < 5
            if ok:
                rows += [{"adsh": ev.adsh, "security": kind, "ticker": to_yahoo(sym, kind),
                          "date": d.date(), "close": c} for d, c in zip(w.date, w.close)]
    req = pd.DataFrame(req)
    req.to_csv(REQUEST_CSV, index=False)
    prices = pd.DataFrame(rows)
    prices.to_csv(PRICES_CSV, index=False)
    print(f"wrote {REQUEST_CSV} ({len(req)} votes; share ticker found for {req.share_ticker.notna().sum()})")
    cov = prices.groupby("security").adsh.nunique() if len(prices) else pd.Series(dtype=int)
    print(f"wrote {PRICES_CSV}; votes with usable prices by security: {cov.to_dict()}")


if __name__ == "__main__":
    main()
