"""Step 1: build the event universe from SEC EDGAR.

Finds 8-K filings with Item 5.07 (shareholder vote results) filed by blank-check
companies (SIC 6770), tags each as a business-combination or extension vote, and
attaches the last proxy filed before the vote. Writes data/events.csv.
"""
import json
import random
from datetime import date, timedelta
from urllib.parse import urlencode

import pandas as pd
import requests

import sec
from config import END_YEAR, EVENTS_CSV, EVENTS_PER_YEAR, RANDOM_SEED, RAW, START_YEAR
from textutil import guess_event_type, guess_vote_date, html_to_text

EFTS = "https://efts.sec.gov/LATEST/search-index?"
PHRASES = ['"exercised their right to redeem"', '"elected to redeem"', '"tendered for redemption"']
PAGES_PER_QUERY = 5          # 100 hits per page
PROXY_FORMS = {"DEFM14A", "DEF 14A", "DEFR14A", "DEFM14C", "424B3"}
PROXY_LOOKBACK_DAYS = 200


def search_year(phrase: str, year: int) -> list[dict]:
    hits = []
    end = min(date(year, 12, 31), date.today())
    for page in range(PAGES_PER_QUERY):
        q = {"q": phrase, "forms": "8-K", "dateRange": "custom",
             "startdt": f"{year}-01-01", "enddt": end.isoformat(), "from": page * 100}
        data = json.loads(sec.get(EFTS + urlencode(q)))
        page_hits = data.get("hits", {}).get("hits", [])
        hits += page_hits
        if len(page_hits) < 100:
            break
    return hits


def candidate_filings() -> pd.DataFrame:
    rows = []
    for year in range(START_YEAR, END_YEAR + 1):
        for phrase in PHRASES:
            for h in search_year(phrase, year):
                s = h["_source"]
                adsh, _, filename = h["_id"].partition(":")
                rows.append({
                    "adsh": adsh, "filename": filename, "cik": int(s["ciks"][0]),
                    "company": s["display_names"][0].split("(")[0].strip(),
                    "file_date": s["file_date"], "form": s.get("form") or s.get("file_type"),
                    "file_type": s.get("file_type", ""), "items": ",".join(s.get("items", [])),
                    "sics": ",".join(s.get("sics", [])),
                })
    df = pd.DataFrame(rows)
    print(f"raw hits: {len(df)}")
    # No SIC filter: EDGAR reports the filer's *current* SIC, so a SPAC that completed
    # its merger no longer shows 6770. SPAC-ness is checked on the text instead.
    df = df[df["items"].str.contains("5.07") & (df.form == "8-K") & df.file_type.str.startswith("8-K")]
    df = df.drop_duplicates("adsh")
    print(f"8-Ks with Item 5.07: {len(df)}")
    return df


def submissions(cik: int) -> pd.DataFrame:
    """All filings for a CIK (recent block + older pages)."""
    data = json.loads(sec.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    frames = [pd.DataFrame(data["filings"]["recent"])]
    for f in data["filings"].get("files", []):
        frames.append(pd.DataFrame(json.loads(sec.get("https://data.sec.gov/submissions/" + f["name"]))))
    subs = pd.concat(frames, ignore_index=True)
    subs.attrs["tickers"] = ",".join(data.get("tickers", []))
    return subs


def doc_url(cik: int, adsh: str, filename: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{adsh.replace('-', '')}/{filename}"


def company_context(cik: int, file_date: str, event_type: str) -> dict:
    subs = submissions(cik)
    before = subs[subs.filingDate < file_date]
    ipo = subs[subs.form == "424B4"].filingDate.min()
    prior_votes = before[before["items"].fillna("").str.contains("5.07")]
    lo = (date.fromisoformat(file_date) - timedelta(days=PROXY_LOOKBACK_DAYS)).isoformat()
    proxies = before[before.form.isin(PROXY_FORMS) & (before.filingDate >= lo)]
    if event_type == "business_combination" and (proxies.form != "DEF 14A").any():
        proxies = proxies[proxies.form != "DEF 14A"]   # prefer the merger proxy / prospectus
    proxy = proxies.sort_values("filingDate").iloc[-1] if len(proxies) else None
    return {
        "ticker": subs.attrs["tickers"],
        "ipo_date": ipo if isinstance(ipo, str) else None,
        "n_prior_votes": len(prior_votes),
        "proxy_form": proxy.form if proxy is not None else None,
        "proxy_date": proxy.filingDate if proxy is not None else None,
        "proxy_url": doc_url(cik, proxy.accessionNumber, proxy.primaryDocument) if proxy is not None else None,
    }


def vote_date(text: str, file_date: str) -> str:
    """Meeting date from the text if plausible (<= 60 days before filing), else filing date."""
    d = guess_vote_date(text)
    if d and 0 <= (date.fromisoformat(file_date) - date.fromisoformat(d)).days <= 60:
        return d
    return file_date


def fetch_tbill():
    """3-month T-bill yield (FRED DTB3), the opportunity cost of leaving cash in trust."""
    path = RAW / "DTB3.csv"
    if not path.exists():
        r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3", timeout=30)
        r.raise_for_status()
        path.write_text(r.text)


def main():
    cands = candidate_filings()
    cands["year"] = cands.file_date.str[:4]
    rng = random.Random(RANDOM_SEED)
    events = []
    for year, grp in cands.groupby("year"):
        idx = list(grp.index)
        rng.shuffle(idx)
        quota = EVENTS_PER_YEAR // 2          # aim for half mergers, half extensions
        kept = {"business_combination": 0, "extension": 0}
        for i in idx:
            if min(kept.values()) >= quota:
                break
            row = grp.loc[i]
            url = doc_url(row.cik, row.adsh, row.filename)
            try:
                text = html_to_text(sec.get(url))
            except FileNotFoundError:
                continue
            if "trust account" not in text.lower():
                continue                       # not a SPAC filing
            etype = guess_event_type(text)
            if etype == "unknown" or kept[etype] >= quota:
                continue
            ctx = company_context(row.cik, row.file_date, etype)
            events.append({
                "cik": row.cik, "company": row.company, "ticker": ctx.pop("ticker"),
                "event_type": etype, "vote_date": vote_date(text, row.file_date),
                "file_date": row.file_date, "adsh": row.adsh, "url_8k": url, **ctx,
            })
            kept[etype] += 1
        print(f"{year}: kept {kept} from {len(grp)} candidates")
    df = pd.DataFrame(events).sort_values("vote_date")
    df.to_csv(EVENTS_CSV, index=False)
    print(f"wrote {len(df)} events -> {EVENTS_CSV}")
    print(df.event_type.value_counts().to_string())
    fetch_tbill()


if __name__ == "__main__":
    main()
