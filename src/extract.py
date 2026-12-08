"""Step 2: extract vote results (8-K) and pre-vote deal terms (proxy) with Claude.

Bulk model first; escalate to a stronger model only when the bulk model fails or
returns nothing useful. Every call is logged to data/extractions.jsonl, and a
logged result is reused instead of paying for the same input twice.
Writes data/dataset.csv.
"""
import hashlib
import json
from typing import Literal, Optional

import anthropic
import pandas as pd
from pydantic import BaseModel, Field

import sec
from config import (DATASET_CSV, EVENTS_CSV, EXTRACTIONS_LOG, MAX_8K_CHARS, MAX_PROXY_CHARS,
                    MAX_SPEND_USD, MODEL_BULK, MODEL_ESCALATE, PRICES)
from fetch_events import doc_url, submissions
from textutil import html_to_text, regex_redemptions, section_507, select_proxy_text


# ------------------------------------------------------------- schemas ---

class VoteResult(BaseModel):
    meeting_date: Optional[str] = Field(description="Date of the shareholder meeting, YYYY-MM-DD")
    event_type: Literal["business_combination", "extension", "other"] = Field(
        description="business_combination if shareholders voted on a merger/business combination; "
                    "extension if they voted only to extend the SPAC's deadline")
    vote_passed: Optional[bool] = Field(description="Did the main proposal pass?")
    shares_redeemed: Optional[float] = Field(description="Public shares holders elected to redeem in connection with this meeting")
    redemption_amount_usd: Optional[float] = Field(description="Total cash paid / to be paid out of trust for those redemptions, USD")
    redemption_price_per_share: Optional[float] = Field(description="Redemption price per share, USD")
    public_shares_before: Optional[float] = Field(description="Public (redeemable, e.g. Class A) shares outstanding before these redemptions; exclude founder/Class B shares")
    public_shares_after: Optional[float] = Field(description="Public shares remaining outstanding after these redemptions")
    redemption_pct_stated: Optional[float] = Field(description="Redemption percentage if the filing states it, as a fraction 0-1")


class ProxyFacts(BaseModel):
    trust_per_share: Optional[float] = Field(description="Approximate amount in trust per public share, USD")
    ipo_public_shares: Optional[float] = Field(description="Public shares (units) sold in the SPAC's IPO, incl. over-allotment")
    public_shares_outstanding: Optional[float] = Field(description="Public shares outstanding as of the record date of this meeting")
    minimum_cash_condition: Optional[bool] = Field(description="Does closing require a minimum cash / available-cash amount?")
    minimum_cash_amount_usd: Optional[float]
    pipe_size_usd: Optional[float] = Field(description="Committed PIPE / private placement financing at closing, USD")
    non_redemption_agreements: Optional[bool] = Field(description="Any non-redemption, forward purchase or backstop agreements with investors?")
    non_redemption_shares: Optional[float] = Field(description="Shares covered by non-redemption agreements")
    sponsor_incentives: Optional[bool] = Field(description="Sponsor forfeits/transfers founder shares or contributes cash to the trust to reduce redemptions")
    extension_number: Optional[int] = Field(description="If this meeting is a deadline extension: 1 for the first extension, 2 for the second, ...")
    target_sector: Optional[str] = Field(description="Industry of the merger target, one or two words; null if no target")
    pre_money_valuation_usd: Optional[float] = Field(description="Implied pre-money equity value of the target, USD; null if not a merger")
    share_price_stated: Optional[float] = Field(description="Closing market price of one public share as stated in the document (e.g. on the record date), USD")
    share_price_date: Optional[str] = Field(description="Date of that closing price, YYYY-MM-DD")


class CoverShares(BaseModel):
    class_a_shares_outstanding: Optional[float] = Field(description="Number of Class A (or public/ordinary) shares outstanding stated on the cover page; exclude Class B/founder shares")
    as_of_date: Optional[str] = Field(description="Date of that share count, YYYY-MM-DD")


SYSTEM = ("You extract facts from SEC filings by SPACs (blank-check companies). Use only what the "
          "text states. Use null when a value is not stated; never guess. Numbers are plain numbers "
          "(no commas); 'million' must be expanded (e.g. 12.5 million -> 12500000). Public shares are "
          "the redeemable shares sold in the IPO (often Class A), not founder/Class B shares.")
PROMPTS = {
    "8k": (VoteResult, "This is the vote-results section of an 8-K (Item 5.07). Extract the vote outcome and redemptions."),
    "proxy": (ProxyFacts, "These are excerpts from the proxy statement sent before the vote. Extract the deal terms."),
    "cover": (CoverShares, "This is the start of a SPAC's 10-Q or 10-K. Read the share count from the cover page."),
}
# bump a tag when its schema changes, so cached answers from the old schema are not reused
SCHEMA_TAG = {"8k": "8k", "proxy": "proxy_v2", "cover": "cover"}


# ------------------------------------------------------------ plumbing ---

# gzip only: the brotli decoder installed here is older than httpx expects
client = anthropic.Anthropic(default_headers={"Accept-Encoding": "gzip, deflate"})
spent_usd = 0.0


def load_log() -> dict:
    cache = {}
    if EXTRACTIONS_LOG.exists():
        for line in EXTRACTIONS_LOG.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("output") is not None:
                cache[(rec["kind"], rec["input_sha"])] = rec["output"]
    return cache


def log(rec: dict):
    with EXTRACTIONS_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def call(kind: str, text: str, model: str, adsh: str, sha: str) -> Optional[dict]:
    global spent_usd
    schema, instruction = PROMPTS[kind]
    rec = {"adsh": adsh, "kind": kind, "input_sha": sha, "model": model, "output": None}
    try:
        resp = client.messages.parse(
            model=model, max_tokens=8000, system=SYSTEM,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": f"{instruction}\n\n<document>\n{text}\n</document>"}],
            output_format=schema,
        )
        p_in, p_out = PRICES.get(model, (5, 25))
        cost = (resp.usage.input_tokens * p_in + resp.usage.output_tokens * p_out) / 1e6
        spent_usd += cost
        rec.update(stop_reason=resp.stop_reason, cost_usd=round(cost, 5),
                   raw=resp.content[-1].text if resp.content and resp.content[-1].type == "text" else None)
        if resp.stop_reason == "end_turn" and resp.parsed_output is not None:
            rec["output"] = resp.parsed_output.model_dump()
    except (anthropic.APIStatusError, anthropic.APIConnectionError, ValueError) as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:500]
    log(rec)
    return rec["output"]


def useless(kind: str, out: Optional[dict]) -> bool:
    if out is None:
        return True
    if kind == "8k":
        return out["shares_redeemed"] is None and out["redemption_pct_stated"] is None
    return all(v is None for v in out.values())


def extract(kind: str, text: str, adsh: str, cache: dict) -> tuple[Optional[dict], Optional[str]]:
    sha = hashlib.sha256((SCHEMA_TAG[kind] + text).encode()).hexdigest()[:16]
    if (kind, sha) in cache:
        return cache[(kind, sha)], "cache"
    if spent_usd > MAX_SPEND_USD:
        raise SystemExit(f"Spend guard hit (${spent_usd:.2f} > ${MAX_SPEND_USD}); stopping.")
    out, model = call(kind, text, MODEL_BULK, adsh, sha), MODEL_BULK
    if useless(kind, out):
        out2 = call(kind, text, MODEL_ESCALATE, adsh, sha)
        if not useless(kind, out2) or out is None:
            out, model = out2, MODEL_ESCALATE
    return out, model


# ---------------------------------------------------------------- main ---

def cover_shares(ev, cache: dict) -> tuple[Optional[float], str]:
    """Class A shares from the last 10-Q/10-K cover before the vote. Rejected as stale if
    another shareholder vote (8-K Item 5.07) was filed between the cover date and this one."""
    subs = submissions(ev.cik)
    reports = subs[subs.form.isin(["10-Q", "10-K"]) & (subs.filingDate < ev.file_date)]
    if reports.empty:
        return None, "no_report"
    rep_ = reports.sort_values("filingDate").iloc[-1]
    text = html_to_text(sec.get(doc_url(ev.cik, rep_.accessionNumber, rep_.primaryDocument)))[:8000]
    out, _ = extract("cover", text, ev.adsh, cache)
    if not out or not out["class_a_shares_outstanding"] or not out["as_of_date"]:
        return None, "not_found"
    votes_between = subs[subs["items"].fillna("").str.contains("5.07")
                         & (subs.filingDate > out["as_of_date"]) & (subs.filingDate < ev.file_date)]
    if len(votes_between):
        return None, "stale"
    return out["class_a_shares_outstanding"], "ok"


def redemption_pct(v: dict, proxy: dict, cover: Optional[float] = None) -> tuple[Optional[float], Optional[str]]:
    """Shares redeemed / public shares before the vote, plus which formula was used.
    Order: 8-K before-count, 8-K after-count, proxy record-date count, 10-Q/10-K cover, stated %."""
    r, before, after = v.get("shares_redeemed"), v.get("public_shares_before"), v.get("public_shares_after")
    if r is not None and before:
        pct, src = r / before, "8k_before"
    elif r is not None and after is not None and r + after > 0:
        pct, src = r / (r + after), "8k_after"
    elif r is not None and proxy.get("public_shares_outstanding"):
        pct, src = r / proxy["public_shares_outstanding"], "proxy_record_date"
    elif r is not None and cover:
        pct, src = r / cover, "report_cover"
    else:
        pct, src = v.get("redemption_pct_stated"), "stated"
        if pct is not None and pct > 1:     # model returned a percent, not a fraction
            pct /= 100
    if pct is None or not 0 <= pct <= 1:
        return None, None
    return pct, src


def main():
    events = pd.read_csv(EVENTS_CSV)
    cache = load_log()
    rows = []
    for i, ev in events.iterrows():
        text_8k = html_to_text(sec.get(ev.url_8k))
        vote, m1 = extract("8k", section_507(text_8k)[:MAX_8K_CHARS], ev.adsh, cache)
        proxy, m2 = ({}, None)
        if isinstance(ev.proxy_url, str):
            ptext = select_proxy_text(html_to_text(sec.get(ev.proxy_url)), MAX_PROXY_CHARS)
            proxy, m2 = extract("proxy", ptext, ev.adsh, cache)
        vote, proxy = vote or {}, proxy or {}
        row = {**ev.to_dict(), **{f"v_{k}": v for k, v in vote.items()},
               **{f"p_{k}": v for k, v in proxy.items()}, **regex_redemptions(text_8k),
               "model_8k": m1, "model_proxy": m2}
        row["redemption_pct"], row["pct_source"] = redemption_pct(vote, proxy)
        if row["redemption_pct"] is None and vote.get("shares_redeemed") is not None:
            cover, row["cover_status"] = cover_shares(ev, cache)
            row["redemption_pct"], row["pct_source"] = redemption_pct(vote, proxy, cover)
        # cross-check against regex
        flags = []
        if row["rx_redemption_pct"] is not None and row["redemption_pct"] is not None \
                and abs(row["rx_redemption_pct"] - row["redemption_pct"]) > 0.01:
            flags.append("pct_disagree")
        rs, ls = row["rx_shares_redeemed"], vote.get("shares_redeemed")
        if rs and ls and abs(rs - ls) / max(rs, ls) > 0.01:
            flags.append("shares_disagree")
        if vote.get("event_type") and vote["event_type"] != ev.event_type:
            flags.append("type_disagree")
        row["qa_flags"] = ",".join(flags)
        rows.append(row)
        print(f"[{i + 1}/{len(events)}] {ev.company[:40]:40s} pct={row['redemption_pct']} "
              f"{row['qa_flags']} spent=${spent_usd:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(DATASET_CSV, index=False)
    print(f"\nwrote {len(df)} rows -> {DATASET_CSV}; LLM spend this run ${spent_usd:.3f}")
    print(f"redemption_pct found: {df.redemption_pct.notna().sum()}/{len(df)}; "
          f"flagged: {(df.qa_flags != '').sum()}")


if __name__ == "__main__":
    main()
