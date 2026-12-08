"""HTML -> text, section selection, and regex helpers used for cross-checks."""
import re
from datetime import datetime

import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

NUM = r"(\d{1,3}(?:,\d{3})+|\d{4,})"   # 12,345,678 or 12345678


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    text = soup.get_text("\n")
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def paragraphs(text: str) -> list[str]:
    # filings often break lines mid-sentence; join single newlines
    paras = [re.sub(r"\s*\n\s*", " ", p).strip() for p in text.split("\n\n")]
    return [p for p in paras if len(p) > 40]


def to_num(s: str) -> float:
    return float(s.replace(",", ""))


# ---------------------------------------------------------------- 8-K ---

def section_507(text: str) -> str:
    """Item 5.07 plus any paragraph that mentions redemptions/trust."""
    m = re.search(r"Item\s*5\.07", text, re.I)
    body = text[m.start():] if m else text
    end = re.search(r"Item\s*9\.01|SIGNATURES?\b", body[200:], re.I)
    core = body[: end.start() + 200] if end else body
    extra = [p for p in paragraphs(text)
             if re.search(r"redeem|redemption|trust account", p, re.I) and p not in core]
    return (core + "\n\n" + "\n\n".join(extra)).strip()


BC_PHRASES = [r"business combination proposal", r"merger proposal",
              r"approve (?:and adopt )?the (?:business combination|merger) agreement",
              r"approve the business combination\b"]
EXT_PHRASES = [r"extension (?:amendment )?proposal", r"extension amendment",
               r"extend the (?:date|deadline|period|time)", r"extended date",
               r"charter amendment proposal"]


def guess_event_type(text: str) -> str:
    t = text.lower()
    if any(re.search(p, t) for p in BC_PHRASES):
        return "business_combination"
    if any(re.search(p, t) for p in EXT_PHRASES):
        return "extension"
    return "unknown"


MONTH_DATE = r"((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4})"


def guess_vote_date(text: str) -> str | None:
    m = re.search(MONTH_DATE + r"[^.]{0,250}?(?:special|annual|extraordinary general|general) meeting",
                  text, re.I | re.S)
    if not m:
        m = re.search(r"(?:special|annual|extraordinary general) meeting[^.]{0,120}?on\s+" + MONTH_DATE,
                      text, re.I | re.S)
    if not m:
        return None
    try:
        return datetime.strptime(re.sub(r"\s+", " ", m.group(1)), "%B %d, %Y").date().isoformat()
    except ValueError:
        return None


REDEEMED_PATTERNS = [
    NUM + r"\s+(?:[\w’'\-]+\s+){0,12}?(?:shares|Public Shares)[^.]{0,250}?"
          r"(?:exercised their right|elected to redeem|exercised (?:their|the) (?:redemption )?right|"
          r"tendered (?:their shares )?for redemption|validly tendered|were redeemed|properly exercised)",
    r"(?:redemption|redeem) of (?:an aggregate of )?" + NUM + r"\s+(?:[\w’'\-]+\s+){0,6}?shares",
]
REMAINING_PATTERNS = [
    NUM + r"\s+(?:[\w’'\-]+\s+){0,8}?(?:shares|Public Shares)[^.]{0,120}?remain(?:s|ing)?\s+(?:issued and\s+)?outstanding",
    r"leav(?:e|es|ing)\s+(?:approximately\s+)?" + NUM + r"\s+(?:[\w’'\-]+\s+){0,6}?(?:shares|Public Shares)",
]


def regex_redemptions(text: str) -> dict:
    """Best-effort regex read of shares redeemed / remaining. None if not found."""
    out = {"rx_shares_redeemed": None, "rx_public_shares_after": None, "rx_redemption_pct": None}
    flat = re.sub(r"\s+", " ", text)
    for p in REDEEMED_PATTERNS:
        m = re.search(p, flat, re.I)
        if m:
            out["rx_shares_redeemed"] = to_num(m.group(1))
            break
    for p in REMAINING_PATTERNS:
        m = re.search(p, flat, re.I)
        if m:
            out["rx_public_shares_after"] = to_num(m.group(1))
            break
    r, a = out["rx_shares_redeemed"], out["rx_public_shares_after"]
    if r and a is not None and r + a > 0:
        out["rx_redemption_pct"] = r / (r + a)
    return out


# -------------------------------------------------------------- proxy ---

PROXY_KEYWORDS = {
    r"per (?:public )?share": 1, r"trust account": 2, r"minimum cash|available closing cash|minimum available cash": 4,
    r"\bPIPE\b|subscription agreement|private placement investment": 3,
    r"non-redemption|forward purchase|backstop": 4,
    r"initial public offering": 1, r"pre-money|equity value|enterprise value": 2,
    r"forfeit|sponsor (?:has agreed|will) (?:contribute|deposit|loan)|contribution": 2,
    r"closing (?:sale |trading )?price|last reported (?:sale|closing) price": 4,
    r"extension": 1, r"record date": 2, r"shares (?:of .{0,40})?(?:issued and )?outstanding": 2,
}


def select_proxy_text(text: str, max_chars: int) -> str:
    """Keep the highest-scoring paragraphs (in document order) up to max_chars."""
    scored = []
    for i, p in enumerate(paragraphs(text)):
        p = p[:2000]
        s = sum(w for pat, w in PROXY_KEYWORDS.items() if re.search(pat, p, re.I))
        if s >= 3 and re.search(r"\d", p):
            scored.append((s, i, p))
    keep, total = [], 0
    for s, i, p in sorted(scored, key=lambda x: -x[0]):
        if p in (k[1] for k in keep):
            continue
        if total + len(p) > max_chars:
            continue
        keep.append((i, p))
        total += len(p)
    return "\n\n".join(p for _, p in sorted(keep))
