"""Two pre-vote checks (preliminary: Yahoo share prices, survivor-biased coverage).

A. Buy below trust and redeem: N trading days before the vote, buy the share if its price is
   below trust per share from the proxy (known in advance); the payoff is the redemption price
   per share reported in the 8-K. Warrants/rights kept "for free" are not counted.
B. Minimum-cash flag: for merger votes, does the walk-forward forecast say cash left in trust
   falls below the deal's minimum cash amount more accurately than the historical mean does?
Writes results/pre_vote_backtest.md.
"""
import pandas as pd

import model
from config import DATASET_CSV, RESULTS
from prices import PRICES_CSV

HOLD_DAYS_AFTER_VOTE = 5            # rough time for the redemption cash to arrive
ENTRY_LAGS = [5, 20]                # trading days before the vote
PLAUSIBLE_TRUST = (9, 13)           # $/share; outside this the extraction is wrong
FORECASTS = ["pred_Ridge (core)", "pred_Baseline: overall mean"]


def below_trust(df, prices) -> list[str]:
    shares = prices[prices.security == "share"]
    rows = []
    for _, e in df.iterrows():
        s = shares[shares.adsh == e.adsh].set_index("date").close.sort_index()
        pre = s[s.index < e.vote_date]
        if not (e.v_redemption_price_per_share > 0):
            continue
        for n in ENTRY_LAGS:
            if len(pre) < n:
                continue
            px, day = pre.iloc[-n], pre.index[-n]
            days = (e.vote_date - day).days + HOLD_DAYS_AFTER_VOTE
            ret = e.v_redemption_price_per_share / px - 1
            rows.append({"N": n, "company": e.company, "entry": px, "trust": e.p_trust_per_share,
                         "payoff": e.v_redemption_price_per_share, "ret": ret, "days": days,
                         "ann": (1 + ret) ** (365 / days) - 1, "tbill": e.tbill_3m / 100})
    r = pd.DataFrame(rows)
    out = ["## A. Buy below trust, redeem at the vote", "",
           "Entry N trading days before the vote if price < trust per share (proxy); payoff = "
           "redemption price per share (8-K). Free warrants/rights not counted. Trust per share "
           f"outside ${PLAUSIBLE_TRUST[0]}–{PLAUSIBLE_TRUST[1]} treated as an extraction error.", ""]
    res = []
    for n, g in r.groupby("N"):
        sig = g[(g.entry < g.trust) & g.trust.between(*PLAUSIBLE_TRUST)]
        res.append({"N": n, "votes priced": len(g), "mean return, all": 100 * g.ret.mean(),
                    "trades (price < trust)": len(sig), "winners": int((sig.ret > 0).sum()),
                    "mean return %": 100 * sig.ret.mean(), "worst %": 100 * sig.ret.min(),
                    "median annualized %": 100 * sig.ann.median(),
                    "median T-bill %": 100 * g.tbill.median()})
    out += [pd.DataFrame(res).round(2).to_markdown(index=False), ""]
    return out


def min_cash_flag(df, preds) -> list[str]:
    d = df.merge(preds[["adsh"] + FORECASTS], on="adsh")
    d = d[(d.etype == "business_combination") & (d.p_minimum_cash_amount_usd > 0)
          & d.p_trust_per_share.between(*PLAUSIBLE_TRUST)]
    shares = d.v_public_shares_before.fillna(d.p_public_shares_outstanding)
    d["trust_usd"] = shares * d.p_trust_per_share
    d = d[d.trust_usd > 0]
    actual = (1 - d.redemption_pct) * d.trust_usd < d.p_minimum_cash_amount_usd
    out = ["## B. Does the forecast flag minimum-cash shortfalls?", "",
           f"Merger votes with a minimum cash amount and an out-of-sample forecast: {len(d)}; "
           f"actual shortfalls (cash left in trust < minimum, ignoring PIPE and waivers): {int(actual.sum())}.", ""]
    res = []
    for col in FORECASTS:
        flag = (1 - d[col]) * d.trust_usd < d.p_minimum_cash_amount_usd
        res.append({"forecast": col.replace("pred_", ""), "flagged": int(flag.sum()),
                    "accuracy": (flag == actual).mean()})
    out += [pd.DataFrame(res).round(2).to_markdown(index=False), "",
            "Crude: the minimum usually counts PIPE money and can be waived, and for many deals it "
            "exceeds the whole trust, so a shortfall is often certain before any forecast.", ""]
    return out


def main():
    df = model.build_features(pd.read_csv(DATASET_CSV))
    df = df[df.redemption_pct.notna()].copy()
    prices = pd.read_csv(PRICES_CSV, parse_dates=["date"])
    preds = pd.read_csv(RESULTS / "walkforward_predictions.csv")
    out = ["# Pre-vote checks (preliminary)", ""] + below_trust(df, prices) + min_cash_flag(df, preds)
    (RESULTS / "pre_vote_backtest.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
