"""Price tests (preliminary: Yahoo prices, survivor-biased coverage).

H1  Does the share price just before the redemption deadline, relative to trust, line up with
    redemptions? (Klausner et al.; Gahng, Ritter & Zhang: holders redeem when trust > price.)
ES  Event study: do share / warrant returns after the vote-result 8-K respond to the
    redemption surprise = actual - walk-forward predicted redemption (ridge, core features)?
Writes results/event_study.md.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

import model
from config import DATASET_CSV, RESULTS
from prices import PRICES_CSV

DEADLINE_LAG = 2            # redemption deadline is typically two business days before the meeting
WINDOWS = [1, 5, 20]        # CAR over [0, +h] trading days, day 0 = 8-K filing date
EXPECTATION = "pred_Ridge (core)"
# units = one share + a fraction of a warrant, so they partly carry the warrant reaction
SECURITIES = ("share", "unit", "warrant")


def series(prices, adsh, security):
    s = prices[(prices.adsh == adsh) & (prices.security == security)]
    return s.set_index("date").close.sort_index()


def deadline_price_test(df, prices) -> list[str]:
    rows = []
    for _, ev in df.iterrows():
        s = series(prices, ev.adsh, "share")
        pre = s[s.index < ev.vote_date]
        if len(pre) <= DEADLINE_LAG:
            continue
        px = pre.iloc[-1 - DEADLINE_LAG]
        rows.append({"adsh": ev.adsh, "redemption_pct": ev.redemption_pct,
                     "prem_trust": px / ev.p_trust_per_share - 1 if ev.p_trust_per_share > 0 else np.nan,
                     "prem_redemption_px": px / ev.v_redemption_price_per_share - 1
                     if ev.v_redemption_price_per_share > 0 else np.nan})
    h = pd.DataFrame(rows)
    out = ["## H1: share price two trading days before the vote vs. trust value", ""]
    for col, label in [("prem_trust", "price ÷ trust per share (proxy) − 1, known before the vote"),
                       ("prem_redemption_px", "price ÷ final redemption price (8-K) − 1, diagnostic only")]:
        x = h[[col, "redemption_pct"]].dropna()
        if len(x) < 10:
            out += [f"- {label}: too few rows ({len(x)})"]
            continue
        rho = x.corr(method="spearman").iloc[0, 1]
        b = pd.cut(x[col], [-np.inf, -0.005, 0.005, np.inf], labels=["below (< -0.5%)", "at (±0.5%)", "above (> +0.5%)"])
        tab = x.groupby(b, observed=True).redemption_pct.agg(["count", "median"])
        tab["median"] = (100 * tab["median"]).round(1)
        out += [f"**{label}** (n = {len(x)}, Spearman with redemption % = {rho:+.2f})", "",
                tab.to_markdown(), ""]
    return out


def event_study(df, prices, preds) -> list[str]:
    ev = df.merge(preds[["adsh", EXPECTATION]], on="adsh")
    ev["surprise"] = ev.redemption_pct - ev[EXPECTATION]
    rows = []
    for _, e in ev.iterrows():
        for sec in SECURITIES:
            s = series(prices, e.adsh, sec)
            after = s[s.index >= e.file_date]
            before = s[s.index < e.file_date]
            if before.empty or after.empty:
                continue
            base = before.iloc[-1]
            for h in WINDOWS:
                if len(after) > h:
                    r = after.iloc[h] / base - 1
                    if sec == "share":                  # shares: subtract trust accretion ~ T-bill
                        r -= e.tbill_3m / 100 * (h + 1) / 252
                    rows.append({"adsh": e.adsh, "security": sec, "h": h, "car": r, "surprise": e.surprise,
                                 "is_bc": e.is_bc, "months_since_ipo": e.months_since_ipo})
    r = pd.DataFrame(rows)
    out = ["## Event study: returns after the vote-result 8-K vs. redemption surprise", "",
           f"Surprise = actual − walk-forward predicted redemption ({EXPECTATION}); only votes with an "
           "out-of-sample prediction (2023+). Shares: return minus T-bill accrual. Units and warrants: raw return "
           "(too few overlapping warrants for a basket benchmark; the regression intercept absorbs the mean). "
           "OLS with HC1 robust SEs; controls: merger dummy, months since IPO.", ""]
    res = []
    for sec in SECURITIES:
        for h in WINDOWS:
            x = r[(r.security == sec) & (r.h == h)].dropna()
            if len(x) < 15:
                res.append({"security": sec, "window": f"[0,+{h}]", "n": len(x)})
                continue
            x = x[x.car.between(x.car.quantile(0.01), x.car.quantile(0.99))]   # trim data errors
            m = smf.ols("car ~ surprise + is_bc + months_since_ipo", data=x).fit(cov_type="HC1")
            res.append({"security": sec, "window": f"[0,+{h}]", "n": int(m.nobs),
                        "mean CAR %": 100 * x.car.mean(), "b (surprise)": m.params["surprise"],
                        "t": m.tvalues["surprise"], "p": m.pvalues["surprise"]})
    out += [pd.DataFrame(res).round(3).to_markdown(index=False), "",
            "b is the change in CAR (as a fraction) per 1.0 of surprise (i.e. 100 pp more redemption than "
            "expected). Expected sign: negative for warrants and units.", ""]
    plot_scatter(r)
    return out


def plot_scatter(r: pd.DataFrame, h: int = 5):
    """CAR over [0,+h] against the redemption surprise, one panel per security with data."""
    secs = [s for s in SECURITIES if ((r.security == s) & (r.h == h)).sum() >= 5]
    if not secs:
        return
    fig, axes = plt.subplots(1, len(secs), figsize=(5.2 * len(secs), 4), squeeze=False)
    for ax, sec in zip(axes[0], secs):
        x = r[(r.security == sec) & (r.h == h)].dropna()
        x = x[x.car.between(x.car.quantile(0.01), x.car.quantile(0.99))]   # same sample as the regression
        ax.axhline(0, color="#666666", lw=1); ax.axvline(0, color="#666666", lw=1, ls="--")
        ax.scatter(100 * x.surprise, 100 * x.car, s=40, color="#257de0", edgecolor="white", linewidth=1.5)
        ax.set_title(f"{sec.capitalize()}s, n = {len(x)} (1%/99% trimmed, as in the regression)", color="#191919", loc="left", fontsize=11)
        ax.set_xlabel("Redemption surprise (actual − predicted, pp)", color="#666666")
        ax.set_ylabel(f"Return over [0,+{h}] trading days (%)", color="#666666")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("Returns after the vote-result 8-K vs. redemption surprise (Yahoo prices, preliminary)",
                 x=0.01, ha="left", color="#191919")
    fig.tight_layout()
    fig.savefig(RESULTS / "event_study.png", dpi=150)
    plt.close(fig)


DRIFT_DAYS = 20
PRE_DAYS = 10               # chart: trading days shown before the 8-K
GROUP_COLORS = {"below forecast": "#257de0", "above forecast": "#f47230"}
LEGS = [("leak", "deadline → day before 8-K (not tradable)"),
        ("reaction", "day before 8-K → day +1"),
        ("drift", "day +1 → day +20 (tradable)")]


def drift(df, prices, preds) -> list[str]:
    """Surprise drift measured from the redemption deadline, split into the move before the 8-K
    (the flow is often known early: a leak, not tradable), the disclosure reaction, and the drift
    after it (tradable, since the surprise is public)."""
    ev = df.merge(preds[["adsh", EXPECTATION]], on="adsh")
    ev["surprise"] = ev.redemption_pct - ev[EXPECTATION]
    # split by sign: the trade rule's ±MAE band leaves almost no events outside it on this sample
    ev["group"] = np.where(ev.surprise > 0, "above forecast", "below forecast")
    paths, legs = [], []
    for _, e in ev.iterrows():
        for sec in SECURITIES:
            s = series(prices, e.adsh, sec)
            pre_vote = s[s.index < e.vote_date]
            before, after = s[s.index < e.file_date], s[s.index >= e.file_date]
            # full window only (no composition drift); deadline must come before the 8-K
            if len(pre_vote) <= DEADLINE_LAG or before.empty or len(after) <= DRIFT_DAYS:
                continue
            deadline_day = pre_vote.index[-1 - DEADLINE_LAG]
            if deadline_day > before.index[-1]:
                continue
            base = s[deadline_day]
            window = s[(s.index >= deadline_day) & (s.index <= after.index[DRIFT_DAYS])] / base - 1
            if window.abs().max() > 1:                              # squeezes / broken series
                continue
            day0 = len(window) - DRIFT_DAYS - 1                      # position of the 8-K date
            paths += [{"security": sec, "group": e.group, "day": i - day0, "ret": r}
                      for i, r in enumerate(window) if i - day0 >= -PRE_DAYS]
            legs.append({"security": sec, "group": e.group, "surprise": e.surprise,
                         "leak": before.iloc[-1] / base - 1,
                         "reaction": after.iloc[1] / before.iloc[-1] - 1,
                         "drift": after.iloc[DRIFT_DAYS] / after.iloc[1] - 1})
    p, legs = pd.DataFrame(paths), pd.DataFrame(legs)
    out = ["## Surprise drift, from the redemption deadline", "",
           f"Day 0 of the measurement is the redemption deadline ({DEADLINE_LAG} trading days before the "
           "vote), because the redemption flow is often known before the 8-K. The return is split into "
           "three legs; only the last is tradable on the surprise. Groups: sign of the surprise "
           f"(actual − walk-forward forecast). Raw returns; events with a full {DRIFT_DAYS}-day window "
           "after the 8-K only; series moving more than 100% dropped as squeezes or data errors.", ""]
    tab = legs.groupby(["security", "group"])[[k for k, _ in LEGS]].median().mul(100).round(2)
    tab.insert(0, "n", legs.groupby(["security", "group"]).size())
    tab.columns = ["n"] + [f"{lbl} (median %)" for _, lbl in LEGS]
    out += [tab.to_markdown(), ""]
    res = []
    for sec in SECURITIES:
        x = legs[legs.security == sec]
        row = {"security": sec, "n": len(x)}
        for k, _ in LEGS:
            row[f"Spearman(surprise, {k})"] = (x[["surprise", k]].corr(method="spearman").iloc[0, 1]
                                               if len(x) >= 5 else np.nan)
        res.append(row)
    out += ["Does each leg line up with the surprise? Expected: negative for warrants and units. A "
            "negative leak with no drift would mean the market knew before the 8-K.", "",
            pd.DataFrame(res).round(2).to_markdown(index=False), ""]
    plot_drift(p)
    return out


def plot_drift(p: pd.DataFrame):
    secs = [s for s in SECURITIES if (p.security == s).any()]
    fig, axes = plt.subplots(1, len(secs), figsize=(5 * len(secs), 4), squeeze=False)
    for ax, sec in zip(axes[0], secs):
        ax.axhline(0, color="#666666", lw=1)
        ax.axvline(0, color="#666666", lw=1, ls="--")
        for g, c in GROUP_COLORS.items():
            x = p[(p.security == sec) & (p.group == g)]
            if x.empty:
                continue
            m = x.groupby("day").ret.median() * 100
            n = x[x.day == 0].shape[0]
            ax.plot(m.index, m.values, color=c, lw=2, label=f"{g} (n = {n})")
        ax.set_title(f"{sec.capitalize()}s", color="#191919", loc="left", fontsize=11)
        ax.set_xticks(range(-PRE_DAYS, DRIFT_DAYS + 1, 5))
        ax.set_xlabel("Trading days relative to the vote-result 8-K (dashed)", color="#666666")
        ax.set_ylabel("Median return since the deadline (%)", color="#666666")
        ax.legend(frameon=False, fontsize=8, labelcolor="#191919")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("Returns from the redemption deadline by surprise sign (free prices, preliminary)",
                 x=0.01, ha="left", color="#191919")
    fig.tight_layout()
    fig.savefig(RESULTS / "drift.png", dpi=150)
    plt.close(fig)


def main():
    df = model.build_features(pd.read_csv(DATASET_CSV))
    df = df[df.redemption_pct.notna()].copy()
    df["file_date"] = pd.to_datetime(df.file_date)
    prices = pd.read_csv(PRICES_CSV, parse_dates=["date"])
    preds = pd.read_csv(RESULTS / "walkforward_predictions.csv")
    cov = prices.groupby("security").adsh.nunique().to_dict()
    out = ["# Price tests (preliminary)", "",
           f"Prices: Yahoo Finance via the ticker on each 8-K cover, split adjustment undone, series "
           f"rejected if they do not look like a SPAC before the vote. Votes with usable prices: {cov} "
           f"of {len(df)}. Yahoo keeps mostly securities still trading, so coverage is survivor-biased "
           f"and thin for merger votes (tickers change at closing).", ""]
    out += deadline_price_test(df, prices)
    out += event_study(df, prices, preds)
    out += drift(df, prices, preds)
    (RESULTS / "event_study.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
