"""Step 3: predict redemption_pct from information public before the vote.

Time-based evaluation only (train on earlier votes, test on later ones).
Writes results/metrics.md, results/importance.csv and two PNG charts.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import DATASET_CSV, RAW, RESULTS

TEST_FRACTION = 0.30
# Core set chosen before seeing results: few features for ~80 rows.
CORE = ["is_bc", "months_since_ipo", "prior_redeemed_frac", "price_premium", "regime_180d"]
FULL = CORE + ["n_prior_votes", "log_trust_usd", "trust_per_share", "tbill_3m", "min_cash",
               "pipe_to_trust", "nra", "sponsor_incentives"]
FEATURES = FULL
REGIME_DAYS, REGIME_LAG_DAYS, REGIME_MIN_VOTES = 180, 7, 3
PRICE_MAX_AGE_DAYS = 120
COLORS = {"Baseline: type x year": "#f47230", "Ridge (core)": "#257de0", "Gradient boosting (core)": "#00b894"}
INK, INK2 = "#191919", "#666666"


def to01(s: pd.Series) -> pd.Series:
    return s.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # prefer the meeting date Claude read from the 8-K when it is plausible (<= 60 days before filing)
    llm_date = pd.to_datetime(df.v_meeting_date, errors="coerce")
    lag = (pd.to_datetime(df.file_date) - llm_date).dt.days
    df["vote_date"] = llm_date.where(lag.between(0, 60), pd.to_datetime(df.vote_date))
    df["year"] = df.vote_date.dt.year
    # the LLM's reading of the meeting type wins over the keyword guess
    df["etype"] = df.v_event_type.where(df.v_event_type.isin(["business_combination", "extension"]), df.event_type)
    df["is_bc"] = (df.etype == "business_combination").astype(float)
    df["months_since_ipo"] = (df.vote_date - pd.to_datetime(df.ipo_date)).dt.days / 30.44
    shares = df.p_public_shares_outstanding.fillna(df.v_public_shares_before)
    df["prior_redeemed_frac"] = (1 - shares / df.p_ipo_public_shares).clip(0, 1)
    df["log_trust_usd"] = np.log(shares * df.p_trust_per_share)
    df["trust_per_share"] = df.p_trust_per_share
    df["min_cash"] = to01(df.p_minimum_cash_condition)
    df["pipe_to_trust"] = (df.p_pipe_size_usd / (shares * df.p_trust_per_share)).clip(upper=5)
    df["nra"] = to01(df.p_non_redemption_agreements)
    df["sponsor_incentives"] = to01(df.p_sponsor_incentives)
    # price vs trust, from the closing price the proxy states (only if dated shortly before the vote)
    px_date = pd.to_datetime(df.p_share_price_date, errors="coerce")
    age = (df.vote_date - px_date).dt.days
    fresh = age.between(0, PRICE_MAX_AGE_DAYS) & (df.p_share_price_stated > 0)
    df["price_premium"] = (df.p_share_price_stated / df.p_trust_per_share - 1).where(fresh).clip(-0.5, 0.5)
    tb = pd.read_csv(RAW / "DTB3.csv", parse_dates=["observation_date"], na_values=".").dropna()
    tb = tb.rename(columns={"observation_date": "vote_date", "DTB3": "tbill_3m"})
    df = pd.merge_asof(df.sort_values("vote_date"), tb, on="vote_date")
    return df


def add_regime(df: pd.DataFrame) -> pd.DataFrame:
    """Median redemption at other votes in this sample over the prior 180 days, ending a week
    before the vote (results are public in 8-Ks within days). Uses only earlier outcomes."""
    vals = []
    for d in df.vote_date:
        lo, hi = d - pd.Timedelta(days=REGIME_DAYS), d - pd.Timedelta(days=REGIME_LAG_DAYS)
        past = df.redemption_pct[(df.vote_date >= lo) & (df.vote_date < hi)]
        vals.append(past.median() if len(past) >= REGIME_MIN_VOTES else np.nan)
    return df.assign(regime_180d=vals)


def type_year_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    cell = train.groupby(["etype", "year"]).redemption_pct.mean()
    by_type = train.groupby("etype").redemption_pct.mean()
    overall = train.redemption_pct.mean()
    return np.array([cell.get((t, y), by_type.get(t, overall)) for t, y in zip(test.etype, test.year)])


def models():
    ridge = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                          RidgeCV(alphas=np.logspace(-2, 3, 20)))
    gbm = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200,
                                        min_samples_leaf=8, random_state=0)
    return {"Ridge": ridge, "Gradient boosting": gbm}


def evaluate(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, dict, dict]:
    y = test.redemption_pct.values
    preds = {"Baseline: overall mean": np.full(len(test), train.redemption_pct.mean()),
             "Baseline: type x year": type_year_baseline(train, test)}
    fitted = {}
    for fs_name, fs in [("core", CORE), ("full", FULL)]:
        for name, m in models().items():
            key = f"{name} ({fs_name})"
            m.fit(train[fs], train.redemption_pct)
            preds[key] = np.clip(m.predict(test[fs]), 0, 1)
            fitted[key] = m
    yt = pd.Series(y)
    scores = {k: {"MAE (pp)": 100 * mean_absolute_error(y, p), "R2": r2_score(y, p),
                  "Rank corr": yt.corr(pd.Series(p), method="spearman") if np.std(p) > 0 else np.nan}
              for k, p in preds.items()}
    return scores, preds, fitted


def pooled_walk_forward(df: pd.DataFrame, n_boot: int = 2000, save: bool = True):
    """Pool every walk-forward test prediction; bootstrap the MAE gain over the mean baseline."""
    ys, preds, ids = [], {}, []
    for yr in sorted(df.year.unique())[1:]:
        tr, te = df[df.year < yr], df[df.year == yr]
        if len(tr) < 20 or len(te) < 5:
            continue
        _, p, _ = evaluate(tr, te)
        ys.append(te.redemption_pct.values)
        ids.append(te.adsh.values)
        for k, v in p.items():
            preds.setdefault(k, []).append(v)
    y = np.concatenate(ys)
    # per-vote out-of-sample predictions: the "expected" redemption for the event study
    if save:
        pd.DataFrame({"adsh": np.concatenate(ids), "actual": y,
                      **{f"pred_{k}": np.concatenate(v) for k, v in preds.items()}}
                     ).to_csv(RESULTS / "walkforward_predictions.csv", index=False)
    base_err = np.abs(np.concatenate(preds["Baseline: overall mean"]) - y)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    rows = []
    for k, v in preds.items():
        p = np.concatenate(v)
        err = np.abs(p - y)
        gain = (base_err - err)[idx].mean(axis=1) * 100      # pp of MAE saved vs mean baseline
        rows.append({"model": k, "MAE (pp)": 100 * err.mean(),
                     "Rank corr": pd.Series(y).corr(pd.Series(p), method="spearman") if np.std(p) > 0 else np.nan,
                     "MAE gain vs mean (pp)": gain.mean(),
                     "95% CI low": np.percentile(gain, 2.5), "95% CI high": np.percentile(gain, 97.5)})
    table = pd.DataFrame(rows)
    lines = [f"## Walk-forward pooled ({len(y)} test votes, {min(df.year) + 1}-{max(df.year)})", "",
             "Gain = mean-baseline MAE minus model MAE; CI from 2,000 bootstrap resamples of test votes.", "",
             table.round(2).to_markdown(index=False), ""]
    return lines, table, len(y)


AGE_BINS, AGE_LABELS = [0, 18, 30, 200], ["< 18 months", "18-30 months", "> 30 months"]


def plot_headline(table: pd.DataFrame, n_test: int, df: pd.DataFrame, path):
    """Left: walk-forward MAE gain vs the mean baseline (95% CI). Right: redemption by SPAC age."""
    blue = "#257de0"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    t = table[table.model != "Baseline: overall mean"].iloc[::-1]
    yy = np.arange(len(t))
    a1.axvline(0, color=INK2, lw=1, ls="--")
    a1.hlines(yy, t["95% CI low"], t["95% CI high"], color=blue, lw=2)
    a1.scatter(t["MAE gain vs mean (pp)"], yy, s=64, color=blue, edgecolor="white", linewidth=2, zorder=3)
    for yi, g in zip(yy, t["MAE gain vs mean (pp)"]):
        a1.annotate(f"{g:+.1f}", (g, yi), xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=9, color=INK)
    a1.set_yticks(yy, t.model)
    a1.set_ylim(-0.6, len(t) - 0.4)
    a1.set_xlabel("MAE saved vs. historical mean (pp); bar = 95% CI; right of dashed = better", color=INK2)
    a1.set_title(f"Walk-forward out of sample ({n_test} test votes)", color=INK, loc="left", fontsize=11)
    age = pd.cut(df.months_since_ipo, AGE_BINS, labels=AGE_LABELS)
    g = df.groupby(age, observed=True).redemption_pct.agg(["median", "count"])
    a2.bar(range(len(g)), 100 * g["median"], color=blue, width=0.6)
    for i, (m, n) in enumerate(zip(g["median"], g["count"])):
        a2.annotate(f"{100 * m:.0f}%  (n={n})", (i, 100 * m), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=9, color=INK)
    a2.set_xticks(range(len(g)), [f"{lbl}\nsince IPO" for lbl in g.index])
    a2.set_ylabel("Median redemption at the vote (%)", color=INK2)
    a2.set_ylim(0, 100)
    a2.set_title("Median redemption by SPAC age (in-sample)", color=INK, loc="left", fontsize=11)
    for ax in (a1, a2):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2)
    a1.grid(axis="x", color="#e6e6e6", lw=0.8); a1.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def complete_case_check(df: pd.DataFrame) -> list[str]:
    """Robustness only: the same walk-forward on votes with all core features present
    (no imputation). Reported next to the main result with the subset's composition,
    because which votes have complete data is not random."""
    sub = df.dropna(subset=CORE)
    comp = pd.DataFrame({
        "full sample": [len(df), df.is_bc.mean(), df.months_since_ipo.median(), df.redemption_pct.median(),
                        df.year.min(), df.year.max()],
        "complete-case subset": [len(sub), sub.is_bc.mean(), sub.months_since_ipo.median(),
                                 sub.redemption_pct.median(), sub.year.min(), sub.year.max()]},
        index=["votes", "share merger votes", "median months since IPO", "median redemption",
               "first year", "last year"])
    out = ["## Robustness: complete-case subset (all 5 core features present, no imputation)", "",
           "Not the headline: votes with complete data are a selected group (see composition).", "",
           comp.round(2).to_markdown(), "",
           "Votes per year in subset: " + str(sub.year.value_counts().sort_index().to_dict()), ""]
    lines, _, n_test = pooled_walk_forward(sub, save=False)
    return out + [f"Walk-forward on the subset, pooled ({n_test} test votes):"] + lines[1:]


def plot_pred_vs_actual(test, preds, path):
    names = list(COLORS)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True, sharey=True)
    for ax, name in zip(axes, names):
        ax.plot([0, 100], [0, 100], color=INK2, lw=1, ls="--", zorder=1)
        ax.scatter(100 * test.redemption_pct, 100 * preds[name], s=36, color=COLORS[name],
                   edgecolor="white", linewidth=1.5, zorder=2)
        mae = 100 * mean_absolute_error(test.redemption_pct, preds[name])
        ax.set_title(f"{name}\nMAE {mae:.1f} pp", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Actual redemption %", color=INK2)
        ax.set_xlim(0, 102); ax.set_ylim(0, 102)
        ax.grid(color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2)
    axes[0].set_ylabel("Predicted redemption %", color=INK2)
    fig.suptitle(f"Out-of-sample predictions, later {len(test)} votes (dashed = perfect)",
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(imp: pd.DataFrame, path):
    imp = imp.sort_values("importance_mae_pp")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(imp.feature, imp.importance_mae_pp, xerr=imp["std"], color="#257de0",
            height=0.6, error_kw={"ecolor": INK2, "lw": 1})
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("Increase in test MAE when feature is shuffled (pp)", color=INK2)
    ax.set_title("Gradient boosting (core features): permutation importance, test set", color=INK, loc="left", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    raw = pd.read_csv(DATASET_CSV)
    df = build_features(raw)
    df = df[df.redemption_pct.notna()].sort_values("vote_date").reset_index(drop=True)
    df = add_regime(df)
    print(f"usable events: {len(df)} (of {len(raw)})")
    out = ["## Data", "", f"Usable events: {len(df)} of {len(raw)} extracted "
           f"({df.vote_date.min():%Y-%m-%d} to {df.vote_date.max():%Y-%m-%d}).", ""]

    desc = df.groupby(["year", "etype"]).redemption_pct.agg(["count", "mean", "median"])
    desc[["mean", "median"]] *= 100
    out += ["Redemption % by year and event type:", "", desc.round(1).to_markdown(), ""]
    out += ["Feature coverage (share of rows non-missing):", "",
            df[FEATURES].notna().mean().round(2).to_frame("coverage").to_markdown(), ""]

    # --- single time split ---
    cut = int(len(df) * (1 - TEST_FRACTION))
    train, test = df.iloc[:cut], df.iloc[cut:]
    scores, preds, fitted = evaluate(train, test)
    split_note = (f"Train: {len(train)} votes to {train.vote_date.max():%Y-%m-%d}; "
                  f"test: {len(test)} votes from {test.vote_date.min():%Y-%m-%d}.")
    out += ["## Time split", "", split_note, "", pd.DataFrame(scores).T.round(3).to_markdown(), ""]
    print(split_note); print(pd.DataFrame(scores).T.round(3))

    # --- walk-forward by year: train on all earlier years, test on the next ---
    wf = []
    for yr in sorted(df.year.unique())[1:]:
        tr, te = df[df.year < yr], df[df.year == yr]
        if len(tr) < 20 or len(te) < 5:
            continue
        s, _, _ = evaluate(tr, te)
        wf.append({"test_year": yr, "n_train": len(tr), "n_test": len(te),
                   **{f"{k} MAE": v["MAE (pp)"] for k, v in s.items()}})
    if wf:
        out += ["## Walk-forward by year (MAE, pp)", "", pd.DataFrame(wf).round(1).to_markdown(index=False), ""]
        lines, pooled, n_pooled = pooled_walk_forward(df)
        out += lines
        plot_headline(pooled, n_pooled, df, RESULTS / "headline.png")
        out += complete_case_check(df)

    # --- interpretation ---
    ridge = fitted["Ridge (core)"]
    names = ridge[:-1].get_feature_names_out(CORE)
    coefs = pd.Series(ridge[-1].coef_, index=names).sort_values(key=abs, ascending=False)
    out += ["## Ridge (core) coefficients (standardized, effect on redemption fraction per 1 SD)", "",
            coefs.round(3).to_frame("coef").to_markdown(), ""]
    pi = permutation_importance(fitted["Gradient boosting (core)"], test[CORE], test.redemption_pct,
                                scoring="neg_mean_absolute_error", n_repeats=30, random_state=0)
    imp = pd.DataFrame({"feature": CORE, "importance_mae_pp": 100 * pi.importances_mean,
                        "std": 100 * pi.importances_std})
    imp.to_csv(RESULTS / "importance.csv", index=False)
    out += ["## Gradient boosting (core) permutation importance (test MAE increase, pp)", "",
            imp.sort_values("importance_mae_pp", ascending=False).round(2).to_markdown(index=False), ""]

    plot_pred_vs_actual(test, preds, RESULTS / "pred_vs_actual.png")
    plot_importance(imp, RESULTS / "importance.png")
    test.assign(**{f"pred_{k}": v for k, v in preds.items()})[
        ["vote_date", "company", "etype", "redemption_pct"] + [f"pred_{k}" for k in preds]
    ].to_csv(RESULTS / "test_predictions.csv", index=False)
    (RESULTS / "metrics.md").write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {RESULTS / 'metrics.md'}")


if __name__ == "__main__":
    main()
