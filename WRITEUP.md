# Predicting SPAC redemptions before the vote: one-page summary

**Question.** Can the redemption rate at a SPAC vote (de-SPAC merger or deadline
extension) be predicted from what is public before the vote?

**Data.** 275 SPAC vote-result 8-Ks (Item 5.07) from EDGAR, 2022–2026, each paired with the
last proxy before the vote (and, if needed, the last 10-Q/10-K cover). Claude Haiku 5.5
extracted vote results, deal terms and the proxy's stated share price into fixed schemas;
Sonnet 5.5 handled the hard cases. API spend across all runs was $1.15. Claude and a regex
cross-check agree on shares redeemed in 230 of 233 usable rows. 233 events have a usable
redemption rate (shares redeemed ÷ public shares just before the vote).

**Findings.**

1. **No reliable edge from filings alone.** In walk-forward tests (191 test votes,
   2023–2026), the best model, ridge on 13 features, had MAE 29.1 pp against 30.7 for the
   historical mean: a 1.6 pp gain, 95% interval −0.7 to 3.9. On my first 93 votes the gain
   was 3.3 pp; I tripled the sample to check it, and it shrank to a level that is not
   distinguishable from zero. Ridge does better from 2024 on, once it has about 100 or more training votes.
   On the 81 votes with no missing core features, the gain is larger (3.6 pp, interval 0.6 to
   6.8, 49 test votes): a hint that missing data, not the features, is the bottleneck, but a
   small, post-hoc check, so not a headline.
2. **SPAC age is the clearest signal, and it held up.** Median redemption was 67.8% within 18
   months of IPO and 28.6% beyond 30 months (82 votes); 72.6% at a SPAC's first vote and
   25.2% after three or more. The shareholders left after several extensions tend to stay.
3. **Price vs. trust, as stated in the proxy, did not help; price at the deadline may.** Proxy
   prices are weeks old and within about 1% of trust. Free Yahoo prices exist for only 26 votes;
   on those, price two days before the vote vs. trust correlates −0.32 with redemptions (n = 25),
   and −0.41 against the final redemption price (n = 22). The expected direction, too few votes.
4. **The regime moved.** Median redemption fell from about 80% in 2022 to 24–36% in 2025;
   models trained on earlier years over-predict recent votes.

**Context from the research.** Klausner, Ohlrogge & Ruan report median redemptions of 73%
(2019–mid-2020), 0% in the 2020–21 bubble (when share prices were inflated) and 68% in late
2021; Gahng, Ritter & Zhang (RFS 2023) treat redemption as a money-back option that holders
exercise when trust value exceeds the price. Both point to price at the deadline as the
missing input. Scott & Gulliver (2024) and Wei (2025) find that redemption levels predict
post-merger performance, which is why the surprise below should move prices. I did not find
published empirical work on non-redemption agreements.

**From forecast to event study (built; run only on a thin free sample).** This mirrors my AnaChart
capstone (analyst recommendations → post-recommendation drift, Bayesian ridge, event-study
horizon selection). Here the forecast is the *expectation* and the vote-result 8-K is the
*event*.
- Surprise_i = actual − predicted redemption, using only walk-forward predictions.
- Event day 0 = 8-K filing date. Windows [0, +1], [0, +5] and [0, +20], with the horizon
  chosen on early years and held fixed for later ones.
- Abnormal return: for shares, the return minus trust accretion (≈ T-bill); for
  warrants/rights, the return minus an equal-weighted basket of other SPAC warrants.
- Test: CAR_i = a + b · surprise_i + controls (event type, months since IPO). Expected:
  b < 0 for warrants (higher redemptions → higher deal-failure risk, smaller float, and per
  the research a weaker post-merger outlook).
- Preliminary run on Yahoo prices (shares 20 votes, units 19): no detectable reaction (t from
  −0.3 to 1.6). That is expected for shares and units, which are anchored to trust cash before
  closing; warrants carry the deal-completion bet and are where the surprise should show.
- Warrants: only 4 still-listed warrants have free history (nasdaq.com, 2026 extensions), too
  few to test. All four had positive surprises and three fell afterwards (Launch One, +39 pp:
  −25% over 20 days). The cleanest negative-surprise case is a unit: Yotta (−38 pp), +6.0% over
  20 days while its share rose 1.6%. Illustrative only. The code is ready for CRSP (WRDS) or
  Bloomberg prices; `data/price_request.csv` lists the vote-time tickers and dates to pull.

**Pre-vote checks** (`results/pre_vote_backtest.md`, same thin price sample).
- Buying shares below trust 20 trading days before the vote and redeeming won 11 of 11 times,
  but earned a median 4.21% annualized against a 4.06% T-bill: a cash substitute, not
  alpha. (Buying units instead would add the warrant as a free option; not tested.)
- The forecast flagged minimum-cash shortfalls no better than the historical mean (78% vs 81%
  correct on 27 merger votes). So any edge has to come from the surprise, i.e. from warrants.

**From forecast to trade** (detail in `TRADE.md`; proposed rules, mostly not backtested).
1. **Redemption surprise → warrants:** buy after surprises well below forecast, sell or avoid
   after ones well above, ignore small ones; exit within 5–20 trading days.
2. **Non-redemption / forward-purchase capital:** estimate redemptions without the agreement,
   compare expected cash left with the minimum cash condition, and require more founder-share
   compensation per dollar where expected redemptions are high. Finding 2 is usable even without
   a model: a vote 12 months after IPO carries very different redemption risk from a late
   extension 36 months in.
3. **Minimum-cash break:** avoid warrants that still price completion when expected
   redemptions break the condition.
4. **Shares below trust:** buy and redeem at the vote (checked above: about the T-bill rate).
5. **Post-merger dilution** (from the literature, not tested here): high redemptions and low net
   cash per share predict weak de-SPAC returns; avoid, or short where borrow allows.

**What would make me wrong.**
- Price just before the deadline explains most of the variation, making filing-based
  features redundant with the market (the most likely outcome, given finding 1).
- Warrants ignore the surprise on a full sample, or bid-ask spreads on $0.10–0.20 warrants
  eat the edge.
- Late-disclosed non-redemption agreements drive outcomes, so a proxy-based estimate is
  stale by vote day.
- The age pattern is a selection effect (SPACs that survive to 30 months already have
  committed holders), so it describes outcomes without helping price new deals.
- The post-2024 market (SPAC rules effective 1 July 2024, low redemptions) keeps changing.
- The hand-checked extraction error rate is high, or the 42 dropped events differ
  systematically.

**Next steps.** Daily prices to the redemption deadline from CRSP or Bloomberg, then the
event study above; failing that, record warrant prices daily from now on for SPACs with
upcoming votes (free, survivor-free, and doubles as a paper-trading log); read 8-K/425 filings between proxy and vote for non-redemption
agreements; replace keyword excerpts with section-aware parsing to stabilise extraction.
