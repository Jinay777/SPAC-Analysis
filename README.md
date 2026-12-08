# SPAC redemption predictor

**Question.** At a SPAC shareholder vote (de-SPAC merger vote or deadline-extension
vote), can the redemption rate be predicted from information public before the vote?

**Short answer: not reliably, from filings alone.** On 233 votes, no model beat the
historical mean by a margin distinguishable from zero in walk-forward tests. An earlier
run on 93 votes showed a 3.3 pp gain; when I tripled the sample to check it, the gain shrank
to 0.7–1.6 pp with intervals that include zero. One pattern is strong and stable: older
SPACs see far lower redemptions (median 67.8% within 18 months of IPO, 28.6% beyond 30).

![Walk-forward gains and redemption by SPAC age](results/headline.png)

## Data

- **Events:** 8-K filings with Item 5.07 (vote results) found through EDGAR full-text
  search, 2022–2026, kept only if the text mentions a trust account (SPAC filings).
  No SIC filter: EDGAR shows a filer's *current* SIC, so SPACs that completed a merger no
  longer show 6770 and would be dropped. Random sample of up to 36 merger and 36 extension
  votes per year; merger votes ran out first, giving 275 events (95 merger, 180 extension).
- **Pre-vote facts:** the last proxy (DEF 14A / DEFM14A / DEFR14A / 424B3) filed in the
  200 days before the 8-K; the SPAC's filing history (IPO date, earlier votes); the last
  10-Q/10-K cover page, used only when no other share count exists.
- **Rates:** 3-month T-bill (FRED DTB3).
- **Usable:** 233 of 275 events have a redemption rate (66 merger, 167 extension), votes
  2022-02-08 to 2026-11-25. The other 42 lack a share count to divide by.

**Target:** `redemption_pct` = shares redeemed at this vote ÷ public shares outstanding
just before it, the *marginal* rate for that vote rather than cumulative since IPO.
Denominator source: 8-K (140), proxy record date (68), 10-Q/10-K cover (22), stated % (3).
A cover count is rejected if another vote happened between its date and this vote.

## Method

1. `src/fetch_events.py`: EDGAR search, sampling, proxy lookup (cached, rate-limited,
   User-Agent from env).
2. `src/extract.py`: Claude Haiku 5.5 reads each 8-K vote section, a keyword-selected
   excerpt of the proxy (≤ 40k characters) and, where needed, a 10-Q/10-K cover page
   into Pydantic schemas (structured JSON output). Claude Sonnet 5.5 is called only when
   Haiku fails or returns nothing useful. Every call is logged to `data/extractions.jsonl`
   and reused on re-runs. A regex reading of the 8-K cross-checks shares redeemed.
3. `src/model.py`: baselines (historical mean; mean by event type × year), ridge
   regression and gradient boosting on two feature sets fixed before testing:
   - **core** (5): merger vs extension, months since IPO, share of IPO shares already
     redeemed, share price ÷ trust − 1 (closing price stated in the proxy, used only if
     dated ≤ 120 days before the vote), and the median redemption at other sample votes in
     the prior 180 days (ending 7 days before the vote);
   - **full** (13): core plus earlier-vote count, trust size, trust per share, T-bill,
     minimum cash condition, PIPE ÷ trust, non-redemption agreement, sponsor incentives.

   Evaluation is time-based only: (a) walk-forward, the main test: train on all earlier
   years, test on the next, pooled over every test year, with a bootstrap interval on the
   error saved versus the mean baseline; (b) a single split: train on the earliest 70% of
   votes, test on the latest 30%.
4. `src/prices.py` + `src/event_study.py` (preliminary): read each SPAC's tickers *at the time
   of the vote* from the 8-K cover, pull daily prices from Yahoo Finance, undo split
   adjustment, reject series that do not look like a SPAC before the vote (recycled tickers),
   then test price-at-deadline vs. redemptions and run the event study. Also writes
   `data/price_request.csv`, the same ticker/date list ready for a CRSP (WRDS) or Bloomberg pull.
   Yahoo has no warrant history, so warrant prices can also be hand-saved from nasdaq.com into
   `data/raw/nasdaq/<TICKER>.csv` (only still-listed warrants are available there).
   `src/pre_vote_backtest.py` runs two pre-vote checks on the same prices.
5. `tests/`: unit tests for the parsing, redemption-% and feature logic
   (`python -m unittest discover tests`).

**Extraction:** $1.15 of API spend across all runs (767 logged calls, including re-runs
after schema changes). Sonnet was needed for 6 of 275 8-Ks, 8 proxies and 28 cover pages.
Claude and the regex agree within 1% on shares redeemed in 230 of 233 usable rows.
15 of 275 meetings were typed differently by Claude and the keyword rule; Claude's
reading is used.

**Extraction stability.** On the 120-event run, the proxy schema was re-run once with two
extra fields. Where both runs found a value, they agreed within 1% for trust per share in
99 of 109 proxies, IPO shares in 54 of 57 and record-date shares in 55 of 61. But *whether*
a value was found changed often (IPO shares appeared in only one run for 23 of 119),
because the keyword excerpt shifted. Features built on IPO shares are therefore fragile.

**Manual QA:** `python src/qa.py` prints 10 random rows with source links
(`results/qa_sample.csv`). Hand-check error rate: _pending, fill in after checking_.

## Results

**Walk-forward, pooled (191 test votes, 2023–2026).** Gain = mean-baseline MAE − model MAE.

| Model | MAE (pp) | Rank corr. | Gain vs mean (pp) | 95% interval |
|---|---:|---:|---:|---|
| Baseline: historical mean | 30.7 | 0.18 | – | – |
| Baseline: type × year | 30.4 | 0.22 | 0.3 | −0.4 to 1.0 |
| Ridge (core) | 30.0 | 0.25 | 0.7 | −1.9 to 3.1 |
| Gradient boosting (core) | 31.0 | 0.13 | −0.4 | −3.9 to 3.3 |
| Ridge (full) | 29.1 | 0.27 | 1.6 | −0.7 to 3.9 |
| Gradient boosting (full) | 30.4 | 0.20 | 0.3 | −2.4 to 3.1 |

By year (MAE, pp: historical mean → ridge core → ridge full): 2023 28.9 → 31.8 → 29.9
(42 training votes); 2024 27.7 → 26.6 → 27.2; 2025 38.2 → 36.4 → 35.6; 2026 27.8 → 23.4 → 22.0.
Ridge helps once it has about 100 or more training votes, but pooled over all years the gain is not
distinguishable from zero.

**Robustness: complete-data subset** (one extra check, decided after the main result; not the
headline). Restricting to the 81 votes where all 5 core features are present (no imputation),
pooled walk-forward over 49 test votes (2024–2026): ridge (core) saves 3.6 pp of MAE versus the
mean (95% interval 0.6 to 6.8) and gradient boosting (core) 4.8 pp (0.4 to 9.1). The subset
looks like the full sample on observables (28% merger votes in both; median 24 vs. 25 months
since IPO; median redemption 63% vs. 58%). Reading: the features may carry signal that missing
values dilute, which makes better extraction coverage the main lever. But the test set is small,
the intervals barely clear zero, and selection on unobservables cannot be ruled out.

**Single time split** (train 163 votes to 2025-05-06, test 70 from 2025-05-08):

| Model | MAE (pp) | R² | Rank corr. |
|---|---:|---:|---:|
| Baseline: historical mean | 32.3 | −0.25 | – |
| Baseline: type × year | 31.9 | −0.16 | 0.03 |
| Ridge (core) | 29.2 | −0.05 | 0.28 |
| Gradient boosting (core) | 38.6 | −0.89 | −0.33 |
| Ridge (full) | 28.2 | 0.02 | 0.35 |
| Gradient boosting (full) | 36.0 | −0.65 | −0.03 |

The test period's mean redemption was 41%; every model predicted 50–65% on average.

**Descriptive patterns (all 233 events, in-sample):**

| Months since IPO at the vote | n | Median redemption |
|---|---:|---:|
| < 18 | 51 | 67.8% |
| 18–30 | 92 | 63.7% |
| > 30 | 82 | 28.6% |

No earlier votes: median 72.6% (79 votes); 3+ earlier votes: 25.2% (67 votes). Spearman
correlation with redemption %: earlier-vote count −0.32, months since IPO −0.29, trust per
share −0.29, 180-day market median +0.24, price ÷ trust +0.03. Non-redemption agreement
(−0.27, n = 34) and PIPE ÷ trust (−0.34, n = 31) point the expected way on small samples.

Median redemption by year: 2022 mergers 79.5% / extensions 81.6%; 2023 87.9% / 48.4%;
2024 64.5% / 51.2%; 2025 36.2% / 23.9%; 2026 24.6% / 49.3%.

Full tables: `results/metrics.md`.

**Price tests (preliminary, `results/event_study.md`).** Yahoo has data for only 83 of 464
vote-time tickers queried; after rejecting recycled tickers, 26 votes have usable share prices
and none have usable warrant prices. On those few votes:
- Share price two trading days before the vote ÷ trust per share: Spearman −0.32 with
  redemption % (n = 25). Against the final redemption price: −0.41 (n = 22); median redemption
  32.5% where the share traded above the redemption price vs. 66.6% at it (n = 5 and 12).
  The expected direction, but far too few votes to rely on.
- Event study (returns after the 8-K on the redemption surprise; shares n = 16–20, units
  n = 15–19): no detectable effect (t from −0.3 to 1.6). Most share and unit returns sit near
  zero: before a merger closes, a SPAC share is a claim on trust cash, so its price is pinned
  near trust value whatever the surprise. The reaction should show up in warrants, which carry
  the deal-completion bet. Yahoo returned only single current quotes for warrants. Nasdaq.com
  keeps history only for securities still listed: of 37 warrant tickers checked, 4 had
  history (LPAAW, TVACW, GPATW, FACTW, all 2026 extension votes), too few for the regression.
  All four surprises were positive (more redemption than forecast); three warrants fell
  afterwards. The largest surprise (Launch One, +39 pp) was followed by −25% over 20 trading
  days; GP-Act III (+20 pp) rose 8.7% over 5 days. These warrants trade at $0.10–0.20, so one
  cent is 5–10%. Illustrative only.
- The cleanest below-forecast case is a unit: Yotta (2023 extension, −38 pp surprise), whose
  unit rose 6.0% over 20 trading days while the share rose 1.6%, i.e. the gain sat in the
  warrant part. Other units with negative surprises are mixed, and some (RF Acquisition II,
  Future Vision II) show low-float squeezes unrelated to the signal.
  Chart: `results/event_study.png`.

**Surprise drift from the redemption deadline (preliminary, `results/event_study.md`, chart
`results/drift.png`).** The redemption flow is often known before the 8-K, so the measurement
starts at the redemption deadline (2 trading days before the vote) and splits the return into
three legs: deadline → day before the 8-K (a leak, not tradable), the disclosure reaction (day
before the 8-K → day +1), and the drift from day +1 to +20 (tradable on the surprise). Groups
by the sign of the surprise; events with a full window only; medians.
- Warrants (2 above-forecast cases, Launch One and Texas Ventures III): +5.6% before the 8-K,
  −7.2% at disclosure, a further −13.4% from day +1 to +20. No sign of a leak; the fall came
  after disclosure and kept going. Two cases only.
- Units: drift +0.19% after below-forecast vs +0.63% after above-forecast (n = 9 and 8); the
  rank correlation of the surprise with the pre-8-K leg is −0.20 and with the drift +0.06.
- Shares: every leg within ±0.4%, as expected for a claim on trust.
No leg is statistically distinguishable from zero on this sample. Means are dominated by a few
merger votes whose shares stop tracking trust after closing, so medians are reported.

**Pre-vote checks (preliminary, `results/pre_vote_backtest.md`).**
- *Buy below trust, redeem at the vote:* entering 20 trading days before the vote when the
  share trades below the proxy's trust per share, 11 of 11 trades made money (mean +0.64%,
  worst +0.14%), a median 4.21% annualized against a median 3-month T-bill of 4.06%. Without
  the below-trust rule the mean was −0.95% (shares bought above trust lose the premium). It is
  a cash substitute, not alpha (the test buys shares, so no warrants are kept; buying units
  instead would add the warrant as a free option), as the literature describes.
- *Flagging minimum-cash shortfalls:* on 27 merger votes, the ridge forecast classified
  78% correctly whether cash left in trust would fall below the deal's minimum, the historical
  mean 81%. No edge; and the test is crude, since minimums usually count PIPE money and often
  exceed the whole trust.

The free route is too thin and survivor-biased. With CRSP or Bloomberg prices,
`data/prices.csv` is replaced and `event_study.py` re-run, with no other code changes.

## Why it is weak

- **Price ÷ trust did not help as measured.** 242 of 275 proxies state a closing price, but
  it is weeks before the vote, almost every SPAC trades within about 1% of trust, and the
  proxy's trust estimate excludes later interest. Median redemption was 52.4% for votes
  below trust, 64.8% at trust and 63.2% above, not the expected order. Theory and prior work
  (below) say the price just before the redemption deadline is what matters.
- **Regime shift.** Redemptions fell sharply in 2025; models trained on earlier years
  predict too high.
- **Sparse deal terms.** Non-redemption agreements (15% coverage), PIPE size (13%) and
  minimum cash conditions (26%) are often disclosed after the proxy or missed by the
  keyword excerpt.

## Related work

- Klausner, Ohlrogge & Ruan, *A Sober Look at SPACs* and follow-up: median redemptions of
  73% for 2019–mid-2020 mergers, 0% in the late-2020/early-2021 bubble (attributed to
  inflated pre-merger share prices), 68% for mid-to-late 2021.
  [paper](https://law.stanford.edu/wp-content/uploads/2022/07/2022-01-24-A-Sober-Look-At-SPACs-Yale-Journal-on-Regulation.pdf),
  [follow-up](https://corpgov.law.harvard.edu/2022/01/24/a-second-look-at-spacs-is-this-time-different/)
- Gahng, Ritter & Zhang, *SPACs*, Review of Financial Studies (2023): the redemption right is a
  money-back option, and investors can redeem while keeping warrants.
  [paper](https://site.warrington.ufl.edu/ritter/files/SPACs.pdf)
- Scott & Gulliver (2024) and Wei (PhD thesis, Ottawa, 2025): pre-merger redemption levels
  predict post-merger performance, the basis for the event-study extension in `WRITEUP.md`.
  [Scott & Gulliver](https://capmktsreg.org/wp-content/uploads/2024/07/Gulliver_Scott_SPACs-07.08.24.pdf),
  [Wei](https://ruor.uottawa.ca/bitstreams/36e4cd95-5f5e-475f-9eb9-753d89499d18/download)
- *Security Issuance, Institutional Investors and Quid Pro Quo* (working paper): larger
  allocations to premium PIPE investors go with lower redemptions.
  [arXiv 2211.16643](https://arxiv.org/pdf/2211.16643)
- Feng, Nohel, Tian, Wang & Wu, *The Incentives of SPAC Sponsors*: sponsors trade deal terms
  favorable to themselves against higher deal-failure risk.
  [paper](https://www.aeaweb.org/conference/2022/preliminary/paper/Far3hShT)
- Kiesel et al., European Financial Management (2022): about +7.4% abnormal return in the 5
  days around merger announcements, −14.1% after 12 months; shares and warrants diverge.
  [paper](https://aisberg.unibg.it/bitstream/10446/226949/3/Euro%20Fin%20Management%20-%202022%20-%20Kiesel%20-%20SPAC%20merger%20announcement%20returns%20and%20subsequent%20performance.pdf)

These are summarized from abstracts and excerpts. I did not find published empirical work on
non-redemption agreements.

## Limitations

- The sample is stratified by event type, so merger votes are likely over-represented
  relative to the market; medians are not market averages.
- Proxy text is a keyword excerpt; facts in long merger proxies are missed, and which facts
  are found shifts when the excerpt changes. The proxy is the last one before the vote and can
  occasionally belong to an earlier meeting.
- Denominators may include non-redeemable Class A shares (e.g. founder shares converted to
  Class A), which would understate the redemption rate.
- 42 of 275 events dropped for a missing denominator; if they differ systematically,
  results are biased.
- SEC rules adopted 24 January 2024 (effective 1 July 2024) added de-SPAC disclosure on
  sponsor compensation, conflicts and dilution, a 20-calendar-day minimum dissemination
  period, and removed the PSLRA safe harbor for de-SPAC projections. Votes before and after
  mid-2024 may not be comparable.
- Shorting low-float de-SPACs is often impossible, which limits any "fade" trade (see
  `TRADE.md`).

## How to run

```bash
pip install -r requirements.txt
cp .env.example .env        # fill in SEC_USER_AGENT ("Name email") and ANTHROPIC_API_KEY
cd src
python fetch_events.py      # first run ~30-45 min; cached in data/raw/
python extract.py           # roughly $0.80-1.20 of API credit from scratch; re-runs reuse the log
python qa.py                # 10 rows to hand-check
python model.py             # writes results/
python prices.py            # Yahoo prices (not committed: Yahoo terms restrict redistribution)
python event_study.py       # writes results/event_study.md
python pre_vote_backtest.py # writes results/pre_vote_backtest.md
cd .. && python -m unittest discover tests
```

`notebooks/analysis.ipynb` reruns the model and shows the tables and charts.
Trade mapping: `TRADE.md`. One-page summary: `WRITEUP.md`. Pitch: `PITCH.md`.
