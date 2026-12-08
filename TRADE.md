# From redemption forecast to trade

A redemption forecast is not a trade. Below are the ways to use it, each with an
entry rule, sizing logic and exit. **They are proposed rules, not backtested strategies**:
no reliable price history for delisted SPAC warrants was collected. Only #3 (shares below
trust) and the forecast step of #1 were checked, on a thin, survivor-biased sample
(`results/pre_vote_backtest.md`). The model's out-of-sample accuracy (see `README.md`) caps
how much weight any of them deserves.

## 0. Redemption surprise → warrants (the pitch's event-driven trade)

Surprise = actual redemption (first public disclosure, usually the Item 5.07 8-K) − `p̂`
recorded before the vote.

- **Entry:** the first close after disclosure (next day if the 8-K is filed after the close).
  Surprise above `+σ` → sell or avoid the warrant; below `−σ` → buy it; within `±σ` → no trade.
- **Sizing:** equal risk per event, capped at a small share (e.g. 10%) of daily volume; pool
  longs and shorts across events so the book is roughly market-neutral.
- **Exit:** a fixed horizon set by the event study (5 or 20 trading days), or earlier on a
  liquidation or closing announcement.
- **Filters:** skip SPACs trading far above trust or with a tiny post-redemption float
  (squeezes, not signal).
- **Status:** illustrative only. 4 still-listed warrants (3 fell after positive surprises) and
  one clean unit case (Yotta, −38 pp surprise, unit +6.0% over 20 days). Shorting warrants is
  often impossible, and one cent is 5–10% of a $0.10–0.20 warrant, so costs can erase the edge.

**Headline choice: #1 (non-redemption / forward-purchase capital).** The forecast
showed no reliable out-of-sample edge (best walk-forward gain 1.6 pp of MAE over the
historical mean, 95% interval −0.7 to 3.9; `README.md`), so no rule here relies on a precise
point forecast. #1 benefits most from what the data does show: redemption risk at a vote
falls sharply with SPAC age (median 67.8% within 18 months of IPO, 28.6% beyond 30 months).
That changes how much capital a backstop needs and what it should be paid. (Check: the
forecast flagged minimum-cash shortfalls no better than the historical mean, 78% vs 81% on
27 merger votes, so use age-band comparables rather than the model's point forecast.) #0 and #2 depend
on warrant prices that this project could not source. Below, `p̂` can be read as "expected
redemption from comparable votes (same age band and event type)" until a model earns its place.

Notation: `p̂` = predicted redemption fraction, `σ` = the model's out-of-sample
MAE (used as a rough forecast error), `T` = trust value per share.

## 1. Non-redemption / forward-purchase capital (headline angle)

Non-redemption agreement (NRA) and forward-purchase (FPA) providers are paid — usually
in sponsor founder shares — to *not* redeem, or to buy back shares, when redemptions
are high. Their economics depend on the deal's post-redemption float and cash.

- **Use:** before committing, forecast `p̂` *without* the NRA. Expected cash left
  in trust = `(1 − p̂) × public shares × T`. Compare with the deal's minimum cash
  condition and with the capital being requested.
- **Entry rule:** back the deal if (a) the NRA plus the predicted remaining trust
  clears the minimum cash condition with a margin of at least `σ` worth of shares, and
  (b) the founder-share compensation per committed dollar is above the median for
  deals with similar `p̂`. High `p̂` deals should pay more per dollar; refuse those
  that don't.
- **Sizing:** commit the smaller of the requested size and the amount at which
  your shares would exceed a fixed fraction (e.g. 10–20%) of the forecast
  post-redemption float, because thin float is the main exit risk.
- **Exit:** sell compensation shares into the first weeks of post-close liquidity;
  hedge with listed warrants only if borrow/liquidity exists.

## 2. Warrants / rights

High redemptions raise the chance that a deal fails its minimum cash condition or
closes with a tiny float, which hurts warrant value.

- **Entry rule:** for an announced deal, if `p̂ − σ` is above the redemption level that
  would break the minimum cash condition (computed from the proxy), and warrants
  still price a high completion probability → fade (sell warrants or avoid).
  If `p̂ + σ` is below that break level and warrants trade cheap relative to similar
  deals → buy.
- **Sizing:** small, equal-risk positions; warrants are binary on completion.
- **Exit:** at the vote / close, or when the redemption deadline passes and actual
  redemptions are disclosed.
- **Caveat:** shorting de-SPAC warrants or shares is often impossible or expensive
  (borrow unavailable on low-float names), so the "fade" leg may only be an
  "avoid".

## 3. Shares near trust value (yield to trust)

A SPAC share bought below `T` is a claim on the trust at the next redemption window.

- **Use:** the forecast of completion vs. another extension sets the expected time
  until you can redeem. Annualized yield ≈ `(T − price) / price ÷ years to next
  redemption opportunity` + interest earned in trust.
- **Entry rule:** buy when that yield exceeds T-bill + a spread for the time risk,
  and redeem at the next vote. Higher `p̂` at an extension vote means the SPAC
  shrinks, so the sponsor is more likely to liquidate — which only shortens time to
  cash for a holder who redeems anyway.
- **Sizing:** limited by share liquidity, which falls sharply after high-redemption
  votes.
- **Exit:** redeem at the vote, or sell if price reaches `T` beforehand.
- **Check:** on 22 votes with Yahoo share prices, buying below trust 20 trading days before
  the vote and redeeming won 11 of 11 trades (mean +0.64%), a median 4.21% annualized against a
  4.06% T-bill. Safe, but roughly cash. The test bought shares; buying units adds the warrant as a free
  option, which is where the value is, not the yield.

## 4. Post-merger dilution (from the literature; not tested here)

Klausner, Ohlrogge & Ruan find that de-SPACs delivering little net cash per share, after
redemptions, sponsor shares and fees, underperform badly after the merger.

- **Entry:** after closing, avoid (or short where borrow exists) de-SPACs with high
  redemptions, low net cash per share and heavy dilution.
- **Caveat:** very small floats squeeze; skip them. Borrow is often unavailable.
