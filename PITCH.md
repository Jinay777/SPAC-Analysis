# Pitch: SPAC redemption surprises as an event-driven signal

**Approach.** Treat each SPAC redemption vote like an earnings release: forecast redemptions,
measure the surprise in the 8-K, and test the price reaction.

**Data.** 275 votes from EDGAR (2022–2026), proxies before and 8-Ks after, extracted by an LLM.
233 have a computable redemption rate; a regex cross-check agrees on 230 of them.

**Signal.** Redemption surprise (actual − forecast). Shares stay pinned to trust, so warrants
carry the reaction: buy after surprises well below forecast, avoid or sell after ones well
above, exit within 5–20 days. The direction is obvious; the edge is speed: like post-earnings
drift, illiquid, hard-to-short warrants may keep moving after disclosure. The main forecast
input is SPAC age (median 67.8% redeemed within 18 months of IPO vs 28.6% beyond 30). The same
forecast prices non-redemption capital: demand more sponsor shares per dollar where expected
redemptions threaten the minimum-cash condition.

**Supporting trades.** Buy below trust and redeem; units also keep the warrant. Avoid
high-redemption, low-net-cash de-SPACs (Klausner et al.).

**Evidence so far.** Buying shares below trust won 11 of 11 times but earned roughly the
T-bill rate. The filing-based forecast's error (MAE) was only 1.6 pp below the historical
mean's, not significant. Three of four listed warrants fell after above-forecast redemptions;
Launch One's kept falling for 20 days after its 8-K. A proper test needs CRSP prices.

**What would make me wrong.** Prices adjust before the 8-K, because insiders and arbitrage
funds already know the redemption count; spreads eat the edge; or the age pattern is survivor
selection.
