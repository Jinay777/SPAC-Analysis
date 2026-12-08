# Price tests (preliminary)

Prices: Yahoo Finance via the ticker on each 8-K cover, split adjustment undone, series rejected if they do not look like a SPAC before the vote. Votes with usable prices: {'share': 26, 'unit': 22, 'warrant': 4} of 233. Yahoo keeps mostly securities still trading, so coverage is survivor-biased and thin for merger votes (tickers change at closing).

## H1: share price two trading days before the vote vs. trust value

**price ÷ trust per share (proxy) − 1, known before the vote** (n = 25, Spearman with redemption % = -0.32)

| prem_trust      |   count |   median |
|:----------------|--------:|---------:|
| below (< -0.5%) |       4 |     51.8 |
| at (±0.5%)      |      12 |     65   |
| above (> +0.5%) |       9 |     50.2 |

**price ÷ final redemption price (8-K) − 1, diagnostic only** (n = 22, Spearman with redemption % = -0.41)

| prem_redemption_px   |   count |   median |
|:---------------------|--------:|---------:|
| below (< -0.5%)      |       5 |     65.2 |
| at (±0.5%)           |      12 |     66.6 |
| above (> +0.5%)      |       5 |     32.5 |

## Event study: returns after the vote-result 8-K vs. redemption surprise

Surprise = actual − walk-forward predicted redemption (pred_Ridge (core)); only votes with an out-of-sample prediction (2023+). Shares: return minus T-bill accrual. Units and warrants: raw return (too few overlapping warrants for a basket benchmark; the regression intercept absorbs the mean). OLS with HC1 robust SEs; controls: merger dummy, months since IPO.

| security   | window   |   n |   mean CAR % |   b (surprise) |       t |       p |
|:-----------|:---------|----:|-------------:|---------------:|--------:|--------:|
| share      | [0,+1]   |  20 |       -3.148 |          0.054 |   1.228 |   0.219 |
| share      | [0,+5]   |  20 |       -0.56  |          0.016 |   0.753 |   0.452 |
| share      | [0,+20]  |  16 |        1.758 |          0.075 |   1.598 |   0.11  |
| unit       | [0,+1]   |  19 |        0.316 |         -0.002 |  -0.332 |   0.74  |
| unit       | [0,+5]   |  19 |       -0.701 |          0.024 |   1     |   0.317 |
| unit       | [0,+20]  |  15 |        3.849 |          0.06  |   0.761 |   0.446 |
| warrant    | [0,+1]   |   4 |      nan     |        nan     | nan     | nan     |
| warrant    | [0,+5]   |   4 |      nan     |        nan     | nan     | nan     |
| warrant    | [0,+20]  |   2 |      nan     |        nan     | nan     | nan     |

b is the change in CAR (as a fraction) per 1.0 of surprise (i.e. 100 pp more redemption than expected). Expected sign: negative for warrants and units.

## Surprise drift, from the redemption deadline

Day 0 of the measurement is the redemption deadline (2 trading days before the vote), because the redemption flow is often known before the 8-K. The return is split into three legs; only the last is tradable on the surprise. Groups: sign of the surprise (actual − walk-forward forecast). Raw returns; events with a full 20-day window after the 8-K only; series moving more than 100% dropped as squeezes or data errors.

|                               |   n |   deadline → day before 8-K (not tradable) (median %) |   day before 8-K → day +1 (median %) |   day +1 → day +20 (tradable) (median %) |
|:------------------------------|----:|------------------------------------------------------:|-------------------------------------:|-----------------------------------------:|
| ('share', 'above forecast')   |   9 |                                                  0    |                                 0.38 |                                     0.28 |
| ('share', 'below forecast')   |  11 |                                                  0.39 |                                -0.18 |                                    -0.28 |
| ('unit', 'above forecast')    |   8 |                                                  0    |                                 0    |                                     0.63 |
| ('unit', 'below forecast')    |   9 |                                                  0    |                                 0    |                                     0.19 |
| ('warrant', 'above forecast') |   2 |                                                  5.58 |                                -7.15 |                                   -13.36 |

Does each leg line up with the surprise? Expected: negative for warrants and units. A negative leak with no drift would mean the market knew before the 8-K.

| security   |   n |   Spearman(surprise, leak) |   Spearman(surprise, reaction) |   Spearman(surprise, drift) |
|:-----------|----:|---------------------------:|-------------------------------:|----------------------------:|
| share      |  20 |                      -0.11 |                           0.38 |                        0.19 |
| unit       |  17 |                      -0.2  |                          -0.09 |                        0.06 |
| warrant    |   2 |                     nan    |                         nan    |                      nan    |
