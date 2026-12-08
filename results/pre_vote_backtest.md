# Pre-vote checks (preliminary)

## A. Buy below trust, redeem at the vote

Entry N trading days before the vote if price < trust per share (proxy); payoff = redemption price per share (8-K). Free warrants/rights not counted. Trust per share outside $9–13 treated as an extraction error.

|   N |   votes priced |   mean return, all |   trades (price < trust) |   winners |   mean return % |   worst % |   median annualized % |   median T-bill % |
|----:|---------------:|-------------------:|-------------------------:|----------:|----------------:|----------:|----------------------:|------------------:|
|   5 |             22 |              -1.71 |                        5 |         5 |            0.41 |      0    |                  5.44 |              4.06 |
|  20 |             22 |              -0.95 |                       11 |        11 |            0.64 |      0.14 |                  4.21 |              4.06 |

## B. Does the forecast flag minimum-cash shortfalls?

Merger votes with a minimum cash amount and an out-of-sample forecast: 27; actual shortfalls (cash left in trust < minimum, ignoring PIPE and waivers): 16.

| forecast               |   flagged |   accuracy |
|:-----------------------|----------:|-----------:|
| Ridge (core)           |        18 |       0.78 |
| Baseline: overall mean |        19 |       0.81 |

Crude: the minimum usually counts PIPE money and can be waived, and for many deals it exceeds the whole trust, so a shortfall is often certain before any forecast.
