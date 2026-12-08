## Data

Usable events: 233 of 275 extracted (2022-02-08 to 2026-11-25).

Redemption % by year and event type:

|                                |   count |   mean |   median |
|:-------------------------------|--------:|-------:|---------:|
| (2022, 'business_combination') |       6 |   78.9 |     79.5 |
| (2022, 'extension')            |      36 |   73.1 |     81.6 |
| (2023, 'business_combination') |      21 |   71.5 |     87.9 |
| (2023, 'extension')            |      36 |   46.6 |     48.4 |
| (2024, 'business_combination') |      15 |   59.7 |     64.5 |
| (2024, 'extension')            |      33 |   48.2 |     51.2 |
| (2025, 'business_combination') |      14 |   46.6 |     36.2 |
| (2025, 'extension')            |      34 |   37.9 |     23.9 |
| (2026, 'business_combination') |      10 |   34.5 |     24.6 |
| (2026, 'extension')            |      28 |   47   |     49.3 |

Feature coverage (share of rows non-missing):

|                     |   coverage |
|:--------------------|-----------:|
| is_bc               |       1    |
| months_since_ipo    |       0.97 |
| prior_redeemed_frac |       0.44 |
| price_premium       |       0.75 |
| regime_180d         |       0.98 |
| n_prior_votes       |       1    |
| log_trust_usd       |       0.77 |
| trust_per_share     |       0.92 |
| tbill_3m            |       1    |
| min_cash            |       0.26 |
| pipe_to_trust       |       0.13 |
| nra                 |       0.15 |
| sponsor_incentives  |       0.34 |

## Time split

Train: 163 votes to 2025-05-06; test: 70 votes from 2025-05-08.

|                          |   MAE (pp) |     R2 |   Rank corr |
|:-------------------------|-----------:|-------:|------------:|
| Baseline: overall mean   |     32.331 | -0.254 |     nan     |
| Baseline: type x year    |     31.859 | -0.16  |       0.031 |
| Ridge (core)             |     29.226 | -0.053 |       0.276 |
| Gradient boosting (core) |     38.629 | -0.89  |      -0.327 |
| Ridge (full)             |     28.175 |  0.022 |       0.351 |
| Gradient boosting (full) |     35.973 | -0.653 |      -0.031 |

## Walk-forward by year (MAE, pp)

|   test_year |   n_train |   n_test |   Baseline: overall mean MAE |   Baseline: type x year MAE |   Ridge (core) MAE |   Gradient boosting (core) MAE |   Ridge (full) MAE |   Gradient boosting (full) MAE |
|------------:|----------:|---------:|-----------------------------:|----------------------------:|-------------------:|-------------------------------:|-------------------:|-------------------------------:|
|        2023 |        42 |       57 |                         28.9 |                        28.3 |               31.8 |                           29.8 |               29.9 |                           29.6 |
|        2024 |        99 |       48 |                         27.7 |                        27.1 |               26.6 |                           30.7 |               27.2 |                           26.9 |
|        2025 |       147 |       48 |                         38.2 |                        37.9 |               36.4 |                           39.6 |               35.6 |                           38.4 |
|        2026 |       195 |       38 |                         27.8 |                        28.4 |               23.4 |                           22.1 |               22   |                           25.7 |

## Walk-forward pooled (191 test votes, 2023-2026)

Gain = mean-baseline MAE minus model MAE; CI from 2,000 bootstrap resamples of test votes.

| model                    |   MAE (pp) |   Rank corr |   MAE gain vs mean (pp) |   95% CI low |   95% CI high |
|:-------------------------|-----------:|------------:|------------------------:|-------------:|--------------:|
| Baseline: overall mean   |      30.69 |        0.18 |                    0    |         0    |          0    |
| Baseline: type x year    |      30.43 |        0.22 |                    0.26 |        -0.44 |          0.98 |
| Ridge (core)             |      29.99 |        0.25 |                    0.66 |        -1.9  |          3.14 |
| Gradient boosting (core) |      30.97 |        0.13 |                   -0.35 |        -3.86 |          3.28 |
| Ridge (full)             |      29.09 |        0.27 |                    1.61 |        -0.7  |          3.9  |
| Gradient boosting (full) |      30.37 |        0.2  |                    0.3  |        -2.43 |          3.06 |

## Robustness: complete-case subset (all 5 core features present, no imputation)

Not the headline: votes with complete data are a selected group (see composition).

|                         |   full sample |   complete-case subset |
|:------------------------|--------------:|-----------------------:|
| votes                   |        233    |                  81    |
| share merger votes      |          0.28 |                   0.28 |
| median months since IPO |         25.43 |                  23.92 |
| median redemption       |          0.58 |                   0.63 |
| first year              |       2022    |                2022    |
| last year               |       2026    |                2026    |

Votes per year in subset: {2022: 14, 2023: 18, 2024: 18, 2025: 20, 2026: 11}

Walk-forward on the subset, pooled (49 test votes):

Gain = mean-baseline MAE minus model MAE; CI from 2,000 bootstrap resamples of test votes.

| model                    |   MAE (pp) |   Rank corr |   MAE gain vs mean (pp) |   95% CI low |   95% CI high |
|:-------------------------|-----------:|------------:|------------------------:|-------------:|--------------:|
| Baseline: overall mean   |      31.33 |       -0.11 |                    0    |         0    |          0    |
| Baseline: type x year    |      30.98 |       -0.05 |                    0.35 |        -0.2  |          0.94 |
| Ridge (core)             |      27.67 |        0.16 |                    3.64 |         0.57 |          6.75 |
| Gradient boosting (core) |      26.59 |        0.29 |                    4.79 |         0.41 |          9.12 |
| Ridge (full)             |      28.09 |        0.15 |                    3.27 |        -1.03 |          7.59 |
| Gradient boosting (full) |      28.95 |        0.2  |                    2.43 |        -2.08 |          6.7  |

## Ridge (core) coefficients (standardized, effect on redemption fraction per 1 SD)

|                                      |   coef |
|:-------------------------------------|-------:|
| is_bc                                |  0.036 |
| missingindicator_months_since_ipo    |  0.03  |
| regime_180d                          |  0.03  |
| missingindicator_prior_redeemed_frac | -0.027 |
| prior_redeemed_frac                  | -0.023 |
| months_since_ipo                     | -0.023 |
| price_premium                        |  0.018 |
| missingindicator_regime_180d         | -0.017 |
| missingindicator_price_premium       |  0.013 |

## Gradient boosting (core) permutation importance (test MAE increase, pp)

| feature             |   importance_mae_pp |   std |
|:--------------------|--------------------:|------:|
| price_premium       |                2.32 |  0.98 |
| prior_redeemed_frac |               -0.1  |  0.33 |
| is_bc               |               -0.19 |  0.6  |
| months_since_ipo    |               -1.5  |  1.11 |
| regime_180d         |               -1.56 |  0.84 |
