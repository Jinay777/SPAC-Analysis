"""Unit tests for the parsing and modelling logic (no network, no API calls).
Run from the repo root:  python -m unittest discover tests
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import extract  # noqa: E402
import model  # noqa: E402
from prices import cover_tickers, to_yahoo  # noqa: E402
from textutil import guess_event_type, guess_vote_date, regex_redemptions  # noqa: E402

EXT_8K = ("On March 14, 2023, Foo Acquisition Corp held a special meeting of stockholders. "
          "In connection with the Extension Amendment Proposal, holders of 9,546,895 shares of the "
          "Company's Class A common stock exercised their right to redeem such shares for a pro rata "
          "portion of the funds in the trust account. Following redemptions, 1,953,105 Public Shares "
          "remain outstanding.")
BC_8K = ("At the special meeting held on June 2, 2024, stockholders approved the Business Combination "
         "Proposal. Stockholders holding 1,000,000 public shares exercised their right to redeem.")


class TestTextParsing(unittest.TestCase):
    def test_regex_redemptions(self):
        r = regex_redemptions(EXT_8K)
        self.assertEqual(r["rx_shares_redeemed"], 9_546_895)
        self.assertEqual(r["rx_public_shares_after"], 1_953_105)
        self.assertAlmostEqual(r["rx_redemption_pct"], 9_546_895 / 11_500_000)

    def test_regex_returns_none_when_absent(self):
        r = regex_redemptions("No redemptions were discussed in this filing.")
        self.assertIsNone(r["rx_shares_redeemed"])
        self.assertIsNone(r["rx_redemption_pct"])

    def test_event_type(self):
        self.assertEqual(guess_event_type(EXT_8K), "extension")
        self.assertEqual(guess_event_type(BC_8K), "business_combination")
        self.assertEqual(guess_event_type("Annual meeting: directors elected."), "unknown")

    def test_vote_date(self):
        self.assertEqual(guess_vote_date(EXT_8K), "2023-03-14")


class TestRedemptionPct(unittest.TestCase):
    def test_uses_8k_before_count_first(self):
        pct, src = extract.redemption_pct({"shares_redeemed": 80, "public_shares_before": 100,
                                           "public_shares_after": 999}, {"public_shares_outstanding": 50})
        self.assertEqual((pct, src), (0.8, "8k_before"))

    def test_falls_back_to_after_count_then_proxy_then_cover(self):
        v = {"shares_redeemed": 30, "public_shares_before": None, "public_shares_after": 70}
        self.assertEqual(extract.redemption_pct(v, {}), (0.3, "8k_after"))
        v = {"shares_redeemed": 30, "public_shares_before": None, "public_shares_after": None}
        self.assertEqual(extract.redemption_pct(v, {"public_shares_outstanding": 60}), (0.5, "proxy_record_date"))
        self.assertEqual(extract.redemption_pct(v, {}, cover=120), (0.25, "report_cover"))

    def test_stated_percent_is_converted_and_impossible_values_dropped(self):
        v = {"shares_redeemed": None, "public_shares_before": None, "public_shares_after": None,
             "redemption_pct_stated": 85.0}
        self.assertEqual(extract.redemption_pct(v, {}), (0.85, "stated"))
        v = {"shares_redeemed": 150, "public_shares_before": 100, "public_shares_after": None}
        self.assertEqual(extract.redemption_pct(v, {}), (None, None))   # > 100% is an error


class TestModelFeatures(unittest.TestCase):
    def test_regime_uses_only_earlier_votes(self):
        dates = pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01"])
        df = pd.DataFrame({"vote_date": dates, "redemption_pct": [0.9, 0.8, 0.7, 0.1, 0.0]})
        out = model.add_regime(df)
        self.assertTrue(np.isnan(out.regime_180d.iloc[2]))          # only 2 earlier votes
        self.assertAlmostEqual(out.regime_180d.iloc[3], 0.8)        # median of first three
        self.assertAlmostEqual(out.regime_180d.iloc[4], 0.75)       # never sees its own outcome

    def test_type_year_baseline_falls_back_to_type_mean(self):
        train = pd.DataFrame({"etype": ["extension", "extension", "business_combination"],
                              "year": [2023, 2024, 2024], "redemption_pct": [0.6, 0.4, 0.9]})
        test = pd.DataFrame({"etype": ["extension", "extension"], "year": [2024, 2026]})
        np.testing.assert_allclose(model.type_year_baseline(train, test), [0.4, 0.5])


COVER = """Title of each class

Trading
 Symbol(s)

Name of each exchange

Units, each consisting of one Class A ordinary share and one-half of one warrant

NFYS.U

New York Stock Exchange

Class A ordinary shares

NFYS

New York Stock Exchange

Redeemable warrants

NFYS.WS

New York Stock Exchange

Indicate by check mark"""


class TestPrices(unittest.TestCase):
    def test_cover_tickers(self):
        self.assertEqual(cover_tickers(COVER), {"unit": "NFYS.U", "share": "NFYS", "warrant": "NFYS.WS"})

    def test_yahoo_symbols(self):
        self.assertEqual(to_yahoo("NFYS.U", "unit"), "NFYS-UN")
        self.assertEqual(to_yahoo("NFYS.WS", "warrant"), "NFYS-WT")
        self.assertEqual(to_yahoo("ATMVR", "right"), "ATMVR")      # Nasdaq symbols pass through


if __name__ == "__main__":
    unittest.main()
