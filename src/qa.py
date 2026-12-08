"""Print 10 random extracted rows with source links for hand checking.
Also writes results/qa_sample.csv with an empty 'correct' column to fill in."""
import pandas as pd

from config import DATASET_CSV, RESULTS

COLS = ["company", "event_type", "vote_date", "v_shares_redeemed", "v_public_shares_before",
        "v_public_shares_after", "redemption_pct", "rx_redemption_pct", "p_trust_per_share",
        "p_non_redemption_agreements", "p_pipe_size_usd", "qa_flags", "url_8k", "proxy_url"]

df = pd.read_csv(DATASET_CSV)
sample = df[df.redemption_pct.notna()].sample(10, random_state=1)[COLS]
for _, r in sample.iterrows():
    print("-" * 80)
    for c in COLS:
        print(f"{c:28s} {r[c]}")
sample.assign(correct="").to_csv(RESULTS / "qa_sample.csv", index=False)
print(f"\nwrote {RESULTS / 'qa_sample.csv'} - mark each row correct=y/n after checking the 8-K")
