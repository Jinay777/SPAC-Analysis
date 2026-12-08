"""Shared settings. Everything tunable lives here."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA = ROOT / "data"
RAW = DATA / "raw"
RESULTS = ROOT / "results"
for d in (DATA, RAW, RESULTS):
    d.mkdir(parents=True, exist_ok=True)

EVENTS_CSV = DATA / "events.csv"
EXTRACTIONS_LOG = DATA / "extractions.jsonl"
DATASET_CSV = DATA / "dataset.csv"

# --- SEC ---------------------------------------------------------------
SEC_MIN_INTERVAL = 0.15          # seconds between requests (< 10 req/s)
START_YEAR, END_YEAR = 2022, 2026
EVENTS_PER_YEAR = 72             # sampled per year (half mergers, half extensions) -> ~360 total
RANDOM_SEED = 7

# --- LLM ----------------------------------------------------------------
MODEL_BULK = os.getenv("MODEL_BULK", "claude-haiku-5-5")
MODEL_ESCALATE = os.getenv("MODEL_ESCALATE", "claude-sonnet-5-5")
# $ per million tokens (input, output), used for the spend guard
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}
MAX_SPEND_USD = float(os.getenv("MAX_SPEND_USD", "5"))
MAX_8K_CHARS = 20_000
MAX_PROXY_CHARS = 40_000
