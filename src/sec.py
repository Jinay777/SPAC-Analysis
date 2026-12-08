"""Polite, cached HTTP access to SEC EDGAR."""
import hashlib
import os
import time

import requests

from config import RAW, SEC_MIN_INTERVAL

_last_call = 0.0
_session = requests.Session()


def _user_agent() -> str:
    ua = os.getenv("SEC_USER_AGENT")
    if not ua:
        raise SystemExit("Set SEC_USER_AGENT (e.g. 'Name email') in your environment or .env")
    return ua


def cache_path(url: str):
    name = hashlib.sha1(url.encode()).hexdigest()[:16]
    ext = ".json" if "json" in url or "efts" in url else ".htm"
    return RAW / f"{name}{ext}"


def get(url: str, retries: int = 4) -> str:
    """GET a URL with caching, rate limiting and retry. Returns text."""
    global _last_call
    path = cache_path(url)
    if path.exists():
        return path.read_text(encoding="utf-8", errors="replace")

    headers = {"User-Agent": _user_agent(), "Accept-Encoding": "gzip, deflate"}
    for attempt in range(retries):
        wait = SEC_MIN_INTERVAL - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
        try:
            r = _session.get(url, headers=headers, timeout=30)
        except requests.RequestException as e:
            print(f"  network error ({e}); retrying")
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            path.write_text(r.text, encoding="utf-8")
            return r.text
        if r.status_code == 404:
            raise FileNotFoundError(url)
        print(f"  HTTP {r.status_code} for {url}; retrying")
        time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"failed after {retries} tries: {url}")
