"""Minimal Gemini REST client (only needs `requests`)."""
import os
import time

import requests

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"


def api_key():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise SystemExit("Set the GEMINI_API_KEY environment variable first.")
    return key


def generate(body, retries=5):
    """POST one generateContent request; retry on rate limits and server errors."""
    last = ""
    for attempt in range(retries):
        try:
            r = requests.post(URL.format(MODEL), json=body, timeout=90,
                              headers={"x-goog-api-key": api_key()})
        except requests.RequestException as e:
            last = str(e)
        else:
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code not in (429, 500, 502, 503, 504):
                break
        if attempt < retries - 1:
            time.sleep(min(5 * 2 ** attempt, 40))
    raise RuntimeError(f"Gemini request failed ({MODEL}): {last}")
