"""Minimal Gemini REST client (only needs `requests`), with a fallback model."""
import copy
import os
import sys
import time

import requests

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash")  # set to "" to disable
URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
BUSY = (429, 500, 502, 503, 504)


def api_key():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise SystemExit("Set the GEMINI_API_KEY environment variable first.")
    return key


def post(model, body):
    """Return (status, response JSON or error text). Status 0 means a network error."""
    try:
        r = requests.post(URL.format(model), json=body, timeout=90,
                          headers={"x-goog-api-key": api_key()})
    except requests.RequestException as e:
        return 0, str(e)
    return r.status_code, r.json() if r.status_code == 200 else r.text[:300]


def portable(body):
    """Copy of the request whose thought signatures another model will accept."""
    body = copy.deepcopy(body)
    for content in body.get("contents", []):
        for part in content.get("parts", []):
            if "thoughtSignature" in part:
                part["thoughtSignature"] = "skip_thought_signature_validator"
    return body


def generate(body, retries=4):
    """One generateContent request. If the main model is busy, try the fallback, then wait and retry.

    Only this request is repeated, never the whole query, so tools are not run twice.
    """
    models = list(dict.fromkeys(m for m in (MODEL, FALLBACK) if m))
    errors = {}
    for attempt in range(retries):
        for model in models:
            status, data = post(model, body)
            if status == 400 and "signature" in data.lower():  # history came from the other model
                status, data = post(model, portable(body))
            if status == 200:
                if model != MODEL:
                    print(f"  used fallback model {model}", file=sys.stderr)
                return data
            errors[model] = f"{model}: HTTP {status}: {' '.join(data.split())[:200]}"
            if status != 0 and status not in BUSY:
                if model == MODEL and status != 404:  # bad key or bad request: retrying cannot help
                    raise RuntimeError(f"Gemini request failed. {errors[model]}")
                models = [m for m in models if m != model]  # this model is unusable
        if not models:
            break
        if attempt < retries - 1:
            wait = min(5 * 2 ** attempt, 20)
            print(f"  waiting {wait}s, then retrying. {' | '.join(errors.values())}", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"Gemini request failed. {' | '.join(errors.values())}")
