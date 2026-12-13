"""Recognise Gemini rate-limit errors and decide what to do about them.

Gemini answers 429 RESOURCE_EXHAUSTED for two different limits:
  per minute -> wait the few seconds it asks for, then carry on
  per day    -> nothing will work until the quota resets, so stop straight away
                (retrying only wastes time and, on some tiers, more quota)
"""
import re


class QuotaExhausted(RuntimeError):
    """The daily quota is used up, or the per-minute limit keeps failing: stop the run."""


def is_quota(e):
    s = str(e)
    return getattr(e, "code", None) == 429 or "RESOURCE_EXHAUSTED" in s or " 429 " in f" {s} "


def is_daily(e):
    s = str(e)
    return bool(re.search(r"PerDay|per day|daily", s, re.I))


def retry_after(e, default=20.0):
    """Seconds Gemini asks us to wait (its retryDelay), or a sensible default."""
    m = re.search(r"retry[_ ]?delay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", str(e), re.I) or \
        re.search(r"retry in (\d+(?:\.\d+)?)\s*s", str(e), re.I)
    return min(90.0, float(m.group(1)) + 1) if m else default


def explain(e):
    if is_daily(e):
        return "Gemini's daily quota is used up. It resets once a day; progress so far is kept."
    return "Gemini keeps hitting its per-minute limit. Raise DESCRIBE_DELAY_S in .env or try again in a minute."
