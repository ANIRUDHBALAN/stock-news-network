"""Small helpers shared by the numbered scripts.

- timing and the DIAGNOSTICS block (printed, appended to results/diagnostics.txt,
  and stored as PASS/WARN/FAIL in results/checks.json)
- reading/writing JSON
- finding company names in text (alias matching)
"""
import json
import re
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

import config

# Windows consoles default to cp1252; headlines contain characters it cannot print.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# --------------------------------------------------------------------------
# JSON
# --------------------------------------------------------------------------
def _to_plain(x):
    """Turn numpy/pandas values into plain Python so json can write them."""
    if isinstance(x, dict):
        return {str(k): _to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_plain(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp, datetime)):
        return str(x.date()) if hasattr(x, "date") else str(x)
    return x


def save_json(obj, path):
    """Write obj as pretty JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_plain(obj), f, indent=2, ensure_ascii=False)


def load_json(path, default=None):
    """Read JSON, or return `default` if the file does not exist."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------
def start(step):
    """Print a header and return a diagnostics record for this step."""
    print(f"\n=== {step} {'(QUICK MODE)' if config.QUICK else ''} ===")
    return {"step": step, "t0": time.time(), "lines": [], "checks": []}


def say(diag, text):
    """Print a diagnostics line and remember it for diagnostics.txt."""
    print("  " + text)
    diag["lines"].append(text)


def check(diag, name, status, value, note=""):
    """Record one PASS/WARN/FAIL check."""
    assert status in ("PASS", "WARN", "FAIL")
    diag["checks"].append({"check": name, "status": status, "value": value, "note": note})
    say(diag, f"[{status}] {name}: {value}" + (f"  ({note})" if note else ""))


def finish(diag):
    """Print the timing, append the block to diagnostics.txt, update checks.json."""
    secs = time.time() - diag["t0"]
    print(f"\n  {diag['step']} finished in {secs/60:.1f} min")
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(config.RESULTS_DIR / "diagnostics.txt", "a", encoding="utf-8") as f:
        f.write(f"\n--- DIAGNOSTICS {diag['step']} ({stamp}, {secs/60:.1f} min) ---\n")
        for line in diag["lines"]:
            f.write(line + "\n")
    path = config.RESULTS_DIR / "checks.json"
    all_checks = load_json(path, {})
    # when only one event mode was rerun (--mode=...), keep the other mode's checks
    others = [m for m in config.EVENT_MODES if m not in config.MODES]
    kept = [c for c in all_checks.get(diag["step"], []) if any(f"[{m}]" in c["check"] for m in others)]
    all_checks[diag["step"]] = kept + diag["checks"]
    save_json(all_checks, path)


def has_fail(steps=None):
    """True if any recorded check (optionally only for `steps`) is FAIL."""
    all_checks = load_json(config.RESULTS_DIR / "checks.json", {})
    for step, checks in all_checks.items():
        if steps and step not in steps:
            continue
        if any(c["status"] == "FAIL" for c in checks):
            return True
    return False


# --------------------------------------------------------------------------
# Companies
# --------------------------------------------------------------------------
def load_companies():
    """The company list written by 1_prepare_data.py (quick mode: 30 tickers)."""
    df = pd.read_csv(config.RESULTS_DIR / "companies.csv")
    return df


_SUFFIXES = r"(,?\s+(Inc\.?|Incorporated|Corporation|Corp\.?|Company|Co\.?|plc|PLC|Ltd\.?|"
_SUFFIXES += r"Limited|Holdings|Holding|Group|N\.V\.|S\.A\.|& Co\.?))+$"


def make_aliases(ticker, name):
    """All the strings we accept as a mention of this company."""
    name = name.strip()
    short = re.sub(_SUFFIXES, "", name).strip(" ,")
    short = re.sub(r"^The\s+", "", short)
    aliases = {name, short} | set(config.ALIAS_EXTRA.get(ticker, []))
    aliases = {a for a in aliases if len(a) >= 3 or a in config.ALIAS_EXTRA.get(ticker, [])}
    return {a for a in aliases if a not in config.ALIAS_BLOCKLIST}


def alias_table(companies):
    """Dict alias -> ticker. Aliases claimed by two companies are dropped."""
    table, clash = {}, set()
    for t, n in zip(companies["ticker"], companies["name"]):
        for a in make_aliases(t, n):
            if a in table and table[a] != t:
                clash.add(a)
            table[a] = t
    for a in clash:
        del table[a]
    return table


def trie_regex(words):
    """One regex that matches any of `words`, built as a character trie.

    A plain "a|b|c|..." pattern with hundreds of names is slow; the trie shares
    common prefixes so matching stays fast on gigabytes of text.
    """
    trie = {}
    for w in words:
        node = trie
        for ch in w:
            node = node.setdefault(ch, {})
        node[""] = {}

    def pattern(node):
        ends_here = "" in node
        branches = [re.escape(ch) + pattern(child)
                    for ch, child in sorted(node.items()) if ch != ""]
        if not branches:
            return ""
        if len(branches) == 1 and not ends_here:
            return branches[0]
        body = "(?:" + "|".join(branches) + ")"
        return body + "?" if ends_here else body

    return re.compile(r"(?<!\w)(" + pattern(trie) + r")(?!\w)")


_TICKER_RE = re.compile(r"\((?:(NYSE|NASDAQ|Nasdaq|NYSE American|NYSEARCA)\s*:\s*)?([A-Z]{1,5})\)")


def make_matcher(companies):
    """Return a function text -> set of tickers mentioned in the text."""
    table = alias_table(companies)
    regex = trie_regex(sorted(table, key=len, reverse=True))
    tickers = set(companies["ticker"])

    def find(text):
        found = {table[m] for m in regex.findall(text)}
        for exchange, tick in _TICKER_RE.findall(text):
            # bare "(C)" or "(IT)" is too ambiguous: short tickers need an exchange
            if tick in tickers and (exchange or len(tick) >= 3):
                found.add(tick)
        return found

    return find


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])|\n+")


def split_sentences(text, max_len=600):
    """Rough sentence splitter; very long 'sentences' (tables, lists) are dropped."""
    parts = (s.strip() for s in _SENT_SPLIT.split(text))
    return [s for s in parts if 20 <= len(s) <= max_len]
