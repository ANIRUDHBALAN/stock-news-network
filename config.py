"""All settings for the News Ripples project live here.

Change a value here and rerun; no other file hard-codes paths, dates or thresholds.

Quick mode: if a script is started with `--quick`, it only uses QUICK_TICKERS and
writes to separate folders (data/quick, results/quick, figures/quick, docs_quick),
so a quick test never overwrites the real results.
"""
import os
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Mode
# --------------------------------------------------------------------------
QUICK = "--quick" in sys.argv
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent

# The raw FNSPID files are big (23 GB). Keep them OUTSIDE OneDrive/the repo.
# Override with the environment variable FNSPID_RAW_DIR if you put them elsewhere.
RAW_DIR = Path(os.environ.get("FNSPID_RAW_DIR", Path.home() / "fnspid_raw"))
NEWS_CSV = Path(os.environ.get("FNSPID_NEWS_CSV",
                               RAW_DIR / "Stock_news" / "nasdaq_exteral_data.csv"))
PRICE_ZIP = RAW_DIR / "Stock_price" / "full_history.zip"
HF_REPO = "Zihan1004/FNSPID"

_suffix = "quick" if QUICK else ""
DATA_DIR = ROOT / "data" / _suffix
RESULTS_DIR = ROOT / "results" / _suffix
FIG_DIR = ROOT / "figures" / _suffix
DOCS_DIR = ROOT / ("docs_quick" if QUICK else "docs_full")    # full site + chart data (not published)
DOCS2_DIR = ROOT / ("docs2_quick" if QUICK else "docs")       # the short site, published on GitHub Pages
CACHE_DIR = ROOT / "data" / "cache"      # shared by quick and full runs

for _d in (DATA_DIR, RESULTS_DIR, FIG_DIR, DOCS_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# --------------------------------------------------------------------------
# Period
# --------------------------------------------------------------------------
START = "2021-01-01"
END = "2023-12-31"
TRAIN_END = "2022-12-31"   # the reaction network is learned on 2021-2022
TEST_START = "2023-01-01"  # ...and tested on 2023

# --------------------------------------------------------------------------
# Companies
# --------------------------------------------------------------------------
SECTORS = ["Information Technology", "Materials", "Industrials"]
SUB_INDUSTRIES = ["Diversified Banks", "Regional Banks"]

# Delisted banks (not in today's S&P 500 table). Added if they have price files.
EXTRA_COMPANIES = {
    "SIVB": ("SVB Financial Group", "Financials", "Regional Banks"),
    "FRC": ("First Republic Bank", "Financials", "Regional Banks"),
    "SBNY": ("Signature Bank", "Financials", "Regional Banks"),
    "PACW": ("PacWest Bancorp", "Financials", "Regional Banks"),
}

# Companies whose ticker changed: FNSPID files use the old ticker.  new -> old
TICKER_RENAMES = {"BALL": "BLL", "AXON": "AAXN"}

# 30 well-known tickers for `--quick` test runs.
QUICK_TICKERS = [
    "NVDA", "AMD", "INTC", "AAPL", "MSFT", "AVGO", "QCOM", "MU", "TXN", "AMAT",
    "LRCX", "ORCL", "CSCO", "IBM", "JPM", "BAC", "C", "WFC", "USB", "PNC",
    "TFC", "SIVB", "FRC", "CAT", "DE", "BA", "GE", "NUE", "FCX", "LIN",
]

# Extra ways news text names a company (added to names from the Wikipedia table).
ALIAS_EXTRA = {
    "NVDA": ["Nvidia", "NVIDIA"], "AMD": ["AMD"], "AAPL": ["Apple"],
    "MSFT": ["Microsoft"], "IBM": ["IBM"], "INTC": ["Intel"],
    "JPM": ["JPMorgan", "JP Morgan", "J.P. Morgan"], "BAC": ["Bank of America", "BofA"],
    "C": ["Citigroup", "Citi"], "WFC": ["Wells Fargo"], "USB": ["U.S. Bancorp", "US Bancorp"],
    "PNC": ["PNC"], "TFC": ["Truist"], "SIVB": ["SVB", "Silicon Valley Bank"],
    "FRC": ["First Republic"], "SBNY": ["Signature Bank"], "PACW": ["PacWest"],
    "GE": ["General Electric"], "BA": ["Boeing"], "CAT": ["Caterpillar"],
    "DE": ["Deere", "John Deere"], "AVGO": ["Broadcom"], "TXN": ["Texas Instruments"],
    "QCOM": ["Qualcomm"], "MU": ["Micron"], "AMAT": ["Applied Materials"],
    "LRCX": ["Lam Research"], "KLAC": ["KLA"], "CSCO": ["Cisco"], "ORCL": ["Oracle"],
    "CRM": ["Salesforce"], "NUE": ["Nucor"], "FCX": ["Freeport-McMoRan"],
    "LMT": ["Lockheed Martin", "Lockheed"], "RTX": ["Raytheon"],
    "NOC": ["Northrop Grumman", "Northrop"], "UNP": ["Union Pacific"],
    "NSC": ["Norfolk Southern"], "WAB": ["Wabtec"], "MMM": ["3M"],
    "HON": ["Honeywell"], "UPS": ["UPS"], "FDX": ["FedEx"], "DELL": ["Dell"],
    "SWKS": ["Skyworks"], "NXPI": ["NXP"], "CDNS": ["Cadence"], "ON": ["onsemi"],
    "SMCI": ["Supermicro"], "OTIS": ["Otis"], "HPE": ["Hewlett Packard Enterprise"],
    "HPQ": ["HP Inc"], "LIN": ["Linde"], "DOW": ["Dow Inc"],
}
# Aliases that are too ambiguous in normal English (removed if generated).
ALIAS_BLOCKLIST = {
    "Ball", "Crown", "Dover", "Snap", "Target", "Block", "Gen", "Pool", "Dow",
    "Jacobs", "Carrier", "Regions", "Citizens", "Fifth", "First", "General",
    "International", "American", "United", "Global", "Equity", "Live", "Match",
    "Mosaic", "Fair",
}

# --------------------------------------------------------------------------
# NLP
# --------------------------------------------------------------------------
CHUNK_ROWS = 100_000            # rows per chunk when streaming the news CSV
FINBERT_MODEL = "ProsusAI/finbert"
FINBERT_BATCH = 128

# Two ways to define a news event (both are run; EVENT_MODE is the one shown first):
#   "shock":     a company-day with >= 1 headline naming the company AND
#                |own abnormal return| > SHOCK_SD x the company's own 2021-2022 sd.
#                The sign comes from the abnormal return.
#   "sentiment": a company-day whose mean FinBERT score is >= EVENT_THRESHOLD in size.
#                The sign comes from FinBERT.
EVENT_MODE = "shock"
EVENT_MODES = ["shock", "sentiment"]
SHOCK_SD = 2.0
# `--mode=sentiment` on the command line runs only that mode.
_mode_arg = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--mode=")), None)
MODES = [_mode_arg] if _mode_arg else EVENT_MODES
MODE_LABELS = {"shock": "Shock events", "sentiment": "Sentiment events"}

EVENT_THRESHOLD = 0.5           # sentiment mode: |mean headline score| needed for an event
# FNSPID tags an article with the ticker page it appeared on, so some headlines are about
# other firms. True: events only use headlines that name the company (name or ticker).
EVENTS_NEED_NAME = True
TYPE_SIM_THRESHOLD = 0.15       # TF-IDF similarity needed to tag an unmatched headline
SUPPLY_KEYWORDS = ["supplier", "supplies", "supply", "customer", "contract", "order",
                   "partner", "provides", "manufactures"]

LLM_MODEL = "claude-opus-5-5"   # cheaper option: "claude-haiku-5-5"
LLM_EFFORT = "low"
LLM_MAX_CALLS = 2000
LLM_PRICE_PER_MTOK = {"claude-opus-5-5": (4.00, 20.00),     # (input, output) USD
                      "claude-sonnet-5-5": (2.00, 10.00),
                      "claude-haiku-5-5": (0.10, 0.50)}
MIN_RELATIONS = 50              # fewer LLM relations -> use co-mention network
# Hand-labelled relations (one row per company pair per candidate sentence). If this file exists,
# step 2 uses it instead of calling the LLM. relation: supplier_of (source supplies target),
# partner, competitor, none.
RELATIONS_FILE = ROOT / "data" / "relations_new_updated.csv"
RELATION_MIN_CONF = 0.7         # main relation network; all confidences = robustness check
MIN_GROUP_PAIRS = 20            # pooled groups with fewer pairs are flagged "too small to interpret"
# The original Q2 overlap test (and the site's Q2 headline) stays on the co-mention network;
# the relation network is analysed separately in q2_relations (step 4).
Q2_MAIN_TEXT_NETWORK = "comention"
MIN_COMENTION_URLS = 3          # a co-mention edge needs this many shared articles
N_LABEL = 100                   # rows in each hand-label file

# --------------------------------------------------------------------------
# Networks and statistics
# --------------------------------------------------------------------------
MIN_EVENTS = 5                  # a pair needs this many usable source events
N_NULL = 200 if QUICK else 1000 # random-day repetitions per source
FDR_Q = 0.05
PLACEBO_SHIFT_DAYS = (63, 189)  # fake events: shift by ~3 to ~9 months of trading days
TOP_K = 5                       # neighbours used for prediction
N_SHUFFLES = 100 if QUICK else 500
N_BOOT = 300 if QUICK else 1000

# Case studies
SVB_TICKERS = ["SIVB", "FRC", "SBNY", "PACW"]   # first available is used
SVB_WINDOW = ("2023-03-08", "2023-03-17")
NVDA_WINDOW = ("2023-05-24", "2023-05-26")
SVB_SIGN, NVDA_SIGN = -1, +1     # direction of the story: bad news / good news

# Pairs we expect to move together (sanity check of the network).
KNOWN_PAIRS = [
    ("NVDA", "AMD"), ("AMD", "NVDA"), ("JPM", "BAC"), ("BAC", "JPM"),
    ("AAPL", "QCOM"), ("AAPL", "AVGO"), ("AAPL", "SWKS"), ("AAPL", "TXN"),
    ("AAPL", "GLW"), ("SIVB", "FRC"), ("SIVB", "SBNY"), ("SIVB", "PACW"),
    ("SIVB", "CMA"), ("SIVB", "ZION"), ("SIVB", "KEY"), ("FRC", "SIVB"),
]

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42
