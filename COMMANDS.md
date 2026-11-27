# Commands: what to run for what

Run everything from the project folder with the virtual environment switched on:

```powershell
.venv\Scripts\activate            # Windows (PowerShell or cmd)
source .venv/bin/activate         # macOS / Linux
```

`run_all.py` is the one file you need. It runs the numbered scripts in order, stops if a step crashes, refuses to build figures or the site while a check is `FAIL`, and ends with a one-screen summary.

## Everyday commands

| I want to... | Command |
|---|---|
| Run everything (full data) | `python run_all.py` |
| Test the whole chain fast (30 companies) | `python run_all.py --quick` |
| See the summary of the last run (checks + 5 headline numbers) | `python run_all.py --summary` |
| Same for the last quick run | `python run_all.py --quick --summary` |
| Rerun from a step onwards (e.g. after changing `config.py`) | `python run_all.py --from 3` |
| Run a single step | `python run_all.py --only 5` |
| Score the hand-label files, then refresh results, figures and site | `python run_all.py --validate` |
| Export all findings as tables (Markdown + text + JSON) | `python export_findings.py` -> `results/findings.md`, `findings.txt`, `findings_summary.json` (also runs at the end of `run_all.py`) |
| Build figures and site even though a check is FAIL | `python run_all.py --from 5 --force` |
| Re-read the 23 GB news file (e.g. after changing the company list) | `python run_all.py --rebuild` |
| Redo steps 3-6 for one event definition only (the other's results are kept) | `python run_all.py --from 3 --mode sentiment` (or `--mode shock`) |

Flags combine: `python run_all.py --quick --from 2`.

## Which step to rerun after a change

| You changed... | Rerun from |
|---|---|
| sectors / company list / dates in `config.py` | `--from 1` (add `--rebuild` if new companies were added) |
| `EVENT_THRESHOLD`, `SHOCK_SD`, `EVENT_MODE` (which mode the site shows first), news-type rules, LLM settings | `--from 2` |
| `MIN_EVENTS`, `N_NULL`, `FDR_Q`, placebo settings | `--from 3` |
| `TOP_K`, `N_SHUFFLES`, `N_BOOT`, case-study windows | `--from 4` |
| a figure | `--from 5` |
| the website text (`site_templates/*.html`) or its look and charts (`site_templates/assets/`) | `--only 6` |
| a chart's data or a paper figure (`5_figures.py`) | `--from 5` |

## The steps (each can also be run on its own)

| Step | Command | What it does | Time (full run) |
|---|---|---|---|
| 1 | `python 1_prepare_data.py` | company list, filter the news, abnormal returns | ~30-60 min the first time (streams 23 GB), then about 1 min |
| 2 | `python 2_nlp.py` | FinBERT sentiment, events, news types, LLM links, label files | ~5-15 min the first time (GPU), then cached |
| 2 | `python 2_nlp.py --validate` | only score the filled-in label files | seconds |
| 3 | `python 3_networks.py` | reaction network + random-day null + placebo, text networks | a few minutes |
| 4 | `python 4_analysis.py` | answers Q1-Q5 -> `results/results.json` | a few minutes |
| 5 | `python 5_figures.py` | chart data -> `docs_full/data/*.json`; paper figures -> `figures/*.png` + `*.pdf` (matplotlib, 300 dpi) | ~1 min |
| 6 | `python 6_build_site.py` | website -> `docs/` (short, published) and `docs_full/` (full) | seconds |

Add `--quick` to any of them to use the 30-company test set. Steps 3 and 4 run **both** event definitions
(shock and sentiment, see `config.py`); add `--mode=shock` or `--mode=sentiment` to run one.

## Things a human has to do

1. **LLM key (for the relation network).** Copy `.env.example` to `.env` and paste your key: `ANTHROPIC_API_KEY=sk-ant-...`. Then run `python run_all.py --from 2`. Without a key, step 2 skips the LLM and the co-mention network is used instead. Calls are cached in `data/cache/llm_cache.jsonl`, so you only pay once. The cost so far is printed in the step 2 diagnostics.
2. **Hand labels.** Fill in `data/label_sentiment.csv` (column `human_label`: `positive`, `negative` or `neutral`) and `data/label_relations.csv` (column `human_correct`: `1` or `0`). Then run `python run_all.py --validate`. These files are never overwritten once they exist.
3. **GitHub Pages.** Push the repo, then on GitHub: Settings → Pages → Source: *Deploy from a branch* → `main`, folder `/docs`.

## Where things end up

| Path | What |
|---|---|
| `results/diagnostics.txt` | every DIAGNOSTICS block, newest at the bottom: **read it after every run** |
| `results/checks.json` | every check as PASS / WARN / FAIL |
| `results/results.json` | all numbers used on the website |
| `results/*.csv` | network edges, prediction summary, communities |
| `figures/*.png` | figures for the paper |
| `docs/*.html` | the published website, one file per tab (preview with the command below) |
| `docs/data/*.json` | the numbers the D3 charts draw (written by step 5 from `results/`, copied by step 6) |
| `results/quick/`, `figures/quick/`, `docs_quick/` | the same outputs from `--quick` runs |
| `data/` | intermediate data (not committed) |
| `~/fnspid_raw/` | the raw FNSPID downloads (23.8 GB, outside OneDrive) |

## Previewing the website locally

There are two versions, built together by step 6 from the same data:

| Folder | What | Text lives in |
|---|---|---|
| `docs/` | short site (published): plain short explanations, light-only | `site_simple/` |
| `docs_full/` | full site: every table and detail, light and dark mode (not in the repository) | `site_templates/` |

GitHub Pages serves the `/docs` folder. Preview the full one with `python -m http.server 8000 --directory docs_full`.

```powershell
python -m http.server 8000 --directory docs
```

Then open http://localhost:8000. Opening `docs/index.html` straight from the folder does **not** work: the charts load their
data with `d3.json`, which browsers block for `file://` pages. Use the switch in the top bar to change between
shock and sentiment events; the choice follows you to the other tabs.
