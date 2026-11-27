# Stock News Network

**When a company gets good or bad news, which other companies move with it, and can the news text reveal those links?**

DTU 02805 *Social Graphs and Interactions*, final project.

Website: https://anirudhbalan.github.io/stock-news-network/

## What it does

1. **Reaction network (prices):** a link X → Y when Y makes an unusual move on X's news days more often than on random days (2021–2022).
2. **Text network (news):** links between companies that are mentioned together in news articles, with hand-labelled relation types (supplier, customer, competitor, partner).
3. **Comparison and prediction:** do the two networks agree, do links cross sectors, and do the 2021–2022 links predict moves in 2023?
4. **Case study:** Nvidia's news days, and 25 May 2023 in detail.

Data: FNSPID (Dong et al., 2024), news and prices for S&P 500 companies in IT, Industrials, Materials and banks, 2021–2023.

## Folders

| Path | What |
|---|---|
| `1_prepare_data.py` … `6_build_site.py` | the pipeline, run in order |
| `run_all.py` | runs all steps (`--quick` for a fast test on 30 companies) |
| `config.py` | all settings: paths, dates, thresholds, seeds |
| `results/` | numbers behind the site (`results.json`) and run diagnostics |
| `figures/`, `report_figures/` | figures for the report |
| `site_simple/`, `site_templates/` | website templates |
| `docs/` | the published website |

See [COMMANDS.md](COMMANDS.md) for every command.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

The raw data (about 24 GB) downloads on the first run to `~/fnspid_raw/`, so `data/` is not in this repository.

To preview the website locally:

```bash
python -m http.server 8000 --directory docs
```

Then open http://localhost:8000.

## References

- Cohen, L. & Frazzini, A. (2008). Economic Links and Predictable Returns. *Journal of Finance* 63(4).
- Dong, Z., Fan, X. & Peng, Z. (2024). FNSPID: A Comprehensive Financial News Dataset in Time Series. arXiv:2402.06698.
- Araci, D. (2019). FinBERT. arXiv:1908.10063.
