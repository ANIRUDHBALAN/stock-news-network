"""Step 1: build the company list, filter the news, compute abnormal returns.

Reads : FNSPID news CSV (streamed in chunks), FNSPID price zip, Wikipedia S&P 500 table
Writes: results/companies.csv, data/news.parquet, data/sentences.parquet,
        data/returns.parquet, data/ar.parquet, results/data_report.json

The slow part (streaming 23 GB of news) is cached in data/cache/ for the FULL company
list, so quick runs and reruns reuse it. Use --rebuild to redo it.
"""
import io
import sys
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

import config
from common import (check, finish, load_json, make_matcher, save_json, say, split_sentences,
                    start)

NEWS_CACHE = config.CACHE_DIR / "news_filtered.parquet"
SENT_CACHE = config.CACHE_DIR / "sentences_filtered.parquet"
SP500_CACHE = config.CACHE_DIR / "sp500_table.csv"


# --------------------------------------------------------------------------
# Downloads
# --------------------------------------------------------------------------
def ensure_raw_files():
    """Download the FNSPID files from Hugging Face if they are not on disk yet."""
    from huggingface_hub import hf_hub_download
    for path, name in [(config.PRICE_ZIP, "Stock_price/full_history.zip"),
                       (config.NEWS_CSV, "Stock_news/nasdaq_exteral_data.csv")]:
        if not path.exists():
            print(f"  downloading {name} (this is large) ...")
            hf_hub_download(repo_id=config.HF_REPO, filename=name, repo_type="dataset",
                            local_dir=config.RAW_DIR)


def sp500_table():
    """The Wikipedia S&P 500 table (cached so we only download it once)."""
    if not SP500_CACHE.exists():
        req = urllib.request.Request(config.SP500_URL,
                                     headers={"User-Agent": "news-ripples-course-project/1.0"})
        html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
        pd.read_html(io.StringIO(html))[0].to_csv(SP500_CACHE, index=False)
    return pd.read_csv(SP500_CACHE)


# --------------------------------------------------------------------------
# Companies
# --------------------------------------------------------------------------
def price_files():
    """Dict TICKER -> file name inside the price zip (file names have mixed case)."""
    with zipfile.ZipFile(config.PRICE_ZIP) as z:
        names = [n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")]
    files = {n.split("/")[-1][:-4].upper(): n for n in names}
    for new, old in config.TICKER_RENAMES.items():
        if new not in files and old in files:
            files[new] = files[old]
    return files


def build_companies(files):
    """All companies of our sectors (full list, before the quick-mode cut)."""
    sp = sp500_table()
    keep = sp["GICS Sector"].isin(config.SECTORS) | sp["GICS Sub-Industry"].isin(config.SUB_INDUSTRIES)
    df = sp.loc[keep, ["Symbol", "Security", "GICS Sector", "GICS Sub-Industry"]]
    df.columns = ["ticker", "name", "sector", "sub_industry"]
    extra = pd.DataFrame([(t, *v) for t, v in config.EXTRA_COMPANIES.items()], columns=df.columns)
    df = pd.concat([df, extra]).drop_duplicates("ticker").reset_index(drop=True)
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)
    df["has_prices"] = df["ticker"].isin(files)
    return df


# --------------------------------------------------------------------------
# Prices
# --------------------------------------------------------------------------
def load_returns(tickers, files):
    """Wide table of daily log returns (rows = trading days, columns = tickers)."""
    series = {}
    with zipfile.ZipFile(config.PRICE_ZIP) as z:
        for t in tickers:
            p = pd.read_csv(z.open(files[t]), usecols=["date", "adj close"], parse_dates=["date"])
            p = p.drop_duplicates("date").set_index("date").sort_index()["adj close"]
            p = p[(p.index >= pd.Timestamp(config.START) - pd.Timedelta(days=10))
                  & (p.index <= config.END) & (p > 0)]
            series[t] = np.log(p).diff()
    ret = pd.DataFrame(series).sort_index()
    ret = ret[ret.index >= config.START]
    ret = ret[ret.notna().mean(axis=1) >= 0.5]          # drop holidays / broken days
    return ret


def abnormal_returns(ret):
    """Abnormal return = stock return minus the average return of all our companies that day."""
    return ret.sub(ret.mean(axis=1), axis=0)


# --------------------------------------------------------------------------
# News
# --------------------------------------------------------------------------
def stream_news(companies):
    """Read the big CSV in chunks; keep our tickers in 2021-2023.

    Returns (news, sentences). `sentences` holds only sentences that name two or
    more of our companies, so the article text never has to be stored.
    """
    tickers = set(companies["ticker"])
    find = make_matcher(companies)
    cols = ["Date", "Article_title", "Stock_symbol", "Url", "Publisher", "Article"]
    news_parts, sent_rows = [], []
    t0, n_read = time.time(), 0
    reader = pd.read_csv(config.NEWS_CSV, usecols=cols, dtype=str, chunksize=config.CHUNK_ROWS,
                         on_bad_lines="skip")
    try:
        for i, chunk in enumerate(reader):
            n_read += len(chunk)
            sym = chunk["Stock_symbol"].fillna("").str.upper().str.replace(".", "-", regex=False)
            sym = sym.replace({old: new for new, old in config.TICKER_RENAMES.items()})
            year = chunk["Date"].fillna("").str[:4]
            chunk = chunk[sym.isin(tickers) & year.isin(["2021", "2022", "2023"])].copy()
            chunk["Stock_symbol"] = sym[chunk.index]
            if len(chunk):
                chunk["has_article"] = chunk["Article"].fillna("").str.len() > 0
                for row in chunk[chunk["has_article"]].itertuples():
                    if len(find(row.Article)) < 2:
                        continue
                    for s in split_sentences(row.Article):
                        names = find(s)
                        if len(names) >= 2:
                            sent_rows.append((row.Url, row.Stock_symbol, row.Date, s,
                                              "|".join(sorted(names))))
                news_parts.append(chunk.drop(columns="Article"))
            if i % 20 == 0:
                kept = sum(len(p) for p in news_parts)
                print(f"    {n_read:>11,} rows read, {kept:,} kept, {len(sent_rows):,} sentences, "
                      f"{(time.time()-t0)/60:.1f} min")
    except pd.errors.ParserError as e:   # e.g. a half-downloaded file
        print(f"  WARNING: stopped reading the news file early: {e}")
    news = pd.concat(news_parts, ignore_index=True)
    news.columns = ["published", "title", "ticker", "url", "publisher", "has_article"]
    sents = pd.DataFrame(sent_rows, columns=["url", "ticker", "published", "sentence", "companies"])
    return news, sents, n_read


def to_trading_day(published, trading_days):
    """News after 16:00 US/Eastern counts for the next trading day."""
    ts = pd.to_datetime(published.str.replace(" UTC", "", regex=False), errors="coerce", utc=True)
    et = ts.dt.tz_convert("US/Eastern")
    day = et.dt.normalize().dt.tz_localize(None)
    after_close = (et.dt.hour * 60 + et.dt.minute) >= 16 * 60
    day = day + pd.to_timedelta(after_close.astype(int), unit="D")
    days = pd.DatetimeIndex(trading_days)
    pos = days.searchsorted(day.fillna(pd.Timestamp("2100-01-01")))
    out = pd.Series(pd.NaT, index=published.index, dtype="datetime64[ns]")
    ok = pos < len(days)
    out[ok] = days[pos[ok]]
    return out


def main():
    """Run step 1."""
    diag = start("1_prepare_data")
    ensure_raw_files()
    files = price_files()
    all_companies = build_companies(files)
    missing_prices = all_companies.loc[~all_companies["has_prices"], "ticker"].tolist()
    companies = all_companies[all_companies["has_prices"]].copy()
    if config.QUICK:
        companies = companies[companies["ticker"].isin(config.QUICK_TICKERS)]
    companies.to_csv(config.RESULTS_DIR / "companies.csv", index=False)
    print(f"  {len(companies)} companies with price files")

    # prices -> returns -> abnormal returns
    ret = load_returns(companies["ticker"].tolist(), files)
    ar = abnormal_returns(ret)
    ret.to_parquet(config.DATA_DIR / "returns.parquet")
    ar.to_parquet(config.DATA_DIR / "ar.parquet")

    # news (cached for the full company list)
    info_path = config.CACHE_DIR / "stream_info.json"
    news_bytes = config.NEWS_CSV.stat().st_size
    info = load_json(info_path, {})
    if ("--rebuild" in sys.argv or not NEWS_CACHE.exists()
            or info.get("news_file_bytes") != news_bytes):
        news, sents, n_read = stream_news(all_companies[all_companies["has_prices"]])
        news.to_parquet(NEWS_CACHE)
        sents.to_parquet(SENT_CACHE)
        save_json({"rows_read": n_read, "news_file_bytes": news_bytes}, info_path)
    news = pd.read_parquet(NEWS_CACHE)
    sents = pd.read_parquet(SENT_CACHE)

    tickers = set(companies["ticker"])
    news = news[news["ticker"].isin(tickers)].copy()
    news["date"] = to_trading_day(news["published"], ar.index)
    news = news.dropna(subset=["date"])
    news = news[(news["date"] >= config.START) & (news["date"] <= config.END)]
    news = news.drop_duplicates(["url", "ticker"]).reset_index(drop=True)
    news.to_parquet(config.DATA_DIR / "news.parquet")

    sents = sents[sents["companies"].map(lambda c: len(set(c.split("|")) & tickers) >= 2)].copy()
    sents["companies"] = sents["companies"].map(lambda c: "|".join(x for x in c.split("|") if x in tickers))
    sents["date"] = to_trading_day(sents["published"], ar.index)
    sents = sents.drop_duplicates(["url", "sentence"]).reset_index(drop=True)
    sents.to_parquet(config.DATA_DIR / "sentences.parquet")

    # ---------------------------------------------------------------- diagnostics
    print("\n  DIAGNOSTICS")
    per_year = news["date"].dt.year.value_counts().sort_index()
    for y, n in per_year.items():
        say(diag, f"news rows {y}: {n:,}")
    news_days = news.drop_duplicates(["ticker", "date"]).groupby("ticker").size()
    n_20 = int((news_days >= 20).sum())
    need = 20 if config.QUICK else 100
    check(diag, "companies with >=20 news days", "PASS" if n_20 >= need else "WARN",
          f"{n_20} of {len(companies)}")
    date_only = float((news["published"].str[11:19] == "00:00:00").mean())
    say(diag, f"timestamps that are date only (00:00): {date_only:.1%} -> the 16:00 cut-off rarely applies; "
              f"the day 0 + day 1 window covers after-close news")
    share_art = float(news["has_article"].mean()) if len(news) else 0.0
    say(diag, f"share of news rows with article text: {share_art:.1%}")
    say(diag, f"sentences naming >=2 of our companies: {len(sents):,}")
    check(diag, "companies missing price files", "PASS" if not missing_prices else "WARN",
          ", ".join(missing_prices) or "none")
    no_news = sorted(tickers - set(news["ticker"]))
    say(diag, f"companies without any news: {', '.join(no_news) or 'none'}")
    mean_ar = float(ar.mean(axis=1).abs().max())
    check(diag, "daily mean abnormal return ~ 0", "PASS" if mean_ar < 1e-6 else "FAIL", f"{mean_ar:.2e}")
    sd = ar.std()
    med_sd = float(sd.median())
    check(diag, "abnormal-return sd within 0.5%-5% per day",
          "PASS" if 0.005 <= med_sd <= 0.05 else "WARN",
          f"median {med_sd:.2%}, range {sd.min():.2%} to {sd.max():.2%}")

    coverage = news.groupby(["ticker", news["date"].dt.year]).size().unstack(fill_value=0)
    coverage = coverage.reindex(sorted(tickers), fill_value=0)
    coverage.to_csv(config.RESULTS_DIR / "news_coverage.csv")
    thin_train = sorted(coverage.index[coverage.drop(columns=[2023], errors="ignore").sum(axis=1) < 20])
    say(diag, f"companies with <20 headlines in 2021-2022 (cannot be news sources in the network): "
              f"{len(thin_train)}")
    per_month = news.groupby(news["date"].dt.to_period("M")).size()
    save_json({
        "n_companies": len(companies), "n_news_rows": len(news),
        # price files can exist but end before START (FNSPID files that stop on 2020-07-02)
        "n_companies_with_prices": int(ret.notna().any().sum()),
        "companies_without_prices": sorted(ret.columns[ret.isna().all()].tolist()),
        "companies_label": f"{len(companies)} selected, {int(ret.notna().any().sum())} with 2021–2023 prices",
        "n_tickers_with_news": int(news["ticker"].nunique()),
        "news_per_year": {str(k): int(v) for k, v in per_year.items()},
        "news_per_month": {str(k): int(v) for k, v in per_month.items()},
        "companies_with_20_news_days": n_20, "share_with_article": share_art,
        "n_sentences_two_companies": len(sents), "missing_price_files": missing_prices,
        "companies_without_news": no_news, "n_trading_days": len(ar),
        "companies_thin_in_training": thin_train, "share_date_only_timestamps": date_only,
        "sectors": companies["sector"].value_counts().to_dict(),
        "median_ar_sd": med_sd,
    }, config.RESULTS_DIR / "data_report.json")
    finish(diag)


if __name__ == "__main__":
    main()
