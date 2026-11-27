"""Step 2: sentiment, news events, news types, LLM relation extraction, label files.

Reads : data/news.parquet, data/sentences.parquet, results/companies.csv
Writes: data/headlines.parquet  (every headline with its sentiment score and type)
        data/events_shock.parquet, data/events_sentiment.parquet
                                (company-day news events for each event definition, see config.py)
        data/relations.csv      (company links the LLM found in sentences)
        data/label_sentiment.csv, data/label_relations.csv  (for hand labelling)
        results/nlp_report.json, results/validation.json

Run `python 2_nlp.py --validate` after filling in the label files to score them.
Slow steps (FinBERT, LLM) are cached in data/cache/.
"""
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from dotenv import load_dotenv

import config
from common import check, finish, load_companies, load_json, make_matcher, save_json, say, start

FINBERT_CACHE = config.CACHE_DIR / "finbert_scores.parquet"
LLM_CACHE = config.CACHE_DIR / "llm_cache.jsonl"
LABEL_SENT = config.DATA_DIR / "label_sentiment.csv"
LABEL_REL = config.DATA_DIR / "label_relations.csv"
RELATIONS = ["supplier_of", "customer_of", "partner", "competitor", "none"]


# --------------------------------------------------------------------------
# 1. Sentiment
# --------------------------------------------------------------------------
def finbert_scores(titles):
    """FinBERT probabilities for each unique headline (cached on disk)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    cache = pd.read_parquet(FINBERT_CACHE) if FINBERT_CACHE.exists() else pd.DataFrame(
        columns=["title", "p_pos", "p_neg", "p_neu"])
    todo = sorted(set(titles) - set(cache["title"]))
    if todo:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  FinBERT on {len(todo):,} new headlines ({device}) ...")
        tok = AutoTokenizer.from_pretrained(config.FINBERT_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(config.FINBERT_MODEL).to(device).eval()
        labels = {v.lower(): k for k, v in model.config.id2label.items()}
        rows = []
        from tqdm import tqdm
        for i in tqdm(range(0, len(todo), config.FINBERT_BATCH), mininterval=10):
            batch = todo[i:i + config.FINBERT_BATCH]
            enc = tok(batch, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            with torch.no_grad():
                p = torch.softmax(model(**enc).logits, dim=1).cpu().numpy()
            for t, pr in zip(batch, p):
                rows.append((t, pr[labels["positive"]], pr[labels["negative"]], pr[labels["neutral"]]))
        new = pd.DataFrame(rows, columns=["title", "p_pos", "p_neg", "p_neu"])
        cache = pd.concat([cache, new], ignore_index=True)
        cache[["p_pos", "p_neg", "p_neu"]] = cache[["p_pos", "p_neg", "p_neu"]].astype(float)
        cache.to_parquet(FINBERT_CACHE)
    return cache.set_index("title").astype(float)


def lm_scores(titles):
    """Loughran-McDonald lexicon polarity (-1..1) for each headline."""
    import pysentiment2 as ps
    lm = ps.LM()
    return pd.Series([lm.get_score(lm.tokenize(t))["Polarity"] for t in titles], index=titles)


def score_headlines(news):
    """Add sentiment score = p(positive) - p(negative) to every news row."""
    titles = news["title"].fillna("").astype(str)
    news = news.assign(title=titles)
    try:
        probs = finbert_scores(titles.unique().tolist())
        method = "FinBERT (ProsusAI/finbert)"
        p = probs.loc[titles]
        news["p_pos"], news["p_neg"], news["p_neu"] = p["p_pos"].values, p["p_neg"].values, p["p_neu"].values
        news["score"] = news["p_pos"] - news["p_neg"]
        cls = np.array(["positive", "negative", "neutral"])
        news["label"] = cls[np.argmax(news[["p_pos", "p_neg", "p_neu"]].values, axis=1)]
    except Exception as e:   # no torch / no internet: fall back to the lexicon
        print(f"  FinBERT failed ({e}); using the Loughran-McDonald lexicon instead")
        method = "Loughran-McDonald lexicon (pysentiment2)"
        news["score"] = lm_scores(titles.unique().tolist()).loc[titles].values
        news["label"] = np.where(news["score"] > 0.2, "positive",
                                 np.where(news["score"] < -0.2, "negative", "neutral"))
    return news, method


# --------------------------------------------------------------------------
# 2. News type
# --------------------------------------------------------------------------
TYPE_RULES = [  # checked in this order; first match wins
    ("merger", r"\b(merger|merge[sd]?|acquir\w*|acquisition|buyout|takeover|to buy|spin-?off)\b"),
    ("legal", r"\b(lawsuit|sue[sd]?|settle\w*|probe|investigation|antitrust|court|class action|fined?|sec charges|doj)\b"),
    ("guidance", r"\b(guidance|outlook|forecast\w*|raises? (its )?(full-year|fy)|cuts? (its )?(full-year|fy)|sees)\b"),
    ("earnings", r"\b(earnings|eps|quarterly|q[1-4]|results|revenue\w*|profit\w*|beats?|miss(es)?|tops? estimates)\b"),
    ("contract_order", r"\b(contract\w*|orders?|award\w*|wins?|selected|deal with|agreement)\b"),
    ("product_launch", r"\b(launch\w*|unveil\w*|introduc\w*|debut\w*|new (product|chip|model|platform)|releases?)\b"),
    ("policy", r"\b(fed|federal reserve|rate hikes?|regulat\w*|government|congress|tariffs?|sanctions?|ban|export controls?|stimulus|infrastructure|budget|policy|chips act)\b"),
]


def tag_news_types(titles):
    """Keyword rules first; unmatched headlines go to the nearest TF-IDF type centroid."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    low = titles.str.lower()
    types = pd.Series("other", index=titles.index)
    for name, pattern in reversed(TYPE_RULES):      # reversed so earlier rules win
        types[low.str.contains(pattern.replace("(", "(?:"), regex=True)] = name
    by_rule = types != "other"

    vec = TfidfVectorizer(stop_words="english", min_df=3, max_features=30000)
    X = vec.fit_transform(low)
    names = [n for n, _ in TYPE_RULES]
    cent = np.vstack([np.asarray(X[(types == n).values].mean(axis=0)) for n in names])
    cent = cent / np.maximum(np.linalg.norm(cent, axis=1, keepdims=True), 1e-12)
    rest = np.where(~by_rule.values)[0]
    sims = X[rest] @ cent.T
    best, best_sim = sims.argmax(axis=1), sims.max(axis=1)
    ok = best_sim >= config.TYPE_SIM_THRESHOLD
    types.iloc[rest[ok]] = np.array(names)[best[ok]]
    stats = {"by_rule": int(by_rule.sum()), "by_tfidf": int(ok.sum()),
             "other": int((types == "other").sum())}
    return types, stats


# --------------------------------------------------------------------------
# 3. Events
# --------------------------------------------------------------------------
def names_company(news, companies):
    """True where the headline names its own company (alias, '(TICKER)' or the bare ticker)."""
    find = make_matcher(companies)
    out = []
    for title, t in zip(news["title"], news["ticker"]):
        out.append(t in find(title) or (len(t) >= 2 and re.search(rf"\b{re.escape(t)}\b", title) is not None))
    return np.array(out)


def company_days(news, ar):
    """One row per (company, trading day) with news: mean FinBERT score, news type,
    the strongest headline, and the company's own abnormal return that day (in its own sd)."""
    def day_type(t):
        t = t[t != "other"]
        return t.mode().iloc[0] if len(t) else "other"

    g = news.groupby(["ticker", "date"])
    days = g.agg(score=("score", "mean"), n_headlines=("title", "size")).reset_index()
    days["news_type"] = g["news_type"].apply(day_type).values
    top = news.loc[news["score"].abs().groupby([news["ticker"], news["date"]]).idxmax()]
    days["top_title"] = top["title"].values
    ar_long = ar.stack()                                        # (date, ticker) -> abnormal return
    days["ar"] = ar_long.reindex(list(zip(days["date"], days["ticker"]))).values
    sd_train = ar.loc[:config.TRAIN_END].std()                  # each company's own 2021-2022 sd
    days["ar_in_sd"] = days["ar"] / days["ticker"].map(sd_train).values
    return days


def make_events(days, mode):
    """News events for one mode (see config.py).

    shock:     |own abnormal return| > SHOCK_SD sd on a day with a headline naming the company;
               sign = sign of the abnormal return.
    sentiment: |mean FinBERT score| >= EVENT_THRESHOLD; sign = sign of the score.
    """
    if mode == "shock":
        ev = days[days["ar_in_sd"].abs() > config.SHOCK_SD].copy()
        ev["sign"] = np.sign(ev["ar"]).astype(int)
    else:
        ev = days[days["score"].abs() >= config.EVENT_THRESHOLD].copy()
        ev["sign"] = np.sign(ev["score"]).astype(int)
    return ev.reset_index(drop=True)


# --------------------------------------------------------------------------
# 4. Relation extraction with an LLM
# --------------------------------------------------------------------------
def candidate_sentences(sents, companies):
    """Sentences naming >= 2 companies AND a supply word; near-duplicates removed."""
    from rapidfuzz import fuzz, process
    kw = r"\b(?:" + "|".join(config.SUPPLY_KEYWORDS) + r")s?\b"
    c = sents[sents["sentence"].str.contains(kw, case=False, regex=True)].copy()
    c["norm"] = c["sentence"].str.lower().str.replace(r"\s+", " ", regex=True)
    c = c.drop_duplicates("norm")
    keep = []
    for _, grp in c.groupby("companies"):          # fuzzy de-duplication within a company set
        kept_texts = []
        for idx, s in zip(grp.index, grp["norm"]):
            if kept_texts and process.extractOne(s, kept_texts, scorer=fuzz.ratio, score_cutoff=92):
                continue
            kept_texts.append(s)
            keep.append(idx)
    c = c.loc[keep]
    c["key"] = c["norm"].map(lambda s: hashlib.sha1(s.encode()).hexdigest()[:16])
    c = c.sort_values("key")                          # deterministic "random" order
    return c


def write_candidates(cands):
    """data/relation_candidates.csv: one row per candidate sentence.

    `key` is the same id used in relations.csv and the LLM cache. The rows are in the order the
    LLM step uses, so only the first LLM_MAX_CALLS rows are ever sent to the model.
    """
    out = cands[["key", "url", "date", "sentence", "companies"]].copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(config.DATA_DIR / "relation_candidates.csv", index=False)
    return out


SYSTEM_PROMPT = (
    "You extract business relationships between companies from one sentence of financial news. "
    "Only report a relationship the sentence itself states or clearly implies. "
    "supplier_of means source sells parts, products or services to target. "
    "customer_of means source buys from target. partner means a joint venture, alliance or "
    "collaboration. competitor means they compete. If the sentence only lists the companies "
    "together (for example in a market summary), use none."
)


def llm_extract(client, sentence, tickers, names):
    """One LLM call: JSON list of relations between the given tickers."""
    schema = {
        "type": "object",
        "properties": {"relations": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "enum": tickers},
                "target": {"type": "string", "enum": tickers},
                "relation": {"type": "string", "enum": RELATIONS},
                "confidence": {"type": "number"},
            },
            "required": ["source", "target", "relation", "confidence"],
            "additionalProperties": False}}},
        "required": ["relations"], "additionalProperties": False,
    }
    listing = "\n".join(f"- {t}: {names[t]}" for t in tickers)
    prompt = (f"Companies (ticker: name):\n{listing}\n\nSentence:\n\"{sentence}\"\n\n"
              "Return every pair with a relationship (confidence between 0 and 1).")
    kwargs = dict(model=config.LLM_MODEL, max_tokens=4000, system=SYSTEM_PROMPT,
                  messages=[{"role": "user", "content": prompt}],
                  output_config={"effort": config.LLM_EFFORT,
                                 "format": {"type": "json_schema", "schema": schema}})
    if config.LLM_MODEL in ("claude-opus-5-5", "claude-sonnet-5-5"):
        # server-side fallback: if the model declines, the API reruns on a fallback model
        resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                           fallbacks="default", **kwargs)
    else:
        resp = client.messages.create(**kwargs)
    usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
    if resp.stop_reason == "refusal":
        return {"relations": [], "refused": True}, usage
    text = next((b.text for b in resp.content if b.type == "text"), "{}")
    return json.loads(text), usage


def extract_relations(cands, companies, diag):
    """Run (or reuse cached) LLM calls on up to LLM_MAX_CALLS candidate sentences."""
    load_dotenv(config.ROOT / ".env")
    names = dict(zip(companies["ticker"], companies["name"]))
    cache = {}
    if LLM_CACHE.exists():
        for line in LLM_CACHE.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            cache[rec["key"] + rec["model"]] = rec
    cands = cands.head(config.LLM_MAX_CALLS)
    todo = cands[~(cands["key"] + config.LLM_MODEL).isin(cache)]
    cost = load_json(config.CACHE_DIR / "llm_cost.json",
                     {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0})
    status = "ok"
    if len(todo):
        try:
            import anthropic
            client = anthropic.Anthropic()
        except Exception as e:
            client, status = None, f"no client: {e}"
        if client is not None:
            print(f"  LLM: {len(todo)} new calls with {config.LLM_MODEL} ...")
            price_in, price_out = config.LLM_PRICE_PER_MTOK.get(config.LLM_MODEL, (0, 0))

            def work(row):
                tickers = row.companies.split("|")
                return row, llm_extract(client, row.sentence, tickers, names)

            with open(LLM_CACHE, "a", encoding="utf-8") as f, ThreadPoolExecutor(8) as pool:
                futures = [pool.submit(work, r) for r in todo.itertuples()]
                for i, fut in enumerate(as_completed(futures)):
                    try:
                        row, (result, usage) = fut.result()
                    except Exception as e:
                        if "authentication" in str(e).lower() or "api_key" in str(e).lower():
                            status = "skipped: no working API key (put ANTHROPIC_API_KEY in .env)"
                            pool.shutdown(cancel_futures=True)
                            break
                        print(f"    call failed: {e}")
                        continue
                    rec = {"key": row.key, "model": config.LLM_MODEL, "sentence": row.sentence,
                           "result": result, **usage}
                    f.write(json.dumps(rec) + "\n")
                    cache[row.key + config.LLM_MODEL] = rec
                    cost["calls"] += 1
                    cost["input_tokens"] += usage["input_tokens"]
                    cost["output_tokens"] += usage["output_tokens"]
                    cost["usd"] += (usage["input_tokens"] * price_in + usage["output_tokens"] * price_out) / 1e6
                    if i % 100 == 0:
                        print(f"    {i} calls done, ${cost['usd']:.2f} so far")
            save_json(cost, config.CACHE_DIR / "llm_cost.json")

    rows = []
    for r in cands.itertuples():
        rec = cache.get(r.key + config.LLM_MODEL)
        if not rec:
            continue
        allowed = set(r.companies.split("|"))
        for rel in rec["result"].get("relations", []):
            if (rel.get("source") in allowed and rel.get("target") in allowed
                    and rel["source"] != rel["target"] and rel.get("relation") in RELATIONS):
                rows.append((r.key, r.url, r.date, r.sentence, rel["source"], rel["target"],
                             rel["relation"], float(rel.get("confidence", 0))))
    rels = pd.DataFrame(rows, columns=["key", "url", "date", "sentence", "source", "target",
                                       "relation", "confidence"])
    n_used = int(sum((k + config.LLM_MODEL) in cache for k in cands["key"]))
    return rels, {"status": status, "candidates_used": n_used, **cost}


def read_relations_file(cands, companies):
    """Hand-labelled relations from config.RELATIONS_FILE, checked against the candidate sentences."""
    rels = pd.read_csv(config.RELATIONS_FILE)
    need = ["key", "url", "date", "sentence", "source", "target", "relation", "confidence"]
    missing = [c for c in need if c not in rels.columns]
    if missing:
        raise ValueError(f"{config.RELATIONS_FILE.name} is missing columns: {missing}")
    rels = rels[need].copy()
    tickers = set(companies["ticker"])
    allowed = dict(zip(cands["key"], cands["companies"].str.split("|").map(set)))
    ok = (rels["relation"].isin(RELATIONS) & rels["source"].isin(tickers) & rels["target"].isin(tickers)
          & (rels["source"] != rels["target"]) & rels["confidence"].between(0, 1))
    in_sentence = [k in allowed and s in allowed[k] and t in allowed[k]
                   for k, s, t in zip(rels["key"], rels["source"], rels["target"])]
    bad = int((~ok).sum())
    not_in_sentence = int((~pd.Series(in_sentence, index=rels.index)).sum())
    rels = rels[ok].reset_index(drop=True)
    cost = load_json(config.CACHE_DIR / "llm_cost.json",
                     {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0})
    info = {"status": f"not run: relations read from {config.RELATIONS_FILE.name} (hand-labelled)",
            "candidates_used": int(rels["key"].nunique()), **cost}
    check_info = {"rows": len(rels) + bad, "dropped_invalid": bad, "pairs_not_in_their_sentence": not_in_sentence,
                  "candidate_keys_covered": int(cands["key"].isin(rels["key"]).sum()), "n_candidates": len(cands)}
    return rels, info, check_info


# --------------------------------------------------------------------------
# 5. Hand-label files and validation
# --------------------------------------------------------------------------
def write_label_files(news, rels):
    """Write the two files for humans to fill in (never overwrites filled-in files)."""
    rng = np.random.default_rng(config.SEED)
    if not LABEL_SENT.exists():
        uniq = news.drop_duplicates("title")
        s = uniq.iloc[rng.choice(len(uniq), size=min(config.N_LABEL, len(uniq)), replace=False)]
        out = s[["title", "label", "score"]].rename(columns={"label": "model_label", "score": "model_score"})
        out["lm_score"] = lm_scores(out["title"].tolist()).values
        out["human_label"] = ""        # fill in: positive / negative / neutral
        out.to_csv(LABEL_SENT, index=False)
    real = rels[rels["relation"] != "none"]
    if not LABEL_REL.exists() and len(real):
        r = real.iloc[rng.choice(len(real), size=min(config.N_LABEL, len(real)), replace=False)]
        out = r[["sentence", "source", "target", "relation", "confidence"]].copy()
        out["human_correct"] = ""      # fill in: 1 if the relation is right, 0 if not
        out.to_csv(LABEL_REL, index=False)


def validate():
    """Score the hand labels (if filled in). Also compares FinBERT with the lexicon."""
    out = {}
    if LABEL_SENT.exists():
        s = pd.read_csv(LABEL_SENT, dtype={"human_label": str}).fillna({"human_label": ""})
        heads = config.DATA_DIR / "headlines.parquet"
        if heads.exists():   # always compare with the CURRENT model's label
            cur = pd.read_parquet(heads, columns=["title", "label"]).drop_duplicates("title")
            s["model_label"] = s["title"].map(cur.set_index("title")["label"]).fillna(s["model_label"])
        lm_label = np.where(s["lm_score"] > 0.2, "positive", np.where(s["lm_score"] < -0.2, "negative", "neutral"))
        out["model_vs_lexicon_agreement"] = float((lm_label == s["model_label"]).mean())
        p_model = s["model_label"].value_counts(normalize=True)
        p_lm = pd.Series(lm_label).value_counts(normalize=True)
        out["chance_agreement"] = float(sum(p_model.get(k, 0) * p_lm.get(k, 0) for k in p_model.index))
        out["model_label_counts_in_sample"] = s["model_label"].value_counts().to_dict()
        h = s[s["human_label"].str.strip() != ""]
        if len(h):
            hl = h["human_label"].str.strip().str.lower()
            out["sentiment_n_labelled"] = len(h)
            out["sentiment_accuracy"] = float((hl == h["model_label"]).mean())
            out["sentiment_majority_baseline"] = float(hl.value_counts(normalize=True).iloc[0])
            out["lexicon_accuracy"] = float((hl.values == lm_label[h.index]).mean())
            out["sentiment_confusion"] = pd.crosstab(hl, h["model_label"]).to_dict()
    if LABEL_REL.exists():
        r = pd.read_csv(LABEL_REL)
        h = r[r["human_correct"].notna() & (r["human_correct"].astype(str).str.strip() != "")]
        if len(h):
            out["relations_n_labelled"] = len(h)
            out["relation_precision"] = float(h["human_correct"].astype(float).mean())
    save_json(out, config.RESULTS_DIR / "validation.json")
    return out


def report_validation(diag, val):
    """Print validation numbers (or say that labels are still missing)."""
    if "model_vs_lexicon_agreement" in val:
        say(diag, f"FinBERT vs lexicon agreement on the label sample: {val['model_vs_lexicon_agreement']:.0%}")
    if "sentiment_accuracy" in val:
        acc = val["sentiment_accuracy"]
        check(diag, "sentiment accuracy vs hand labels", "PASS" if acc >= 0.6 else "WARN",
              f"{acc:.0%} (n={val['sentiment_n_labelled']}, majority baseline "
              f"{val['sentiment_majority_baseline']:.0%})")
    else:
        say(diag, f"sentiment hand labels not filled in yet: {LABEL_SENT}")
    if "relation_precision" in val:
        say(diag, f"relation precision vs hand labels: {val['relation_precision']:.0%} "
                  f"(n={val['relations_n_labelled']})")
    elif config.RELATIONS_FILE.exists():
        say(diag, f"relations are hand-labelled ({config.RELATIONS_FILE.name}), so no relation label file is needed")
    else:
        say(diag, f"relation hand labels not filled in yet: {LABEL_REL}")


# --------------------------------------------------------------------------
def main():
    """Run step 2 (or only the validation with --validate)."""
    diag = start("2_nlp")
    if "--validate" in sys.argv:
        report_validation(diag, validate())
        prev = load_json(config.RESULTS_DIR / "checks.json", {}).get("2_nlp", [])
        diag["checks"] = [c for c in prev if "hand labels" not in c["check"]] + diag["checks"]
        finish(diag)
        return

    companies = load_companies()
    news = pd.read_parquet(config.DATA_DIR / "news.parquet")
    sents = pd.read_parquet(config.DATA_DIR / "sentences.parquet")

    news, method = score_headlines(news)
    news["news_type"], type_stats = tag_news_types(news["title"])
    news["names_company"] = names_company(news, companies)
    news.to_parquet(config.DATA_DIR / "headlines.parquet")
    ar = pd.read_parquet(config.DATA_DIR / "ar.parquet")
    named_days = company_days(news[news["names_company"]], ar)     # shock mode always needs a naming headline
    sent_days = named_days if config.EVENTS_NEED_NAME else company_days(news, ar)
    events = {m: make_events(named_days if m == "shock" else sent_days, m) for m in config.EVENT_MODES}
    for m, ev in events.items():
        ev.to_parquet(config.DATA_DIR / f"events_{m}.parquet")
    named_days.to_parquet(config.DATA_DIR / "news_days.parquet")

    cands = candidate_sentences(sents, companies)
    write_candidates(cands)
    rel_file_check = None
    if config.RELATIONS_FILE.exists():          # hand-labelled relations replace the LLM
        rels, llm_info, rel_file_check = read_relations_file(cands, companies)
        write_label_files(news, rels.iloc[0:0])  # already validated by hand: no relation label file
    else:
        rels, llm_info = extract_relations(cands, companies, diag)
        write_label_files(news, rels)
    rels.to_csv(config.DATA_DIR / "relations.csv", index=False)
    val = validate()

    # ---------------------------------------------------------------- diagnostics
    print("\n  DIAGNOSTICS")
    say(diag, f"sentiment method: {method}")
    say(diag, f"headlines that name their own company: {news['names_company'].mean():.0%} "
              f"({'only these are used for events' if config.EVENTS_NEED_NAME else 'all headlines used'})")
    uniq = news.drop_duplicates("title")
    shares = uniq["label"].value_counts(normalize=True)
    bad = [k for k in ("positive", "negative", "neutral") if not 0.05 <= shares.get(k, 0) <= 0.90]
    check(diag, "sentiment class shares within 5%-90%", "WARN" if bad else "PASS",
          ", ".join(f"{k} {shares.get(k, 0):.0%}" for k in ("positive", "negative", "neutral")))
    for title, sc in uniq.nlargest(5, "score")[["title", "score"]].values:
        say(diag, f"  most positive {sc:+.2f}: {title[:100]}")
    for title, sc in uniq.nsmallest(5, "score")[["title", "score"]].values:
        say(diag, f"  most negative {sc:+.2f}: {title[:100]}")
    say(diag, f"news types (headlines): rules {type_stats['by_rule']:,}, TF-IDF {type_stats['by_tfidf']:,}, "
              f"other {type_stats['other']:,}")
    event_info = {}
    for m, ev in events.items():
        per_co = ev.groupby("ticker").size()
        event_info[m] = {"n_events": len(ev), "n_pos_events": int((ev["sign"] > 0).sum()),
                         "n_neg_events": int((ev["sign"] < 0).sum()),
                         "events_per_company_median": float(per_co.median()),
                         "n_companies_with_events": int(len(per_co)),
                         "event_types": ev["news_type"].value_counts().to_dict()}
        say(diag, f"[{m}] news events: {len(ev):,} ({event_info[m]['n_pos_events']:,} positive, "
                  f"{event_info[m]['n_neg_events']:,} negative) out of {len(named_days):,} company-days with "
                  f"a naming headline; per company median {per_co.median():.0f}, max {per_co.max()} ({per_co.idxmax()})")
        say(diag, f"[{m}] event types: " + ", ".join(f"{t} {n:,}" for t, n in ev["news_type"].value_counts().items()))
        check(diag, f"[{m}] events found", "PASS" if len(ev) >= 500 else "WARN", f"{len(ev):,}")

    # How do the two definitions relate? On shock days, does FinBERT's sign match the price move?
    shock = events.get("shock")
    if shock is not None and len(shock):
        opinion = shock[shock["score"].abs() >= 0.1]
        agree = float((np.sign(opinion["score"]) == opinion["sign"]).mean()) if len(opinion) else float("nan")
        both = shock.merge(events["sentiment"], on=["ticker", "date"], suffixes=("_shock", "_sent"))
        event_info["agreement"] = {
            "shock_days_with_finbert_opinion": len(opinion), "finbert_sign_matches_return": agree,
            "events_in_both_modes": len(both),
            "sign_agreement_in_both": float((both["sign_shock"] == both["sign_sent"]).mean()) if len(both) else None}
        say(diag, f"on {len(opinion):,} shock days where FinBERT has an opinion (|score| >= 0.1), its sign matches "
                  f"the return {agree:.0%} of the time (coin flip: 50%); {len(both):,} events are in both modes")

    n_rel = int((rels["relation"] != "none").sum())
    say(diag, f"relation candidates: {len(cands):,}; LLM results used: {llm_info['candidates_used']:,}; "
              f"status: {llm_info['status']}")
    say(diag, f"LLM cost so far: {llm_info['calls']} calls, {llm_info['input_tokens']:,} in / "
              f"{llm_info['output_tokens']:,} out tokens, ${llm_info['usd']:.2f} ({config.LLM_MODEL})")
    for k, v in rels["relation"].value_counts().items():
        say(diag, f"  relation {k}: {v}")
    sample = rels[rels["relation"] != "none"]
    for r in sample.sample(min(10, len(sample)), random_state=config.SEED).itertuples():
        say(diag, f"  {r.source} -{r.relation}-> {r.target} ({r.confidence:.2f}): {r.sentence[:120]}")
    if rel_file_check is not None:
        rc = rel_file_check
        n_main = int(((rels["relation"] != "none") & (rels["confidence"] >= config.RELATION_MIN_CONF)).sum())
        say(diag, f"relations file {config.RELATIONS_FILE.name}: {rc['rows']:,} rows, covers "
                  f"{rc['candidate_keys_covered']:,} of {rc['n_candidates']:,} candidate sentences; "
                  f"{n_main} typed relations with confidence >= {config.RELATION_MIN_CONF} (main), {n_rel} in all")
        check(diag, "relations file valid (known tickers and relation names, pair named in its sentence)",
              "PASS" if rc["dropped_invalid"] == 0 and rc["pairs_not_in_their_sentence"] == 0 else "WARN",
              f"{rc['dropped_invalid']} invalid rows dropped, {rc['pairs_not_in_their_sentence']} pairs not in their sentence")
    check(diag, "relations found", "PASS" if n_rel >= config.MIN_RELATIONS else "WARN",
          n_rel, "" if n_rel >= config.MIN_RELATIONS else "co-mention network will be used as fallback")
    report_validation(diag, val)

    save_json({"sentiment_method": method, "class_shares": shares.to_dict(),
               "n_headlines": len(news), "n_unique_headlines": len(uniq),
               "n_company_days": len(named_days), "events": event_info,
               "type_stats": type_stats, "n_candidates": len(cands), "llm": llm_info,
               "llm_model": config.LLM_MODEL, "n_relations": n_rel,
               "relation_counts": rels["relation"].value_counts().to_dict()},
              config.RESULTS_DIR / "nlp_report.json")
    finish(diag)


if __name__ == "__main__":
    main()
