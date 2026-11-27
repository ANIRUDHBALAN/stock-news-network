"""Step 5: data for the website's charts, and the paper figures.

Website: one small JSON file per chart in docs_full/data/ (step 6 copies it to docs/data/). The page's JavaScript (docs/assets/charts.js)
draws them with D3. Every value comes from results/ or data/ files the earlier steps wrote;
missing values are written as null (shown as "n/a") and logged here as warnings.

Paper: static PNG (300 dpi) + PDF versions with matplotlib in figures/, same palette,
PNAS widths (3.4 in single column, 7 in full page).

The analysis is not changed here: this step only reads results.
"""
import json
import math
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from common import check, finish, load_companies, load_json, say, start  # noqa: E402

DATA_OUT = config.DOCS_DIR / "data"
FIG_HTML = config.DOCS_DIR / "fig"          # only the Scattertext page lives here now

# Palette: the course design tokens (light mode), validated for colour-blind safety.
BLUE, GREEN, RED = "#2a78d6", "#1baf7a", "#e34948"
INK, INK2, MUTED, GRID, BASELINE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
GRAY, LIGHT_GRAY = "#898781", "#c9c8c2"
SECTOR_COLOR = {"Information Technology": "#4477cc", "Industrials": "#e07a2f",
                "Materials": "#3d7d33", "Financials": "#9061c2"}
SECTOR_MARKER = {"Information Technology": "o", "Industrials": "s", "Materials": "D", "Financials": "^"}
MODE_COLOR = {"shock": BLUE, "sentiment": "#e07a2f"}
SINGLE, DOUBLE = 3.4, 7.0                   # PNAS column / page width in inches

METHOD_NAMES = {"network": "Network, top-5 links", "network_fdr_only": "Network, significant links only",
                "same_sub_industry": "Whole sub-industry (pooled)", "price_correlation": "5 most price-correlated",
                "same_sector_random": "5 random, same sector", "random": "5 random companies"}
METHOD_KIND = {"network": "network", "network_fdr_only": "network", "same_sub_industry": "sub",
               "price_correlation": "baseline", "same_sector_random": "baseline", "random": "baseline"}
POOLED_GROUPS = ["same sub-industry", "same sector, other sub-industry", "different sector",
                 "linked in news text", "not linked in news text",
                 "text-linked, same sub-industry", "not text-linked, same sub-industry",
                 "text-linked, different sector", "not text-linked, different sector"]

WARNINGS = []


def need(value, what):
    """Return value; if it is missing, remember a warning (the site will show 'n/a')."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        WARNINGS.append(what)
        return None
    return value


def write_json(name, obj):
    """docs/data/<name>.json (NaN -> null)."""
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating, float)):
            return None if not math.isfinite(float(x)) else round(float(x), 6)
        if isinstance(x, np.bool_):
            return bool(x)
        return x
    with open(DATA_OUT / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(clean(obj), f, separators=(",", ":"), ensure_ascii=False)


def ci(d):
    """{'mean','lo','hi'} from a results dict."""
    return {"mean": d.get("mean"), "lo": d.get("lo"), "hi": d.get("hi")}


# ==========================================================================
# 1. JSON for the website
# ==========================================================================
def build_coverage(res, companies):
    """News per month (all and by sector) and the most covered companies."""
    news = pd.read_parquet(config.DATA_DIR / "news.parquet", columns=["ticker", "date"])
    sector = dict(zip(companies["ticker"], companies["sector"]))
    name = dict(zip(companies["ticker"], companies["name"]))
    news["month"] = news["date"].dt.to_period("M").astype(str)
    news["sector"] = news["ticker"].map(sector)
    months = sorted(news["month"].unique())
    sectors = [s for s in SECTOR_COLOR if s in set(news["sector"])]
    by = news.groupby(["month", "sector"]).size().unstack(fill_value=0).reindex(months, fill_value=0)
    top = news.groupby("ticker").size().sort_values(ascending=False).head(8)
    write_json("coverage", {
        "months": months, "sectors": sectors,
        "total": news.groupby("month").size().reindex(months, fill_value=0).tolist(),
        "by_sector": {s: by[s].tolist() for s in sectors},
        "top": [{"ticker": t, "name": name.get(t, t), "sector": sector.get(t), "n": int(n)} for t, n in top.items()],
        "stats": {"headlines": need(res["data"].get("n_news_rows"), "n_news_rows"),
                  "companies": need(res["data"].get("n_companies"), "n_companies"),
                  "companies_priced": res["data"].get("n_companies_with_prices"),
                  "share_with_text": need(res["data"].get("share_with_article"), "share_with_article"),
                  "events": {m: need(res["nlp"]["events"].get(m, {}).get("n_events"), f"n_events {m}")
                             for m in res["mode_order"]}},
    })


def build_sentcheck(res):
    """Bars for the sentiment checks (hand labels if filled in, else lexicon; plus price-sign check)."""
    v, agree = res.get("validation", {}), res["nlp"].get("events", {}).get("agreement", {})
    if "sentiment_accuracy" in v:
        bars = [("FinBERT vs hand labels", v["sentiment_accuracy"], False),
                ("Lexicon vs hand labels", v["lexicon_accuracy"], False),
                ("Majority class", v["sentiment_majority_baseline"], True)]
    else:
        bars = [("FinBERT vs lexicon", v.get("model_vs_lexicon_agreement"), False),
                ("Chance agreement", v.get("chance_agreement"), True)]
    if agree.get("finbert_sign_matches_return") is not None:
        bars += [("FinBERT sign vs shock-day return", agree["finbert_sign_matches_return"], False),
                 ("Coin flip", 0.5, True)]
    write_json("sentcheck", {"labelled": "sentiment_accuracy" in v,
                             "bars": [{"label": a, "value": need(b, a), "baseline": c} for a, b, c in bars]})


def build_network(res, companies):
    """All companies (so degree k = 0 is counted) + significant links, per mode."""
    out = {"nodes": [{"id": t, "name": n, "sector": s, "sub": u} for t, n, s, u in
                     zip(companies["ticker"], companies["name"], companies["sector"], companies["sub_industry"])],
           "sectors": list(SECTOR_COLOR), "modes": {}}
    ar_cols = set(pd.read_parquet(config.DATA_DIR / "ar.parquet").columns)
    out["nodes"] = [n for n in out["nodes"] if n["id"] in ar_cols]
    for m in res["mode_order"]:
        e = pd.read_csv(config.RESULTS_DIR / f"reaction_edges_{m}.csv")
        cpath = config.RESULTS_DIR / f"communities_{m}.csv"
        comm = dict(zip(*pd.read_csv(cpath)[["ticker", "community"]].values.T)) if cpath.exists() else {}
        out["modes"][m] = {
            "links": [{"s": r.source, "t": r.target, "effect": r.effect, "z": r.z, "n": int(r.n_events)}
                      for r in e.itertuples()],
            "community": {k: int(v) for k, v in comm.items()},
            "n_pairs_tested": res["modes"][m]["q1"]["n_pairs_tested"],
            "placebo_links": res["modes"][m]["q1"]["placebo_edges"]}
    write_json("network", out)


def build_overlap(res):
    """Null distribution of text/reaction overlap, per mode."""
    out = {}
    for m in res["mode_order"]:
        q2 = res["modes"][m]["q2"]
        r = q2.get(q2["used"], {})
        out[m] = {"text_network": q2["used"], "observed": need(r.get("overlap"), f"overlap {m}"),
                  "null_mean": need(r.get("null_mean"), f"null_mean {m}"), "null_sd": r.get("null_sd"),
                  "z": need(r.get("z"), f"overlap z {m}"), "text_pairs": r.get("text_pairs"),
                  "null_values": r.get("null_values", [])}
    write_json("overlap", out)


def build_pooled(res):
    """Excess reaction by pair type, real and placebo, per mode."""
    out = {}
    for m in res["mode_order"]:
        real, fake = res["modes"][m]["pooled"]["real"], res["modes"][m]["pooled"]["placebo"]
        out[m] = {"groups": [{"name": g, **ci(real[g]), "n_pairs": real[g].get("n_pairs"),
                              "placebo": fake.get(g, {}).get("mean")} for g in POOLED_GROUPS if g in real],
                  "diffs": {k: {**ci(real[k]), "placebo": fake.get(k, {}).get("mean")} for k in real
                            if " minus " in k}}
    write_json("pooled", out)


REL_GROUPS = ["supplier/customer", "customer news → supplier", "supplier news → customer",
              "competitor", "partner", "co-mentioned only", "unlinked"]
REL_STRATA = ["same sub-industry", "different sector"]


def build_relations(res):
    """Q2 by relation type (hand-labelled relations): per mode, per version (main / all_confidence)."""
    out = {}
    for m in res["mode_order"]:
        R = res["modes"][m].get("q2_relations")
        if not R:
            continue
        out[m] = {"min_conf": R["min_conf"], "min_pairs": R["min_pairs"]}
        for version in ("main", "all_confidence"):
            if version not in R:
                continue
            real, fake = R[version]["real"], R[version]["placebo"]
            out[m][version] = {"n_links": R[version]["n_links"], "strata": {
                st: [{"name": g, **ci(real[f"{g} | {st}"]), "n_pairs": real[f"{g} | {st}"]["n_pairs"],
                      "n_sources": real[f"{g} | {st}"]["n_sources"], "too_small": real[f"{g} | {st}"]["too_small"],
                      "placebo": fake.get(f"{g} | {st}", {}).get("mean"),
                      "diff": ci(real.get(f"{g} | {st} minus unlinked", {}))} for g in REL_GROUPS]
                for st in REL_STRATA}}
    write_json("relations", out)


def build_hidden(res):
    """Cross-sector share, NMI vs shuffled labels, community x sector counts, per mode."""
    out = {}
    for m in res["mode_order"]:
        q3, q1 = res["modes"][m]["q3"], res["modes"][m]["q1"]
        heat = None
        cpath = config.RESULTS_DIR / f"communities_{m}.csv"
        if cpath.exists():
            c = pd.read_csv(cpath)
            tab = pd.crosstab(c["community"], c["sector"])
            heat = {"communities": [f"C{i + 1}" for i in range(len(tab))], "sectors": list(tab.columns),
                    "counts": tab.values.tolist()}
        out[m] = {"links": q1["n_edges"], "cross_share": need(q3.get("cross_sector_share"), f"cross share {m}"),
                  "cross_share_random": q3.get("cross_sector_share_all_pairs"),
                  "cross_share_negative": q3.get("cross_sector_share_negative"),
                  "nmi": q3.get("nmi_sector"), "nmi_null_mean": q3.get("nmi_null_mean"),
                  "nmi_null_p95": q3.get("nmi_null_p95"), "n_communities": q3.get("n_communities"), "heat": heat}
    write_json("hidden", out)


def build_prediction(res):
    """Q4 scores per method and mode, plus network minus best baseline."""
    out = {}
    for m in res["mode_order"]:
        q4 = res["modes"][m]["q4"]
        best = q4["best_baseline"]
        diffs = {c["score"]: ci(c) for c in q4["comparisons"] if c["a"] == "network" and c["b"] == best}
        out[m] = {"n_events": q4["n_events_used"], "best_baseline": best, "best_name": METHOD_NAMES.get(best, best),
                  "network_minus_best": diffs,
                  "methods": [{"key": k, "name": METHOD_NAMES[k], "kind": METHOD_KIND[k],
                               "hit_rate": ci(v["hit_rate"]), "portfolio_hit_rate": ci(v["portfolio_hit_rate"]),
                               "hit_rate_day1": ci(v["hit_rate_day1"]), "n_events": v["n_events"],
                               "targets": v["targets_per_event"]}
                              for k in METHOD_NAMES if k in q4["methods"] for v in [q4["methods"][k]]]}
    write_json("prediction", out)


def case_points(res, key, ar):
    """Mode-independent strip data: every company's move in the news direction."""
    c0 = res["modes"][res["primary_mode"]]["q5"][key]
    si = c0.get("sub_industry")
    days = ar.index[(ar.index >= c0["window"][0]) & (ar.index <= c0["window"][1])]
    if not si:
        return c0, None
    actual = (c0["sign_used"] * ar.loc[days].sum(min_count=1)).drop(si["source"], errors="ignore").dropna()
    return c0, {"source": si["source"], "sub_industry": si["sub_industry"], "null_p95": si["null_p95"],
                "mean_members": si["mean_signed_car"], "mean_others": si["mean_signed_car_others"],
                "members_in_top10": si["members_in_actual_top10"], "expected_top10": si["expected_in_top10_random"],
                "n_members": si["n_members"],
                "points": [{"t": t, "v": float(v), "member": t in si["members"]} for t, v in actual.items()],
                "top": [{"t": t, "v": float(v)} for t, v in actual.sort_values(ascending=False).head(10).items()]}


def build_cases(res):
    """Q5: strip plot (sub-industry) + network scatter per mode, for SVB and Nvidia."""
    ar = pd.read_parquet(config.DATA_DIR / "ar.parquet")
    out = {}
    for key in ("svb", "nvda"):
        c0, strip = case_points(res, key, ar)
        days = ar.index[(ar.index >= c0["window"][0]) & (ar.index <= c0["window"][1])]
        wc = ar.loc[days].sum(min_count=1)
        modes = {}
        for m in res["mode_order"]:
            c = res["modes"][m]["q5"][key]
            entry = {"available": c.get("available", False), "source": c.get("source"),
                     "has_event": c.get("has_event"), "events": c.get("event_days", []),
                     "event_sign_agrees": c.get("event_sign_agrees")}
            if c.get("available"):
                pairs = pd.read_parquet(config.DATA_DIR / f"reaction_pairs_{m}.parquet")
                g = pairs[pairs["source"] == c["source"]].set_index("target")
                w = wc.drop(c["source"], errors="ignore").dropna()
                common = g.index.intersection(w.index)
                top = {t["ticker"] for t in c["predicted_top"]}
                entry.update({"spearman": c["spearman"], "null_p95": c["spearman_null_p95"],
                              "overlap": c["overlap_top10"], "expected": c["overlap_expected_random"],
                              "points": [{"t": t, "x": float(c["sign_used"] * g.at[t, "z"]),
                                          "y": float(c["sign_used"] * w[t]), "top": t in top} for t in common]})
            modes[m] = entry
        out[key] = {"label": c0["label"], "window": c0["window"], "sign": c0["sign_used"],
                    "candidates": c0["candidates"], "strip": strip, "modes": modes}
    write_json("cases", out)


def log_odds(texts_a, texts_b, top=12):
    """Log-odds ratio with an informative Dirichlet prior (Monroe et al. 2008): z-score per word."""
    from sklearn.feature_extraction.text import CountVectorizer
    vec = CountVectorizer(stop_words="english", min_df=5, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    X = vec.fit_transform(list(texts_a) + list(texts_b))
    na = len(texts_a)
    ya, yb = np.asarray(X[:na].sum(0)).ravel(), np.asarray(X[na:].sum(0)).ravel()
    prior = ya + yb + 0.01
    a0, na_, nb_ = prior.sum(), ya.sum(), yb.sum()
    delta = (np.log((ya + prior) / (na_ + a0 - ya - prior)) - np.log((yb + prior) / (nb_ + a0 - yb - prior)))
    z = delta / np.sqrt(1 / (ya + prior) + 1 / (yb + prior))
    words = np.array(vec.get_feature_names_out())
    order = np.argsort(z)
    return [{"word": w, "z": float(v)} for w, v in zip(np.r_[words[order[-top:]][::-1], words[order[:top]]],
                                                        np.r_[z[order[-top:]][::-1], z[order[:top]]])]


def ripple_texts(mode):
    """Headlines of events that rippled widely (top quarter by spread) vs not (bottom quarter)."""
    ev = pd.read_parquet(config.DATA_DIR / f"event_spread_{mode}.parquet")
    heads = pd.read_parquet(config.DATA_DIR / "headlines.parquet", columns=["ticker", "date", "title", "names_company"])
    heads = heads[heads["names_company"]]
    lo, hi = ev["spread"].quantile([0.25, 0.75])
    texts = {}
    for name, g in {"rippled": ev[ev["spread"] >= hi], "did not ripple": ev[ev["spread"] <= lo]}.items():
        keys = set(zip(g["ticker"], g["date"]))
        h = heads[[k in keys for k in zip(heads["ticker"], heads["date"])]]
        texts[name] = h["title"].drop_duplicates().tolist()
    return texts


def build_spread(res):
    """Spread by news type + distinctive words, per mode."""
    out = {}
    for m in res["mode_order"]:
        sp = res["modes"][m]["spread"]
        texts = ripple_texts(m)
        words = log_odds(texts["rippled"], texts["did not ripple"]) if min(map(len, texts.values())) >= 50 else []
        out[m] = {"baseline": sp["baseline_share_all_days"],
                  "types": sorted([{"type": t, **ci(v["spread"]), "n": v["n_events"]} for t, v in sp["by_type"].items()],
                                  key=lambda d: -(d["mean"] or 0)),
                  "words": words, "n_rippled": len(texts["rippled"]), "n_not": len(texts["did not ripple"])}
    write_json("spread", out)
    return out


def scattertext_page(mode, diag):
    """The Scattertext explorer (a separate page the site links to)."""
    try:
        import scattertext as st
        texts = ripple_texts(mode)
        df = pd.DataFrame({"text": texts["rippled"] + texts["did not ripple"],
                           "group": ["rippled"] * len(texts["rippled"]) + ["did not ripple"] * len(texts["did not ripple"])})
        df = df.sample(min(len(df), 6000), random_state=config.SEED)
        corpus = st.CorpusFromPandas(df, category_col="group", text_col="text",
                                     nlp=st.whitespace_nlp_with_sentences).build()
        html = st.produce_scattertext_explorer(corpus, category="rippled", category_name="Rippled",
                                               not_category_name="Did not ripple", width_in_pixels=900,
                                               minimum_term_frequency=5)
        (FIG_HTML / "scattertext.html").write_text(html, encoding="utf-8")
    except Exception as e:
        say(diag, f"scattertext page skipped: {e}")


# ==========================================================================
# 2. Paper figures (matplotlib)
# ==========================================================================
def paper_style():
    """Same look as the site: thin recessive axes, hairline grid, small sans text."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": BASELINE, "axes.linewidth": 0.6,
        "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.5, "axes.titleweight": "bold", "axes.titlecolor": INK2,
        "axes.titlelocation": "left", "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "legend.frameon": False, "axes.axisbelow": True,
    })


def save_fig(fig, name, made):
    """figures/<name>.png (300 dpi) and .pdf."""
    for ext in ("png", "pdf"):
        fig.savefig(config.FIG_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    made.append(name)


def mode_title(res, m):
    """'Shock events' etc."""
    return res["mode_labels"].get(m, m)


def p_news(made):
    cov = json.load(open(DATA_OUT / "coverage.json", encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.0))
    x = np.arange(len(cov["months"]))
    bottom = np.zeros(len(x))
    for s in cov["sectors"]:
        v = np.array(cov["by_sector"][s])
        ax.bar(x, v, bottom=bottom, color=SECTOR_COLOR[s], width=0.8, label=s, linewidth=0)
        bottom += v
    ax.set_xticks(x[::3], [m for m in cov["months"]][::3], rotation=0)
    ax.set_ylabel("Headlines per month")
    ax.legend(ncol=4, loc="upper left")
    save_fig(fig, "01_news_per_month", made)


def p_sentcheck(made):
    sc = json.load(open(DATA_OUT / "sentcheck.json", encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(SINGLE, 2.2))
    bars = [b for b in sc["bars"] if b["value"] is not None]
    ax.barh([b["label"] for b in bars], [b["value"] for b in bars],
            color=[LIGHT_GRAY if b["baseline"] else BLUE for b in bars], height=0.6)
    for i, b in enumerate(bars):
        ax.text(b["value"] + 0.01, i, f"{b['value']:.0%}", va="center", fontsize=6.5, color=INK2)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_xlabel("Agreement (grey = baseline)")
    save_fig(fig, "02_sentiment_check", made)


def p_networks(res, made):
    net = json.load(open(DATA_OUT / "network.json", encoding="utf-8"))
    sector = {n["id"]: n["sector"] for n in net["nodes"]}
    for m in res["mode_order"]:
        links = net["modes"][m]["links"]
        if not links:
            continue
        G = nx.DiGraph()
        for l in links:
            G.add_edge(l["s"], l["t"], effect=l["effect"], z=l["z"])
        pos = nx.spring_layout(G.to_undirected(), seed=config.SEED, k=1.6 / np.sqrt(G.number_of_nodes()))
        fig, ax = plt.subplots(figsize=(DOUBLE, 4.6))
        ax.grid(False)
        ax.axis("off")
        for sign, color in [(1, BLUE), (-1, RED)]:
            es = [(a, b) for a, b, e in G.edges(data=True) if np.sign(e["effect"]) == sign]
            nx.draw_networkx_edges(G, pos, edgelist=es, ax=ax, edge_color=color, alpha=0.35, width=0.5,
                                   arrowsize=4, node_size=20)
        deg = dict(G.degree())
        cut = np.percentile(list(deg.values()), 90)
        for s, col in SECTOR_COLOR.items():
            ns = [n for n in G if sector.get(n) == s]
            if ns:
                nx.draw_networkx_nodes(G, pos, nodelist=ns, ax=ax, node_color=col, node_shape=SECTOR_MARKER[s],
                                       node_size=[8 + 4 * deg[n] for n in ns], edgecolors="white",
                                       linewidths=0.4, label=s)
        nx.draw_networkx_labels(G, pos, labels={n: n for n in G if deg[n] >= cut}, font_size=5, font_color=INK2, ax=ax)
        ax.legend(loc="lower left", ncol=4, markerscale=0.8)
        ax.set_title(f"{mode_title(res, m)}: {len(links)} significant links (2021-2022); "
                     f"blue = moves with, red = moves against")
        save_fig(fig, f"03_network_{m}", made)


def p_overlap(res, made):
    ov = json.load(open(DATA_OUT / "overlap.json", encoding="utf-8"))
    modes = [m for m in res["mode_order"] if ov[m]["null_values"]]
    if not modes:
        return
    fig, axes = plt.subplots(1, len(modes), figsize=(DOUBLE, 2.0))
    for ax, m in zip(np.atleast_1d(axes), modes):
        r = ov[m]
        vals = np.array(r["null_values"])
        ax.hist(vals, bins=np.arange(vals.min() - 0.5, max(vals.max(), r["observed"]) + 1.5, 1),
                color=LIGHT_GRAY, linewidth=0)
        ax.axvline(r["observed"], color=BLUE, lw=1.5)
        ax.text(r["observed"], ax.get_ylim()[1] * 0.95, f" observed {r['observed']}", color=BLUE, fontsize=6.5,
                va="top", ha="left" if r["observed"] < vals.max() else "right")
        z = "n/a" if r["z"] is None else f"{r['z']:.1f}"
        ax.set_title(f"{mode_title(res, m)}: null mean {r['null_mean']:.0f}, z = {z}")
        ax.set_xlabel("Pairs linked in text and in reactions")
    np.atleast_1d(axes)[0].set_ylabel("Shuffled text networks")
    save_fig(fig, "05_overlap_null", made)


def p_pooled(res, made):
    po = json.load(open(DATA_OUT / "pooled.json", encoding="utf-8"))
    fig, axes = plt.subplots(1, len(res["mode_order"]), figsize=(DOUBLE, 2.8), sharey=True)
    for j, (ax, m) in enumerate(zip(np.atleast_1d(axes), res["mode_order"])):
        gs = po[m]["groups"]
        y = np.arange(len(gs))
        mean = np.array([g["mean"] for g in gs])
        ax.errorbar(mean, y, xerr=[mean - [g["lo"] for g in gs], [g["hi"] for g in gs] - mean], fmt="o",
                    color=BLUE, ms=3.5, lw=1, capsize=0, label="real events")
        ax.scatter([g["placebo"] for g in gs], y, facecolors="white", edgecolors=GRAY, s=14, lw=0.8,
                   zorder=3, label="placebo")
        ax.axvline(0, color=MUTED, lw=0.6, ls=":")
        ax.set_yticks(y, [g["name"] for g in gs])
        if j == 0:                       # shared y-axis: invert once, or the panels flip back
            ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        span = np.ptp([v for g in gs for v in (g["lo"], g["hi"], g["placebo"]) if v is not None])
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=2 if span < 0.006 else 1))
        ax.set_title(mode_title(res, m))
        ax.set_xlabel("Excess 2-day reaction, event direction")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.13))
    save_fig(fig, "11_pooled", made)


def p_relations(res, made):
    """Figure 13: Q2 by relation type (main version, confidence >= RELATION_MIN_CONF)."""
    rel = json.load(open(DATA_OUT / "relations.json", encoding="utf-8"))
    modes = [m for m in res["mode_order"] if m in rel and "main" in rel[m]]
    if not modes:
        return
    fig, axes = plt.subplots(len(REL_STRATA), len(modes), figsize=(DOUBLE, 4.8), squeeze=False)
    for j, m in enumerate(modes):
        small = rel[m]["min_pairs"]
        for i, st in enumerate(REL_STRATA):
            ax = axes[i, j]
            gs = rel[m]["main"]["strata"][st]
            y = np.arange(len(gs))
            for yy, g in zip(y, gs):
                if g["mean"] is not None:
                    c = LIGHT_GRAY if g["too_small"] else BLUE
                    ax.errorbar([g["mean"]], [yy], xerr=[[g["mean"] - g["lo"]], [g["hi"] - g["mean"]]], fmt="o",
                                color=c, ms=3.5, lw=1, capsize=0,
                                label=f"fewer than {small} pairs" if g["too_small"] else "real events, 95% CI")
                    if g["placebo"] is not None:
                        ax.scatter([g["placebo"]], [yy], facecolors="white", edgecolors=GRAY, s=14, lw=0.8,
                                   zorder=3, label="placebo")
                # this panel's own pair count, just right of the axes
                ax.text(1.01, yy, f"n={g['n_pairs']}", transform=ax.get_yaxis_transform(), va="center",
                        fontsize=6, color=MUTED if g["too_small"] else INK2)
            ref = gs[-1]["mean"]
            if ref is not None:
                ax.axvline(ref, color=BLUE, lw=0.6, ls="--", alpha=0.5, label="unlinked pairs (reference)")
            ax.axvline(0, color=MUTED, lw=0.6, ls=":")
            ax.set_yticks(y, [g["name"] for g in gs] if j == 0 else [""] * len(gs))
            ax.set_ylim(len(gs) - 0.5, -0.5)
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", visible=True)
            vals = [v for g in gs for v in (g["lo"], g["hi"], g["placebo"]) if v is not None]
            span = np.ptp(vals) if vals else 0
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1 if span >= 0.008 else 2))
            ax.set_title(f"{mode_title(res, m)}: {st}")
            if i == len(REL_STRATA) - 1:
                ax.set_xlabel("Excess 2-day reaction, event direction")
    seen = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    order = [l for l in ("real events, 95% CI", f"fewer than {rel[modes[0]]['min_pairs']} pairs", "placebo",
                         "unlinked pairs (reference)") if l in seen]
    fig.legend([seen[l] for l in order], order, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout()
    save_fig(fig, "13_relations", made)

def p_hidden(res, made):
    hd = json.load(open(DATA_OUT / "hidden.json", encoding="utf-8"))
    modes = res["mode_order"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(DOUBLE, 2.0))
    names = [mode_title(res, m) for m in modes] + ["Random pairs"]
    vals = [hd[m]["cross_share"] for m in modes] + [hd[modes[0]]["cross_share_random"]]
    a1.bar(names, [0 if v is None else v for v in vals],          # no links -> no share: drawn as n/a
           color=[MODE_COLOR.get(m, BLUE) for m in modes] + [LIGHT_GRAY], width=0.6)
    for i, v in enumerate(vals):
        a1.text(i, (v or 0) + 0.02, "n/a" if v is None else f"{v:.0%}", ha="center", fontsize=6.5, color=INK2)
    a1.set_ylim(0, 1)
    a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    a1.set_title("Share of links that cross sectors")
    for i, m in enumerate(modes):
        if hd[m]["nmi"] is None:
            continue
        a2.bar(i, hd[m]["nmi"], color=MODE_COLOR.get(m, BLUE), width=0.6)
        a2.plot([i - 0.35, i + 0.35], [hd[m]["nmi_null_p95"]] * 2, color=GREEN, lw=1.5)
        a2.text(i, hd[m]["nmi"] + 0.02, f"{hd[m]['nmi']:.2f}", ha="center", fontsize=6.5, color=INK2)
    a2.set_xticks(range(len(modes)), [mode_title(res, m) for m in modes])
    a2.set_ylim(0, 1)
    a2.set_title("Communities vs sectors (NMI); green = shuffled labels, 95th pct")
    save_fig(fig, "06_cross_sector", made)


def p_prediction(res, made):
    pr = json.load(open(DATA_OUT / "prediction.json", encoding="utf-8"))
    rows = [("hit_rate", "Hit rate (day 0+1)"), ("portfolio_hit_rate", "Group hit rate (day 0+1)"),
            ("hit_rate_day1", "Hit rate, next day only")]
    modes = res["mode_order"]
    fig, axes = plt.subplots(len(rows), len(modes), figsize=(DOUBLE, 5.4), sharey=True, sharex=True)
    colors = {"network": BLUE, "sub": GREEN, "baseline": GRAY}
    marks = {"network": "o", "sub": "D", "baseline": "s"}
    for j, m in enumerate(modes):
        meth = pr[m]["methods"]
        y = np.arange(len(meth))
        for i, (key, title) in enumerate(rows):
            ax = axes[i, j]
            for k, d in enumerate(meth):
                v = d[key]
                ax.errorbar(v["mean"], k, xerr=[[v["mean"] - v["lo"]], [v["hi"] - v["mean"]]], fmt=marks[d["kind"]],
                            color=colors[d["kind"]], ms=3.5, lw=1)
            ax.axvline(0.5, color=MUTED, lw=0.6, ls=":")
            ax.set_yticks(y, [d["name"] for d in meth])
            ax.invert_yaxis() if i == 0 and j == 0 else None
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", visible=True)
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
            ax.set_title(f"{mode_title(res, m)}: {title}")
    save_fig(fig, "07_prediction", made)


def p_cases(res, made):
    cs = json.load(open(DATA_OUT / "cases.json", encoding="utf-8"))
    modes = res["mode_order"]
    fig, axes = plt.subplots(len(modes), 2, figsize=(DOUBLE, 2.6 * len(modes)))
    for i, m in enumerate(modes):
        for j, key in enumerate(("svb", "nvda")):
            ax, c = axes[i, j], cs[key]
            e = c["modes"][m]
            if not e["available"]:
                ax.axis("off")
                ax.text(0.5, 0.5, f"{mode_title(res, m)}, {c['label']}:\nno network prediction\n"
                                  f"(too few 2021-2022 events)", ha="center", va="center", color=INK2,
                        transform=ax.transAxes)
                continue
            pts = e["points"]
            other = [p for p in pts if not p["top"]]
            top = [p for p in pts if p["top"]]
            ax.scatter([p["x"] for p in other], [p["y"] for p in other], s=6, color=LIGHT_GRAY, lw=0)
            ax.scatter([p["x"] for p in top], [p["y"] for p in top], s=10, color=BLUE, lw=0)
            for p in top:
                ax.annotate(p["t"], (p["x"], p["y"]), fontsize=5, color=INK2, xytext=(2, 2), textcoords="offset points")
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
            ax.set_title(f"{mode_title(res, m)}, {c['label']} ({e['source']}): Spearman {e['spearman']:.2f} "
                         f"(null 95% {e['null_p95']:.2f})")
            ax.set_xlabel("Predicted reaction (z, 2021-22)")
            ax.set_ylabel("Actual move, news direction")
    save_fig(fig, "08_case_studies", made)


def p_sub_cases(made):
    cs = json.load(open(DATA_OUT / "cases.json", encoding="utf-8"))
    keys = [k for k in ("svb", "nvda") if cs[k]["strip"]]
    if not keys:
        return
    fig, axes = plt.subplots(1, len(keys), figsize=(DOUBLE, 1.9))
    rng = np.random.default_rng(config.SEED)
    for ax, k in zip(np.atleast_1d(axes), keys):
        s = cs[k]["strip"]
        for row, (member, color) in enumerate([(False, LIGHT_GRAY), (True, GREEN)]):
            v = [p["v"] for p in s["points"] if p["member"] == member]
            ax.scatter(v, row + rng.uniform(-0.15, 0.15, len(v)), s=7, color=color, lw=0)
        ax.axvline(s["null_p95"], color=MUTED, lw=0.8, ls=":")
        ax.text(s["null_p95"], 1.4, " random 95%", fontsize=6, color=MUTED, va="center")
        ax.set_yticks([0, 1], ["all other companies", f"{s['sub_industry']}"])
        ax.set_ylim(-0.5, 1.6)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_title(f"{cs[k]['label']}: average {s['mean_members']:+.1%} vs others {s['mean_others']:+.1%}")
        ax.set_xlabel("Move over the window, news direction")
    save_fig(fig, "12_sub_industry_cases", made)


def p_spread(res, made):
    sp = json.load(open(DATA_OUT / "spread.json", encoding="utf-8"))
    modes = res["mode_order"]
    fig, axes = plt.subplots(1, len(modes), figsize=(DOUBLE, 2.2), sharex=True)
    for ax, m in zip(np.atleast_1d(axes), modes):
        t = sp[m]["types"]
        y = np.arange(len(t))
        mean = np.array([d["mean"] for d in t])
        ax.barh(y, mean, color=BLUE, height=0.6, xerr=[mean - [d["lo"] for d in t], [d["hi"] for d in t] - mean],
                error_kw=dict(lw=0.6, ecolor=INK2))
        ax.axvline(sp[m]["baseline"], color=GREEN, lw=1.2)
        ax.text(sp[m]["baseline"], len(t) - 0.4, " average day", color=GREEN, fontsize=6)
        ax.set_yticks(y, [d["type"] for d in t])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_title(f"{mode_title(res, m)}: companies with |CAR| > 2 sd")
    save_fig(fig, "09_spread_by_type", made)


def p_words(res, made):
    sp = json.load(open(DATA_OUT / "spread.json", encoding="utf-8"))
    w = sp[res["primary_mode"]]["words"]
    if not w:
        return
    fig, ax = plt.subplots(figsize=(SINGLE, 3.4))
    ax.barh([d["word"] for d in w], [d["z"] for d in w], color=[BLUE if d["z"] > 0 else LIGHT_GRAY for d in w], height=0.7)
    for x in (-1.96, 1.96):
        ax.axvline(x, color=MUTED, lw=0.6, ls=":")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Log-odds z (blue = rippled, grey = did not)")
    ax.set_title(f"Words in headlines, {mode_title(res, res['primary_mode']).lower()}")
    save_fig(fig, "10_words", made)


# --------------------------------------------------------------------------
def main():
    """Run step 5."""
    diag = start("5_figures")
    res = load_json(config.RESULTS_DIR / "results.json")
    companies = load_companies()

    # clean old outputs (the previous Plotly/pyvis pages and kaleido PNGs)
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    FIG_HTML.mkdir(parents=True, exist_ok=True)
    for p in FIG_HTML.glob("*.html"):
        if p.name != "scattertext.html":
            p.unlink()
    for p in list(config.FIG_DIR.glob("*.png")) + list(config.FIG_DIR.glob("*.pdf")):
        p.unlink()

    build_coverage(res, companies)
    build_sentcheck(res)
    build_network(res, companies)
    build_overlap(res)
    build_pooled(res)
    build_relations(res)
    build_hidden(res)
    build_prediction(res)
    build_cases(res)
    build_spread(res)
    import nvidia_story                      # "Nvidia: a ripple story" page data (presentation only)
    nvidia_story.build()
    scattertext_page(res["primary_mode"], diag)

    paper_style()
    made = []
    for f in (lambda: p_news(made), lambda: p_sentcheck(made), lambda: p_networks(res, made),
              lambda: p_overlap(res, made), lambda: p_pooled(res, made), lambda: p_relations(res, made), lambda: p_hidden(res, made),
              lambda: p_prediction(res, made), lambda: p_cases(res, made), lambda: p_sub_cases(made),
              lambda: p_spread(res, made), lambda: p_words(res, made)):
        f()

    print("\n  DIAGNOSTICS")
    jsons = sorted(p.name for p in DATA_OUT.glob("*.json"))
    say(diag, f"chart data written: {', '.join(jsons)}")
    say(diag, f"paper figures (PNG + PDF): {', '.join(made)}")
    check(diag, "chart data has no missing values", "PASS" if not WARNINGS else "WARN",
          "none missing" if not WARNINGS else "; ".join(WARNINGS))
    finish(diag)


if __name__ == "__main__":
    main()
