"""Data for the "Nvidia: a ripple story" page (presentation only; results.json is not touched).

Reads : results/nvidia_case.json (python nvidia_case.py), data/ar.parquet, data/events_shock.parquet,
        data/headlines.parquet, results/companies.csv
Writes: docs_full/data/nvidia_story.json  (copied to docs/data by step 6)

Run:  python nvidia_story.py      (step 5 also runs it). Prints the group table.

Group statistics over the 29 NVDA shock events (event sign s, member AR on the event day):
  follow rate      share of members whose AR has the same sign as s (averaged over members, then events)
  mean signed AR   s x AR, averaged over members, then events (day 0, and day 0 + day 1)
  95% CI           percentile bootstrap over EVENTS (2,000 resamples)
  random baseline  1,000 random groups of the same size, drawn from all other companies with prices;
                   mean and 2.5-97.5 percentiles of the same statistic
"""
import json
import sys

import numpy as np
import pandas as pd

import config

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
GROUPS = [("equipment", "Chip equipment", ["AMAT", "LRCX", "KLAC", "TER"]),
          ("suppliers", "Labelled suppliers", ["CDNS", "MU"]),
          ("networking", "Networking / optics", ["MRVL", "ANET", "COHR", "LITE", "AVGO"]),
          ("power", "Power / cooling", ["MPWR", "VRT", "ETN"]),
          ("customers", "Labelled customers", ["MSFT", "ORCL", "DELL", "HPE", "FLEX"]),
          ("competitors", "Competitors", ["AMD", "INTC"])]
N_RANDOM, N_BOOT = 1000, 2000
WINDOW = ("2023-05-24", "2023-05-26")
OMICRON_DAY = "2021-11-26"


def ci(values, rng):
    v = np.asarray(values, float)
    b = v[rng.integers(0, len(v), size=(N_BOOT, len(v)))].mean(axis=1)
    return {"mean": float(v.mean()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}


def build(verbose=True):
    case_path = config.RESULTS_DIR / "nvidia_case.json"
    if not case_path.exists():
        import nvidia_case
        nvidia_case.main()
    case = json.load(open(case_path, encoding="utf-8"))
    comp = pd.read_csv(config.RESULTS_DIR / "companies.csv").set_index("ticker")
    name = comp["name"].to_dict()
    ar = pd.read_parquet(config.DATA_DIR / "ar.parquet")
    car2 = ar + ar.shift(-1)
    priced = [t for t in ar.columns if ar[t].notna().any() and t != "NVDA"]
    ev = pd.read_parquet(config.DATA_DIR / "events_shock.parquet")
    ev = ev[ev["ticker"] == "NVDA"].sort_values("date").reset_index(drop=True)
    dates, sign = pd.to_datetime(ev["date"]).values, ev["sign"].values.astype(float)
    rng = np.random.default_rng(config.SEED)

    # per event x company matrices (29 x 146)
    A0 = ar.loc[dates, priced].values * sign[:, None]
    A1 = car2.loc[dates, priced].values * sign[:, None]
    F0 = (A0 > 0).astype(float)
    F1 = (A1 > 0).astype(float)
    col = {t: i for i, t in enumerate(priced)}
    stats = {"follow_day0": F0, "follow_day01": F1, "signed_day0": A0, "signed_day01": A1}

    groups, boots = [], {}
    for key, label, members in GROUPS:
        idx = [col[t] for t in members if t in col]
        g = {"key": key, "label": label, "members": members, "n": len(idx), "stats": {}, "random": {}}
        for s, M in stats.items():
            per_event = np.nanmean(M[:, idx], axis=1)
            g["stats"][s] = ci(per_event, np.random.default_rng(config.SEED))
            boots[(key, s)] = per_event
            colmeans = np.nanmean(M, axis=0)                         # each company's mean over the 29 events
            rnd = np.array([colmeans[rng.choice(len(priced), size=len(idx), replace=False)].mean()
                            for _ in range(N_RANDOM)])
            g["random"][s] = {"mean": float(rnd.mean()), "lo": float(np.percentile(rnd, 2.5)),
                              "hi": float(np.percentile(rnd, 97.5)),
                              "share_random_at_or_above": float((rnd >= g["stats"][s]["mean"]).mean())}
        groups.append(g)
    # suppliers minus customers, paired over events (same resampled events)
    diffs = {}
    for s in stats:
        d = boots[("suppliers", s)] - boots[("customers", s)]
        diffs[s] = ci(d, np.random.default_rng(config.SEED))

    # ------------------------------------------------------------- events timeline
    case_ev = {e["date"]: e for e in case["nvda_shock_events"]}
    events = []
    for e in ev.itertuples():
        d = pd.Timestamp(e.date).strftime("%Y-%m-%d")
        c = case_ev.get(d, {})
        events.append({"date": d, "ar": float(e.ar), "sign": int(e.sign), "finbert": float(e.score),
                       "semis_following": c.get("semis_same_direction"), "semis_total": c.get("semis_total"),
                       "headline": e.top_title})
    n_majority = sum(1 for x in events if x["semis_following"] is not None and x["semis_following"] > x["semis_total"] / 2)

    # ------------------------------------------------------------- FinBERT
    fb_right = int(sum(np.sign(x["finbert"]) == x["sign"] for x in events))
    absf = pd.Series([abs(x["finbert"]) for x in events])
    absr = pd.Series([abs(x["ar"]) for x in events])
    biggest = max(events, key=lambda x: abs(x["ar"]))
    strongest = max(events, key=lambda x: abs(x["finbert"]))
    h = pd.DataFrame(case["window_nvda_headlines"])
    h25 = h[h["date"].str.startswith("2023-05-25")].drop_duplicates("title").sort_values("score")
    ex = pd.concat([h25.tail(2), h25.iloc[[len(h25) // 2]], h25.head(2)]).drop_duplicates("title")
    finbert = {"n_events": len(events), "n_right_direction": fb_right,
               "spearman_abs_score_vs_abs_ar": float(absf.corr(absr, method="spearman")),
               "biggest_move": {k: biggest[k] for k in ("date", "ar", "finbert")},
               "strongest_score": {k: strongest[k] for k in ("date", "ar", "finbert")},
               "n_headlines_0525": int(len(h25)), "mean_score_0525": float(h25["score"].mean()),
               "examples_0525": [{"title": r.title, "score": float(r.score)} for r in ex.itertuples()]}

    # ------------------------------------------------------------- ego network for the day
    win = ar.loc[WINDOW[0]:WINDOW[1]].sum(min_count=1)
    nodes_raw = case["ego_network"]["nodes"]
    com = sorted([(e["n_urls"], n["ticker"]) for n in nodes_raw for e in n["edges"] if e["type"] == "comention"],
                 reverse=True)
    top_com = {t for _, t in com[:20]}
    keep, edges = {}, []
    for n in nodes_raw:
        t = n["ticker"]
        typed = [e for e in n["edges"] if e["type"] != "comention"]
        cm = [e for e in n["edges"] if e["type"] == "comention"]
        if not typed and t not in top_com and t not in ("MPWR", "VRT"):
            continue
        keep[t] = n
        for e in typed:
            if e["type"].startswith("reaction"):
                a, b = e["direction"].split("→")
                edges.append({"type": "reaction", "mode": e["type"].split("_")[1], "source": a, "target": b,
                              "effect": e["effect"], "z": e["z"]})
            elif e["type"] == "relation_supplier_of":
                a, b = e["direction"].split(" supplies ")
                edges.append({"type": "supplier", "source": a, "target": b, "n": e["n_sentences"]})
            elif e["type"] in ("relation_competitor", "relation_partner"):
                edges.append({"type": e["type"].split("_")[1], "source": "NVDA", "target": t, "n": e["n_sentences"]})
        if cm and (t in top_com or t in ("MPWR", "VRT")):
            edges.append({"type": "comention", "source": "NVDA", "target": t, "n": cm[0]["n_urls"]})

    def ring(t):
        types = {e["type"] for e in edges if t in (e["source"], e["target"])}
        return 0 if "reaction" in types else 1 if types & {"supplier", "competitor", "partner"} else 2
    ego_nodes = [{"id": "NVDA", "name": name.get("NVDA"), "sub_industry": comp.loc["NVDA", "sub_industry"],
                  "car": float(win["NVDA"]), "ring": -1, "highlight": True}]
    for t, n in keep.items():
        v = win.get(t)
        ego_nodes.append({"id": t, "name": name.get(t, t), "sub_industry": n["sub_industry"],
                          "car": None if v is None or pd.isna(v) else float(v), "ring": ring(t),
                          "highlight": t in ("MPWR", "VRT")})
    movers = [{"ticker": m["ticker"], "name": name.get(m["ticker"], m["ticker"]), "sub_industry": m["sub_industry"],
               "car": m["car"]} for m in case["top25_movers_0524_0526"][:12]]

    # ------------------------------------------------------------- Omicron text network
    om = case["omicron"]
    day = om[OMICRON_DAY]
    om_ar = {r["ticker"]: r["ar"] for r in day["watch"]}
    om_rank = {r["ticker"]: r["rank"] for r in day["watch"]}
    om_nodes = [{"id": t, "name": name.get(t, t), "ar": om_ar.get(t), "rank": om_rank.get(t), "no_prices": om_ar.get(t) is None}
                for t in ["BA", "DAL", "LUV", "GE", "UAL", "RTX"]]
    om_edges = [{"type": "comention" if l["type"] == "comention" else l["type"].replace("relation_", ""),
                 "source": l["a"], "target": l["b"], "detail": l["detail"]} for l in om["links_among_watch"]]
    omicron = {"day": OMICRON_DAY, "market_mean_return": day["market_mean_return"], "nodes": om_nodes,
               "edges": om_edges, "gainers": [{**g, "name": name.get(g["ticker"], g["ticker"])} for g in day["top10_gainers"]],
               "n_reaction_edges": om["verdict"]["pairs_with_reaction_edge"],
               "n_labelled_pairs": om["verdict"]["pairs_with_labelled_relation"],
               "n_priced": int(ar.loc[OMICRON_DAY].notna().sum())}

    # ------------------------------------------------------------- TL;DR numbers
    w = {x["ticker"]: x for x in case["watch_list"]}
    mp, vr, mv = w["MPWR"], w["VRT"], w["MRVL"]
    tldr = {"n_events": len(events), "n_majority_semis": n_majority,
            "mpwr_ar_0525": mp["ar_0525"], "mpwr_rank_0524_0526": mp["rank_0524_0526"],
            "mpwr_edge": mp["edge_nvda_to_x"]["shock"], "mpwr_has_relation": bool(mp["relations_with_nvda"]),
            "mpwr_comention": mp["comention_urls_with_nvda"], "mpwr_name": name.get("MPWR"),
            "vrt_ar_0525": vr["ar_0525"], "vrt_rank_0524_0526": vr["rank_0524_0526"], "vrt_edge": vr["edge_nvda_to_x"]["shock"],
            "vrt_comention": vr["comention_urls_with_nvda"], "vrt_has_relation": bool(vr["relations_with_nvda"]), "vrt_name": name.get("VRT"),
            "vrt_sector": vr["sector"], "mrvl_ar_0525": mv["ar_0525"], "mrvl_ar_0526": mv["ar_0526"],
            "nvda_ar_0525": next(x["ar"] for x in events if x["date"] == "2023-05-25"), "n_priced": int(ar.loc["2023-05-25"].notna().sum()),
            "suppliers": next(g for g in groups if g["key"] == "suppliers")["stats"],
            "customers": next(g for g in groups if g["key"] == "customers")["stats"],
            "suppliers_minus_customers": diffs, "fb_right": fb_right,
            "fb_spearman": finbert["spearman_abs_score_vs_abs_ar"]}

    out = {"events": events, "groups": groups, "diffs": diffs, "finbert": finbert, "tldr": tldr,
           "ego": {"window": list(WINDOW), "nodes": ego_nodes, "edges": edges}, "movers": movers,
           "omicron": omicron, "n_random": N_RANDOM, "n_boot": N_BOOT}
    path = config.DOCS_DIR / "data" / "nvidia_story.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    if verbose:
        p = lambda v: f"{v * 100:+.2f}%"
        print(f"\nNVDA shock events: {len(events)}  (95% CIs: bootstrap over events; random: {N_RANDOM} groups of the same size)")
        print(f"{'Group':<22}{'n':>3}  {'follow d0':>22}  {'follow d0+1':>22}  {'signed AR d0':>26}  {'signed AR d0+1':>26}")
        for g in groups:
            s, r = g["stats"], g["random"]
            fr = lambda k: f"{s[k]['mean']:.0%} [{s[k]['lo']:.0%},{s[k]['hi']:.0%}] r{r[k]['mean']:.0%}"
            sa = lambda k: f"{p(s[k]['mean'])} [{p(s[k]['lo'])},{p(s[k]['hi'])}] r{p(r[k]['mean'])}"
            print(f"{g['label']:<22}{g['n']:>3}  {fr('follow_day0'):>22}  {fr('follow_day01'):>22}  "
                  f"{sa('signed_day0'):>26}  {sa('signed_day01'):>26}")
        print("random-group 95% ranges (follow d0): " + "; ".join(
            f"{g['label']} {g['random']['follow_day0']['lo']:.0%}-{g['random']['follow_day0']['hi']:.0%}" for g in groups))
        for s, d in diffs.items():
            fmt = (lambda v: f"{v * 100:+.1f} pts") if s.startswith("follow") else p
            print(f"suppliers minus customers, {s}: {fmt(d['mean'])} [{fmt(d['lo'])}, {fmt(d['hi'])}]")
        print(f"semis majority following: {n_majority}/{len(events)} events; FinBERT right direction {fb_right}/{len(events)}; "
              f"Spearman(|score|, |AR|) = {finbert['spearman_abs_score_vs_abs_ar']:.2f}")
        print(f"ego network: {len(ego_nodes)} nodes, {len(edges)} edges; wrote {path}")
    return out


if __name__ == "__main__":
    build()
