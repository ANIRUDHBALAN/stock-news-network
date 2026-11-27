"""Step 4: answer the five questions. Everything goes to results/results.json.

Q1 Who moves with whom?       edges, influencers, followers, degree distribution
Q2 Does news text reveal it?  overlap of reaction and text edges vs degree-preserving shuffles
Q3 Hidden or obvious?         cross-sector share; Louvain communities vs sectors (NMI)
Q4 Can it predict?            2023 events: top-5 links and the pooled sub-industry vs three baselines
Q5 Case studies               SVB collapse (Mar 2023) and Nvidia earnings (May 2023)
Extra: how far news spreads, by news type (used for figure 9).
Everything is done once per event mode (config.MODES: shock and sentiment).

Reads : data/*_<mode>.parquet, results/*_edges*.csv, results/network_report_<mode>.json
Writes: results/results.json (modes side by side), results/prediction_summary_<mode>.csv,
        results/communities_<mode>.csv, data/prediction_rows_<mode>.parquet, data/event_spread_<mode>.parquet
"""
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import normalized_mutual_info_score

import config
from common import check, finish, load_companies, load_json, save_json, say, start


def load(mode):
    """Everything step 4 needs for one event mode, in one dict."""
    companies = load_companies()
    ar = pd.read_parquet(config.DATA_DIR / "ar.parquet")
    events = pd.read_parquet(config.DATA_DIR / f"events_{mode}.parquet")
    E = pd.DataFrame(0.0, index=ar.index, columns=ar.columns)
    ev = events[events["ticker"].isin(ar.columns) & events["date"].isin(ar.index)]
    for t, d, s in zip(ev["ticker"], ev["date"], ev["sign"]):
        E.at[d, t] = s
    return {
        "mode": mode, "companies": companies, "ar": ar, "events": ev.reset_index(drop=True), "E": E,
        "car": ar + ar.shift(-1),                                   # day 0 + day 1
        "car1": ar.shift(-1),                                       # day 1 only (next-day ripple)
        "own": (E != 0) | (E.shift(-1) != 0),                       # target has its own news
        "pairs": pd.read_parquet(config.DATA_DIR / f"reaction_pairs_{mode}.parquet"),
        "placebo": pd.read_parquet(config.DATA_DIR / f"placebo_pairs_{mode}.parquet"),
        "edges": pd.read_csv(config.RESULTS_DIR / f"reaction_edges_{mode}.csv"),
        "rel": pd.read_csv(config.RESULTS_DIR / "relation_edges.csv"),
        "rel_all": (pd.read_csv(config.RESULTS_DIR / "relation_edges_all.csv")
                    if (config.RESULTS_DIR / "relation_edges_all.csv").exists() else None),
        "com": pd.read_csv(config.RESULTS_DIR / "comention_edges.csv"),
        "net": load_json(config.RESULTS_DIR / f"network_report_{mode}.json"),
        "sector": dict(zip(companies["ticker"], companies["sector"])),
        "sub": dict(zip(companies["ticker"], companies["sub_industry"])),
    }


def bootstrap_ci(values, rng, n=config.N_BOOT):
    """Mean and 95% percentile bootstrap CI."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return {"mean": float(v.mean()), "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)), "n": int(len(v))}


# --------------------------------------------------------------------------
def q1_who_moves(d, diag):
    """Edges, top influencers (out-strength) and followers (in-strength)."""
    e = d["edges"]
    tickers = list(d["ar"].columns)
    out_s = e.groupby("source")["effect"].apply(lambda x: x.abs().sum()).reindex(tickers, fill_value=0)
    in_s = e.groupby("target")["effect"].apply(lambda x: x.abs().sum()).reindex(tickers, fill_value=0)
    out_d = e.groupby("source").size().reindex(tickers, fill_value=0)
    in_d = e.groupby("target").size().reindex(tickers, fill_value=0)
    def top(strength, degree, k=10):
        """The k companies with the largest strength."""
        best = strength.sort_values(ascending=False).head(k)
        return [{"ticker": t, "strength": float(v), "degree": int(degree[t]), "sector": d["sector"].get(t)}
                for t, v in best.items() if v > 0]

    res = {"n_edges": len(e), "n_nodes_with_edges": int(((out_d + in_d) > 0).sum()),
           "n_companies": len(tickers), "n_pairs_tested": d["net"]["n_pairs_tested"],
           "placebo_edges": d["net"]["placebo_edges"],
           "n_positive": int((e["effect"] > 0).sum()), "n_negative": int((e["effect"] < 0).sum()),
           "density": len(e) / max(d["net"]["n_pairs_tested"], 1),
           "influencers": top(out_s, out_d), "followers": top(in_s, in_d),
           "out_degree_counts": out_d.value_counts().sort_index().to_dict(),
           "in_degree_counts": in_d.value_counts().sort_index().to_dict(),
           "median_abs_effect": float(e["effect"].abs().median()) if len(e) else None}
    say(diag, f"Q1: {res['n_edges']} edges among {res['n_nodes_with_edges']} companies "
              f"(placebo/null run: {res['placebo_edges']} edges)")
    if res["influencers"]:
        say(diag, f"Q1: top influencer {res['influencers'][0]['ticker']}, top follower {res['followers'][0]['ticker']}")
    return res


def undirected(pairs):
    """Set of unordered pairs."""
    return {tuple(sorted(p)) for p in pairs}


def q2_overlap(d, rng, diag):
    """Overlap of reaction and text edges vs a degree-preserving shuffle of the text network."""
    react = undirected(zip(d["edges"]["source"], d["edges"]["target"]))
    nodes = list(d["ar"].columns)
    out = {"reaction_pairs": len(react), "used": d["net"]["text_network"]}
    for name, df, a, b in [("llm", d["rel"], "source", "target"), ("comention", d["com"], "a", "b")]:
        text = undirected(zip(df[a], df[b])) if len(df) else set()
        text = {p for p in text if p[0] != p[1]}
        obs = len(react & text)
        res = {"text_pairs": len(text), "overlap": obs}
        if len(text) >= 2:
            # the relation network gets its own random stream, so adding it leaves every later
            # random draw (co-mention null, Q3, Q4 baselines) exactly as before
            r_net = np.random.default_rng(config.SEED + 1) if name == "llm" else rng
            G = nx.Graph()
            G.add_nodes_from(nodes)
            G.add_edges_from(text)
            null = []
            for _ in range(config.N_SHUFFLES):
                H = G.copy()
                try:
                    nx.double_edge_swap(H, nswap=5 * H.number_of_edges(), max_tries=100 * H.number_of_edges(),
                                        seed=int(r_net.integers(1e9)))
                except nx.NetworkXException:
                    pass
                null.append(len(react & undirected(H.edges())))
            null = np.array(null)
            res.update({"null_mean": float(null.mean()), "null_sd": float(null.std()),
                        "z": float((obs - null.mean()) / null.std()) if null.std() > 0 else None,
                        "p_empirical": float((1 + (null >= obs).sum()) / (1 + len(null))),
                        "null_values": null.tolist(),
                        "share_text_edges_in_reaction": obs / len(text),
                        "share_reaction_edges_in_text": obs / max(len(react), 1)})
            hidden = [p for p in react & text if d["sector"].get(p[0]) != d["sector"].get(p[1])]
            res["cross_sector_overlap_pairs"] = [list(p) for p in sorted(hidden)][:30]
        out[name] = res
        z = res.get("z")
        shown = "relation network" if name == "llm" else name
        say(diag, f"Q2 ({shown}): overlap {obs} of {len(text)} text pairs; null mean "
                  f"{res.get('null_mean', float('nan')):.1f}, z = {z if z is None else round(z, 2)}")
    return out


def q3_hidden(d, rng, diag):
    """Cross-sector share vs all tested pairs; Louvain communities vs sectors."""
    e, p = d["edges"], d["pairs"]
    res = {"cross_sector_share": float((~e["same_sector"]).mean()) if len(e) else None,
           "cross_sector_share_all_pairs": float((~p["same_sector"]).mean()),
           "cross_sector_share_positive": float((~e.loc[e["effect"] > 0, "same_sector"]).mean()) if (e["effect"] > 0).any() else None,
           "cross_sector_share_negative": float((~e.loc[e["effect"] < 0, "same_sector"]).mean()) if (e["effect"] < 0).any() else None}
    sec_pairs = e.groupby(["source_sector", "target_sector"]).size().reset_index(name="n")
    res["sector_pair_counts"] = sec_pairs.to_dict(orient="records")

    pos = e[e["effect"] > 0]
    G = nx.Graph()
    for r in pos.itertuples():
        w = G[r.source][r.target]["weight"] + r.z if G.has_edge(r.source, r.target) else r.z
        G.add_edge(r.source, r.target, weight=w)
    if G.number_of_edges() >= 3:
        comms = nx.community.louvain_communities(G, weight="weight", seed=config.SEED)
        label = {t: i for i, c in enumerate(comms) for t in c}
        nodes = sorted(label)
        comm = [label[t] for t in nodes]
        sec = [d["sector"][t] for t in nodes]
        sub = [d["sub"][t] for t in nodes]
        nmi = normalized_mutual_info_score(sec, comm)
        nmi_sub = normalized_mutual_info_score(sub, comm)
        null = [normalized_mutual_info_score(rng.permutation(sec), comm) for _ in range(1000)]
        res.update({"n_communities": len(comms), "n_nodes": len(nodes),
                    "modularity": nx.community.modularity(G, comms, weight="weight"),
                    "nmi_sector": nmi, "nmi_sub_industry": nmi_sub,
                    "nmi_null_mean": float(np.mean(null)), "nmi_null_p95": float(np.percentile(null, 95)),
                    "nmi_p_empirical": float((1 + (np.array(null) >= nmi).sum()) / 1001)})
        pd.DataFrame({"ticker": nodes, "community": comm, "sector": sec, "sub_industry": sub}).to_csv(
            config.RESULTS_DIR / f"communities_{d['mode']}.csv", index=False)
        say(diag, f"Q3: NMI(communities, sectors) = {nmi:.2f} vs shuffled-label null {np.mean(null):.2f} "
                  f"(95th pct {np.percentile(null, 95):.2f}); {len(comms)} communities")
    cs = res["cross_sector_share"]
    say(diag, f"Q3: cross-sector share of edges {'n/a' if cs is None else f'{cs:.0%}'} vs "
              f"{res['cross_sector_share_all_pairs']:.0%} of all tested pairs")
    return res


def cluster_boot_mean(values, clusters, mask, rng, n=config.N_BOOT):
    """Mean of values[mask] with a 95% CI that resamples whole source companies (clusters)."""
    df = pd.DataFrame({"v": np.where(mask, values, 0.0), "n": mask.astype(float), "c": clusters})
    per = df.groupby("c")[["v", "n"]].sum()
    s, k = per["v"].values, per["n"].values
    idx = rng.integers(0, len(per), size=(n, len(per)))
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = s[idx].sum(axis=1) / k[idx].sum(axis=1)
    return {"mean": float(s.sum() / max(k.sum(), 1)), "lo": float(np.nanpercentile(boots, 2.5)),
            "hi": float(np.nanpercentile(boots, 97.5)), "n_pairs": int(k.sum())}, boots


def pooled_tests(d, rng, diag):
    """Average reaction over GROUPS of pairs. Much more power than single links.

    excess effect = effect - its random-day null mean (in return units).
    The same groups on the placebo network (fake event days) give the null value.
    CIs resample source companies, because pairs sharing a source are not independent.
    """
    com = undirected(zip(d["com"]["a"], d["com"]["b"]))
    out = {}
    for name, df in [("real", d["pairs"]), ("placebo", d["placebo"])]:
        p = df.copy()
        p["excess"] = p["effect"] - p["null_mean"]
        sec_s, sec_t = p["source"].map(d["sector"]), p["target"].map(d["sector"])
        same_sub = (p["source"].map(d["sub"]) == p["target"].map(d["sub"])).values
        same_sec = (sec_s == sec_t).values
        text = np.array([tuple(sorted(x)) in com for x in zip(p["source"], p["target"])])
        groups = {"same sub-industry": same_sub, "same sector, other sub-industry": same_sec & ~same_sub,
                  "different sector": ~same_sec, "linked in news text": text,
                  "not linked in news text": ~text, "text-linked, different sector": text & ~same_sec,
                  # the same comparison WITHIN a sector group: does text add anything beyond the labels?
                  "text-linked, same sub-industry": text & same_sub,
                  "not text-linked, same sub-industry": ~text & same_sub,
                  "not text-linked, different sector": ~text & ~same_sec}
        res, boots = {}, {}
        for g, mask in groups.items():
            res[g], boots[g] = cluster_boot_mean(p["excess"].values, p["source"].values, mask,
                                                 np.random.default_rng(config.SEED))   # same resamples
        for label, a, b in [("text minus not text", "linked in news text", "not linked in news text"),
                            ("same sub-industry minus different sector", "same sub-industry", "different sector"),
                            ("text minus not text, within same sub-industry", "text-linked, same sub-industry",
                             "not text-linked, same sub-industry"),
                            ("text minus not text, within different sectors", "text-linked, different sector",
                             "not text-linked, different sector")]:
            diff = boots[a] - boots[b]
            res[label] = {"mean": res[a]["mean"] - res[b]["mean"], "lo": float(np.nanpercentile(diff, 2.5)),
                          "hi": float(np.nanpercentile(diff, 97.5))}
        out[name] = res
    for g, v in out["real"].items():
        pl = out["placebo"][g]["mean"]
        say(diag, f"pooled {g:<42} excess {v['mean']*100:+.3f}% [{v['lo']*100:+.3f}, {v['hi']*100:+.3f}]"
                  f"  placebo {pl*100:+.3f}%")
    return out


REL_GROUPS = ["supplier/customer", "customer news → supplier", "supplier news → customer",
              "competitor", "partner", "co-mentioned only", "unlinked"]
REL_STRATA = ["same sub-industry", "different sector"]


def q2_relations(d, diag):
    """Pooled excess reaction by relation type (from the hand-labelled relation file).

    Groups (a pair can be in more than one typed group, e.g. supplier AND competitor):
      supplier/customer         either company supplies the other
      customer news → supplier  the event company is the customer, the reacting company its supplier
      supplier news → customer  the event company is the supplier, the reacting company its customer
      competitor, partner       as labelled
      co-mentioned only         in the co-mention network (>= MIN_COMENTION_URLS shared articles), no typed relation
      unlinked                  no typed relation and not co-mentioned (the reference group)
    Each group is shown within the same sub-industry and across different sectors. CIs resample source
    companies (same resamples for every group, so group minus unlinked is a paired difference).
    The placebo value is the same group on the placebo pairs (fake event days).
    """
    com = undirected(zip(d["com"]["a"], d["com"]["b"]))
    versions = [("main", d["rel"])] + ([("all_confidence", d["rel_all"])] if d["rel_all"] is not None else [])
    out = {"min_conf": config.RELATION_MIN_CONF, "min_pairs": config.MIN_GROUP_PAIRS,
           "min_comention_urls": config.MIN_COMENTION_URLS}
    for version, rel in versions:
        sup_dir = set(zip(rel.loc[rel["relation"] == "supplier_of", "source"],
                          rel.loc[rel["relation"] == "supplier_of", "target"]))      # (supplier, customer)
        typed = {"supplier/customer": undirected(sup_dir),
                 "competitor": undirected(zip(rel.loc[rel["relation"] == "competitor", "source"],
                                              rel.loc[rel["relation"] == "competitor", "target"])),
                 "partner": undirected(zip(rel.loc[rel["relation"] == "partner", "source"],
                                           rel.loc[rel["relation"] == "partner", "target"]))}
        any_typed = set().union(*typed.values())
        ver = {"n_links": {k: len(v) for k, v in typed.items()}}
        for name, df in [("real", d["pairs"]), ("placebo", d["placebo"])]:
            p = df.reset_index(drop=True)
            excess = (p["effect"] - p["null_mean"]).values
            src, tgt = p["source"].values, p["target"].values
            key = [tuple(sorted(x)) for x in zip(src, tgt)]
            same_sub = (p["source"].map(d["sub"]) == p["target"].map(d["sub"])).values
            diff_sec = (p["source"].map(d["sector"]) != p["target"].map(d["sector"])).values
            member = {g: np.array([k in s for k in key]) for g, s in typed.items()}
            in_com = np.array([k in com for k in key])
            typed_any = np.array([k in any_typed for k in key])
            member["customer news → supplier"] = np.array([(t, s) in sup_dir for s, t in zip(src, tgt)])
            member["supplier news → customer"] = np.array([(s, t) in sup_dir for s, t in zip(src, tgt)])
            member["co-mentioned only"] = in_com & ~typed_any
            member["unlinked"] = ~in_com & ~typed_any
            res, boots = {}, {}
            for st, smask in zip(REL_STRATA, [same_sub, diff_sec]):
                for g in REL_GROUPS:
                    mask = member[g] & smask
                    k = f"{g} | {st}"
                    if mask.sum() == 0:
                        res[k] = {"mean": None, "lo": None, "hi": None, "n_pairs": 0}
                        boots[k] = None
                    else:
                        res[k], boots[k] = cluster_boot_mean(excess, src, mask, np.random.default_rng(config.SEED))
                    res[k]["n_sources"] = int(len(set(src[mask])))
                    res[k]["n_links"] = int(len({key[i] for i in np.flatnonzero(mask)}))
                    res[k]["too_small"] = res[k]["n_pairs"] < config.MIN_GROUP_PAIRS
                ref = f"unlinked | {st}"
                for g in REL_GROUPS[:-1]:
                    k = f"{g} | {st}"
                    if boots[k] is None or res[k]["mean"] is None:
                        res[f"{k} minus unlinked"] = {"mean": None, "lo": None, "hi": None}
                        continue
                    diff = boots[k] - boots[ref]
                    res[f"{k} minus unlinked"] = {"mean": res[k]["mean"] - res[ref]["mean"],
                                                  "lo": float(np.nanpercentile(diff, 2.5)),
                                                  "hi": float(np.nanpercentile(diff, 97.5))}
            ver[name] = res
        out[version] = ver

    pc = lambda v: "   n/a  " if v is None else f"{v*100:+.3f}%"
    for version in [v for v, _ in versions]:
        V = out[version]
        say(diag, f"Q2 relation types ({version}: confidence >= "
                  f"{config.RELATION_MIN_CONF if version == 'main' else 0}); typed links: "
                  + ", ".join(f"{k} {n}" for k, n in V["n_links"].items()))
        if version != "main":    # robustness: only the differences
            for st in REL_STRATA:
                say(diag, f"  [{st}] minus unlinked: " + "; ".join(
                    f"{g} {pc(V['real'][f'{g} | {st} minus unlinked']['mean'])} "
                    f"[{pc(V['real'][f'{g} | {st} minus unlinked']['lo'])}, {pc(V['real'][f'{g} | {st} minus unlinked']['hi'])}]"
                    f"{' (too small)' if V['real'][f'{g} | {st}']['too_small'] else ''}"
                    for g in REL_GROUPS[:-1]))
            continue
        for st in REL_STRATA:
            for g in REL_GROUPS:
                v, pl = V["real"][f"{g} | {st}"], V["placebo"][f"{g} | {st}"]
                dd = V["real"].get(f"{g} | {st} minus unlinked")
                dtxt = "" if dd is None else f"  minus unlinked {pc(dd['mean'])} [{pc(dd['lo'])}, {pc(dd['hi'])}]"
                say(diag, f"  [{st}] {g:<26} pairs {v['n_pairs']:>5} (links {v['n_links']:>4}, sources "
                          f"{v['n_sources']:>3})  excess {pc(v['mean'])} [{pc(v['lo'])}, {pc(v['hi'])}]"
                          f"  placebo {pc(pl['mean'])}{dtxt}{'  TOO SMALL TO INTERPRET' if v['too_small'] else ''}")
    return out


# --------------------------------------------------------------------------
def q4_predict(d, rng, diag):
    """Predict which companies move, and in which direction, on 2023 events.

    Every method names some target companies and a direction for each:
      network            top-5 links of the source by |z| (2021-2022), direction = event sign x link sign
      network_fdr_only   the same, but only links that passed the false-discovery test
      same_sub_industry  ALL other companies in the source's sub-industry, direction = event sign
                         (pooled prediction: "the sub-industry moves with it")
      price_correlation  baseline: 5 most correlated stocks (2021-2022 abnormal returns)
      same_sector_random baseline: 5 random stocks from the same sector
      random             baseline: 5 random stocks
    Scores (each one value per event, then bootstrapped over events):
      hit_rate           share of named targets whose day 0+1 abnormal return has the predicted sign
      portfolio_hit_rate does the AVERAGE predicted-direction return of the named targets come out > 0?
      hit_rate_day1      like hit_rate but day 1 only: the next-day ripple, without same-day co-movement
    """
    ar, car, car1, own, pairs = d["ar"], d["car"], d["car1"], d["own"], d["pairs"]
    tickers = list(ar.columns)
    corr = ar.loc[:config.TRAIN_END].corr(min_periods=100)
    test = d["events"][d["events"]["date"] >= config.TEST_START]
    by_source = {s: g.reindex(g["z"].abs().sort_values(ascending=False).index)
                 for s, g in pairs.groupby("source")}
    rows = []
    for ev_id, ev in enumerate(test.itertuples()):
        g = by_source.get(ev.ticker)
        if g is None or len(g) < config.TOP_K or ev.date not in car.index:
            continue
        others = [t for t in tickers if t != ev.ticker]
        same = [t for t in others if d["sector"][t] == d["sector"][ev.ticker]]
        sub_peers = [t for t in others if d["sub"][t] == d["sub"][ev.ticker]]
        c = corr[ev.ticker].drop(ev.ticker).dropna()
        sig = g[g["significant"]]
        methods = {
            "network": list(zip(g["target"][:config.TOP_K], np.sign(g["effect"][:config.TOP_K]))),
            "network_fdr_only": list(zip(sig["target"][:config.TOP_K], np.sign(sig["effect"][:config.TOP_K]))),
            "same_sub_industry": [(t, 1.0) for t in sub_peers],
            "price_correlation": [(t, np.sign(c[t])) for t in c.abs().sort_values(ascending=False).index[:config.TOP_K]],
            "same_sector_random": [(t, 1.0) for t in (rng.choice(same, size=min(config.TOP_K, len(same)),
                                                                 replace=False) if same else [])],
            "random": [(t, 1.0) for t in rng.choice(others, size=config.TOP_K, replace=False)],
        }
        for m, targets in methods.items():
            for t, link_sign in targets:
                y, y1 = car.at[ev.date, t], car1.at[ev.date, t]
                if own.at[ev.date, t] or not np.isfinite(y) or y == 0:
                    continue
                pred = ev.sign * link_sign
                hit1 = float(np.sign(y1) == pred) if np.isfinite(y1) and y1 != 0 else np.nan
                rows.append((ev_id, ev.ticker, ev.date, ev.sign, m, t, pred, y,
                             float(np.sign(y) == pred), pred * y, hit1))
    pr = pd.DataFrame(rows, columns=["event", "source", "date", "sign", "method", "target", "pred",
                                     "car", "hit", "signed_return", "hit_day1"])
    pr.to_parquet(config.DATA_DIR / f"prediction_rows_{d['mode']}.parquet")

    # one value per event (mean over its targets), then bootstrap over events
    per_event = pr.groupby(["method", "event"])[["hit", "signed_return", "hit_day1"]].mean().reset_index()
    per_event["portfolio_hit"] = (per_event["signed_return"] > 0).astype(float)
    names = {"hit": "hit_rate", "portfolio_hit": "portfolio_hit_rate", "hit_day1": "hit_rate_day1",
             "signed_return": "signed_return"}
    summary = {}
    for m, g in per_event.groupby("method"):
        summary[m] = {names[s]: bootstrap_ci(g[s], rng) for s in names}
        summary[m].update({"n_events": int(g["event"].nunique()),
                           "n_predictions": int((pr["method"] == m).sum()),
                           "targets_per_event": float((pr["method"] == m).sum() / max(g["event"].nunique(), 1))})
    baselines = ["price_correlation", "same_sector_random", "random"]
    best = max((b for b in baselines if b in summary), key=lambda m: summary[m]["hit_rate"]["mean"] or 0,
               default=None)

    # paired comparisons, on the events both methods have
    comparisons = []
    pairs_to_compare = []
    for a, b in [("network", best), ("same_sub_industry", "random"), ("same_sub_industry", "same_sector_random"),
                 ("same_sub_industry", best), ("same_sub_industry", "network")]:
        if a in summary and b in summary and a != b and (a, b) not in pairs_to_compare:
            pairs_to_compare.append((a, b))
    for a, b in pairs_to_compare:
        for s in ["hit", "portfolio_hit", "hit_day1"]:
            wide = per_event.pivot(index="event", columns="method", values=s)
            diff = (wide[a] - wide[b]).dropna()
            ci = bootstrap_ci(diff, rng)
            comparisons.append({"a": a, "b": b, "score": names[s], **ci,
                                "a_better": ci["lo"] is not None and ci["lo"] > 0,
                                "b_better": ci["hi"] is not None and ci["hi"] < 0})
    res = {"methods": summary, "best_baseline": best, "comparisons": comparisons,
           "n_test_events": int(len(test)), "n_events_used": int(pr["event"].nunique())}
    pd.DataFrame([{"mode": d["mode"], "method": m,
                   **{f"{k}_{x}": v[k][x] for k in names.values() for x in ("mean", "lo", "hi")},
                   "n_events": v["n_events"], "targets_per_event": v["targets_per_event"]}
                  for m, v in summary.items()]).to_csv(
        config.RESULTS_DIR / f"prediction_summary_{d['mode']}.csv", index=False)

    for m, v in summary.items():
        h, p, h1 = v["hit_rate"], v["portfolio_hit_rate"], v["hit_rate_day1"]
        say(diag, f"Q4 {m:<20} hit {h['mean']:.1%} [{h['lo']:.1%}, {h['hi']:.1%}]  portfolio {p['mean']:.1%} "
                  f"[{p['lo']:.1%}, {p['hi']:.1%}]  day-1 {h1['mean']:.1%}  events {v['n_events']}")
    rh = summary.get("random", {}).get("hit_rate", {})
    if rh.get("mean") is not None:
        inside = 0.45 <= rh["mean"] <= 0.55
        ci_has_half = rh["lo"] <= 0.5 <= rh["hi"]
        status = "PASS" if inside else ("WARN" if ci_has_half else "FAIL")
        note = {"PASS": "", "WARN": "outside 45-55% but the CI includes 50%: too few events",
                "FAIL": "points to a bug"}[status]
        check(diag, f"[{d['mode']}] random baseline hit rate ~50%", status,
              f"{rh['mean']:.1%} [{rh['lo']:.1%}, {rh['hi']:.1%}]", note)
    if best and "network" in summary:
        n, b = summary["network"]["hit_rate"], summary[best]["hit_rate"]
        overlap = n["lo"] <= b["hi"] and b["lo"] <= n["hi"]
        res["network_beats_best"] = (not overlap) and n["mean"] > b["mean"]
        say(diag, "Q4: NO EVIDENCE network beats baseline" if not res["network_beats_best"]
            else f"Q4: network beats the best baseline ({best})")
    for c in comparisons:
        say(diag, f"Q4: {c['a']} - {c['b']} ({c['score']}): {c['mean']*100:+.1f} pts "
                  f"[{c['lo']*100:+.1f}, {c['hi']*100:+.1f}]")
    return res


# --------------------------------------------------------------------------
def sub_industry_case(d, rng, source, days, sign, k=10):
    """Pooled prediction for a case study: 'the source's sub-industry moves with it'.

    Needs no trained links, so it works even when the source has too few events for the network.
    Null: the same number of companies drawn at random, 2,000 times.
    """
    ar = d["ar"]
    actual = (sign * ar.loc[days].sum(min_count=1)).drop(source, errors="ignore").dropna()
    members = [t for t in actual.index if d["sub"].get(t) == d["sub"].get(source)]
    if not members:
        return None
    obs = float(actual[members].mean())
    null = np.array([actual.iloc[rng.choice(len(actual), len(members), replace=False)].mean()
                     for _ in range(2000)])
    act_top = actual.sort_values(ascending=False).index[:k]
    return {"source": source, "sub_industry": d["sub"].get(source), "n_members": len(members),
            "members": members, "mean_signed_car": obs,
            "mean_signed_car_others": float(actual.drop(members).mean()),
            "null_p95": float(np.percentile(null, 95)), "p_empirical": float((1 + (null >= obs).sum()) / 2001),
            "members_in_actual_top10": int(sum(t in members for t in act_top)),
            "expected_in_top10_random": k * len(members) / len(actual)}


def case_study(d, rng, sources, window, label, sign, diag):
    """Predicted vs actual movers for one news event window.

    `sign` is the direction of the story (bad news -1, good news +1). The events this mode
    finds in the window are reported next to it, so disagreements are visible.
    Two predictions: the source's network links (needs enough 2021-2022 events) and the
    pooled sub-industry ("its sub-industry moves with it", always available).
    """
    ar, pairs, events = d["ar"], d["pairs"], d["events"]
    days = ar.index[(ar.index >= window[0]) & (ar.index <= window[1])]
    out = {"label": label, "window": list(window), "candidates": sources, "sign_used": sign}
    sub_source = next((s for s in sources if s in ar.columns), None)
    out["sub_industry"] = sub_industry_case(d, rng, sub_source, days, sign) if sub_source and len(days) else None
    si = out["sub_industry"]
    if si:
        say(diag, f"Q5 {label}: sub-industry of {sub_source} ({si['sub_industry']}, {si['n_members']} firms) moved "
                  f"{si['mean_signed_car']*100:+.1f}% in the news direction (random groups 95th pct "
                  f"{si['null_p95']*100:+.1f}%); {si['members_in_actual_top10']} of the actual top-10 "
                  f"(random {si['expected_in_top10_random']:.1f})")

    source = next((s for s in sources if s in set(pairs["source"])), None)
    out["available"] = source is not None and len(days) > 0
    shown = source or sub_source                 # the company whose events we list
    ev = events[(events["ticker"] == shown) & events["date"].isin(days)]
    out.update({"source": shown, "has_event": bool(len(ev)),
                "event_days": [{"date": str(r.date.date()), "sign": int(r.sign), "score": float(r.score),
                                "ar": float(r.ar), "title": r.top_title} for r in ev.itertuples()],
                "event_sign_agrees": bool(len(ev)) and bool((ev["sign"] == sign).all())})
    if not out["available"]:
        say(diag, f"Q5 {label}: no network prediction (none of {sources} has enough 2021-2022 events)")
        return out

    g = pairs[pairs["source"] == source].set_index("target")
    window_car = ar.loc[days].sum(min_count=1).drop(source, errors="ignore")
    common = g.index.intersection(window_car.dropna().index)
    pred_score = sign * g.loc[common, "z"]
    actual = sign * window_car[common]
    k = 10
    pred_top = pred_score.sort_values(ascending=False).index[:k].tolist()
    act_top = actual.sort_values(ascending=False).index[:k].tolist()
    rho, _ = spearmanr(pred_score, actual)
    null = [spearmanr(rng.permutation(pred_score.values), actual.values)[0] for _ in range(1000)]
    same_sub = [t for t in common if d["sub"].get(t) == d["sub"].get(source)]
    out.update({
        "predicted_top": [{"ticker": t, "z": float(g.at[t, "z"]), "effect": float(g.at[t, "effect"]),
                           "window_car": float(window_car[t]), "sector": d["sector"][t]} for t in pred_top],
        "actual_top": [{"ticker": t, "window_car": float(window_car[t]), "sector": d["sector"][t]} for t in act_top],
        "overlap_top10": len(set(pred_top) & set(act_top)), "overlap_expected_random": k * k / len(common),
        "spearman": float(rho), "spearman_null_p95": float(np.percentile(null, 95)),
        "spearman_p_empirical": float((1 + (np.array(null) >= rho).sum()) / 1001),
        "mean_signed_car_predicted_top": float(actual[pred_top].mean()),
        "mean_signed_car_same_sub_industry": float(actual[same_sub].mean()) if same_sub else None,
        "mean_signed_car_all": float(actual.mean()), "n_targets": len(common),
        "source_window_car": float(ar.loc[days, source].sum(min_count=1)) if source in ar else None,
    })
    say(diag, f"Q5 {label}: source {source}, event in window: {out['has_event']} "
              f"({', '.join(e['date'] + (' +' if e['sign'] > 0 else ' -') for e in out['event_days']) or 'none'})")
    say(diag, f"Q5 {label}: predicted top-10 {pred_top}")
    say(diag, f"Q5 {label}: actual top-10    {act_top}")
    say(diag, f"Q5 {label}: overlap {out['overlap_top10']} (random {out['overlap_expected_random']:.1f}), "
              f"Spearman {rho:.2f} (null 95th pct {out['spearman_null_p95']:.2f})")
    return out


def spread_by_type(d, rng, diag):
    """How many other companies make an abnormal move after news, by news type, vs all days."""
    car, ar = d["car"], d["ar"]
    sd = car.std()
    big = (car.abs() > 2 * sd)                     # abnormal mover: |CAR| above 2 sd
    share_day = big.mean(axis=1)                   # share of companies moving that day
    baseline = float(share_day.mean())
    ev = d["events"].copy()
    ev = ev[ev["date"].isin(car.index)]
    ev["spread"] = [(big.loc[dt].drop(t).mean()) for t, dt in zip(ev["ticker"], ev["date"])]
    ev["own_signed_car"] = [s * car.at[dt, t] for t, dt, s in zip(ev["ticker"], ev["date"], ev["sign"])]
    ev.to_parquet(config.DATA_DIR / f"event_spread_{d['mode']}.parquet")
    res = {"baseline_share_all_days": baseline, "by_type": {}}
    for t, g in ev.groupby("news_type"):
        res["by_type"][t] = {"spread": bootstrap_ci(g["spread"], rng),
                             "own_signed_car": bootstrap_ci(g["own_signed_car"], rng), "n_events": len(g)}
    say(diag, f"spread: share of companies with |CAR|>2sd on an average day {baseline:.1%}; by type: " +
        ", ".join(f"{t} {v['spread']['mean']:.1%}" for t, v in res["by_type"].items()))
    return res


# --------------------------------------------------------------------------
def analyse_mode(mode, diag):
    """Q1-Q5 (plus pooled tests and spread) for one event mode."""
    rng = np.random.default_rng(config.SEED)
    d = load(mode)
    say(diag, f"========== {config.MODE_LABELS.get(mode, mode)} ({mode}) ==========")
    res = {"q1": q1_who_moves(d, diag), "q2": q2_overlap(d, rng, diag), "q3": q3_hidden(d, rng, diag),
           "pooled": pooled_tests(d, rng, diag), "q2_relations": q2_relations(d, diag),
           "q4": q4_predict(d, rng, diag)}
    res["q5"] = {"svb": case_study(d, rng, config.SVB_TICKERS, config.SVB_WINDOW, "SVB collapse",
                                   config.SVB_SIGN, diag),
                 "nvda": case_study(d, rng, ["NVDA"], config.NVDA_WINDOW, "Nvidia earnings",
                                    config.NVDA_SIGN, diag)}
    res["spread"] = spread_by_type(d, rng, diag)
    res["network"] = d["net"]
    return res


def headline(res):
    """The five headline numbers for one mode."""
    q2u = res["q2"][res["q2"]["used"]]
    m = res["q4"]["methods"]
    best = res["q4"]["best_baseline"]
    get = lambda k, s="hit_rate": m.get(k, {}).get(s, {}).get("mean")
    return {
        "reaction_edges": res["q1"]["n_edges"], "placebo_edges": res["q1"]["placebo_edges"],
        "text_overlap": q2u.get("overlap"), "text_overlap_null_mean": q2u.get("null_mean"),
        "text_overlap_z": q2u.get("z"),
        "cross_sector_share": res["q3"]["cross_sector_share"],
        "cross_sector_share_all_pairs": res["q3"]["cross_sector_share_all_pairs"],
        "network_hit_rate": get("network"), "best_baseline": best, "best_baseline_hit_rate": get(best),
        "network_beats_best": res["q4"].get("network_beats_best"),
        "sub_industry_hit_rate": get("same_sub_industry"),
        "sub_industry_portfolio_hit_rate": get("same_sub_industry", "portfolio_hit_rate"),
        "random_portfolio_hit_rate": get("random", "portfolio_hit_rate"),
        "nvda_spearman": res["q5"]["nvda"].get("spearman"), "svb_spearman": res["q5"]["svb"].get("spearman"),
    }


def main():
    """Run step 4 for every event mode; results.json holds the modes side by side."""
    diag = start("4_analysis")
    print("\n  DIAGNOSTICS")
    old = load_json(config.RESULTS_DIR / "results.json", {}) or {}
    modes = old.get("modes", {})            # keep modes not rerun this time (`--mode=...`)
    for mode in config.MODES:
        modes[mode] = analyse_mode(mode, diag)
    order = [m for m in config.EVENT_MODES if m in modes]
    res = {
        "primary_mode": config.EVENT_MODE if config.EVENT_MODE in modes else order[0],
        "mode_order": order, "mode_labels": {m: config.MODE_LABELS.get(m, m) for m in order},
        "modes": {m: modes[m] for m in order},
        "headline": {m: headline(modes[m]) for m in order},
        "data": load_json(config.RESULTS_DIR / "data_report.json"),
        "nlp": load_json(config.RESULTS_DIR / "nlp_report.json"),
        "validation": load_json(config.RESULTS_DIR / "validation.json", {}),
        "config": {"start": config.START, "end": config.END, "train_end": config.TRAIN_END,
                   "event_threshold": config.EVENT_THRESHOLD, "shock_sd": config.SHOCK_SD,
                   "n_null": config.N_NULL, "fdr_q": config.FDR_Q, "min_events": config.MIN_EVENTS,
                   "top_k": config.TOP_K, "n_shuffles": config.N_SHUFFLES, "n_boot": config.N_BOOT,
                   "quick": config.QUICK},
    }
    save_json(res, config.RESULTS_DIR / "results.json")
    finish(diag)


if __name__ == "__main__":
    main()
