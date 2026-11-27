"""Everything about the Nvidia case in one report (read-only: changes no result, site or figure).

Reads : data/ar.parquet, data/returns.parquet (daily LOG returns), data/headlines.parquet (FinBERT),
        data/events_shock.parquet, data/reaction_pairs_<mode>.parquet, results/reaction_edges_<mode>.csv,
        data/relations_new_updated.csv, data/news.parquet, results/companies.csv
Writes: results/nvidia_case.md, results/nvidia_case.json

Run:  python nvidia_case.py
Definitions:
  abnormal return (AR) = log return minus the equal-weighted mean of our stocks with prices that day (as in the pipeline)
  "moved in the same direction" = sign of the company's AR on the event day equals the NVDA event sign
  follow rate = share of NVDA shock events where X moved in the same direction (day 0, and day 0+1)
  monthly return = exp(sum of daily log returns) - 1
"""
import json
import sys

import numpy as np
import pandas as pd

import config

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
D, R = config.DATA_DIR, config.RESULTS_DIR
WATCH = ("MPWR VRT MRVL AVGO AMD INTC MU ANET AMAT LRCX KLAC TER CDNS SNPS SMCI DELL HPE MSFT ORCL "
         "COHR LITE APH ETN JBL FLEX ADBE").split()
OMICRON = ["UAL", "DAL", "LUV", "BA", "GE", "RTX"]
OMICRON_DAYS = ["2021-11-26", "2021-11-29"]
WINDOW = ("2023-05-22", "2023-05-31")
MOVERS = ("2023-05-24", "2023-05-26")
REACT_DAYS = ["2023-05-25", "2023-05-26"]


def pct(v, d=2):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v * 100:+.{d}f}%"


def num(v, d=2):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in r) + " |")
    return "\n".join(out) + "\n"


def clean(x):
    """JSON-safe (NaN -> None, numpy -> python, timestamps -> str)."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, pd.Timestamp):
        return x.strftime("%Y-%m-%d")
    return x


def main():
    comp = pd.read_csv(R / "companies.csv").set_index("ticker")
    ar = pd.read_parquet(D / "ar.parquet")
    ret = pd.read_parquet(D / "returns.parquet")
    heads = pd.read_parquet(D / "headlines.parquet")
    news = pd.read_parquet(D / "news.parquet")
    ev = pd.read_parquet(D / "events_shock.parquet")
    rel = pd.read_csv(config.RELATIONS_FILE)
    pairs = {m: pd.read_parquet(D / f"reaction_pairs_{m}.parquet") for m in config.EVENT_MODES}
    edges = {m: pd.read_csv(R / f"reaction_edges_{m}.csv") for m in config.EVENT_MODES}
    sector, sub = comp["sector"].to_dict(), comp["sub_industry"].to_dict()
    semis = [t for t in ar.columns if sub.get(t) == "Semiconductors" and t != "NVDA"]
    semi_eq = [t for t in ar.columns if sub.get(t) == "Semiconductor Materials & Equipment"]
    car2 = ar + ar.shift(-1)
    md, js = [], {}
    n_priced = int(ar.notna().any().sum())

    # shared-URL counts with NVDA (all, no threshold)
    nv_urls = set(news.loc[news["ticker"] == "NVDA", "url"])
    comention = news[news["url"].isin(nv_urls) & (news["ticker"] != "NVDA")].groupby("ticker")["url"].nunique()

    md.append("# The Nvidia case: everything in one place\n")
    md.append("Read-only extract (nothing in results.json, the sites or the paper was changed). "
              f"AR = log return minus the equal-weighted mean of our {n_priced} companies with 2021–2023 prices that day "
              f"({len(ar.columns) - n_priced} of the 183 have no prices in this period). Returns are log returns; "
              "monthly returns are compounded and shown as simple %. Headlines are FNSPID (Nasdaq.com) titles; "
              "`date` is the trading day each headline is assigned to.\n")

    # ------------------------------------------------------------------ A. timeline
    h_nv = heads[heads["ticker"] == "NVDA"].copy()
    h_nv["month"] = pd.to_datetime(h_nv["date"]).dt.to_period("M")
    rm = ret["NVDA"].groupby(ret.index.to_period("M")).sum()
    am = ar["NVDA"].groupby(ar.index.to_period("M")).sum()
    monthly = []
    for mth in sorted(set(rm.index)):
        g = h_nv[h_nv["month"] == mth]
        monthly.append({"month": str(mth), "n_headlines": len(g), "n_naming_nvidia": int(g["names_company"].sum()),
                        "mean_finbert": float(g["score"].mean()) if len(g) else None,
                        "return": float(np.exp(rm[mth]) - 1), "abnormal_return_sum": float(am[mth])})
    js["timeline_monthly"] = monthly
    md.append("## A. Timeline 2021–2023\n")
    md.append("### NVDA per month\n")
    md.append(table(["Month", "Headlines (tagged NVDA)", "…naming Nvidia", "Mean FinBERT", "Return", "Sum of daily AR"],
                    [[m["month"], m["n_headlines"], m["n_naming_nvidia"], num(m["mean_finbert"]), pct(m["return"], 1),
                      pct(m["abnormal_return_sum"], 1)] for m in monthly]))

    nv_ev = ev[ev["ticker"] == "NVDA"].sort_values("date")
    shock_rows = []
    for e in nv_ev.itertuples():
        d0 = e.date
        same = [t for t in semis if np.sign(ar.at[d0, t]) == e.sign]
        same_eq = [t for t in semi_eq if np.sign(ar.at[d0, t]) == e.sign]
        shock_rows.append({"date": d0, "ar": float(e.ar), "ar_in_sd": float(e.ar_in_sd), "sign": int(e.sign),
                           "top_headline": e.top_title, "finbert": float(e.score), "news_type": e.news_type,
                           "semis_same_direction": len(same), "semis_total": len(semis),
                           "semi_equipment_same_direction": len(same_eq), "semi_equipment_total": len(semi_eq)})
    js["nvda_shock_events"] = shock_rows
    md.append(f"### Every NVDA shock event ({len(shock_rows)})\n")
    md.append(f"Semiconductors = the other {len(semis)} companies in NVDA's sub-industry; equipment = the "
              f"{len(semi_eq)} Semiconductor Materials & Equipment companies. Counted on the event day (day 0).\n")
    md.append(table(["Date", "AR", "AR in sd", "Sign", "FinBERT", "Type", "Semis same dir.", "Equip. same dir.", "Top headline"],
                    [[r["date"].strftime("%Y-%m-%d"), pct(r["ar"], 1), num(r["ar_in_sd"], 1), "+" if r["sign"] > 0 else "−",
                      num(r["finbert"]), r["news_type"], f"{r['semis_same_direction']}/{r['semis_total']}",
                      f"{r['semi_equipment_same_direction']}/{r['semi_equipment_total']}", r["top_headline"][:110]]
                     for r in shock_rows]))

    # ------------------------------------------------------------------ B. event window
    w = ar.loc[WINDOW[0]:WINDOW[1]]
    md.append("## B. The event window, 2023-05-22 to 2023-05-31\n")
    md.append("Nvidia reported Q1 FY2024 results after the close on 2023-05-24, so the price reaction is on 05-25.\n")
    daily = [{"date": d, "return": float(np.exp(ret.at[d, "NVDA"]) - 1), "ar": float(ar.at[d, "NVDA"]),
              "market_mean": float(ret.loc[d].mean())} for d in w.index]
    js["window_nvda_daily"] = daily
    md.append(table(["Date", "NVDA return", "NVDA AR", f"Mean return of our {n_priced} priced stocks (log)"],
                    [[x["date"].strftime("%Y-%m-%d"), pct(x["return"], 2), pct(x["ar"], 2), pct(x["market_mean"], 2)]
                     for x in daily]))
    hw = h_nv[(pd.to_datetime(h_nv["date"]) >= WINDOW[0]) & (pd.to_datetime(h_nv["date"]) <= WINDOW[1])]
    hw = hw.sort_values(["date", "published"])
    js["window_nvda_headlines"] = hw[["date", "published", "title", "score", "label", "names_company"]].to_dict(orient="records")
    md.append(f"### All NVDA-tagged headlines in the window ({len(hw)})\n")
    md.append(table(["Trading day", "FinBERT", "Label", "Headline"],
                    [[pd.Timestamp(x.date).strftime("%Y-%m-%d"), num(x.score), x.label, x.title] for x in hw.itertuples()]))

    cum = ar.loc[MOVERS[0]:MOVERS[1]].sum()
    top = cum.drop("NVDA").sort_values(ascending=False).head(25)
    js["top25_movers_0524_0526"] = [{"ticker": t, "sector": sector.get(t), "sub_industry": sub.get(t), "car": float(v)}
                                     for t, v in top.items()]
    md.append(f"### Top 25 movers, cumulative AR {MOVERS[0]} to {MOVERS[1]} (NVDA itself: {pct(cum['NVDA'], 1)})\n")
    md.append(table(["#", "Ticker", "Sector", "Sub-industry", "CAR"],
                    [[i + 1, t, sector.get(t), sub.get(t), pct(v, 1)] for i, (t, v) in enumerate(top.items())]))

    hd = pd.to_datetime(heads["date"])
    rip = heads[hd.isin(pd.to_datetime(REACT_DAYS)) & (heads["ticker"] != "NVDA")
                & heads["title"].str.contains(r"nvidia", case=False, regex=True)]
    rip = rip.drop_duplicates(["ticker", "title"]).sort_values(["date", "ticker"])
    js["ripple_headlines_0525_0526"] = rip[["date", "ticker", "title", "score", "label"]].to_dict(orient="records")
    md.append(f"### Headlines on 05-25/05-26 that mention Nvidia but are tagged to another ticker ({len(rip)}, "
              f"{rip['ticker'].nunique()} tickers)\n")
    md.append(table(["Trading day", "Tagged to", "FinBERT", "Headline"],
                    [[pd.Timestamp(x.date).strftime("%Y-%m-%d"), x.ticker, num(x.score), x.title] for x in rip.itertuples()]))

    # ------------------------------------------------------------------ C. watch list
    corr = ar.loc[:config.TRAIN_END].corr(min_periods=100)["NVDA"]
    r25, r26 = ar.loc[REACT_DAYS[0]], ar.loc[REACT_DAYS[1]]
    cum2 = r25 + r26
    rank2 = cum2.rank(ascending=False, method="min")
    rank3 = cum.rank(ascending=False, method="min")
    ev_dates, ev_signs = nv_ev["date"].values, nv_ev["sign"].values

    def edge(m, t):
        p = pairs[m]
        row = p[(p["source"] == "NVDA") & (p["target"] == t)]
        if row.empty:
            return {"tested": False}
        r = row.iloc[0]
        return {"tested": True, "effect": float(r["effect"]), "z": float(r["z"]), "q": float(r["q"]),
                "significant": bool(r["significant"]), "n_events": int(r["n_events"])}

    def edge_txt(e):
        if not e["tested"]:
            return "not tested"
        s = f"{pct(e['effect'])}, z={e['z']:.1f}, q={e['q']:.3f}"
        return ("**edge** " if e["significant"] else "none (") + s + ("" if e["significant"] else ")")

    def relations_with(t):
        r = rel[((rel["source"] == "NVDA") & (rel["target"] == t)) | ((rel["source"] == t) & (rel["target"] == "NVDA"))]
        out = []
        for (s, tg, rt), g in r.groupby(["source", "target", "relation"]):
            direction = (f"{s} supplies {tg}" if rt == "supplier_of" else rt)
            out.append({"relation": rt, "direction": direction, "n_sentences": int(g["key"].nunique()),
                        "n_conf_ge_0_7": int((g["confidence"] >= config.RELATION_MIN_CONF).sum()),
                        "example": g.sort_values("confidence", ascending=False)["sentence"].iloc[0]})
        return out

    watch = []
    for t in WATCH:
        if t not in ar.columns:
            watch.append({"ticker": t, "in_data": False})
            continue
        if ar[t].isna().all():      # in the company list, but its price file ends before 2021
            watch.append({"ticker": t, "in_data": True, "has_prices": False, "sector": sector.get(t),
                          "sub_industry": sub.get(t), "relations_with_nvda": relations_with(t),
                          "comention_urls_with_nvda": int(comention.get(t, 0)),
                          "edge_nvda_to_x": {m: edge(m, t) for m in config.EVENT_MODES}})
            continue
        f0 = [np.sign(ar.at[pd.Timestamp(d), t]) == s for d, s in zip(ev_dates, ev_signs)]
        f1 = [np.sign(car2.at[pd.Timestamp(d), t]) == s for d, s in zip(ev_dates, ev_signs)
              if np.isfinite(car2.at[pd.Timestamp(d), t])]
        watch.append({
            "ticker": t, "in_data": True, "has_prices": True, "sector": sector.get(t), "sub_industry": sub.get(t),
            "ar_0525": float(r25[t]), "ar_0526": float(r26[t]), "car_0525_0526": float(cum2[t]),
            "rank_0525_0526": int(rank2[t]), "car_0524_0526": float(cum[t]), "rank_0524_0526": int(rank3[t]),
            "n_companies": int(cum2.notna().sum()), "corr_with_nvda_2021_22": float(corr.get(t, np.nan)),
            "edge_nvda_to_x": {m: edge(m, t) for m in config.EVENT_MODES},
            "relations_with_nvda": relations_with(t), "comention_urls_with_nvda": int(comention.get(t, 0)),
            "follow_rate_day0": float(np.mean(f0)), "follow_rate_day01": float(np.mean(f1)) if f1 else None,
            "n_nvda_shock_events": len(f0)})
    js["watch_list"] = watch
    md.append("## C. Watch list\n")
    md.append(f"Rank is among all {next(w_ for w_ in watch if w_.get('has_prices'))['n_companies']} companies with "
              "prices (1 = biggest gain; NVDA itself included). "
              f"Follow rate: share of the {len(nv_ev)} NVDA shock events (both signs) where the company's AR had "
              "the same sign on day 0 / over day 0+1 (a coin flip gives about 50%). Edges are NVDA → X from the "
              "2021–2022 reaction network; 'none (…)' shows the tested pair's numbers when it did not pass FDR.\n")
    md.append(table(["Ticker", "Sub-industry", "AR 05-25", "AR 05-26", "Cum. 25–26", "Rank", "Corr. w/ NVDA",
                     "Follow d0", "Follow d0+1", "Co-mention URLs"],
                    [[w_["ticker"], w_["sub_industry"], pct(w_["ar_0525"], 1), pct(w_["ar_0526"], 1),
                      pct(w_["car_0525_0526"], 1), w_["rank_0525_0526"], num(w_["corr_with_nvda_2021_22"]),
                      f"{w_['follow_rate_day0']:.0%}", f"{w_['follow_rate_day01']:.0%}", w_["comention_urls_with_nvda"]]
                     for w_ in watch if w_.get("has_prices")]))
    nop = [w_["ticker"] for w_ in watch if w_["in_data"] and not w_.get("has_prices")]
    if nop:
        md.append(f"**No 2021–2023 prices** (in our company list, but the FNSPID price file ends 2020-07-02): "
                  f"{', '.join(nop)}. They have no returns, ranks, correlations, follow rates or reaction edges; "
                  "their relations and co-mentions are listed below.\n")
    md.append("### Reaction-network edge NVDA → X\n")
    md.append(table(["Ticker", "Shock mode", "Sentiment mode"],
                    [[w_["ticker"], edge_txt(w_["edge_nvda_to_x"]["shock"]), edge_txt(w_["edge_nvda_to_x"]["sentiment"])]
                     for w_ in watch if w_.get("has_prices")]))
    md.append("### Labelled relations with NVDA (relations_new_updated.csv, all confidences)\n")
    rows = []
    for w_ in watch:
        for r in w_.get("relations_with_nvda", []):
            rows.append([w_["ticker"], r["relation"], r["direction"], r["n_sentences"], r["n_conf_ge_0_7"], r["example"][:160]])
        if w_.get("in_data") and not w_["relations_with_nvda"]:
            rows.append([w_["ticker"], "—", "no sentence pairs it with NVDA", 0, 0, ""])
    md.append(table(["Ticker", "Relation", "Direction", "Sentences", "…conf ≥ 0.7", "Example"], rows))

    # ------------------------------------------------------------------ D. ego network
    ego = {}
    def add(t, kind, **kw):
        ego.setdefault(t, {"ticker": t, "sector": sector.get(t), "sub_industry": sub.get(t), "edges": []})
        ego[t]["edges"].append({"type": kind, **kw})
    for m in config.EVENT_MODES:
        e = edges[m]
        for r in e[(e["source"] == "NVDA") | (e["target"] == "NVDA")].itertuples():
            other = r.target if r.source == "NVDA" else r.source
            add(other, f"reaction_{m}", direction=f"{r.source}→{r.target}", effect=float(r.effect), z=float(r.z), q=float(r.q))
    nvr = rel[(rel["relation"] != "none") & ((rel["source"] == "NVDA") | (rel["target"] == "NVDA"))]
    for (s, tg, rt), g in nvr.groupby(["source", "target", "relation"]):
        other = tg if s == "NVDA" else s
        add(other, f"relation_{rt}", direction=(f"{s} supplies {tg}" if rt == "supplier_of" else "undirected"),
            n_sentences=int(g["key"].nunique()), max_confidence=float(g["confidence"].max()))
    for t, n in comention.items():
        if n >= config.MIN_COMENTION_URLS:
            add(t, "comention", n_urls=int(n))
    ego_list = sorted(ego.values(), key=lambda x: (-len({e["type"] for e in x["edges"]}), x["ticker"]))
    js["ego_network"] = {"center": "NVDA", "nodes": ego_list}
    md.append(f"## D. NVDA ego network ({len(ego_list)} companies)\n")
    md.append(f"Sources: significant reaction edges in either mode (either direction), typed relations from the "
              f"labelled file (any confidence), and co-mention (≥ {config.MIN_COMENTION_URLS} shared articles). "
              "Sorted by how many kinds of link a company has. Full edge list in nvidia_case.json → ego_network.\n")

    def ego_cell(x, kind):
        es = [e for e in x["edges"] if e["type"] == kind]
        if not es:
            return ""
        e = es[0]
        if kind.startswith("reaction"):
            return "; ".join(f"{e['direction']} {pct(e['effect'], 1)} (z {e['z']:.1f})" for e in es)
        if kind == "comention":
            return str(e["n_urls"])
        return "; ".join(f"{e['direction']} ({e['n_sentences']})" for e in es)
    rel_kinds = sorted({e["type"] for x in ego_list for e in x["edges"] if e["type"].startswith("relation_")})
    md.append(table(["Ticker", "Sub-industry", "Reaction (shock)", "Reaction (sentiment)"] +
                    [k.replace("relation_", "") for k in rel_kinds] + ["Co-mention URLs"],
                    [[x["ticker"], x["sub_industry"], ego_cell(x, "reaction_shock"), ego_cell(x, "reaction_sentiment")] +
                     [ego_cell(x, k) for k in rel_kinds] + [ego_cell(x, "comention")] for x in ego_list]))

    # ------------------------------------------------------------------ E. Omicron
    md.append("## E. Omicron check (2021-11-26 and 2021-11-29)\n")
    md.append("The Omicron news broke on Friday 2021-11-26 (a half trading day after Thanksgiving). Because AR subtracts "
              f"the mean of our own {n_priced} priced stocks, a market-wide fall is removed from AR, so raw returns are shown too.\n")
    om = {}
    for d in OMICRON_DAYS:
        dt = pd.Timestamp(d)
        rk = ar.loc[dt].rank(ascending=False, method="min")
        rows = [{"ticker": t, "sub_industry": sub.get(t), "return": float(np.exp(ret.at[dt, t]) - 1),
                 "ar": float(ar.at[dt, t]), "rank": None if pd.isna(rk[t]) else int(rk[t])}
                for t in OMICRON]
        s = ar.loc[dt].dropna().sort_values()
        om[d] = {"market_mean_return": float(np.exp(ret.loc[dt].mean()) - 1), "watch": rows,
                 "top10_gainers": [{"ticker": t, "sub_industry": sub.get(t), "ar": float(v)} for t, v in s[::-1].head(10).items()],
                 "top10_losers": [{"ticker": t, "sub_industry": sub.get(t), "ar": float(v)} for t, v in s.head(10).items()]}
        md.append(f"### {d} (mean return of our {n_priced} priced stocks: {pct(om[d]['market_mean_return'], 2)})\n")
        md.append(table(["Ticker", "Sub-industry", "Return", "AR", "AR rank"],
                        [[x["ticker"], x["sub_industry"], pct(x["return"], 1), pct(x["ar"], 1),
                          "no prices" if x["rank"] is None else f"{x['rank']} of {int(rk.notna().sum())}"] for x in rows]))
        md.append(table(["#", "Top gainers (AR)", "", "Top losers (AR)", ""],
                        [[i + 1, f"{g['ticker']} ({g['sub_industry']})", pct(g["ar"], 1),
                          f"{l['ticker']} ({l['sub_industry']})", pct(l["ar"], 1)]
                         for i, (g, l) in enumerate(zip(om[d]["top10_gainers"], om[d]["top10_losers"]))]))
    hn = heads[heads["ticker"].isin(OMICRON) & pd.to_datetime(heads["date"]).isin(pd.to_datetime(OMICRON_DAYS))]
    counts = {d: {t: int(((pd.to_datetime(hn["date"]) == pd.Timestamp(d)) & (hn["ticker"] == t)).sum()) for t in OMICRON}
              for d in OMICRON_DAYS}
    om["headline_counts"] = counts
    om["headlines"] = hn[["date", "ticker", "title", "score"]].to_dict(orient="records")
    md.append("### FNSPID headlines for these tickers on those days\n")
    md.append(table(["Ticker"] + OMICRON_DAYS, [[t] + [counts[d][t] for d in OMICRON_DAYS] for t in OMICRON]))
    if len(hn):
        md.append(table(["Trading day", "Ticker", "FinBERT", "Headline"],
                        [[pd.Timestamp(x.date).strftime("%Y-%m-%d"), x.ticker, num(x.score), x.title] for x in hn.itertuples()]))
    links = []
    for m in config.EVENT_MODES:
        e = edges[m]
        for r in e[e["source"].isin(OMICRON) & e["target"].isin(OMICRON)].itertuples():
            links.append({"type": f"reaction_{m}", "a": r.source, "b": r.target, "detail": f"{pct(r.effect, 2)}, z {r.z:.1f}"})
    ro = rel[(rel["relation"] != "none") & rel["source"].isin(OMICRON) & rel["target"].isin(OMICRON)]
    for (s, tg, rt), g in ro.groupby(["source", "target", "relation"]):
        links.append({"type": f"relation_{rt}", "a": s, "b": tg, "detail": f"{g['key'].nunique()} sentences"})
    com_all = news[news["ticker"].isin(OMICRON)].groupby("url")["ticker"].agg(lambda x: sorted(set(x)))
    cc = {}
    for ts in com_all:
        for i in range(len(ts)):
            for j in range(i + 1, len(ts)):
                cc[(ts[i], ts[j])] = cc.get((ts[i], ts[j]), 0) + 1
    for (a, b), n in sorted(cc.items()):
        if n >= config.MIN_COMENTION_URLS:
            links.append({"type": "comention", "a": a, "b": b, "detail": f"{n} shared articles"})
    om["links_among_watch"] = links
    pairs_linked = {tuple(sorted((x["a"], x["b"]))) for x in links}
    typed_pairs = {tuple(sorted((x["a"], x["b"]))) for x in links if x["type"] != "comention"}
    react_pairs = {tuple(sorted((x["a"], x["b"]))) for x in links if x["type"].startswith("reaction")}
    rel_pairs = {tuple(sorted((x["a"], x["b"]))) for x in links if x["type"].startswith("relation")}
    priced = [t for t in OMICRON if ar[t].notna().any()]
    om["verdict"] = {"pairs_possible": 15, "pairs_with_any_link": len(pairs_linked),
                     "pairs_with_reaction_edge": len(react_pairs), "pairs_with_labelled_relation": len(rel_pairs),
                     "tickers_with_prices": priced}
    js["omicron"] = om
    md.append("### Links among UAL, DAL, LUV, BA, GE, RTX\n")
    md.append(table(["Type", "Pair", "Detail"], [[x["type"], f"{x['a']} – {x['b']}", x["detail"]] for x in links])
              if links else "No links of any kind.\n")
    md.append(f"**Enough for a network?** {len(pairs_linked)} of 15 possible pairs have some link: "
              f"{len(rel_pairs)} a labelled relation, {len(react_pairs)} a reaction edge (either mode). "
              f"Only {len(priced)} of the 6 have 2021–2023 prices ({', '.join(priced)}), so a price-reaction network "
              "cannot include the others. A text network (relations + co-mention) can be drawn; a reaction network "
              f"for this group {'cannot' if not react_pairs else 'only partly'}.\n")

    # ------------------------------------------------------------------ F. notes (computed)
    no_price_all = [t for t in ar.columns if ar[t].isna().all()]
    first_nv = pd.to_datetime(h_nv["date"]).min()
    ev0525 = nv_ev[nv_ev["date"] == pd.Timestamp("2023-05-25")]
    top10 = list(top.index[:10])
    typed_top = [t for t in top10 if not rel[(rel["relation"] != "none") & (((rel["source"] == "NVDA") & (rel["target"] == t))
                                                                          | ((rel["source"] == t) & (rel["target"] == "NVDA")))].empty]
    edge_top = [t for t in top10 if edge("shock", t).get("significant")]
    notes = [
        f"{len(no_price_all)} of the 183 companies have no 2021–2023 prices (their FNSPID price file ends 2020-07-02), "
        f"including SNPS, SMCI, UAL, RTX, CSCO, BAC, HON, FRC and SBNY. Step 1's check only tests that a file exists, "
        "so this was never flagged; every analysis runs on " f"{n_priced} companies.",
        f"NVDA has no headlines before {first_nv:%Y-%m-%d} in FNSPID (zero from January to July 2021).",
        (f"The 2023-05-25 earnings jump (AR {pct(float(ev0525['ar'].iloc[0]), 1)}) is tagged news type "
         f"'{ev0525['news_type'].iloc[0]}' and its top headline is an analyst note, not the results: the news-type "
         "tagger is unreliable." if len(ev0525) else "No NVDA shock event on 2023-05-25."),
        f"Of the top 10 movers on 05-24..05-26, {len(edge_top)} have a shock-mode reaction edge from NVDA "
        f"({', '.join(edge_top) or 'none'}) and {len(typed_top)} a labelled relation with NVDA "
        f"({', '.join(typed_top) or 'none'}). MRVL, the biggest mover, has a reaction edge but no labelled relation.",
        f"The 'ripple' headlines are mostly the same market-wrap articles tagged to several tickers: "
        f"{len(rip)} rows but {rip['title'].nunique()} distinct titles.",
        "Sentiment mode finds no NVDA → X edges at all for the watch list; every edge here is from shock mode.",
        f"Omicron: no reaction edges among the six; UAL and RTX have no prices; only GE has headlines on those days "
        f"({sum(counts[d]['GE'] for d in OMICRON_DAYS)}).",
    ]
    js["notes"] = notes
    md.append("## F. Missing or surprising\n")
    md.extend(f"- {n}" for n in notes)
    md.append("")

    # ------------------------------------------------------------------ save
    js["definitions"] = {k.strip(): v.strip() for k, v in
                         (l.split("=", 1) for l in __doc__.split("Definitions:")[1].strip().splitlines() if "=" in l)}
    (R / "nvidia_case.json").write_text(json.dumps(clean(js), indent=1, ensure_ascii=False), encoding="utf-8")
    (R / "nvidia_case.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {R / 'nvidia_case.md'} and nvidia_case.json")


if __name__ == "__main__":
    main()
