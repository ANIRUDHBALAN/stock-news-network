"""Export every finding to plain files for review.

Reads : results/results.json, results/checks.json
Writes: results/findings.md    (Markdown tables, one section per question, both event modes)
        results/findings.txt   (the same tables as plain fixed-width text)
        results/findings_summary.json  (the headline numbers per mode, compact)

Run:  python export_findings.py          (or --quick for the quick-test results)
Nothing is recomputed: this only reformats what the pipeline already wrote.
"""
import json
from datetime import date

import config
from common import load_json


# --------------------------------------------------------------------------- formatting
def pct(v, d=1):
    """0.1234 -> '12.3%'."""
    return "n/a" if v is None else f"{v * 100:.{d}f}%"


def pp(v, d=2):
    """0.00123 -> '+0.12%' (a return, signed)."""
    return "n/a" if v is None else f"{v * 100:+.{d}f}%"


def num(v, d=0):
    """1234.5 -> '1,234' / '1,234.5'."""
    if v is None:
        return "n/a"
    return f"{v:,.{d}f}" if isinstance(v, (int, float)) else str(v)


def ci(o, f=pct):
    """{'mean','lo','hi'} -> '62.2% [59.8%, 64.7%]'."""
    if not o or o.get("mean") is None:
        return "n/a"
    if o.get("lo") is None:
        return f(o["mean"])
    return f"{f(o['mean'])} [{f(o['lo'])}, {f(o['hi'])}]"


class Doc:
    """Collects headings, text and tables, then renders them as Markdown and as plain text."""

    def __init__(self):
        self.parts = []

    def h(self, level, text):
        self.parts.append(("h", level, text))

    def p(self, text):
        self.parts.append(("p", text))

    def table(self, headers, rows):
        self.parts.append(("t", headers, [[str(c) for c in r] for r in rows]))

    def markdown(self):
        out = []
        for part in self.parts:
            if part[0] == "h":
                out.append("#" * part[1] + " " + part[2] + "\n")
            elif part[0] == "p":
                out.append(part[1] + "\n")
            else:
                _, hd, rows = part
                out.append("| " + " | ".join(hd) + " |")
                out.append("|" + "|".join("---" for _ in hd) + "|")
                out += ["| " + " | ".join(c.replace("|", "/") for c in r) + " |" for r in rows]
                out.append("")
        return "\n".join(out)

    def text(self):
        out = []
        for part in self.parts:
            if part[0] == "h":
                out += ["", part[2].upper() if part[1] <= 2 else part[2], "=" * len(part[2]) if part[1] <= 2 else "-" * len(part[2])]
            elif part[0] == "p":
                out.append(part[1])
            else:
                _, hd, rows = part
                w = [max(len(str(x)) for x in col) for col in zip(hd, *rows)]
                line = lambda r: "  ".join(str(c).ljust(w[i]) for i, c in enumerate(r))
                out += [line(hd), "  ".join("-" * x for x in w)] + [line(r) for r in rows] + [""]
        return "\n".join(out)


# --------------------------------------------------------------------------- sections
def data_section(doc, r):
    d, nlp = r["data"], r["nlp"]
    doc.h(2, "1. Data and coverage")
    doc.table(["Item", "Value"], [
        ["Companies", d.get("companies_label", num(d["n_companies"]))],
        ["Companies without 2021-2023 prices", ", ".join(d.get("companies_without_prices", [])) or "none"],
        ["Headlines used (2021-2023)", num(d["n_news_rows"])],
        ["Headlines per year", ", ".join(f"{y}: {num(n)}" for y, n in d["news_per_year"].items())],
        ["Companies with >= 20 news days", num(d["companies_with_20_news_days"])],
        ["Companies with no headlines", f"{len(d['companies_without_news'])} ({', '.join(d['companies_without_news'])})"],
        ["Companies with < 20 headlines in 2021-2022", num(len(d.get("companies_thin_in_training", [])))],
        ["Companies missing price files", ", ".join(d["missing_price_files"]) or "none"],
        ["Timestamps that are date only", pct(d.get("share_date_only_timestamps"))],
        ["Sentences naming >= 2 companies", num(d["n_sentences_two_companies"])],
        ["Trading days", num(d["n_trading_days"])],
        ["Median daily abnormal-return sd", pct(d["median_ar_sd"], 2)],
        ["Sentiment method", nlp["sentiment_method"]],
        ["Headline sentiment classes", ", ".join(f"{k} {pct(v, 0)}" for k, v in nlp["class_shares"].items())],
        ["LLM relation extraction", f"{nlp['llm']['status']} ({nlp['llm']['calls']} calls, {nlp['n_candidates']} candidate sentences)"],
    ])


def events_section(doc, r):
    ev = r["nlp"]["events"]
    doc.h(2, "2. News events")
    doc.table(["", *[r["mode_labels"][m] for m in r["mode_order"]]], [
        ["Events", *[num(ev[m]["n_events"]) for m in r["mode_order"]]],
        ["Positive", *[num(ev[m]["n_pos_events"]) for m in r["mode_order"]]],
        ["Negative", *[num(ev[m]["n_neg_events"]) for m in r["mode_order"]]],
        ["Events per company (median)", *[num(ev[m]["events_per_company_median"]) for m in r["mode_order"]]],
        ["Companies with events", *[num(ev[m].get("n_companies_with_events")) for m in r["mode_order"]]],
    ])
    for m in r["mode_order"]:
        doc.p(f"Event types ({m}): " + ", ".join(f"{t} {n}" for t, n in ev[m]["event_types"].items()))
    a = ev.get("agreement", {})
    if a:
        doc.p(f"FinBERT sign matches the shock-day return on {pct(a['finbert_sign_matches_return'])} of "
              f"{num(a['shock_days_with_finbert_opinion'])} shock days with an opinion (coin flip 50%). "
              f"Events in both modes: {num(a['events_in_both_modes'])}.")
    v = r.get("validation", {})
    doc.p("Validation: " + (f"sentiment accuracy {pct(v['sentiment_accuracy'])} on {v['sentiment_n_labelled']} hand labels"
                            if "sentiment_accuracy" in v else
                            f"hand labels not filled in; FinBERT vs lexicon agreement {pct(v.get('model_vs_lexicon_agreement'))} "
                            f"(chance {pct(v.get('chance_agreement'))})"))


def network_section(doc, r):
    doc.h(2, "3. Q1 - Reaction network (learned on 2021-2022)")
    rows = []
    for key, lab, f in [("train_events", "Training events", num), ("n_pairs_tested", "Pairs tested", num),
                        ("n_p05_raw", "Pairs with p < 0.05 (real days)", num),
                        ("placebo_p05_raw", "Pairs with p < 0.05 (placebo days)", num),
                        ("n_edges", "Links after FDR (real)", num), ("placebo_edges", "Links after FDR (placebo)", num),
                        ("n_positive_edges", "Links moving with", num), ("n_negative_edges", "Links moving against", num),
                        ("same_sector_share_edges", "Same-sector share of links", pct),
                        ("same_sector_share_pairs", "Same-sector share of tested pairs", pct),
                        ("own_signed_car", "Own move in event direction (day 0+1)", pp)]:
        rows.append([lab, *[f(r["modes"][m]["network"].get(key)) for m in r["mode_order"]]])
    rows.insert(3, ["Share p < 0.05 real vs placebo", *[
        f"{pct(n['n_p05_raw'] / n['n_pairs_tested'])} vs {pct(n['placebo_p05_raw'] / n['placebo_pairs_tested'])}"
        for n in (r["modes"][m]["network"] for m in r["mode_order"])]])
    rows.append(["Companies with >= 1 link", *[num(r["modes"][m]["q1"]["n_nodes_with_edges"]) for m in r["mode_order"]]])
    doc.table(["", *[r["mode_labels"][m] for m in r["mode_order"]]], rows)
    for m in r["mode_order"]:
        q = r["modes"][m]["q1"]
        doc.h(3, f"Top influencers and followers ({m})")
        doc.table(["Rank", "Influencer", "out-links", "Follower", "in-links"],
                  [[i + 1, q["influencers"][i]["ticker"] if i < len(q["influencers"]) else "",
                    q["influencers"][i]["degree"] if i < len(q["influencers"]) else "",
                    q["followers"][i]["ticker"] if i < len(q["followers"]) else "",
                    q["followers"][i]["degree"] if i < len(q["followers"]) else ""] for i in range(8)])
        kp = [k for k in r["modes"][m]["network"]["known_pairs"] if k["tested"]]
        doc.p(f"Known pairs tested ({m}): " + ("; ".join(f"{k['source']}->{k['target']} {pp(k['effect'])} (p={k['p']:.3g})"
                                                          for k in kp) or "none"))


def text_section(doc, r):
    doc.h(2, "4. Q2 - Does the news text reveal the links?")
    rows = []
    for m in r["mode_order"]:
        q2 = r["modes"][m]["q2"]
        t = q2[q2["used"]]
        rows.append([r["mode_labels"][m], q2["used"], num(t.get("text_pairs")), num(t.get("overlap")),
                     num(t.get("null_mean"), 1), num(t.get("null_sd"), 1), num(t.get("z"), 2), num(t.get("p_empirical"), 4)])
    doc.table(["Mode", "Text network", "Text links", "Overlap", "Null mean", "Null sd", "z", "p (empirical)"], rows)
    doc.h(3, "Pooled reaction by pair type (excess 2-day move in the event direction, 95% CI over source companies)")
    groups = list(r["modes"][r["mode_order"][0]]["pooled"]["real"])
    doc.table(["Pair type", *[f"{r['mode_labels'][m]}" for m in r["mode_order"]],
               *[f"placebo ({m})" for m in r["mode_order"]], "pairs"],
              [[g, *[ci(r["modes"][m]["pooled"]["real"][g], pp) for m in r["mode_order"]],
                *[pp(r["modes"][m]["pooled"]["placebo"][g]["mean"]) for m in r["mode_order"]],
                num(r["modes"][r["mode_order"][0]]["pooled"]["real"][g].get("n_pairs"))] for g in groups])



def relations_section(doc, r):
    if not any("q2_relations" in r["modes"][m] for m in r["mode_order"]):
        return
    groups = ["supplier/customer", "customer news → supplier", "supplier news → customer",
              "competitor", "partner", "co-mentioned only", "unlinked"]
    for version, title in [("main", "main, confidence >= {c}"), ("all_confidence", "robustness, all confidences")]:
        for m in r["mode_order"]:
            R = r["modes"][m].get("q2_relations", {})
            if version not in R:
                continue
            doc.h(3, f"Q2 by relation type, {r['mode_labels'][m]} ({title.format(c=R['min_conf'])}); "
                     "links: " + ", ".join(f"{k} {n}" for k, n in R[version]["n_links"].items()))
            rows = []
            for st in ["same sub-industry", "different sector"]:
                for g in groups:
                    v, pl = R[version]["real"][f"{g} | {st}"], R[version]["placebo"][f"{g} | {st}"]
                    dd = R[version]["real"].get(f"{g} | {st} minus unlinked")
                    rows.append([st, g, num(v["n_pairs"]), num(v["n_sources"]), ci(v, pp), pp(pl.get("mean")),
                                 "reference" if dd is None else ci(dd, pp),
                                 f"yes (< {R['min_pairs']})" if v["too_small"] else ""])
            doc.table(["Stratum", "Pair type", "Pairs", "Sources", "Excess [95% CI]", "Placebo",
                       "Minus unlinked [95% CI]", "Too small"], rows)


def sector_section(doc, r):
    doc.h(2, "5. Q3 - Hidden or obvious links?")
    keys = [("cross_sector_share", "Cross-sector share of links", pct),
            ("cross_sector_share_all_pairs", "... of all tested pairs (random)", pct),
            ("cross_sector_share_positive", "... positive links", pct),
            ("cross_sector_share_negative", "... negative links", pct),
            ("n_communities", "Louvain communities", num), ("modularity", "Modularity", lambda v: num(v, 3)),
            ("nmi_sector", "NMI communities vs sectors", lambda v: num(v, 3)),
            ("nmi_sub_industry", "NMI communities vs sub-industries", lambda v: num(v, 3)),
            ("nmi_null_mean", "NMI, shuffled labels (mean)", lambda v: num(v, 3)),
            ("nmi_null_p95", "NMI, shuffled labels (95th pct)", lambda v: num(v, 3))]
    doc.table(["", *[r["mode_labels"][m] for m in r["mode_order"]]],
              [[lab, *[f(r["modes"][m]["q3"].get(k)) for m in r["mode_order"]]] for k, lab, f in keys])


def prediction_section(doc, r):
    doc.h(2, "6. Q4 - Prediction on 2023 (links learned on 2021-2022)")
    for m in r["mode_order"]:
        q4 = r["modes"][m]["q4"]
        doc.h(3, f"{r['mode_labels'][m]}: {num(q4['n_events_used'])} test events used (of {num(q4['n_test_events'])}); "
                 f"best baseline = {q4['best_baseline']}")
        doc.table(["Method", "Hit rate (day 0+1)", "Group hit rate", "Hit rate (day 1 only)", "Mean signed return",
                   "Events", "Companies/event"],
                  [[k, ci(v["hit_rate"]), ci(v["portfolio_hit_rate"]), ci(v["hit_rate_day1"]), ci(v["signed_return"], pp),
                    num(v["n_events"]), num(v["targets_per_event"], 1)] for k, v in q4["methods"].items()])
        doc.table(["Comparison (paired)", "Score", "Difference [95% CI]", "Verdict"],
                  [[f"{c['a']} - {c['b']}", c["score"], ci(c, lambda x: f"{x * 100:+.1f} pts"),
                    "a better" if c["a_better"] else "b better" if c.get("b_better") else "no clear difference"]
                   for c in q4["comparisons"]])


def cases_section(doc, r):
    doc.h(2, "7. Q5 - Case studies")
    for key in ("svb", "nvda"):
        c0 = r["modes"][r["primary_mode"]]["q5"][key]
        si = c0.get("sub_industry")
        doc.h(3, f"{c0['label']} ({c0['window'][0]} to {c0['window'][1]}), story sign {c0['sign_used']:+d}")
        if si:
            doc.table(["Sub-industry prediction (same in both modes)", "Value"], [
                ["Source used", si["source"]], ["Sub-industry", si["sub_industry"]], ["Members", num(si["n_members"])],
                ["Members' mean move, news direction", pp(si["mean_signed_car"])],
                ["Other companies' mean move", pp(si["mean_signed_car_others"])],
                ["Random group of same size, 95th pct", pp(si["null_p95"])],
                ["Permutation p", num(si["p_empirical"], 4)],
                ["Members in actual top 10", f"{si['members_in_actual_top10']} (random {num(si['expected_in_top10_random'], 1)})"]])
        rows = []
        for m in r["mode_order"]:
            c = r["modes"][m]["q5"][key]
            ev = "; ".join(f"{e['date']} ({'+' if e['sign'] > 0 else '-'})" for e in c.get("event_days", [])) or "none"
            if c.get("available"):
                rows.append([m, c["source"], ev, f"{c['overlap_top10']} (random {num(c['overlap_expected_random'], 1)})",
                             f"{num(c['spearman'], 3)} (null 95% {num(c['spearman_null_p95'], 3)})",
                             pp(c["mean_signed_car_predicted_top"]),
                             ", ".join(t["ticker"] for t in c["predicted_top"])])
            else:
                rows.append([m, f"{c.get('source')} (no network links)", ev, "n/a", "n/a", "n/a", "n/a"])
        doc.table(["Mode", "Network source", "Events in window", "Top-10 overlap", "Spearman", "Pred. top-10 move",
                   "Predicted top 10"], rows)
        any_c = next((r["modes"][m]["q5"][key] for m in r["mode_order"] if r["modes"][m]["q5"][key].get("available")), None)
        if any_c:
            doc.p("Actual top 10 (news direction): " + ", ".join(f"{t['ticker']} {pp(t['window_car'], 1)}" for t in any_c["actual_top"]))


def spread_section(doc, r):
    doc.h(2, "8. Spread by news type")
    for m in r["mode_order"]:
        sp = r["modes"][m]["spread"]
        doc.h(3, f"{r['mode_labels'][m]} (average day: {pct(sp['baseline_share_all_days'])} of companies move > 2 sd)")
        doc.table(["News type", "Share of other companies moving [95% CI]", "Own move, event direction", "Events"],
                  [[t, ci(v["spread"]), ci(v["own_signed_car"], pp), num(v["n_events"])]
                   for t, v in sorted(r["modes"][m]["spread"]["by_type"].items(), key=lambda kv: -kv[1]["spread"]["mean"])])


def checks_section(doc):
    checks = load_json(config.RESULTS_DIR / "checks.json", {})
    doc.h(2, "9. Pipeline checks")
    rows = [[step, c["status"], c["check"], str(c["value"])[:120]] for step, cs in checks.items() for c in cs]
    counts = {s: sum(1 for row in rows if row[1] == s) for s in ("PASS", "WARN", "FAIL")}
    doc.p(f"PASS {counts['PASS']} · WARN {counts['WARN']} · FAIL {counts['FAIL']}")
    doc.table(["Step", "Status", "Check", "Value"], rows)


def main():
    """Write findings.md, findings.txt and findings_summary.json."""
    r = load_json(config.RESULTS_DIR / "results.json")
    doc = Doc()
    doc.h(1, "News Ripples - all findings")
    doc.p(f"Exported {date.today().isoformat()} from results/results.json{' (QUICK MODE)' if config.QUICK else ''}. "
          f"Event modes: {', '.join(r['mode_order'])} (primary: {r['primary_mode']}). "
          f"Training 2021-01-01 to {r['config']['train_end']}, test 2023. "
          f"Null repetitions {r['config']['n_null']}, FDR q < {r['config']['fdr_q']}, min events per pair {r['config']['min_events']}.")
    data_section(doc, r)
    events_section(doc, r)
    network_section(doc, r)
    text_section(doc, r)
    relations_section(doc, r)
    sector_section(doc, r)
    prediction_section(doc, r)
    cases_section(doc, r)
    spread_section(doc, r)
    checks_section(doc)
    (config.RESULTS_DIR / "findings.md").write_text(doc.markdown(), encoding="utf-8")
    (config.RESULTS_DIR / "findings.txt").write_text(doc.text(), encoding="utf-8")
    with open(config.RESULTS_DIR / "findings_summary.json", "w", encoding="utf-8") as f:
        json.dump(r["headline"], f, indent=2)
    print(f"Wrote {config.RESULTS_DIR / 'findings.md'}, findings.txt and findings_summary.json")


if __name__ == "__main__":
    main()
