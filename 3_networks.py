"""Step 3: build the reaction network (from prices) and the text networks (from news).

Reaction network, learned on 2021-2022 only:
    effect(X -> Y) = average over X's news events of  sign(event) * (AR_Y day 0 + AR_Y day 1),
    skipping days when Y has its own news event (on day 0 or day 1).
    Null model: put X's events on random non-event days, N_NULL times -> z-score, p-value.
    Keep edges with Benjamini-Hochberg q < FDR_Q.

Reads : data/ar.parquet, data/events_<mode>.parquet, data/news.parquet, data/relations.csv
Writes: results/reaction_edges_<mode>.csv, results/relation_edges.csv, results/comention_edges.csv,
        data/reaction_pairs_<mode>.parquet (every tested pair), results/network_report_<mode>.json
        (one set per event mode in config.MODES: shock and sentiment)
"""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

import config
from common import check, finish, load_companies, save_json, say, start


# --------------------------------------------------------------------------
# Matrices
# --------------------------------------------------------------------------
def event_matrix(events, ar):
    """Days x companies table: +1 / -1 on news-event days, 0 otherwise."""
    E = pd.DataFrame(0.0, index=ar.index, columns=ar.columns)
    ev = events[events["ticker"].isin(ar.columns) & events["date"].isin(ar.index)]
    for t, d, s in zip(ev["ticker"], ev["date"], ev["sign"]):
        E.at[d, t] = s
    return E


def period_inputs(ar, E, first, last):
    """Inputs for one period: event signs S, masked responses C, mask M (all days x companies).

    C[t, Y] = AR_Y(t) + AR_Y(t+1), set to 0 (and M = 0) when Y has its own event on t or t+1.
    """
    days = ar.index[(ar.index >= first) & (ar.index <= last)]
    car = (ar + ar.shift(-1)).loc[days]
    own = ((E != 0) | (E.shift(-1) != 0)).loc[days]
    M = (~own) & car.notna()
    C = car.where(M, 0.0)
    return E.loc[days].values, C.values, M.values.astype(float), days


def pair_effects(S, C, M):
    """Effect and number of usable events for every (source, target) pair at once.

    effect[x, y] = sum_t S[t,x] * C[t,y] / sum_t |S[t,x]| * M[t,y]
    """
    num = S.T @ C
    den = np.abs(S).T @ M
    with np.errstate(invalid="ignore", divide="ignore"):
        eff = num / den
    return eff, den


def null_effects(S, C, M, n_rep, rng):
    """Mean and sd of the effect when each source's events are moved to random non-event days."""
    T, N = S.shape
    total, total_sq, count = np.zeros((N, N)), np.zeros((N, N)), np.zeros((N, N))
    sources = []
    for x in range(N):
        ev = np.flatnonzero(S[:, x])
        if len(ev):
            sources.append((x, S[ev, x], np.flatnonzero(S[:, x] == 0)))
    for _ in range(n_rep):
        S_null = np.zeros((T, N))
        for x, signs, pool in sources:
            days = rng.choice(pool, size=min(len(signs), len(pool)), replace=False)
            S_null[days, x] = rng.permutation(signs)[:len(days)]
        eff, _ = pair_effects(S_null, C, M)
        ok = np.isfinite(eff)
        total[ok] += eff[ok]
        total_sq[ok] += eff[ok] ** 2
        count += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
        sd = np.sqrt(np.maximum(total_sq / count - mean ** 2, 0))
    return mean, sd


def build_reaction_network(S, C, M, tickers, rng):
    """Every tested pair with effect, z, p, q and a `significant` flag."""
    eff, n = pair_effects(S, C, M)
    mean, sd = null_effects(S, C, M, config.N_NULL, rng)
    N = len(tickers)
    src, tgt = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    df = pd.DataFrame({"source": np.array(tickers)[src.ravel()], "target": np.array(tickers)[tgt.ravel()],
                       "effect": eff.ravel(), "null_mean": mean.ravel(), "null_sd": sd.ravel(),
                       "n_events": n.ravel()})
    df = df[(df["source"] != df["target"]) & (df["n_events"] >= config.MIN_EVENTS)
            & (df["null_sd"] > 0) & np.isfinite(df["effect"])].copy()
    df["z"] = (df["effect"] - df["null_mean"]) / df["null_sd"]
    df["p"] = 2 * norm.sf(df["z"].abs())
    df["q"] = multipletests(df["p"], method="fdr_bh")[1] if len(df) else []
    df["significant"] = df["q"] < config.FDR_Q
    return df.reset_index(drop=True)


def placebo_signs(S, rng):
    """Fake events: each source's real event days shifted by a random 3-9 months (wrapping)."""
    lo, hi = config.PLACEBO_SHIFT_DAYS
    fake = np.zeros_like(S)
    for x in range(S.shape[1]):
        fake[:, x] = np.roll(S[:, x], rng.integers(lo, hi))
    return fake


# --------------------------------------------------------------------------
# Text networks
# --------------------------------------------------------------------------
def relation_network(rels, min_conf=config.RELATION_MIN_CONF):
    """Typed relation edges. customer_of(A, B) is stored as supplier_of(B, A)."""
    r = rels[(rels["relation"] != "none") & (rels["confidence"] >= min_conf)].copy()
    flip = r["relation"] == "customer_of"
    r.loc[flip, ["source", "target"]] = r.loc[flip, ["target", "source"]].values
    r.loc[flip, "relation"] = "supplier_of"
    if r.empty:
        return pd.DataFrame(columns=["source", "target", "relation", "n_mentions", "mean_confidence"])
    return (r.groupby(["source", "target", "relation"])
             .agg(n_mentions=("key", "nunique"), mean_confidence=("confidence", "mean"))
             .reset_index())


def comention_network(news):
    """Pairs of companies tagged on the same article URL, at least MIN_COMENTION_URLS times."""
    counts = {}
    for tickers in news.groupby("url")["ticker"].agg(lambda s: sorted(set(s))):
        for a, b in itertools.combinations(tickers, 2):
            counts[(a, b)] = counts.get((a, b), 0) + 1
    df = pd.DataFrame([(a, b, n) for (a, b), n in counts.items()], columns=["a", "b", "n_urls"])
    return df[df["n_urls"] >= config.MIN_COMENTION_URLS].sort_values("n_urls", ascending=False)


# --------------------------------------------------------------------------
def build_mode(mode, ar, sector, diag):
    """Reaction network + placebo + diagnostics for one event definition. Returns its report."""
    rng = np.random.default_rng(config.SEED)     # own seed per mode: same result whichever modes run
    events = pd.read_parquet(config.DATA_DIR / f"events_{mode}.parquet")
    tickers = list(ar.columns)
    E = event_matrix(events, ar)
    S, C, M, days = period_inputs(ar, E, config.START, config.TRAIN_END)
    print(f"\n  [{mode}] training period: {days[0].date()} to {days[-1].date()}, {len(days)} days, "
          f"{int(np.abs(S).sum())} events, {len(tickers)} companies")

    pairs = build_reaction_network(S, C, M, tickers, rng)
    pairs["source_sector"] = pairs["source"].map(sector)
    pairs["target_sector"] = pairs["target"].map(sector)
    pairs["same_sector"] = pairs["source_sector"] == pairs["target_sector"]
    pairs.to_parquet(config.DATA_DIR / f"reaction_pairs_{mode}.parquet")
    edges = pairs[pairs["significant"]].sort_values("z", key=abs, ascending=False)
    edges.drop(columns=["significant"]).to_csv(config.RESULTS_DIR / f"reaction_edges_{mode}.csv", index=False)

    print(f"  [{mode}] placebo run with shifted (fake) event days ...")
    fake = build_reaction_network(placebo_signs(S, rng), C, M, tickers, rng)
    n_fake = int(fake["significant"].sum())
    fake.to_parquet(config.DATA_DIR / f"placebo_pairs_{mode}.parquet")

    # own reaction: does the company itself move in the direction of its event?
    car_all = (ar + ar.shift(-1)).loc[days].values
    own_signed = np.nanmean(np.where(S != 0, S * car_all, np.nan))
    rand_signed = np.nanmean(np.where(S == 0, car_all, np.nan))

    # ---------------------------------------------------------------- diagnostics
    n_tested, n_raw = len(pairs), int((pairs["p"] < 0.05).sum())
    n_edges = len(edges)
    say(diag, f"[{mode}] pairs tested: {n_tested:,}; p<0.05 before FDR: {n_raw:,}; "
              f"after FDR (q<{config.FDR_Q}): {n_edges:,}")
    n_pos = int((edges["effect"] > 0).sum())
    say(diag, f"[{mode}] edge signs: {n_pos} positive (move with), {n_edges - n_pos} negative (move against)")
    for r in edges.head(10).itertuples():
        say(diag, f"  {r.source:>5} -> {r.target:<5} effect {r.effect*100:+.2f}%  z {r.z:+.1f}  n {int(r.n_events)}")
    say(diag, f"[{mode}] own reaction on event days: mean sign*CAR {own_signed*100:+.2f}% "
              f"vs {rand_signed*100:+.2f}% on other days")
    check(diag, f"[{mode}] companies move with their own news", "PASS" if own_signed > 0 else "WARN",
          f"{own_signed*100:+.2f}%")

    fake_raw = int((fake["p"] < 0.05).sum())
    say(diag, f"[{mode}] placebo pairs with p<0.05 before FDR: {fake_raw:,} of {len(fake):,} "
              f"({fake_raw / max(len(fake), 1):.1%}); real: {n_raw:,} of {n_tested:,} "
              f"({n_raw / max(n_tested, 1):.1%}); 5% expected by chance")
    limit = 0.10 * max(n_edges, 1)
    check(diag, f"[{mode}] placebo (fake event days) edges", "PASS" if n_fake <= limit else "FAIL",
          f"{n_fake} fake vs {n_edges} real edges",
          "method finds noise" if n_fake > limit else "fake days give (almost) no edges")

    known = []
    for a, b in config.KNOWN_PAIRS:
        row = pairs[(pairs["source"] == a) & (pairs["target"] == b)]
        if row.empty:
            known.append({"source": a, "target": b, "tested": False})
            continue
        r = row.iloc[0]
        say(diag, f"  [{mode}] known pair {a}->{b}: effect {r.effect*100:+.2f}%, z {r.z:+.1f}, p {r.p:.3g}, q {r.q:.3g}")
        known.append({"source": a, "target": b, "tested": True, "effect": r.effect, "z": r.z,
                      "p": r.p, "q": r.q, "significant": bool(r.significant)})
    tested = [k for k in known if k["tested"]]
    say(diag, f"  [{mode}] known pairs not testable (missing company or too few events): "
              + ", ".join(f"{k['source']}->{k['target']}" for k in known if not k["tested"]))
    good = [k for k in tested if k["effect"] > 0 and k["p"] < 0.05]
    check(diag, f"[{mode}] known pairs positive with p<0.05",
          "PASS" if tested and len(good) * 2 >= len(tested) else "WARN", f"{len(good)} of {len(tested)} tested")

    same_share = float(edges["same_sector"].mean()) if n_edges else float("nan")
    base_share = float(pairs["same_sector"].mean())
    check(diag, f"[{mode}] same-sector share of edges above random", "PASS" if same_share > base_share else "WARN",
          f"{same_share:.0%} of edges vs {base_share:.0%} of all tested pairs")

    report = {"mode": mode, "n_companies": len(tickers), "train_days": len(days),
              "train_events": int(np.abs(S).sum()), "n_pairs_tested": n_tested, "n_p05_raw": n_raw,
              "n_edges": n_edges, "n_positive_edges": n_pos, "n_negative_edges": n_edges - n_pos,
              "placebo_edges": n_fake, "placebo_pairs_tested": len(fake), "placebo_p05_raw": fake_raw,
              "own_signed_car": own_signed, "random_day_car": rand_signed,
              "known_pairs": known, "same_sector_share_edges": same_share, "same_sector_share_pairs": base_share}
    return report


def main():
    """Run step 3 for every event mode."""
    diag = start("3_networks")
    companies = load_companies()
    sector = dict(zip(companies["ticker"], companies["sector"]))
    ar = pd.read_parquet(config.DATA_DIR / "ar.parquet")

    # text networks (the same for every mode)
    rels = pd.read_csv(config.DATA_DIR / "relations.csv")
    rel_edges = relation_network(rels)
    rel_edges.to_csv(config.RESULTS_DIR / "relation_edges.csv", index=False)
    rel_all = relation_network(rels, min_conf=0.0)                  # robustness: every confidence
    rel_all.to_csv(config.RESULTS_DIR / "relation_edges_all.csv", index=False)
    news = pd.read_parquet(config.DATA_DIR / "news.parquet")
    com_edges = comention_network(news)
    com_edges.to_csv(config.RESULTS_DIR / "comention_edges.csv", index=False)
    text_net = (config.Q2_MAIN_TEXT_NETWORK if config.Q2_MAIN_TEXT_NETWORK
                else "llm" if len(rel_edges) >= config.MIN_RELATIONS else "comention")

    print("\n  DIAGNOSTICS")
    say(diag, f"relation edges (confidence >= {config.RELATION_MIN_CONF}): {len(rel_edges)} "
              f"({', '.join(f'{k} {v}' for k, v in rel_edges['relation'].value_counts().items())}); "
              f"all confidences: {len(rel_all)}; co-mention edges: {len(com_edges)}; "
              f"main text network for the Q2 overlap test: {text_net}")
    for mode in config.MODES:
        report = build_mode(mode, ar, sector, diag)
        report.update({"n_relation_edges": len(rel_edges), "n_comention_edges": len(com_edges),
                       "text_network": text_net})
        save_json(report, config.RESULTS_DIR / f"network_report_{mode}.json")
    finish(diag)


if __name__ == "__main__":
    main()
