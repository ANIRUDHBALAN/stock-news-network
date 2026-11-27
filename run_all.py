"""Run the whole pipeline (steps 1 -> 6) or parts of it, then print a summary.

    python run_all.py                 full run, all six steps
    python run_all.py --quick         30 companies, fast test (separate output folders)
    python run_all.py --from 3        start at step 3 (earlier outputs must exist)
    python run_all.py --only 5        run just one step
    python run_all.py --validate      score the filled-in label files, then redo steps 4-6
    python run_all.py --summary       only print the summary of the last run
    python run_all.py --force         keep going (figures, site) even if a check FAILs
    python run_all.py --rebuild       re-stream the 23 GB news file in step 1
    python run_all.py --from 3 --mode sentiment
                                      redo one event definition only (default: shock AND sentiment)

Flags can be combined, e.g. `python run_all.py --quick --from 2`.
"""
import argparse
import subprocess
import sys
import time

STEPS = {1: "1_prepare_data.py", 2: "2_nlp.py", 3: "3_networks.py",
         4: "4_analysis.py", 5: "5_figures.py", 6: "6_build_site.py"}


def parse_args():
    """Command-line options."""
    p = argparse.ArgumentParser(description="Run the News Ripples pipeline.")
    p.add_argument("--quick", action="store_true", help="30 companies, fast test")
    p.add_argument("--from", dest="first", type=int, default=1, help="first step to run (1-6)")
    p.add_argument("--only", type=int, help="run only this step (1-6)")
    p.add_argument("--validate", action="store_true", help="score label files, then rerun steps 4-6")
    p.add_argument("--summary", action="store_true", help="only print the summary")
    p.add_argument("--force", action="store_true", help="continue past FAIL checks")
    p.add_argument("--rebuild", action="store_true", help="re-read the raw news file in step 1")
    p.add_argument("--mode", choices=["shock", "sentiment"],
                   help="steps 3-4 for one event definition only (default: both)")
    return p.parse_args()


def run_step(n, extra):
    """Run one numbered script as its own process. Returns True on success."""
    cmd = [sys.executable, STEPS[n]] + extra
    print(f"\n>>> {' '.join(cmd[1:])}", flush=True)
    t0 = time.time()
    ok = subprocess.run(cmd).returncode == 0
    print(f">>> step {n} {'done' if ok else 'FAILED'} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return ok


def fmt(v, as_pct=False):
    """Format a headline number (None -> 'n/a')."""
    if v is None:
        return "n/a"
    if as_pct:
        return f"{v:.1%}"
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def summary():
    """One screen: PASS/WARN/FAIL counts, every non-PASS check, the headline numbers."""
    import config
    from common import load_json
    checks = load_json(config.RESULTS_DIR / "checks.json", {})
    counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
    lines = []
    for step, cs in checks.items():
        for c in cs:
            counts[c["status"]] += 1
            if c["status"] != "PASS":
                lines.append(f"  [{c['status']}] {step}: {c['check']}: {c['value']} {c.get('note', '')}")
    print("\n" + "=" * 70)
    print(f"SUMMARY {'(QUICK MODE)' if config.QUICK else ''}  "
          f"PASS {counts['PASS']}  WARN {counts['WARN']}  FAIL {counts['FAIL']}")
    print("\n".join(lines) if lines else "  all checks passed")
    headlines = (load_json(config.RESULTS_DIR / "results.json", {}) or {}).get("headline", {})
    for mode, h in headlines.items():
        print(f"\nHEADLINE NUMBERS: {mode} events")
        print(f"  1. reaction links (2021-22): {h['reaction_edges']}  (placebo: {h['placebo_edges']})")
        print(f"  2. text/reaction overlap: {h['text_overlap']} vs null {fmt(h['text_overlap_null_mean'])}, "
              f"z = {fmt(h['text_overlap_z'])}")
        print(f"  3. cross-sector share of links: {fmt(h['cross_sector_share'], True)} vs "
              f"{fmt(h['cross_sector_share_all_pairs'], True)} at random")
        print(f"  4. 2023 hit rate: network {fmt(h['network_hit_rate'], True)}, whole sub-industry "
              f"{fmt(h['sub_industry_hit_rate'], True)}, best baseline {h['best_baseline']} "
              f"{fmt(h['best_baseline_hit_rate'], True)}  (network beats it: {h['network_beats_best']})")
        print(f"  5. case-study rank correlation: SVB {fmt(h['svb_spearman'])}, NVDA {fmt(h['nvda_spearman'])}")
    print(f"\nFull diagnostics: {config.RESULTS_DIR / 'diagnostics.txt'}")
    print("=" * 70)


def main():
    """Run the requested steps in order."""
    args = parse_args()
    extra = (["--quick"] if args.quick else []) + ([f"--mode={args.mode}"] if args.mode else [])
    if args.quick:
        sys.argv.append("--quick")          # so config.py (imported below) picks quick mode
    if args.summary:
        summary()
        return
    if args.validate:
        if not run_step(2, extra + ["--validate"]):
            sys.exit(1)
        steps = [4, 5, 6]
    elif args.only:
        steps = [args.only]
    else:
        steps = [n for n in STEPS if n >= args.first]

    from common import has_fail
    for n in steps:
        if n >= 5 and not args.force and has_fail():
            print("\n!!! A check is FAIL, so figures and the site are not built. Read results/diagnostics.txt,"
                  " fix the cause, or rerun with --force if the check does not apply.")
            break
        if not run_step(n, extra + (["--rebuild"] if n == 1 and args.rebuild else [])):
            print("\n!!! Stopped because a step crashed (see the error above).")
            break
    # refresh results/findings.md, findings.txt and findings_summary.json (reformats results.json only)
    subprocess.run([sys.executable, "export_findings.py"] + (["--quick"] if args.quick else []))
    summary()


if __name__ == "__main__":
    main()
