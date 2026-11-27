"""Step 6: build the website from results/results.json: the short site (docs/, published
on GitHub Pages) and the full site (docs_full/).

One Jinja2 base template (site_templates/base.html) + one template per tab.
Every number in the text comes from results.json; the charts are drawn in the browser
by D3 (site_templates/assets/charts.js) from the JSON files step 5 wrote to docs_full/data/.
Takeaways switch wording depending on whether a result is positive or null, so the
text cannot claim more than the numbers show. Both event definitions are rendered;
the page's shock | sentiment switch shows one at a time.
"""
import shutil
from datetime import date

from jinja2 import Environment, FileSystemLoader, StrictUndefined

import config
from common import check, finish, load_json, say, start

TEMPLATES = config.ROOT / "site_templates"      # full site (docs_full/)
SIMPLE = config.ROOT / "site_simple"            # short, light-only site (docs/)
SIMPLE_PAGES = [("index.html", "Overview"), ("method.html", "Data & Method"), ("network.html", "Network"),
                ("text-sectors.html", "Text & Sectors"), ("prediction.html", "Prediction"),
                ("cases.html", "Nvidia: a ripple story"), ("about.html", "About")]
PAGES = [("index.html", "Overview"), ("method.html", "Data & Method"), ("network.html", "The Network"),
         ("text-sectors.html", "Text & Sectors"), ("prediction.html", "Prediction"),
         ("cases.html", "Nvidia: a ripple story"), ("about.html", "About")]
METHOD_NAMES = {"network": "Network, top-5 links", "network_fdr_only": "Network, significant links only",
                "same_sub_industry": "Whole sub-industry (pooled)",
                "price_correlation": "5 most price-correlated stocks",
                "same_sector_random": "5 random same-sector stocks", "random": "5 random stocks"}


def pct(v):
    """0.123 -> '12.3%' (or 'n/a')."""
    return "n/a" if v is None else f"{v:.1%}"


def pp(v):
    """0.00123 -> '+0.12%' (a return, with sign)."""
    return "n/a" if v is None else f"{v * 100:+.2f}%"


def ci(v):
    """A CI dict of shares -> '[48.6%, 51.2%]'."""
    return "" if v.get("lo") is None else f"[{v['lo']:.1%}, {v['hi']:.1%}]"


def ppci(v):
    """A CI dict of returns -> '[+0.19%, +0.33%]'."""
    return "" if v.get("lo") is None else f"[{v['lo'] * 100:+.2f}%, {v['hi'] * 100:+.2f}%]"


REL_LABELS = {"supplier/customer": "supplier/customer pairs", "competitor": "competitors",
              "partner": "partners", "co-mentioned only": "pairs only co-mentioned in the news"}


def relsum(res, m, stratum):
    """One plain sentence on relation types vs unlinked pairs, built only from results.json."""
    R = res["modes"][m].get("q2_relations", {}).get("main")
    if not R:
        return ""
    real, parts, small = R["real"], [], []
    for g, lab in REL_LABELS.items():
        v, dd = real[f"{g} | {stratum}"], real.get(f"{g} | {stratum} minus unlinked", {})
        if v["too_small"] or dd.get("mean") is None:
            small.append(f"{lab} ({v['n_pairs']})")
        elif dd["lo"] > 0:
            parts.append(f"{lab} react {pp(dd['mean'])} more {ppci(dd)}")
        elif dd["hi"] < 0:
            parts.append(f"{lab} react {pp(dd['mean'])} less {ppci(dd)}")
        else:
            parts.append(f"{lab} are no different {ppci(dd)}")
    txt = ("; ".join(parts) + ".") if parts else ""
    if small:
        txt += f" Too few pairs to interpret: {', '.join(small)}."
    return txt.strip()


def reldir(res, m, stratum):
    """Supplier pairs split by direction of the news, vs unlinked pairs."""
    R = res["modes"][m].get("q2_relations", {}).get("main")
    if not R:
        return ""
    out = []
    for g in ("customer news → supplier", "supplier news → customer"):
        v, dd = R["real"][f"{g} | {stratum}"], R["real"].get(f"{g} | {stratum} minus unlinked", {})
        if v["too_small"] or dd.get("mean") is None:
            out.append(f"{g}: too few pairs ({v['n_pairs']})")
        else:
            out.append(f"{g} {pp(dd['mean'])} {ppci(dd)}")
    return "; ".join(out)


def pts(c):
    """A paired difference of shares -> '+12.5 points [+9.2, +15.5]'."""
    return f"{c['mean'] * 100:+.1f} points [{c['lo'] * 100:+.1f}, {c['hi'] * 100:+.1f}]"


def main():
    """Run step 6."""
    diag = start("6_build_site")
    res = load_json(config.RESULTS_DIR / "results.json")
    docs = config.DOCS_DIR
    has_fig = lambda name: (docs / "fig" / f"{name}.html").exists()

    def cmp(mode, a, b, score):
        """The paired comparison a - b for one mode and score (or None)."""
        return next((c for c in res["modes"][mode]["q4"]["comparisons"]
                     if c["a"] == a and c["b"] == b and c["score"] == score), None)

    common = dict(r=res, modes=res["mode_order"], primary=res["primary_mode"], pct=pct, pp=pp, ci=ci, ppci=ppci,
                  pts=pts, cmp=cmp, relsum=lambda m, st: relsum(res, m, st), reldir=lambda m, st: reldir(res, m, st),
                  names=METHOD_NAMES, has_fig=has_fig, built=date.today().isoformat(),
                  nv=load_json(docs / "data" / "nvidia_story.json"))   # written by nvidia_story.py (step 5)

    # full site -> docs_full/
    (docs / "assets").mkdir(parents=True, exist_ok=True)
    for f in (TEMPLATES / "assets").iterdir():
        shutil.copy(f, docs / "assets" / f.name)
    sizes = render_pages(TEMPLATES, docs, PAGES, common)

    # short, light-only site -> docs/ (same charts and data, its own text and stylesheet)
    docs2 = config.DOCS2_DIR
    (docs2 / "assets").mkdir(parents=True, exist_ok=True)
    shutil.copy(TEMPLATES / "assets" / "charts.js", docs2 / "assets" / "charts.js")
    shutil.copy(SIMPLE / "assets" / "style.css", docs2 / "assets" / "style.css")
    shutil.copytree(docs / "data", docs2 / "data", dirs_exist_ok=True)
    if (docs / "fig").exists():
        shutil.copytree(docs / "fig", docs2 / "fig", dirs_exist_ok=True)
    sizes2 = render_pages(SIMPLE, docs2, SIMPLE_PAGES, common)

    print("\n  DIAGNOSTICS")
    data_files = ["coverage", "sentcheck", "network", "overlap", "pooled", "relations", "hidden", "prediction", "cases", "spread", "nvidia_story"]
    missing = [f for f in data_files if not (docs / "data" / f"{f}.json").exists()]
    check(diag, "chart data used by the site exists", "PASS" if not missing else "WARN",
          ", ".join(missing) or "all present")
    say(diag, "docs_full/ pages: " + ", ".join(sizes))
    say(diag, "docs/      pages: " + ", ".join(sizes2))
    finish(diag)


def render_pages(templates, out, pages, common):
    """Render one Jinja2 template per page into `out`; returns 'file size' strings."""
    env = Environment(loader=FileSystemLoader(str(templates)), autoescape=True, undefined=StrictUndefined)
    (out / ".nojekyll").write_text("", encoding="utf-8")
    sizes = []
    for i, (file, title) in enumerate(pages):
        html = env.get_template(file).render(
            page=file, page_title=title, pages=pages, prev=pages[i - 1] if i > 0 else None,
            next=pages[i + 1] if i + 1 < len(pages) else None, **common)
        (out / file).write_text(html, encoding="utf-8")
        sizes.append(f"{file} {len(html) / 1024:.0f} KB")
    return sizes


if __name__ == "__main__":
    main()
