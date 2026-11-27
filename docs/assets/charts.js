/* News Ripples — D3 explorables.
   Every number comes from docs/data/*.json (written by 5_figures.py from results/);
   nothing is hard-coded here. A card <div data-explorable="name"> is drawn by the
   function registered under that name. The global shock | sentiment switch redraws
   every card; charts redraw on resize (SVG viewBox sized to the card).
   Chart chrome follows the course explorables (vizkit.js): hairline grid,
   recessive axes, >= 8px markers with a surface ring, direct labels. */

"use strict";

(function () {
  const MODES = ["shock", "sentiment"];
  const root = document.documentElement;
  let mode = MODES.includes(root.dataset.mode) ? root.dataset.mode : (root.dataset.defaultMode || "shock");
  const drawers = [];
  const cache = new Map();

  // ------------------------------------------------------------ helpers
  const cssVar = (n) => getComputedStyle(root).getPropertyValue(n).trim();
  const colors = () => ({
    s1: cssVar("--series-1"), s2: cssVar("--series-2"), neg: cssVar("--neg"),
    muted: cssVar("--text-muted"), ink: cssVar("--text-primary"), ink2: cssVar("--text-secondary"),
    grid: cssVar("--grid"), base: cssVar("--baseline"), nul: cssVar("--null"), surface: cssVar("--surface-1"),
    cat: [1, 2, 3, 4, 5, 6, 7].map((i) => cssVar(`--cat-${i}`)),
  });
  const SECTORS = ["Information Technology", "Industrials", "Materials", "Financials"];
  const SECTOR_SHAPE = [d3.symbolCircle, d3.symbolSquare, d3.symbolDiamond, d3.symbolTriangle];
  const sectorIndex = (s) => Math.max(0, SECTORS.indexOf(s));
  const sectorColor = (s) => colors().cat[sectorIndex(s) % 7];
  const sectorShape = (s) => SECTOR_SHAPE[sectorIndex(s)];

  const isNum = (v) => typeof v === "number" && isFinite(v);
  function na(what) { console.warn(`News Ripples: missing value (${what})`); return "n/a"; }
  const f = {
    pct: (v, d = 1, w = "share") => (isNum(v) ? (v * 100).toFixed(d) + "%" : na(w)),
    pp: (v, d = 2, w = "return") => (isNum(v) ? (v >= 0 ? "+" : "-") + Math.abs(v * 100).toFixed(d) + "%" : na(w)),
    pts: (v, d = 1, w = "difference") => (isNum(v) ? (v >= 0 ? "+" : "-") + Math.abs(v * 100).toFixed(d) + " pts" : na(w)),
    num: (v, d = 0, w = "number") => (isNum(v) ? v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) : na(w)),
  };
  const ciText = (o, fn) => (o && isNum(o.lo) && isNum(o.hi) ? `[${fn(o.lo)}, ${fn(o.hi)}]` : "");
  function hash(s) { let h = 0; for (const c of s) h = (h * 31 + c.charCodeAt(0)) | 0; return (h >>> 0) / 4294967295; }

  const load = (src) => { if (!cache.has(src)) cache.set(src, d3.json(src)); return cache.get(src); };

  // tooltip
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.setAttribute("role", "status");
  document.body.appendChild(tip);
  function showTip(evt, html) {
    tip.innerHTML = html;
    tip.style.display = "block";
    const r = tip.getBoundingClientRect();
    let x = evt.clientX + 14, y = evt.clientY + 14;
    if (x + r.width > window.innerWidth - 8) x = evt.clientX - r.width - 14;
    if (y + r.height > window.innerHeight - 8) y = evt.clientY - r.height - 14;
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }
  const hideTip = () => { tip.style.display = "none"; };
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  // segmented button group: <span class="seg" data-key="..."><button data-v="...">
  function seg(el, onChange) {
    if (!el) return { set() {}, value: () => null };
    const buttons = [...el.querySelectorAll("button")];
    const set = (v) => buttons.forEach((b) => {
      const on = b.dataset.v === v;
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    });
    buttons.forEach((b) => b.addEventListener("click", () => { set(b.dataset.v); onChange(b.dataset.v); }));
    const first = buttons.find((b) => b.classList.contains("on")) || buttons[0];
    set(first.dataset.v);
    return { set, value: () => (buttons.find((b) => b.classList.contains("on")) || buttons[0]).dataset.v };
  }
  function segs(card, state, draw) {
    card.querySelectorAll(".seg[data-key]").forEach((el) => {
      const s = seg(el, (v) => { state[el.dataset.key] = v; draw(); });
      state[el.dataset.key] = s.value();
    });
  }

  // fixed-margin chart scaffold; the viewBox width follows the panel, so charts redraw crisp on resize
  function chart(svgEl, opts = {}) {
    const m = Object.assign({ top: 14, right: 16, bottom: 40, left: 46 }, opts.margin || {});
    const W = Math.max(Math.floor(svgEl.parentNode.getBoundingClientRect().width), 240);
    const H = opts.height || 300;
    const svg = d3.select(svgEl).attr("viewBox", `0 0 ${W} ${H}`).attr("role", "img");
    svg.selectAll("*").remove();
    svg.append("title").text(opts.title || "");
    const plot = svg.append("g").attr("transform", `translate(${m.left},${m.top})`);
    return { svg, plot, w: W - m.left - m.right, h: H - m.top - m.bottom, W, H, m };
  }

  // horizontal gridlines + hairline bottom axis + muted tick text (as vizkit.axes)
  function axes(c, o) {
    const yt = o.yTicks || [];
    c.plot.selectAll(".gridline").data(yt).join("line").attr("class", "gridline")
      .attr("x1", 0).attr("x2", c.w).attr("y1", (d) => o.y(d)).attr("y2", (d) => o.y(d));
    c.plot.append("line").attr("class", "axisline").attr("x1", 0).attr("x2", c.w).attr("y1", c.h).attr("y2", c.h);
    c.plot.selectAll(".xtick").data(o.xTicks || []).join("text").attr("class", "ticktext xtick")
      .attr("x", (d) => o.x(d)).attr("y", c.h + 16).attr("text-anchor", "middle").text(o.xFormat || ((v) => v));
    c.plot.selectAll(".ytick").data(yt).join("text").attr("class", "ticktext ytick")
      .attr("x", -8).attr("y", (d) => o.y(d) + 3.5).attr("text-anchor", "end").text(o.yFormat || ((v) => v));
    if (o.xTitle) c.plot.append("text").attr("class", "axistitle").attr("x", c.w / 2).attr("y", c.h + 33)
      .attr("text-anchor", "middle").text(o.xTitle);
    if (o.yTitle) c.plot.append("text").attr("class", "axistitle")
      .attr("transform", `translate(${-(c.m.left - 12)},${c.h / 2}) rotate(-90)`).attr("text-anchor", "middle").text(o.yTitle);
  }
  // vertical gridlines version (for horizontal dot/bar charts)
  function xgrid(c, x, ticks, fmt, title) {
    c.plot.selectAll(".gridline").data(ticks).join("line").attr("class", "gridline")
      .attr("y1", 0).attr("y2", c.h).attr("x1", (d) => x(d)).attr("x2", (d) => x(d));
    c.plot.append("line").attr("class", "axisline").attr("x1", 0).attr("x2", c.w).attr("y1", c.h).attr("y2", c.h);
    c.plot.selectAll(".xtick").data(ticks).join("text").attr("class", "ticktext xtick")
      .attr("x", (d) => x(d)).attr("y", c.h + 16).attr("text-anchor", "middle").text(fmt);
    if (title) c.plot.append("text").attr("class", "axistitle").attr("x", c.w / 2).attr("y", c.h + 33)
      .attr("text-anchor", "middle").text(title);
  }
  function marker(g, px, py, color, r = 5, shape = null) {
    const s = g.append("g").attr("transform", `translate(${px},${py})`);
    if (shape) {
      s.append("path").attr("d", d3.symbol().type(shape).size(Math.PI * (r + 2) ** 2)()).attr("fill", colors().surface);
      s.append("path").attr("d", d3.symbol().type(shape).size(Math.PI * r * r)()).attr("fill", color);
    } else {
      s.append("circle").attr("r", r + 2).attr("fill", colors().surface);
      s.append("circle").attr("r", r).attr("fill", color);
    }
    return s;
  }
  function ring(g, px, py, color, r = 4.5) {
    return g.append("circle").attr("cx", px).attr("cy", py).attr("r", r)
      .attr("fill", colors().surface).attr("stroke", color).attr("stroke-width", 2);
  }
  const directLabel = (g, x, y, text, anchor = "start") =>
    g.append("text").attr("class", "directlabel").attr("x", x).attr("y", y).attr("text-anchor", anchor).text(text);
  function emptyMessage(c, text) {
    c.plot.append("text").attr("class", "emptymsg").attr("x", c.w / 2).attr("y", c.h / 2)
      .attr("text-anchor", "middle").text(text);
  }
  function legend(el, items) {
    if (!el) return;
    el.innerHTML = items.map((it) => `<span class="key"><span class="swatch ${it.kind || ""}" style="${it.kind === "ring" ? "" : `background:${it.color}`}"></span>${esc(it.label)}</span>`).join("");
  }
  function shapeLegend(el, items) {
    if (!el) return;
    el.innerHTML = items.map((it) => {
      const p = d3.symbol().type(it.shape).size(60)();
      return `<span class="key"><svg width="12" height="12" viewBox="-6 -6 12 12" aria-hidden="true"><path d="${p}" fill="${it.color}"></path></svg>${esc(it.label)}</span>`;
    }).join("");
  }
  function names(ol, items) {
    if (!ol) return;
    ol.innerHTML = "";
    for (const it of items) {
      const li = document.createElement("li");
      li.append(document.createTextNode(it.label + " — "));
      const b = document.createElement("b");
      b.textContent = it.value;
      li.append(b);
      ol.append(li);
    }
  }
  function readout(card, key, value, ciStr) {
    const el = card.querySelector(`[data-r="${key}"]`);
    if (el) el.textContent = value;
    const c = card.querySelector(`[data-ci="${key}"]`);
    if (c) c.textContent = ciStr || "";
  }
  const q = (card, sel) => card.querySelector(sel);

  // ------------------------------------------------------------ explorables
  const EXPLORABLES = {};

  // 1. news coverage ------------------------------------------------------
  EXPLORABLES.coverage = (card, d) => {
    const st = {};
    segs(card, st, draw);
    function draw() {
      const col = colors();
      const c = chart(q(card, "svg.chart"), { height: 270, title: "Headlines per month", margin: { left: 50, bottom: 36 } });
      const x = d3.scaleBand().domain(d.months).range([0, c.w]).padding(0.18);
      const y = d3.scaleLinear().domain([0, d3.max(d.total) * 1.06]).nice().range([c.h, 0]);
      axes(c, { x: (m) => x(m) + x.bandwidth() / 2, y, xTicks: d.months.filter((m, i) => i % 6 === 0),
        yTicks: y.ticks(4), yFormat: d3.format("~s"), xTitle: "month", yTitle: "headlines" });
      const series = st.view === "sector"
        ? d.sectors.map((s) => ({ key: s, vals: d.by_sector[s], color: sectorColor(s) }))
        : [{ key: "all companies", vals: d.total, color: col.s1 }];
      const base = d.months.map(() => 0);
      for (const s of series) {
        c.plot.append("g").selectAll("rect").data(d.months).join("rect")
          .attr("x", (m) => x(m)).attr("width", x.bandwidth())
          .attr("y", (m, i) => y(base[i] + s.vals[i])).attr("height", (m, i) => y(base[i]) - y(base[i] + s.vals[i]))
          .attr("fill", s.color).attr("rx", series.length === 1 ? 2 : 0)
          .on("mousemove", (e, m) => { const i = d.months.indexOf(m); showTip(e, `<b>${m}</b><br>${esc(s.key)}: ${f.num(s.vals[i])}<br>all: ${f.num(d.total[i])}`); })
          .on("mouseleave", hideTip);
        s.vals.forEach((v, i) => { base[i] += v; });
      }
      legend(q(card, ".legend"), series.map((s) => ({ label: s.key, color: s.color, kind: "bar" })));
      names(q(card, "ol.names"), d.top.map((t) => ({ label: `${t.ticker} · ${t.name}`, value: f.num(t.n) })));
      readout(card, "headlines", f.num(d.stats.headlines));
      readout(card, "companies", isNum(d.stats.companies_priced) ? `${f.num(d.stats.companies)} / ${f.num(d.stats.companies_priced)}` : f.num(d.stats.companies));
      readout(card, "events", f.num(d.stats.events[mode]));
      readout(card, "text", f.pct(d.stats.share_with_text, 0));
    }
    return draw;
  };

  // sentiment checks (bars vs baselines) -----------------------------------
  EXPLORABLES.sentcheck = (card, d) => () => {
    const col = colors();
    const bars = d.bars.filter((b) => isNum(b.value));
    const c = chart(q(card, "svg.chart"), { height: 40 + bars.length * 34, title: "Sentiment checks", margin: { left: 210, right: 46, bottom: 30 } });
    const x = d3.scaleLinear().domain([0, 1]).range([0, c.w]);
    const y = d3.scaleBand().domain(bars.map((b) => b.label)).range([0, c.h]).padding(0.3);
    xgrid(c, x, [0, 0.25, 0.5, 0.75, 1], d3.format(".0%"));
    c.plot.selectAll(".bar").data(bars).join("rect").attr("x", 0).attr("y", (b) => y(b.label))
      .attr("height", y.bandwidth()).attr("width", (b) => x(b.value)).attr("rx", 2)
      .attr("fill", (b) => (b.baseline ? col.nul : col.s1));
    c.plot.selectAll(".catlabel").data(bars).join("text").attr("class", "catlabel")
      .attr("x", -8).attr("y", (b) => y(b.label) + y.bandwidth() / 2 + 4).attr("text-anchor", "end").text((b) => b.label);
    c.plot.selectAll(".vl").data(bars).join("text").attr("class", "directlabel")
      .attr("x", (b) => x(b.value) + 6).attr("y", (b) => y(b.label) + y.bandwidth() / 2 + 4).text((b) => f.pct(b.value, 0));
    legend(q(card, ".legend"), [{ label: "check", color: col.s1, kind: "bar" }, { label: "baseline", color: col.nul, kind: "bar" }]);
  };

  // 2. network explorer ------------------------------------------------------
  EXPLORABLES.network = (card, d) => {
    const st = {};
    const slider = q(card, "input[type=range]");
    const sliderVal = q(card, ".val");
    const search = q(card, "input[type=search]");
    const nodeInfo = new Map(d.nodes.map((n) => [n.id, n]));
    const layouts = {};
    let lastMode = null;
    segs(card, st, draw);
    slider.addEventListener("input", draw);
    search.addEventListener("input", draw);
    const dl = q(card, "datalist");
    if (dl) dl.innerHTML = d.nodes.map((n) => `<option value="${esc(n.id)}">${esc(n.name)}</option>`).join("");

    function layout(nodes, links, key) {
      if (!layouts[key]) layouts[key] = new Map();
      const pos = layouts[key];
      nodes.forEach((n) => { const p = pos.get(n.id); if (p) { n.x = p.x; n.y = p.y; } });
      const sim = d3.forceSimulation(nodes)
        .force("link", d3.forceLink(links).id((n) => n.id).distance(34).strength(0.35))
        .force("charge", d3.forceManyBody().strength(-42))
        .force("x", d3.forceX(0).strength(0.07)).force("y", d3.forceY(0).strength(0.09))
        .force("collide", d3.forceCollide(6))
        .stop();
      const n = nodes.every((v) => pos.has(v.id)) ? 60 : 320;   // settle, then stop for good
      for (let i = 0; i < n; i++) sim.tick();
      nodes.forEach((v) => pos.set(v.id, { x: v.x, y: v.y }));
    }

    function draw() {
      const col = colors();
      const md = d.modes[mode];
      const allZ = md.links.map((l) => Math.abs(l.z));
      if (mode !== lastMode) {          // new mode: slider spans this network's |z|
        const lo = allZ.length ? Math.floor(d3.min(allZ) * 10) / 10 : 0;
        const hi = allZ.length ? Math.ceil(d3.max(allZ) * 10) / 10 : 1;
        slider.min = lo; slider.max = hi; slider.step = 0.1; slider.value = lo;
        lastMode = mode;
      }
      const zmin = +slider.value;
      sliderVal.textContent = zmin.toFixed(1);
      const links = md.links.filter((l) => Math.abs(l.z) >= zmin
        && (st.links === "all" || (st.links === "with" ? l.effect > 0 : l.effect < 0)))
        .map((l) => ({ source: l.s, target: l.t, effect: l.effect, z: l.z, n: l.n }));
      const ids = new Set(links.flatMap((l) => [l.source, l.target]));
      const nodes = [...ids].map((id) => ({ id, ...nodeInfo.get(id) }));
      const c = chart(q(card, "svg.chart"), { height: 480, title: "Reaction network", margin: { top: 10, right: 10, bottom: 10, left: 10 } });
      const kin = new Map(), kout = new Map(), sout = new Map();
      links.forEach((l) => {
        kout.set(l.source, (kout.get(l.source) || 0) + 1);
        kin.set(l.target, (kin.get(l.target) || 0) + 1);
        sout.set(l.source, (sout.get(l.source) || 0) + Math.abs(l.effect));
      });
      if (!links.length) {
        emptyMessage(c, "No links pass this filter. Lower the minimum |z|.");
      } else {
        // d3.forceLink replaces ids with node objects, so the simulation gets its own copies
        layout(nodes, links.map((l) => ({ source: l.source, target: l.target })), mode);
        const xs = d3.extent(nodes, (n) => n.x), ys = d3.extent(nodes, (n) => n.y);
        const sx = d3.scaleLinear().domain(xs[0] === xs[1] ? [xs[0] - 1, xs[1] + 1] : xs).range([16, c.w - 16]);
        const sy = d3.scaleLinear().domain(ys[0] === ys[1] ? [ys[0] - 1, ys[1] + 1] : ys).range([14, c.h - 14]);
        const P = new Map(nodes.map((n) => [n.id, [sx(n.x), sy(n.y)]]));
        const deg = (id) => (kin.get(id) || 0) + (kout.get(id) || 0);
        const comm = md.community || {};
        const fill = (n) => (st.color === "community"
          ? (n.id in comm ? col.cat[comm[n.id] % 7] : col.nul) : sectorColor(n.sector));

        // search highlight
        const qtxt = (search.value || "").trim().toUpperCase();
        let focus = null;
        if (qtxt) focus = nodes.find((n) => n.id === qtxt) || nodes.find((n) => (n.name || "").toUpperCase().includes(qtxt)) || null;
        const nb = new Set();
        if (focus) { nb.add(focus.id); links.forEach((l) => { if (l.source === focus.id) nb.add(l.target); if (l.target === focus.id) nb.add(l.source); }); }
        const dim = (id) => (focus && !nb.has(id) ? 0.12 : 1);

        const defs = c.svg.append("defs");
        const uid = card.dataset.uid || (card.dataset.uid = "n" + Math.random().toString(36).slice(2, 8));
        [["pos", col.s1], ["neg", col.neg]].forEach(([k, cl]) => defs.append("marker")
          .attr("id", `${uid}-${k}`).attr("viewBox", "0 -4 8 8").attr("refX", 13).attr("markerWidth", 5).attr("markerHeight", 5)
          .attr("orient", "auto").append("path").attr("d", "M0,-4L8,0L0,4").attr("fill", cl));
        const wz = d3.scaleLinear().domain(d3.extent(links, (l) => Math.abs(l.z))).range([0.7, 2.4]);
        c.plot.append("g").selectAll("line").data(links).join("line")
          .attr("x1", (l) => P.get(l.source)[0]).attr("y1", (l) => P.get(l.source)[1])
          .attr("x2", (l) => P.get(l.target)[0]).attr("y2", (l) => P.get(l.target)[1])
          .attr("stroke", (l) => (l.effect > 0 ? col.s1 : col.neg)).attr("stroke-width", (l) => wz(Math.abs(l.z)) || 1)
          .attr("stroke-opacity", (l) => (focus ? (l.source === focus.id || l.target === focus.id ? 0.9 : 0.05) : 0.45))
          .attr("marker-end", (l) => `url(#${uid}-${l.effect > 0 ? "pos" : "neg"})`)
          .style("cursor", "help")
          .on("mousemove", (e, l) => showTip(e, `<b>${esc(l.source)} → ${esc(l.target)}</b><br>effect ${f.pp(l.effect)} (${l.effect > 0 ? "moves with" : "moves against"})<br>z = ${f.num(l.z, 1)} · ${f.num(l.n)} events`))
          .on("mouseleave", hideTip);
        const g = c.plot.append("g").selectAll("path").data(nodes).join("path")
          .attr("transform", (n) => `translate(${P.get(n.id)[0]},${P.get(n.id)[1]})`)
          .attr("d", (n) => d3.symbol().type(sectorShape(n.sector)).size(36 + 14 * deg(n.id))())
          .attr("fill", fill).attr("stroke", col.surface).attr("stroke-width", 1.5)
          .attr("opacity", (n) => dim(n.id)).style("cursor", "help")
          .on("mousemove", (e, n) => showTip(e, `<b>${esc(n.id)}</b> · ${esc(n.name)}<br>${esc(n.sector)}${n.sub ? " · " + esc(n.sub) : ""}<br>reacts to ${f.num(kin.get(n.id) || 0)} · moves ${f.num(kout.get(n.id) || 0)}${st.color === "community" ? `<br>community ${n.id in comm ? "C" + (comm[n.id] + 1) : "none"}` : ""}`))
          .on("mouseleave", hideTip);
        const cut = d3.quantile(nodes.map((n) => deg(n.id)).sort(d3.ascending), 0.9);
        c.plot.append("g").selectAll("text").data(nodes.filter((n) => deg(n.id) >= cut || nb.has(n.id))).join("text")
          .attr("class", "nodelabel").attr("x", (n) => P.get(n.id)[0] + 7).attr("y", (n) => P.get(n.id)[1] - 6)
          .attr("opacity", (n) => dim(n.id)).text((n) => n.id);
        g.raise();
      }
      // legend, side list, readout
      const L = q(card, ".legend");
      if (st.color === "community") {
        legend(L, [{ label: "colour = Louvain community (positive links)", color: col.cat[0], kind: "dot" },
          { label: "no community", color: col.nul, kind: "dot" },
          { label: "moves with", color: col.s1 }, { label: "moves against", color: col.neg }]);
      } else {
        shapeLegend(L, SECTORS.map((s) => ({ label: s, color: sectorColor(s), shape: sectorShape(s) })));
        L.insertAdjacentHTML("beforeend", `<span class="key"><span class="swatch" style="background:${col.s1}"></span>moves with</span><span class="key"><span class="swatch" style="background:${col.neg}"></span>moves against</span>`);
      }
      const top = [...sout.entries()].sort((a, b) => (kout.get(b[0]) - kout.get(a[0])) || (b[1] - a[1])).slice(0, 8);
      names(q(card, "ol.names"), top.map(([id]) => ({ label: `${id} · ${(nodeInfo.get(id) || {}).name || ""}`, value: f.num(kout.get(id)) })));
      const cross = links.filter((l) => (nodeInfo.get(l.source) || {}).sector !== (nodeInfo.get(l.target) || {}).sector).length;
      readout(card, "nodes", f.num(nodes.length));
      readout(card, "links", f.num(links.length));
      readout(card, "meank", nodes.length ? f.num(2 * links.length / nodes.length, 1) : "0");
      readout(card, "cross", links.length ? f.pct(cross / links.length, 0) : "n/a");
    }
    return draw;
  };

  // 3. degree distribution (as the course's "Where chance gives up") ------------
  EXPLORABLES.degree = (card, d) => {
    const st = {};
    segs(card, st, draw);
    const rawDist = (ks) => {
      const cnt = new Map();
      ks.forEach((k) => cnt.set(k, (cnt.get(k) || 0) + 1));
      return [...cnt.entries()].sort((a, b) => a[0] - b[0]).map(([k, n]) => [k, n / ks.length]);
    };
    // width-1 bins for u = k+1 in 1..7, then doubling bins; density over ALL nodes
    function mixedBinned(ks) {
      const N = ks.length, us = ks.map((k) => k + 1), maxU = d3.max(us), out = [];
      const push = (lo, hi) => {
        const n = us.filter((u) => u >= lo && u < hi).length;
        if (n > 0) out.push([hi - lo === 1 ? lo : Math.sqrt(lo * (hi - 1)), n / N / (hi - lo)]);
      };
      for (let u = 1; u < 8 && u <= maxU; u++) push(u, u + 1);
      for (let lo = 8; lo <= maxU; lo *= 2) push(lo, lo * 2);
      return out;
    }
    function poisson(lam, maxU) {
      const out = [];
      let p = Math.exp(-lam);
      for (let k = 0; k < maxU; k++) { out.push([k + 1, p]); p *= lam / (k + 1); }
      return out;
    }
    function draw() {
      const col = colors();
      const md = d.modes[mode];
      const kin = new Map(d.nodes.map((n) => [n.id, 0])), kout = new Map(d.nodes.map((n) => [n.id, 0]));
      md.links.forEach((l) => { if (kin.has(l.t)) kin.set(l.t, kin.get(l.t) + 1); if (kout.has(l.s)) kout.set(l.s, kout.get(l.s) + 1); });
      const kOf = (id) => (st.deg === "in" ? kin.get(id) : st.deg === "out" ? kout.get(id) : kin.get(id) + kout.get(id));
      const ks = d.nodes.map((n) => kOf(n.id));
      const c = chart(q(card, "svg.chart"), { height: 300, title: "Degree distribution P(k)" });
      const rawU = rawDist(ks).map(([k, p]) => [k + 1, p]);
      const binned = mixedBinned(ks);
      const maxU = d3.max(ks) + 1;
      const lam = d3.mean(ks);
      const ref = poisson(lam, Math.max(maxU, 3));
      const log = st.ax === "log";
      const pMin = d3.min([...rawU, ...binned], (v) => v[1]);
      const x = (log ? d3.scaleLog().domain([0.9, maxU * 1.3]) : d3.scaleLinear().domain([0, maxU * 1.05])).range([0, c.w]);
      const y = (log ? d3.scaleLog().domain([Math.min(pMin, 1e-3) / 2, 1])
        : d3.scaleLinear().domain([0, d3.max([...rawU, ...(st.ref === "poisson" ? ref : [])], (v) => v[1]) * 1.1])).range([c.h, 0]);
      const sup = (e) => String(e).split("").map((ch) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+ch]).join("");
      const fmt = (v) => (v === 0 ? "0" : v >= 0.01 ? +v.toFixed(2) : "10⁻" + sup(-Math.round(Math.log10(v))));
      const decades = [];
      if (log) for (let e = 0; Math.pow(10, e) >= y.domain()[0]; e--) decades.push(Math.pow(10, e));
      axes(c, { x, y, xTicks: log ? x.ticks(4).filter((t) => t >= 1 && (Number.isInteger(Math.log10(t)) || maxU < 40)) : x.ticks(6),
        yTicks: log ? decades : y.ticks(5), yFormat: fmt, xTitle: "k + 1", yTitle: "P(k)" });
      if (st.ref === "poisson") {
        const pts = ref.filter(([u, p]) => p >= y.domain()[0] && u <= x.domain()[1]);
        c.plot.append("path").attr("d", d3.line().x((v) => x(v[0])).y((v) => y(v[1]))(pts))
          .attr("fill", "none").attr("stroke", col.s2).attr("stroke-width", 2).attr("stroke-linecap", "round");
        const last = pts[pts.length - 1];
        if (last) directLabel(c.plot, Math.min(x(last[0]) + 4, c.w - 4), y(last[1]) - 6, `Poisson, ⟨k⟩ = ${lam.toFixed(2)}`, x(last[0]) > c.w - 110 ? "end" : "start");
      }
      if (st.bin === "raw") {
        rawU.forEach(([u, p]) => marker(c.plot, x(u), y(p), col.s1, 4));
      } else {
        rawU.forEach(([u, p]) => marker(c.plot, x(u), y(p), col.muted, 3));
        c.plot.append("path").attr("d", d3.line().x((v) => x(v[0])).y((v) => y(v[1]))(binned))
          .attr("fill", "none").attr("stroke", col.s1).attr("stroke-width", 2);
        binned.forEach(([u, p]) => marker(c.plot, x(u), y(p), col.s1, 5));
      }
      legend(q(card, ".legend"), [
        { label: st.bin === "raw" ? "our network" : "our network, binned", color: col.s1, kind: "dot" },
        ...(st.bin === "binned" ? [{ label: "raw", color: col.muted, kind: "dot" }] : []),
        ...(st.ref === "poisson" ? [{ label: "random network with the same ⟨k⟩ (Poisson)", color: col.s2 }] : []),
      ]);
      const hubs = d.nodes.map((n) => [n, kOf(n.id)]).sort((a, b) => b[1] - a[1]).slice(0, 8);
      names(q(card, "ol.names"), hubs.map(([n, k]) => ({ label: `${n.id} · ${n.name}`, value: f.num(k) })));
      readout(card, "nodes", f.num(ks.length));
      readout(card, "links", f.num(md.links.length));
      readout(card, "maxk", f.num(d3.max(ks)));
      readout(card, "meank", f.num(lam, 2));
      readout(card, "medk", f.num(d3.median(ks), 1));
      readout(card, "zero", f.num(ks.filter((k) => k === 0).length));
    }
    return draw;
  };

  // 4. text vs reactions: overlap null distribution ----------------------------
  EXPLORABLES.overlap = (card, d) => () => {
    const col = colors();
    const r = d[mode];
    const c = chart(q(card, "svg.chart"), { height: 260, title: "Overlap of text links and reaction links", margin: { left: 46, bottom: 40 } });
    if (!r.null_values.length) { emptyMessage(c, "Too few text links to test."); }
    else {
      const lo = Math.min(d3.min(r.null_values), r.observed) - 1, hi = Math.max(d3.max(r.null_values), r.observed) + 1;
      const x = d3.scaleLinear().domain([lo, hi]).range([0, c.w]);
      const bins = d3.bin().domain([lo, hi]).thresholds(d3.range(Math.floor(lo), Math.ceil(hi) + 1).map((v) => v + 0.5))(r.null_values);
      const y = d3.scaleLinear().domain([0, d3.max(bins, (b) => b.length) * 1.12]).nice().range([c.h, 0]);
      axes(c, { x, y, xTicks: x.ticks(6).filter(Number.isInteger), yTicks: y.ticks(4), xTitle: "pairs linked in text AND in reactions", yTitle: "shuffles" });
      c.plot.append("g").selectAll("rect").data(bins).join("rect")
        .attr("x", (b) => x(b.x0) + 0.5).attr("width", (b) => Math.max(x(b.x1) - x(b.x0) - 1, 1))
        .attr("y", (b) => y(b.length)).attr("height", (b) => y(0) - y(b.length)).attr("fill", col.nul)
        .on("mousemove", (e, b) => showTip(e, `overlap ${Math.round((b.x0 + b.x1) / 2)}: ${b.length} shuffles`)).on("mouseleave", hideTip);
      c.plot.append("line").attr("x1", x(r.observed)).attr("x2", x(r.observed)).attr("y1", 0).attr("y2", c.h)
        .attr("stroke", col.s1).attr("stroke-width", 2.5);
      const right = x(r.observed) > c.w * 0.7;
      directLabel(c.plot, x(r.observed) + (right ? -6 : 6), 12, `observed ${r.observed}`, right ? "end" : "start").attr("fill", col.s1);
    }
    legend(q(card, ".legend"), [{ label: "shuffled text networks (null)", color: col.nul, kind: "bar" }, { label: "observed", color: col.s1 }]);
    readout(card, "obs", f.num(r.observed));
    readout(card, "nullmean", f.num(r.null_mean, 1));
    readout(card, "z", isNum(r.z) ? f.num(r.z, 1) : "n/a");
    readout(card, "textpairs", f.num(r.text_pairs));
  };

  // 5. pooled reactions by pair type ------------------------------------------
  EXPLORABLES.pooled = (card, d) => () => {
    const col = colors();
    const r = d[mode];
    const gs = r.groups;
    const narrow = q(card, "svg.chart").parentNode.getBoundingClientRect().width < 520;
    const c = chart(q(card, "svg.chart"), { height: 34 + gs.length * 30, title: "Excess reaction by pair type",
      margin: { left: narrow ? 150 : 230, right: 18, bottom: 40 } });
    const vals = gs.flatMap((g) => [g.lo, g.hi, g.placebo, 0]).filter(isNum);
    const x = d3.scaleLinear().domain(d3.extent(vals)).nice().range([0, c.w]);
    const y = d3.scaleBand().domain(gs.map((g) => g.name)).range([0, c.h]).padding(0.4);
    xgrid(c, x, x.ticks(5), (v) => f.pp(v, 1), "excess 2-day reaction in the event direction");
    c.plot.append("line").attr("class", "refline").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 0).attr("y2", c.h);
    c.plot.selectAll(".catlabel").data(gs).join("text").attr("class", "catlabel").attr("x", -10)
      .attr("y", (g) => y(g.name) + y.bandwidth() / 2 + 4).attr("text-anchor", "end")
      .text((g) => (narrow && g.name.length > 24 ? g.name.slice(0, 23) + "…" : g.name));
    for (const g of gs) {
      const cy = y(g.name) + y.bandwidth() / 2;
      if (isNum(g.lo) && isNum(g.hi)) c.plot.append("line").attr("x1", x(g.lo)).attr("x2", x(g.hi)).attr("y1", cy).attr("y2", cy)
        .attr("stroke", col.s1).attr("stroke-width", 2).attr("stroke-linecap", "round");
      if (isNum(g.placebo)) ring(c.plot, x(g.placebo), cy, col.muted);
      marker(c.plot, x(g.mean), cy, col.s1, 4.5)
        .style("cursor", "help")
        .on("mousemove", (e) => showTip(e, `<b>${esc(g.name)}</b><br>${f.pp(g.mean, 3)} ${ciText(g, (v) => f.pp(v, 3))}<br>placebo ${f.pp(g.placebo, 3)} · ${f.num(g.n_pairs)} pairs`))
        .on("mouseleave", hideTip);
    }
    legend(q(card, ".legend"), [{ label: "real events, 95% CI", color: col.s1, kind: "dot" }, { label: "placebo (shifted days)", kind: "ring" }]);
    const D = r.diffs;
    const tile = (key, name) => readout(card, key, f.pp(D[name] && D[name].mean), ciText(D[name], (v) => f.pp(v)));
    tile("subvsother", "same sub-industry minus different sector");
    tile("textwithin", "text minus not text, within same sub-industry");
    tile("textacross", "text minus not text, within different sectors");
  };

  // 5b. Q2 by relation type (hand-labelled relations) -----------------------------
  EXPLORABLES.relations = (card, d) => {
    const st = {};
    segs(card, st, draw);
    function panel(svg, gs, title, x, small, col) {
      const narrow = svg.parentNode.getBoundingClientRect().width < 420;
      const c = chart(svg, { height: 34 + gs.length * 30, title, margin: { left: narrow ? 150 : 190, right: 14, bottom: 40 } });
      x.range([0, c.w]);
      xgrid(c, x, x.ticks(4), (v) => f.pp(v, 1), "excess 2-day reaction");
      const y = d3.scaleBand().domain(gs.map((g) => g.name)).range([0, c.h]).padding(0.4);
      c.plot.append("line").attr("class", "refline").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 0).attr("y2", c.h);
      const ref = gs[gs.length - 1];
      if (isNum(ref.mean)) c.plot.append("line").attr("x1", x(ref.mean)).attr("x2", x(ref.mean)).attr("y1", 0).attr("y2", c.h)
        .attr("stroke", col.s1).attr("stroke-dasharray", "4 3").attr("opacity", 0.45);
      c.plot.selectAll(".catlabel").data(gs).join("text").attr("class", "catlabel").attr("x", -10)
        .attr("y", (g) => y(g.name) + y.bandwidth() / 2 + 4).attr("text-anchor", "end")
        .style("fill", (g) => (g.too_small ? col.muted : null))
        .text((g) => `${g.name} (${f.num(g.n_pairs)})`);
      for (const g of gs) {
        const cy = y(g.name) + y.bandwidth() / 2;
        const c1 = g.too_small ? col.nul : col.s1;
        if (isNum(g.lo) && isNum(g.hi)) c.plot.append("line").attr("x1", x(g.lo)).attr("x2", x(g.hi)).attr("y1", cy).attr("y2", cy)
          .attr("stroke", c1).attr("stroke-width", 2).attr("stroke-linecap", "round");
        if (isNum(g.placebo)) ring(c.plot, x(g.placebo), cy, col.muted);
        if (!isNum(g.mean)) continue;
        const dtxt = g.name === "unlinked" ? "reference group" : `minus unlinked ${f.pp(g.diff.mean, 3)} ${ciText(g.diff, (v) => f.pp(v, 3))}`;
        marker(c.plot, x(g.mean), cy, c1, 4.5).style("cursor", "help")
          .on("mousemove", (e) => showTip(e, `<b>${esc(g.name)}</b><br>${f.pp(g.mean, 3)} ${ciText(g, (v) => f.pp(v, 3))}<br>${dtxt}<br>placebo ${f.pp(g.placebo, 3)} · ${f.num(g.n_pairs)} pairs, ${f.num(g.n_sources)} source companies${g.too_small ? `<br><b>fewer than ${small} pairs: too small to interpret</b>` : ""}`))
          .on("mouseleave", hideTip);
      }
    }
    function draw() {
      const col = colors();
      const r = d[mode];
      if (!r || !r[st.conf]) return;
      const V = r[st.conf];
      const A = V.strata["same sub-industry"], B = V.strata["different sector"];
      const vals = A.concat(B).flatMap((g) => [g.lo, g.hi, g.placebo, 0]).filter(isNum);
      const x = () => d3.scaleLinear().domain(d3.extent(vals)).nice();
      panel(q(card, "svg.chart-a"), A, "Same sub-industry", x(), r.min_pairs, col);
      panel(q(card, "svg.chart-b"), B, "Different sectors", x(), r.min_pairs, col);
      legend(q(card, ".legend"), [{ label: "real events, 95% CI", color: col.s1, kind: "dot" },
        { label: `fewer than ${r.min_pairs} pairs`, color: col.nul, kind: "dot" },
        { label: "placebo (shifted days)", kind: "ring" }, { label: "unlinked pairs (reference)", color: col.s1 }]);
      const tile = (key, g, list) => { const v = list.find((z) => z.name === g); readout(card, key, v && !v.too_small ? f.pp(v.diff.mean) : "too few", v && !v.too_small ? ciText(v.diff, (z) => f.pp(z)) : `${v ? v.n_pairs : 0} pairs`); };
      readout(card, "links", f.num(Object.values(V.n_links).reduce((a, b) => a + b, 0)));
      tile("supwithin", "supplier/customer", A);
      tile("compwithin", "competitor", A);
      tile("supacross", "supplier/customer", B);
    }
    return draw;
  };

  // 6. hidden or obvious ---------------------------------------------------------
  EXPLORABLES.hidden = (card, d) => () => {
    const col = colors();
    const r = d[mode];
    // (a) cross-sector share
    const bars = [{ label: "network links", v: r.cross_share, c: col.s1 },
      { label: "negative links", v: r.cross_share_negative, c: col.neg },
      { label: "random pairs", v: r.cross_share_random, c: col.nul }].filter((b) => isNum(b.v));
    const a = chart(q(card, "svg.chart-a"), { height: 230, title: "Share of links that cross sectors", margin: { left: 40, bottom: 36 } });
    const xa = d3.scaleBand().domain(bars.map((b) => b.label)).range([0, a.w]).padding(0.35);
    const ya = d3.scaleLinear().domain([0, 1]).range([a.h, 0]);
    axes(a, { x: (l) => xa(l) + xa.bandwidth() / 2, y: ya, xTicks: bars.map((b) => b.label), yTicks: [0, 0.25, 0.5, 0.75, 1], yFormat: d3.format(".0%") });
    a.plot.selectAll("rect").data(bars).join("rect").attr("x", (b) => xa(b.label)).attr("width", xa.bandwidth())
      .attr("y", (b) => ya(b.v)).attr("height", (b) => ya(0) - ya(b.v)).attr("rx", 2).attr("fill", (b) => b.c);
    bars.forEach((b) => directLabel(a.plot, xa(b.label) + xa.bandwidth() / 2, ya(b.v) - 6, f.pct(b.v, 0), "middle"));
    // (b) NMI vs shuffled labels
    const b2 = chart(q(card, "svg.chart-b"), { height: 230, title: "Communities vs sectors (NMI)", margin: { left: 40, bottom: 36 } });
    if (!isNum(r.nmi)) emptyMessage(b2, "Too few links for communities.");
    else {
      const xb = d3.scaleBand().domain(["observed", "shuffled labels"]).range([0, b2.w]).padding(0.4);
      const yb = d3.scaleLinear().domain([0, 1]).range([b2.h, 0]);
      axes(b2, { x: (l) => xb(l) + xb.bandwidth() / 2, y: yb, xTicks: ["observed", "shuffled labels"], yTicks: [0, 0.25, 0.5, 0.75, 1] });
      b2.plot.append("rect").attr("x", xb("observed")).attr("width", xb.bandwidth()).attr("y", yb(r.nmi))
        .attr("height", yb(0) - yb(r.nmi)).attr("rx", 2).attr("fill", col.s1);
      directLabel(b2.plot, xb("observed") + xb.bandwidth() / 2, yb(r.nmi) - 6, f.num(r.nmi, 2), "middle");
      b2.plot.append("rect").attr("x", xb("shuffled labels")).attr("width", xb.bandwidth()).attr("y", yb(r.nmi_null_mean))
        .attr("height", yb(0) - yb(r.nmi_null_mean)).attr("rx", 2).attr("fill", col.nul);
      b2.plot.append("line").attr("x1", 0).attr("x2", b2.w).attr("y1", yb(r.nmi_null_p95)).attr("y2", yb(r.nmi_null_p95))
        .attr("stroke", col.s2).attr("stroke-width", 2);
      directLabel(b2.plot, b2.w, yb(r.nmi_null_p95) - 6, `shuffled, 95th pct ${f.num(r.nmi_null_p95, 2)}`, "end");
    }
    // (c) community x sector heat map
    const hsvg = q(card, "svg.chart-c");
    if (r.heat) {
      const H = r.heat;
      const narrow = hsvg.parentNode.getBoundingClientRect().width < 520;
      const cc = chart(hsvg, { height: 40 + H.communities.length * 22, title: "Companies per community and sector",
        margin: { left: narrow ? 120 : 170, right: 10, top: 6, bottom: 30 } });
      const xs = d3.scaleBand().domain(H.communities).range([0, cc.w]).padding(0.06);
      const ys = d3.scaleBand().domain(H.sectors).range([0, cc.h]).padding(0.06);
      const mx = d3.max(H.counts.flat());
      const shade = d3.scaleLinear().domain([0, mx]).range([col.surface, col.s1]);
      H.communities.forEach((cm, i) => H.sectors.forEach((s, j) => {
        const v = H.counts[i][j];
        cc.plot.append("rect").attr("x", xs(cm)).attr("y", ys(s)).attr("width", xs.bandwidth()).attr("height", ys.bandwidth())
          .attr("rx", 2).attr("fill", v ? shade(v) : "none").attr("stroke", col.grid)
          .on("mousemove", (e) => showTip(e, `${cm}, ${esc(s)}: ${v} companies`)).on("mouseleave", hideTip);
        if (v) cc.plot.append("text").attr("class", "ticktext").attr("x", xs(cm) + xs.bandwidth() / 2)
          .attr("y", ys(s) + ys.bandwidth() / 2 + 4).attr("text-anchor", "middle")
          .style("fill", v > mx * 0.55 ? col.surface : col.ink2).text(v);
      }));
      cc.plot.selectAll(".catlabel").data(H.sectors).join("text").attr("class", "catlabel").attr("x", -8)
        .attr("y", (s) => ys(s) + ys.bandwidth() / 2 + 4).attr("text-anchor", "end").text((s) => (narrow ? s.replace("Information Technology", "Info. Tech.") : s));
      cc.plot.selectAll(".xt").data(H.communities).join("text").attr("class", "ticktext").attr("x", (cm) => xs(cm) + xs.bandwidth() / 2)
        .attr("y", cc.h + 16).attr("text-anchor", "middle").text((cm) => cm);
    } else {
      emptyMessage(chart(hsvg, { height: 60, title: "" }), "No communities for this event definition.");
    }
    legend(q(card, ".legend"), [{ label: "network", color: col.s1, kind: "bar" }, { label: "random / shuffled (null)", color: col.nul, kind: "bar" }, { label: "null, 95th percentile", color: col.s2 }]);
    readout(card, "links", f.num(r.links));
    readout(card, "cross", f.pct(r.cross_share, 0));
    readout(card, "nmi", isNum(r.nmi) ? f.num(r.nmi, 2) : "n/a");
    readout(card, "comms", isNum(r.n_communities) ? f.num(r.n_communities) : "n/a");
  };

  // 7. prediction ---------------------------------------------------------------
  EXPLORABLES.prediction = (card, d) => {
    const st = {};
    segs(card, st, draw);
    function draw() {
      const col = colors();
      const r = d[mode];
      const key = st.score;
      const narrow = q(card, "svg.chart").parentNode.getBoundingClientRect().width < 520;
      const c = chart(q(card, "svg.chart"), { height: 40 + r.methods.length * 38, title: "2023 prediction by method",
        margin: { left: narrow ? 150 : 220, right: 22, bottom: 40 } });
      // one x-scale across all three scores, so toggling never rescales
      const vals = r.methods.flatMap((m) => ["hit_rate", "portfolio_hit_rate", "hit_rate_day1"].flatMap((k) => [m[k].lo, m[k].hi])).concat([0.5]).filter(isNum);
      const x = d3.scaleLinear().domain(d3.extent(vals)).nice().range([0, c.w]);
      const y = d3.scaleBand().domain(r.methods.map((m) => m.name)).range([0, c.h]).padding(0.4);
      xgrid(c, x, x.ticks(6), d3.format(".0%"), "share predicted in the right direction");
      c.plot.append("line").attr("class", "refline").attr("x1", x(0.5)).attr("x2", x(0.5)).attr("y1", 0).attr("y2", c.h);
      directLabel(c.plot, x(0.5) + 4, c.h - 4, "coin flip").attr("class", "ticktext");
      const kindColor = { network: col.s1, sub: col.s2, baseline: col.muted };
      const kindShape = { network: d3.symbolCircle, sub: d3.symbolDiamond, baseline: d3.symbolSquare };
      c.plot.selectAll(".catlabel").data(r.methods).join("text").attr("class", "catlabel").attr("x", -10)
        .attr("y", (m) => y(m.name) + y.bandwidth() / 2 + 4).attr("text-anchor", "end")
        .text((m) => (narrow && m.name.length > 22 ? m.name.slice(0, 21) + "…" : m.name));
      for (const m of r.methods) {
        const v = m[key], cy = y(m.name) + y.bandwidth() / 2, cl = kindColor[m.kind];
        if (isNum(v.lo) && isNum(v.hi)) c.plot.append("line").attr("x1", x(v.lo)).attr("x2", x(v.hi)).attr("y1", cy).attr("y2", cy)
          .attr("stroke", cl).attr("stroke-width", 2).attr("stroke-linecap", "round");
        marker(c.plot, x(v.mean), cy, cl, 5, kindShape[m.kind]).style("cursor", "help")
          .on("mousemove", (e) => showTip(e, `<b>${esc(m.name)}</b><br>${f.pct(v.mean)} ${ciText(v, (u) => f.pct(u))}<br>${f.num(m.n_events)} events · ${f.num(m.targets, 1)} companies per event`))
          .on("mouseleave", hideTip);
      }
      shapeLegend(q(card, ".legend"), [{ label: "network", color: col.s1, shape: d3.symbolCircle },
        { label: "whole sub-industry", color: col.s2, shape: d3.symbolDiamond },
        { label: "baselines", color: col.muted, shape: d3.symbolSquare }]);
      const best = r.methods.reduce((a, m) => (isNum(m[key].mean) && (!a || m[key].mean > a[key].mean) ? m : a), null);
      const diff = r.network_minus_best[key];
      readout(card, "events", f.num(r.n_events));
      readout(card, "best", best ? `${best.name} (${f.pct(best[key].mean)})` : "n/a");
      readout(card, "netbest", diff ? f.pts(diff.mean) : "n/a", diff ? `vs ${r.best_name} ${ciText(diff, (u) => f.pts(u))}` : "");
    }
    return draw;
  };

  // 8. case studies ----------------------------------------------------------------
  EXPLORABLES.cases = (card, d) => {
    const st = {};
    segs(card, st, draw);
    function draw() {
      const col = colors();
      const cs = d[st.case];
      const s = cs.strip;
      card.querySelectorAll("[data-case-label]").forEach((el) => { el.textContent = cs.label; });
      // panel 1: strip plot
      const a = chart(q(card, "svg.chart-a"), { height: 250, title: "Every company's move in the news direction", margin: { left: 12, right: 12, bottom: 40, top: 22 } });
      if (!s) emptyMessage(a, "n/a");
      else {
        const v = s.points.map((p) => p.v).concat([s.null_p95]);
        const x = d3.scaleLinear().domain(d3.extent(v)).nice().range([0, a.w]);
        const rows = { true: a.h * 0.28, false: a.h * 0.72 };
        xgrid(a, x, x.ticks(5), (u) => f.pp(u, 0), "move over the window, news direction (log)");
        a.plot.append("line").attr("class", "refline").attr("x1", x(s.null_p95)).attr("x2", x(s.null_p95)).attr("y1", -8).attr("y2", a.h);
        directLabel(a.plot, x(s.null_p95) + 4, -10, `random 95% ${f.pp(s.null_p95, 1)}`).attr("class", "ticktext");
        directLabel(a.plot, 0, rows.true - 22, s.sub_industry).attr("fill", col.s2);
        directLabel(a.plot, 0, rows.false - 22, "all other companies");
        const pts = s.points.slice().sort((p1, p2) => p1.member - p2.member);
        for (const p of pts) {
          const jy = (hash(p.t) - 0.5) * 22;
          a.plot.append("circle").attr("cx", x(p.v)).attr("cy", rows[p.member] + jy).attr("r", p.member ? 4.5 : 3.2)
            .attr("fill", p.member ? col.s2 : col.nul).attr("stroke", col.surface).attr("stroke-width", 1)
            .style("cursor", "help")
            .on("mousemove", (e) => showTip(e, `<b>${esc(p.t)}</b>: ${f.pp(p.v, 1)}${p.member ? `<br>${esc(s.sub_industry)}` : ""}`))
            .on("mouseleave", hideTip);
        }
      }
      // panel 2: network prediction
      const md = cs.modes[mode];
      const b = chart(q(card, "svg.chart-b"), { height: 250, title: "Predicted vs actual movers", margin: { left: 46, right: 12, bottom: 40, top: 22 } });
      if (!md || !md.available) {
        emptyMessage(b, "No network prediction for this event definition:");
        b.plot.append("text").attr("class", "emptymsg").attr("x", b.w / 2).attr("y", b.h / 2 + 20).attr("text-anchor", "middle")
          .text(`${cs.candidates.join(", ")} have too few 2021-2022 events.`);
      } else {
        const x = d3.scaleLinear().domain(d3.extent(md.points, (p) => p.x)).nice().range([0, b.w]);
        const y = d3.scaleLinear().domain(d3.extent(md.points, (p) => p.y)).nice().range([b.h, 0]);
        axes(b, { x, y, xTicks: x.ticks(5), yTicks: y.ticks(5), yFormat: (u) => f.pp(u, 0), xTitle: "predicted reaction (z, 2021-22)", yTitle: "actual move" });
        const pts = md.points.slice().sort((p1, p2) => p1.top - p2.top);
        for (const p of pts) {
          b.plot.append("circle").attr("cx", x(p.x)).attr("cy", y(p.y)).attr("r", p.top ? 4.5 : 3)
            .attr("fill", p.top ? col.s1 : col.nul).attr("stroke", col.surface).attr("stroke-width", 1)
            .style("cursor", "help")
            .on("mousemove", (e) => showTip(e, `<b>${esc(p.t)}</b><br>predicted z ${f.num(p.x, 1)} · actual ${f.pp(p.y, 1)}${p.top ? "<br>in the predicted top 10" : ""}`))
            .on("mouseleave", hideTip);
          if (p.top) b.plot.append("text").attr("class", "nodelabel").attr("x", x(p.x) + 6).attr("y", y(p.y) - 5).text(p.t);
        }
      }
      legend(q(card, ".legend"), [{ label: s ? s.sub_industry : "sub-industry", color: col.s2, kind: "dot" },
        { label: "network's predicted top 10", color: col.s1, kind: "dot" }, { label: "other companies", color: col.nul, kind: "dot" }]);
      names(q(card, "ol.names"), s ? s.top.map((t) => ({ label: t.t, value: f.pp(t.v, 1) })) : []);
      readout(card, "subavg", s ? f.pp(s.mean_members, 1) : "n/a");
      readout(card, "p95", s ? f.pp(s.null_p95, 1) : "n/a");
      readout(card, "intop", s ? `${s.members_in_top10} of 10` : "n/a", s ? `random ${f.num(s.expected_top10, 1)}` : "");
      readout(card, "rho", md && md.available ? f.num(md.spearman, 2) : "n/a", md && md.available ? `null 95% ${f.num(md.null_p95, 2)}` : "");
    }
    return draw;
  };

  // 9. spread by news type + words ------------------------------------------------
  EXPLORABLES.spread = (card, d) => () => {
    const col = colors();
    const r = d[mode];
    const a = chart(q(card, "svg.chart-a"), { height: 40 + r.types.length * 28, title: "Share of companies moving, by news type",
      margin: { left: 110, right: 16, bottom: 40, top: 18 } });
    const vals = r.types.flatMap((t) => [t.lo, t.hi]).concat([r.baseline, 0]).filter(isNum);
    const x = d3.scaleLinear().domain([0, d3.max(vals)]).nice().range([0, a.w]);
    const y = d3.scaleBand().domain(r.types.map((t) => t.type)).range([0, a.h]).padding(0.3);
    xgrid(a, x, x.ticks(5), d3.format(".0%"), "companies with |CAR| > 2 sd");
    a.plot.selectAll(".catlabel").data(r.types).join("text").attr("class", "catlabel").attr("x", -8)
      .attr("y", (t) => y(t.type) + y.bandwidth() / 2 + 4).attr("text-anchor", "end").text((t) => t.type.replace("_", " "));
    for (const t of r.types) {
      const cy = y(t.type);
      a.plot.append("rect").attr("x", 0).attr("y", cy).attr("height", y.bandwidth()).attr("width", x(t.mean)).attr("rx", 2)
        .attr("fill", col.s1).style("cursor", "help")
        .on("mousemove", (e) => showTip(e, `<b>${esc(t.type)}</b>: ${f.pct(t.mean)} ${ciText(t, (u) => f.pct(u))}<br>${f.num(t.n)} events`))
        .on("mouseleave", hideTip);
      if (isNum(t.lo) && isNum(t.hi)) a.plot.append("line").attr("x1", x(t.lo)).attr("x2", x(t.hi))
        .attr("y1", cy + y.bandwidth() / 2).attr("y2", cy + y.bandwidth() / 2).attr("stroke", col.ink2).attr("stroke-width", 1);
    }
    a.plot.append("line").attr("x1", x(r.baseline)).attr("x2", x(r.baseline)).attr("y1", -6).attr("y2", a.h)
      .attr("stroke", col.s2).attr("stroke-width", 2);
    directLabel(a.plot, x(r.baseline) + 4, -6, `average day ${f.pct(r.baseline)}`);
    // words
    const b = chart(q(card, "svg.chart-b"), { height: 40 + Math.max(r.words.length, 1) * 15, title: "Distinctive words",
      margin: { left: 96, right: 16, bottom: 40, top: 8 } });
    if (!r.words.length) emptyMessage(b, "Too few headlines.");
    else {
      const ext = d3.max(r.words, (w) => Math.abs(w.z));
      const xw = d3.scaleLinear().domain([-ext, ext]).nice().range([0, b.w]);
      const yw = d3.scaleBand().domain(r.words.map((w) => w.word)).range([0, b.h]).padding(0.18);
      xgrid(b, xw, xw.ticks(5), (u) => u, "log-odds z (right: rippled)");
      [-1.96, 1.96].forEach((v) => b.plot.append("line").attr("class", "refline").attr("x1", xw(v)).attr("x2", xw(v)).attr("y1", 0).attr("y2", b.h));
      b.plot.selectAll("rect").data(r.words).join("rect").attr("x", (w) => Math.min(xw(0), xw(w.z)))
        .attr("width", (w) => Math.abs(xw(w.z) - xw(0))).attr("y", (w) => yw(w.word)).attr("height", yw.bandwidth())
        .attr("fill", (w) => (w.z > 0 ? col.s1 : col.nul));
      b.plot.selectAll(".catlabel").data(r.words).join("text").attr("class", "catlabel").style("font-size", "11px")
        .attr("x", -8).attr("y", (w) => yw(w.word) + yw.bandwidth() / 2 + 4).attr("text-anchor", "end").text((w) => w.word);
    }
    legend(q(card, ".legend"), [{ label: "event days", color: col.s1, kind: "bar" }, { label: "average day", color: col.s2 },
      { label: "words of news that did not ripple", color: col.nul, kind: "bar" }]);
    const top = r.types[0];
    readout(card, "avgday", f.pct(r.baseline));
    readout(card, "toptype", top ? `${top.type.replace("_", " ")} (${f.pct(top.mean)})` : "n/a");
    readout(card, "heads", f.num(r.n_rippled + r.n_not));
  };

  // 10. Nvidia: a ripple story ------------------------------------------------------
  // diverging colour for an abnormal return: red (down) - surface - blue (up), clipped at +-cap
  const arColor = (v, cap = 0.2) => {
    const col = colors();
    if (!isNum(v)) return col.nul;
    const t = Math.max(-1, Math.min(1, v / cap));
    return t >= 0 ? d3.interpolateRgb(col.surface, col.s1)(0.15 + 0.85 * t) : d3.interpolateRgb(col.surface, col.neg)(0.15 + 0.85 * -t);
  };
  const arLegend = (el, cap, label) => {
    if (!el) return;
    const stops = [-1, -0.5, 0, 0.5, 1].map((t) => arColor(t * cap, cap));
    el.insertAdjacentHTML("beforeend", `<span class="key"><span class="ramp" style="background:linear-gradient(90deg,${stops.join(",")})"></span>${esc(label)}: ${f.pp(-cap, 0)} to ${f.pp(cap, 0)}</span>`);
  };
  const GROUP_KIND = { equipment: "up", suppliers: "up", networking: "up", power: "up", customers: "down", competitors: "comp" };
  const kindCol = (k) => { const col = colors(); return k === "up" ? col.s1 : k === "down" ? col.s2 : col.cat[1]; };
  const supMarker = (svg, card, color) => {
    const uid = card.dataset.uid || (card.dataset.uid = "n" + Math.random().toString(36).slice(2, 8));
    svg.append("defs").append("marker").attr("id", `${uid}-sup`).attr("viewBox", "0 -4 8 8").attr("refX", 8)
      .attr("markerWidth", 6).attr("markerHeight", 6).attr("orient", "auto").append("path").attr("d", "M0,-4L8,0L0,4").attr("fill", color);
    return `url(#${uid}-sup)`;
  };

  EXPLORABLES.nvtimeline = (card, d) => {
    const st = {};
    segs(card, st, draw);
    function draw() {
      const col = colors();
      const ev = d.events.map((e) => ({ ...e, t: new Date(e.date) }));
      const a = chart(q(card, "svg.chart-a"), { height: 280, title: "NVDA shock events over time", margin: { left: 50, right: 16, top: 18, bottom: 40 } });
      const x = d3.scaleTime().domain(d3.extent(ev, (e) => e.t)).nice().range([0, a.w]);
      const y = d3.scaleLinear().domain(d3.extent(ev.map((e) => e.ar).concat([0]))).nice().range([a.h, 0]);
      const r = d3.scaleSqrt().domain([0, 14]).range([1.5, 9]);
      axes(a, { x, y, xTicks: x.ticks(a.w < 380 ? 4 : 6), xFormat: d3.timeFormat("%b %Y"), yTicks: y.ticks(5), yFormat: (u) => f.pp(u, 0),
        yTitle: "NVDA abnormal return" });
      a.plot.append("line").attr("class", "refline").attr("x1", 0).attr("x2", a.w).attr("y1", y(0)).attr("y2", y(0));
      for (const e of ev) {
        const wrong = Math.sign(e.finbert) !== e.sign;
        const g = a.plot.append("g").style("cursor", "help")
          .on("mousemove", (evt) => showTip(evt, `<b>${e.date}</b>: NVDA ${f.pp(e.ar, 1)}<br>${e.semis_following} of ${e.semis_total} semiconductors moved the same way<br>FinBERT ${e.finbert >= 0 ? "+" : ""}${f.num(e.finbert, 2)}${wrong ? " (wrong direction)" : ""}<br><i>${esc(e.headline)}</i>`))
          .on("mouseleave", hideTip);
        g.append("circle").attr("cx", x(e.t)).attr("cy", y(e.ar)).attr("r", r(e.semis_following) + 1.5).attr("fill", col.surface);
        g.append("circle").attr("cx", x(e.t)).attr("cy", y(e.ar)).attr("r", r(e.semis_following))
          .attr("fill", e.semis_following > e.semis_total / 2 ? col.s1 : col.nul).attr("fill-opacity", 0.85)
          .attr("stroke", wrong ? col.neg : "none").attr("stroke-width", 2);
      }
      const big = ev.reduce((m, e) => (Math.abs(e.ar) > Math.abs(m.ar) ? e : m), ev[0]);
      directLabel(a.plot, x(big.t) - 12, y(big.ar) + 4, `${d3.timeFormat("%-d %b %Y")(big.t)}: ${f.pp(big.ar, 1)}`, "end");
      legend(q(card, ".legend-a"), [{ label: "most of the 14 semiconductors followed", color: col.s1, kind: "dot" },
        { label: "half or fewer followed", color: col.nul, kind: "dot" }, { label: "FinBERT got the direction wrong", color: col.neg, kind: "ring" }]);
      // follow-rate bars vs random baseline
      const key = st.day === "d01" ? "follow_day01" : "follow_day0";
      const G = d.groups;
      const narrow = q(card, "svg.chart-b").parentNode.getBoundingClientRect().width < 460;
      const b = chart(q(card, "svg.chart-b"), { height: 40 + G.length * 34, title: "Follow rate by group", margin: { left: narrow ? 128 : 160, right: 18, top: 10, bottom: 40 } });
      const xb = d3.scaleLinear().domain([0, 1]).range([0, b.w]);
      const yb = d3.scaleBand().domain(G.map((g) => g.key)).range([0, b.h]).padding(0.32);
      xgrid(b, xb, [0, 0.25, 0.5, 0.75, 1], d3.format(".0%"), "share of members moving with NVDA");
      b.plot.selectAll(".catlabel").data(G).join("text").attr("class", "catlabel").attr("x", -8)
        .attr("y", (g) => yb(g.key) + yb.bandwidth() / 2 + 4).attr("text-anchor", "end").text((g) => `${g.label} (${g.n})`);
      for (const g of G) {
        const s = g.stats[key], rn = g.random[key], y0 = yb(g.key), bh = yb.bandwidth(), cy = y0 + bh / 2;
        b.plot.append("rect").attr("x", xb(rn.lo)).attr("width", xb(rn.hi) - xb(rn.lo)).attr("y", y0 - 3).attr("height", bh + 6)
          .attr("fill", col.nul).attr("fill-opacity", 0.35).attr("rx", 2);
        b.plot.append("rect").attr("x", 0).attr("width", xb(s.mean)).attr("y", y0 + bh * 0.18).attr("height", bh * 0.64).attr("rx", 2)
          .attr("fill", kindCol(GROUP_KIND[g.key])).style("cursor", "help")
          .on("mousemove", (evt) => showTip(evt, `<b>${esc(g.label)}</b>: ${g.members.join(", ")}<br>follow rate ${f.pct(s.mean, 0)} ${ciText(s, (u) => f.pct(u, 0))}<br>random groups of ${g.n}: ${f.pct(rn.mean, 0)} (95% range ${f.pct(rn.lo, 0)} to ${f.pct(rn.hi, 0)})`))
          .on("mouseleave", hideTip);
        b.plot.append("line").attr("x1", xb(s.lo)).attr("x2", xb(s.hi)).attr("y1", cy).attr("y2", cy).attr("stroke", col.ink).attr("stroke-width", 1.5);
        b.plot.append("line").attr("x1", xb(rn.mean)).attr("x2", xb(rn.mean)).attr("y1", y0 - 3).attr("y2", y0 + bh + 3).attr("stroke", col.ink2).attr("stroke-width", 1.5);
      }
      b.plot.append("line").attr("class", "refline").attr("x1", xb(0.5)).attr("x2", xb(0.5)).attr("y1", -6).attr("y2", b.h);
      directLabel(b.plot, xb(0.5) + 4, b.h - 4, "50%").attr("class", "ticktext");
      legend(q(card, ".legend-b"), [{ label: "suppliers / upstream", color: col.s1, kind: "bar" }, { label: "customers", color: col.s2, kind: "bar" },
        { label: "competitors", color: col.cat[1], kind: "bar" }, { label: `random groups (${f.num(d.n_random)}): mean and 95% range`, color: col.nul, kind: "bar" }]);
      const n = d.tldr.n_events;
      readout(card, "events", f.num(n));
      readout(card, "majority", `${d.tldr.n_majority_semis} of ${n}`);
      const eq = G.find((g) => g.key === "equipment").stats[key], cu = G.find((g) => g.key === "customers").stats[key];
      readout(card, "eqfollow", f.pct(eq.mean, 0), ciText(eq, (u) => f.pct(u, 0)));
      readout(card, "cufollow", f.pct(cu.mean, 0), ciText(cu, (u) => f.pct(u, 0)));
    }
    return draw;
  };

  EXPLORABLES.nvego = (card, d) => () => {
    const col = colors();
    const svgEl = q(card, "svg.chart");
    const W0 = Math.max(Math.floor(svgEl.parentNode.getBoundingClientRect().width), 300);
    const c = chart(svgEl, { height: Math.min(Math.max(W0 * 0.92, 380), 640), title: "Nvidia's network, 24 to 26 May 2023", margin: { left: 8, right: 8, top: 8, bottom: 8 } });
    const cx = c.w / 2, cy = c.h / 2, R = Math.min(c.w, c.h) / 2 - 30;
    const nodes = d.ego.nodes.map((n) => ({ ...n }));
    const byId = new Map(nodes.map((n) => [n.id, n]));
    const radius = [R * 0.42, R * 0.72, R * 0.98];
    [0, 1, 2].forEach((k) => {
      const rg = nodes.filter((n) => n.ring === k).sort((a, b) => d3.ascending(a.sub_industry, b.sub_industry) || d3.descending(a.car, b.car));
      const off = k * 0.35;
      rg.forEach((n, i) => { const a = off + (2 * Math.PI * i) / rg.length - Math.PI / 2; n.x = cx + radius[k] * Math.cos(a); n.y = cy + radius[k] * Math.sin(a); });
    });
    const hub = byId.get("NVDA"); hub.x = cx; hub.y = cy;
    const nodeR = (n) => (n.id === "NVDA" ? 17 : n.highlight ? 11 : 7);
    const arrow = supMarker(c.svg, card, col.cat[1]);
    const g = c.plot.append("g");
    const order = { comention: 0, partner: 1, competitor: 2, supplier: 3, reaction: 4 };
    const bend = { comention: 0, reaction: 0, supplier: 0.18, competitor: -0.18, partner: -0.3 };
    const edges = d.ego.edges.filter((e) => byId.has(e.source) && byId.has(e.target)).sort((a, b) => order[a.type] - order[b.type]);
    for (const e of edges) {
      const s = byId.get(e.source), t = byId.get(e.target);
      const dx = t.x - s.x, dy = t.y - s.y, L = Math.hypot(dx, dy) || 1;
      const sx = s.x + (dx / L) * nodeR(s), sy = s.y + (dy / L) * nodeR(s);
      const tx = t.x - (dx / L) * (nodeR(t) + 2), ty = t.y - (dy / L) * (nodeR(t) + 2);
      const k = bend[e.type] * (e.source === "NVDA" ? 1 : -1);
      const mx = (sx + tx) / 2 - dy * k, my = (sy + ty) / 2 + dx * k;
      const p = g.append("path").attr("class", "egoedge").attr("data-s", e.source).attr("data-t", e.target)
        .attr("d", `M${sx},${sy}Q${mx},${my} ${tx},${ty}`).attr("fill", "none");
      if (e.type === "reaction") p.attr("stroke", e.effect >= 0 ? col.s1 : col.neg).attr("stroke-width", 1.2 + Math.min(e.z, 6) * 0.35).attr("stroke-opacity", 0.8);
      else if (e.type === "supplier") p.attr("stroke", col.cat[1]).attr("stroke-width", 1.4).attr("marker-end", arrow);
      else if (e.type === "competitor") p.attr("stroke", col.ink2).attr("stroke-width", 1.4).attr("stroke-dasharray", "5 3");
      else if (e.type === "partner") p.attr("stroke", col.cat[3]).attr("stroke-width", 1.2).attr("stroke-dasharray", "1.5 2.5");
      else p.attr("stroke", col.muted).attr("stroke-width", 0.7).attr("stroke-opacity", 0.55);
    }
    const desc = (e) => (e.type === "reaction" ? `reaction ${e.source} → ${e.target} (2021-22 shock days, ${f.pp(e.effect, 1)}, z ${f.num(e.z, 1)})`
      : e.type === "supplier" ? `${e.source} supplies ${e.target} (${e.n} sentences)` : e.type === "comention" ? `co-mentioned in ${e.n} articles`
        : `${e.type} (${e.n} sentences)`);
    for (const n of nodes) {
      const mine = edges.filter((e) => e.source === n.id || e.target === n.id);
      // hover: light up this company's links, fade the rest
      const nbr = new Set(mine.flatMap((e) => [e.source, e.target]).concat([n.id]));
      const focus = (on) => {
        g.selectAll("path.egoedge").attr("opacity", function () {
          return !on || this.dataset.s === n.id || this.dataset.t === n.id ? 1 : 0.07;
        });
        g.selectAll("g.egonode").attr("opacity", function () { return !on || nbr.has(this.dataset.id) || this.dataset.hl === "1" ? 1 : 0.25; });
      };
      const gn = g.append("g").attr("class", "egonode").attr("data-id", n.id).attr("data-hl", n.highlight ? "1" : "0").attr("transform", `translate(${n.x},${n.y})`).style("cursor", "help")
        .on("mouseenter", () => focus(true))
        .on("mousemove", (evt) => showTip(evt, `<b>${esc(n.name)}</b> (${n.id})<br>${esc(n.sub_industry)}<br>24-26 May: ${isNum(n.car) ? f.pp(n.car, 1) : "no prices"}${n.id === "NVDA" ? "" : "<br>" + mine.map(desc).map(esc).join("<br>")}`))
        .on("mouseleave", () => { hideTip(); focus(false); });
      gn.append("circle").attr("r", nodeR(n) + 2).attr("fill", col.surface);
      gn.append("circle").attr("r", nodeR(n)).attr("fill", arColor(n.car)).attr("stroke", n.highlight ? col.ink : col.base).attr("stroke-width", n.highlight ? 2.5 : 0.8);
      const out = n.id !== "NVDA";
      const ang = Math.atan2(n.y - cy, n.x - cx);
      const lx = out ? Math.cos(ang) * (nodeR(n) + 4) : 0, ly = out ? Math.sin(ang) * (nodeR(n) + 4) + 3.5 : nodeR(n) + 16;
      const strong = n.highlight || n.id === "NVDA";
      gn.append("text").attr("class", "nodelabel").attr("x", lx).attr("y", ly)
        .attr("text-anchor", !out ? "middle" : Math.cos(ang) > 0.25 ? "start" : Math.cos(ang) < -0.25 ? "end" : "middle")
        .style("font-weight", strong ? 700 : null).style("font-size", n.highlight ? "13px" : null).style("fill", strong ? col.ink : null)
        .style("paint-order", "stroke").attr("stroke", col.surface).attr("stroke-width", 3).attr("stroke-linejoin", "round")
        .text(n.highlight && isNum(n.car) ? `${n.id} ${f.pp(n.car, 1)}` : n.id);
    }
    const lg = q(card, ".legend");
    legend(lg, [{ label: "reaction link (2021-22 shock days)", color: col.s1 }, { label: "reaction link, opposite direction", color: col.neg },
      { label: "supplier → customer (arrow)", color: col.cat[1] }, { label: "competitor (dashed)", color: col.ink2 },
      { label: "partner (dotted)", color: col.cat[3] }, { label: "co-mentioned in ≥ 3 articles (top 20)", color: col.muted }]);
    arLegend(lg, 0.2, "node colour = abnormal return, 24-26 May");
    names(q(card, "ol.names"), d.movers.map((m) => ({ label: `${m.name} (${m.ticker})`, value: f.pp(m.car, 1) })));
  };

  EXPLORABLES.nvgroups = (card, d) => {
    const st = {};
    segs(card, st, draw);
    function draw() {
      const col = colors();
      const key = st.day === "d01" ? "signed_day01" : "signed_day0";
      const G = d.groups;
      const narrow = q(card, "svg.chart").parentNode.getBoundingClientRect().width < 520;
      const c = chart(q(card, "svg.chart"), { height: 50 + G.length * 38, title: "Mean move in Nvidia's direction, by group", margin: { left: narrow ? 128 : 170, right: 20, top: 12, bottom: 40 } });
      const vals = G.flatMap((g) => [g.stats[key].lo, g.stats[key].hi, g.random[key].lo, g.random[key].hi]).concat([0]);
      const x = d3.scaleLinear().domain(d3.extent(vals)).nice().range([0, c.w]);
      const y = d3.scaleBand().domain(G.map((g) => g.key)).range([0, c.h]).padding(0.4);
      xgrid(c, x, x.ticks(narrow ? 4 : 6), (u) => f.pp(u, 1), "abnormal return in NVDA's direction, mean of 29 events");
      c.plot.append("line").attr("class", "refline").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 0).attr("y2", c.h);
      c.plot.selectAll(".catlabel").data(G).join("text").attr("class", "catlabel").attr("x", -10)
        .attr("y", (g) => y(g.key) + y.bandwidth() / 2 + 4).attr("text-anchor", "end").text((g) => `${g.label} (${g.n})`);
      for (const g of G) {
        const s = g.stats[key], rn = g.random[key], cy = y(g.key) + y.bandwidth() / 2, cl = kindCol(GROUP_KIND[g.key]);
        c.plot.append("rect").attr("x", x(rn.lo)).attr("width", x(rn.hi) - x(rn.lo)).attr("y", cy - 7).attr("height", 14).attr("rx", 3)
          .attr("fill", col.nul).attr("fill-opacity", 0.35);
        ring(c.plot, x(rn.mean), cy, col.muted, 4);
        c.plot.append("line").attr("x1", x(s.lo)).attr("x2", x(s.hi)).attr("y1", cy).attr("y2", cy).attr("stroke", cl).attr("stroke-width", 2.2).attr("stroke-linecap", "round");
        marker(c.plot, x(s.mean), cy, cl, 5.5).style("cursor", "help")
          .on("mousemove", (evt) => showTip(evt, `<b>${esc(g.label)}</b>: ${g.members.join(", ")}<br>${f.pp(s.mean)} ${ciText(s, (u) => f.pp(u))}<br>random groups of ${g.n}: ${f.pp(rn.mean)} (95% range ${f.pp(rn.lo)} to ${f.pp(rn.hi)})`))
          .on("mouseleave", hideTip);
      }
      legend(q(card, ".legend"), [{ label: "suppliers / upstream", color: col.s1, kind: "dot" }, { label: "customers", color: col.s2, kind: "dot" },
        { label: "competitors", color: col.cat[1], kind: "dot" }, { label: "random groups: mean (ring) and 95% range", color: col.muted, kind: "ring" }]);
      const dd = d.diffs[key];
      const sup = G.find((g) => g.key === "suppliers").stats[key], cu = G.find((g) => g.key === "customers").stats[key];
      readout(card, "sup", f.pp(sup.mean), ciText(sup, (u) => f.pp(u)));
      readout(card, "cus", f.pp(cu.mean), ciText(cu, (u) => f.pp(u)));
      readout(card, "diff", f.pp(dd.mean), ciText(dd, (u) => f.pp(u)));
    }
    return draw;
  };

  EXPLORABLES.nvomicron = (card, d) => () => {
    const col = colors();
    const o = d.omicron;
    const c = chart(q(card, "svg.chart"), { height: 280, title: "Airlines and aerospace in the news text", margin: { left: 10, right: 10, top: 12, bottom: 22 } });
    const pos = { BA: [0.5, 0.08], GE: [0.88, 0.4], RTX: [0.76, 0.9], UAL: [0.24, 0.9], DAL: [0.12, 0.4], LUV: [0.5, 0.55] };
    const nodes = new Map(o.nodes.map((n) => [n.id, { ...n, x: pos[n.id][0] * c.w, y: pos[n.id][1] * c.h }]));
    const arrow = supMarker(c.svg, card, col.cat[1]);
    const nr = 15;
    const bend = { comention: 0, supplier_of: 0.16, competitor: -0.16, partner: -0.28 };
    const E = o.edges.slice().sort((a, b) => (b.type === "comention") - (a.type === "comention"));
    for (const e of E) {
      const s = nodes.get(e.source), t = nodes.get(e.target);
      const dx = t.x - s.x, dy = t.y - s.y, L = Math.hypot(dx, dy) || 1;
      const sx = s.x + (dx / L) * nr, sy = s.y + (dy / L) * nr, tx = t.x - (dx / L) * (nr + 2), ty = t.y - (dy / L) * (nr + 2);
      const k = bend[e.type] || 0, mx = (sx + tx) / 2 - dy * k, my = (sy + ty) / 2 + dx * k;
      const grey = s.no_prices || t.no_prices;
      const p = c.plot.append("path").attr("d", `M${sx},${sy}Q${mx},${my} ${tx},${ty}`).attr("fill", "none").attr("stroke-opacity", grey ? 0.35 : 0.9)
        .style("cursor", "help").on("mousemove", (evt) => showTip(evt, `${e.source} – ${e.target}: ${esc(e.type.replace("_of", ""))}, ${esc(e.detail)}`)).on("mouseleave", hideTip);
      if (e.type === "supplier_of") p.attr("stroke", col.cat[1]).attr("stroke-width", 1.6).attr("marker-end", arrow);
      else if (e.type === "competitor") p.attr("stroke", col.ink2).attr("stroke-width", 1.4).attr("stroke-dasharray", "5 3");
      else if (e.type === "partner") p.attr("stroke", col.cat[3]).attr("stroke-width", 1.3).attr("stroke-dasharray", "1.5 2.5");
      else p.attr("stroke", col.muted).attr("stroke-width", 0.6 + Math.log10(parseInt(e.detail, 10) || 1)).attr("stroke-opacity", grey ? 0.25 : 0.5);
    }
    for (const n of nodes.values()) {
      const gn = c.plot.append("g").attr("transform", `translate(${n.x},${n.y})`).style("cursor", "help")
        .on("mousemove", (evt) => showTip(evt, `<b>${esc(n.name)}</b> (${n.id})<br>${n.no_prices ? "no prices in the data" : `${o.day} abnormal return ${f.pp(n.ar, 1)}`}`)).on("mouseleave", hideTip);
      gn.append("circle").attr("r", nr + 2).attr("fill", col.surface);
      gn.append("circle").attr("r", nr).attr("fill", n.no_prices ? col.surface : arColor(n.ar, 0.07))
        .attr("stroke", n.no_prices ? col.nul : col.base).attr("stroke-dasharray", n.no_prices ? "3 2" : null).attr("stroke-width", 1.2);
      gn.append("text").attr("class", "nodelabel").attr("y", 4).attr("text-anchor", "middle").style("font-weight", 700)
        .style("fill", n.no_prices ? col.muted : col.ink).text(n.id);
      gn.append("text").attr("class", "ticktext").attr("y", nr + 14)
        .style("paint-order", "stroke").attr("stroke", col.surface).attr("stroke-width", 3).attr("stroke-linejoin", "round").attr("text-anchor", "middle").text(n.no_prices ? "no prices" : f.pp(n.ar, 1));
    }
    const lg = q(card, ".legend");
    legend(lg, [{ label: "supplier → customer", color: col.cat[1] }, { label: "competitor (dashed)", color: col.ink2 },
      { label: "partner (dotted)", color: col.cat[3] }, { label: "co-mentioned (width: articles)", color: col.muted }]);
    arLegend(lg, 0.07, `node colour = abnormal return, ${o.day}`);
    names(q(card, "ol.names"), o.gainers.slice(0, 8).map((g) => ({ label: `${g.name} (${g.ticker})`, value: f.pp(g.ar, 1) })));
  };

  // ------------------------------------------------------------ mode switch, boot
  function setMode(m) {
    if (!MODES.includes(m)) return;
    mode = m;
    root.dataset.mode = m;
    try { localStorage.setItem("nr-mode", m); } catch (e) { /* private mode: URL still carries it */ }
    try {
      const u = new URL(window.location.href);
      u.searchParams.set("mode", m);
      window.history.replaceState(null, "", u);
    } catch (e) { /* file:// in some browsers */ }
    document.querySelectorAll("a[data-page]").forEach((a) => a.setAttribute("href", `${a.dataset.page}?mode=${m}${a.dataset.hash || ""}`));
    redrawAll();
  }
  function redrawAll() {
    hideTip();
    for (const d of drawers) {
      try { d(); } catch (e) { console.error("News Ripples: chart failed to draw", e); }
    }
  }
  let resizeTimer = null;
  window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(redrawAll, 150); });

  async function boot() {
    const modeSeg = seg(document.getElementById("mode-seg"), setMode);
    modeSeg.set(mode);
    setMode(mode);
    for (const card of document.querySelectorAll("[data-explorable]")) {
      const name = card.dataset.explorable;
      if (!EXPLORABLES[name]) { console.error(`News Ripples: unknown explorable ${name}`); continue; }
      try {
        const data = await load(`data/${card.dataset.src || name}.json`);
        const draw = EXPLORABLES[name](card, data);
        drawers.push(draw);
        draw();
      } catch (e) {
        console.error(`News Ripples: could not load ${name}`, e);
        card.insertAdjacentHTML("beforeend", '<p class="note">This chart could not load its data. Open the site through a web server (see README).</p>');
      }
    }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
