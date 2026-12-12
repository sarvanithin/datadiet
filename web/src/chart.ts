// Learning-curve chart: accuracy vs share of the training pool used, mean and 95% CI band.

import { el, pct } from "./format";
import type { CurvePoint } from "./types";

const NS = "http://www.w3.org/2000/svg";

export interface Series {
  key: string;
  label: string;
  cssVar: string;
  points: CurvePoint[];
}

function svg<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>): SVGElementTagNameMap[K] {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

export function learningCurve(host: HTMLElement, series: Series[], fullData: number, caption: string): void {
  host.replaceChildren();
  const narrow = host.clientWidth > 0 && host.clientWidth < 600;
  const W = narrow ? Math.max(320, host.clientWidth) : 720;
  const H = narrow ? 300 : 380;
  const m = { top: 20, right: narrow ? 74 : 104, bottom: 48, left: narrow ? 44 : 56 };
  const iw = W - m.left - m.right;
  const ih = H - m.top - m.bottom;
  const all = series.flatMap((s) => s.points);
  const xs = all.map((p) => p.train_fraction);
  const lo = Math.min(...all.map((p) => p.accuracy.mean - p.accuracy.ci95), fullData);
  const hi = Math.max(...all.map((p) => p.accuracy.mean + p.accuracy.ci95), fullData);
  const pad = (hi - lo) * 0.08 || 0.01;
  const y0 = lo - pad;
  const y1 = hi + pad;
  const xMin = Math.min(...xs) * 0.9;
  const xMax = 1.0;
  const x = (f: number) => m.left + ((Math.log(f) - Math.log(xMin)) / (Math.log(xMax) - Math.log(xMin))) * iw;
  const y = (a: number) => m.top + (1 - (a - y0) / (y1 - y0)) * ih;

  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": caption, class: "curve" });

  // y grid + ticks
  const step = (y1 - y0) / 5 > 0.02 ? 0.05 : (y1 - y0) / 5 > 0.01 ? 0.02 : 0.01;
  for (let t = Math.ceil(y0 / step) * step; t <= y1 + 1e-9; t += step) {
    root.append(svg("line", { x1: m.left, x2: m.left + iw, y1: y(t), y2: y(t), class: "grid" }));
    const lbl = svg("text", { x: m.left - 10, y: y(t) + 4, class: "tick", "text-anchor": "end" });
    lbl.textContent = pct(t, 0);
    root.append(lbl);
  }
  for (const t of [0.05, 0.1, 0.25, 0.5, 1.0]) {
    if (t < xMin) continue;
    const lbl = svg("text", { x: x(t), y: m.top + ih + 22, class: "tick", "text-anchor": "middle" });
    lbl.textContent = pct(t, 0);
    root.append(lbl);
  }
  const xl = svg("text", { x: m.left + iw / 2, y: H - 6, class: "axis-label", "text-anchor": "middle" });
  xl.textContent = "Share of the training pool used (log scale)";
  root.append(xl);

  // full-data reference
  root.append(svg("line", { x1: m.left, x2: m.left + iw, y1: y(fullData), y2: y(fullData), class: "ref" }));

  const labelYs: number[] = [];
  for (const s of series) {
    const pts = [...s.points].sort((a, b) => a.train_fraction - b.train_fraction);
    const upper = pts.map((p) => `${x(p.train_fraction)},${y(p.accuracy.mean + p.accuracy.ci95)}`);
    const lower = pts.map((p) => `${x(p.train_fraction)},${y(p.accuracy.mean - p.accuracy.ci95)}`).reverse();
    root.append(svg("polygon", { points: [...upper, ...lower].join(" "), class: "band", style: `fill: var(${s.cssVar})` }));
    root.append(
      svg("polyline", {
        points: pts.map((p) => `${x(p.train_fraction)},${y(p.accuracy.mean)}`).join(" "),
        class: "line",
        style: `stroke: var(${s.cssVar})`,
      }),
    );
    for (const p of pts)
      root.append(svg("circle", { cx: x(p.train_fraction), cy: y(p.accuracy.mean), r: 4, class: "dot", style: `fill: var(${s.cssVar})` }));
    const last = pts[pts.length - 1];
    labelYs.push(y(last.accuracy.mean));
  }
  // direct labels at line ends, nudged apart
  const order = labelYs.map((v, i) => [v, i] as const).sort((a, b) => a[0] - b[0]);
  for (let k = 1; k < order.length; k++) if (order[k][0] - order[k - 1][0] < 16) order[k] = [order[k - 1][0] + 16, order[k][1]];
  for (const [ly, i] of order) {
    const s = series[i];
    const last = [...s.points].sort((a, b) => a.train_fraction - b.train_fraction).at(-1)!;
    const t = svg("text", { x: x(last.train_fraction) + 10, y: ly + 4, class: "end-label" });
    t.textContent = s.label;
    root.append(t);
  }

  // hover layer
  const cross = svg("line", { y1: m.top, y2: m.top + ih, class: "cross", visibility: "hidden" });
  root.append(cross);
  const tip = el("div", { class: "tip", role: "status" });
  tip.hidden = true;
  const budgets = Array.from(new Set(all.map((p) => p.budget))).sort((a, b) => a - b);
  const hit = svg("rect", { x: m.left, y: m.top, width: iw, height: ih, fill: "transparent" });
  const show = (clientX: number) => {
    const box = root.getBoundingClientRect();
    const px = ((clientX - box.left) / box.width) * W;
    let best = budgets[0];
    let bestD = Infinity;
    for (const b of budgets) {
      const p = series[0].points.find((q) => q.budget === b) ?? series[1]?.points.find((q) => q.budget === b);
      if (!p) continue;
      const d = Math.abs(x(p.train_fraction) - px);
      if (d < bestD) [best, bestD] = [b, d];
    }
    const rows = series
      .map((s) => ({ s, p: s.points.find((q) => q.budget === best) }))
      .filter((r): r is { s: Series; p: CurvePoint } => !!r.p);
    const cx = x(rows[0].p.train_fraction);
    cross.setAttribute("x1", String(cx));
    cross.setAttribute("x2", String(cx));
    cross.setAttribute("visibility", "visible");
    tip.replaceChildren(
      el("strong", {}, `Budget ${pct(best, 0)} of the pool`),
      ...rows.map(({ s, p }) =>
        el(
          "div",
          { class: "tip-row" },
          el("span", { class: "swatch", style: `background: var(${s.cssVar})` }),
          `${s.label}: ${pct(p.accuracy.mean, 2)} ± ${pct(p.accuracy.ci95, 2)}`,
          el("span", { class: "tip-n" }, ` (${Math.round(p.n_train).toLocaleString("en-US")} rows)`),
        ),
      ),
    );
    tip.hidden = false;
    const leftPct = (cx / W) * 100;
    tip.style.left = `${Math.min(Math.max(leftPct, 18), 70)}%`;
  };
  hit.addEventListener("pointermove", (e) => show(e.clientX));
  hit.addEventListener("pointerdown", (e) => show(e.clientX));
  hit.addEventListener("pointerleave", () => {
    tip.hidden = true;
    cross.setAttribute("visibility", "hidden");
  });
  root.append(hit);

  const legend = el(
    "div",
    { class: "legend" },
    ...series.map((s) => el("span", {}, el("span", { class: "swatch", style: `background: var(${s.cssVar})` }), s.label)),
    el("span", {}, el("span", { class: "swatch band-swatch" }), "shaded: 95% CI over seeds"),
    el("span", {}, el("span", { class: "ref-swatch" }), `dashed: all rows, ${pct(fullData)}`),
  );
  host.append(legend, el("div", { class: "chart-wrap" }, root, tip));
}
