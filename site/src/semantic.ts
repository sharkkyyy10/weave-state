import type { SemanticBlock } from "./data";

const NS = "http://www.w3.org/2000/svg";

function svg<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number>,
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

/** Predicted crosstalk (log scale) against measured single-layer damage, one point per (layer, task). */
export function renderSemantic(root: HTMLElement, s: SemanticBlock): void {
  const pts = s.points.map((p) => ({
    ...p,
    x: Math.log10(Math.max(p.predicted, 1e-12)),
    flagged: s.flagged.includes(p.layer),
  }));
  const W = 640;
  const H = 380;
  const m = { top: 20, right: 24, bottom: 56, left: 64 };
  const xs = pts.map((p) => p.x);
  const x0 = Math.floor(Math.min(...xs));
  const x1 = Math.ceil(Math.max(...xs));
  const yMax = Math.max(0.05, ...pts.map((p) => p.damage)) * 1.1;
  const yMin = Math.min(0, ...pts.map((p) => p.damage));
  const sx = (v: number): number => m.left + ((v - x0) / Math.max(1e-9, x1 - x0)) * (W - m.left - m.right);
  const sy = (v: number): number => H - m.bottom - ((v - yMin) / (yMax - yMin)) * (H - m.top - m.bottom);
  const chart = svg("svg", {
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-labelledby": "sem-title",
    class: "bars",
  });
  const title = svg("title", { id: "sem-title" });
  title.textContent =
    "Predicted crosstalk from behavior profiles versus measured loss damage, per layer and task";
  chart.append(title);
  for (let e = x0; e <= x1; e++) {
    chart.append(svg("line", { x1: sx(e), x2: sx(e), y1: m.top, y2: H - m.bottom, class: "grid" }));
    const t = svg("text", { x: sx(e), y: H - m.bottom + 18, class: "tick", "text-anchor": "middle" });
    t.textContent = `1e${e}`;
    chart.append(t);
  }
  const step = yMax > 0.4 ? 0.1 : 0.05;
  for (let v = 0; v <= yMax; v += step) {
    chart.append(svg("line", { x1: m.left, x2: W - m.right, y1: sy(v), y2: sy(v), class: "grid" }));
    const t = svg("text", { x: m.left - 8, y: sy(v) + 4, class: "tick", "text-anchor": "end" });
    t.textContent = v.toFixed(2);
    chart.append(t);
  }
  const xt = svg("text", {
    x: (m.left + W - m.right) / 2,
    y: H - 12,
    class: "axis-title",
    "text-anchor": "middle",
  });
  xt.textContent = "Predicted crosstalk ½·tr(G δW A δWᵀ), log scale";
  const yt = svg("text", {
    x: -(m.top + H - m.bottom) / 2,
    y: 18,
    transform: "rotate(-90)",
    class: "axis-title",
    "text-anchor": "middle",
  });
  yt.textContent = "Measured damage (nats per answer token)";
  chart.append(xt, yt);
  for (const p of pts) {
    const dot = p.flagged
      ? svg("rect", { x: sx(p.x) - 6, y: sy(p.damage) - 6, width: 12, height: 12, class: "pt chosen" })
      : svg("circle", { cx: sx(p.x), cy: sy(p.damage), r: 6, class: "pt" });
    const tip = svg("title", {});
    tip.textContent = `${p.layer}, damage to ${p.task}: predicted ${p.predicted.toExponential(2)}, measured ${p.damage.toFixed(3)}${p.flagged ? " (flagged SEMANTIC)" : ""}`;
    dot.append(tip);
    chart.append(dot);
  }
  root.replaceChildren(chart);
}
