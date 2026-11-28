import type { OracleBlock } from "./data";

const NS = "http://www.w3.org/2000/svg";

function svg<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number>,
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

/** Predicted vs actual summed task loss for each uniform strategy and the oracle's choice. */
export function renderScatter(root: HTMLElement, o: OracleBlock): void {
  const pts = [
    ...o.points.map((p) => ({ label: p.strategy, x: p.predicted, y: p.actual, chosen: false })),
    { label: "oracle choice", x: o.choice.predicted, y: o.choice.actual, chosen: true },
  ];
  const W = 640;
  const H = 400;
  const m = { top: 24, right: 24, bottom: 56, left: 64 };
  const lo = Math.min(0, ...pts.map((p) => Math.min(p.x, p.y)));
  const hi = Math.ceil(Math.max(...pts.map((p) => Math.max(p.x, p.y))) + 0.5);
  const sx = (v: number): number => m.left + ((v - lo) / (hi - lo)) * (W - m.left - m.right);
  const sy = (v: number): number => H - m.bottom - ((v - lo) / (hi - lo)) * (H - m.top - m.bottom);
  const chart = svg("svg", {
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-labelledby": "scatter-title",
    class: "bars",
  });
  const title = svg("title", { id: "scatter-title" });
  title.textContent = "Predicted versus actual summed task loss for each merge strategy";
  chart.append(title);
  const step = Math.max(1, Math.round((hi - lo) / 6));
  for (let v = Math.ceil(lo); v <= hi; v += step) {
    chart.append(svg("line", { x1: m.left, x2: W - m.right, y1: sy(v), y2: sy(v), class: "grid" }));
    chart.append(svg("line", { x1: sx(v), x2: sx(v), y1: m.top, y2: H - m.bottom, class: "grid" }));
    const ty = svg("text", { x: m.left - 8, y: sy(v) + 4, class: "tick", "text-anchor": "end" });
    ty.textContent = String(v);
    const tx = svg("text", { x: sx(v), y: H - m.bottom + 18, class: "tick", "text-anchor": "middle" });
    tx.textContent = String(v);
    chart.append(ty, tx);
  }
  chart.append(svg("line", { x1: sx(lo), y1: sy(lo), x2: sx(hi), y2: sy(hi), class: "diagonal" }));
  const xt = svg("text", {
    x: (m.left + W - m.right) / 2,
    y: H - 12,
    class: "axis-title",
    "text-anchor": "middle",
  });
  xt.textContent = "Predicted summed task loss (nats per answer token)";
  const yt = svg("text", {
    x: -(m.top + H - m.bottom) / 2,
    y: 18,
    transform: "rotate(-90)",
    class: "axis-title",
    "text-anchor": "middle",
  });
  yt.textContent = "Actual summed task loss";
  chart.append(xt, yt);
  const placed: { x: number; y: number }[] = [];
  for (const p of pts) {
    let ly = sy(p.y) + 4;
    while (placed.some((q) => Math.abs(q.x - sx(p.x)) < 90 && Math.abs(q.y - ly) < 14)) ly += 14;
    placed.push({ x: sx(p.x), y: ly });
    const dot = p.chosen
      ? svg("rect", { x: sx(p.x) - 6, y: sy(p.y) - 6, width: 12, height: 12, class: "pt chosen" })
      : svg("circle", { cx: sx(p.x), cy: sy(p.y), r: 6, class: "pt" });
    const tip = svg("title", {});
    tip.textContent = `${p.label}: predicted ${p.x.toFixed(2)}, actual ${p.y.toFixed(2)}`;
    dot.append(tip);
    const label = svg("text", { x: sx(p.x) + 10, y: ly, class: "value" });
    label.textContent = p.label;
    chart.append(dot, label);
  }
  root.replaceChildren(chart);
}
