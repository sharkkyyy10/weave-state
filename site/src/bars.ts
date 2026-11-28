import type { Experiment, Task } from "./data";
import { TASKS } from "./data";
import { pct, ticks } from "./format";

const SERIES: Record<Task, { color: string; label: string }> = {
  reverse: { color: "#3F5BB0", label: "T1 reverse" },
  arith: { color: "#C4473A", label: "T2 arith" },
};
const NS = "http://www.w3.org/2000/svg";

function svg<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number>,
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

interface Group {
  name: string;
  acc: Record<Task, number>;
}

export function groups(exp: Experiment): Group[] {
  const alone: Group = {
    name: "alone",
    acc: { reverse: exp.single.reverse.reverse.acc, arith: exp.single.arith.arith.acc },
  };
  return [alone, ...exp.strategies.map((s) => ({ name: s.name, acc: s.acc }))];
}

/** Bar with a 4px rounded data end and a square baseline. */
function barPath(x: number, y: number, w: number, h: number): string {
  const r = Math.min(4, h, w / 2);
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
}

export function renderBars(root: HTMLElement, exp: Experiment, hide: readonly string[] = []): void {
  const data = groups(exp).filter((g) => !hide.includes(g.name));
  const W = 720;
  const H = 320;
  const m = { top: 24, right: 16, bottom: 56, left: 56 };
  const iw = W - m.left - m.right;
  const ih = H - m.top - m.bottom;
  const band = iw / data.length;
  const barW = Math.min(24, (band - 24) / 2);
  const y = (v: number): number => m.top + ih * (1 - v);
  const chart = svg("svg", {
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-labelledby": "bars-title",
    class: "bars",
  });
  const title = svg("title", { id: "bars-title" });
  title.textContent = "Exact-match accuracy of each task, alone and after each merge strategy";
  chart.append(title);
  for (const t of ticks(1)) {
    chart.append(svg("line", { x1: m.left, x2: W - m.right, y1: y(t), y2: y(t), class: "grid" }));
    const label = svg("text", { x: m.left - 8, y: y(t) + 4, class: "tick", "text-anchor": "end" });
    label.textContent = `${Math.round(t * 100)}%`;
    chart.append(label);
  }
  const yTitle = svg("text", {
    x: -(m.top + ih / 2),
    y: 16,
    transform: "rotate(-90)",
    class: "axis-title",
    "text-anchor": "middle",
  });
  yTitle.textContent = "Exact-match accuracy (%)";
  chart.append(yTitle);
  const xTitle = svg("text", { x: m.left + iw / 2, y: H - 8, class: "axis-title", "text-anchor": "middle" });
  xTitle.textContent = "Adapter alone, then merge strategy";
  chart.append(xTitle);
  const tip = document.createElement("div");
  tip.className = "tooltip";
  tip.hidden = true;
  data.forEach((g, i) => {
    const cx = m.left + band * i + band / 2;
    const name = svg("text", { x: cx, y: m.top + ih + 20, class: "tick", "text-anchor": "middle" });
    name.textContent = g.name;
    chart.append(name);
    TASKS.forEach((task, j) => {
      const v = g.acc[task];
      const x = cx - barW - 1 + j * (barW + 2);
      const h = Math.max(0.5, ih * v);
      const bar = svg("path", {
        d: barPath(x, y(v) - (h === 0.5 ? 0.5 : 0), barW, h),
        fill: SERIES[task].color,
      });
      const hit = svg("rect", {
        x: x - 2,
        y: m.top,
        width: barW + 4,
        height: ih,
        class: "hit",
        "data-strategy": g.name,
        "data-task": task,
      });
      const show = (): void => {
        tip.textContent = `${g.name} · ${SERIES[task].label}: ${pct(v)}`;
        tip.hidden = false;
        tip.style.left = `${(x / W) * 100}%`;
        tip.style.top = `${(y(v) / H) * 100}%`;
      };
      hit.addEventListener("mouseenter", show);
      hit.addEventListener("mouseleave", () => {
        tip.hidden = true;
      });
      chart.append(bar, hit);
      if (i === 0 || g.name === "auto") {
        const label = svg("text", { x: x + barW / 2, y: y(v) - 6, class: "value", "text-anchor": "middle" });
        label.textContent = `${Math.round(v * 100)}`;
        chart.append(label);
      }
    });
  });
  const legend = document.createElement("ul");
  legend.className = "legend";
  for (const task of TASKS) {
    const li = document.createElement("li");
    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.background = SERIES[task].color;
    li.append(sw, document.createTextNode(SERIES[task].label));
    legend.append(li);
  }
  const wrap = document.createElement("div");
  wrap.className = "chart-wrap";
  wrap.append(chart, tip);
  const table = document.createElement("table");
  table.className = "data-table";
  table.innerHTML = "<caption>Accuracy and retention by strategy</caption>";
  const head = table.createTHead().insertRow();
  for (const h of ["Strategy", "Reverse acc", "Arith acc", "Retained (reverse / arith)"]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = h;
    head.append(th);
  }
  const body = table.createTBody();
  for (const s of exp.strategies.filter((x) => !hide.includes(x.name))) {
    const r = body.insertRow();
    for (const v of [
      s.name,
      pct(s.acc.reverse),
      pct(s.acc.arith),
      `${pct(s.retained.reverse)} / ${pct(s.retained.arith)}`,
    ]) {
      r.insertCell().textContent = v;
    }
  }
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = "Show the numbers as a table";
  details.append(summary, table);
  root.replaceChildren(legend, wrap, details);
}
