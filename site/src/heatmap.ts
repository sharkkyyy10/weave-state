import type { Conflicts, LayerRow } from "./data";
import { degrees, inkOn, pct, ramp, shortLayer } from "./format";

const fmtAngles = (cos: number[]): string =>
  cos.length ? cos.map((c) => `${degrees(c).toFixed(0)}°`).join(", ") : "none (one side only)";

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Record<string, string> = {},
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

function valueCell(value: number): HTMLTableCellElement {
  const bg = ramp(value);
  const td = el("td", { class: "cell", style: `background:${bg};color:${inkOn(bg)}` }, value.toFixed(2));
  return td;
}

export function renderDetails(target: HTMLElement, row: LayerRow, threshold: number): void {
  target.replaceChildren();
  target.append(el("h4", {}, row.layer));
  const dl = el("dl");
  const items: [string, string][] = [
    [
      "Status",
      row.status === "CONFLICT"
        ? "Conflict"
        : row.semantic
          ? "Semantic conflict: clean in weight space, predicted to break behavior"
          : "Merges automatically",
    ],
    [
      "Strategy chosen by auto",
      row.semantic ? `${row.strategy} without profiles, regmean with them` : row.strategy,
    ],
    ["Overlap ω (min of read/write)", `${row.omega.toFixed(3)} (threshold ${threshold})`],
    ["Write-space overlap ω_out", row.omega_out.toFixed(3)],
    ["Read-space overlap ω_in", row.omega_in.toFixed(3)],
    ["Interference ι", row.iota.toFixed(3)],
    ["Forecast ω (gradients, before training)", row.forecast_omega.toFixed(3)],
    [
      "Predicted crosstalk on reverse / arith",
      `${(row.crosstalk_on_reverse ?? 0).toExponential(1)} / ${(row.crosstalk_on_arith ?? 0).toExponential(1)}`,
    ],
    [
      "Measured damage (loss added) reverse / arith",
      `${(row.damage_reverse ?? 0).toFixed(3)} / ${(row.damage_arith ?? 0).toFixed(3)}`,
    ],
    ["Energy orthogonal would discard", pct(row.energy_lost)],
    ["|ΔW| reverse / arith", `${row.norm_reverse.toFixed(2)} / ${row.norm_arith.toFixed(2)}`],
  ];
  for (const [k, v] of items) {
    dl.append(el("dt", {}, k), el("dd", {}, v));
  }
  target.append(dl);
}

export function renderHeatmap(root: HTMLElement, details: HTMLElement, data: Conflicts): void {
  const table = el("table", { class: "heatmap" });
  table.append(
    el(
      "caption",
      {},
      `Per-layer overlap between the reverse and arith adapters (conflict threshold ω ≥ ${data.threshold}).`,
    ),
  );
  const head = el("tr");
  for (const h of ["Layer", "Overlap ω", "Interference ι", "Forecast ω", "Status"])
    head.append(el("th", { scope: "col" }, h));
  const thead = el("thead");
  thead.append(head);
  table.append(thead);
  const body = el("tbody");
  const tip = el("div", { class: "tooltip", role: "tooltip", id: "heatmap-tip", hidden: "" });
  root.replaceChildren(table, tip);
  const select = (button: HTMLButtonElement, row: LayerRow): void => {
    for (const b of root.querySelectorAll<HTMLButtonElement>("button[aria-pressed]")) {
      b.setAttribute("aria-pressed", "false");
    }
    button.setAttribute("aria-pressed", "true");
    renderDetails(details, row, data.threshold);
    details.hidden = false;
  };
  for (const row of data.layers) {
    const tr = el("tr", { "data-layer": row.layer });
    const th = el("th", { scope: "row" });
    const button = el("button", {
      type: "button",
      "aria-pressed": "false",
      "aria-describedby": "heatmap-tip",
    });
    button.textContent = shortLayer(row.layer);
    button.addEventListener("click", () => select(button, row));
    th.append(button);
    const label = row.status === "CONFLICT" ? "CONFLICT" : row.semantic ? "SEMANTIC" : row.status;
    const kind = row.status === "CONFLICT" ? "conflict" : row.semantic ? "semantic" : "auto";
    const status = el("td", { class: `status status-${kind}` });
    status.append(el("span", { class: "dot", "aria-hidden": "true" }), document.createTextNode(label));
    tr.append(th, valueCell(row.omega), valueCell(row.iota), valueCell(row.forecast_omega), status);
    const show = (): void => {
      tip.textContent = `${row.layer} · write angles ${fmtAngles(row.cos_out)} · read angles ${fmtAngles(row.cos_in)}`;
      tip.hidden = false;
      const r = tr.getBoundingClientRect();
      const host = root.getBoundingClientRect();
      tip.style.top = `${r.bottom - host.top + 4}px`;
    };
    const hide = (): void => {
      tip.hidden = true;
    };
    tr.addEventListener("mouseenter", show);
    tr.addEventListener("mouseleave", hide);
    button.addEventListener("focus", show);
    button.addEventListener("blur", hide);
    body.append(tr);
  }
  table.append(body);
}
