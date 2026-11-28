import "@fontsource/literata/400.css";
import "@fontsource/literata/600.css";
import "@fontsource/ibm-plex-sans/400.css";
import "@fontsource/ibm-plex-sans/600.css";
import "./styles.css";
import { renderBars } from "./bars";
import type { Conflicts, Experiment } from "./data";
import { loadJson } from "./data";
import { pct } from "./format";
import { renderHeatmap } from "./heatmap";
import { applyMotion } from "./motion";

applyMotion(document.documentElement, window.matchMedia("(prefers-reduced-motion: reduce)"));

function byId(id: string): HTMLElement {
  const node = document.getElementById(id);
  if (!node) throw new Error(`#${id} missing`);
  return node;
}

function fail(id: string, err: unknown): void {
  byId(id).textContent = `Could not load results (${err instanceof Error ? err.message : String(err)}).`;
}

loadJson<Conflicts>("/data/conflicts.json")
  .then((c) => renderHeatmap(byId("heatmap"), byId("layer-details"), c))
  .catch((e: unknown) => fail("heatmap", e));

loadJson<Experiment>("/data/experiment.json")
  .then((exp) => {
    const rows = Object.fromEntries(exp.strategies.map((s) => [s.name, s]));
    const auto = rows.auto;
    const naive = rows.sum;
    if (auto && naive) {
      byId("headline").textContent =
        `Merged reverse + arith: retained ${pct(auto.retained.reverse)} / ${pct(auto.retained.arith)} of ` +
        `single-task accuracy with auto vs ${pct(naive.retained.reverse)} / ${pct(naive.retained.arith)} with naive sum.`;
    }
    byId("n-eval").textContent = String(exp.config.eval_batches * exp.config.eval_batch_size);
    renderBars(byId("bars"), exp);
  })
  .catch((e: unknown) => fail("bars", e));

fetch("/data/walkthrough.txt")
  .then((r) => (r.ok ? r.text() : Promise.reject(new Error(`HTTP ${r.status}`))))
  .then((t) => {
    byId("terminal").textContent = t;
  })
  .catch((e: unknown) => fail("terminal", e));
