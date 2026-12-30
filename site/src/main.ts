import "@fontsource/literata/400.css";
import "@fontsource/literata/600.css";
import "@fontsource/ibm-plex-sans/400.css";
import "@fontsource/ibm-plex-sans/600.css";
import "./styles.css";
import { renderBars } from "./bars";
import type { Conflicts, Experiment, Seeds, Spread } from "./data";
import { loadJson } from "./data";
import { pct } from "./format";
import { renderHeatmap } from "./heatmap";
import { applyMotion } from "./motion";
import { renderScatter } from "./scatter";
import { renderSemantic } from "./semantic";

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
    const moonshot =
      Boolean(exp.oracle?.flag_on) || new URLSearchParams(location.search).get("moonshot") === "1";
    renderBars(byId("bars"), exp, moonshot ? [] : ["oracle"]);
    if (exp.oracle && moonshot) {
      const o = exp.oracle;
      byId("oracle").hidden = false;
      renderScatter(byId("scatter"), o);
      byId("oracle-facts").textContent =
        `Runtime ${o.runtime_s.toFixed(1)} s (target < 30 s). Chosen merge vs best uniform strategy (${o.best_uniform.name}): ` +
        `${o.gap_vs_best_uniform >= 0 ? "+" : ""}${pct(o.gap_vs_best_uniform)} loss (target within 2%). ` +
        `Rank correlation of predicted and actual losses: ${o.spearman.toFixed(2)} (target ≥ 0.7). ` +
        `Acceptance ${o.acceptance_met ? "met" : "not met"}, so the oracle is ${o.flag_on ? "on" : "off"} by default.` +
        (o.confirmation.fell_back_to_reference
          ? " Its one confirming evaluation rejected the choice and fell back to the naive sum."
          : "");
    }
    if (exp.semantic) {
      const sm = exp.semantic;
      const regmean = rows.regmean;
      renderSemantic(byId("semantic-chart"), sm);
      const seedOf = exp.seeds.base;
      const regmeanText = regmean
        ? ` RegMean with its balance chosen on probe batches (${sm.balance.chosen.toFixed(1)}) keeps ${pct(regmean.acc.reverse)} / ${pct(regmean.acc.arith)} in this seed, with no retraining.`
        : "";
      byId("semantic-facts").textContent =
        `The chart is seed ${seedOf}: ${sm.points.length} (layer, task) pairs, crosstalk Spearman ${sm.spearman_crosstalk_vs_damage.toFixed(2)}.` +
        regmeanText;
      loadJson<Seeds>("/data/seeds.json")
        .then((sw) => {
          const s = sw.summary;
          const r = (x: Spread, f: (v: number) => string) => `${f(x.min)} to ${f(x.max)} (mean ${f(x.mean)})`;
          const two = (v: number) => v.toFixed(2);
          byId("semantic-seeds").textContent =
            `Over ${sw.seeds.length} seeds, crosstalk ranks the measured damage with Spearman ${r(s.spearman_crosstalk_vs_damage, two)}; ` +
            `weight-space overlap ω scores ${r(s.spearman_omega_vs_damage, two)}, which is uninformative. ` +
            `The flagged layers' share of the damage swings from ${pct(s.flagged_damage_share.min)} to ${pct(s.flagged_damage_share.max)}. ` +
            `RegMean's worst task beats the leased merge's in ${s.regmean_beats_leased_worst_task} of ${sw.seeds.length} seeds.`;
        })
        .catch(() => {
          byId("semantic-seeds").textContent = "Seed sweep unavailable.";
        });
    }
    const lease = exp.leases;
    const leasedRow = rows.leased;
    if (lease && leasedRow) {
      byId("lease-omega").textContent =
        `ω = ${lease.max_merged_omega.toExponential(0)} (blocks disjoint to ${lease.max_cross_gram.toExponential(0)})`;
      byId("lease-acc").textContent =
        `${pct(leasedRow.acc.reverse)} / ${pct(leasedRow.acc.arith)} (naive sum: ${naive ? `${pct(naive.acc.reverse)} / ${pct(naive.acc.arith)}` : "—"})`;
      byId("lease-kept").textContent =
        `${pct(lease.retained.reverse)} / ${pct(lease.retained.arith)} of ${pct(lease.single.reverse)} / ${pct(lease.single.arith)}`;
      byId("lease-target").textContent =
        `keep ≥ ${pct(lease.target_retention, 0)}: ${lease.target_met ? "met" : "not met"}`;
    }
    if (exp.forecast) {
      byId("lease-note").textContent =
        `Forecast from ${exp.forecast.probe_batches} probe batches per task, before training: rank correlation with the measured per-layer overlap ${exp.forecast.spearman_vs_measured_omega.toFixed(2)}. It predicts rising read-and-write sharing in deeper blocks, which is what limits leased merges here.`;
    }
  })
  .catch((e: unknown) => fail("bars", e));

fetch("/data/walkthrough.txt")
  .then((r) => (r.ok ? r.text() : Promise.reject(new Error(`HTTP ${r.status}`))))
  .then((t) => {
    byId("terminal").textContent = t;
  })
  .catch((e: unknown) => fail("terminal", e));
