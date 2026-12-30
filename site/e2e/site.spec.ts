import { expect, test } from "@playwright/test";

test("heatmap renders from conflicts.json and a click opens the layer details", async ({ page }) => {
  const data = await (await page.request.get("/data/conflicts.json")).json();
  await page.goto("/");
  const rows = page.locator(".heatmap tbody tr");
  await expect(rows).toHaveCount(data.layers.length);
  const details = page.locator("#layer-details");
  await expect(details).toBeHidden();
  const first = data.layers[0];
  await page.locator(`.heatmap tr[data-layer="${first.layer}"] button`).click();
  await expect(details).toBeVisible();
  await expect(details).toContainText(first.layer);
  await expect(details).toContainText(first.strategy);
  await expect(page.locator(`.heatmap tr[data-layer="${first.layer}"] button`)).toHaveAttribute(
    "aria-pressed",
    "true",
  );
});

test("hovering a layer shows its principal angles", async ({ page }) => {
  await page.goto("/");
  await page.locator(".heatmap tbody tr").first().hover();
  await expect(page.locator("#heatmap-tip")).toBeVisible();
  await expect(page.locator("#heatmap-tip")).toContainText("angles");
});

test("results chart and headline come from experiment.json", async ({ page }) => {
  const exp = await (await page.request.get("/data/experiment.json")).json();
  await page.goto("/");
  await expect(page.locator("#bars svg.bars")).toBeVisible();
  // one hit target per (group, task): the "alone" group plus every surfaced strategy
  const shown = exp.strategies.filter((s: { name: string }) => s.name !== "oracle" || exp.oracle.flag_on);
  await expect(page.locator("#bars .hit")).toHaveCount((shown.length + 1) * 2);
  const auto = exp.strategies.find((s: { name: string }) => s.name === "auto");
  await expect(page.locator("#headline")).toContainText(`${(auto.retained.reverse * 100).toFixed(1)}%`);
});

test("walkthrough shows a real weave merge", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator("#terminal")).toContainText("$ weave merge arith");
});

test("layout holds at 360px wide", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 800 });
  await page.goto("/");
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
});

test("lease facts are filled from experiment.json, including whether the target was met", async ({
  page,
}) => {
  const exp = await (await page.request.get("/data/experiment.json")).json();
  await page.goto("/");
  await expect(page.locator("#lease-target")).toContainText(exp.leases.target_met ? "met" : "not met");
  await expect(page.locator("#lease-kept")).toContainText(
    `${(exp.leases.retained.reverse * 100).toFixed(1)}%`,
  );
});

test("the oracle follows the moonshot flag and its scatter renders on request", async ({ page }) => {
  const exp = await (await page.request.get("/data/experiment.json")).json();
  await page.goto("/");
  if (exp.oracle.flag_on) await expect(page.locator("#oracle")).toBeVisible();
  else await expect(page.locator("#oracle")).toBeHidden();
  await page.goto("/?moonshot=1");
  await expect(page.locator("#oracle")).toBeVisible();
  await expect(page.locator("#scatter circle.pt")).toHaveCount(exp.oracle.points.length);
  await expect(page.locator("#oracle-facts")).toContainText(exp.oracle.acceptance_met ? "met" : "not met");
});

test("semantic conflicts: scatter and facts come from experiment.json, flagged layers are marked", async ({
  page,
}) => {
  const exp = await (await page.request.get("/data/experiment.json")).json();
  const conflicts = await (await page.request.get("/data/conflicts.json")).json();
  await page.goto("/");
  const sm = exp.semantic;
  await expect(page.locator("#semantic-chart rect.pt")).toHaveCount(
    sm.points.filter((p: { layer: string }) => sm.flagged.includes(p.layer)).length,
  );
  await expect(page.locator("#semantic-facts")).toContainText(sm.spearman_crosstalk_vs_damage.toFixed(2));
  const sw = await (await page.request.get("/data/seeds.json")).json();
  const ct = sw.summary.spearman_crosstalk_vs_damage;
  await expect(page.locator("#semantic-seeds")).toContainText(`${ct.min.toFixed(2)} to ${ct.max.toFixed(2)}`);
  await expect(page.locator("#semantic-seeds")).toContainText(`Over ${sw.seeds.length} seeds`);
  const flagged = conflicts.layers.filter((l: { semantic: boolean }) => l.semantic).length;
  await expect(page.locator(".heatmap td.status-semantic")).toHaveCount(flagged);
});
