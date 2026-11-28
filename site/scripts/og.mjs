// Render the 1200x630 Open Graph card to public/og.png with the Playwright browser.
// Run with `npm run og` after the experiment; the PNG is committed as a designed asset.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const here = dirname(fileURLToPath(import.meta.url));
const font = (p) => readFileSync(join(here, "..", "node_modules", p)).toString("base64");
const literata = font("@fontsource/literata/files/literata-latin-600-normal.woff2");
const plex = font("@fontsource/ibm-plex-sans/files/ibm-plex-sans-latin-400-normal.woff2");

const conflicts = JSON.parse(readFileSync(join(here, "..", "public", "data", "conflicts.json"), "utf8"));
const maxOmega = Math.max(...conflicts.layers.map((l) => l.omega));
const html = `<!doctype html><html><head><style>
@font-face{font-family:L;src:url(data:font/woff2;base64,${literata})}
@font-face{font-family:P;src:url(data:font/woff2;base64,${plex})}
body{margin:0;width:1200px;height:630px;background:#F6F1E7;color:#1F2440;font-family:P;overflow:hidden;position:relative}
svg{position:absolute;left:0;top:380px}
.c{position:absolute;left:88px;top:88px;right:88px}
.k{color:#9E3428;letter-spacing:.14em;text-transform:uppercase;font-size:24px}
h1{font-family:L;font-weight:600;font-size:72px;line-height:1.08;margin:20px 0;color:#2B3A67}
p{font-size:28px;color:#4A4F66;margin:0}
</style></head><body>
<svg width="1200" height="250" viewBox="0 0 1200 250"><path d="M0,60 C150,60 225,190 375,190 S600,60 750,125 S975,125 1200,125" fill="none" stroke="#3F5BB0" stroke-width="18" stroke-linecap="round"/><path d="M0,190 C150,190 225,60 375,60 S600,190 750,125 S975,125 1200,125" fill="none" stroke="#C4473A" stroke-width="18" stroke-linecap="round"/></svg>
<div class="c"><div class="k">Weave-State</div><h1>Git semantics for weights,<br>including the conflicts.</h1>
<p>Per-layer merge conflicts, bisect and blame for LoRA adapters · ${conflicts.layers.length} layers mapped, max overlap ω = ${maxOmega.toFixed(2)}</p></div>
</body></html>`;

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1200, height: 630 } });
await page.setContent(html);
await page.waitForTimeout(200);
writeFileSync(join(here, "..", "public", "og.png"), await page.screenshot({ type: "png" }));
await browser.close();
console.log("wrote public/og.png");
