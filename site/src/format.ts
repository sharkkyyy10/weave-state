/** Pure formatting and scale helpers shared by the figures. */

export function pct(x: number, digits = 1): string {
  return `${(100 * x).toFixed(digits)}%`;
}

/** Principal angle in degrees from its cosine. */
export function degrees(cos: number): number {
  return (Math.acos(Math.min(1, Math.max(-1, cos))) * 180) / Math.PI;
}

/** Short display name: "model.layers.2.attn.v" -> "L2 attn.v". */
export function shortLayer(name: string): string {
  const m = /layers\.(\d+)\.(.+)$/.exec(name);
  return m ? `L${m[1]} ${m[2]}` : name;
}

function hexToRgb(hex: string): [number, number, number] {
  const n = Number.parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** Sequential single-hue ramp: paper (t=0) to indigo (t=1). */
export function ramp(t: number, from = "#F6F1E7", to = "#2B3A67"): string {
  const k = Math.min(1, Math.max(0, t));
  const a = hexToRgb(from);
  const b = hexToRgb(to);
  const c = a.map((v, i) => Math.round(v + (Number(b[i]) - v) * k));
  return `#${c.map((v) => v.toString(16).padStart(2, "0")).join("")}`;
}

/** Relative luminance, for choosing readable text on a ramp cell. */
export function luminance(hex: string): number {
  const lin = hexToRgb(hex).map((v) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * Number(lin[0]) + 0.7152 * Number(lin[1]) + 0.0722 * Number(lin[2]);
}

/** WCAG contrast ratio between two colours. */
export function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x) as [number, number];
  return (hi + 0.05) / (lo + 0.05);
}

/** Whichever text ink (dark or white) has the higher contrast on ``background``. */
export function inkOn(background: string): string {
  return contrast(background, "#000000") >= contrast(background, "#FFFFFF") ? "#000000" : "#FFFFFF";
}

/** Clean tick values from 0 to max (inclusive). */
export function ticks(max: number, count = 4): number[] {
  return Array.from({ length: count + 1 }, (_, i) => (max * i) / count);
}
