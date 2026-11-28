import { describe, expect, it } from "vitest";
import { contrast, degrees, inkOn, pct, ramp, shortLayer, ticks } from "../src/format";

describe("format helpers", () => {
  it("formats percentages", () => {
    expect(pct(0.7656)).toBe("76.6%");
    expect(pct(1, 0)).toBe("100%");
  });
  it("converts cosines to degrees", () => {
    expect(degrees(1)).toBe(0);
    expect(degrees(0)).toBeCloseTo(90);
    expect(degrees(2)).toBe(0);
  });
  it("shortens layer names", () => {
    expect(shortLayer("model.layers.2.attn.v")).toBe("L2 attn.v");
    expect(shortLayer("lm_head")).toBe("lm_head");
  });
  it("ramps from paper to indigo and picks readable ink", () => {
    expect(ramp(0)).toBe("#f6f1e7");
    expect(ramp(1)).toBe("#2b3a67");
    expect(inkOn(ramp(0))).toBe("#000000");
    expect(inkOn(ramp(1))).toBe("#FFFFFF");
  });
  it("keeps every ramp cell at WCAG AA contrast", () => {
    for (let i = 0; i <= 100; i++) {
      const bg = ramp(i / 100);
      expect(contrast(bg, inkOn(bg))).toBeGreaterThanOrEqual(4.5);
    }
  });
  it("makes evenly spaced ticks", () => {
    expect(ticks(1)).toEqual([0, 0.25, 0.5, 0.75, 1]);
  });
});
