import { describe, expect, it } from "vitest";
import { motionSetting } from "../src/motion";

describe("motionSetting", () => {
  it("turns animation off under reduced motion", () => {
    expect(motionSetting(true)).toBe("off");
    expect(motionSetting(false)).toBe("on");
  });
});
