/** Resolve whether autoplaying animation is allowed for a given reduced-motion preference. */
export function motionSetting(prefersReduced: boolean): "on" | "off" {
  return prefersReduced ? "off" : "on";
}

export function applyMotion(root: HTMLElement, query: MediaQueryList): void {
  const update = (): void => {
    root.dataset.motion = motionSetting(query.matches);
  };
  update();
  query.addEventListener("change", update);
}
