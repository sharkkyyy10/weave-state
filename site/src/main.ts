import { applyMotion } from "./motion";

applyMotion(document.documentElement, window.matchMedia("(prefers-reduced-motion: reduce)"));
