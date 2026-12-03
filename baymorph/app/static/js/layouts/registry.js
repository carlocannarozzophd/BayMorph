// The layouts of the page, in the order of the layout switch. Each one mounts the same
// components on the same store; completeness() says, per layout, whether it hosts every
// user function.
import { FUNCTIONS } from "../functions.js";
import pro from "./pro.js";
import simple from "./simple.js";
import steps from "./steps.js";

export const LAYOUTS = { simple, steps, pro };
export const DEFAULT_LAYOUT = "pro";

// {layout: true} when the functions of the layout's components equal FUNCTIONS as sets.
export function completeness() {
  const result = {};
  for (const [name, layout] of Object.entries(LAYOUTS)) {
    const hosted = new Set(layout.components().flatMap((component) => component.functions));
    const wanted = new Set(FUNCTIONS);
    result[name] = hosted.size === wanted.size && [...wanted].every((name_) => hosted.has(name_));
  }
  return result;
}
