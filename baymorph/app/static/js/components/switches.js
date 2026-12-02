// The view switches of the left dock (stretch, colour map, zoom), the layers of the
// fit, and the two top-bar switches (steps and layout).
import { el } from "../dom.js";
import { maps, swatch } from "../maps.js";
import { LAYOUTS } from "../layouts/registry.js";
import { STEPS, navigate } from "../router.js";

const STRETCHES = [["asinh", "asinh"], ["log", "log"], ["linear", "linear"]];
const ZOOMS = [["fit", "fit"], [1, "1×"], [2, "2×"], [4, "4×"]];
const MAP_LABELS = { reef: "Reef", glow: "Glow", deep: "Deep", gray: "Gray" };
const STEP_LABELS = { open: "Open", masks: "Masks", run: "Run", results: "Results" };
const LAYERS = [
  ["cutout", "cutout box", "box"],
  ["fitting_mask", "fitting_mask", "hatch"],
];

function setOn(buttons, current) {
  for (const button of buttons) {
    const on = button.dataset.arg === String(current);
    button.classList.toggle("on", on);
    button.setAttribute("aria-pressed", on ? "true" : "false");
  }
}

function segment(fn, options, choose, extra = []) {
  const buttons = options.map(([value, label]) => el("button", {
    type: "button",
    dataset: { fn, arg: String(value) },
    text: label,
    on: { click: () => choose(value) },
  }));
  const node = el("span", { class: ["seg", "small", ...extra], role: "group" }, buttons);
  return { node, buttons };
}

// The VIEW panel: stretch, map and zoom.
const view = {
  name: "switches.default",
  functions: ["switch_map", "switch_stretch", "zoom"],
  mount(element, store) {
    const loaded = maps();
    const order = loaded ? loaded.switchOrder : ["reef", "glow", "deep"];
    const extra = loaded ? loaded.extra : ["gray"];
    const stretch = segment("switch_stretch", STRETCHES, (value) => store.setUi({ stretch: value }),
      ["stretch"]);
    stretch.node.setAttribute("aria-label", "Stretch");
    const option = (name) => el("button", {
      type: "button",
      class: "ms-opt",
      dataset: { fn: "switch_map", arg: name },
      on: { click: () => store.setUi({ map: name }) },
    }, swatch(name, 20, 6), MAP_LABELS[name] || name);
    const mapButtons = [...order, ...extra].map(option);
    const mapSwitch = el("div", { class: "mapswitch", role: "group", "aria-label": "Colour map" },
      mapButtons.slice(0, order.length),
      el("span", { class: "ms-extra" }, el("span", { class: "ms-div", "aria-hidden": "true" }),
        mapButtons.slice(order.length)));
    const zoom = segment("zoom", ZOOMS, (value) => store.setUi({ zoom: value }));
    zoom.node.setAttribute("aria-label", "Zoom");
    element.append(el("div", { class: "view" }, stretch.node, mapSwitch,
      el("div", { class: "zoomrow" }, zoom.node)));

    const render = (state) => {
      setOn(stretch.buttons, state.ui.stretch);
      setOn(mapButtons, state.ui.map);
      setOn(zoom.buttons, state.ui.zoom);
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

// Open · Masks · Run · Results in the top bar.
export const stepTabs = {
  name: "switches.stepTabs",
  functions: ["steps"],
  mount(element, store) {
    const buttons = STEPS.map((step) => el("button", {
      type: "button",
      dataset: { fn: "steps", arg: step },
      text: STEP_LABELS[step],
      on: { click: () => navigate(step) },
    }));
    element.append(el("nav", { class: ["seg", "modes"], "aria-label": "Step" }, buttons));
    const render = (state) => {
      for (const button of buttons) {
        const on = button.dataset.arg === state.ui.step;
        button.classList.toggle("on", on);
        if (on) button.setAttribute("aria-current", "step");
        else button.removeAttribute("aria-current");
      }
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

// The layouts of the registry; a click remounts the chosen layout.
export const layoutSwitch = {
  name: "switches.layoutSwitch",
  functions: ["switch_layout"],
  mount(element, store) {
    const buttons = Object.entries(LAYOUTS).map(([name, layout]) => el("button", {
      type: "button",
      dataset: { fn: "switch_layout", arg: name },
      text: layout.label,
      on: {
        click: () => {
          const { ui } = store.get();
          store.setUi({ layout: name, layoutEpoch: ui.layoutEpoch + 1 });
        },
      },
    }));
    element.append(el("nav", { class: "modeswitch", "aria-label": "Layout" }, buttons));
    const render = (state) => {
      for (const button of buttons) {
        if (button.dataset.arg === state.ui.layout) button.setAttribute("aria-current", "page");
        else button.removeAttribute("aria-current");
      }
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

// The overlays of a finished fit: visibility and opacity of each.
export const layers = {
  name: "switches.layers",
  functions: [],
  mount(element, store) {
    const empty = el("p", { class: "note", text: "Layers appear after a finished fit." });
    const rows = LAYERS.map(([key, label, swatchClass]) => {
      const visible = el("input", {
        type: "checkbox",
        dataset: { field: "layer-visible", arg: key },
        "aria-label": `Show ${label}`,
      });
      const opacity = el("input", {
        type: "range",
        min: "0",
        max: "100",
        step: "1",
        dataset: { field: "layer-opacity", arg: key },
        "aria-label": `Opacity of ${label}`,
      });
      const percent = el("span", { class: ["op", "mono"] });
      const change = (patch) => {
        const current = store.get().ui.layers;
        store.setUi({ layers: { ...current, [key]: { ...current[key], ...patch } } });
      };
      visible.addEventListener("change", () => change({ visible: visible.checked }));
      opacity.addEventListener("input", () => change({ opacity: Number(opacity.value) / 100 }));
      const swatchNode = el("span", { class: ["sw", swatchClass] });
      const item = el("li", { dataset: { arg: key } }, visible, swatchNode,
        el("span", { class: ["name", key === "fitting_mask" ? "mono" : ""], text: label }), percent,
        el("span", { class: "range" }, opacity));
      return { key, item, visible, opacity, percent };
    });
    const list = el("ul", { class: "layers" }, rows.map((row) => row.item));
    element.append(empty, list);

    const render = (state) => {
      const ready = Boolean(state.results.payload);
      empty.hidden = ready;
      list.hidden = !ready;
      for (const row of rows) {
        const layer = state.ui.layers[row.key];
        row.visible.checked = Boolean(layer.visible);
        const value = String(Math.round(100 * layer.opacity));
        if (row.opacity.value !== value) row.opacity.value = value;
        row.percent.textContent = `${value} %`;
        row.item.classList.toggle("off", !layer.visible);
      }
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

export default view;
