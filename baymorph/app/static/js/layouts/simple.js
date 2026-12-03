// The Simple layout: the image first, on a dark ground, and one glass panel that holds
// only what the step needs, with the secondary items folded into one-line rows; the
// journey rail at the bottom is the navigation. It mounts the same components as every
// layout, each in a host of its own.
import { el } from "../dom.js";
import { STEP_LABELS, declaredGain } from "../flow.js";
import { STEPS } from "../router.js";
import openView, { fileChip } from "../components/open.js";
import viewer from "../components/viewer.js";
import switches, { layers, layoutSwitch } from "../components/switches.js";
import configView, { gainChip, gainView } from "../components/config.js";
import runView from "../components/run.js";
import consoleView from "../components/console.js";
import resultsView, { maskPanel } from "../components/results.js";
import figures, { cornerLarge } from "../components/figures.js";
import products, { productList } from "../components/products.js";
import notices from "../components/notices.js";
import { rail, stepFooter } from "../components/journey.js";
import { brand, componentsOf, fold, keyedHost, mountIn, unmountAll } from "./frame.js";

// The effective gain as the step's one decision: the component in a box whose label asks
// for the decision until the configuration declares a gain, the test of the Open step's
// Continue. Like fold(), the wrapper keeps the component's name and functions.
function decision(component) {
  return {
    name: component.name,
    functions: component.functions,
    mount(element, store) {
      const need = el("span", { class: "need" }, " · needs your decision");
      const box = el("section", { class: "decision" },
        el("h3", { class: "decision-label", dataset: { out: "gain-decision" } },
          "Effective gain", need));
      element.append(box);
      const render = (state) => {
        const needed = !declaredGain(state);
        if (need.hidden === needed) need.hidden = !needed;
      };
      render(store.get());
      const unsubscribe = store.subscribe(render);
      const unmount = component.mount(box, store);
      return () => {
        unsubscribe();
        if (typeof unmount === "function") unmount();
        element.replaceChildren();
      };
    },
  };
}

// The mount table: where each component lives in this layout.
const HEADER = [fileChip];
const HEADER_END = [layoutSwitch];
const STAGE = [viewer];
const STAGE_FIGURES = { results: [figures] };
const STAGE_TOOLS = [switches];
const PANEL = {
  open: [decision(gainView), fold("open-file", "File", openView, { open: true }),
    fold("configuration", "Configuration", configView)],
  masks: [layers, maskPanel],
  run: [runView, fold("log", "Log", consoleView)],
  results: [resultsView, fold("products", "Files", productList)],
};
const PANEL_HEAD = { results: [gainChip], run: [gainChip] };
// The last step has no Continue: Export takes its place.
const PANEL_FOOT_STEP = { results: [products] };
const PANEL_FOOT = [stepFooter];
const RAIL = [rail];
const OVERLAY = { corner_large: [cornerLarge] };
const FIXED = [notices];

function components() {
  return componentsOf(HEADER, HEADER_END, STAGE, STAGE_FIGURES, STAGE_TOOLS, PANEL, PANEL_HEAD,
    PANEL_FOOT_STEP, PANEL_FOOT, RAIL, OVERLAY, FIXED);
}

function shown(value) {
  return value === null || value === undefined ? "—" : String(value);
}

// The panel title: the step's label; on Results with loaded results, the model and the
// mode after it, as text nodes.
function titleNodes(step, payload) {
  if (step !== "results" || !payload) return [STEP_LABELS[step]];
  return [STEP_LABELS[step], " · ", el("span", { class: "mono", text: shown(payload.model) }),
    " · ", el("span", { class: "mono", text: shown(payload.mode) })];
}

function mount(root, store) {
  const fixed = [];
  root.replaceChildren();
  root.removeAttribute("data-overlay");
  const at = (parent, list) => list.forEach((component) => fixed.push(mountIn(parent, component,
    store)));

  // Header: brand, file chip and the layout switch.
  const header = el("header", { class: "toolbar", dataset: { region: "topbar" } }, brand());
  root.append(header);
  at(header, HEADER);
  header.append(el("span", { class: "spacer" }));
  at(header, HEADER_END);

  // The stage: the viewer, mounted once, the corner thumbnail on Results, the switches
  // and the overlay host.
  const view = el("div", { class: "stageview", dataset: { region: "centre" } });
  const figs = el("div", { class: "stagefigs", dataset: { region: "stage-figures" } });
  const tools = el("div", { class: "stagetools", dataset: { region: "stage-tools" } });
  const overlayHost = el("div", { class: "overlayhost" });
  const stage = el("main", { class: "stagearea", dataset: { region: "stage" } }, view, figs,
    tools, overlayHost);
  root.append(stage);
  at(view, STAGE);
  at(tools, STAGE_TOOLS);
  at(stage, FIXED);

  // The panel: the step's title, its head line, its components, and Continue or Export.
  const title = el("h1", { class: "paneltitle", dataset: { out: "step-title" } });
  const head = el("div", { class: "panelhead" });
  const body = el("div", { class: "panelbody", dataset: { region: "panel-body" } });
  const footStep = el("div", { class: "footstep" });
  const foot = el("div", { class: "panelfoot", dataset: { region: "footer" } }, footStep);
  root.append(el("aside", { class: "panel", dataset: { region: "panel" } }, title, head, body,
    foot));
  at(foot, PANEL_FOOT);

  // The rail.
  const railBox = el("nav", { class: "railbox", dataset: { region: "rail" } });
  root.append(railBox);
  at(railBox, RAIL);

  const byStep = (state) => state.ui.step;
  const figsHost = keyedHost(figs, STAGE_FIGURES, store, byStep);
  const headHost = keyedHost(head, PANEL_HEAD, store, byStep);
  const bodyHost = keyedHost(body, PANEL, store, byStep, {
    fallback: "open",
    onChange: () => {
      body.scrollTop = 0;
    },
  });
  const footHost = keyedHost(footStep, PANEL_FOOT_STEP, store, byStep);
  const overlay = keyedHost(overlayHost, OVERLAY, store, (state) => state.ui.overlay, {
    onChange: (current) => {
      if (current) root.dataset.overlay = current;
      else root.removeAttribute("data-overlay");
      overlayHost.classList.toggle("on", Boolean(current));
    },
  });
  const hosts = [figsHost, headHost, bodyHost, footHost, overlay];

  let shownStep = null;
  let shownPayload = null;
  const render = (state) => {
    const step = STEPS.includes(state.ui.step) ? state.ui.step : "open";
    const payload = step === "results" ? state.results.payload : null;
    if (step !== shownStep || payload !== shownPayload) {
      // The title follows the step and, on Results, the loaded results.
      if (step !== shownStep) root.dataset.step = step;
      shownStep = step;
      shownPayload = payload;
      title.replaceChildren(...titleNodes(step, payload));
    }
    const gain = declaredGain(state) ? "declared" : "needed";
    if (root.dataset.gain !== gain) root.dataset.gain = gain;
    for (const host of hosts) host.render(state);
  };

  render(store.get());
  const unsubscribe = store.subscribe(render);

  return () => {
    unsubscribe();
    for (const host of hosts) host.unmount();
    unmountAll(fixed);
    root.replaceChildren();
    root.removeAttribute("data-overlay");
    root.removeAttribute("data-step");
    root.removeAttribute("data-gain");
  };
}

export default { name: "simple", label: "Simple", components, mount };
