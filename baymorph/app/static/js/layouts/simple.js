// The Simple layout: the image first, on a dark ground, and one glass panel that holds
// only what the step needs, with the secondary items folded into one-line rows; the
// journey rail at the bottom is the navigation. It mounts the same components as every
// layout, each in a host of its own.
import { el } from "../dom.js";
import { STEP_LABELS } from "../flow.js";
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

// The mount table: where each component lives in this layout.
const HEADER = [fileChip];
const HEADER_END = [layoutSwitch];
const STAGE = [viewer];
const STAGE_TOOLS = [switches];
const PANEL = {
  open: [gainView, fold("open-file", "File", openView, { open: true }),
    fold("configuration", "Configuration", configView)],
  masks: [layers, maskPanel],
  run: [runView, fold("log", "Log", consoleView)],
  results: [resultsView, figures, fold("products", "Files", productList), products],
};
const PANEL_HEAD = { results: [gainChip], run: [gainChip] };
const PANEL_FOOT = [stepFooter];
const RAIL = [rail];
const OVERLAY = { corner_large: [cornerLarge] };
const FIXED = [notices];

function components() {
  return componentsOf(HEADER, HEADER_END, STAGE, STAGE_TOOLS, PANEL, PANEL_HEAD, PANEL_FOOT,
    RAIL, OVERLAY, FIXED);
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

  // The stage: the viewer, mounted once, its switches and the overlay host.
  const view = el("div", { class: "stageview", dataset: { region: "centre" } });
  const tools = el("div", { class: "stagetools", dataset: { region: "stage-tools" } });
  const overlayHost = el("div", { class: "overlayhost" });
  const stage = el("main", { class: "stagearea", dataset: { region: "stage" } }, view, tools,
    overlayHost);
  root.append(stage);
  at(view, STAGE);
  at(tools, STAGE_TOOLS);
  at(stage, FIXED);

  // The panel: the step's title, its head line, its components and Continue.
  const title = el("h1", { class: "paneltitle", dataset: { out: "step-title" } });
  const head = el("div", { class: "panelhead" });
  const body = el("div", { class: "panelbody", dataset: { region: "panel-body" } });
  const foot = el("div", { class: "panelfoot", dataset: { region: "footer" } });
  root.append(el("aside", { class: "panel", dataset: { region: "panel" } }, title, head, body,
    foot));
  at(foot, PANEL_FOOT);

  // The rail.
  const railBox = el("nav", { class: "railbox", dataset: { region: "rail" } });
  root.append(railBox);
  at(railBox, RAIL);

  const headHost = keyedHost(head, PANEL_HEAD, store, (state) => state.ui.step);
  const bodyHost = keyedHost(body, PANEL, store, (state) => state.ui.step, {
    fallback: "open",
    onChange: () => {
      body.scrollTop = 0;
    },
  });
  const overlay = keyedHost(overlayHost, OVERLAY, store, (state) => state.ui.overlay, {
    onChange: (current) => {
      if (current) root.dataset.overlay = current;
      else root.removeAttribute("data-overlay");
      overlayHost.classList.toggle("on", Boolean(current));
    },
  });

  let shownStep = null;
  const render = (state) => {
    const step = STEPS.includes(state.ui.step) ? state.ui.step : "open";
    if (step !== shownStep) {
      shownStep = step;
      root.dataset.step = step;
      title.textContent = STEP_LABELS[step];
    }
    headHost.render(state);
    bodyHost.render(state);
    overlay.render(state);
  };

  render(store.get());
  const unsubscribe = store.subscribe(render);

  return () => {
    unsubscribe();
    for (const host of [headHost, bodyHost, overlay]) host.unmount();
    unmountAll(fixed);
    root.replaceChildren();
    root.removeAttribute("data-overlay");
    root.removeAttribute("data-step");
  };
}

export default { name: "simple", label: "Simple", components, mount };
