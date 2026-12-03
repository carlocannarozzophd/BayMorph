// The Pro layout: top bar, left dock, centre, bottom dock and inspector, every
// region visible at once. It draws the region frames and titles and mounts the
// components of its table, each in a host of its own.
import { el } from "../dom.js";
import openView, { fileChip } from "../components/open.js";
import viewer from "../components/viewer.js";
import switches, { layers, layoutSwitch, stepTabs } from "../components/switches.js";
import configView, { gainChip, gainView } from "../components/config.js";
import runView, { runButton } from "../components/run.js";
import consoleView, { runs } from "../components/console.js";
import resultsView, { maskCounts, maskPanel } from "../components/results.js";
import figures, { cornerLarge } from "../components/figures.js";
import products, { productList } from "../components/products.js";
import notices from "../components/notices.js";
import { brand, componentsOf, keyedHost, mountIn, unmountAll } from "./frame.js";

const SPACER = "spacer";

// The mount table: where each component lives in this layout.
const TOPBAR = [fileChip, stepTabs, SPACER, gainChip, runButton, products, layoutSwitch];
const LEFT = [
  ["Layers", layers],
  ["View", switches],
  ["Mask", maskCounts],
];
const CENTRE = [viewer, notices];
const OVERLAY = { corner_large: [cornerLarge] };
const BOTTOM = {
  console: [consoleView],
  runs: [runs],
  figures: [figures, productList],
};
const TABS = [
  ["console", "Console"],
  ["runs", "Runs"],
  ["figures", "Figures"],
];
const INSPECTOR = {
  open: [openView, gainView, configView],
  masks: [maskPanel],
  run: [runView],
  results: [resultsView],
};

function components() {
  return componentsOf(TOPBAR, LEFT, CENTRE, OVERLAY, BOTTOM, INSPECTOR);
}

function mount(root, store) {
  const mounted = { fixed: [], bottom: [] };
  root.replaceChildren();
  root.removeAttribute("data-overlay");

  // Top bar.
  const topbar = el("header", { class: "toolbar", dataset: { region: "topbar" } }, brand());
  root.append(topbar);
  for (const entry of TOPBAR) {
    if (entry === SPACER) topbar.append(el("span", { class: "spacer" }));
    else mounted.fixed.push(mountIn(topbar, entry, store));
  }

  // Left dock.
  const left = el("aside", { class: ["dock", "left"], dataset: { region: "left" } });
  root.append(left);
  for (const [title, component] of LEFT) {
    const body = el("div", { class: "panel-body" });
    const heading = el("h2", { class: "dock-title", text: title });
    left.append(el("section", { class: "panel" }, heading, body));
    mounted.fixed.push(mountIn(body, component, store));
  }

  // Centre: the viewer, the notices and the overlay host.
  const centre = el("main", { class: "canvas", dataset: { region: "centre" } });
  root.append(centre);
  for (const component of CENTRE) mounted.fixed.push(mountIn(centre, component, store));
  const overlayHost = el("div", { class: "overlayhost" });
  centre.append(overlayHost);
  const overlay = keyedHost(overlayHost, OVERLAY, store, (state) => state.ui.overlay, {
    onChange: (current) => {
      if (current) root.dataset.overlay = current;
      else root.removeAttribute("data-overlay");
      overlayHost.classList.toggle("on", Boolean(current));
    },
  });

  // Bottom dock.
  const tabs = el("div", { class: "tabs", role: "tablist" });
  const bottomBody = el("div", { class: "bottom-body" });
  const tabButtons = TABS.map(([tab, label]) => el("button", {
    type: "button",
    role: "tab",
    dataset: { tab },
    text: label,
    on: { click: () => store.setUi({ bottomTab: tab }) },
  }));
  tabs.append(...tabButtons);
  root.append(el("section", { class: ["dock", "bottom"], dataset: { region: "bottom" } }, tabs,
    bottomBody));

  // Inspector.
  const stepTag = el("span", { class: "tag" });
  const inspectorBody = el("div", { class: "insp-body" });
  root.append(el("aside", { class: ["dock", "inspector"], dataset: { region: "inspector" } },
    el("h2", { class: "dock-title" }, "Inspector", stepTag), inspectorBody));
  const inspector = keyedHost(inspectorBody, INSPECTOR, store, (state) => state.ui.step, {
    fallback: "open",
    onChange: () => {
      stepTag.textContent = store.get().ui.step;
      inspectorBody.scrollTop = 0;
    },
  });

  let shownTab = null;

  const render = (state) => {
    inspector.render(state);

    const tab = Object.hasOwn(BOTTOM, state.ui.bottomTab) ? state.ui.bottomTab : "console";
    if (tab !== shownTab) {
      unmountAll(mounted.bottom);
      bottomBody.replaceChildren();
      bottomBody.className = tab === "figures" ? "bottom-body figs-body" : "bottom-body";
      const parent = tab === "figures" ? el("div", { class: "figs" }) : bottomBody;
      if (parent !== bottomBody) bottomBody.append(parent);
      for (const component of BOTTOM[tab]) mounted.bottom.push(mountIn(parent, component, store));
      for (const button of tabButtons) {
        const on = button.dataset.tab === tab;
        button.classList.toggle("on", on);
        button.setAttribute("aria-selected", on ? "true" : "false");
      }
      shownTab = tab;
    }

    overlay.render(state);
  };

  render(store.get());
  const unsubscribe = store.subscribe(render);

  return () => {
    unsubscribe();
    inspector.unmount();
    overlay.unmount();
    for (const list of Object.values(mounted)) unmountAll(list);
    root.replaceChildren();
    root.removeAttribute("data-overlay");
  };
}

export default { name: "pro", label: "Pro", components, mount };
