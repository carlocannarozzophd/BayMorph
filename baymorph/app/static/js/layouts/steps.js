// The Step by step layout: a header, the stepper on the left with a summary under each
// step, and one sheet per step, closed by Back and Continue. The sheet holds a figure
// column (the viewer, mounted once, and the controls of the step) and the numbered
// sections of the step; on Run, the sections alone. It mounts the same components as
// every layout, each in a host of its own.
import { el } from "../dom.js";
import { STEP_TITLES, declaredGain, stepIndex } from "../flow.js";
import { STEPS } from "../router.js";
import openView, { fileChip } from "../components/open.js";
import viewer from "../components/viewer.js";
import switches, { layers, layoutSwitch } from "../components/switches.js";
import configView, { gainChip, gainView } from "../components/config.js";
import runView from "../components/run.js";
import consoleView, { runs } from "../components/console.js";
import resultsView, { maskPanel } from "../components/results.js";
import figures, { cornerLarge } from "../components/figures.js";
import products, { productList } from "../components/products.js";
import notices from "../components/notices.js";
import { stepFooter, stepper } from "../components/journey.js";
import { brand, componentsOf, keyedHost, mountIn, unmountAll } from "./frame.js";

// The effective gain inside the decision box: «Decision needed» shows while the gain is
// not declared (the layout marks #app with data-gain), the plain section once it is. The
// wrapper keeps the component's name and functions.
function decision(component) {
  return {
    name: component.name,
    functions: component.functions,
    mount(element, store) {
      const body = el("div", { class: "decide-body" });
      element.append(el("div", { class: "decide" },
        el("div", { class: "decide-box" },
          el("p", { class: "decide-tag", dataset: { out: "gain-decision" } }, "Decision needed"),
          body)));
      const unmount = component.mount(body, store);
      return () => {
        if (typeof unmount === "function") unmount();
        element.replaceChildren();
      };
    },
  };
}

// A component under a section heading of the layout, numbered with the other sections
// of the step. The wrapper keeps the component's name and functions.
function titled(title, component) {
  return {
    name: component.name,
    functions: component.functions,
    mount(element, store) {
      const body = el("div", { class: "titled-body" });
      element.append(el("section", { class: ["sec", "titled"] }, el("h3", {}, title), body));
      const unmount = component.mount(body, store);
      return () => {
        if (typeof unmount === "function") unmount();
        element.replaceChildren();
      };
    },
  };
}

// The mount table: where each component lives in this layout.
const HEADER = [fileChip, gainChip];
const HEADER_END = [layoutSwitch];
const SIDE = [stepper];
const FIGURE = [viewer];
const FIGURE_TOOLS = {
  open: [switches],
  masks: [layers, switches],
  run: [],
  results: [switches, figures, productList],
};
const SECTIONS = {
  open: [openView, decision(gainView), configView],
  masks: [maskPanel],
  run: [runView, titled("Console", consoleView), titled("Runs", runs)],
  results: [resultsView],
};
const FOOTER = [stepFooter];
const FOOTER_END = { results: [products] };
const OVERLAY = { corner_large: [cornerLarge] };
const FIXED = [notices];

function components() {
  return componentsOf(HEADER, HEADER_END, SIDE, FIGURE, FIGURE_TOOLS, SECTIONS, FOOTER,
    FOOTER_END, OVERLAY, FIXED);
}

function mount(root, store) {
  const fixed = [];
  root.replaceChildren();
  root.removeAttribute("data-overlay");
  const at = (parent, list) => list.forEach((component) => fixed.push(mountIn(parent, component,
    store)));

  // Header: brand, file, gain, the step count and the layout switch.
  const header = el("header", { class: "toolbar", dataset: { region: "topbar" } }, brand());
  root.append(header);
  at(header, HEADER);
  const count = el("span", { class: "stepcount", dataset: { out: "step-count" } });
  header.append(el("span", { class: "spacer" }), count);
  at(header, HEADER_END);

  // The stepper.
  const side = el("aside", { class: "side", dataset: { region: "stepper" } });
  root.append(side);
  at(side, SIDE);

  // The sheet: title, figure column, sections, footer.
  const title = el("h1", { class: "steptitle", dataset: { out: "step-title" } });
  const figureBox = el("div", { class: "figure", dataset: { region: "figure" } });
  const tools = el("div", { class: "figtools", dataset: { region: "figure-tools" } });
  const sections = el("div", { class: "sections", dataset: { region: "sections" } });
  const footer = el("div", { class: "sheetfoot", dataset: { region: "footer" } });
  const footerEnd = el("div", { class: "footend" });
  const overlayHost = el("div", { class: "overlayhost" });
  const sheet = el("div", { class: "sheet" },
    el("div", { class: "sheetbody" },
      el("div", { class: "figcol" }, figureBox, tools),
      sections),
    footer,
    overlayHost);
  const main = el("main", { class: "page", dataset: { region: "sheet" } }, title, sheet);
  root.append(main);
  at(figureBox, FIGURE);
  at(footer, FOOTER);
  footer.append(footerEnd);
  at(main, FIXED);

  const toolHost = keyedHost(tools, FIGURE_TOOLS, store, (state) => state.ui.step,
    { fallback: "open" });
  const sectionHost = keyedHost(sections, SECTIONS, store, (state) => state.ui.step, {
    fallback: "open",
    onChange: () => {
      sections.scrollTop = 0;
    },
  });
  const footHost = keyedHost(footerEnd, FOOTER_END, store, (state) => state.ui.step);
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
      const number = stepIndex(step) + 1;
      count.replaceChildren(el("b", {}, `Step ${number}`), ` of ${STEPS.length}`);
      title.textContent = `Step ${number} · ${STEP_TITLES[step]}`;
    }
    const gain = declaredGain(state) ? "declared" : "needed";
    if (root.dataset.gain !== gain) root.dataset.gain = gain;
    toolHost.render(state);
    sectionHost.render(state);
    footHost.render(state);
    overlay.render(state);
  };

  render(store.get());
  const unsubscribe = store.subscribe(render);

  return () => {
    unsubscribe();
    for (const host of [toolHost, sectionHost, footHost, overlay]) host.unmount();
    unmountAll(fixed);
    root.replaceChildren();
    root.removeAttribute("data-overlay");
    root.removeAttribute("data-step");
    root.removeAttribute("data-gain");
  };
}

export default { name: "steps", label: "Step by step", components, mount };
