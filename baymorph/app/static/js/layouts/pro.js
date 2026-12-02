// The Pro layout: top bar, left dock, centre, bottom dock and inspector, every
// region visible at once. It draws the region frames and titles and mounts the
// components of its table, each in a host of its own.
import { el } from "../dom.js";
import { dismiss } from "../store.js";
import openView, { fileChip } from "../components/open.js";
import viewer from "../components/viewer.js";
import switches, { layers, layoutSwitch, stepTabs } from "../components/switches.js";
import configView, { gainChip } from "../components/config.js";
import runView, { runButton } from "../components/run.js";
import consoleView, { runs } from "../components/console.js";
import resultsView, { maskCounts, maskPanel } from "../components/results.js";
import figures, { cornerLarge } from "../components/figures.js";
import products, { productList } from "../components/products.js";

const SPACER = "spacer";

// The mount table: where each component lives in this layout.
const TOPBAR = [fileChip, stepTabs, SPACER, gainChip, runButton, products, layoutSwitch];
const LEFT = [
  ["Layers", layers],
  ["View", switches],
  ["Mask", maskCounts],
];
const CENTRE = [viewer];
const OVERLAY = { corner_large: cornerLarge };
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
  open: [openView, configView],
  masks: [maskPanel],
  run: [runView],
  results: [resultsView],
};

function components() {
  const all = [
    ...TOPBAR.filter((entry) => entry !== SPACER),
    ...LEFT.map(([, component]) => component),
    ...CENTRE,
    ...Object.values(OVERLAY),
    ...Object.values(BOTTOM).flat(),
    ...Object.values(INSPECTOR).flat(),
  ];
  return [...new Set(all)];
}

// Mount one component in a host of its own; returns the record to unmount it.
function mountIn(parent, component, store) {
  const host = el("div", { dataset: { component: component.name } });
  parent.append(host);
  const unmount = component.mount(host, store);
  return { host, unmount };
}

function unmountAll(mounted) {
  for (const { host, unmount } of mounted.splice(0)) {
    if (typeof unmount === "function") unmount();
    host.remove();
  }
}

function mount(root, store) {
  const mounted = { fixed: [], inspector: [], bottom: [], overlay: [] };
  root.replaceChildren();
  root.removeAttribute("data-overlay");

  // Top bar.
  const topbar = el(
    "header",
    { class: "toolbar", dataset: { region: "topbar" } },
    el("div", { class: "brand" }, el("img", { src: "/icons/favicon.svg", alt: "BayMorph" }),
      el("span", { text: "BayMorph" })),
  );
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
  const notices = el("div", {
    class: "notices",
    dataset: { out: "notices" },
    "aria-live": "polite",
  });
  const overlayHost = el("div", { class: "overlayhost" });
  centre.append(notices, overlayHost);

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

  let shown = { step: null, tab: null, overlay: undefined, notices: null };

  const render = (state) => {
    const { ui } = state;

    if (ui.step !== shown.step) {
      unmountAll(mounted.inspector);
      stepTag.textContent = ui.step;
      for (const component of INSPECTOR[ui.step] || INSPECTOR.open) {
        mounted.inspector.push(mountIn(inspectorBody, component, store));
      }
      inspectorBody.scrollTop = 0;
      shown.step = ui.step;
    }

    const tab = BOTTOM[ui.bottomTab] ? ui.bottomTab : "console";
    if (tab !== shown.tab) {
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
      shown.tab = tab;
    }

    const overlay = OVERLAY[ui.overlay] ? ui.overlay : null;
    if (overlay !== shown.overlay) {
      unmountAll(mounted.overlay);
      if (overlay) {
        root.dataset.overlay = overlay;
        overlayHost.classList.add("on");
        mounted.overlay.push(mountIn(overlayHost, OVERLAY[overlay], store));
      } else {
        root.removeAttribute("data-overlay");
        overlayHost.classList.remove("on");
      }
      shown.overlay = overlay;
    }

    const noticeKey = JSON.stringify([state.connection, ui.notices]);
    if (noticeKey !== shown.notices) {
      const items = ui.notices.map((notice) => el("div", { class: ["notice", notice.kind] },
        el("span", { class: "text", text: notice.text }),
        el("button", {
          type: "button",
          class: "dismiss",
          dataset: { ctl: "dismiss-notice", arg: notice.id },
          "aria-label": "Dismiss",
          text: "×",
          on: { click: () => dismiss(store, notice.id) },
        })));
      if (state.connection === "retrying") {
        items.unshift(el("div", { class: ["notice", "info"] },
          el("span", { class: "text", text: "Reconnecting to the server…" })));
      }
      notices.replaceChildren(...items);
      shown.notices = noticeKey;
    }
  };

  render(store.get());
  const unsubscribe = store.subscribe(render);

  return () => {
    unsubscribe();
    for (const list of Object.values(mounted)) unmountAll(list);
    root.replaceChildren();
    root.removeAttribute("data-overlay");
    shown = { step: null, tab: null, overlay: undefined, notices: null };
  };
}

export default { name: "pro", label: "Pro", components, mount };
