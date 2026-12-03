// What every layout module shares: mounting a component in a host of its own, the
// brand of the header, and hosts whose components follow a key of the state (the step,
// a tab, an overlay). A layout draws its own regions and decides where each component
// lives; the components never know which layout holds them.
import { el } from "../dom.js";

// Mount one component in a host of its own; returns the record to unmount it.
export function mountIn(parent, component, store, { tag = "div", className = null } = {}) {
  const host = el(tag, { class: className, dataset: { component: component.name } });
  parent.append(host);
  const unmount = component.mount(host, store);
  return { host, unmount };
}

export function unmountAll(mounted) {
  for (const { host, unmount } of mounted.splice(0)) {
    if (typeof unmount === "function") unmount();
    host.remove();
  }
}

// The logo tile and the name: the frozen logo, never recoloured, cropped or redrawn, and
// the wordmark of its lockup. The logo's alternative text is empty: the name is read once.
export function brand() {
  return el("div", { class: "brand" },
    el("img", { src: "/icons/favicon.svg", alt: "" }),
    el("span", { class: "wm" }, el("b", {}, "Bay"), "Morph"));
}

// The components of table[key(state)] mounted in parent, replaced when the key changes;
// keys missing from the table mount `fallback` (a key of the table) or nothing.
// onChange(key, previous) runs after each replacement. Returns {render, unmount}.
export function keyedHost(parent, table, store, key, { fallback = null, onChange = null } = {}) {
  const mounted = [];
  let shown;
  const render = (state) => {
    let current = key(state);
    if (!Object.prototype.hasOwnProperty.call(table, current)) current = fallback;
    if (current === shown) return;
    const previous = shown;
    shown = current;
    unmountAll(mounted);
    for (const component of current === null ? [] : table[current]) {
      mounted.push(mountIn(parent, component, store));
    }
    if (onChange) onChange(current, previous);
  };
  return {
    render,
    unmount: () => {
      unmountAll(mounted);
      shown = undefined;
    },
  };
}

// Every component a mount table holds, once each, for the completeness test.
export function componentsOf(...tables) {
  const all = [];
  const walk = (value) => {
    if (Array.isArray(value)) value.forEach(walk);
    else if (value && typeof value === "object" && typeof value.mount === "function") {
      all.push(value);
    } else if (value && typeof value === "object") Object.values(value).forEach(walk);
  };
  tables.forEach(walk);
  return [...new Set(all)];
}

// A component folded in a disclosure row: the row's title stays visible, the component
// shows when the row is open. `open` is a boolean or a function of the state; the
// function is asked again at every change of the state until the user opens or closes
// the row. The row remembers the user's choice, and only it, in ui.folds[key], so a step
// change or a layout switch keeps it. The wrapper keeps the component's functions.
export function fold(key, title, component, { open = false } = {}) {
  const chosen = (state) => {
    const folds = state.ui.folds || {};
    return Object.prototype.hasOwnProperty.call(folds, key) ? Boolean(folds[key]) : undefined;
  };
  const wanted = (state) => {
    const choice = chosen(state);
    if (choice !== undefined) return choice;
    return Boolean(typeof open === "function" ? open(state) : open);
  };
  return {
    name: component.name,
    functions: component.functions,
    mount(element, store) {
      const summary = el("summary", { class: "fold-title", dataset: { ctl: "fold", arg: key } },
        title);
      const body = el("div", { class: "fold-body" });
      const details = el("details", { class: "fold", dataset: { fold: key } }, summary, body);
      // What the code set last. The toggle event follows the code's changes too, later:
      // only a change that differs from it is the user's.
      let expected = wanted(store.get());
      details.open = expected;
      const toggle = () => {
        if (details.open === expected) return;
        expected = details.open;
        store.setUi({ folds: { ...(store.get().ui.folds || {}), [key]: details.open } });
      };
      // While a user's toggle waits for its event, the row is left as the user set it.
      const render = (state) => {
        if (details.open !== expected) return;
        const next = wanted(state);
        if (next === expected) return;
        expected = next;
        details.open = next;
      };
      details.addEventListener("toggle", toggle);
      const unsubscribe = typeof open === "function" ? store.subscribe(render) : null;
      element.append(details);
      const unmount = component.mount(body, store);
      return () => {
        details.removeEventListener("toggle", toggle);
        if (unsubscribe) unsubscribe();
        if (typeof unmount === "function") unmount();
        element.replaceChildren();
      };
    },
  };
}
