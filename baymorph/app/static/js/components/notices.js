// The page's notices (information, warnings and errors, each dismissable) and the line
// shown while the event stream reconnects. Every layout mounts it once.
import { el } from "../dom.js";
import { dismiss } from "../store.js";

const notices = {
  name: "notices.default",
  functions: [],
  mount(element, store) {
    const root = el("div", {
      class: "notices",
      dataset: { out: "notices" },
      "aria-live": "polite",
    });
    element.append(root);
    let shown = null;
    const render = (state) => {
      const key = JSON.stringify([state.connection, state.ui.notices]);
      if (key === shown) return;
      shown = key;
      const items = state.ui.notices.map((notice) => el("div", { class: ["notice", notice.kind] },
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
      root.replaceChildren(...items);
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

export default notices;
