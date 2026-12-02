// Top bar Export menu and the product list of FIGURES.
//
// The product files are the ones the fit wrote for the loaded results; a download fetches
// one through the server (the request carries the token) and saves it under its own name.

import { getBlobUrl } from "../api.js";
import { el } from "../dom.js";
import { notify } from "../store.js";

const REVOKE_AFTER_MS = 10000;

function download(store, host, name) {
  const results = store.get().results;
  if (!results.query) return;
  const query = new URLSearchParams(results.query).toString();
  getBlobUrl(`products/${encodeURIComponent(name)}?${query}`).then((url) => {
    const link = el("a", { href: url, download: name, hidden: true });
    host.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), REVOKE_AFTER_MS);
  }).catch((error) => notify(store, "error", error.message));
}

function productsOf(state) {
  const payload = state.results.payload;
  return payload && Array.isArray(payload.products) ? payload.products : [];
}

function activate(action) {
  return {
    click: action,
    keydown: (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        action();
      }
    },
  };
}

const productsView = {
  name: "products.default",
  functions: ["products"],
  mount(element, store) {
    let open = false;
    const button = el("button", {
      class: "btn",
      type: "button",
      "aria-haspopup": "menu",
      "aria-expanded": "false",
      dataset: { fn: "products" },
      on: { click: () => setOpen(!open) },
    }, "Export", el("i", { class: "caret" }));
    const menu = el("ul", { class: "menu", role: "menu", "aria-label": "Export", hidden: true });
    const wrap = el("span", { class: "exportwrap" }, button, menu);
    element.append(wrap);

    function setOpen(value) {
      open = value && !button.disabled;
      menu.hidden = !open;
      button.classList.toggle("open", open);
      button.setAttribute("aria-expanded", String(open));
    }

    const onKey = (event) => {
      if (event.key === "Escape" && open) setOpen(false);
    };
    const onPointer = (event) => {
      if (open && !wrap.contains(event.target)) setOpen(false);
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onPointer, true);

    let seen;
    const render = (state) => {
      const results = state.results;
      button.disabled = !results.payload;
      if (button.disabled && open) setOpen(false);
      if (results === seen) return;
      seen = results;
      menu.replaceChildren(...productsOf(state).filter((item) => item.exists === true)
        .map((item) => el("li", {
          role: "menuitem",
          tabindex: "0",
          dataset: { ctl: "product", arg: item.name },
          on: activate(() => {
            setOpen(false);
            download(store, element, item.name);
          }),
        }, el("span", { class: "f" }, String(item.name)))));
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onPointer, true);
      element.replaceChildren();
    };
  },
};

export const productList = {
  name: "products.productList",
  functions: [],
  mount(element, store) {
    const list = el("ul", { class: "mono" });
    const message = el("p", { class: "muted" });
    element.append(el("div", { class: "figfiles", dataset: { out: "product-list" } },
      el("h3", {}, "Written by the fit"), list, message));
    let seen;
    const render = (state) => {
      const results = state.results;
      if (results === seen) return;
      seen = results;
      const products = productsOf(state);
      list.replaceChildren(...products.map((item) => (item.exists === true
        ? el("li", {
          role: "button",
          tabindex: "0",
          dataset: { ctl: "product", arg: item.name },
          on: activate(() => download(store, element, item.name)),
        }, String(item.name))
        : el("li", { class: "muted", dataset: { arg: item.name, state: "missing" } },
          String(item.name), " ", el("span", { class: "warn" }, "missing")))));
      message.textContent = results.payload ? "" : "No finished results.";
      message.hidden = Boolean(results.payload);
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

export default productsView;
