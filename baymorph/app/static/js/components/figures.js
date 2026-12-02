// Bottom FIGURES: the corner thumbnail, and the large corner overlay of the centre.
//
// Both images are the package's own corner figure, drawn by the server as PNG for the loaded
// results; the page only shows them.

import { getBlobUrl } from "../api.js";
import { el } from "../dom.js";

const NO_RESULTS = "No finished results.";
const NO_POSTERIOR = "no posterior in the products";

function setText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

function setSource(image, url) {
  if (url) {
    if (image.getAttribute("src") !== url) image.setAttribute("src", url);
  } else if (image.hasAttribute("src")) {
    image.removeAttribute("src");
  }
  image.hidden = !url;
}

const figuresView = {
  name: "figures.default",
  functions: ["corner", "corner_large"],
  mount(element, store) {
    const image = el("img", {
      alt: "Corner plot of the posterior",
      hidden: true,
      dataset: { fn: "corner", out: "corner-thumb" },
    });
    const open = el("button", {
      class: "openlarge",
      type: "button",
      dataset: { fn: "corner_large" },
      on: { click: () => store.setUi({ overlay: "corner_large" }) },
    }, "Open large");
    const message = el("p", { class: "muted" });
    element.append(el("div", { class: "figs" },
      el("figure", { class: ["fig", "corner"] }, image,
        el("figcaption", { class: "cap" }, "corner"), open),
      message));
    const render = (state) => {
      const results = state.results;
      const payload = results.payload;
      setSource(image, results.cornerUrl);
      open.disabled = !results.cornerUrl;
      let text = "";
      if (!payload) text = results.error ? `${NO_RESULTS} ${results.error}` : NO_RESULTS;
      else if (!Array.isArray(payload.table)) text = NO_POSTERIOR;
      setText(message, text);
      message.hidden = !text;
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

export const cornerLarge = {
  name: "figures.cornerLarge",
  functions: [],
  mount(element, store) {
    const title = el("h2", {});
    const close = el("button", {
      class: "closebtn",
      type: "button",
      dataset: { ctl: "close-corner" },
      on: { click: () => store.setUi({ overlay: null }) },
    }, "Close");
    const image = el("img", { alt: "Corner plot of the posterior", hidden: true });
    const message = el("p", { class: ["msg", "error"], hidden: true });
    element.append(el("figure", { class: "cornerlarge", dataset: { out: "corner-large" } },
      el("div", { class: "ttl" }, title, close), image, message));
    let alive = true;
    let requested = null;
    let failure = { key: null, text: "" };
    const onKey = (event) => {
      if (event.key === "Escape") store.setUi({ overlay: null });
    };
    document.addEventListener("keydown", onKey);

    const fetchLarge = (results) => {
      const key = results.key;
      requested = key;
      const query = new URLSearchParams(results.query).toString();
      getBlobUrl(`figures/corner.png?${query}&size=large`).then((url) => {
        const now = store.get().results;
        if (now.key !== key || now.cornerLargeUrl) {
          URL.revokeObjectURL(url);
          return;
        }
        store.set({ results: { ...now, cornerLargeUrl: url } });
      }).catch((error) => {
        failure = { key, text: error.message };
        if (alive) render(store.get());
      });
    };

    const render = (state) => {
      const results = state.results;
      const payload = results.payload;
      setText(title, payload ? `Posterior · ${payload.model} · ${payload.mode}` : "Posterior");
      setSource(image, results.cornerLargeUrl);
      let text = "";
      if (!payload) {
        text = results.error || "No finished results.";
      } else if (!Array.isArray(payload.table)) {
        text = NO_POSTERIOR;
      } else if (!results.cornerLargeUrl) {
        if (failure.key === results.key) text = failure.text;
        else if (requested !== results.key && results.query) fetchLarge(results);
      }
      setText(message, text);
      message.hidden = !text;
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      alive = false;
      unsubscribe();
      document.removeEventListener("keydown", onKey);
      element.replaceChildren();
    };
  },
};

export default figuresView;
