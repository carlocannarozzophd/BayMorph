// The image part of the Open inspector (file list, path and HDU, Open, the header
// facts) and the file chip of the top bar.
import { get, mutate } from "../api.js";
import { el } from "../dom.js";

const HDU_HINT = "index or EXTNAME; empty: the package's choice";
// The path field's hint while no image is open.
const PATH_HINT = "data/<name>.fits";

// The HDU as typed: an integer when all digits, null when empty, else the text.
function hduValue(text) {
  const value = String(text || "").trim();
  if (value === "") return null;
  if (/^[0-9]+$/.test(value)) return Number(value);
  return value;
}

// A header fact as the header gives it: a number in its shortest round-trip form, never
// rounded (the header GAIN is the value a user copies into the declared gain).
function factValue(value) {
  if (value === null || value === undefined || value === "") return "—";
  return String(value);
}

function baseName(path) {
  const parts = String(path || "").split(/[\\/]/);
  return parts[parts.length - 1] || String(path || "");
}

function parentOf(dir) {
  const parts = dir.split("/").filter(Boolean);
  parts.pop();
  return parts.join("/");
}

function field(label, input, hint) {
  return el("label", { class: "field" }, el("span", { class: "k", text: label }), input,
    hint ? el("span", { class: ["hint", "muted"], text: hint }) : null);
}

function fact(label, value) {
  return [el("span", { class: "k", text: label }), " ",
    el("span", { class: ["mono", "v"], text: factValue(value) })];
}

function factsOf(image) {
  const facts = image.facts || {};
  const shape = image.shape || {};
  const hdu = image.hdu_name ? `${image.hdu_index} ${image.hdu_name}` : String(image.hdu_index);
  const sep = () => el("span", { class: "sep", text: "·" });
  return [
    el("p", { class: "file" }, fact("file", image.path)),
    el("p", {}, fact("HDU", hdu), " ", sep(), " ",
      fact("shape", `${shape.columns} × ${shape.rows} px`)),
    el("p", {}, fact("telescope", facts.telescope), " ", sep(), " ",
      fact("instrument", facts.instrument)),
    el("p", {}, fact("filter", facts.filter), " ", sep(), " ", fact("unit", facts.image_unit)),
    el("p", {}, fact("exposure time", facts.exposure_time), " ", sep(), " ",
      fact("GAIN in the header", facts.gain)),
  ];
}

const openView = {
  name: "open.default",
  functions: ["open"],
  mount(element, store) {
    let entries = [];
    let listed = null;
    let listing = 0;
    let listError = null;
    let message = null;
    let busy = false;

    const list = el("ul", { class: ["filelist", "mono"] });
    const path = el("input", {
      class: "input",
      type: "text",
      spellcheck: "false",
      autocomplete: "off",
      dataset: { field: "open-path" },
    });
    const hdu = el("input", {
      class: "input",
      type: "text",
      spellcheck: "false",
      autocomplete: "off",
      dataset: { field: "open-hdu" },
    });
    const openButton = el("button", {
      type: "button",
      class: ["btn", "primary"],
      dataset: { fn: "open" },
      text: "Open",
    });
    const configImage = el("button", {
      type: "button",
      class: "btn",
      dataset: { fn: "open", arg: "config-image" },
      text: "Open the configuration's image",
    });
    const messageLine = el("p", { class: "msg", dataset: { out: "open-message" } });
    const facts = el("div", { class: "facts", dataset: { out: "facts" } });

    path.addEventListener("input", () => store.setUi({ openPath: path.value }));
    hdu.addEventListener("input", () => store.setUi({ openHdu: hdu.value }));

    const send = async (body) => {
      busy = true;
      message = { kind: "ok", text: "Opening…" };
      render(store.get());
      try {
        const answer = await mutate(store, "open", body);
        const shape = answer.image && answer.image.shape;
        const opened = shape ? `Opened: ${shape.columns} × ${shape.rows} px.` : "Opened.";
        message = { kind: "ok", text: opened };
      } catch (error) {
        message = { kind: "error", text: error.message };
      }
      busy = false;
      render(store.get());
    };
    openButton.addEventListener("click", () => {
      const { ui } = store.get();
      send({ path: ui.openPath.trim(), hdu: hduValue(ui.openHdu) });
    });
    configImage.addEventListener("click", () => {
      const data = store.get().summary.data;
      if (!data || !data.image_path) return;
      send({ path: data.image_path, hdu: data.hdu === undefined ? null : data.hdu });
    });

    const listFolder = async (dir) => {
      listing += 1;
      const ticket = listing;
      listed = dir;
      try {
        const answer = await get(`files?${new URLSearchParams({ dir })}`);
        if (ticket !== listing) return;
        entries = Array.isArray(answer.entries) ? answer.entries : [];
        listError = null;
      } catch (error) {
        if (ticket !== listing) return;
        entries = [];
        listError = error.message;
      }
      listVersion += 1;
      drawList(store.get());
    };

    const choose = (entry) => {
      if (entry.kind === "dir") store.setUi({ filesDir: entry.path });
      else if (entry.kind === "fits") store.setUi({ openPath: entry.path });
      else if (entry.kind === "yaml") store.setUi({ configPath: entry.path });
    };

    let listKey = null;
    let listVersion = 0;
    const drawList = (state) => {
      const dir = state.ui.filesDir;
      const key = JSON.stringify([listVersion, dir, state.ui.openPath, state.ui.configPath]);
      if (key === listKey) return;
      listKey = key;
      const items = [];
      if (dir !== "") {
        const up = { name: "..", path: parentOf(dir), kind: "dir" };
        items.push(el("li", { class: "dir" }, el("button", {
          type: "button",
          dataset: { ctl: "file-entry", arg: up.path },
          title: "Parent folder",
          text: "../",
          on: { click: () => choose(up) },
        })));
      }
      for (const entry of entries) {
        const label = entry.kind === "dir" ? `${entry.name}/` : entry.name;
        const chosen = (entry.kind === "fits" && entry.path === state.ui.openPath)
          || (entry.kind === "yaml" && entry.path === state.ui.configPath);
        items.push(el("li", { class: [entry.kind, chosen ? "sel" : ""] }, el("button", {
          type: "button",
          dataset: { ctl: "file-entry", arg: entry.path },
          title: entry.path,
          text: label,
          on: { click: () => choose(entry) },
        })));
      }
      if (listError !== null) items.push(el("li", { class: "error", text: listError }));
      else if (entries.length === 0) {
        items.push(el("li", { class: "muted", text: "no FITS or YAML file here" }));
      }
      list.replaceChildren(...items);
    };

    // undefined, not null: the first render must draw «No image is open.», whose key is null
    let factsKey;
    const render = (state) => {
      const { ui } = state;
      if (ui.filesDir !== listed) listFolder(ui.filesDir);
      else drawList(state);
      if (document.activeElement !== path && path.value !== ui.openPath) path.value = ui.openPath;
      if (document.activeElement !== hdu && hdu.value !== ui.openHdu) hdu.value = ui.openHdu;
      openButton.disabled = busy || ui.openPath.trim() === "";
      const data = state.summary.data;
      configImage.disabled = busy || !(data && data.image_path);
      configImage.title = data && data.image_path ? data.image_path : "Load a configuration first.";
      messageLine.className = message ? `msg ${message.kind}` : "msg";
      messageLine.textContent = message ? message.text : "";
      const image = state.session && state.session.image;
      const hint = image ? image.path : PATH_HINT;
      if (path.placeholder !== hint) path.placeholder = hint;
      const key = image ? JSON.stringify([image.path, image.sha256, image.hdu_index]) : null;
      if (key !== factsKey) {
        facts.replaceChildren(...(image ? factsOf(image)
          : [el("p", { class: "muted", text: "No image is open." })]));
        factsKey = key;
      }
    };

    element.append(
      el("section", { class: "sec" },
        el("h3", {}, "Image", el("span", { class: "tag", text: "FITS" })),
        el("div", { class: "files" }, el("p", { class: ["note", "dirline"] }, "project/",
          el("span", { class: "mono", dataset: { out: "files-dir" } })), list),
        field("path", path), field("HDU", hdu, HDU_HINT),
        el("div", { class: "btnrow" }, openButton, configImage), messageLine),
      el("section", { class: "sec" }, el("h3", { text: "Header" }), facts),
    );
    const dirLine = element.querySelector("[data-out=files-dir]");
    const drawDir = (state) => {
      dirLine.textContent = state.ui.filesDir;
    };
    const full = (state) => {
      drawDir(state);
      render(state);
    };
    full(store.get());
    const unsubscribe = store.subscribe(full);
    return () => {
      unsubscribe();
      listing += 1;
      element.replaceChildren();
    };
  },
};

// The open image's file name in the top bar.
export const fileChip = {
  name: "open.fileChip",
  functions: [],
  mount(element, store) {
    const chip = el("span", { class: "chip", dataset: { out: "file-chip" } });
    element.append(chip);
    let key;
    const render = (state) => {
      const image = state.session && state.session.image;
      const next = image ? JSON.stringify([image.path, image.shape]) : null;
      if (next === key) return;
      key = next;
      if (!image) {
        chip.replaceChildren("no image");
        chip.title = "No image is open.";
        chip.classList.add("empty");
        return;
      }
      const shape = image.shape || {};
      chip.classList.remove("empty");
      chip.title = image.path;
      chip.replaceChildren(baseName(image.path),
        el("span", { class: "shape", text: ` · ${shape.columns} × ${shape.rows}` }));
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

export default openView;
