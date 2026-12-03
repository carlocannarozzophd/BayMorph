// The configuration file, the effective-gain decision and the effective-gain chip.
//
// The editor holds the saved file's text, or the user's unsaved draft (ui.configDraft); a
// fit always runs the saved file, so a draft is saved before any run and is never discarded
// silently. The effective-gain control writes its change into the editor as a draft, through
// the server, which edits the file's YAML; nothing is written until Save.

import { get, mutate, post } from "../api.js";
import { el } from "../dom.js";
import { currentSummary, declaredGain } from "../flow.js";

const LOAD_REASON = "Save, save as or discard your edits first.";
const APPLY_REASON = "The gain is applied to the saved file: save or discard your edits first.";
const NO_CONFIG = "Load a configuration first.";
const COMMENTS_WARNING =
  "The comments of the file are lost in this draft. Use Save as to keep the original file.";
const GAIN_NOTE = "declared by the user · never fitted, no default";
// The key of the value of each gain source in fit.likelihood.effective_gain.
const VALUE_KEYS = { declared: "gain", sky_level: "sky_level" };
const VALUE_LABELS = { declared: "gain", sky_level: "sky level" };
const CLEAN = {
  configDraft: null,
  configBase: null,
  validation: null,
  commentsDropped: false,
  gainDraft: { source: null, value: "" },
};

// The editor's text: the draft, else the saved file's text.
function editorText(state) {
  const config = state.session && state.session.config;
  if (state.ui.configDraft !== null) return state.ui.configDraft;
  return config ? config.text : "";
}

function valueText(value) {
  return value === null || value === undefined ? "" : String(value);
}

// The gain control's choice: the user's, else the saved configuration's.
function gainChoice(state) {
  const draft = state.ui.gainDraft || { source: null, value: "" };
  if (draft.source !== null && draft.source !== undefined) return draft;
  const summary = currentSummary(state);
  const gain = summary ? summary.effective_gain : null;
  if (!gain || typeof gain !== "object") return { source: null, value: "" };
  const key = VALUE_KEYS[gain.source];
  return { source: gain.source ?? null, value: key ? valueText(gain[key]) : "" };
}

function setText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

function setValue(input, value) {
  if (input.value !== value) input.value = value;
}

let groups = 0;

// The configuration file: path, Load, Validate, Save, Discard, Save as and the editor.
const configView = {
  name: "config.default",
  functions: ["config_load", "config_validate", "config_save", "config_save_as"],
  mount(element, store) {
    let alive = true;
    let busy = false;
    let configMessage = "";
    const refresh = () => {
      if (alive) render(store.get());
    };

    const pathInput = el("input", {
      class: "input",
      type: "text",
      spellcheck: "false",
      autocomplete: "off",
      dataset: { field: "config-path" },
      on: { input: () => store.setUi({ configPath: pathInput.value }) },
    });
    const button = (text, fn, action) => el("button", {
      class: "btn",
      type: "button",
      dataset: { fn },
      on: { click: action },
    }, text);
    const loadButton = button("Load", "config_load", () => run(load));
    const validateButton = button("Validate", "config_validate", () => run(validate));
    const saveButton = button("Save", "config_save", () => run(save));
    const discardButton = el("button", {
      class: "btn",
      type: "button",
      dataset: { ctl: "discard" },
      on: { click: () => store.setUi({ ...CLEAN }) },
    }, "Discard");
    const loadReason = el("p", { class: "why" });
    const nameInput = el("input", {
      class: "input",
      type: "text",
      spellcheck: "false",
      autocomplete: "off",
      dataset: { field: "save-as-name" },
      on: { input: () => store.setUi({ saveAsName: nameInput.value }) },
    });
    const saveAsButton = button("Save as", "config_save_as", () => run(saveAs));
    const commentsWarning = el("p", {
      class: ["msg", "warn"],
      dataset: { out: "comments-warning" },
      hidden: true,
      on: { click: () => nameInput.focus() },
    }, COMMENTS_WARNING);
    const draftNote = el("p", { class: "note", hidden: true });
    const message = el("p", { class: ["msg", "error"], dataset: { out: "config-message" } });
    const validation = el("p", { class: "msg", dataset: { out: "validation" } });
    const editor = el("textarea", {
      class: ["input", "yaml"],
      wrap: "off",
      spellcheck: "false",
      autocomplete: "off",
      "aria-label": "Configuration YAML",
      dataset: { field: "yaml" },
      on: { input: () => edit(editor.value) },
    });
    element.append(el("section", { class: "sec" },
      el("h3", {}, "Configuration"),
      el("label", { class: "field" }, el("span", { class: "k" }, "path"), pathInput),
      el("div", { class: "btnrow" }, loadButton, validateButton, saveButton, discardButton),
      loadReason,
      el("div", { class: "btnrow" },
        el("label", { class: "field" }, el("span", { class: "k" }, "save as"), nameInput),
        saveAsButton),
      commentsWarning,
      draftNote,
      message,
      validation,
      editor));

    async function run(action) {
      if (busy) return;
      busy = true;
      refresh();
      try {
        await action();
      } finally {
        busy = false;
        refresh();
      }
    }

    function edit(text) {
      const state = store.get();
      const config = state.session && state.session.config;
      if (!config) return;
      if (text === config.text) {
        store.setUi({ configDraft: null, configBase: null, validation: null,
          commentsDropped: false });
        return;
      }
      const patch = { configDraft: text, validation: null };
      if (!state.ui.configBase) patch.configBase = { path: config.path, sha256: config.sha256 };
      store.setUi(patch);
    }

    async function load() {
      const state = store.get();
      const config = state.session && state.session.config;
      const path = state.ui.configPath.trim() || (config ? config.path : "");
      if (!path || state.ui.configDraft !== null) return;
      try {
        await mutate(store, "config/load", { path });
        store.setUi({ ...CLEAN });
        configMessage = "";
      } catch (error) {
        configMessage = error.message;
      }
    }

    async function validate() {
      const text = editorText(store.get());
      try {
        const answer = await post("config/validate", { text });
        if (editorText(store.get()) === text) store.setUi({ validation: answer.validation });
        configMessage = "";
      } catch (error) {
        configMessage = error.message;
      }
    }

    async function save() {
      const { configDraft: text, configBase: base } = store.get().ui;
      if (text === null || !base) return;
      try {
        await mutate(store, "config/save", { path: base.path, text, base_sha256: base.sha256 });
        if (store.get().ui.configDraft === text) store.setUi({ ...CLEAN });
        configMessage = "";
      } catch (error) {
        configMessage = error.message;
      }
    }

    async function saveAs() {
      const state = store.get();
      let name = state.ui.saveAsName.trim();
      if (!name) return;
      if (!/\.(yaml|yml)$/.test(name)) name += ".yaml";
      const path = `configs/${name}`;
      const text = editorText(state);
      try {
        await mutate(store, "config/save", { path, text, base_sha256: null });
        store.setUi({ ...CLEAN, saveAsName: "", configPath: path });
        configMessage = "";
      } catch (error) {
        configMessage = error.message;
      }
    }

    function render(state) {
      const config = state.session && state.session.config;
      const draft = state.ui.configDraft;
      const base = state.ui.configBase;
      setValue(pathInput, state.ui.configPath);
      pathInput.placeholder = config ? config.path : "configs/<name>.yaml";
      loadButton.disabled = busy || draft !== null
        || !(state.ui.configPath.trim() || (config && config.path));
      setText(loadReason, draft !== null ? LOAD_REASON : "");
      validateButton.disabled = busy || !config;
      saveButton.disabled = busy || draft === null || !base;
      discardButton.disabled = draft === null;
      setValue(nameInput, state.ui.saveAsName);
      saveAsButton.disabled = busy || !config || !state.ui.saveAsName.trim();
      commentsWarning.hidden = !state.ui.commentsDropped;
      const elsewhere = draft !== null && base && config && base.path !== config.path;
      draftNote.hidden = !elsewhere;
      setText(draftNote, elsewhere ? `This draft belongs to ${base.path}.` : "");
      setText(message, configMessage);
      message.hidden = !configMessage;

      const shown = state.ui.validation
        ? { label: "editor", result: state.ui.validation }
        : config ? { label: "saved file", result: config.validation } : null;
      validation.replaceChildren(...(shown && shown.result ? [
        el("span", { class: "k" }, `${shown.label}: `),
        String(shown.result.message ?? (shown.result.valid ? "valid" : "not valid")),
      ] : []));
      validation.classList.toggle("ok", Boolean(shown && shown.result && shown.result.valid));
      validation.classList.toggle("error",
        Boolean(shown && shown.result && shown.result.valid === false));

      editor.readOnly = !config;
      editor.placeholder = config ? "" : NO_CONFIG;
      setValue(editor, editorText(state));
    }

    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      alive = false;
      unsubscribe();
      element.replaceChildren();
    };
  },
};

// The one decision the user must take: the effective gain (its source, and the value of
// the sources that carry one). Apply writes the change into the editor as a draft,
// through the server; nothing is written until Save. While the saved configuration
// declares no gain, the section is marked data-state="needed" and its heading reads
// «Effective gain» then «needs your decision»; each layout draws that state its own way.
// Before a configuration's summary is read the state is "pending", drawn plainly.
export const gainView = {
  name: "config.gain",
  functions: ["gain"],
  mount(element, store) {
    groups += 1;
    const group = `gain-source-${groups}`;
    let alive = true;
    let busy = false;
    let gainMessage = "";
    let sources = [];
    let shownSources = null;
    const refresh = () => {
      if (alive) render(store.get());
    };

    const sourceRow = el("div", { class: ["row", "sources"], role: "radiogroup",
      "aria-label": "Source" });
    const valueLabel = el("span", { class: "k" }, "gain");
    const valueInput = el("input", {
      class: "input",
      type: "number",
      step: "any",
      min: "0",
      dataset: { field: "gain-value" },
      on: {
        input: () => store.setUi({
          gainDraft: { source: gainChoice(store.get()).source, value: valueInput.value },
        }),
      },
    });
    const applyButton = el("button", {
      class: "btn",
      type: "button",
      dataset: { fn: "gain" },
      on: { click: () => run(apply) },
    }, "Apply");
    const applyReason = el("p", { class: "why" });
    const gainError = el("p", { class: ["msg", "error"] });
    const need = el("span", { class: "need", dataset: { out: "gain-decision" } },
      "needs your decision");
    // The space keeps the two phrases apart in the heading's accessible name; the heading
    // is a flex row, whose gap draws the space on screen.
    const box = el("div", { class: "gain" },
      el("h3", {}, "Effective gain ", need),
      sourceRow,
      el("div", { class: "row" },
        el("label", { class: "field" }, valueLabel, valueInput),
        applyButton),
      applyReason,
      gainError,
      el("p", { class: "note" }, GAIN_NOTE));
    element.append(box);

    async function run(action) {
      if (busy) return;
      busy = true;
      refresh();
      try {
        await action();
      } finally {
        busy = false;
        refresh();
      }
    }

    async function apply() {
      const state = store.get();
      const config = state.session && state.session.config;
      const choice = gainChoice(state);
      if (!config || state.ui.configDraft !== null || !choice.source) return;
      const text = String(choice.value).trim();
      const value = VALUE_KEYS[choice.source] && text !== "" ? Number(text) : null;
      const request = { path: config.path, sha256: config.sha256 };
      try {
        const answer = await post("config/gain", {
          path: request.path,
          source: choice.source,
          value,
          base_sha256: request.sha256,
        });
        const draft = answer.draft;
        const now = store.get();
        const saved = now.session && now.session.config ? now.session.config.text : null;
        if (now.ui.configDraft !== null) {
          // Never replace an edit made while the request ran.
          gainMessage = "The editor changed during the request: the gain was not applied.";
          return;
        }
        if (draft.text === saved) {
          store.setUi({ configDraft: null, configBase: null, commentsDropped: false });
        } else {
          store.setUi({
            configDraft: draft.text,
            configBase: request,
            validation: null,
            commentsDropped: draft.comments_dropped === true,
          });
        }
        gainMessage = "";
      } catch (error) {
        gainMessage = error.message;
      }
    }

    function renderSources(choice, disabled) {
      const key = sources.join("|");
      if (key !== shownSources) {
        shownSources = key;
        sourceRow.replaceChildren(...sources.map((source) => el("label", { class: "radio" },
          el("input", {
            type: "radio",
            name: group,
            dataset: { field: "gain-source", arg: source },
            on: {
              change: () => {
                const summary = currentSummary(store.get());
                const gain = summary ? summary.effective_gain : null;
                const valueKey = VALUE_KEYS[source];
                const same = gain && gain.source === source && valueKey;
                store.setUi({
                  gainDraft: { source, value: same ? valueText(gain[valueKey]) : "" },
                });
              },
            },
          }),
          el("span", { class: "mono" }, source))));
      }
      for (const input of sourceRow.querySelectorAll("input")) {
        const on = input.dataset.arg === choice.source;
        input.checked = on;
        input.disabled = disabled;
        input.parentElement.classList.toggle("on", on);
      }
    }

    function render(state) {
      const config = state.session && state.session.config;
      const draft = state.ui.configDraft;
      const choice = gainChoice(state);
      const valueKey = VALUE_KEYS[choice.source];
      // undefined while no configuration's summary is read: neither needed nor declared
      const gain = declaredGain(state);
      const needed = gain === null;
      const mark = gain === undefined ? "pending" : needed ? "needed" : "declared";
      if (box.dataset.state !== mark) box.dataset.state = mark;
      if (need.hidden === needed) need.hidden = !needed;
      renderSources(choice, !config);
      setText(valueLabel, valueKey ? VALUE_LABELS[choice.source] : "value");
      valueInput.disabled = !config || !valueKey;
      setValue(valueInput, valueKey ? valueText(choice.value) : "");
      const applyGate = !config ? NO_CONFIG : draft !== null ? APPLY_REASON : "";
      applyButton.disabled = busy || Boolean(applyGate) || !choice.source;
      setText(applyReason, applyGate);
      setText(gainError, gainMessage);
      gainError.hidden = !gainMessage;
    }

    render(store.get());
    const unsubscribe = store.subscribe(render);
    get("gain-sources").then((answer) => {
      sources = Array.isArray(answer.gain_sources) ? answer.gain_sources.map(String) : [];
      refresh();
    }).catch((error) => {
      gainMessage = error.message;
      refresh();
    });
    return () => {
      alive = false;
      unsubscribe();
      element.replaceChildren();
    };
  },
};

export const gainChip = {
  name: "config.gainChip",
  functions: [],
  mount(element, store) {
    const chip = el("span", { class: "gainchip", dataset: { out: "gain-chip" }, hidden: true });
    element.append(chip);
    let shown = null;
    const render = (state) => {
      const config = state.session && state.session.config;
      const summary = currentSummary(state);
      let text = null;
      let parts = [];
      if (config && summary) {
        const gain = summary.effective_gain;
        if (gain === null || gain === undefined) {
          text = "not declared";
          parts = [text];
        } else {
          const source = String(gain.source);
          const key = VALUE_KEYS[gain.source];
          const value = key && gain[key] !== null && gain[key] !== undefined
            ? String(gain[key]) : null;
          text = value === null ? source : `${source} ${value}`;
          parts = value === null ? [source] : [source, " ", el("span", { class: "mono" }, value)];
        }
      }
      if (text === shown) return;
      shown = text;
      chip.hidden = text === null;
      chip.replaceChildren(...(text === null ? [] : [
        el("span", { class: "k" }, "effective gain:"), " ", ...parts,
      ]));
      chip.title = text === null ? "" : `effective gain: ${text}`;
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

export default configView;
