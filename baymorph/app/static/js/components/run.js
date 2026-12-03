// Run inspector and the Run button of the top bar.
//
// A fit runs the saved configuration file as the terminal command does; the page only starts
// and cancels it through the server and shows its state from the session's run records and
// log lines. Both Run buttons follow the same gating.

import { mutate } from "../api.js";
import { el } from "../dom.js";
import { consoleRun, notify, runningRun } from "../store.js";
import { clockTime, labelNodes } from "./results.js";

export const MODE_DESCRIPTIONS = {
  fast: "an approximate posterior in minutes, without evidence",
  evidence: "nested sampling with Bayesian evidence",
};

const MODES = ["fast", "evidence"];
const NO_CONFIG = "Load a configuration first.";
const UNSAVED = "Save the configuration first: the fit runs the saved file.";
const RUNNING = "A fit is running.";
const RUNNING_LABEL = "Running…";
const FAST_REFUSED =
  "Model comparison needs the Bayesian evidence, which the fast mode does not compute: " +
  "disable fit.comparison or use the evidence mode.";
const STALE = "The session is at revision";
const REUSED = /Accepted fit of model .+ reused/;

function lastLines(lines, count) {
  return lines.filter((line) => String(line).trim() !== "").slice(-count);
}

// The state of one run record, from its status, its exit code and its log lines:
// {kind, text, detail, reused}. The first matching rule wins.
export function runState(run, lines) {
  const all = Array.isArray(lines) ? lines.map(String) : [];
  const reused = all.some((line) => REUSED.test(line));
  const state = (kind, text, detail = []) => ({ kind, text, detail, reused });
  if (!run) return state("none", "");
  if (run.status === "running") return state("running", "running");
  if (run.status === "interrupted") {
    return state("interrupted", "interrupted: the server stopped while the fit ran");
  }
  if (run.cancelled === true) return state("cancelled", "cancelled");
  const code = run.exit_code;
  if (code === 0) return state("finished", "finished");
  if (code === 3) {
    return state(
      "unreliable",
      "finished, the fast posterior is unreliable: for that target, run the evidence mode",
    );
  }
  if (code === 1 || code === 2) return state("failed", `failed (exit ${code})`, lastLines(all, 5));
  if (typeof code === "number" && code < 0) return state("signal", "stopped by a signal");
  return state("failed", `exited with status ${code}`, lastLines(all, 5));
}

// The per-model outcomes of a finished run, as «<model>: <status>» and the reason.
export function outcomeEntries(run) {
  if (!run) return [];
  if (run.outcomes_error) return [{ text: String(run.outcomes_error), reason: null }];
  const outcomes = Array.isArray(run.outcomes) ? run.outcomes : [];
  return outcomes.map((outcome) => ({
    text: `${outcome.model}: ${outcome.status}`,
    reason: outcome.reason === null || outcome.reason === undefined ? null : String(outcome.reason),
  }));
}

// Python's shlex.quote, so that the command reads as the one the server runs.
export function shellQuote(text) {
  if (text === "") return "''";
  if (!/[^\w@%+=:,./-]/.test(text)) return text;
  return `'${text.replace(/'/g, "'\"'\"'")}'`;
}

// The summary of the loaded configuration, or null while it is missing or stale.
function currentSummary(state) {
  const config = state.session && state.session.config;
  const summary = state.summary;
  if (!config || !summary.data || summary.key !== `${config.path}|${config.sha256}`) return null;
  return summary.data;
}

function fastRefused(state) {
  const summary = currentSummary(state);
  return Boolean(summary && summary.comparison_enabled === true);
}

// Why both Run buttons are disabled, or "" when they are enabled.
export function runGate(state) {
  const config = state.session && state.session.config;
  if (!config) return NO_CONFIG;
  if (state.ui.configDraft !== null) return UNSAVED;
  const validation = config.validation || {};
  if (validation.valid !== true) return validation.message || "The configuration is not valid.";
  if (runningRun(state)) return RUNNING;
  if (state.ui.mode === "fast" && fastRefused(state)) return FAST_REFUSED;
  return "";
}

function report(store, error) {
  const text = error && error.message ? error.message : String(error);
  // mutate has already reloaded the state and shown a stale revision.
  if (!text.startsWith(STALE)) notify(store, "error", text);
}

let starting = false;

async function startRun(store, rerender) {
  const state = store.get();
  if (starting || runGate(state)) return;
  starting = true;
  rerender();
  try {
    await mutate(store, "runs", { config: state.session.config.path, mode: state.ui.mode });
    store.setUi({ selectedRun: null });
  } catch (error) {
    report(store, error);
  } finally {
    starting = false;
    rerender();
  }
}

async function cancelRun(store) {
  const run = runningRun(store.get());
  if (!run) return;
  try {
    await mutate(store, `runs/${encodeURIComponent(run.id)}/cancel`, {});
  } catch (error) {
    report(store, error);
  }
}

function setText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

// While a fit runs, a Run button reads as that state: «Running…», data-state="running".
function showRunning(button, running) {
  setText(button, running ? RUNNING_LABEL : "Run");
  if (running) button.dataset.state = "running";
  else delete button.dataset.state;
}

// The reason «A fit is running.» reports a state, not a step to take: data-kind="status".
function markStatus(reason, gate) {
  if (gate === RUNNING) reason.dataset.kind = "status";
  else delete reason.dataset.kind;
}

function plain(value) {
  if (value === null || value === undefined) return "null";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

// Settings as «key value» pairs joined by « · », nested keys dotted; a no-break space
// keeps each key with its value.
function settingsText(settings) {
  const pairs = [];
  const walk = (value, prefix) => {
    for (const [key, item] of Object.entries(value)) {
      const name = prefix ? `${prefix}.${key}` : key;
      if (item !== null && typeof item === "object" && !Array.isArray(item)) walk(item, name);
      else pairs.push(`${name}\u00A0${plain(item)}`);
    }
  };
  if (settings && typeof settings === "object") walk(settings, "");
  return pairs.join(" · ");
}

// Declared values are shown as declared, never rounded: a string as given, a number in its
// shortest round-trip form; a missing bound reads «—».
function bound(value) {
  if (typeof value === "string") return value;
  return typeof value === "number" ? String(value) : "—";
}

const PRIOR_KEYS = ["type", "lower", "upper", "relative_to"];

function boundsText(prior) {
  const lower = prior.lower;
  const upper = prior.upper;
  const missing = (value) => value === null || value === undefined;
  if (missing(lower) && missing(upper)) {
    const others = Object.entries(prior).filter(([key]) => !PRIOR_KEYS.includes(key));
    if (others.length) {
      // As declared too: plain() gives a number as String(value), never rounded.
      return others.map(([key, value]) => `${key} ${plain(value)}`).join(" · ");
    }
  }
  return `${bound(lower)} – ${bound(upper)}`;
}

function priorTable(title, tag, priors, labels) {
  const rows = Object.entries(priors || {}).map(([name, prior]) => {
    const declared = prior || {};
    const label = labels && labels[name] ? labelNodes(labels[name]) : name;
    return el("tr", { dataset: { arg: name } },
      el("td", {}, label),
      el("td", { class: "ty" }, declared.type === null || declared.type === undefined
        ? "—" : plain(declared.type)),
      el("td", { class: "bd" }, boundsText(declared)),
      el("td", { class: "src" }, declared.relative_to ? plain(declared.relative_to) : ""));
  });
  const about = Object.values(priors || {}).some((prior) => prior && prior.relative_to);
  const head = el("tr", {}, el("th", {}, "param"), el("th", {}, "type"), el("th", {}, "bounds"),
    el("th", {}, "about"));
  // 320 px in all, the inspector's width; the type column holds «log_uniform» at 12 px.
  const widths = ["52px", "88px", "116px", "64px"];
  const columns = el("colgroup", {}, widths.map((width) => el("col", { style: { width } })));
  return el("section", { class: "sec" },
    el("h3", {}, title, el("span", { class: ["tag", "mono"] }, tag)),
    el("table", { class: ["dense", "priors2"] }, columns, el("thead", {}, head),
      el("tbody", {}, rows)),
    about ? el("p", { class: "tnote" }, "bounds about the target position") : null);
}

function configurationSections(summary, mode) {
  if (!summary) return [];
  const settings = mode === "fast" ? summary.fast : summary.sampler;
  const models = Array.isArray(summary.models) ? summary.models : [];
  const labels = summary.labels || {};
  const sections = [
    el("section", { class: "sec" },
      el("h3", {}, "Settings", el("span", { class: ["tag", "mono"] }, mode)),
      el("p", { class: "mono" }, settingsText(settings) || "—")),
    el("section", { class: "sec" },
      el("h3", {}, "Models", el("span", { class: "tag" }, "each fitted separately")),
      el("div", { class: ["keylist", "mono"] }, models.map((name) => el("span", {}, name)))),
  ];
  for (const model of models) {
    const priors = summary.priors ? summary.priors[model] : null;
    sections.push(priorTable("Priors", model, priors, labels[model]));
  }
  const background = summary.background;
  if (background && background.priors) {
    const first = models.length ? labels[models[0]] : null;
    sections.push(priorTable("Background priors", `background: ${plain(background.model)}`,
      background.priors, first));
  }
  return sections;
}

function statusNodes(state) {
  const run = consoleRun(state);
  const lines = run ? state.logs[run.id] || [] : [];
  const current = runState(run, lines);
  if (!run) return { kind: current.kind, nodes: [] };
  const nodes = [
    el("p", {},
      el("span", { class: "mono" }, `${clockTime(run.started)} · ${plain(run.mode)} · `),
      el("span", { class: ["runstate", current.kind] }, current.text)),
  ];
  if (current.detail.length) {
    nodes.push(el("ul", { class: "log" }, current.detail.map((line) => el("li", {}, line))));
  }
  if (current.reused) nodes.push(el("p", { class: "note" }, "accepted products reused"));
  const outcomes = outcomeEntries(run);
  if (outcomes.length) {
    nodes.push(el("ul", { class: "outcomes" }, outcomes.map((entry) => el("li", {},
      el("span", { class: "mono" }, entry.text),
      entry.reason ? el("span", { class: "muted" }, ` · ${entry.reason}`) : null))));
  }
  return { kind: current.kind, nodes };
}

let groups = 0;

const runView = {
  name: "run.default",
  functions: ["run_fast", "run_evidence", "cancel"],
  mount(element, store) {
    groups += 1;
    const group = `mode-${groups}`;
    const boxes = {};
    const inputs = {};
    const fastReason = el("p", { class: "why", dataset: { out: "fast-reason" } });
    for (const mode of MODES) {
      inputs[mode] = el("input", {
        type: "radio",
        name: group,
        dataset: { field: "mode", arg: mode },
        on: { change: () => store.setUi({ mode }) },
      });
      boxes[mode] = el("div", {
        class: "modebox",
        on: {
          click: (event) => {
            if (event.target !== inputs[mode] && !inputs[mode].disabled) inputs[mode].click();
          },
        },
      },
      el("h4", {}, el("label", {}, inputs[mode], " ", mode)),
      el("p", {}, MODE_DESCRIPTIONS[mode]),
      mode === "fast" ? fastReason : null);
    }
    // The three blocks are marked, so that a layout may order them.
    const modeSection = el("section", { class: "sec", dataset: { part: "mode" } },
      el("h3", {}, "Mode"),
      el("div", { class: ["two-col", "modes2"], role: "radiogroup", "aria-label": "Mode" },
        boxes.fast, boxes.evidence));
    const configured = el("div", { dataset: { part: "configured" } });
    const command = el("p", { class: "mono", dataset: { out: "run-command" } });
    const runButton = el("button", {
      class: ["btn", "primary"],
      type: "button",
      on: { click: () => startRun(store, () => render(store.get(), true)) },
    }, "Run");
    const cancelButton = el("button", {
      class: "btn",
      type: "button",
      dataset: { fn: "cancel" },
      on: { click: () => cancelRun(store) },
    }, "Cancel");
    const reason = el("p", { class: "why", dataset: { out: "run-reason" } });
    const status = el("div", { class: "runstatus", dataset: { out: "run-status" } });
    const runSection = el("section", { class: "sec", dataset: { part: "command" } },
      el("h3", {}, "Command"), command,
      el("div", { class: "btnrow" }, runButton, cancelButton), reason, status);
    element.append(modeSection, configured, runSection);

    let seenSummary;
    let seenMode;
    let seenStatus;
    const render = (state, force = false) => {
      const mode = state.ui.mode;
      const refused = fastRefused(state);
      for (const name of MODES) {
        inputs[name].checked = name === mode;
        boxes[name].classList.toggle("on", name === mode);
      }
      inputs.fast.disabled = refused;
      boxes.fast.classList.toggle("disabled", refused);
      setText(fastReason, refused ? FAST_REFUSED : "");
      const summary = currentSummary(state);
      if (force || summary !== seenSummary || mode !== seenMode) {
        seenSummary = summary;
        seenMode = mode;
        configured.replaceChildren(...configurationSections(summary, mode));
      }
      const config = state.session && state.session.config;
      setText(command, config ? `baymorph run ${shellQuote(config.path)} --mode ${mode}` : "");
      const gate = runGate(state);
      const running = runningRun(state) !== null;
      runButton.dataset.fn = `run_${mode}`;
      runButton.title = `Run the ${mode} mode`;
      runButton.disabled = Boolean(gate) || starting;
      showRunning(runButton, running);
      cancelButton.disabled = !running;
      setText(reason, gate);
      markStatus(reason, gate);
      const run = consoleRun(state);
      const marks = [run, run ? state.logs[run.id] : null];
      if (force || !seenStatus || marks.some((mark, index) => mark !== seenStatus[index])) {
        seenStatus = marks;
        const current = statusNodes(state);
        status.dataset.state = current.kind;
        status.replaceChildren(...current.nodes);
      }
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

export const runButton = {
  name: "run.runButton",
  functions: [],
  mount(element, store) {
    const reason = el("span", { class: "reason" });
    const button = el("button", {
      class: ["btn", "primary"],
      type: "button",
      on: { click: () => startRun(store, () => render(store.get())) },
    }, "Run");
    element.append(reason, button);
    const render = (state) => {
      const mode = state.ui.mode;
      const gate = runGate(state);
      button.dataset.fn = `run_${mode}`;
      button.title = `Run the ${mode} mode`;
      button.disabled = Boolean(gate) || starting;
      showRunning(button, runningRun(state) !== null);
      setText(reason, gate);
      markStatus(reason, gate);
      reason.title = gate;
      reason.hidden = !gate;
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

export default runView;
