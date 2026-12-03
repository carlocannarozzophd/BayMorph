// Results inspector, the MASK panel counts and the Masks inspector.
//
// Everything shown comes from the store's results: the server's answer for one model of one
// finished run, and the arrays of its cutout. The page computes no statistic of its own: it
// shows the package's numbers, flags and notes as given. Untrusted text enters the page only
// through el and text nodes.

import { el, formatCount, formatFixed, formatNumber } from "../dom.js";
import { latestRun } from "../store.js";

const NO_RESULTS = "No finished results.";
const NO_POSTERIOR = "no posterior in the products";
const NO_MASK = "The fit's mask appears after a finished fit.";
const NO_EDITING = "Mask editing is not yet available in this preview.";
const CONVENTION = "True = excluded, False = used by the likelihood";
const EVIDENCE_CHECKS = "The fast-mode checks do not apply to an evidence fit.";
const FLAGS_NOTE =
  "A raised flag marked unreliable makes the fast posterior unreliable: for that target, " +
  "run the evidence mode.";
const FINISHED = ["complete", "unreliable"];
const MAX_DEPTH = 16;

const GREEK = {
  alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ϵ", varepsilon: "ε",
  theta: "θ", vartheta: "ϑ", kappa: "κ", lambda: "λ", mu: "μ", nu: "ν", xi: "ξ",
  pi: "π", rho: "ρ", sigma: "σ", tau: "τ", phi: "ϕ", varphi: "φ", chi: "χ", psi: "ψ",
  omega: "ω", Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ", Sigma: "Σ", Phi: "Φ",
  Psi: "Ψ", Omega: "Ω",
};

// Index of the brace that closes the one at `open`, or -1 when it is unbalanced.
function closingBrace(text, open) {
  let level = 0;
  for (let index = open; index < text.length; index += 1) {
    const character = text[index];
    if (character === "\\") {
      index += 1;
    } else if (character === "{") {
      level += 1;
    } else if (character === "}") {
      level -= 1;
      if (level === 0) return index;
    }
  }
  return -1;
}

// The argument of _ or ^ that starts at `start`: a group, a macro or one character.
function scriptArgument(text, start) {
  const character = text[start];
  if (character === undefined || character === "}" || /\s/.test(character)) return null;
  if (character === "{") {
    const close = closingBrace(text, start);
    return close < 0 ? null : { content: text.slice(start + 1, close), end: close + 1 };
  }
  if (character === "\\") {
    const name = /^[A-Za-z]+/.exec(text.slice(start + 1));
    const end = start + 1 + (name ? name[0].length : 1);
    return end > text.length ? null : { content: text.slice(start, end), end };
  }
  return { content: character, end: start + 1 };
}

function appendLatex(parent, text, depth) {
  let buffer = "";
  const flush = () => {
    if (buffer) parent.appendChild(document.createTextNode(buffer));
    buffer = "";
  };
  let index = 0;
  while (index < text.length) {
    const character = text[index];
    if (character === "\\") {
      const name = /^[A-Za-z]+/.exec(text.slice(index + 1));
      if (name) {
        const macro = name[0];
        const after = index + 1 + macro.length;
        if (Object.hasOwn(GREEK, macro)) {
          buffer += GREEK[macro];
          index = after;
          continue;
        }
        const close = text[after] === "{" ? closingBrace(text, after) : -1;
        if (macro === "mathrm" && close > after && depth < MAX_DEPTH) {
          flush();
          appendLatex(parent, text.slice(after + 1, close), depth + 1);
          index = close + 1;
          continue;
        }
        // An unknown macro stays verbatim, with the group that follows it.
        const end = close > after ? close + 1 : after;
        buffer += text.slice(index, end);
        index = end;
        continue;
      }
      if (text[index + 1] === "_") {
        buffer += "_";
        index += 2;
        continue;
      }
      buffer += character;
      index += 1;
      continue;
    }
    if ((character === "_" || character === "^") && depth < MAX_DEPTH) {
      const argument = scriptArgument(text, index + 1);
      if (argument) {
        flush();
        const script = el(character === "_" ? "sub" : "sup", {});
        appendLatex(script, argument.content, depth + 1);
        parent.appendChild(script);
        index = argument.end;
        continue;
      }
    }
    if (character === "{" && depth < MAX_DEPTH) {
      const close = closingBrace(text, index);
      if (close > index) {
        flush();
        appendLatex(parent, text.slice(index + 1, close), depth + 1);
        index = close + 1;
        continue;
      }
    }
    buffer += character;
    index += 1;
  }
  flush();
}

// The package's LaTeX parameter label as text nodes, with <sub> and <sup>. What it does not
// understand stays verbatim; it never throws.
export function labelNodes(latex) {
  const fragment = document.createDocumentFragment();
  let text = latex === null || latex === undefined ? "" : String(latex);
  if (text.length >= 2 && text.startsWith("$") && text.endsWith("$")) text = text.slice(1, -1);
  try {
    appendLatex(fragment, text, 0);
  } catch {
    fragment.replaceChildren(document.createTextNode(text));
  }
  return fragment;
}

// A run's start time as local hh:mm:ss.
export function clockTime(iso) {
  const moment = new Date(iso);
  if (Number.isNaN(moment.getTime())) return "—";
  const pad = (value) => String(value).padStart(2, "0");
  return `${pad(moment.getHours())}:${pad(moment.getMinutes())}:${pad(moment.getSeconds())}`;
}

function section(title, tag, ...children) {
  const head = el("h3", {}, title, tag ? el("span", { class: ["tag", "mono"] }, tag) : null);
  return el("section", { class: "sec" }, head, ...children);
}

function pairs(entries, className = "kv") {
  return el("dl", { class: className }, entries.map(([key, value]) => [
    el("dt", {}, key),
    el("dd", {}, value),
  ]));
}

// A scalar from the server as text, as given; «—» when missing.
function plain(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return JSON.stringify(value);
}

function yesNo(value) {
  if (value === true) return "yes";
  if (value === false) return "no";
  return "—";
}

function runOf(state, id) {
  const runs = (state.session && state.session.runs) || [];
  return runs.find((run) => run.id === id) || null;
}

function finishedModels(run) {
  const outcomes = (run && Array.isArray(run.outcomes)) ? run.outcomes : [];
  return outcomes.filter((outcome) => FINISHED.includes(outcome.status))
    .map((outcome) => outcome.model);
}

function labelOf(payload, parameter) {
  const rows = Array.isArray(payload.table) ? payload.table : [];
  const row = rows.find((item) => item.parameter === parameter);
  return row && row.label ? labelNodes(row.label) : document.createTextNode(String(parameter));
}

function labelList(payload, names) {
  if (!Array.isArray(names) || names.length === 0) return "none";
  return names.flatMap((name, index) => [index ? ", " : null, labelOf(payload, name)]);
}

// A path relative to the project root when it lies inside it, else as given.
function inProject(state, path) {
  const root = state.session && state.session.project;
  if (typeof root !== "string" || root === "" || !path.startsWith(root)) return path;
  const rest = path.slice(root.length);
  if (rest[0] !== "/" && rest[0] !== "\\") return path;
  return rest.slice(1) || path;
}

function runSection(state, store, group) {
  const results = state.results;
  const payload = results.payload;
  const run = runOf(state, results.run);
  const latest = latestRun(state);
  const models = finishedModels(run);
  const runText = [
    el("span", { class: "mono" }, run ? clockTime(run.started) : "—"),
    " · ",
    el("span", { class: "mono" }, results.run || "—"),
  ];
  if (!latest || latest.id !== results.run) {
    runText.push(el("span", { class: "warn" }, " · results of an earlier run"));
  }
  let model = plain(payload.model);
  if (models.length > 1) {
    const on = (name) => (name === payload.model ? "radio on" : "radio");
    model = models.map((name) => el("label", { class: on(name) },
      el("input", {
        type: "radio",
        name: group,
        checked: name === payload.model,
        dataset: { ctl: "results-model", arg: name },
        on: { change: () => store.setUi({ resultsModel: name }) },
      }),
      el("span", { class: "mono" }, name)));
  }
  const outcome = payload.outcome || {};
  const output = payload.products_dir;
  const list = pairs([
    ["run", runText],
    ["mode", plain(payload.mode)],
    ["model", model],
    ["status", plain(outcome.status)],
    ["output", typeof output === "string" ? inProject(state, output) : plain(output)],
  ], ["kv", "runsum"]);
  list.lastChild.classList.add("path");
  if (typeof output === "string") list.lastChild.title = output;
  const reason = outcome.reason === null || outcome.reason === undefined ? null
    : el("p", { class: "msg warn", dataset: { out: "outcome-reason" } }, plain(outcome.reason));
  return section("Run", null, list, reason);
}

function reliabilitySection(payload) {
  const inference = payload.inference || {};
  const list = pairs([
    ["reliable", yesNo(inference.reliable)],
    ["Pareto k", formatNumber(inference.pareto_k)],
    ["ESS", formatNumber(inference.effective_sample_size)],
    ["modes", formatNumber(payload.modes)],
    ["calls", formatNumber(inference.calls)],
    ["seconds", formatNumber(inference.seconds)],
  ], ["kv", "set"]);
  list.dataset.out = "reliability";
  const block = section("Reliability", "fast", list);
  // An unreliable verdict is marked on the section, for each layout to signal it.
  if (inference.reliable === false) block.dataset.state = "unreliable";
  return block;
}

function flagsSection(payload) {
  const flags = payload.fast_flags || {};
  const names = Array.isArray(flags.names) ? flags.names : [];
  const unreliable = Array.isArray(flags.unreliable) ? flags.unreliable : [];
  const inference = payload.inference || {};
  const known = Array.isArray(inference.flags);
  const raised = known ? inference.flags : [];
  const shown = names.concat(raised.filter((name) => !names.includes(name)));
  const items = shown.map((name) => {
    const isRaised = raised.includes(name);
    const marks = unreliable.includes(name);
    const state = known ? (isRaised ? "raised" : "not-raised") : "unknown";
    const status = known ? (isRaised ? "raised" : "not raised") : "—";
    return el("li", { class: isRaised && marks ? "warn" : null, dataset: { arg: name, state } },
      el("span", {},
        el("span", { class: "mono" }, String(name)),
        marks ? el("div", { class: "muted" }, "makes the fit unreliable when raised") : null),
      el("span", { class: isRaised ? "st warn" : "st" }, status));
  });
  return section("Flags", null,
    el("ul", { class: "flags", dataset: { out: "flags" } }, items),
    el("p", { class: "note" }, FLAGS_NOTE));
}

function evidenceSection(payload) {
  if (payload.logz === null || payload.logz === undefined) return null;
  const error = payload.logzerr === null || payload.logzerr === undefined ? null
    : [" ± ", formatFixed(payload.logzerr, 2)];
  return section("Evidence", null, el("p", { class: "mono", dataset: { out: "lnz" } },
    el("span", { class: "ln" }, "ln"), " Z = ", formatFixed(payload.logz, 2), error));
}

function comparisonSection(payload) {
  const record = payload.bayes_factor;
  const holder = el("div", { class: "bfrow", dataset: { out: "bayes-factor" } });
  if (record === null || record === undefined) {
    holder.append(el("p", { class: "note" }, plain(payload.bayes_factor_note)));
    return section("Model comparison", null, holder);
  }
  const lines = [];
  for (const [key, value] of Object.entries(record.log_bayes_factor || {})) {
    lines.push(el("p", {}, el("span", { class: "ln" }, "ln"), " Bayes factor ",
      el("span", { class: "mono" }, key), " = ", el("span", { class: "mono" },
        formatFixed(value, 2))));
  }
  for (const [key, value] of Object.entries(record.delta_logz_error || {})) {
    if (key === "combination") {
      lines.push(el("p", {}, "combination ", el("span", { class: "mono" }, plain(value))));
    } else {
      lines.push(el("p", {}, "error of ", el("span", { class: "ln" }, "ln"), " Z difference ",
        el("span", { class: "mono" }, key), " = ", el("span", { class: "mono" },
          formatFixed(value, 2))));
    }
  }
  for (const [key, value] of Object.entries(record.bayes_factor || {})) {
    lines.push(el("p", {}, "Bayes factor ", el("span", { class: "mono" }, key), " = ",
      el("span", { class: "mono" }, formatNumber(value))));
  }
  holder.append(...lines);
  return section("Model comparison", null, holder);
}

function conflictNodes(payload, conflict) {
  if (conflict === null || conflict === undefined) return [];
  if (Array.isArray(conflict)) {
    return conflict.map((entry) => el("p", { class: "mono" },
      typeof entry === "string" ? entry : JSON.stringify(entry)));
  }
  if (typeof conflict === "object") {
    return [pairs([
      ["prior-data conflict", plain(conflict.status)],
      ["flagged", labelList(payload, conflict.flagged_parameters)],
    ])];
  }
  return [el("p", { class: "mono" }, plain(conflict))];
}

function boundarySection(payload) {
  const audit = payload.prior_boundary;
  const holder = el("div", { dataset: { out: "prior-boundary" } });
  if (audit === null || audit === undefined) {
    holder.append("—");
    return section("Prior-boundary audit", null, holder);
  }
  const warning = audit.evidence_prior_sensitivity_warning;
  const entries = [
    ["status", plain(audit.status)],
    ["flagged", labelList(payload, audit.flagged_parameters)],
  ];
  if (typeof warning === "boolean") entries.push(["evidence prior sensitivity", yesNo(warning)]);
  holder.append(pairs(entries));
  if (typeof warning === "string") holder.append(el("p", { class: ["msg", "warn"] }, warning));
  holder.append(...conflictNodes(payload, audit.prior_data_conflict));
  return section("Prior-boundary audit", null, holder);
}

function parameterSection(payload) {
  const footprint = payload.footprint || {};
  const origin = footprint.origin || {};
  const note = el("p", { class: "tnote" }, labelNodes("$x_0$"), ", ", labelNodes("$y_0$"),
    ` in cutout pixels; cutout origin in the image (x, y) = (${plain(origin.x)}, ` +
    `${plain(origin.y)}), zero-based`);
  if (!Array.isArray(payload.table)) {
    return section("Parameters", null,
      el("p", { class: "muted", dataset: { out: "param-table" } }, NO_POSTERIOR), note);
  }
  const head = el("tr", {}, el("th", {}, "param"), el("th", {}, "key"),
    el("th", { class: "n" }, "16 %"), el("th", { class: "n" }, "median"),
    el("th", { class: "n" }, "84 %"));
  const rows = payload.table.map((row) => {
    const name = String(row.parameter);
    const label = el("td", { class: "lb" },
      row.label ? labelNodes(row.label) : document.createTextNode(name));
    const key = el("td", { class: "mono", title: name }, name);
    if (row.constrained === false) {
      return el("tr", { dataset: { arg: row.parameter, state: "unconstrained" } }, label, key,
        el("td", { colspan: "3" }, `unconstrained, period ${formatNumber(row.period, 5)}`));
    }
    return el("tr", { dataset: { arg: row.parameter } }, label, key,
      el("td", { class: "n" }, formatNumber(row.q16, 5)),
      el("td", { class: "n" }, formatNumber(row.median, 5)),
      el("td", { class: "n" }, formatNumber(row.q84, 5)));
  });
  const widths = ["40px", "70px", "70px", "70px", "70px"];
  const columns = el("colgroup", {}, widths.map((width) => el("col", { style: { width } })));
  const table = el("table", { class: ["dense", "params2"], dataset: { out: "param-table" } },
    columns, el("thead", {}, head), el("tbody", {}, rows));
  return section("Parameters", null, table, note);
}

let groups = 0;

const resultsView = {
  name: "results.default",
  functions: ["results"],
  mount(element, store) {
    groups += 1;
    const group = `results-model-${groups}`;
    const root = el("div", { class: "results", dataset: { fn: "results" } });
    element.append(root);
    let seen = null;
    const render = (state) => {
      const runs = state.session ? state.session.runs : null;
      const marks = [state.results, runs, state.ui.resultsModel];
      if (seen && marks.every((mark, index) => mark === seen[index])) return;
      seen = marks;
      const results = state.results;
      const payload = results.payload;
      if (!payload) {
        root.replaceChildren(...[el("p", { class: "muted" }, NO_RESULTS),
          results.error ? el("p", { class: ["msg", "error"] }, plain(results.error)) : null,
        ].filter(Boolean));
        return;
      }
      const fast = payload.mode === "fast";
      root.replaceChildren(...[
        runSection(state, store, group),
        fast ? reliabilitySection(payload) : section("Reliability", null,
          el("p", { class: "note", dataset: { out: "reliability" } }, EVIDENCE_CHECKS)),
        fast ? flagsSection(payload) : null,
        evidenceSection(payload),
        comparisonSection(payload),
        boundarySection(payload),
        parameterSection(payload),
      ].filter(Boolean));
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

const tallies = new WeakMap();

// Counts of the fit's mask: 1 = excluded, 0 = used by the likelihood.
function maskTally(mask) {
  if (!mask || !mask.values) return null;
  if (!tallies.has(mask)) {
    let excluded = 0;
    let used = 0;
    for (const value of mask.values) {
      if (value === 1) excluded += 1;
      else if (value === 0) used += 1;
    }
    tallies.set(mask, { excluded, used });
  }
  return tallies.get(mask);
}

function countList(tally, out) {
  const list = pairs([
    ["excluded pixels", formatCount(tally.excluded)],
    ["cutout pixels used by the likelihood", formatCount(tally.used)],
  ], ["kv", "counts"]);
  if (out) list.dataset.out = out;
  for (const value of list.querySelectorAll("dd")) value.classList.add("mono");
  return list;
}

export const maskCounts = {
  name: "results.maskCounts",
  functions: [],
  mount(element, store) {
    const root = el("div", {});
    element.append(root);
    let seen;
    const render = (state) => {
      const mask = state.results.payload ? state.results.arrays.fitting_mask : null;
      if (mask === seen) return;
      seen = mask;
      const tally = maskTally(mask);
      root.replaceChildren(
        tally ? countList(tally, "mask-counts")
          : el("p", { class: "muted", dataset: { out: "mask-counts" } }, NO_MASK),
        el("p", { class: "convention" }, CONVENTION));
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

export const maskPanel = {
  name: "results.maskPanel",
  functions: [],
  mount(element, store) {
    const root = el("div", {});
    element.append(root);
    let seen;
    const render = (state) => {
      const results = state.results;
      if (results === seen) return;
      seen = results;
      const payload = results.payload;
      const tally = payload ? maskTally(results.arrays.fitting_mask) : null;
      const parts = [section("Convention", null, el("p", { class: "convention" }, CONVENTION))];
      if (!payload || !tally) {
        parts.push(section("Fit mask", null, el("p", { class: "muted" }, NO_MASK)));
      } else {
        const footprint = payload.footprint || {};
        const origin = footprint.origin || {};
        const shape = footprint.shape || {};
        parts.push(section("Fit mask", "fitting_mask", countList(tally, null), pairs([
          ["origin (x, y)", `(${plain(origin.x)}, ${plain(origin.y)}), zero-based`],
          ["shape", `${plain(shape.rows)} × ${plain(shape.columns)} (rows × columns)`],
          ["run", results.run ?? "—"],
          ["model", payload.model],
          ["mode", payload.mode],
        ], ["kv", "side"])));
      }
      parts.push(el("p", { class: "note" }, NO_EDITING));
      root.replaceChildren(...parts);
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

export default resultsView;
