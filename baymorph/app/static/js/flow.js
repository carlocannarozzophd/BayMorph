// The four steps that every layout shares, read from the store: their labels and
// titles, why a step's «Continue» waits, the state of each step and a one-line summary.
// Pure functions of the state: the layouts that show steps one at a time (Step by step,
// Simple) take their words from here, so that the same state reads the same in each.
import { STEPS } from "./router.js";
import { latestRun, runningRun } from "./store.js";

export const STEP_LABELS = { open: "Open", masks: "Masks", run: "Run", results: "Results" };

export const STEP_TITLES = {
  open: "Open the file and the configuration",
  masks: "The masks the fit uses",
  run: "Choose the mode and run",
  results: "Results and export",
};

const NO_IMAGE = "Open a FITS file to continue.";
const NO_CONFIG = "Load a configuration to continue.";
const UNSAVED = "Save the configuration to continue: the fit runs the saved file.";
const INVALID = "The configuration is not valid.";
const READING = "Reading the configuration…";
const NO_GAIN =
  "Declare the effective gain to continue: BayMorph never fits it and has no default.";
const RUNNING = "A fit is running.";
const NO_RESULTS = "Run a fit to see its results.";
const FINISHED = ["complete", "unreliable"];

function baseName(path) {
  const parts = String(path || "").split(/[\\/]/);
  return parts[parts.length - 1] || String(path || "");
}

// The step's position in STEPS, from 0; -1 for an unknown step.
export function stepIndex(step) {
  return STEPS.indexOf(step);
}

export function previousStep(step) {
  const index = stepIndex(step);
  return index > 0 ? STEPS[index - 1] : null;
}

export function nextStep(step) {
  const index = stepIndex(step);
  return index >= 0 && index < STEPS.length - 1 ? STEPS[index + 1] : null;
}

// The summary of the loaded configuration, or null while it is missing or stale.
export function currentSummary(state) {
  const config = state.session && state.session.config;
  const summary = state.summary;
  if (!config || !summary.data || summary.key !== `${config.path}|${config.sha256}`) return null;
  return summary.data;
}

// The declared effective gain of the loaded configuration: the mapping, null when the
// configuration declares none, undefined while the configuration's summary is not read.
export function declaredGain(state) {
  const summary = currentSummary(state);
  if (!summary) return undefined;
  const gain = summary.effective_gain;
  return gain === null || gain === undefined ? null : gain;
}

// Whether a run finished with at least one model whose products can be shown.
function finishedWithResults(run) {
  if (!run || run.status !== "exited") return false;
  const outcomes = Array.isArray(run.outcomes) ? run.outcomes : [];
  return outcomes.some((outcome) => FINISHED.includes(outcome.status));
}

function anyResults(state) {
  const runs = (state.session && state.session.runs) || [];
  return state.results.key !== null || runs.some(finishedWithResults);
}

// Whether a reason a step waits for reports a state («A fit is running.») rather than
// something the user must do.
export function reportsState(reason) {
  return reason === RUNNING;
}

// Why the «Continue» of a step waits, or "" when it may go on. The last step has none.
export function continueGate(state, step) {
  if (step === "open") {
    const session = state.session || {};
    if (!session.image) return NO_IMAGE;
    const config = session.config;
    if (!config) return NO_CONFIG;
    if (state.ui.configDraft !== null) return UNSAVED;
    const validation = config.validation || {};
    if (validation.valid !== true) return validation.message || INVALID;
    const gain = declaredGain(state);
    if (gain === undefined) return state.summary.error || READING;
    if (gain === null) return NO_GAIN;
    return "";
  }
  if (step === "masks") return "";
  if (step === "run") {
    if (runningRun(state)) return RUNNING;
    return anyResults(state) ? "" : NO_RESULTS;
  }
  return "";
}

// "current", "done" or "next": done when the step's own decision has been taken.
export function stepState(state, step) {
  if (state.ui.step === step) return "current";
  if (step === "open" || step === "masks") {
    return continueGate(state, "open") === "" ? "done" : "next";
  }
  if (step === "run") return continueGate(state, "run") === "" ? "done" : "next";
  if (step === "results") return state.results.payload ? "done" : "next";
  return "next";
}

function runText(run) {
  if (run.status === "running") return "running";
  if (run.status === "interrupted") return "interrupted";
  if (run.cancelled === true) return "cancelled";
  if (run.exit_code === 0) return "finished";
  if (run.exit_code === 3) return "finished, unreliable";
  if (typeof run.exit_code === "number" && run.exit_code < 0) return "stopped by a signal";
  return "failed";
}

// A short summary of a step, from what the session and the loaded results hold.
export function stepSummary(state, step) {
  const session = state.session || {};
  if (step === "open") {
    const parts = [session.image ? baseName(session.image.path) : "no file open"];
    parts.push(session.config ? baseName(session.config.path) : "no configuration");
    const gain = declaredGain(state);
    if (gain === null) parts.push("effective gain not declared");
    else if (gain !== undefined) parts.push("effective gain declared");
    return parts.join(" · ");
  }
  if (step === "masks") {
    return state.results.payload ? "the masks of the shown fit" : "shown after a finished fit";
  }
  if (step === "run") {
    const run = runningRun(state) || latestRun(state);
    if (!run) return "no run yet";
    const models = (Array.isArray(run.outcomes) ? run.outcomes : []).map((item) => item.model);
    const summary = currentSummary(state);
    const names = models.length ? models
      : (summary && Array.isArray(summary.models) ? summary.models : []);
    return [String(run.mode), ...names.slice(0, 2), runText(run)].join(" · ");
  }
  if (step === "results") {
    const payload = state.results.payload;
    if (!payload) return anyResults(state) ? "loading" : "after a finished fit";
    const parts = [String(payload.mode), String(payload.model)];
    if (payload.mode === "fast") {
      const reliable = payload.inference ? payload.inference.reliable : undefined;
      parts.push(`reliable: ${reliable === true ? "yes" : reliable === false ? "no" : "—"}`);
    }
    return parts.join(" · ");
  }
  return "";
}
