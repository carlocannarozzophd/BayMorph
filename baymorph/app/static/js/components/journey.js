// The step navigation of the layouts that show one step at a time: the vertical stepper
// with a summary under each step (Step by step), the journey rail (Simple), and the
// footer with Back and Continue. Every word comes from flow.js, so the three read the
// same; a click only changes the hash route. Navigation is free: a step's «Continue»
// waits for its own decision, but every step can be opened from the stepper or the rail.
import { el } from "../dom.js";
import {
  STEP_LABELS,
  continueGate,
  nextStep,
  previousStep,
  reportsState,
  stepIndex,
  stepState,
  stepSummary,
} from "../flow.js";
import { STEPS, navigate } from "../router.js";

function setText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

function markState(item, button, state) {
  item.dataset.state = state;
  if (state === "current") button.setAttribute("aria-current", "step");
  else button.removeAttribute("aria-current");
}

// The four steps in a column, each with its number, its state and its summary.
export const stepper = {
  name: "journey.stepper",
  functions: ["steps"],
  mount(element, store) {
    const rows = STEPS.map((step) => {
      const tag = el("span", { class: "tag", dataset: { out: "step-state" } });
      const summary = el("span", { class: "summary", dataset: { out: "step-summary" } });
      const button = el("button", {
        type: "button",
        class: "stepbtn",
        dataset: { fn: "steps", arg: step },
        on: { click: () => navigate(step) },
      },
      el("span", { class: "num", "aria-hidden": "true", text: String(stepIndex(step) + 1) }),
      el("span", { class: "body" },
        el("span", { class: "head" }, el("span", { class: "label", text: STEP_LABELS[step] }),
          tag),
        summary));
      const item = el("li", { class: "stepitem", dataset: { step } }, button);
      return { step, item, button, tag, summary };
    });
    element.append(el("nav", { class: "stepper", "aria-label": "Steps" },
      el("p", { class: "stepper-title", text: "Steps" }),
      el("ol", {}, rows.map((row) => row.item))));
    const render = (state) => {
      for (const row of rows) {
        const current = stepState(state, row.step);
        markState(row.item, row.button, current);
        setText(row.tag, current);
        setText(row.summary, stepSummary(state, row.step));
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

// The four steps on one line, joined by a track; the current one is lit.
export const rail = {
  name: "journey.rail",
  functions: ["steps"],
  mount(element, store) {
    const nodes = STEPS.map((step) => {
      const button = el("button", {
        type: "button",
        class: "railbtn",
        dataset: { fn: "steps", arg: step },
        title: STEP_LABELS[step],
        on: { click: () => navigate(step) },
      }, el("span", { class: "dot", "aria-hidden": "true" }),
      el("span", { class: "label", text: STEP_LABELS[step] }));
      const item = el("li", { class: "railitem", dataset: { step } }, button);
      return { step, item, button };
    });
    const list = [];
    nodes.forEach((node, index) => {
      if (index > 0) list.push(el("li", { class: "track", "aria-hidden": "true" }));
      list.push(node.item);
    });
    element.append(el("nav", { class: "rail", "aria-label": "Steps" }, el("ol", {}, list)));
    const render = (state) => {
      for (const node of nodes) {
        const current = stepState(state, node.step);
        markState(node.item, node.button, current);
        node.button.title = `${STEP_LABELS[node.step]}: ${stepSummary(state, node.step)}`;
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

// Back and Continue for the current step, with the reason a Continue waits. The step
// number in the Continue label is a span that a layout may hide.
export const stepFooter = {
  name: "journey.stepFooter",
  functions: [],
  mount(element, store) {
    const back = el("button", {
      type: "button",
      class: ["btn", "back"],
      dataset: { ctl: "back" },
      on: {
        click: () => {
          const target = previousStep(store.get().ui.step);
          if (target) navigate(target);
        },
      },
    }, "Back");
    const stepNumber = el("span", { class: "stepno" });
    const stepLabel = el("span", { class: "steplabel" });
    const go = el("button", {
      type: "button",
      class: ["btn", "primary", "continue"],
      dataset: { ctl: "continue" },
      on: {
        click: () => {
          const state = store.get();
          const target = nextStep(state.ui.step);
          if (target && continueGate(state, state.ui.step) === "") navigate(target);
        },
      },
    }, el("span", { class: "golabel" }, "Continue to ", stepNumber, stepLabel));
    const reason = el("p", { class: "why", dataset: { out: "continue-reason" } });
    element.append(el("div", { class: "stepfoot" }, back, el("span", { class: "spacer" }), reason,
      go));
    const render = (state) => {
      const step = state.ui.step;
      const target = nextStep(step);
      back.hidden = previousStep(step) === null;
      go.hidden = target === null;
      const gate = target === null ? "" : continueGate(state, step);
      go.disabled = Boolean(gate);
      if (target !== null) {
        setText(stepNumber, `step ${stepIndex(target) + 1}: `);
        setText(stepLabel, STEP_LABELS[target]);
      }
      setText(reason, gate);
      // A reason that reports a state, not a step to take, is marked as such.
      if (reportsState(gate)) reason.dataset.kind = "status";
      else delete reason.dataset.kind;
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
