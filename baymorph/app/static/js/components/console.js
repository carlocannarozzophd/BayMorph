// Bottom dock: the console run's log and the session's runs.
//
// The log lines come from the store (the replay of the run's log file merged with the live
// lines of the event stream); they are shown as text only and appended as they arrive.

import { el } from "../dom.js";
import { consoleRun } from "../store.js";
import { clockTime } from "./results.js";
import { outcomeEntries, runState } from "./run.js";

const MAX_LINES = 5000;
const BOTTOM_SLACK = 24;

function sameStart(shown, next) {
  if (shown.length > next.length) return false;
  for (let index = 0; index < shown.length; index += 1) {
    if (shown[index] !== next[index]) return false;
  }
  return true;
}

// How many lines left the front of `shown` when `next` kept its end (the newest lines are
// kept), or -1 when `next` is not such a continuation.
function shiftOf(shown, next) {
  let tries = 0;
  for (let shift = 1; shift < shown.length && tries < 3; shift += 1) {
    if (shown[shift] !== next[0]) continue;
    tries += 1;
    const kept = shown.length - shift;
    if (kept > next.length) continue;
    let same = true;
    for (let index = 0; index < kept && same; index += 1) {
      same = shown[shift + index] === next[index];
    }
    if (same) return shift;
  }
  return -1;
}

function scrollerOf(node) {
  for (let item = node; item; item = item.parentElement) {
    const overflow = getComputedStyle(item).overflowY;
    if (overflow === "auto" || overflow === "scroll") return item;
  }
  return document.scrollingElement;
}

const consoleView = {
  name: "console.default",
  functions: ["log"],
  mount(element, store) {
    const head = el("div", { class: "console-head" });
    const list = el("ul", { class: "log", dataset: { fn: "log", out: "console-lines" } });
    element.append(head, list);
    let scroller = null;
    let shownRun;
    let shownHead = null;
    let shown = [];

    const line = (text) => el("li", {}, text);
    const render = (state) => {
      const run = consoleRun(state);
      const id = run ? run.id : null;
      const headText = run ? `${run.id}\n${run.shown_command}` : "";
      if (headText !== shownHead) {
        shownHead = headText;
        head.replaceChildren(...(run ? [
          el("span", { class: "k" }, "run"),
          el("span", { class: "mono" }, String(run.shown_command)),
          el("span", { class: ["mono", "muted"] }, String(run.id)),
        ] : []));
      }
      const next = ((id && state.logs[id]) || []).slice(-MAX_LINES);
      if (!scroller) scroller = scrollerOf(list);
      const bottom = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
      const follow = bottom <= BOTTOM_SLACK;
      if (id !== shownRun) {
        shownRun = id;
        list.replaceChildren(...next.map(line));
      } else if (sameStart(shown, next)) {
        if (next.length === shown.length) return;
        list.append(...next.slice(shown.length).map(line));
      } else {
        const shift = shiftOf(shown, next);
        if (shift > 0) {
          for (let index = 0; index < shift; index += 1) list.firstChild.remove();
          list.append(...next.slice(shown.length - shift).map(line));
        } else {
          list.replaceChildren(...next.map(line));
        }
      }
      shown = next;
      if (follow) scroller.scrollTop = scroller.scrollHeight;
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

function newestFirst(runs) {
  const time = (run) => {
    const value = Date.parse(run.started);
    return Number.isFinite(value) ? value : -Infinity;
  };
  return [...runs].sort((a, b) => time(b) - time(a) || String(b.id).localeCompare(String(a.id)));
}

export const runs = {
  name: "console.runs",
  functions: [],
  mount(element, store) {
    const follow = el("button", {
      class: "btn",
      type: "button",
      dataset: { ctl: "follow-latest" },
      on: { click: () => store.setUi({ selectedRun: null }) },
    }, "Follow the latest run");
    const list = el("ul", { class: "runslist", dataset: { out: "runs-list" } });
    element.append(el("div", { class: "btnrow" }, follow), list);
    let seen = null;
    const render = (state) => {
      const all = (state.session && state.session.runs) || [];
      const selected = state.ui.selectedRun;
      const marks = [all, state.logs, selected];
      if (seen && marks.every((mark, index) => mark === seen[index])) return;
      seen = marks;
      follow.classList.toggle("pressed", selected === null);
      list.replaceChildren(...newestFirst(all).map((run) => {
        const current = runState(run, state.logs[run.id]);
        const choose = () => store.setUi({ selectedRun: run.id });
        const outcomes = outcomeEntries(run).map((entry) =>
          (entry.reason ? `${entry.text} · ${entry.reason}` : entry.text));
        return el("li", {
          class: run.id === selected ? "sel" : null,
          role: "button",
          tabindex: "0",
          dataset: { ctl: "select-run", arg: run.id, state: current.kind },
          on: {
            click: choose,
            keydown: (event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                choose();
              }
            },
          },
        },
        el("span", { class: "mono" }, clockTime(run.started)),
        " · ",
        el("span", { class: "mono" }, String(run.mode)),
        " · ",
        el("span", { class: "mono" }, String(run.shown_command)),
        " · ",
        el("span", { class: ["runstate", current.kind] }, current.text),
        current.reused ? [" · ", el("span", { class: "note" }, "accepted products reused")] : null,
        outcomes.map((text) => [" · ", el("span", { class: "muted" }, text)]));
      }));
    };
    render(store.get());
    const unsubscribe = store.subscribe(render);
    return () => {
      unsubscribe();
      element.replaceChildren();
    };
  },
};

export default consoleView;
