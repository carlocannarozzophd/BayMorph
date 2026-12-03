// One state for the whole page: a mirror of the server's session, the loaded data
// and a `ui` slice. Components render from it and never keep copies of session data.

export const MAX_LOG_LINES = 5000;

// The initial state; every key is always present.
export function initialState(layout = "pro") {
  return {
    revision: 0,
    connection: "connecting",
    session: null,
    ui: {
      layout,
      layoutEpoch: 0,
      step: "open",
      map: "reef",
      stretch: "asinh",
      zoom: "fit",
      pan: { x: 0, y: 0 },
      mode: "fast",
      openPath: "",
      openHdu: "",
      filesDir: "",
      configPath: "",
      configDraft: null,
      configBase: null,
      saveAsName: "",
      validation: null,
      gainDraft: { source: null, value: "" },
      commentsDropped: false,
      layers: {
        cutout: { visible: true, opacity: 1 },
        fitting_mask: { visible: true, opacity: 0.6 },
      },
      bottomTab: "console",
      folds: {},
      overlay: null,
      selectedRun: null,
      resultsModel: null,
      notices: [],
    },
    logs: {},
    image: { key: null, meta: null, pixels: null, error: null },
    summary: { key: null, data: null, error: null },
    results: {
      key: null,
      run: null,
      query: null,
      payload: null,
      arrays: {},
      cornerUrl: null,
      cornerLargeUrl: null,
      error: null,
    },
  };
}

// set shallow-merges the top level, setUi the ui slice. Subscribers are called
// once per microtask after one or more changes, with the newest state.
export function createStore(initial) {
  let state = initial;
  let queued = false;
  const subscribers = new Set();

  // A subscriber that throws is reported (console, the window's error event) and the
  // others still run: one broken component must not stop the image and results loaders.
  const emit = () => {
    queued = false;
    for (const fn of [...subscribers]) {
      if (!subscribers.has(fn)) continue;
      try {
        fn(state);
      } catch (error) {
        reportError(error);
      }
    }
  };
  const schedule = () => {
    if (!queued) {
      queued = true;
      queueMicrotask(emit);
    }
  };

  return {
    get: () => state,
    set(patch) {
      state = { ...state, ...patch };
      schedule();
    },
    setUi(patch) {
      state = { ...state, ui: { ...state.ui, ...patch } };
      schedule();
    },
    subscribe(fn) {
      subscribers.add(fn);
      return () => subscribers.delete(fn);
    },
  };
}

let lastNotice = 0;

// Add a notice ("info", "warn" or "error") and return its id.
export function notify(store, kind, text) {
  lastNotice += 1;
  const id = String(lastNotice);
  store.setUi({ notices: [...store.get().ui.notices, { id, kind, text: String(text) }] });
  return id;
}

export function dismiss(store, id) {
  const notices = store.get().ui.notices.filter((notice) => notice.id !== String(id));
  store.setUi({ notices });
}

function startedTime(run) {
  const time = Date.parse(run && run.started);
  return Number.isFinite(time) ? time : -Infinity;
}

// The run with the largest start time, or null.
export function latestRun(state) {
  const runs = (state.session && state.session.runs) || [];
  let latest = null;
  for (const run of runs) {
    if (latest === null || startedTime(run) >= startedTime(latest)) latest = run;
  }
  return latest;
}

// A run whose status is "running", or null.
export function runningRun(state) {
  const runs = (state.session && state.session.runs) || [];
  return runs.find((run) => run.status === "running") || null;
}

// The run the console shows: the selected one, else the latest.
export function consoleRun(state) {
  const runs = (state.session && state.session.runs) || [];
  const selected = state.ui.selectedRun;
  if (selected !== null && selected !== undefined) {
    const run = runs.find((item) => item.id === selected);
    if (run) return run;
  }
  return latestRun(state);
}
