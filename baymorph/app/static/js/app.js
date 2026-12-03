// Entry point of the page: the store, the router, the layout, the event stream and
// the loaders of the image, the configuration summary, the run logs and the results.
// Components never load these themselves: they render what the store holds.
import {
  ApiError,
  get,
  getBlobUrl,
  getBytes,
  getText,
  initToken,
  mutate,
  openEvents,
} from "./api.js";
import { FUNCTIONS } from "./functions.js";
import { DEFAULT_LAYOUT, LAYOUTS, completeness } from "./layouts/registry.js";
import { loadMaps } from "./maps.js";
import { startRouter } from "./router.js";
import {
  MAX_LOG_LINES,
  consoleRun,
  createStore,
  initialState,
  notify,
  runningRun,
} from "./store.js";

const LAYOUT_KEY = "baymorph-layout";
// One year, in seconds.
const LAYOUT_MAX_AGE = 31536000;
const FLUSH_MS = 100;
const FINISHED = ["complete", "unreliable"];
const RESULT_ARRAYS = ["data", "model", "residual", "norm_residual", "fitting_mask"];
const LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
const IMAGE_CHANGED = "The image changed on disk since the session opened it.";

// -- arrays on the wire ------------------------------------------------------------

function pair(text, what) {
  const values = String(text || "").split(",").map((item) => Number(item.trim()));
  if (values.length !== 2 || !values.every(Number.isInteger)) {
    throw new Error(`The array header ${what} is not a pair of integers: ${text}.`);
  }
  return values;
}

// {values, rows, columns, origin {x, y}, block, frame}, row 0 first.
function decodeArray(buffer, headers) {
  const [rows, columns] = pair(headers.get("X-BayMorph-Shape"), "X-BayMorph-Shape");
  const [x, y] = pair(headers.get("X-BayMorph-Origin"), "X-BayMorph-Origin");
  const block = Number(headers.get("X-BayMorph-Block"));
  const dtype = headers.get("X-BayMorph-Dtype");
  const frame = headers.get("X-BayMorph-Frame");
  const count = rows * columns;
  let values;
  if (dtype === "<f4") {
    if (buffer.byteLength !== 4 * count) throw new Error("The array bytes do not match its shape.");
    if (LITTLE_ENDIAN) {
      values = new Float32Array(buffer);
    } else {
      const view = new DataView(buffer);
      values = new Float32Array(count);
      for (let index = 0; index < count; index += 1) {
        values[index] = view.getFloat32(4 * index, true);
      }
    }
  } else if (dtype === "|u1") {
    if (buffer.byteLength !== count) throw new Error("The mask bytes do not match its shape.");
    values = new Uint8Array(buffer);
  } else {
    throw new Error(`Unknown array type ${dtype}.`);
  }
  if (!Number.isInteger(block) || block < 1) throw new Error("The array block is not valid.");
  return { values, rows, columns, origin: { x, y }, block, frame };
}

// -- the log merge -----------------------------------------------------------------

// Split a replayed log like the server's line splitter: \r\n, a lone \r and a lone
// \n each end a line. A trailing partial line is dropped while the run runs.
function splitLog(text, running) {
  const lines = text.split(/\r\n|\r|\n/);
  const tail = lines.pop();
  if (!running && tail !== "") lines.push(tail);
  return lines;
}

// The length of the longest prefix of `buffer` equal to a suffix of `replay`.
function overlap(replay, buffer) {
  for (let size = Math.min(replay.length, buffer.length); size > 0; size -= 1) {
    const start = replay.length - size;
    let same = true;
    for (let index = 0; index < size; index += 1) {
      if (buffer[index] !== replay[start + index]) {
        same = false;
        break;
      }
    }
    if (same) return size;
  }
  return 0;
}

function capped(lines) {
  return lines.length > MAX_LOG_LINES ? lines.slice(-MAX_LOG_LINES) : lines;
}

function createLogs(store) {
  const logs = {
    connection: 0,
    known: null,
    merged: new Set(),
    loading: new Set(),
    pending: new Map(),
    batch: new Map(),
    timer: null,
  };

  const flush = () => {
    logs.timer = null;
    if (logs.batch.size === 0) return;
    const next = { ...store.get().logs };
    for (const [id, lines] of logs.batch) next[id] = capped((next[id] || []).concat(lines));
    logs.batch.clear();
    store.set({ logs: next });
  };

  // A new connection: every run of its first snapshot needs a replay again.
  logs.connected = () => {
    if (logs.timer !== null) {
      clearTimeout(logs.timer);
      flush();
    }
    logs.connection += 1;
    logs.known = null;
    logs.merged.clear();
    logs.loading.clear();
    logs.pending.clear();
  };

  // Runs of the first snapshot of a connection are replayed; later runs are followed
  // live from their first line, which the stream sends after their first record.
  logs.sawRuns = (runs) => {
    if (logs.known === null) {
      logs.known = new Set(runs.map((run) => run.id));
      return;
    }
    for (const run of runs) {
      if (!logs.known.has(run.id)) logs.merged.add(run.id);
    }
  };

  logs.line = (id, line) => {
    if (logs.merged.has(id)) {
      if (!logs.batch.has(id)) logs.batch.set(id, []);
      logs.batch.get(id).push(line);
      if (logs.timer === null) logs.timer = setTimeout(flush, FLUSH_MS);
    } else {
      if (!logs.pending.has(id)) logs.pending.set(id, []);
      const pending = logs.pending.get(id);
      pending.push(line);
      if (pending.length > MAX_LOG_LINES) pending.splice(0, pending.length - MAX_LOG_LINES);
    }
  };

  const replay = async (run) => {
    const connection = logs.connection;
    const running = run.status === "running";
    logs.loading.add(run.id);
    let lines = [];
    try {
      lines = splitLog(await getText(`runs/${encodeURIComponent(run.id)}/log`), running);
    } catch (error) {
      // No replay (a missing log): keep the live lines only.
      lines = [];
    }
    if (connection !== logs.connection) return;
    const buffer = logs.pending.get(run.id) || [];
    const merged = capped(lines.concat(buffer.slice(overlap(lines, buffer))));
    logs.pending.delete(run.id);
    logs.loading.delete(run.id);
    logs.merged.add(run.id);
    store.set({ logs: { ...store.get().logs, [run.id]: merged } });
  };

  // For the console run and the running run: replay the log when it is not merged.
  logs.load = (state) => {
    if (logs.known === null || state.connection !== "open") return;
    for (const run of [consoleRun(state), runningRun(state)]) {
      if (!run || logs.merged.has(run.id) || logs.loading.has(run.id)) continue;
      if (!logs.known.has(run.id)) {
        logs.merged.add(run.id);
        continue;
      }
      replay(run);
    }
  };

  return logs;
}

// -- loaders -------------------------------------------------------------------------

function createLoaders(store) {
  const attempts = { image: null, summary: null, imageLoad: 0 };
  let summaryPath = null;

  const loadImage = async (record) => {
    attempts.imageLoad += 1;
    const load = attempts.imageLoad;
    try {
      let meta;
      try {
        meta = await get("image/meta");
      } catch (error) {
        if (!(error instanceof ApiError) || error.status !== 404) throw error;
        // A restarted server holds no image: open the session's image again.
        const answer = await mutate(store, "open", { path: record.path, hdu: record.hdu_index });
        if (answer.image && answer.image.sha256 !== record.sha256) {
          notify(store, "warn", IMAGE_CHANGED);
        }
        meta = await get("image/meta");
      }
      const { buffer, headers } = await getBytes("image/data");
      if (load !== attempts.imageLoad) return;
      if (headers.get("X-BayMorph-Image-Sha256") !== meta.image.sha256) {
        // Another image was opened meanwhile: its session change loads it.
        attempts.image = null;
        return;
      }
      const pixels = decodeArray(buffer, headers);
      store.set({ image: { key: meta.image.sha256, meta, pixels, error: null } });
    } catch (error) {
      if (load !== attempts.imageLoad) return;
      store.set({ image: { key: null, meta: null, pixels: null, error: error.message } });
    }
  };

  const image = (state) => {
    const record = state.session && state.session.image;
    if (!record) return;
    if (record.sha256 === state.image.key || record.sha256 === attempts.image) return;
    attempts.image = record.sha256;
    if (state.image.error !== null) store.set({ image: { ...state.image, error: null } });
    loadImage(record);
  };

  // Whether the session's image is being loaded. Reading results moves the session's
  // revision on (a results_viewed event), so results wait for the image: an automatic
  // reopen of the image after a server restart must not be refused as stale.
  const imagePending = (state) => {
    const record = state.session && state.session.image;
    return Boolean(record) && record.sha256 === attempts.image
      && state.image.key !== record.sha256 && state.image.error === null;
  };

  const loadSummary = async (config, key) => {
    try {
      const query = new URLSearchParams({ config: config.path });
      const { summary } = await get(`config/summary?${query}`);
      if (attempts.summary !== key) return;
      store.set({ summary: { key, data: summary, error: null } });
      if (config.path !== summaryPath) {
        summaryPath = config.path;
        const patch = {};
        if (summary && (summary.mode === "fast" || summary.mode === "evidence")) {
          patch.mode = summary.mode;
        }
        if (summary) {
          const hdu = summary.hdu;
          patch.openHdu = hdu === null || hdu === undefined ? "" : String(hdu);
        }
        store.setUi(patch);
      }
    } catch (error) {
      if (attempts.summary !== key) return;
      store.set({ summary: { key, data: null, error: error.message } });
    }
  };

  const summary = (state) => {
    const config = state.session && state.session.config;
    if (!config) {
      attempts.summary = null;
      if (state.summary.key !== null) {
        store.set({ summary: { key: null, data: null, error: null } });
      }
      return;
    }
    const key = `${config.path}|${config.sha256}`;
    if (key === state.summary.key || key === attempts.summary) return;
    attempts.summary = key;
    const validation = config.validation || {};
    if (!validation.valid) {
      const message = validation.message || "The configuration is not valid.";
      store.set({ summary: { key, data: null, error: message } });
      return;
    }
    loadSummary(config, key);
  };

  const revoke = (results) => {
    if (results.cornerUrl) URL.revokeObjectURL(results.cornerUrl);
    if (results.cornerLargeUrl) URL.revokeObjectURL(results.cornerLargeUrl);
  };

  const finishedModels = (run) => (Array.isArray(run.outcomes) ? run.outcomes : [])
    .filter((outcome) => FINISHED.includes(outcome.status))
    .map((outcome) => outcome.model);

  const target = (state) => {
    const runs = (state.session && state.session.runs) || [];
    let run = null;
    if (state.ui.selectedRun !== null && state.ui.selectedRun !== undefined) {
      run = runs.find((item) => item.id === state.ui.selectedRun) || null;
    } else {
      for (const item of runs) {
        if (item.status !== "exited" || finishedModels(item).length === 0) continue;
        if (run === null || Date.parse(item.started) >= Date.parse(run.started)) run = item;
      }
    }
    if (!run || run.status !== "exited") return null;
    const models = finishedModels(run);
    if (models.length === 0) return null;
    const model = models.includes(state.ui.resultsModel) ? state.ui.resultsModel : models[0];
    return {
      run,
      key: `${run.id}|${model}|${run.mode}`,
      query: { config: run.config, model, mode: run.mode },
    };
  };

  // A results load stops when a fit starts (the server refuses products while one
  // runs) and starts again after it; a refusal of that kind is retried then too.
  let sawRun = false;
  let retryKey = null;

  const loadResults = async (wanted) => {
    const query = new URLSearchParams(wanted.query).toString();
    const current = () => store.get().results.key === wanted.key;
    const busy = () => runningRun(store.get()) !== null;
    const update = (patch) => store.set({ results: { ...store.get().results, ...patch } });
    const abort = () => {
      if (!current()) return;
      revoke(store.get().results);
      store.set({ results: initialState().results });
    };
    try {
      if (busy()) return abort();
      // One round trip: the requests reach the server before a fit started later.
      const [answer, ...parts] = await Promise.all([
        get(`results?${query}`),
        ...RESULT_ARRAYS.map((which) => getBytes(`results/array?${query}&which=${which}`)),
      ]);
      if (!current()) return;
      const payload = answer.results;
      const arrays = {};
      RESULT_ARRAYS.forEach((which, index) => {
        arrays[which] = decodeArray(parts[index].buffer, parts[index].headers);
      });
      update({ payload, arrays });
      if (payload && payload.table !== null && payload.table !== undefined) {
        // A fit started meanwhile: the thumbnail comes with a reload after it.
        if (busy()) {
          retryKey = wanted.key;
          return;
        }
        const url = await getBlobUrl(`figures/corner.png?${query}&size=small`);
        if (!current()) {
          URL.revokeObjectURL(url);
          return;
        }
        update({ cornerUrl: url });
      }
    } catch (error) {
      if (!current()) return;
      if (error instanceof ApiError && error.status === 409) retryKey = wanted.key;
      update({ error: error.message });
    }
  };

  const results = (state) => {
    // Nothing is requested while a fit runs: the server refuses products then.
    if (runningRun(state)) {
      sawRun = true;
      return;
    }
    if (sawRun) {
      sawRun = false;
      if (retryKey !== null && retryKey === state.results.key) {
        retryKey = null;
        revoke(state.results);
        store.set({ results: initialState().results });
        return;
      }
    }
    const wanted = target(state);
    if (wanted === null) {
      if (state.results.key !== null) {
        revoke(state.results);
        store.set({ results: initialState().results });
      }
      return;
    }
    if (wanted.key === state.results.key) return;
    revoke(state.results);
    store.set({
      results: {
        ...initialState().results,
        key: wanted.key,
        run: wanted.run.id,
        query: wanted.query,
      },
    });
    loadResults(wanted);
  };

  // After a reconnection, failed loads are tried again.
  const reconnected = (state) => {
    if (state.image.error !== null) attempts.image = null;
    if (state.summary.error !== null && state.session && state.session.config
      && state.session.config.validation && state.session.config.validation.valid) {
      attempts.summary = null;
      store.set({ summary: { key: null, data: null, error: null } });
    }
    if (state.results.error !== null) {
      revoke(state.results);
      store.set({ results: initialState().results });
    }
  };

  return { image, imagePending, summary, results, reconnected };
}

// -- the chosen layout -----------------------------------------------------------------

// A layout of the registry, by name, or null: inherited names such as «constructor» are
// not layouts.
function layoutName(name) {
  return typeof name === "string" && Object.hasOwn(LAYOUTS, name) ? name : null;
}

// The layout to mount at start. The choice lives in a cookie, which belongs to the host
// and not to the port: `baymorph app` takes a free port at every start, and the
// localStorage of the page is per port. The localStorage copy of earlier pages is read
// once, when no cookie holds a choice.
function savedLayout() {
  const prefix = `${LAYOUT_KEY}=`;
  const entry = document.cookie.split(";").map((item) => item.trim())
    .find((item) => item.startsWith(prefix));
  let fromCookie = null;
  if (entry !== undefined) {
    try {
      fromCookie = layoutName(decodeURIComponent(entry.slice(prefix.length)));
    } catch {
      fromCookie = null;
    }
  }
  return fromCookie || layoutName(storedLayout()) || DEFAULT_LAYOUT;
}

// The localStorage copy, or null: a browser that blocks site data throws on any access to
// it, and the page must still start, with the cookie or the default.
function storedLayout() {
  try {
    return localStorage.getItem(LAYOUT_KEY);
  } catch {
    return null;
  }
}

function saveLayout(name) {
  document.cookie =
    `${LAYOUT_KEY}=${name}; Max-Age=${LAYOUT_MAX_AGE}; Path=/; SameSite=Strict`;
  try {
    localStorage.setItem(LAYOUT_KEY, name);
  } catch {
    // Site data blocked: the cookie, when allowed, still keeps the choice.
  }
}

// -- start ---------------------------------------------------------------------------

function applySession(store, session, always = false) {
  if (!session || !Number.isInteger(session.revision)) return;
  if (always || session.revision >= store.get().revision) {
    store.set({ session, revision: session.revision });
  }
}

function mergeRun(store, record) {
  const { session } = store.get();
  if (!session || !record || typeof record.id !== "string") return;
  const runs = Array.isArray(session.runs) ? session.runs.slice() : [];
  const index = runs.findIndex((run) => run.id === record.id);
  if (index >= 0) runs[index] = record;
  else runs.push(record);
  store.set({ session: { ...session, runs } });
}

async function start() {
  initToken();
  const root = document.getElementById("app");
  let mapsError = null;
  try {
    await loadMaps();
  } catch (error) {
    mapsError = error.message;
  }

  const store = createStore(initialState(savedLayout()));
  const page = { store, functions: FUNCTIONS, completeness: completeness(), mounts: 0 };
  window.__baymorph = page;
  if (mapsError !== null) notify(store, "error", mapsError);
  startRouter(store);

  let mounted = null;
  const mountLayout = () => {
    const { layout, layoutEpoch } = store.get().ui;
    const name = layoutName(layout) || DEFAULT_LAYOUT;
    if (mounted !== null) mounted.unmount();
    document.body.dataset.layout = name;
    mounted = { layout, layoutEpoch, unmount: LAYOUTS[name].mount(root, store) };
    page.mounts += 1;
    saveLayout(name);
  };
  mountLayout();
  store.subscribe((state) => {
    if (state.ui.layout !== mounted.layout || state.ui.layoutEpoch !== mounted.layoutEpoch) {
      mountLayout();
    }
  });

  try {
    const { session } = await get("state");
    applySession(store, session);
  } catch (error) {
    notify(store, "error", error.message);
  }

  const logs = createLogs(store);
  const loaders = createLoaders(store);
  store.subscribe((state) => {
    loaders.image(state);
    loaders.summary(state);
    logs.load(state);
    if (!loaders.imagePending(store.get())) loaders.results(store.get());
  });

  let connections = 0;
  let firstSnapshot = false;
  const onMessage = (message) => {
    if (message.type === "session") {
      const runs = (message.session && message.session.runs) || [];
      logs.sawRuns(runs);
      applySession(store, message.session, firstSnapshot);
      firstSnapshot = false;
    } else if (message.type === "run") {
      if (message.run) logs.sawRuns([message.run]);
      mergeRun(store, message.run);
    } else if (message.type === "log") {
      if (typeof message.run === "string" && typeof message.line === "string") {
        logs.line(message.run, message.line);
      }
    }
  };
  const onState = async (state) => {
    if (state !== "open") {
      if (store.get().connection !== "retrying") store.set({ connection: "retrying" });
      return;
    }
    connections += 1;
    logs.connected();
    firstSnapshot = true;
    store.set({ connection: "open" });
    if (connections > 1) {
      loaders.reconnected(store.get());
      try {
        const { session } = await get("state");
        applySession(store, session);
      } catch (_) {
        // The stream's own snapshot keeps the page current.
      }
    }
  };
  openEvents(onMessage, onState);
}

start();
