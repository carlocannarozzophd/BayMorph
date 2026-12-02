// The API client: every request to the server goes through this module, with the
// session token in the X-BayMorph-Token header. Routes are given without /api/v1/.
import { notify } from "./store.js";

const API = "/api/v1/";
const TOKEN_KEY = "baymorph-token";
const STALE_PREFIX = "The session is at revision";
const UNREACHABLE = "The server cannot be reached.";

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

// Keep the token of ?token= for this tab and remove it from the address.
export function initToken() {
  const params = new URLSearchParams(window.location.search);
  const given = params.get("token");
  if (given) {
    sessionStorage.setItem(TOKEN_KEY, given);
    params.delete("token");
    const rest = params.toString();
    const address = window.location.pathname + (rest ? `?${rest}` : "") + window.location.hash;
    history.replaceState(history.state, "", address);
  }
  return sessionStorage.getItem(TOKEN_KEY);
}

function headers(extra = {}) {
  return { "X-BayMorph-Token": sessionStorage.getItem(TOKEN_KEY) || "", ...extra };
}

async function request(route, options = {}) {
  let response;
  try {
    response = await fetch(API + route, { ...options, headers: headers(options.headers) });
  } catch (error) {
    if (error && error.name === "AbortError") throw error;
    throw new ApiError(0, UNREACHABLE);
  }
  if (response.ok) return response;
  let message = `HTTP ${response.status}`;
  try {
    const body = await response.json();
    if (body && typeof body.error === "string") message = body.error;
  } catch (_) {
    // Not a JSON body: keep «HTTP <status>».
  }
  throw new ApiError(response.status, message);
}

async function readJson(response) {
  try {
    return await response.json();
  } catch (_) {
    throw new ApiError(response.status, `HTTP ${response.status}`);
  }
}

export async function get(route) {
  return readJson(await request(route));
}

// Text decoded as UTF-8, an undecodable byte becoming U+FFFD.
export async function getText(route) {
  const response = await request(route);
  const buffer = await response.arrayBuffer();
  return new TextDecoder("utf-8", { fatal: false }).decode(buffer);
}

export async function getBytes(route) {
  const response = await request(route);
  return { buffer: await response.arrayBuffer(), headers: response.headers };
}

// An object URL of the answer; the caller revokes it.
export async function getBlobUrl(route) {
  const response = await request(route);
  return URL.createObjectURL(await response.blob());
}

export async function post(route, body) {
  const response = await request(route, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return readJson(response);
}

// The only way to send the mutating requests (open, config/load, config/save, runs,
// runs/<id>/cancel): it sends the revision the page saw, keeps the newest revision
// of the answer, and after a stale-revision refusal reloads the session and shows
// the message. It never retries.
export async function mutate(store, route, body = {}) {
  const sent = { ...body, revision: store.get().revision };
  try {
    const answer = await post(route, sent);
    if (answer && Number.isInteger(answer.revision)) {
      const revision = Math.max(store.get().revision, answer.revision);
      if (revision !== store.get().revision) store.set({ revision });
    }
    return answer;
  } catch (error) {
    const stale = error instanceof ApiError && error.status === 409
      && error.message.startsWith(STALE_PREFIX);
    if (stale) {
      try {
        const { session } = await get("state");
        if (session && Number.isInteger(session.revision)) {
          store.set({ session, revision: session.revision });
        }
      } catch (_) {
        // The stream re-syncs the session after a reconnection.
      }
      notify(store, "warn", error.message);
    }
    throw error;
  }
}

// A failing handler must not end the stream: its error is rethrown on its own.
function deliver(onMessage, message) {
  try {
    onMessage(message);
  } catch (error) {
    setTimeout(() => {
      throw error;
    }, 0);
  }
}

function frames(text) {
  return text.replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n\n");
}

// The single event stream of the tab, read with fetch so that it carries the
// token. onMessage gets each parsed message; onState gets "open" when connected and
// "retrying" when the stream ends or fails. It reconnects with a backoff from 0.5 s,
// doubling up to 10 s, reset after a successful connection. Returns close().
export function openEvents(onMessage, onState) {
  let closed = false;
  let controller = null;
  let timer = null;
  let delay = 500;

  const retry = () => {
    if (closed) return;
    onState("retrying");
    timer = setTimeout(connect, delay);
    delay = Math.min(delay * 2, 10000);
  };

  const connect = async () => {
    timer = null;
    if (closed) return;
    controller = new AbortController();
    try {
      const options = { headers: headers(), signal: controller.signal };
      const response = await fetch(`${API}events`, options);
      if (!response.ok || !response.body) {
        throw new ApiError(response.status, `HTTP ${response.status}`);
      }
      delay = 500;
      onState("open");
      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let pending = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        pending += decoder.decode(value, { stream: true });
        const parts = frames(pending);
        pending = parts.pop();
        for (const frame of parts) {
          for (const line of frame.split("\n")) {
            if (!line.startsWith("data:")) continue;
            const data = line.slice(5).replace(/^ /, "");
            let message = null;
            try {
              message = JSON.parse(data);
            } catch (_) {
              message = null;
            }
            if (message !== null && !closed) deliver(onMessage, message);
          }
        }
      }
    } catch (_) {
      // Ended or failed: reconnect below, unless closed.
    }
    retry();
  };

  connect();
  return () => {
    closed = true;
    if (timer !== null) clearTimeout(timer);
    if (controller !== null) controller.abort();
  };
}
