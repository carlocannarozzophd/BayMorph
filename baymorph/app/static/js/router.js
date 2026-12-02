// Hash routes #/open, #/masks, #/run and #/results, shared by every layout.
// ui.step follows the hash and is written only here.

export const STEPS = ["open", "masks", "run", "results"];

function stepOfHash() {
  const step = window.location.hash.replace(/^#\/?/, "");
  return STEPS.includes(step) ? step : "open";
}

// Set ui.step from the hash now and on every hash change; returns stop().
export function startRouter(store) {
  const follow = () => {
    const step = stepOfHash();
    if (store.get().ui.step !== step) store.setUi({ step });
  };
  follow();
  window.addEventListener("hashchange", follow);
  return () => window.removeEventListener("hashchange", follow);
}

export function navigate(step) {
  const target = STEPS.includes(step) ? step : "open";
  window.location.hash = `#/${target}`;
}
