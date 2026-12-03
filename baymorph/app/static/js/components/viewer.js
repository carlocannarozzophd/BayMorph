// The centre of the page: the opened image (steps open, masks and run) or the
// data · model · residual triptych (step results). Every panel draws its array with
// row 0 at the bottom and reports zero-based whole-image positions, x along columns.
import { el, formatNumber } from "../dom.js";
import { maps, swatch } from "../maps.js";

// The colours of the centre come from the layout's tokens (CSS custom properties, hex):
// --well the ground, --hatch the lines of masked pixels, --box the cutout box, and
// --residual-map the diverging map of the residual (d_dark on a dark ground, d_light on
// a light one). These are the dark defaults, used when a token is missing.
const THEME_DEFAULTS = { well: "#070D13", hatch: "#A0B2BE", box: "#F2F7F8", residual: "d_dark" };
const RESIDUAL_MAPS = ["d_dark", "d_light"];
const LIMIT = 4;
const POSITION_NOTE = "zero-based, as the command line";
const HIDDEN = "Overlays hidden: the open image is not the image of these results.";
const SHARED = "Data and model share display limits, stretch and map.";
// The hint of the image's strip: the sky-anchored display, or the fallback limits of an
// image without display statistics.
const SKY_HINT = "display: black at the clipped median − 2σ, white at the 99.97th percentile";
const LIMITS_HINT = "display limits: 0.5 and 99.5 percentiles";

// -- geometry (pure) ---------------------------------------------------------------

function zoomFactor(zoom) {
  const factor = Number(zoom);
  return zoom !== "fit" && (factor === 1 || factor === 2 || factor === 4) ? factor : null;
}

// The transform of a panel of CSS size width × height showing an array.
export function panelTransform({ width, height, columns, rows, zoom, pan }) {
  const factor = zoomFactor(zoom);
  if (factor === null) {
    const scale = Math.min(width / columns, height / rows);
    return { width, height, columns, rows, scale, panX: 0, panY: 0 };
  }
  const offset = pan || { x: 0, y: 0 };
  return { width, height, columns, rows, scale: factor, panX: offset.x, panY: offset.y };
}

// The centre of the zero-based whole-image pixel (x, y), in CSS px from the panel's
// top-left corner.
export function imageToScreen(t, x, y, { origin, block }) {
  const u = (x - origin.x + 0.5) / block;
  const v = (y - origin.y + 0.5) / block;
  return {
    x: t.width / 2 + (u - t.columns / 2 - t.panX) * t.scale,
    y: t.height / 2 - (v - t.rows / 2 - t.panY) * t.scale,
  };
}

// The whole-image pixel under a point of the panel, or null outside the array.
export function screenToImage(t, sx, sy, { origin, block }) {
  const u = (sx - t.width / 2) / t.scale + t.columns / 2 + t.panX;
  const v = (t.height / 2 - sy) / t.scale + t.rows / 2 + t.panY;
  if (!(u >= 0 && u < t.columns && v >= 0 && v < t.rows)) return null;
  return { x: origin.x + Math.floor(u * block), y: origin.y + Math.floor(v * block) };
}

let shownPanels = [];

// The panels the centre shows now: [{name, element, transform, origin, block, frame}].
export function currentPanels() {
  return shownPanels.map(({ name, element, transform, origin, block, frame }) => ({
    name, element, transform: { ...transform }, origin: { ...origin }, block, frame,
  }));
}

// -- display statistics (pure) -------------------------------------------------------

// The finite values of an array, sorted: those whose mask value is 0 (the fitting mask's
// True, excluded, arrives as 1), or every finite value when the mask leaves none or there
// is no mask.
function sortedFinite(values, mask) {
  const pick = (useMask) => {
    const kept = [];
    for (let index = 0; index < values.length; index += 1) {
      const value = values[index];
      if (Number.isFinite(value) && (!useMask || mask[index] === 0)) kept.push(value);
    }
    return kept;
  };
  let kept = mask ? pick(true) : [];
  if (kept.length === 0) kept = pick(false);
  return Float64Array.from(kept).sort();
}

// The q-th percentile of sorted values, by linear interpolation (as np.percentile).
function percentileOf(sorted, q) {
  const position = ((sorted.length - 1) * q) / 100;
  const low = Math.floor(position);
  const high = Math.ceil(position);
  return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
}

// The display statistics set the sky-anchored stretch of the page and nothing else: no
// fit, prior or product uses them. The server computes them for an opened image
// (engine.open_image, with astropy's sigma_clip); the results cutout gets them here.
const MAD_STD = 1.482602218505602; // 1 / (the 0.75 quantile of the unit normal), as mad_std
const CLIP_SIGMA = 3;
const CLIP_ITERATIONS = 5;
const WHITE_PERCENTILE = 99.97;

function noDisplay() {
  return { median: null, scale: null, black: null, white: null };
}

// The first index in [lo, hi) whose sorted value passes a test that is false, then true;
// hi when none does.
function firstIndex(sorted, lo, hi, test) {
  let left = lo;
  let right = hi;
  while (left < right) {
    const middle = (left + right) >>> 1;
    if (test(sorted[middle])) right = middle;
    else left = middle + 1;
  }
  return left;
}

// The median of sorted[lo, hi), as NumPy's: the mean of the two middle values of an even
// count.
function medianOf(sorted, lo, hi) {
  const middle = lo + ((hi - lo) >>> 1);
  return (hi - lo) % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

// The median of |v − centre| over sorted[lo, hi). Read downwards from the centre, the values
// below it come in ascending distance, and so do the others read upwards: merging the two
// runs up to the middle gives the median without sorting the distances.
function medianDistance(sorted, lo, hi, centre) {
  let below = firstIndex(sorted, lo, hi, (value) => value >= centre) - 1;
  let above = below + 1;
  let previous = 0;
  let current = 0;
  for (let taken = 0; taken <= (hi - lo) >>> 1; taken += 1) {
    previous = current;
    const down = below >= lo ? Math.abs(sorted[below] - centre) : null;
    const up = above < hi ? Math.abs(sorted[above] - centre) : null;
    if (up === null || (down !== null && down <= up)) {
      current = down;
      below -= 1;
    } else {
      current = up;
      above += 1;
    }
  }
  return (hi - lo) % 2 === 1 ? current : (previous + current) / 2;
}

// The display statistics of the finite values of an array (a mask value 0 marks a value
// used, as in limitsOf): {median, scale, black, white}, the median and the MAD standard
// deviation (1.4826 MAD) of the values a 3σ clip keeps, black at median − 2 scale and white
// at the 99.97th percentile of every value used. All null when no value is finite, when the
// scale is not finite and positive, or when white is not above black. The clip mirrors
// astropy's sigma_clip with axis=None, in double precision: at most 5 times, take the
// median and the MAD scale of the kept values and keep those within 3 scales of that
// median, bounds included; stop as soon as nothing is removed. The bounds are an interval,
// so the kept values are always one slice of the sorted values.
export function displayStatistics(values, mask) {
  const sorted = sortedFinite(values, mask || null);
  if (sorted.length === 0) return noDisplay();
  let lo = 0;
  let hi = sorted.length;
  for (let iteration = 0; iteration < CLIP_ITERATIONS; iteration += 1) {
    const centre = medianOf(sorted, lo, hi);
    // Only values near the float64 limit overflow the centre; no bound then keeps a value.
    if (!Number.isFinite(centre)) return noDisplay();
    const scale = medianDistance(sorted, lo, hi, centre) * MAD_STD;
    const low = centre - scale * CLIP_SIGMA;
    const high = centre + scale * CLIP_SIGMA;
    const first = firstIndex(sorted, lo, hi, (value) => value >= low);
    const end = firstIndex(sorted, lo, hi, (value) => value > high);
    if (first === lo && end === hi) break;
    if (first >= end) return noDisplay();
    lo = first;
    hi = end;
  }
  const median = medianOf(sorted, lo, hi);
  if (!Number.isFinite(median)) return noDisplay();
  const scale = medianDistance(sorted, lo, hi, median) * MAD_STD;
  if (!(Number.isFinite(scale) && scale > 0)) return noDisplay();
  const white = percentileOf(sorted, WHITE_PERCENTILE);
  const black = median - 2 * scale;
  if (!(Number.isFinite(black) && Number.isFinite(white) && white > black)) return noDisplay();
  return { median, scale, black, white };
}

// -- colours -------------------------------------------------------------------------

// [r, g, b] of a #RGB or #RRGGBB colour, or null.
function rgbOf(text) {
  const value = String(text || "").trim();
  let match = /^#([0-9a-f])([0-9a-f])([0-9a-f])$/i.exec(value);
  if (match) return match.slice(1).map((digit) => parseInt(digit + digit, 16));
  match = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(value);
  return match ? match.slice(1).map((pair) => parseInt(pair, 16)) : null;
}

// The theme of the centre, read from the tokens of an element.
function themeOf(element) {
  const style = getComputedStyle(element);
  const colour = (name, fallback) => {
    const text = style.getPropertyValue(name).trim();
    return rgbOf(text) ? text : fallback;
  };
  const well = colour("--well", THEME_DEFAULTS.well);
  const hatch = colour("--hatch", THEME_DEFAULTS.hatch);
  const residual = style.getPropertyValue("--residual-map").trim();
  return {
    well,
    wellRgb: rgbOf(well),
    hatchRgb: rgbOf(hatch),
    box: colour("--box", THEME_DEFAULTS.box),
    residual: RESIDUAL_MAPS.includes(residual) ? residual : THEME_DEFAULTS.residual,
    key: `${well}|${hatch}|${residual}`,
  };
}

// The stretch of a value t in [0, 1] between the fallback limits.
function stretchOf(kind) {
  if (kind === "log") return (t) => Math.log10(1 + 999 * t) / 3;
  if (kind === "linear") return (t) => t;
  const norm = Math.asinh(10);
  return (t) => Math.asinh(10 * t) / norm;
}

// Whether display statistics hold four finite numbers in order (an image record written
// before they existed has none, and the server sends all null when they are undefined).
function definedDisplay(display) {
  return Boolean(display)
    && ["median", "scale", "black", "white"].every((name) => Number.isFinite(display[name]))
    && display.scale > 0 && display.white > display.black;
}

// The sky-anchored stretch of a value, with x = (v − median) / scale and top the x of
// white: asinh, (asinh(x / 2) − asinh(−1)) / (asinh(top / 2) − asinh(−1)), so black
// (x = −2) is 0, white is 1 and the softening is 2 scales; linear, from black to white;
// log, the log curve of stretchOf applied to the linear value, clipped first.
function skyStretch(display, kind) {
  const { median, scale, black, white } = display;
  const linear = (value) => Math.min(1, Math.max(0, (value - black) / (white - black)));
  if (kind === "linear") return linear;
  if (kind === "log") return (value) => Math.log10(1 + 999 * linear(value)) / 3;
  const floor = Math.asinh(-1);
  const span = Math.asinh((white - median) / scale / 2) - floor;
  return (value) => (Math.asinh((value - median) / scale / 2) - floor) / span;
}

// The fallback stretch of a value: t between the limits (p0.5 and p99.5), then stretchOf.
function limitStretch(lo, hi, kind) {
  const stretch = stretchOf(kind);
  return (value) => {
    let t;
    if (hi === lo) t = value > lo ? 1 : 0;
    else t = Math.min(1, Math.max(0, (value - lo) / (hi - lo)));
    return stretch(t);
  };
}

// An offscreen bitmap of an array, row 0 at the bottom; colour(value, index) writes
// an RGB triplet into rgb, or returns false for the ground colour.
function bitmapOf(array, colour, groundRgb) {
  const { rows, columns, values } = array;
  const canvas = document.createElement("canvas");
  canvas.width = columns;
  canvas.height = rows;
  const context = canvas.getContext("2d");
  const image = context.createImageData(columns, rows);
  const data = image.data;
  const rgb = [0, 0, 0];
  for (let row = 0; row < rows; row += 1) {
    const line = (rows - 1 - row) * columns;
    for (let column = 0; column < columns; column += 1) {
      const index = row * columns + column;
      const offset = 4 * (line + column);
      const painted = colour(values[index], index, rgb);
      const source = painted ? rgb : groundRgb;
      data[offset] = source[0];
      data[offset + 1] = source[1];
      data[offset + 2] = source[2];
      data[offset + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
  return canvas;
}

// Colours of an image through a stretch and a map: the sky-anchored stretch when the
// display statistics are defined, else the stretch between the fallback limits lo and hi.
function imageColour(display, lo, hi, kind, lut) {
  const sky = definedDisplay(display);
  const stretch = sky ? skyStretch(display, kind) : limitStretch(lo, hi, kind);
  const valid = lut && (sky || (Number.isFinite(lo) && Number.isFinite(hi)));
  return (value, index, rgb) => {
    if (!valid || !Number.isFinite(value)) return false;
    const t = Math.min(1, Math.max(0, stretch(value)));
    const entry = 3 * Math.round(255 * t);
    rgb[0] = lut[entry];
    rgb[1] = lut[entry + 1];
    rgb[2] = lut[entry + 2];
    return true;
  };
}

// The standardized residual from −4 to +4 in a diverging map; masked pixels stay ground.
function residualColour(lut, mask) {
  return (value, index, rgb) => {
    if (!lut || !Number.isFinite(value) || (mask && mask[index] === 1)) return false;
    const clipped = Math.min(LIMIT, Math.max(-LIMIT, value));
    const entry = 3 * Math.round(((clipped + LIMIT) / (2 * LIMIT)) * 255);
    rgb[0] = lut[entry];
    rgb[1] = lut[entry + 1];
    rgb[2] = lut[entry + 2];
    return true;
  };
}

// A transparent bitmap, opaque where the mask is 1 (excluded), row 0 at the bottom.
function maskBitmap(mask) {
  const { rows, columns, values } = mask;
  const canvas = document.createElement("canvas");
  canvas.width = columns;
  canvas.height = rows;
  const context = canvas.getContext("2d");
  const image = context.createImageData(columns, rows);
  for (let row = 0; row < rows; row += 1) {
    const line = (rows - 1 - row) * columns;
    for (let column = 0; column < columns; column += 1) {
      if (values[row * columns + column] === 1) image.data[4 * (line + column) + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
  return canvas;
}

// The p0.5 and p99.5 of finite values (linear interpolation), or nulls.
function limitsOf(data, mask) {
  const sorted = sortedFinite(data.values, mask ? mask.values : null);
  if (sorted.length === 0) return { lo: null, hi: null };
  return { lo: percentileOf(sorted, 0.5), hi: percentileOf(sorted, 99.5) };
}

// A "/" hatch tile in the hatch colour on transparency, in device pixels.
function hatchTile(ratio, rgb) {
  const period = Math.max(3, Math.round(6 * ratio));
  const width = Math.max(1, Math.round(2 * ratio));
  const tile = document.createElement("canvas");
  tile.width = period;
  tile.height = period;
  const context = tile.getContext("2d");
  const image = context.createImageData(period, period);
  for (let y = 0; y < period; y += 1) {
    for (let x = 0; x < period; x += 1) {
      if ((x + y) % period < width) {
        const offset = 4 * (y * period + x);
        image.data[offset] = rgb[0];
        image.data[offset + 1] = rgb[1];
        image.data[offset + 2] = rgb[2];
        image.data[offset + 3] = 255;
      }
    }
  }
  context.putImageData(image, 0, 0);
  return tile;
}

// -- drawing -------------------------------------------------------------------------

// Size the backing store to the CSS size × devicePixelRatio; returns the CSS size.
function prepare(canvas) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  const backingWidth = Math.max(1, Math.round(width * ratio));
  const backingHeight = Math.max(1, Math.round(height * ratio));
  if (canvas.width !== backingWidth) canvas.width = backingWidth;
  if (canvas.height !== backingHeight) canvas.height = backingHeight;
  const sx = backingWidth / Math.max(width, 1);
  const sy = backingHeight / Math.max(height, 1);
  return { width, height, sx, sy };
}

// The CSS rectangle of a whole-image footprint on a panel.
function footprintRect(t, footprint, { origin, block }) {
  const left = (footprint.origin.x - origin.x) / block;
  const right = (footprint.origin.x + footprint.shape.columns - origin.x) / block;
  const bottom = (footprint.origin.y - origin.y) / block;
  const top = (footprint.origin.y + footprint.shape.rows - origin.y) / block;
  const x0 = t.width / 2 + (left - t.columns / 2 - t.panX) * t.scale;
  const x1 = t.width / 2 + (right - t.columns / 2 - t.panX) * t.scale;
  const y0 = t.height / 2 - (top - t.rows / 2 - t.panY) * t.scale;
  const y1 = t.height / 2 - (bottom - t.rows / 2 - t.panY) * t.scale;
  return { left: x0, top: y0, width: x1 - x0, height: y1 - y0 };
}

// The CSS rectangle of the whole array of a panel.
function arrayRect(t) {
  return {
    left: t.width / 2 + (-t.columns / 2 - t.panX) * t.scale,
    top: t.height / 2 - (t.rows / 2 - t.panY) * t.scale,
    width: t.columns * t.scale,
    height: t.rows * t.scale,
  };
}

function drawBitmap(canvas, size, bitmap, t, ground) {
  const context = canvas.getContext("2d");
  context.setTransform(1, 0, 0, 1, 0, 0);
  context.globalAlpha = 1;
  context.globalCompositeOperation = "source-over";
  context.fillStyle = ground;
  context.fillRect(0, 0, canvas.width, canvas.height);
  if (!bitmap || !t) return;
  context.setTransform(size.sx, 0, 0, size.sy, 0, 0);
  context.imageSmoothingEnabled = false;
  const rect = arrayRect(t);
  context.drawImage(bitmap, rect.left, rect.top, rect.width, rect.height);
  context.setTransform(1, 0, 0, 1, 0, 0);
}

let scratch = null;

// Hatch the pixels of a mask bitmap placed at rect (CSS px), at an opacity.
function drawHatch(canvas, size, bitmap, rect, opacity, rgb) {
  if (!scratch) scratch = document.createElement("canvas");
  scratch.width = canvas.width;
  scratch.height = canvas.height;
  const work = scratch.getContext("2d");
  work.setTransform(size.sx, 0, 0, size.sy, 0, 0);
  work.imageSmoothingEnabled = false;
  work.drawImage(bitmap, rect.left, rect.top, rect.width, rect.height);
  work.setTransform(1, 0, 0, 1, 0, 0);
  work.globalCompositeOperation = "source-in";
  work.fillStyle = work.createPattern(hatchTile(size.sx, rgb), "repeat");
  work.fillRect(0, 0, scratch.width, scratch.height);
  work.globalCompositeOperation = "source-over";
  const context = canvas.getContext("2d");
  context.setTransform(1, 0, 0, 1, 0, 0);
  context.globalAlpha = opacity;
  context.drawImage(scratch, 0, 0);
  context.globalAlpha = 1;
}

function drawBox(canvas, size, rect, opacity, colour) {
  const context = canvas.getContext("2d");
  context.setTransform(size.sx, 0, 0, size.sy, 0, 0);
  context.globalAlpha = opacity;
  context.strokeStyle = colour;
  context.lineWidth = 1.5;
  context.setLineDash([5, 4]);
  context.strokeRect(rect.left, rect.top, rect.width, rect.height);
  context.setLineDash([]);
  context.globalAlpha = 1;
  context.setTransform(1, 0, 0, 1, 0, 0);
}

// -- the overlay guard ---------------------------------------------------------------

function isAbsolute(path) {
  return path.startsWith("/") || /^[A-Za-z]:[\\/]/.test(path);
}

// Lexical normalisation: duplicate slashes, "." and ".." segments.
function normalPath(path) {
  const absolute = path.startsWith("/");
  const parts = [];
  for (const part of path.split("/")) {
    if (part === "" || part === ".") continue;
    if (part === "..") parts.pop();
    else parts.push(part);
  }
  return (absolute ? "/" : "") + parts.join("/");
}

// Whether the footprint of the results belongs to the open image.
function overlaysAllowed(state) {
  const payload = state.results.payload;
  const session = state.session;
  if (!payload || !session || !session.image || !payload.footprint) return false;
  const image = session.image;
  const opened = isAbsolute(image.path) ? image.path : `${session.project}/${image.path}`;
  if (typeof payload.image_path !== "string") return false;
  if (normalPath(opened) !== normalPath(payload.image_path)) {
    return false;
  }
  const hdu = payload.image_hdu;
  if (hdu !== null && hdu !== undefined) {
    const same = typeof hdu === "number" ? hdu === image.hdu_index : hdu === image.hdu_name;
    if (!same) return false;
  }
  const { origin, shape } = payload.footprint;
  const whole = image.shape || {};
  return origin.x >= 0 && origin.y >= 0 && origin.x + shape.columns <= whole.columns
    && origin.y + shape.rows <= whole.rows;
}

// -- the component -------------------------------------------------------------------

function swatchKey(className, text) {
  return el("span", { class: "key" }, el("span", { class: ["sw", className] }), text);
}

const viewer = {
  name: "viewer.default",
  functions: ["view"],
  mount(element, store) {
    const strip = el("div", { class: "strip" });
    const body = el("div", { class: "viewbody" });
    const readout = el("div", { class: ["readout", "mono"], dataset: { out: "position" } });
    readout.hidden = true;
    const root = el("div", { class: "viewer" }, strip, body, readout);
    element.append(root);

    const cache = new Map();
    let mode = null;
    let parts = null;
    let drawn = null;
    let frame = 0;
    let drag = null;

    // A cached bitmap, rebuilt only when its array or its colouring changes.
    const cached = (name, array, params, build) => {
      const entry = cache.get(name);
      if (entry && entry.array === array && entry.params === params) return entry.bitmap;
      const bitmap = build();
      cache.set(name, { array, params, bitmap });
      return bitmap;
    };

    const panelAt = (canvas) => shownPanels.find((panel) => panel.element === canvas) || null;

    const hide = () => {
      readout.hidden = true;
      readout.textContent = "";
      readout.removeAttribute("data-x");
      readout.removeAttribute("data-y");
    };

    const hover = (canvas, event) => {
      const panel = panelAt(canvas);
      if (!panel || !panel.array) {
        hide();
        return;
      }
      const rect = canvas.getBoundingClientRect();
      const sx = event.clientX - rect.left;
      const sy = event.clientY - rect.top;
      const point = screenToImage(panel.transform, sx, sy, panel);
      if (point === null) {
        hide();
        return;
      }
      const t = panel.transform;
      const u = Math.floor((sx - t.width / 2) / t.scale + t.columns / 2 + t.panX);
      const v = Math.floor((t.height / 2 - sy) / t.scale + t.rows / 2 + t.panY);
      const value = panel.array.values[v * panel.array.columns + u];
      let text = `(x, y) = (${point.x}, ${point.y}), ${POSITION_NOTE}`;
      text += ` · value ${formatNumber(value)}`;
      if (panel.block > 1) text += ` · preview, block ${panel.block}`;
      readout.textContent = text;
      readout.dataset.x = String(point.x);
      readout.dataset.y = String(point.y);
      readout.hidden = false;
    };

    const onWindowMove = (event) => {
      if (!drag) return;
      const pan = {
        x: drag.pan.x - (event.clientX - drag.x) / drag.scale,
        y: drag.pan.y + (event.clientY - drag.y) / drag.scale,
      };
      store.setUi({ pan });
    };
    const onWindowUp = () => {
      drag = null;
      root.classList.remove("dragging");
    };
    window.addEventListener("mousemove", onWindowMove);
    window.addEventListener("mouseup", onWindowUp);

    const pointer = (canvas) => {
      canvas.addEventListener("mousemove", (event) => hover(canvas, event));
      canvas.addEventListener("mouseleave", hide);
      canvas.addEventListener("mousedown", (event) => {
        const panel = panelAt(canvas);
        const state = store.get();
        if (event.button !== 0 || !panel || zoomFactor(state.ui.zoom) === null) return;
        event.preventDefault();
        const scale = panel.transform.scale;
        drag = { x: event.clientX, y: event.clientY, pan: { ...state.ui.pan }, scale };
        root.classList.add("dragging");
      });
    };

    let theme = themeOf(root);

    // The DOM of each mode, built once per mode.
    const build = (next) => {
      observer.disconnect();
      body.replaceChildren();
      hide();
      shownPanels = [];
      drawn = null;
      mode = next;
      parts = {};
      if (next === "image") {
        parts.canvas = el("canvas", { class: "view", dataset: { fn: "view" } });
        parts.overlay = el("canvas", { class: "overlay", "aria-hidden": "true" });
        parts.stage = el("div", { class: "stage" }, parts.canvas, parts.overlay);
        pointer(parts.canvas);
        body.append(parts.stage);
      } else if (next === "results") {
        parts.cells = {};
        const cell = (name, label, content) => el("figure",
          { class: "cell", dataset: { arg: name } },
          el("figcaption", { class: "lab", text: label }), content);
        for (const name of ["data", "model", "residual"]) {
          parts.cells[name] = el("canvas", { class: "sq", dataset: { panel: name } });
          pointer(parts.cells[name]);
        }
        parts.pointer = el("p", { class: "key" });
        const key = el("div", { class: ["sq", "keybox"] },
          el("p", { class: "rkey", dataset: { out: "residual-key" } },
            el("span", { class: "rk-lab", text: "(data − model)/σ" }),
            el("span", { class: "rk-scale" }, el("span", { class: "rk-end", text: "−4" }),
              el("span", { class: "rk-bar" }, swatch(theme.residual, 64, 8)),
              el("span", { class: "rk-end", text: "+4" }))),
          el("p", { class: "key" }, el("span", { class: ["sw", "hatch"] }),
            "masked: excluded from the likelihood"),
          parts.pointer);
        parts.grid = el("div", { class: "quad", dataset: { out: "triptych", fn: "view" } },
          cell("data", "data", parts.cells.data), cell("model", "model", parts.cells.model),
          cell("residual", "residual", parts.cells.residual), cell("key", "key", key));
        body.append(parts.grid);
      } else {
        parts.message = el("div", { class: "empty" });
        body.append(parts.message);
      }
      if (parts.stage || parts.grid) observer.observe(parts.stage || parts.grid);
    };

    const setStrip = (children, twoLines) => {
      strip.className = twoLines ? "strip two" : "strip";
      strip.replaceChildren(...children);
    };

    const drawImageMode = (state) => {
      const { ui } = state;
      const pixels = state.image.pixels;
      const meta = state.image.meta;
      const lut = maps() && maps().tables[ui.map];
      const percentiles = (meta && meta.image.display_percentiles) || {};
      const lo = percentiles["p0.5"];
      const hi = percentiles["p99.5"];
      // The server's display statistics of the full-resolution pixels, for a block-mean
      // preview too; without them (an older record, or undefined), the fallback limits.
      const sky = meta && definedDisplay(meta.image.display) ? meta.image.display : null;
      const skyKey = sky ? `${sky.median}|${sky.scale}|${sky.black}|${sky.white}` : "limits";
      const params = `${ui.map}|${ui.stretch}|${skyKey}|${lo}|${hi}|${theme.key}`;
      const bitmap = cached("image", pixels, params,
        () => bitmapOf(pixels, imageColour(sky, lo, hi, ui.stretch, lut), theme.wellRgb));
      const size = prepare(parts.canvas);
      if (size.width < 1 || size.height < 1) return;
      const place = { origin: pixels.origin, block: pixels.block };
      const t = panelTransform({ width: size.width, height: size.height, columns: pixels.columns,
        rows: pixels.rows, zoom: ui.zoom, pan: ui.pan });
      drawBitmap(parts.canvas, size, bitmap, t, theme.well);
      shownPanels = [{
        name: "image",
        element: parts.canvas,
        transform: t,
        origin: { ...pixels.origin },
        block: pixels.block,
        frame: pixels.frame,
        array: pixels,
      }];

      const overlaySize = prepare(parts.overlay);
      const overlay = parts.overlay.getContext("2d");
      overlay.setTransform(1, 0, 0, 1, 0, 0);
      overlay.clearRect(0, 0, parts.overlay.width, parts.overlay.height);
      const payload = state.results.payload;
      const keys = [];
      if (payload && overlaysAllowed(state)) {
        const rect = footprintRect(t, payload.footprint, place);
        const layers = ui.layers;
        const mask = state.results.arrays.fitting_mask;
        if (layers.fitting_mask.visible && mask) {
          const maskImage = cached("overlay-mask", mask, "mask", () => maskBitmap(mask));
          drawHatch(parts.overlay, overlaySize, maskImage, rect, layers.fitting_mask.opacity,
            theme.hatchRgb);
          keys.push(swatchKey("hatch", "fitting_mask: excluded from the likelihood"));
        }
        if (layers.cutout.visible) {
          drawBox(parts.overlay, overlaySize, rect, layers.cutout.opacity, theme.box);
          keys.push(swatchKey("box", "cutout box"));
        }
      } else if (payload) {
        keys.push(el("span", { class: ["key", "warn"], text: HIDDEN }));
      }
      if (pixels.block > 1) {
        keys.push(el("span", { class: ["key", "accent"], dataset: { out: "preview-label" },
          text: `preview, block ${pixels.block}` }));
      }
      const hint = sky ? SKY_HINT : LIMITS_HINT;
      keys.push(el("span", { class: "hint", title: hint, text: hint }));
      setStrip(keys, false);
      parts.stage.classList.toggle("pannable", zoomFactor(ui.zoom) !== null);
    };

    const drawResultsMode = (state) => {
      const { ui } = state;
      const { payload, arrays } = state.results;
      const tables = maps() ? maps().tables : {};
      // The display statistics of the data cutout over the pixels the fit used, once per
      // data array; data and model share them, or the fallback limits when undefined.
      const display = cached("display", arrays.data, "display",
        () => displayStatistics(arrays.data.values, arrays.fitting_mask.values));
      const sky = definedDisplay(display) ? display : null;
      const limits = sky ? { lo: null, hi: null } : cached("limits", arrays.data, "limits",
        () => limitsOf(arrays.data, arrays.fitting_mask));
      const skyKey = sky ? `${sky.median}|${sky.scale}|${sky.black}|${sky.white}` : "limits";
      const params = `${ui.map}|${ui.stretch}|${skyKey}|${limits.lo}|${limits.hi}|${theme.key}`;
      const colour = () => imageColour(sky, limits.lo, limits.hi, ui.stretch, tables[ui.map]);
      const ground = theme.wellRgb;
      const bitmaps = {
        data: cached("data", arrays.data, params, () => bitmapOf(arrays.data, colour(), ground)),
        model: cached("model", arrays.model, params,
          () => bitmapOf(arrays.model, colour(), ground)),
        residual: cached("residual", arrays.norm_residual, `residual|${theme.key}`,
          () => bitmapOf(arrays.norm_residual,
            residualColour(tables[theme.residual], arrays.fitting_mask.values), ground)),
      };
      const mask = cached("mask", arrays.fitting_mask, "mask",
        () => maskBitmap(arrays.fitting_mask));
      const sources = { data: arrays.data, model: arrays.model, residual: arrays.norm_residual };
      shownPanels = [];
      for (const name of ["data", "model", "residual"]) {
        const canvas = parts.cells[name];
        const array = sources[name];
        const size = prepare(canvas);
        if (size.width < 1 || size.height < 1) continue;
        const t = panelTransform({ width: size.width, height: size.height, columns: array.columns,
          rows: array.rows, zoom: ui.zoom, pan: ui.pan });
        drawBitmap(canvas, size, bitmaps[name], t, theme.well);
        if (name === "residual") drawHatch(canvas, size, mask, arrayRect(t), 1, theme.hatchRgb);
        shownPanels.push({ name, element: canvas, transform: t, origin: { ...array.origin },
          block: array.block, frame: array.frame, array });
      }
      const footprint = payload.footprint;
      const radial = (payload.products || []).find((item) => item.key === "radial_profile");
      parts.pointer.textContent = radial
        ? `Radial profile: ${radial.name}, among the files the fit wrote` : "";
      parts.pointer.hidden = !radial;
      const shape = footprint.shape;
      // The key is a flex box, whose gap replaces the spaces at the ends of a bare text run:
      // the mode and the text after it share one inline wrapper, so the space before «·»
      // stays an ordinary space in the font of that text.
      setStrip([el("div", { class: "keys" },
        el("span", { class: "key" }, el("span", { class: "mono", text: payload.model }), " · ",
          el("span", {}, el("span", { class: ["mono", "accent"], text: payload.mode }),
            ` · cutout ${shape.columns} × ${shape.rows} px from (x, y) = `
            + `(${footprint.origin.x}, ${footprint.origin.y}), zero-based`)),
        el("span", { class: "key", text: SHARED }))],
      true);
      parts.grid.classList.toggle("pannable", zoomFactor(ui.zoom) !== null);
    };

    const messageMode = (text, error) => {
      if (mode !== "message") build("message");
      const lines = [el("p", { text })];
      if (error) lines.push(el("p", { class: "error", text: error }));
      parts.message.replaceChildren(...lines);
      setStrip([], false);
      shownPanels = [];
    };

    const resultsReady = (results) => results.payload && results.payload.footprint
      && RESULT_NAMES.every((name) => results.arrays[name]);

    const render = () => {
      frame = 0;
      const next = themeOf(root);
      if (next.key !== theme.key) {
        theme = next;
        if (mode === "results") build("results");
      }
      const state = store.get();
      const { ui } = state;
      if (ui.step === "results") {
        const results = state.results;
        if (!resultsReady(results)) {
          if (results.key !== null && results.error === null) messageMode("Loading the results…");
          else messageMode("No finished results to show.", results.error);
          return;
        }
        if (mode !== "results") build("results");
        drawResultsMode(state);
        return;
      }
      const image = state.session && state.session.image;
      if (!image) {
        messageMode("No image is open: open a FITS file in the Open step.");
        return;
      }
      if (!state.image.pixels || state.image.key !== image.sha256) {
        if (state.image.error !== null) {
          messageMode("The image cannot be shown.", state.image.error);
        } else {
          messageMode("Loading the image…");
        }
        return;
      }
      if (mode !== "image") build("image");
      drawImageMode(state);
    };

    const schedule = () => {
      if (frame === 0) frame = requestAnimationFrame(render);
    };
    const observer = new ResizeObserver(schedule);

    // Redraw only when something the centre shows has changed.
    const onState = (state) => {
      const { ui } = state;
      const session = state.session;
      const key = [ui.step, ui.map, ui.stretch, ui.zoom, ui.pan, ui.layers, state.image,
        state.results, session && session.image, session && session.project];
      if (drawn && key.every((item, index) => item === drawn[index])) return;
      drawn = key;
      schedule();
    };
    onState(store.get());
    const unsubscribe = store.subscribe(onState);

    return () => {
      unsubscribe();
      observer.disconnect();
      if (frame !== 0) cancelAnimationFrame(frame);
      window.removeEventListener("mousemove", onWindowMove);
      window.removeEventListener("mouseup", onWindowUp);
      shownPanels = [];
      cache.clear();
      element.replaceChildren();
    };
  },
};

const RESULT_NAMES = ["data", "model", "norm_residual", "fitting_mask"];

export default viewer;
