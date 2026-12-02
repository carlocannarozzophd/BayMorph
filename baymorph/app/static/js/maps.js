// The BayMorph colour maps: 256-entry tables read once from /maps/bm_maps.json.

let loaded = null;
let loading = null;

function table(hex256) {
  const values = new Uint8Array(768);
  hex256.forEach((hex, index) => {
    values[3 * index] = parseInt(hex.slice(1, 3), 16);
    values[3 * index + 1] = parseInt(hex.slice(3, 5), 16);
    values[3 * index + 2] = parseInt(hex.slice(5, 7), 16);
  });
  return values;
}

// {default, switchOrder, extra, tables: {name: Uint8Array(768), RGB triplets}}.
export function loadMaps() {
  if (loading === null) {
    loading = fetch("/maps/bm_maps.json")
      .then((response) => {
        if (!response.ok) {
          throw new Error(`The colour maps cannot be read (HTTP ${response.status}).`);
        }
        return response.json();
      })
      .then((raw) => {
        const tables = {};
        for (const [name, entry] of Object.entries(raw.maps)) {
          if (!Array.isArray(entry.hex256) || entry.hex256.length !== 256) {
            throw new Error(`The colour map ${name} does not have 256 entries.`);
          }
          tables[name] = table(entry.hex256);
        }
        loaded = {
          default: raw.default,
          switchOrder: [...raw.switch_order],
          extra: [...raw.extra],
          tables,
        };
        return loaded;
      });
  }
  return loading;
}

// The maps once loaded, else null.
export function maps() {
  return loaded;
}

// A horizontal bar of a map, drawn on a small canvas of CSS size width × height,
// with a backing store at the device pixel ratio.
export function swatch(name, width, height) {
  const ratio = window.devicePixelRatio || 1;
  const columns = Math.max(1, Math.round(width * ratio));
  const rows = Math.max(1, Math.round(height * ratio));
  const canvas = document.createElement("canvas");
  canvas.width = columns;
  canvas.height = rows;
  canvas.style.setProperty("width", `${width}px`);
  canvas.style.setProperty("height", `${height}px`);
  const lut = loaded && loaded.tables[name];
  if (!lut) return canvas;
  const context = canvas.getContext("2d");
  const image = context.createImageData(columns, rows);
  for (let x = 0; x < columns; x += 1) {
    const index = columns > 1 ? Math.round((255 * x) / (columns - 1)) : 0;
    for (let y = 0; y < rows; y += 1) {
      const offset = 4 * (y * columns + x);
      image.data[offset] = lut[3 * index];
      image.data[offset + 1] = lut[3 * index + 1];
      image.data[offset + 2] = lut[3 * index + 2];
      image.data[offset + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
  return canvas;
}
