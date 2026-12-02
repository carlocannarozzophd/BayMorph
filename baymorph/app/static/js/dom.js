// The one DOM helper of the page, and the number formats shared by the components.
// Text from the server or from files enters the page only as text nodes: el never
// parses markup, and styles go through the CSSOM because the content security
// policy forbids style attributes.

const MINUS = "−";
const DASH = "—";
const THIN_SPACE = " ";

function appendChildren(node, children) {
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    if (Array.isArray(child)) {
      appendChildren(node, child);
    } else if (child instanceof Node) {
      node.append(child);
    } else if (typeof child === "string" || typeof child === "number") {
      node.append(document.createTextNode(String(child)));
    } else {
      throw new TypeError(`el: a child must be a node, a string or a number, not ${typeof child}.`);
    }
  }
}

// el(tag, props, ...children): props is an object with
//   class (string or array), dataset (object), style (object, CSSOM only),
//   on (object of listeners), text (textContent); any other key is an attribute.
export function el(tag, props = {}, ...children) {
  if (props === null || typeof props !== "object" || Array.isArray(props)) {
    throw new TypeError("el: props must be an object.");
  }
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") {
      const names = Array.isArray(value) ? value : [value];
      for (const name of names.flatMap((item) => String(item ?? "").split(/\s+/))) {
        if (name) node.classList.add(name);
      }
    } else if (key === "dataset") {
      for (const [name, item] of Object.entries(value || {})) {
        if (item !== null && item !== undefined && item !== false) {
          node.dataset[name] = String(item);
        }
      }
    } else if (key === "style") {
      if (value === null || typeof value !== "object") {
        throw new TypeError("el: style must be an object of CSS properties.");
      }
      for (const [name, item] of Object.entries(value)) node.style.setProperty(name, String(item));
    } else if (key === "on") {
      for (const [name, listener] of Object.entries(value || {})) {
        node.addEventListener(name, listener);
      }
    } else if (key === "text") {
      node.textContent = value === null || value === undefined ? "" : String(value);
    } else if (/^on/i.test(key)) {
      throw new TypeError(`el: event handlers go in props.on, not as the attribute ${key}.`);
    } else if (value === true) {
      node.setAttribute(key, "");
    } else if (value !== false && value !== null && value !== undefined) {
      node.setAttribute(key, String(value));
    }
  }
  appendChildren(node, children);
  return node;
}

function isNumber(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function minus(text) {
  return text.replace(/-/g, MINUS);
}

// A number for display: «—» when missing, integers as they are, exponent form for
// very large or very small magnitudes, else `digits` significant digits.
export function formatNumber(value, digits = 4) {
  if (!isNumber(value)) return DASH;
  const size = Math.abs(value);
  if (Number.isInteger(value) && size < 1e6) return minus(String(value));
  if (size >= 1e5 || (size > 0 && size < 1e-3)) return minus(value.toExponential(digits - 1));
  return minus(value.toPrecision(digits));
}

export function formatFixed(value, decimals) {
  if (!isNumber(value)) return DASH;
  return minus(value.toFixed(decimals));
}

// A count with a thin space every three digits.
export function formatCount(n) {
  if (n === null || n === undefined || typeof n !== "number" || !Number.isFinite(n)) return DASH;
  const sign = n < 0 ? MINUS : "";
  const digits = String(Math.trunc(Math.abs(n)));
  return sign + digits.replace(/\B(?=(\d{3})+(?!\d))/g, THIN_SPACE);
}
