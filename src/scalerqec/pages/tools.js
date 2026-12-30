/* Small tools */
const SVG = "http://www.w3.org/2000/svg";
function fill(node, attributes, children) {
  for (const [name, value] of Object.entries(attributes || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name === "text") node.textContent = value;
    else node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.flat(Infinity).filter((x) => x !== null && x !== undefined && x !== false));
  return node;
}
const h = (tag, attributes, ...children) => fill(document.createElement(tag), attributes, children);
const s = (tag, attributes, ...children) => fill(document.createElementNS(SVG, tag), attributes, children);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const HIGH = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
const raised = (x) => [...String(x)].map((c) => HIGH[c]).join(""), lowered = (x) => [...String(x)].map((c) => String.fromCharCode(0x2080 + Number(c))).join("");
function number(x, digits = 3) {
  if (x === null || x === undefined || !isFinite(x)) return "?";
  if (x === 0) return "0";
  const e = Math.floor(Math.log10(Math.abs(x)) + 1e-9);
  if (e < -3 || e > 5) return `${(x / 10 ** e).toFixed(digits - 1)}\u00a0×\u00a010${raised(e)}`; // a number stays on one line
  return String(Number(x.toPrecision(digits)));
}
const plain = (x, digits = 4) => number(x, digits).replace(/(\.\d*?)0+(?=\D|$)/, "$1").replace(/\.(?=\D|$)/, ""); // a number that somebody has chosen
const exactly = (x) => plain(x, [4, 5, 6, 7, 8, 9, 10, 11].find((n) => Number(x.toPrecision(n)) === x) || 12); // at a tick of an axis: 1.0015 and not 1.002
const percent = (x) => { const y = 100 * x; return `${Math.abs(y) >= 9.95 ? y.toFixed(0) : Math.abs(y) >= 0.95 ? y.toFixed(1) : Number(y.toPrecision(1))}\u00a0%`; };
const plural = (n, one) => `${n.toLocaleString("en")} ${one}${n === 1 ? "" : "s"}`;
const sum = (list) => list.reduce((a, b) => a + b, 0);
const capital = (text) => text[0].toUpperCase() + text.slice(1).replaceAll("+-", "±").replaceAll("chi^2", "χ²").replace(/([^.?])$/, "$1.");
const mix = (kinds) => Object.entries(kinds).map(([name, n]) => (n > 1 ? `${n} × ${name}` : name)).join(" + ");

/* Colours: one hue from the surface to the strongest step */
const RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"];
const dark = () => { const set = document.documentElement.dataset.theme; return set ? set === "dark" : matchMedia("(prefers-color-scheme: dark)").matches; };
function shade(x) {
  if (!(x > 0)) return css("--empty");
  const at = Math.min(1, x) * (RAMP.length - 1), i = Math.min(RAMP.length - 2, Math.floor(at)), t = at - i;
  const steps = dark() ? [...RAMP].reverse() : RAMP, part = (c, k) => parseInt(c.slice(1 + 2 * k, 3 + 2 * k), 16);
  return "#" + [0, 1, 2].map((k) => Math.round(part(steps[i], k) * (1 - t) + part(steps[i + 1], k) * t).toString(16).padStart(2, "0")).join("");
}
const onShade = (x) => ((Math.min(1, x) > 0.42) !== dark() ? "#ffffff" : dark() && !(x > 0.5) ? "#efefef" : "#0b0b0b");

/* The colours of designs, in a fixed order, and of sizes: from pale to strong */
const SERIES = ["--one", "--two", "--three", "--four", "--five", "--six", "--seven", "--eight"].map((name) => `var(${name})`);
const ordered = (i, n) => { if (n < 2) return SERIES[0]; const at = dark() ? 10 - (10 * i) / (n - 1) : 3 + (9 * i) / (n - 1); return RAMP[Math.round(at)]; };

/* The tooltip: the value first, then what it is */
const tip = document.getElementById("tip");
function showTip(event, lines) {
  tip.replaceChildren(h("b", { text: lines[0] }), ...lines.slice(1).filter(Boolean).map((text) => h("span", { text })));
  const box = event.type === "focus" || !event.clientX ? event.target.getBoundingClientRect() : null;
  const x = box ? box.right : event.clientX, y = box ? box.top : event.clientY, w = tip.offsetWidth, t = tip.offsetHeight;
  tip.style.left = `${Math.max(8, x + 14 + w > innerWidth ? x - w - 14 : x + 14)}px`;
  tip.style.top = `${Math.max(8, Math.min(innerHeight - t - 8, y + 14))}px`;
  tip.style.opacity = 1;
}
const hideTip = () => { tip.style.opacity = 0; };
const hover = (lines) => ({ onpointermove: (e) => showTip(e, lines()), onpointerleave: hideTip, onfocus: (e) => showTip(e, lines()), onblur: hideTip });

/* A page shows the answer. An explanation is behind a question mark, for those who ask, and all the rest is in the
   details at the end */
const why = (title, text) => h("button", { class: "why", "aria-label": `${title}: ${text}`, text: "?", onclick: (e) => showTip(e, [title, text]), ...hover(() => [title, text]) });
const named = (text, help) => h("h2", {}, text, help ? why(text, help) : null);
const more = (...children) => h("details", { class: "more", ontoggle: (e) => settle(e.target) }, h("summary", { text: "Details" }), children);
const words = (findings) => (findings.length ? h("div", { class: "card" }, h("h3", { text: "In words" }), h("ul", { class: "findings" }, findings.map(capital).map((text) => h("li", { text })))) : null);
const facts = (rows) => h("div", { class: "card" }, h("h3", { text: "What was simulated" }), h("table", { class: "facts" }, h("tbody", {}, rows.filter(Boolean).map(([name, value]) => h("tr", {}, h("td", { text: name }), h("td", { text: value }))))));

/* Charts */
/* A green check mark in a circle: Lean has checked this end of a rate. No measured point has this sign. */
const proved = (x, y, r = 7) => s("g", { class: "proved" }, s("circle", { cx: x, cy: y, r, fill: "var(--surface)", stroke: "var(--proved)", "stroke-width": r / 4.4 }),
  s("path", { d: `M${x - 0.46 * r} ${y + 0.05 * r}L${x - 0.11 * r} ${y + 0.39 * r}L${x + 0.5 * r} ${y - 0.37 * r}`, fill: "none", stroke: "var(--proved)", "stroke-width": r / 3.6, "stroke-linecap": "round", "stroke-linejoin": "round" }));
const key = (items) => h("div", { class: "key" }, items.map(([colour, text, round]) => h("span", {}, s("svg", { viewBox: "0 0 14 14" }, colour instanceof Node ? colour : round ? s("circle", { cx: 7, cy: 7, r: 5, fill: colour }) : s("line", { x1: 0, x2: 14, y1: 7, y2: 7, stroke: colour, "stroke-width": 2.5 })), text)));
const tile = (label, value, note) => h("div", { class: "card tile" }, h("div", { class: "label" }, label), h("div", { class: "value" }, value), h("div", { class: "note", text: note }));
const choice = (label, options, now, pick) => h("div", { class: "switch", role: "group", "aria-label": label }, Object.entries(options).map(([name, text]) => h("button", { "aria-pressed": String(now === name), text, onclick: () => pick(name) })));
const table = (title, head, rows, open) => h("details", { open }, h("summary", { text: title }), h("div", { class: "wide" }, h("table", {}, h("thead", {}, h("tr", {}, head.map((text) => h("th", { text })))), h("tbody", {}, rows.map((row) => h("tr", {}, row.map((text) => h("td", { text }))))))));
function ticks(low, high, log, most = 6) {
  const out = [];
  if (log && high / low > 6) {
    const a = Math.floor(Math.log10(low)), b = Math.ceil(Math.log10(high));
    const make = (digits, every) => Array.from({ length: b - a + 1 }, (_, i) => a + i).filter((e) => e % every === 0).flatMap((e) => digits.map((k) => Number(`${k}e${e}`))).filter((x) => x >= low * 0.999 && x <= high * 1.001);
    for (const digits of [[1, 2, 5], [1, 3], [1]]) { const some = make(digits, 1); if (some.length <= Math.max(2, most)) return some; }
    return make([1], Math.max(2, Math.ceil((b - a) / most)));
  }
  const rough = (high - low) / most, unit = 10 ** Math.floor(Math.log10(rough)), step = [1, 2, 5, 10].map((k) => k * unit).find((x) => x >= rough * 0.999);
  for (let i = Math.ceil(low / step - 1e-6); i * step <= high + 1e-6 * step; i++) out.push(Number((i * step).toPrecision(12)));
  return out;
}
/* The values themselves if they are a few whole numbers with room for their texts, and else the round numbers. */
const places = (xs, X, round) => { const own = [...new Set(xs)].sort((a, b) => a - b); return own.length > 2 && own.length < 9 && own.every((x, i) => Number.isInteger(x) && (!i || X(x) - X(own[i - 1]) > wide(exactly(x)) + 8)) ? own : round; };
const power = (text) => text.replace(/^1\s×\s/, ""); // 10⁻³ and not 1 × 10⁻³
const wide = (text) => 6.3 * [...text].length; // about how many pixels it needs
const short = (text, most) => ([...text].length > most ? [...text].slice(0, Math.max(1, most - 1)).join("").trimEnd() + "…" : text);
/* A chart is drawn for the width that it has on the screen, so its text has the same size in every window. It can be
   drawn as soon as it is on the page, by settle. */
function fit(make) {
  const box = h("div", { class: "chart" }); let had = 0;
  box.fit = () => { const width = Math.round(box.clientWidth); if (width && width !== had) { had = width; box.replaceChildren(make(width)); } };
  return box;
}
const settle = (part = document) => {
  for (const box of part.querySelectorAll(".chart")) box.fit();
  for (const svg of part.querySelectorAll(".card svg[role=img]")) { const card = svg.closest(".card"); if (card.querySelector("svg[role=img]") === svg && !card.querySelector(":scope > .file") && svg.getBoundingClientRect().width > 200) card.append(h("button", { class: "file", title: "Save this chart as an SVG file", "aria-label": "Save this chart as an SVG file", text: "SVG", onclick: () => saveChart(card) })); }
};
addEventListener("resize", () => settle());
/* Values with intervals, one row for each, on a common logarithmic axis, whose ends differ at least by the factor `span` */
function dots(rows, span = 3) {
  const height = 26 * rows.length + 30, good = rows.filter((r) => r.y > 0);
  let a = Math.min(...good.map((r) => (r.low > r.y / 100 ? r.low : r.y))), b = Math.max(...rows.map((r) => r.high)); if (b / a < span) { const m = Math.sqrt(a * b), far = Math.sqrt(1.08 * span); a = m / far; b = m * far; }
  return fit((width) => {
    const most = Math.max(10, Math.min(26, Math.floor(width / 18))), L = 10 + 6.8 * Math.min(most, Math.max(...rows.map((r) => r.name.length))), right = width - 74;
    const X = (x) => L + 12 + (Math.log(x / a) / Math.log(b / a)) * (right - L - 24), svg = s("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Logical error rates with their intervals" });
    for (const x of ticks(a, b, true, Math.max(3, Math.floor((right - L) / 62)))) svg.append(s("line", { x1: X(x), x2: X(x), y1: 4, y2: height - 22, stroke: "var(--grid)" }), s("text", { x: X(x), y: height - 6, "text-anchor": "middle", text: power(exactly(x)) }));
    rows.forEach((r, i) => { const y = 17 + 26 * i;
      svg.append(s("text", { x: L, y: y + 4, "text-anchor": "end", class: "strong", text: short(r.name, most) }), s("line", { x1: X(Math.max(a, r.low)), x2: X(r.high), y1: y, y2: y, stroke: r.colour, "stroke-width": 2 }), r.y > 0 ? s("circle", { cx: X(r.y), cy: y, r: 5, fill: r.colour, stroke: "var(--surface)", "stroke-width": 1.5 }) : "",
        s("text", { x: width, y: y + 4, "text-anchor": "end", text: number(r.y) }), s("rect", { class: "mark", x: L, y: y - 13, width: right - L, height: 26, fill: "transparent", ...hover(() => [number(r.y), r.name, `95 % interval ${number(r.low)} to ${number(r.high)}`]) })); });
    return svg;
  });
}
/* Curves and points over one horizontal axis, all of them read at once by a line that follows the pointer. A band is around a
   curve.
   series: [{ name, colour, curve: [{ x, y }], dash, points: [{ x, y, low, high }], band: [{ x, low, high }] }], marks: [{ x or y, text, wide }] */
function lines(series, { label, xname = "", yname = "", xlog = false, ylog = true, xtext = plain, height = 340, marks = [], ends = true, tipOf, xs, ys }) {
  const all = series.flatMap((one) => [...(one.curve || []), ...(one.points || [])]);
  if (!all.length) return h("p", { class: "soft", text: "There is nothing to draw yet." });
  const X0 = [...(xs || all.map((p) => p.x)), ...marks.filter((m) => m.x !== undefined).map((m) => m.x)], good = (y) => isFinite(y) && (!ylog || y > 0);
  const values = [...(ys || [...all.map((p) => p.y), ...all.filter((p) => good(p.low) && (!ylog || p.low > p.y / 30)).map((p) => p.low), ...all.map((p) => p.high), ...series.flatMap((one) => (one.band || []).flatMap((p) => [p.low, p.high]))]), ...marks.map((m) => m.y)].filter((y) => y !== undefined && good(y));
  let xa = Math.min(...X0), xb = Math.max(...X0), ya = Math.min(...values), yb = Math.max(...values);
  const f = xlog ? Math.log : (x) => x, g = ylog ? Math.log : (y) => y, widen = (a, b, by, log) => (log ? [a / (b / a || 1) ** by / 1.02, b * (b / a || 1) ** by * 1.02] : [a - (b - a || Math.abs(a) || 1) * by, b + (b - a || Math.abs(b) || 1) * by]);
  [xa, xb] = widen(xa, xb, 0.03, xlog); [ya, yb] = widen(ya, yb, 0.05, ylog);
  const inside = (p) => good(p.y) && p.y >= ya && p.y <= yb && p.x >= xa && p.x <= xb;
  const stops = [...new Set(series.flatMap((one) => (one.points && one.points.length ? one.points : one.curve || []).map((p) => p.x)))].filter((x) => x >= xa && x <= xb);
  const at = (one, x) => [...(one.points || []), ...(one.curve || [])].reduce((a, b) => (a && Math.abs(f(a.x) - f(x)) <= Math.abs(f(b.x) - f(x)) ? a : b), null);
  const draw = (width) => {
    const tall = Math.min(height, Math.max(210, 0.85 * width)), T = yname ? 26 : 10, B = tall - (xname ? 40 : 24), names = ends && series.length > 1 && width > 480;
    const up = ticks(ya, yb, ylog, Math.max(3, Math.floor((B - T) / 42))).map((y) => [y, power(exactly(y))]);
    const L = Math.max(36, 12 + Math.max(...up.map(([, text]) => wide(text)))), right = width - (names ? 12 + Math.max(...series.map((one) => wide(one.name))) : 10);
    const X = (x) => L + ((f(x) - f(xa)) / (f(xb) - f(xa))) * (right - L), Y = (y) => B - ((g(y) - g(ya)) / (g(yb) - g(ya))) * (B - T);
    const svg = s("svg", { viewBox: `0 0 ${width} ${tall}`, role: "img", "aria-label": label });
    if (yname) svg.append(s("text", { x: 0, y: 11, text: yname }));
    for (const [y, text] of up) svg.append(s("line", { x1: L, x2: right, y1: Y(y), y2: Y(y), stroke: "var(--grid)" }), s("text", { x: L - 7, y: Y(y) + 4, "text-anchor": "end", text }));
    svg.append(s("line", { x1: L, x2: right, y1: B, y2: B, stroke: "var(--axis)" }));
    for (const x of places(stops, X, ticks(xa, xb, xlog, Math.min(8, Math.floor((right - L) / 62))))) svg.append(s("text", { x: X(x), y: B + 17, "text-anchor": "middle", text: (xtext === plain ? exactly : xtext)(x) }));
    if (xname) svg.append(s("text", { x: (L + right) / 2, y: tall - 3, "text-anchor": "middle", text: xname }));
    for (const m of marks) {
      if (m.wide) svg.append(s("rect", { x: X(Math.max(xa, m.x - m.wide)), width: Math.max(1, X(Math.min(xb, m.x + m.wide)) - X(Math.max(xa, m.x - m.wide))), y: T, height: B - T, fill: "var(--wash)" }));
      if (m.x !== undefined) { const left = X(m.x) + 8 + wide(m.text) > right; svg.append(s("line", { x1: X(m.x), x2: X(m.x), y1: T, y2: B, stroke: "var(--soft)", "stroke-dasharray": "3 4" }), s("text", { x: X(m.x) + (left ? -6 : 6), y: T + 10, "text-anchor": left ? "end" : null, text: m.text })); }
      else svg.append(s("line", { x1: L, x2: right, y1: Y(m.y), y2: Y(m.y), stroke: "var(--soft)", "stroke-dasharray": "3 4" }), s("text", { x: L + 6, y: Y(m.y) - 6, text: m.text }));
    }
    const tails = [], edge = (y) => Y(Math.min(yb, Math.max(ya, good(y) ? y : ya))).toFixed(1);
    for (const one of series) if (one.band && one.band.length > 1) svg.append(s("path", { d: [...one.band.map((p) => [p.x, p.high]), ...[...one.band].reverse().map((p) => [p.x, p.low])].map(([x, y], i) => `${i ? "L" : "M"}${X(x).toFixed(1)} ${edge(y)}`).join("") + "z", fill: one.colour, opacity: 0.14 }));
    for (const one of series) {
      const curve = (one.curve || []).filter(inside), points = one.points || [];
      if (curve.length > 1) svg.append(s("path", { d: curve.map((p, i) => `${i ? "L" : "M"}${X(p.x).toFixed(1)} ${Y(p.y).toFixed(1)}`).join(""), fill: "none", stroke: one.colour, "stroke-width": 2, "stroke-linejoin": "round", "stroke-dasharray": one.dash ? "5 5" : null }));
      for (const p of points) {
        if (good(p.y)) { if (p.high > p.low) svg.append(s("line", { x1: X(p.x), x2: X(p.x), y1: Y(Math.min(yb, p.high)), y2: good(p.low) ? Y(Math.max(ya, p.low)) : B, stroke: one.colour, "stroke-width": 1.5 })); if (inside(p)) svg.append(s("circle", { cx: X(p.x), cy: Y(p.y), r: 4, fill: one.colour, stroke: "var(--surface)", "stroke-width": 1.5 })); }
        else if (good(p.high) && p.high <= yb) { const x = X(p.x), y = Y(p.high); svg.append(s("path", { d: `M${x - 5} ${y}h10l-5 8z`, fill: "none", stroke: one.colour, "stroke-width": 1.5 })); } // no failure was seen: probably below this
      }
      const last = [...curve, ...points.filter(inside)].sort((a, b) => b.x - a.x)[0];
      if (names && last) tails.push({ one, y: Y(last.y) });
    }
    tails.sort((a, b) => a.y - b.y).forEach((t, i) => { if (i) t.y = Math.max(t.y, tails[i - 1].y + 13); });
    const over = tails.length ? Math.max(0, tails[tails.length - 1].y - B) : 0;
    for (const t of tails) svg.append(s("text", { x: right + 6, y: t.y - over + 4, text: t.one.name }));
    const cross = s("line", { y1: T, y2: B, stroke: "var(--soft)", opacity: 0 });
    const reads = tipOf || ((x) => [`${xname || "x"} = ${xtext(x)}`, ...series.map((one) => { const p = at(one, x); return p && Math.abs(X(p.x) - X(x)) < 6 ? `${one.name}: ${p.y > 0 || !ylog ? number(p.y) : "no failure"}${p.high > p.low ? ` (${number(p.low, 2)} to ${number(p.high, 2)})` : ""}` : null; })]);
    svg.append(cross, s("rect", { class: "mark", x: L, y: T, width: right - L, height: B - T, fill: "transparent", style: "cursor:crosshair", onpointerleave: () => { hideTip(); cross.setAttribute("opacity", 0); }, onpointermove: (e) => {
      const box = svg.getBoundingClientRect(), u = ((e.clientX - box.left) / box.width) * width, x = stops.reduce((a, b) => (Math.abs(X(b) - u) < Math.abs(X(a) - u) ? b : a));
      cross.setAttribute("x1", X(x)); cross.setAttribute("x2", X(x)); cross.setAttribute("opacity", 1);
      showTip(e, reads(x));
    } }));
    return svg;
  };
  return h("div", {}, fit(draw), series.length > 1 ? key(series.map((one) => [one.colour, one.name])) : null);
}
function columns(rows, { height = 120, label, tipOf, pick, picked }) {
  const base = height - 20, left = 38, top = Math.max(1e-12, ...rows.map((r) => r.value)), longest = Math.max(...rows.map((r) => wide(String(r.name))));
  return fit((width) => {
    const step = (width - left) / rows.length, thick = Math.min(24, Math.max(1.5, step - 2)), every = Math.ceil((longest + 8) / step);
    const g = s("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
    for (const part of [0.5, 1]) g.append(s("line", { x1: left, x2: width, y1: base - part * (base - 10), y2: base - part * (base - 10), stroke: "var(--grid)" }), s("text", { x: left - 6, y: base - part * (base - 10) + 4, "text-anchor": "end", text: percent(part * top) }));
    g.append(s("line", { x1: left, x2: width, y1: base, y2: base, stroke: "var(--axis)" }));
    rows.forEach((row, i) => {
      const x = left + i * step + (step - thick) / 2, tall = Math.max(0, row.value / top) * (base - 10), r = Math.min(4, thick / 2, tall);
      const on = picked === undefined || picked === null || picked === i;
      g.append(s("path", { d: `M${x} ${base}v${-(tall - r)}q0 ${-r} ${r} ${-r}h${thick - 2 * r}q${r} 0 ${r} ${r}v${tall - r}z`, fill: "var(--one)", opacity: on ? 1 : 0.35 }));
      g.append(s("rect", { x: left + i * step, y: 0, width: step, height: base, fill: "transparent", class: pick ? "mark" : null, tabindex: pick && rows.length < 60 ? 0 : null, role: pick ? "button" : null, "aria-label": `${row.name}: ${percent(row.value)}`,
        onclick: pick && (() => pick(i)), onkeydown: pick && ((e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(i); } }), ...hover(() => tipOf(row)) }));
      if (i % every === 0) g.append(s("text", { x: left + (i + 0.5) * step, y: height - 5, "text-anchor": "middle", text: row.name }));
    });
    return g;
  });
}
function bars(rows, { tipOf, pick, picked }) {
  const top = Math.max(1e-12, ...rows.map((r) => r.value));
  return h("div", { style: "display:grid;grid-template-columns:minmax(60px,max-content) 1fr 3.6em;gap:7px 10px;align-items:center;font-size:13px" }, rows.map((row, i) => [
    pick ? h("button", { class: "left", style: "text-align:left;overflow-wrap:anywhere;max-width:190px" + (picked === i ? ";font-weight:650" : ""), onclick: () => pick(i), text: row.name }) : h("span", { style: "overflow-wrap:anywhere;max-width:190px", text: row.name }),
    h("span", { class: "track", tabindex: 0, ...hover(() => tipOf(row)) }, h("i", { style: `width:${Math.max(0, 100 * row.value / top)}%` })), h("span", { class: "num soft", text: percent(row.value) })]));
}

/* The qubits where they are, with the checks and the pairs that interact. DATA has `qubits` and `links`, and may have
   `detectors`, `blocks` and `layers`. */
function lattice(DATA) {
  const SHOWN = DATA.qubits, byId = new Map(SHOWN.map((q) => [q.id, q]));
  const nearest = (() => {
    const pts = SHOWN.slice(0, 1500); let best = Infinity;
    for (let i = 0; i < pts.length; i++) for (let j = 0; j < i; j++) { const d = Math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y); if (d > 1e-6 && d < best) best = d; }
    return isFinite(best) ? best : 1;
  })();
  const links = DATA.links.filter(([a, b]) => byId.has(a) && byId.has(b)).map(([a, b]) => [byId.get(a), byId.get(b)]), far = ([a, b]) => Math.hypot(a.x - b.x, a.y - b.y);
  const usual = links.map(far).sort((a, b) => a - b)[links.length >> 1] || nearest, near = links.filter((pair) => far(pair) < 1.7 * usual); // the others would hide them
  const isCheck = (q) => /check/.test(q.role), called = (q) => (q.role === "observable" ? `L${q.id - DATA.detectors.length}` : String(q.id));
  function shape(q, r, attributes) {
    if (q.role === "X check") return s("rect", { x: q.x - r * 0.88, y: q.y - r * 0.88, width: 1.76 * r, height: 1.76 * r, rx: r * 0.22, ...attributes });
    if (q.role === "Z check") return s("rect", { x: q.x - r * 0.8, y: q.y - r * 0.8, width: 1.6 * r, height: 1.6 * r, rx: r * 0.2, transform: `rotate(45 ${q.x} ${q.y})`, ...attributes });
    if (q.role === "check" || q.role === "observable") return s("rect", { x: q.x - r * 0.88, y: q.y - r * 0.88, width: 1.76 * r, height: 1.76 * r, rx: r * 0.5, ...attributes });
    return s("circle", { cx: q.x, cy: q.y, r, ...attributes });
  }
  const AREAS = (DATA.blocks || []).length ? DATA.blocks : DATA.layers || [], KIND = SHOWN[0].role === "detector" ? "Detector" : "Qubit";
  const SMALL = 7.2; // nobody can read letters of fewer pixels
  /* `values` says how strong the colour of a qubit is and `lit` how strong that of a pair with a gate is, from the
     strongest one down. Without `lit`, the pairs that are near are thin lines. `paint` gives a colour to those without a
     value. */
  function qubitMap({ values, tipOf, block, overlay, lit, tall = 560, pale = () => false, paint = () => null }) {
    const mine = block ? SHOWN.filter((q) => block.qubits.includes(q.id)) : SHOWN, inside = new Set(mine), r = 0.4 * nearest, pad = 1.1 * nearest;
    const xs = mine.map((q) => q.x), ys = mine.map((q) => q.y), named = !block && AREAS.length > 0;
    const x0 = Math.min(...xs) - pad, y0 = Math.min(...ys) - pad - (named ? 1.2 * nearest : 0), w = Math.max(Math.max(...xs) + pad - x0, 4 * nearest), t = Math.max(Math.max(...ys) + pad - y0, 3 * nearest);
    const top = Math.max(1e-12, ...(lit ? lit.map((c) => c.share) : mine.map((q) => values(q) || 0)));
    return [fit((width) => {
      const scale = Math.min(width / w, tall / t); // from the lattice to the screen
      const svg = s("svg", { class: "map", viewBox: `${x0} ${y0} ${w} ${t}`, style: `max-height:${tall}px`, role: "img", "aria-label": `Map of the ${KIND.toLowerCase()}s. All its numbers are in the table at the end of the page.` });
      if (!lit) svg.append(s("path", { d: near.filter(([a, b]) => inside.has(a) && inside.has(b)).map(([a, b]) => `M${a.x} ${a.y}L${b.x} ${b.y}`).join(""), stroke: "var(--grid)", "stroke-width": 0.09 * nearest, fill: "none" }));
      else for (const c of [...lit].reverse()) {
        const [a, b] = c.qubits.map((i) => byId.get(i)); if (!inside.has(a) || !inside.has(b)) continue;
        const at = { x1: a.x, y1: a.y, x2: b.x, y2: b.y };
        svg.append(s("line", { ...at, stroke: shade(c.share / top), "stroke-width": Math.max((far([a, b]) < 1.7 * usual ? 0.2 : 0.1) * nearest, 1.5 / scale), "stroke-opacity": c.power < 2 * c.error ? 0.3 : null }), s("line", { ...at, stroke: "transparent", "stroke-width": 0.5 * nearest, class: "mark", ...hover(() => tipOf(c)) }));
      }
      if (named) for (const area of AREAS) {
        const q = area.qubits.map((i) => byId.get(i)).filter(Boolean); if (!q.length) continue;
        const left = Math.min(...q.map((p) => p.x)) - r, most = Math.floor(((Math.max(...q.map((p) => p.x)) + r - left + 0.5 * nearest) * scale) / 6.6);
        if (most > 2) svg.append(s("text", { x: left, y: Math.min(...q.map((p) => p.y)) - 1.4 * r, style: `font-size:${12 / scale}px`, text: area.name.length <= most ? area.name : short(area.name.replace(/ of .*/, ""), most) }));
      }
      for (const q of mine) {
        const v = values(q), x = v === null ? 0 : v / top, size = lit ? 0.7 : isCheck(q) ? 0.92 : 1;
        svg.append(shape(q, size * r, { fill: v === null ? paint(q) || "var(--empty)" : shade(x), stroke: v === null || !(x > 0.02) ? "var(--axis)" : "none", "stroke-width": 0.03 * nearest, "fill-opacity": pale(q) ? 0.3 : null, class: "mark", ...hover(() => tipOf(q)) }));
        if (!overlay && (lit ? 0.28 : 0.36) * nearest * scale > SMALL) svg.append(s("text", { x: q.x, y: q.y + Math.min((lit ? 0.1 : 0.13) * nearest, 5.6 / scale), "text-anchor": "middle", style: `font-size:${Math.min((lit ? 0.28 : 0.36) * nearest, 16 / scale)}px;fill:${v === null && paint(q) ? "#fff" : v === null || !(x > 0.02) || pale(q) ? "var(--soft)" : onShade(x)}`, text: called(q) }));
      }
      if (overlay) overlay(svg, r, scale);
      return svg;
    }), top];
  }
  const roleKey = (look = () => ({ fill: "var(--soft)" })) => [...new Set(SHOWN.map((q) => q.role))].map((role) => h("span", {}, s("svg", { viewBox: "-1.2 -1.2 2.4 2.4" }, shape({ x: 0, y: 0, role }, 1, look(role))), role));
  return { SHOWN, KIND, SMALL, nearest, byId, isCheck, called, shape, qubitMap, roleKey };
}

/* What if some noise were weaker or stronger? Every failing shot gets the weight of the product of the factors of its faults.
   If the noise that a shot meets depends on the shot, as in a program that decides, `passed` has its rates for all kinds. */
function reweigh({ reweight: R, ler }, factors) {
  const each = R.mixtures.map((row) => sum(row.map((part, k) => part * factors[k])));
  const mean = (shots) => {
    const total = new Map(), products = []; let all = 0;
    shots.faults.forEach((faults, i) => {
      let w = shots.passed ? Math.exp(-sum(shots.passed[i].map((r, m) => r * (each[m] - 1)))) : 1; for (const m of faults) w *= each[m];
      const f = shots.family[i], had = total.get(f) || [0, 0]; had[0] += w; had[1] += 1; total.set(f, had); all += w; products.push(w);
    });
    const n = shots.faults.length, families = [...total.values()], g = families.length, value = all / n;
    const without = families.map(([w, k]) => (all - w) / (n - k)), middle = sum(without) / g;
    if (!(value > 0) || factors.every((x) => x === factors[0]) && factors[0] === 1) return [value, 0];
    // As next_one in rare/estimate.py: for much stronger noise, shots with more faults than any in the sample would matter most. The tail of the largest products tells how much.
    products.sort((a, b) => b - a);
    const k = Math.floor(Math.min(n - 1, 0.2 * n, 3 * Math.sqrt(n))), tail = products[k] > 0 ? (sum(products.slice(0, k).map((x) => Math.log(x / products[k]))) + 5) / (k + 10) : 0.5, next = products[0] / (1 - Math.min(tail, 0.9)) / n;
    return [value, Math.hypot(g > 1 ? Math.sqrt(((g - 1) / g) * sum(without.map((x) => (x - middle) ** 2))) : 0, next) / value];
  };
  const less = sum(R.rates.map((r, m) => r * (each[m] - 1))), [fails, a] = mean(R.failing);
  if (!R.kept) return { factor: fails * Math.exp(-less), error: a, kept: null };
  const [stays, b] = mean(R.kept);
  return { factor: fails / stays, error: Math.hypot(a, b), kept: Math.min(1, ler.kept * stays * Math.exp(-less)) };
}

/* The 95 % interval of the logical error rate if it changes by this factor, with the errors of both. As `Change` in diagnosis.py. */
function changed({ value, low, high }, { factor, error }) {
  const y = value * factor, wide = (x) => Math.exp(Math.hypot(Math.log(x), 1.959964 * error));
  return y > 0 && Number.isFinite(error) ? { y, low: low > 0 ? y / wide(value / low) : 0, high: Math.min(y * wide(high / value), Math.max(y, 1)) } : { y, low: 0, high: 1 };
}
const between = ({ low, high }) => `${number(low, 2)} to ${number(high, 2)}`;

/* What nobody may overlook */
const alerts = (texts) => (texts.length ? h("ul", { class: "alerts" }, texts.map((text) => h("li", { text }))) : null);

/* The answer first: the number, what matters most, and what nobody may overlook */
function answer(DATA, kept = "of the shots are kept") {
  const l = DATA.ler, [first, next] = DATA.budget, half = first.if.halved, close = next && first.power - next.power < 2 * Math.hypot(first.error, next.error);
  const said = [DATA.sizes["1"] ? `One fault alone can cause a logical error: ${percent(DATA.sizes["1"])} of the failures.` : null, DATA.sample.effective < 100 ? "Few failing shots: all numbers here are rough. More seconds make them better." : null, ...l.warnings.map(capital)].filter(Boolean);
  return [h("div", { class: "hero" },
    h("div", {}, h("div", { class: "soft", text: "Logical error rate" }), h("div", { class: "big", text: number(l.value) }), h("div", { class: "soft", text: `95 % interval ${number(l.low, 2)} to ${number(l.high, 2)}` + (l.kept === null ? "" : `  ·  ${percent(l.kept)} ${kept}`) })),
    h("div", {}, h("div", { class: "headline", text: !next ? `It grows like p^${DATA.power.value.toFixed(1)}` : close ? `${capital(first.name).slice(0, -1)} and ${next.name} matter most` : `${capital(first.name).slice(0, -1)} matters most` }),
      half.factor > 0 && half.error < 0.3 ? h("div", { class: "soft", text: `Half as much ${next ? first.name : "noise"}: ${half.factor < 1 ? `${number(1 / half.factor, 2)} times fewer` : `${number(half.factor, 2)} times as many`} logical errors` }) : null)),
    alerts(said)];
}

/* The error budget, and sliders for the strength of every kind of noise. `state` has their `factors`, and one for `all`. */
function budgetView(DATA, state) {
  const R = DATA.reweight, top = Math.max(...DATA.budget.map((b) => b.share)), readouts = [];
  const live = h("div", { class: "result" });
  const apply = () => {
    const f = state.factors.map((x) => x * state.all), now = reweigh(DATA, f), same = f.every((x) => x === 1), rough = now.error > 0.3 || !isFinite(now.error), rate = changed(DATA.ler, same ? { factor: 1, error: 0 } : now);
    live.replaceChildren(...(same ? [h("span", { class: "soft", text: "Move a slider: what would help?" })] : [
      h("div", { class: "live", text: number(rate.y) }), h("div", { class: "soft" }, h("b", { text: now.factor < 1 && now.factor > 0 ? `${number(1 / now.factor, 3)} times lower` : `${number(now.factor, 3)} times as high` }), h("div", { text: `${between(rate)}${now.kept === null ? "" : `, keeps ${percent(now.kept)}`}` })),
      h("button", { class: "plain", text: "Reset", onclick: () => { state.factors.fill(1); state.all = 1; apply(); } }),
      rough ? h("div", { class: "warn", text: "▲ Too large a change for this sample. Run the changed noise itself." }) : null].filter(Boolean)));
    readouts.forEach((show) => show());
  };
  const slider = (name, get, set) => {
    const text = h("span", { class: "num soft" }), input = h("input", { type: "range", min: 0, max: 2, step: 0.05, "aria-label": `Strength of ${name}`, oninput: () => { set(Number(input.value)); apply(); } });
    readouts.push(() => { input.value = get(); text.textContent = `× ${plain(get())}`; });
    return [input, text];
  };
  const rows = DATA.budget.map((b) => { const k = R.kinds.indexOf(b.name); return [
    h("span", { text: b.name }), h("span", { class: "track", tabindex: 0, ...hover(() => [`${percent(b.share)} of the error budget`, `power ${b.power.toFixed(3)} ± ${number(b.error, 1)}`, `${number(b.rate, 3)} faults per shot`, `halved: LER × ${number(b.if.halved.factor, 3)}`, `doubled: LER × ${number(b.if.doubled.factor, 3)}`, `without it: LER × ${number(b.if.removed.factor, 2)}`]) }, h("i", { style: `width:${Math.max(0, 100 * b.share / top)}%` })),
    h("span", { class: "num", text: percent(b.share) }), slider(b.name, () => state.factors[k], (x) => { state.factors[k] = x; })]; });
  const node = h("div", { class: "card" }, named("What matters", "How strongly the logical error rate depends on each kind of noise. A slider makes a noise weaker or stronger, and the decoder stays the same."),
    h("div", { class: "kinds" }, rows, h("span", { class: "all" }), h("span", { text: "All noise" }), h("span"), h("span"), slider("all noise", () => state.all, (x) => { state.all = x; })), live);
  apply();
  return node;
}

/* The logical error rate against the strength of all noise, as far as the sample can tell */
function strengths(DATA) {
  const xs = Array.from({ length: 25 }, (_, i) => 0.25 * 8 ** (i / 24));
  const line = (f) => xs.map((x) => ({ x, ...reweigh(DATA, f.map((a) => a * x)) })).filter((p) => p.error < 0.3 && p.factor > 0).map((p) => ({ x: p.x, ...changed(DATA.ler, p) }));
  const curve = line(DATA.reweight.kinds.map(() => 1));
  return curve.length > 1 ? h("div", { class: "card" }, h("h3", { text: "Logical error rate, if all noise changes" }), lines([{ name: "as it is", colour: SERIES[0], curve, band: curve }], { height: 220, ends: false, xlog: true, xs: [0.25, 2], xname: "strength of all noise", xtext: (x) => `× ${number(x, 2)}`, marks: [{ x: 1, text: "" }], label: "Logical error rate against the strength of all noise" })) : null;
}

/* A chart as an SVG file for a paper or a talk: with its key, its colours and its size on the screen, and without
   anything that only the page knows */
const LOOK = ["fill", "stroke", "stroke-width", "stroke-dasharray", "fill-opacity", "opacity", "font-size", "font-weight", "font-family", "text-anchor"];
function still(svg, from) {
  const box = svg.getBoundingClientRect(), [x, y, w, t] = svg.getAttribute("viewBox").split(" ").map(Number), scale = Math.min(box.width / w, box.height / t), nodes = (one) => [...one.querySelectorAll("*")];
  const at = [box.left - from.left + (box.width - scale * w) / 2 - scale * x, box.top - from.top + (box.height - scale * t) / 2 - scale * y].map((z) => z.toFixed(2));
  const copy = s("g", { transform: `translate(${at}) scale(${scale})` }, [...svg.childNodes].map((node) => node.cloneNode(true))), to = nodes(copy);
  nodes(svg).forEach((node, i) => {
    const now = getComputedStyle(node), clear = /rgba\((.*), ([\d.]+)\)/.exec(now.fill);
    if (now.fill === "rgba(0, 0, 0, 0)") return to[i].remove(); // it only feels the pointer
    for (const name of LOOK) if (now.getPropertyValue(name)) to[i].setAttribute(name, now.getPropertyValue(name));
    if (clear) { to[i].setAttribute("fill", `rgb(${clear[1]})`); to[i].setAttribute("fill-opacity", clear[2] * now.fillOpacity); }
    for (const name of ["class", "style", "tabindex", "role"]) to[i].removeAttribute(name);
  });
  return copy;
}
function saveChart(card) {
  const svg = card.querySelector("svg[role=img]"), notes = card.querySelector(".key"), from = svg.getBoundingClientRect(), last = notes ? notes.getBoundingClientRect() : from, pad = 8;
  const file = s("svg", { xmlns: SVG, width: Math.ceil(from.width + 2 * pad), height: Math.ceil(last.bottom - from.top + 2 * pad) }), all = s("g", { transform: `translate(${pad} ${pad})` }, still(svg, from));
  file.append(s("rect", { width: "100%", height: "100%", fill: css("--surface") }), all);
  for (const note of notes ? notes.children : []) for (const part of note.childNodes) {
    const range = document.createRange(); range.selectNode(part);
    const box = range.getBoundingClientRect(), x = box.left - from.left, y = box.top - from.top, look = getComputedStyle(note);
    if (part.nodeType === 3) all.append(s("text", { x, y: y + 0.78 * box.height, fill: look.color, "font-size": look.fontSize, "font-family": look.fontFamily, text: part.data }));
    else if (part.localName === "svg") all.append(still(part, from));
    else all.append(s("defs", {}, s("linearGradient", { id: "ramp" }, part.dataset.stops.split(" ").map((colour, i, every) => s("stop", { offset: i / (every.length - 1), "stop-color": colour })))), s("rect", { x, y, width: box.width, height: box.height, rx: box.height / 2, fill: "url(#ramp)" }));
  }
  h("a", { href: URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(file)], { type: "image/svg+xml" })), download: "chart.svg" }).click();
}

/* What every page has */
const VIEWS = {};
const heading = (title, file, redraw, about) => h("div", { class: "top" }, h("h1", {}, title, about ? h("span", { class: "about", text: about }) : null), h("div", { class: "bar", style: "margin:0" },
  h("button", { class: "plain", text: "Save the numbers", onclick: () => h("a", { href: URL.createObjectURL(new Blob([JSON.stringify(DATA)], { type: "application/json" })), download: file }).click() }),
  h("button", { class: "plain", text: "Light or dark", onclick: () => { document.documentElement.dataset.theme = dark() ? "light" : "dark"; redraw(); } })));
/* Every part of a page is a function that makes its nodes. draw(name) makes one of them again, draw() all. What had the
   focus of the keyboard has it again, and what was open is open. */
function parts(root, makers) {
  const place = Object.fromEntries(Object.keys(makers).map((name) => [name, h("section", { id: name })]));
  root.replaceChildren(...Object.values(place));
  const says = (node) => node.getAttribute("aria-label") || node.textContent, all = (part, what) => [...part.querySelectorAll(what)];
  return (only) => { for (const [name, make] of Object.entries(makers)) if (!only || only === name) {
    const part = place[name], keys = "button, input, select, summary, [tabindex]", had = document.activeElement, at = all(part, keys).indexOf(had), open = all(part, "details").map((x) => x.open);
    part.replaceChildren(...[make()].flat(Infinity).filter(Boolean));
    all(part, "details").forEach((x, i) => { if (i in open) x.open = open[i]; });
    settle(part);
    if (at >= 0) { const now = all(part, keys), same = now.filter((x) => says(x) === says(had)); (same.includes(now[at]) ? now[at] : same[0] || now[at] || part).focus({ preventScroll: true }); }
  } hideTip(); };
}

/* A page with much data carries them compressed, as text in base64 */
const unpacked = (text) => new Response(new Blob([Uint8Array.from(atob(text), (c) => c.charCodeAt(0))]).stream().pipeThrough(new DecompressionStream("deflate"))).json();
