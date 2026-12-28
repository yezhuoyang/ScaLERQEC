/* The three words and ratios of numbers, for the page of a paper and for that of all papers */
const WORDS = ["CONFIRMED", "REFUTED", "OPEN"], INK = { CONFIRMED: "var(--one)", REFUTED: "var(--bad)", OPEN: "var(--soft)" };

/* A disc, a diamond or an open square: the word can be seen without its colour. The signs ✓ ○ ✗ are only for proofs. */
function sign(word, x = 7, y = 7, r = 5) {
  const d = r + 1.5;
  if (word === "CONFIRMED") return s("circle", { cx: x, cy: y, r, fill: INK[word] });
  if (word === "REFUTED") return s("path", { d: `M${x} ${y - d}l${d} ${d}l${-d} ${d}l${-d} ${-d}z`, fill: INK[word] });
  return s("rect", { x: x - r + 1, y: y - r + 1, width: 2 * r - 2, height: 2 * r - 2, fill: "var(--surface)", stroke: INK.OPEN, "stroke-width": 2 });
}
const icon = (word) => s("svg", { viewBox: "0 0 14 14", style: "width:14px;height:14px;display:inline-block;vertical-align:-2px;margin-right:6px" }, sign(word));

/* A code or a circuit: its qubits with its checks */
const ROLES = { "X check": "var(--seven)", "Z check": "var(--six)", check: "var(--seven)" };
function parts_of(code) {
  const n = (what) => code.qubits.filter((q) => q.role === what).length, checks = code.qubits.length - n("data");
  return plural(n("data"), "data qubit") + (checks ? `, ${plural(checks, "qubit")} for checks` : "");
}
function picture(code, bare) {
  const map = lattice(code);
  return h("div", {}, bare ? null : [h("h3", { text: code.title }), h("p", { class: "soft", style: "margin:2px 0 6px", text: parts_of(code) })], map.qubitMap({ values: () => null, paint: (q) => ROLES[q.role], tipOf: (q) => [`${q.role} ${q.id}`], tall: 300 })[0],
    h("div", { class: "key" }, map.roleKey((role) => ({ fill: ROLES[role] || "var(--empty)", stroke: "var(--axis)", "stroke-width": 0.12 }))));
}
/* The same without letters, as small as a line of a list */
function small(code, width = 92, height = 68) {
  const { nearest } = lattice(code), xs = code.qubits.map((q) => q.x), ys = code.qubits.map((q) => q.y), pad = 0.6 * nearest, at = new Map(code.qubits.map((q) => [q.id, q]));
  const x0 = Math.min(...xs) - pad, y0 = Math.min(...ys) - pad, w = Math.max(...xs) + pad - x0, t = Math.max(...ys) + pad - y0, pixel = Math.max(w / width, t / height), r = Math.max(0.36 * nearest, 1.4 * pixel);
  const dot = ({ x, y, role }) => (role === "data" ? `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0z` : role === "Z check" ? `M${x} ${y - r}l${r} ${r}l${-r} ${r}l${-r} ${-r}z` : `M${x - 0.8 * r} ${y - 0.8 * r}h${1.6 * r}v${1.6 * r}h${-1.6 * r}z`);
  const far = code.links.map(([a, b]) => [at.get(a), at.get(b)]).filter(([a, b]) => a && b).map(([a, b]) => [Math.hypot(a.x - b.x, a.y - b.y), a, b]), usual = far.map(([d]) => d).sort((a, b) => a - b)[far.length >> 1];
  return s("svg", { viewBox: `${x0} ${y0} ${w} ${t}`, style: `width:${width}px;height:${height}px`, role: "img", "aria-label": `${code.title}: ${parts_of(code)}` }, s("title", { text: `${code.title}: ${parts_of(code)}` }),
    s("path", { d: far.filter(([d]) => d < 1.7 * usual).map(([, a, b]) => `M${a.x} ${a.y}L${b.x} ${b.y}`).join(""), stroke: "var(--axis)", "stroke-width": 0.7 * pixel, fill: "none" }),
    [...new Set(code.qubits.map((q) => q.role))].map((role) => s("path", { d: code.qubits.filter((q) => q.role === role).map(dot).join(""), fill: ROLES[role] || "var(--soft)" })));
}

/* A logarithmic axis for ratios, around 1 */
function axis(low, high) {
  const good = (list, y) => list.filter((x) => x > 0 && isFinite(x) && x > y / 30);
  let a = Math.min(0.999, ...good(low, 1)), b = Math.max(1.001, ...good(high, 1));
  const by = (b / a) ** 0.04; a /= by; b *= by;
  return { a, b, X: (left, right) => (y) => left + (Math.log(Math.min(b, Math.max(a, y)) / a) / Math.log(b / a)) * (right - left) };
}
function steps(scale, room) {
  const most = Math.max(4, Math.floor(room / 58)), usual = ticks(scale.a, scale.b, true, most);
  const more = usual.length < 4 && scale.b < 100 * scale.a ? [0.01, 0.1, 1, 10].flatMap((k) => [1, 1.5, 2, 3, 5, 7].map((x) => Number((k * x).toPrecision(2)))).filter((x) => x > scale.a && x < scale.b) : [];
  return more.length > usual.length && more.length <= most ? more : usual;
}

/* Many ratios in one line for each kind of number: a stroke is one number, a diamond one that is REFUTED */
function strips(list, scale, label) {
  const column = Math.max(...list.map((row) => wide(row.note || "")));  // the words stand below each other
  return fit((width) => {
    const under = list.some((row) => 6.8 * [...row.name].length + column + 34 > width), down = under ? 17 : 0, up = list.every((row) => !row.name) ? 18 : 0, tall = 48 + down - up;  // or below the names, if there is no room
    const X = scale.X(6, width - 6), height = tall * list.length + 18, svg = s("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
    for (const y of steps(scale, width)) svg.append(s("text", { x: Math.min(width - 14, Math.max(12, X(y))), y: height - 3, "text-anchor": "middle", text: exactly(y) }));
    list.forEach((row, i) => {
      const top = tall * i + down - up, y = top + 32, left = under ? 15 : width - column * 0.97;
      for (const x of steps(scale, width)) svg.append(s("line", { x1: X(x), x2: X(x), y1: top + 22, y2: top + 42, stroke: "var(--grid)" }));
      svg.append(s("line", { x1: X(1), x2: X(1), y1: top + 20, y2: top + 44, stroke: "var(--soft)" }), s("text", { x: 0, y: top + 12 - down, style: "fill:var(--ink)", text: short(row.name, Math.floor((width - (under ? 0 : column + 34)) / (under ? 5.6 : 6.8))) }), ...(row.word ? [s("text", { x: left, y: top + 12, text: row.note }), sign(row.word, left - 10, top + 8, 4.5)] : [s("text", { x: under ? 0 : width, y: top + 12, "text-anchor": under ? "start" : "end", text: row.note || "" })]));
      for (const p of row.points) svg.append(p.word === "REFUTED" ? sign(p.word, X(p.y), y, 3.5) : s("line", { x1: X(p.y), x2: X(p.y), y1: y - 7, y2: y + 7, stroke: INK[p.word], "stroke-width": 2, opacity: 0.6 }));
      if (row.middle) svg.append(s("line", { x1: X(row.middle.low), x2: X(row.middle.high), y1: y, y2: y, stroke: "var(--ink)", "stroke-width": 2.5 }), s("circle", { cx: X(row.middle.y), cy: y, r: 5, fill: "var(--ink)", stroke: "var(--surface)", "stroke-width": 1.5 }));
      const near = (e) => { const u = e.type === "focus" ? X(1) : ((e.clientX - svg.getBoundingClientRect().left) / svg.getBoundingClientRect().width) * width; return row.points.reduce((m, p) => (Math.abs(X(p.y) - u) < Math.abs(X(m.y) - u) ? p : m)); };
      if (row.says) svg.append(s("rect", { x: 0, y: top - down, width, height: 18 + down, fill: "transparent", ...hover(() => [row.name, row.says]) }));
      const tell = (e) => { const p = near(e); showTip(e, [`${number(p.y, 4)} times ${row.base}`, p.name, p.word]); };
      svg.append(s("rect", { class: "mark", x: 0, y: top + 18, width, height: 28, fill: "transparent", tabindex: 0, "aria-label": `${row.name} ${row.note || ""}`, onpointermove: tell, onpointerleave: hideTip, onfocus: tell, onblur: hideTip }));
    });
    return svg;
  });
}

const by = (authors) => { const all = authors.split(", "); return all.length > 3 ? `${all[0]} et al.` : authors; };
/* What the words mean, for the question marks of the pages */
const MEANING = "These words come from measurements, and none of them is a proof. CONFIRMED: both numbers agree within their errors. REFUTED: they differ by more than both errors explain. OPEN: no contradiction, but one of the errors is too large for a word.";
const strokes = (words) => words.map((w) => [w === "REFUTED" ? sign(w) : s("line", { x1: 7, x2: 7, y1: 1, y2: 13, stroke: INK[w], "stroke-width": 2 }), w]);
