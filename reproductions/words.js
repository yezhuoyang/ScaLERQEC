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

/* A logarithmic axis for ratios, around 1 */
function axis(low, high) {
  const good = (list, y) => list.filter((x) => x > 0 && isFinite(x) && x > y / 30);
  let a = Math.min(0.999, ...good(low, 1)), b = Math.max(1.001, ...good(high, 1));
  const by = (b / a) ** 0.04; a /= by; b *= by;
  return { a, b, X: (left, right) => (y) => left + (Math.log(Math.min(b, Math.max(a, y)) / a) / Math.log(b / a)) * (right - left) };
}
const steps = (scale, room) => ticks(scale.a, scale.b, true, Math.max(4, Math.floor(room / 58)));

/* Many ratios in one line for each kind of number: a stroke is one number, a diamond one that is REFUTED */
function strips(list, scale, label) {
  const tall = 48;
  return fit((width) => {
    const X = scale.X(6, width - 6), height = tall * list.length + 18, svg = s("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
    for (const y of steps(scale, width)) svg.append(s("text", { x: Math.min(width - 14, Math.max(12, X(y))), y: height - 3, "text-anchor": "middle", text: plain(y) }));
    list.forEach((row, i) => {
      const top = tall * i, y = top + 32, most = Math.floor((width - wide(row.note || "") - 34) / 6.8);
      for (const x of steps(scale, width)) svg.append(s("line", { x1: X(x), x2: X(x), y1: top + 22, y2: top + 42, stroke: "var(--grid)" }));
      svg.append(s("line", { x1: X(1), x2: X(1), y1: top + 20, y2: top + 44, stroke: "var(--soft)" }), s("text", { x: 0, y: top + 12, style: "fill:var(--ink)", text: short(row.name, most) }), s("text", { x: width, y: top + 12, "text-anchor": "end", text: row.note || "" }), row.word ? sign(row.word, width - wide(row.note) * 0.97 - 10, top + 8, 4.5) : "");
      for (const p of row.points) svg.append(p.word === "REFUTED" ? sign(p.word, X(p.y), y, 3.5) : s("line", { x1: X(p.y), x2: X(p.y), y1: y - 7, y2: y + 7, stroke: INK[p.word], "stroke-width": 2, opacity: 0.6 }));
      if (row.middle) svg.append(s("line", { x1: X(row.middle.low), x2: X(row.middle.high), y1: y, y2: y, stroke: "var(--ink)", "stroke-width": 2.5 }), s("circle", { cx: X(row.middle.y), cy: y, r: 5, fill: "var(--ink)", stroke: "var(--surface)", "stroke-width": 1.5 }));
      const near = (e) => { const u = e.type === "focus" ? X(1) : ((e.clientX - svg.getBoundingClientRect().left) / svg.getBoundingClientRect().width) * width; return row.points.reduce((m, p) => (Math.abs(X(p.y) - u) < Math.abs(X(m.y) - u) ? p : m)); };
      const tell = (e) => { const p = near(e); showTip(e, [`${number(p.y, 4)} times ${row.base}`, p.name, p.word]); };
      svg.append(s("rect", { class: "mark", x: 0, y: top + 18, width, height: 28, fill: "transparent", tabindex: 0, "aria-label": `${row.name} ${row.note || ""}`, onpointermove: tell, onpointerleave: hideTip, onfocus: tell, onblur: hideTip }));
    });
    return svg;
  });
}

const strokes = (words) => words.map((w) => [w === "REFUTED" ? sign(w) : s("line", { x1: 7, x2: 7, y1: 1, y2: 13, stroke: INK[w], "stroke-width": 2 }), w]);
