/* All papers on one page. Every one has a line with its curves and tables, and a link to its own page. */
VIEWS.papers = (DATA, root) => {
  const all = DATA.papers.map((p) => ({ ...p, total: sum(WORDS.map((w) => p.words[w] || 0)), text: [p.paper, p.title, p.authors, p.journal, ...p.about, ...p.averages.map((v) => v.what)].join(" ").toLowerCase(), far: Math.max(0, ...p.averages.map((v) => Math.abs(Math.log(v.ratio)))) }));
  const wholes = all.flatMap((p) => p.averages.map((v) => ({ y: v.ratio, word: v.word, name: `${v.what}, ${p.paper}` }))), good = wholes.filter((x) => x.word === "CONFIRMED").length, word = (w) => sum(all.map((p) => p.words[w] || 0)), total = sum(all.map((p) => p.total));
  const every = all.flatMap((p) => p.averages), scale = axis(every.map((v) => v.ratio), every.map((v) => v.ratio)), broad = axis(every.map((v) => v.low), every.map((v) => v.high)), state = { find: "", which: "all", order: "new" };
  /* 9912345 is from 1999, and quant-ph/0207088 from 2002 */
  const when = (p) => { const n = p.paper.split("/").at(-1); return (Number(n.slice(0, 2)) > 90 ? 0 : 1e9) + Number(n.replace(/\D/g, "").slice(0, 7)); };
  const missing = DATA.others + DATA.further.comparisons, compared = wholes.length + missing;
  const plenty = (n, one, many) => `${n} ${n === 1 ? one : many}`;

  const middle = (list) => [...list].sort((a, b) => a - b)[list.length >> 1];

  const header = () => [heading(DATA.title, "papers.json", () => draw(), `ScaLERQEC ${DATA.version}`), counted(DATA.proved, total)];
  const measured = () => [h("div", { style: "margin-top:32px" }, named("Cross-check by measurement", "These words and ratios come from samples. None of them is a proof.")),
    h("div", { class: "hero" }, h("div", {}, h("div", { class: "soft", text: "Curves and tables that agree" }), h("div", { class: "big", text: `${good} of ${compared}` }), h("div", { class: "soft", text: `from ${plural(all.length + DATA.further.papers, "paper")}` })),
      h("div", {}, h("div", { class: "headline" }, `Half of the curves here are within ${number(100 * middle(wholes.map((x) => Math.abs(x.y - 1))), 2)} % of the paper`, missing ? why("Only counted", DATA.why) : null), h("div", { class: "soft" }, `${total.toLocaleString("en")} numbers, each measured alone: ${WORDS.filter(word).map((w) => `${word(w).toLocaleString("en")} ${w}`).join(", ")}`, why("The words", MEANING)))),
    DATA.alerts.length ? h("ul", { class: "alerts" }, DATA.alerts.map((text) => h("li", { text }))) : null];

  const together = () => h("div", { class: "card" }, named("Measured / published", "One stroke for each curve and each table: the average of its numbers, divided by the published ones."),
    strips([{ name: "", base: "the published numbers", note: "", points: wholes }], scale, "Ours divided by the published numbers, for all curves and tables"), key(strokes(WORDS.filter((w) => wholes.some((x) => x.word === w)))));

  /* The curves of one paper on the axis of all */
  const ratios = (p) => fit((width) => {
    const X = broad.X(6, width - 6), tall = 15 * p.averages.length + 8, svg = s("svg", { viewBox: `0 0 ${width} ${tall}`, role: "img", "aria-label": `${p.paper}: ours divided by the published numbers` });
    for (const x of steps(broad, width)) svg.append(s("line", { x1: X(x), x2: X(x), y1: 0, y2: tall, stroke: x === 1 ? "var(--soft)" : "var(--grid)" }));
    p.averages.forEach((v, i) => { const y = 11 + 15 * i, ends = v.chance === null ? "" : ` (${number(v.low, 4)} to ${number(v.high, 4)})`;
      svg.append(s("g", hover(() => [`${number(v.ratio, 4)} times the published numbers${ends}`, v.what, v.says]), s("rect", { x: 0, y: y - 7, width, height: 15, fill: "transparent" }), v.chance === null ? null : s("line", { x1: X(v.low), x2: X(v.high), y1: y, y2: y, stroke: INK[v.word], "stroke-width": 2 }), sign(v.word, X(v.ratio), y, 4))); });
    return svg;
  });
  const verdict = (p) => { const n = p.averages.length, agree = p.averages.filter((v) => v.word === "CONFIRMED").length;
    return h("div", {}, h("div", { style: "font-weight:600" }, icon(agree === n ? "CONFIRMED" : p.averages.some((v) => v.word === "REFUTED") ? "REFUTED" : "OPEN"), `${agree} of ${n} agree${n === 1 && agree ? "s" : ""}`),
      h("div", { class: "facts", style: "margin:2px 0 0 20px;font-size:12px" }, `${plural(p.total, "number")}, measured: `, WORDS.filter((w) => p.words[w]).map((w) => `${p.words[w]}\u00a0${w}`).join(", "))); };
  const line = (p) => h("a", { href: `${p.page}#all`, class: "paper" }, h("div", { class: "drawn" }, p.picture ? small(p.picture) : null), h("div", {}, h("div", { style: "font-weight:600", text: p.title }), h("div", { class: "facts", text: `${by(p.authors)}, ${p.journal}` }),
      h("div", { class: "chips", style: "margin-top:5px" }, h("span", { class: "chip", text: p.paper }), ends_of(p.proved) ? h("span", { class: "chip", title: "Lean has checked these ends for the circuit of the script", text: `proved: ${ends_of(p.proved)}` }) : null, p.others ? h("span", { class: "chip", title: "Curves and tables of this paper that do not agree so far", text: `not here: ${p.others}` }) : null, p.looked ? h("span", { class: "chip", title: "Something was chosen after a look at the numbers of this paper", text: "choice after a look" }) : null,
        p.assumed ? h("span", { class: "chip", title: "The paper does not say what its errors are", text: "errors assumed" }) : null, p.specified ? h("span", { class: "chip", title: DATA.written.program, text: "specified" }) : null)), ratios(p), verdict(p));

  const FILTERS = { all: ["All", () => true], proved: ["With proved ends", (p) => ends_of(p.proved)], partly: ["Not all here", (p) => p.others], looked: ["Choice after a look", (p) => p.looked], refuted: ["REFUTED", (p) => p.words.REFUTED || p.averages.some((v) => v.word === "REFUTED")], specified: ["Specified", (p) => p.specified] };
  const ORDERS = { new: ["Newest", (a, b) => when(b) - when(a)], far: ["Largest difference", (a, b) => b.far - a.far], many: ["Most numbers", (a, b) => b.total - a.total] };
  const find = () => [h("div", { class: "bar", style: "margin:20px 0 0" }, named("The papers", "Each line opens the page of its paper: every number with its source and its error, and the program that was run. Search for a title, an author, a code, a decoder or a number of the arXiv."),
      h("input", { type: "search", placeholder: "Search", "aria-label": "Search the papers", value: state.find, style: "font:inherit;color:inherit;background:var(--surface);border:0;box-shadow:inset 0 0 0 1px var(--ring);border-radius:8px;padding:5px 11px;width:min(100%,220px)", oninput: (e) => { state.find = e.target.value; draw("list"); } }),
      choice("Which papers", Object.fromEntries(Object.entries(FILTERS).filter(([, [, f]]) => all.some(f)).map(([name, [text, f]]) => [name, `${text} ${all.filter(f).length}`])), state.which, (x) => { state.which = x; draw("find"); draw("list"); }), choice("In which order", Object.fromEntries(Object.entries(ORDERS).map(([name, [text]]) => [name, text])), state.order, (x) => { state.order = x; draw("find"); draw("list"); }))];
  const list = () => {
    const wanted = state.find.toLowerCase().split(/\s+/).filter(Boolean), some = all.filter(FILTERS[state.which][1]).filter((p) => wanted.every((x) => p.text.includes(x))).sort(ORDERS[state.order][1]);
    const top = fit((width) => { const X = broad.X(6, width - 6), svg = s("svg", { viewBox: `0 0 ${width} 14`, "aria-hidden": "true" }); for (const x of steps(broad, width)) svg.append(s("text", { x: Math.min(width - 12, Math.max(12, X(x))), y: 11, "text-anchor": "middle", text: exactly(x) })); return svg; });
    return [h("style", { text: ".paper{display:grid;grid-template-columns:92px minmax(0,1.5fr) minmax(0,1fr) minmax(0,.62fr);gap:8px 26px;padding:14px 8px;margin:0 -8px;border-top:1px solid var(--grid);color:inherit;text-decoration:none;align-items:center;border-radius:6px}a.paper:hover{background:var(--wash)}@media(max-width:760px){.paper{grid-template-columns:minmax(0,1fr)}.drawn:empty{display:none}}" }),
      h("div", { class: "card" }, some.length ? [h("div", { class: "paper", style: "border:0;padding-bottom:2px;font-size:12.5px;color:var(--soft)" }, h("div", { class: "drawn" }), h("div", { text: plural(some.length, "paper") }), h("div", {}, h("div", { text: "ours / published" }), top)), some.map(line)] : h("p", { class: "soft", text: "No paper has all of these words." }))];
  };

  const details = () => more(h("div", { class: "card", style: "margin-top:12px" }, h("h3", { text: "In words" }), h("ul", { class: "findings" }, DATA.limits.map((text) => h("li", { text })))),
    h("div", { class: "card", style: "margin-top:16px" }, table("All curves and tables", ["Paper", "Curve or table", "Word", "Numbers", "Ours / published", "95 % interval"], all.flatMap((p) => p.averages.map((v) => [p.paper, v.what, v.word, v.count, number(v.ratio, 4), v.chance === null ? "–" : `${number(v.low, 4)} to ${number(v.high, 4)}`])))));

  document.title = DATA.title;
  root.classList.add("stacked");
  const draw = parts(root, { header, measured, together, find, list, details });
  draw();
  return draw;
};
