/* All papers on one page. Every one has a line with its curves and tables, and a link to its own page. */
VIEWS.papers = (DATA, root) => {
  const all = DATA.papers.map((p) => ({ ...p, total: sum(WORDS.map((w) => p.words[w] || 0)), text: [p.paper, p.title, p.authors, p.journal, ...p.about, ...p.averages.map((v) => v.what)].join(" ").toLowerCase(), far: Math.max(0, ...p.averages.map((v) => Math.abs(Math.log(v.ratio)))) }));
  const wholes = all.flatMap((p) => p.averages.map((v) => ({ y: v.ratio, word: v.word, name: `${v.what}, ${p.paper}` }))), good = wholes.filter((x) => x.word === "CONFIRMED").length, word = (w) => sum(all.map((p) => p.words[w] || 0)), total = sum(all.map((p) => p.total));
  const every = all.flatMap((p) => p.averages), scale = axis(every.map((v) => v.ratio), every.map((v) => v.ratio)), broad = axis(every.map((v) => v.low), every.map((v) => v.high)), state = { find: "", which: "all", order: "new" };
  /* 9912345 is from 1999, and quant-ph/0207088 from 2002 */
  const when = (p) => { const n = p.paper.split("/").at(-1); return (Number(n.slice(0, 2)) > 90 ? 0 : 1e9) + Number(n.replace(/\D/g, "").slice(0, 7)); };
  const missing = DATA.others + DATA.further.comparisons, compared = wholes.length + missing;
  const plenty = (n, one, many) => `${n} ${n === 1 ? one : many}`;

  const header = () => [heading("ScaLERQEC", "papers.json", () => draw()), h("h2", { style: "margin-top:14px", text: DATA.title }), h("div", { class: "facts", text: "Every number comes with its source, its error, our error, and the program that was run. A line opens the page of its paper." }),
    h("div", { class: "hero" }, h("div", {}, h("div", { class: "soft", text: "Curves and tables that ScaLERQEC finds again" }), h("div", { class: "big", text: `${good} of ${compared}` }), h("div", { class: "soft", text: `from ${plural(all.length + DATA.further.papers, "paper")}, ScaLERQEC ${DATA.version}` })),
      h("div", { class: "tiles" }, tile("Not here", String(missing), `curves and tables that do not agree so far: ${DATA.others} of these papers${DATA.further.papers ? `, and ${DATA.further.comparisons} of ${plural(DATA.further.papers, "paper")} without a page` : ""}`), tile([icon("CONFIRMED"), "Single numbers, CONFIRMED"], `${word("CONFIRMED").toLocaleString("en")} of ${total.toLocaleString("en")}`, "each of them alone, within the errors of both"), tile([icon("REFUTED"), "REFUTED, ", icon("OPEN"), "OPEN"], `${word("REFUTED")} and ${word("OPEN").toLocaleString("en")}`, "farther apart than both errors explain; no contradiction, but not exact enough alone"),
        tile("With a specification", `${sum(all.map((p) => p.specified))} of ${wholes.length}`, "curves and tables whose circuit, noise and promises are texts in LogicalQ"))),
    h("ul", { class: "card findings" }, DATA.limits.map((text) => h("li", { text })))];

  const together = () => [h("h2", { text: "All curves and tables" }), h("p", { class: "lead", text: "Ours divided by the published number, on average over a curve or a table." }),
    h("div", { class: "card" }, strips([{ name: "Each stroke is one", base: "the published numbers", note: `${wholes.length} curves and tables`, points: wholes }], scale, "Ours divided by the published numbers, for all curves and tables"), key(strokes(WORDS.filter((w) => wholes.some((x) => x.word === w)))))];

  /* The curves of one paper on the axis of all */
  const ratios = (p) => fit((width) => {
    const X = broad.X(6, width - 6), tall = 15 * p.averages.length + 8, svg = s("svg", { viewBox: `0 0 ${width} ${tall}`, role: "img", "aria-label": `${p.paper}: ours divided by the published numbers` });
    for (const x of steps(broad, width)) svg.append(s("line", { x1: X(x), x2: X(x), y1: 0, y2: tall, stroke: x === 1 ? "var(--soft)" : "var(--grid)" }));
    p.averages.forEach((v, i) => { const y = 11 + 15 * i, ends = v.chance === null ? "" : ` (${number(v.low, 4)} to ${number(v.high, 4)})`;
      svg.append(s("g", hover(() => [`${number(v.ratio, 4)} times the published numbers${ends}`, v.what, v.says]), s("rect", { x: 0, y: y - 7, width, height: 15, fill: "transparent" }), v.chance === null ? null : s("line", { x1: X(v.low), x2: X(v.high), y1: y, y2: y, stroke: INK[v.word], "stroke-width": 2 }), sign(v.word, X(v.ratio), y, 4))); });
    return svg;
  });
  const bar = (p) => h("div", {}, h("div", { style: "display:flex;gap:2px;height:10px;border-radius:3px;overflow:hidden", role: "img", "aria-label": WORDS.map((w) => `${p.words[w] || 0} ${w}`).join(", ") }, WORDS.filter((w) => p.words[w]).map((w) => h("i", { style: `flex:${p.words[w]};background:${w === "OPEN" ? "var(--axis)" : INK[w]}` }))),
    h("div", { class: "facts", style: "margin-top:4px;font-size:12px" }, WORDS.filter((w) => p.words[w]).map((w) => h("span", { style: "margin-right:10px;white-space:nowrap" }, icon(w), `${p.words[w]} ${w}`))));
  const line = (p) => h("a", { href: `${p.page}#all`, class: "paper" }, h("div", { class: "drawn" }, p.picture ? small(p.picture) : null), h("div", {}, h("div", { style: "font-weight:600", text: p.title }), h("div", { class: "facts", text: `${p.authors}, ${p.journal}` }),
      h("div", { class: "chips", style: "margin-top:5px" }, h("span", { class: "chip", text: p.paper }), p.others ? h("span", { class: "chip", text: `not here: ${plenty(p.others, "curve or table that does not agree", "curves and tables that do not agree")}` }) : null, p.looked ? h("span", { class: "chip", text: "a choice after a look at the numbers" }) : null, p.marked ? h("span", { class: "chip", text: `${p.marked} only with our choice *` }) : null,
        p.specified ? h("span", { class: "chip", title: DATA.written.program, text: p.specified === p.averages.length ? "written with a specification" : `${p.specified} of ${p.averages.length} written with a specification` }) : null, p.assumed ? h("span", { class: "chip", text: "errors assumed" }) : null)), ratios(p), bar(p));

  const FILTERS = { all: ["All", () => true], partly: ["Partly here", (p) => p.others], looked: ["With a choice after a look", (p) => p.looked], refuted: ["With a REFUTED curve or number", (p) => p.words.REFUTED || p.averages.some((v) => v.word === "REFUTED")], specified: ["With a specification", (p) => p.specified] };
  const ORDERS = { new: ["Newest first", (a, b) => when(b) - when(a)], far: ["Largest difference first", (a, b) => b.far - a.far], many: ["Most numbers first", (a, b) => b.total - a.total] };
  const find = () => [h("h2", { text: "The papers" }), h("p", { class: "lead", text: "Search for a title, an author, a code, a decoder or a number of the arXiv." }),
    h("div", { class: "bar" }, h("input", { type: "search", placeholder: "Search", "aria-label": "Search the papers", value: state.find, style: "font:inherit;color:inherit;background:var(--surface);border:0;box-shadow:inset 0 0 0 1px var(--ring);border-radius:8px;padding:5px 11px;width:min(100%,260px)", oninput: (e) => { state.find = e.target.value; draw("list"); } }),
      choice("Which papers", Object.fromEntries(Object.entries(FILTERS).filter(([, [, f]]) => all.some(f)).map(([name, [text, f]]) => [name, `${text} ${all.filter(f).length}`])), state.which, (x) => { state.which = x; draw("find"); draw("list"); }), choice("In which order", Object.fromEntries(Object.entries(ORDERS).map(([name, [text]]) => [name, text])), state.order, (x) => { state.order = x; draw("find"); draw("list"); }))];
  const list = () => {
    const wanted = state.find.toLowerCase().split(/\s+/).filter(Boolean), some = all.filter(FILTERS[state.which][1]).filter((p) => wanted.every((x) => p.text.includes(x))).sort(ORDERS[state.order][1]);
    const top = fit((width) => { const X = broad.X(6, width - 6), svg = s("svg", { viewBox: `0 0 ${width} 14`, "aria-hidden": "true" }); for (const x of steps(broad, width)) svg.append(s("text", { x: Math.min(width - 12, Math.max(12, X(x))), y: 11, "text-anchor": "middle", text: exactly(x) })); return svg; });
    return [h("style", { text: ".paper{display:grid;grid-template-columns:92px minmax(0,1.5fr) minmax(0,1fr) minmax(0,.62fr);gap:8px 26px;padding:14px 8px;margin:0 -8px;border-top:1px solid var(--grid);color:inherit;text-decoration:none;align-items:center;border-radius:6px}a.paper:hover{background:var(--wash)}@media(max-width:760px){.paper{grid-template-columns:minmax(0,1fr)}.drawn:empty{display:none}}" }),
      h("div", { class: "card" }, some.length ? [h("div", { class: "paper", style: "border:0;padding-bottom:2px;font-size:12.5px;color:var(--soft)" }, h("div", { class: "drawn" }), h("div", { text: plural(some.length, "paper") }), h("div", {}, h("div", { text: "ours / published, for each curve or table" }), top), h("div", { text: "single numbers" })), some.map(line)] : h("p", { class: "soft", text: "No paper has all of these words." }))];
  };

  document.title = `${DATA.title}: ${good} of ${compared} curves and tables`;
  const draw = parts(root, { header, together, find, list });
  draw();
  return draw;
};
