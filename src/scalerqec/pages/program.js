/* The page of a diagnosis of a program that decides */
VIEWS.program = (DATA, root) => {
  const state = { factors: DATA.reweight.kinds.map(() => 1), all: 1, measure: "share", line: null, pattern: 0, example: 0 };
  const BOTH = [["var(--one)", "all shots that count"], ["var(--two)", "failing shots"]];

  /* The lines of the source. A part such as "f.py:3-7" stands for all lines of an expression */
  const covers = (name) => { const [, file, first, last] = /^(.*:)?(\d+)(?:-(\d+))?$/.exec(name); return Array.from({ length: Number(last || first) - Number(first) + 1 }, (_, i) => `${file || ""}${Number(first) + i}`); };
  const LINES = DATA.source.flatMap((file) => file.lines), textOf = new Map(LINES.map((x) => [x.name, x.text])), saysOf = (name) => (textOf.get(covers(name)[0]) || "").trim();
  const budgetOf = new Map(DATA.lines.flatMap((part) => covers(part.name).map((name, i) => [name, [part, i]]))), askOf = new Map(DATA.decisions.map((d) => [covers(d.name)[0], d]));
  const called = (name) => `${/-\d+$/.test(name) ? "Lines" : "Line"} ${name}`, often = (ler) => (ler === null ? "too few ordinary shots to tell" : number(ler, 2));
  /* A part of all shots. If at most one ordinary shot is there, the true average is hardly more than five */
  const N = DATA.experiment.shots, usual = (x, ler) => (ler === null && x * N < 1.5 ? `< ${percent(5 / N)}` : percent(x));

  function header() {
    const e = DATA.experiment, l = DATA.ler, sizes = Object.entries(DATA.sizes), typical = sizes.reduce((a, b) => (b[1] > a[1] ? b : a)), least = sizes[0];
    return [
      heading("Why the program fails", "diagnosis.json", draw),
      h("div", { class: "hero" }, h("div", {}, h("div", { class: "soft", text: l.kept === null ? "Logical error rate per shot" : "Logical error rate per shot that counts" }), h("div", { class: "big", text: number(l.value) }), h("div", { class: "soft", text: `95 % interval ${number(l.low, 2)} to ${number(l.high, 2)}` })),
        h("div", { class: "tiles" },
          tile("Growth with the noise", ["like p", h("sup", { text: DATA.power.value.toFixed(1) })], `power ${DATA.power.value.toFixed(2)} ± ${number(DATA.power.error, 1)}`),
          tile("Faults behind a failure", typical[0], `in ${percent(typical[1])}` + (least[0] !== typical[0] ? `; at least ${least[0]} (${percent(least[1])})` : "")),
          l.kept === null ? null : tile("Shots that count", percent(l.kept), "the program discards the others"),
          tile("Paths of the failing shots", e.paths[1].toLocaleString("en"), `${e.paths[0].toLocaleString("en")} among ordinary shots`))),
      h("p", { class: "facts", text: [e.noise, e.decoding, `${number(e.faults_per_shot, 3)} faults in any shot`, `${plural(DATA.sample.failures, "failing shot")} examined`].filter(Boolean).join("  ·  ") }),
      h("ul", { class: "card findings" }, [...DATA.findings, ...l.warnings].map(capital).map((text) => h("li", { text }))),
    ];
  }

  /* Two bars for everything that has a share in all shots and in the failing ones */
  const pairs = (rows, tipOf) => h("div", {}, h("div", { class: "pairs" }, rows.map((row) => [
    row.pick ? h("button", { class: "left", onclick: row.pick, "aria-pressed": String(row.picked), text: row.name }) : h("span", { text: row.name }),
    h("span", { class: "track two", tabindex: 0, ...hover(() => tipOf(row)) }, row.pair.map((x, i) => h("i", { style: `width:${Math.min(100, 100 * x)}%;background:${BOTH[i][0]}` }))),
    h("span", { class: "num soft" }, row.pair.map((x) => h("div", { text: percent(x) })))])), key(BOTH));

  function program() {
    const MEASURES = { share: ["Error budget", (x) => x.share, "How much the logical error rate depends on the noise of each line."], in_cores: ["In cores", (x) => x.in_cores, "Where the faults are without which there would have been no failure."] };
    const [, value, says] = MEASURES[state.measure], top = Math.max(1e-12, ...DATA.lines.map(value)), again = (change) => { Object.assign(state, change); draw("program"); };
    const row = ({ name, text }, at, all) => {
      const [part, i] = budgetOf.get(name) || [], ask = askOf.get(name), x = part ? value(part) / top : 0, open = part || ask, on = state.line === name;
      const gap = at && Number(/\d+$/.exec(name)[0]) > Number(/\d+$/.exec(all[at - 1].name)[0]) + 1; // another function begins
      return h(open ? "button" : "div", { class: gap ? "line gap" : "line", "aria-pressed": open ? String(on) : null, onclick: open ? () => again({ line: on ? null : name }) : null,
        ...(open ? hover(() => [part ? `${percent(value(part))} ${state.measure === "share" ? "of the error budget" : "of the faults in cores"}` : `true in ${percent(ask.some[1])} of the failing shots`, part ? called(part.name) : called(ask.name), part && ask ? `true in ${usual(ask.some[0], ask.ler)} of all shots, and in ${percent(ask.some[1])} of the failing ones` : null, "select to see more"]) : {}) },
        h("span", { class: "at", text: /\d+$/.exec(name)[0] }), h("span", { class: "heat", style: part ? `background:${shade(x)};color:${x > 0.02 ? onShade(x) : "var(--soft)"}` : null, text: part && i === 0 ? percent(value(part)) : "" }), h("span", { class: "says", text: text || " " }),
        ask ? h("span", { class: "ask", text: `true in ${usual(ask.some[0], ask.ler)} → ${percent(ask.some[1])}` }) : null);
    };
    const listing = DATA.source.map((file) => h("div", { class: "card" }, h("div", { class: "bar" }, h("h3", { style: "margin:0;flex:1", text: file.file.split(/[\\/]/).pop() }), file === DATA.source[0] ? choice("What the colours show", Object.fromEntries(Object.entries(MEASURES).map(([name, [title]]) => [name, title])), state.measure, (name) => again({ measure: name })) : null),
      h("div", { class: "code" }, file.lines.map(row)), DATA.decisions.length ? h("p", { class: "soft", style: "margin-top:10px;font-size:12.5px", text: "→: in how many of all shots a question is answered with yes, and in how many of the failing ones." }) : null));
    return [h("h2", { text: "Where in the program" }), h("p", { class: "lead", text: `${says} Select a line to see more about it.` }),
      h("div", { class: "row where" }, h("div", { class: "stack" }, listing.length ? listing : h("div", { class: "card soft", text: "The source of the program cannot be read." })), h("div", { class: "stack" }, state.line === null ? sums(again) : details(again)))];
  }
  /* What is there without a selected line */
  function sums(again) {
    const bad = Object.entries(DATA.mistakes);
    return [
      DATA.decisions.length ? h("div", { class: "card" }, h("h3", { text: "Shots in which a question is answered with yes" }), pairs(DATA.decisions.map((d) => ({ name: d.name, d, pair: d.some, picked: false, pick: () => again({ line: covers(d.name)[0] }) })), ({ d }) => [`LER then: ${often(d.ler)}`, d.text || called(d.name), `asked ${number(d.asked[0], 3)} times in a shot, ${number(d.asked[1], 3)} times in a failing one`])) : null,
      h("div", { class: "card" }, h("h3", { text: "How failing shots end" }), bars(Object.entries(DATA.ends).map(([name, value]) => ({ name, value })), { tipOf: (r) => [percent(r.value), r.name] })),
      bad.length ? h("div", { class: "card" }, h("h3", { text: "Failing shots in which the decoder was wrong" }), bars(bad.map(([name, value]) => ({ name: /\d/.test(name) ? called(name) : name, value, says: /\d/.test(name) ? saysOf(name) : "so the failure comes from elsewhere" })), { tipOf: (r) => [percent(r.value), r.name, r.says] })) : null,
      h("div", { class: "card" }, h("h3", { text: "Error budget by qubit" }), columns(DATA.qubits.map((q) => ({ ...q, value: q.share })), { label: "Error budget by qubit", tipOf: (q) => [percent(q.share), `qubit ${q.name}`, `power ${number(q.power, 3)} ± ${number(q.error, 1)}`, `${number(q.rate, 2)} faults per shot`] }))];
  }
  function details(again) {
    const [part] = budgetOf.get(state.line) || [], d = askOf.get(state.line), fact = (name, value) => h("tr", {}, h("td", { text: name }), h("td", { text: value }));
    const close = h("button", { class: "plain", text: "Close", onclick: () => again({ line: null }) });
    return [
      part ? h("div", { class: "card" }, h("div", { class: "bar" }, h("h3", { style: "margin:0;flex:1", text: `${called(part.name)}: its noise` }), d ? null : close), h("table", {}, h("tbody", {}, fact("Share of the error budget", percent(part.share)), fact("Power", `${number(part.power, 3)} ± ${number(part.error, 1)}`), fact("Faults per shot", number(part.rate, 3)), fact("Share of the faults in cores", percent(part.in_cores))))) : null,
      d ? h("div", { class: "card" }, h("div", { class: "bar" }, h("h3", { style: "margin:0;flex:1", text: `${called(d.name)}: its answers` }), close), pairs([{ name: "ever yes", pair: d.some }], () => [`${usual(d.some[0], d.ler)} of all shots`, `${percent(d.some[1])} of the failing ones`]),
        h("table", { style: "margin-top:10px" }, h("tbody", {}, fact("LER after a yes", often(d.ler)), fact("Asked in a shot", `${number(d.asked[0], 3)} times`), fact("Asked in a failing one", `${number(d.asked[1], 3)} times`), fact("Yes in a shot", `${number(d.yes[0], 3)} times`), fact("Yes in a failing one", `${number(d.yes[1], 3)} times`))),
        d.turns.length > 2 ? h("div", { style: "margin-top:14px" }, h("h3", { text: "How often in one shot the answer is yes" }), pairs(d.turns.map((pair, i) => ({ name: i === 12 ? "12 or more" : i, pair })), (r) => [`${percent(r.pair[0])} of all shots`, `${percent(r.pair[1])} of the failing ones`, `yes ${r.name} times`])) : null) : null];
  }

  function paths() {
    if (!DATA.decisions.length) return null;
    const chips = (answers) => { // equal ones in a row become one
      const out = []; for (const [name, yes] of answers) { const last = out[out.length - 1]; if (last && last[0] === name && last[1] === yes) last[2]++; else out.push([name, yes, 1]); }
      const shown = out.length > 14 ? [...out.slice(0, 13), null, out[out.length - 1]] : out;
      return shown.map((one) => (one ? h("span", { class: `chip mark${one[1] ? " yes" : ""}`, tabindex: 0, ...hover(() => [one[1] ? "yes" : "no", saysOf(one[0]) || called(one[0]), one[2] > 1 ? `${one[2]} times in a row` : null]), text: `${one[0]} ${one[1] ? "yes" : "no"}${one[2] > 1 ? ` × ${one[2]}` : ""}` }) : h("span", { text: "…" })));
    };
    return [h("h2", { text: "Which way failing shots take" }), h("p", { class: "lead", text: `The answers of the most frequent paths, each with its line. These are ${percent(sum(DATA.ways.map((w) => w.share[1])))} of the failing shots.` }),
      h("div", { class: "card" }, h("div", { class: "wide" }, h("table", {}, h("thead", {}, h("tr", {}, ["Answers", "Failing shots", "All shots", "LER on this path"].map((text) => h("th", { text })))), h("tbody", {}, DATA.ways.map((w) => h("tr", {}, h("td", {}, h("div", { class: "chips" }, w.answers.length ? chips(w.answers) : "no question")), h("td", { text: percent(w.share[1]) }), h("td", { text: usual(w.share[0], w.ler) }), h("td", { text: w.ler === null ? "–" : number(w.ler, 2) })))))))];
  }

  function how() {
    const p = DATA.patterns[state.pattern], x = p.examples[state.example], again = (change) => { Object.assign(state, change); draw("how"); };
    const list = DATA.patterns.map((q, i) => h("button", { class: "pattern", "aria-pressed": String(i === state.pattern), onclick: () => again({ pattern: i, example: 0 }) }, h("span", { class: "share", text: percent(q.share) }), h("span", { text: mix(q.kinds) || "no fault at all" }), h("span", { class: "soft", style: "font-size:12.5px", text: `${plural(q.size, "fault")}, ${plural(q.distinct, "different set")}` })));
    const lineOf = (f) => (/\(lines? ([^,)]*)/.exec(f.text) || [])[1];
    return [h("h2", { text: "How it fails" }), h("p", { class: "lead", text: "From every failing shot, faults were taken away as long as it still failed. What is left is a core: without any one of its faults, the shot would have been right. Select a kind of core to see examples." }),
      h("div", { class: "row how" }, h("div", { class: "stack" }, h("div", { class: "card" }, h("h3", { text: "Kinds of cores, by their share of the failures" }), h("div", { class: "list" }, list), h("p", { class: "soft", style: "margin-top:8px;font-size:12.5px", text: `${DATA.patterns.length > 1 ? `These ${DATA.patterns.length} kinds are` : "This kind is"} ${percent(sum(DATA.patterns.map((q) => q.share)))} of the failures.` }))),
        h("div", { class: "stack" }, h("div", { class: "card" }, h("div", { class: "bar" }, h("h3", { style: "margin:0;flex:1", text: mix(p.kinds) || "No fault at all" }), p.examples.length > 1 ? h("div", { class: "switch", role: "group", "aria-label": "Example" }, p.examples.map((_, i) => h("button", { "aria-pressed": String(i === state.example), text: `Example ${i + 1}`, onclick: () => again({ example: i }) }))) : null),
          h("ol", { class: "faults" }, x.faults.map((f, i) => h("li", {}, h("span", { class: "badge", text: i + 1 }), h("span", {}, f.text, lineOf(f) && saysOf(lineOf(f)) ? h("div", { class: "quote", text: saysOf(lineOf(f)) }) : null)))),
          x.faults.length ? null : h("p", { class: "soft", text: "The shot fails by the chance of its results alone." })),
          h("div", { class: "card" }, h("h3", { text: "Faults in a core" }), columns(Object.entries(DATA.sizes).map(([name, value]) => ({ name, value })), { height: 110, label: "Number of faults in a core", tipOf: (r) => [percent(r.value), `of the failures need ${plural(Number(r.name), "fault")}`] }))))];
  }

  function tables() {
    const part = (x) => [percent(x.share), number(x.power, 3), number(x.error, 1), number(x.rate, 3), percent(x.in_cores)], head = ["Share", "Power", "Error", "Faults per shot", "In cores"];
    return [h("h2", { text: "All numbers" }), h("div", { class: "card" },
      table("Kinds of noise", ["Noise", ...head, "LER without it", "if halved", "if doubled"], DATA.budget.map((b) => [b.name, ...part(b), ...["removed", "halved", "doubled"].map((k) => `${number(b.if[k].ler, 3)} (${between(changed(DATA.ler, b.if[k]))})`)])),
      table("Lines", ["Line", ...head], [...DATA.lines].sort((a, b) => b.power - a.power).map((x) => [x.name, ...part(x)])), table("Qubits", ["Qubit", ...head], [...DATA.qubits].sort((a, b) => b.power - a.power).map((x) => [x.name, ...part(x)])),
      DATA.decisions.length ? table("Decisions", ["Line", "Asked in a shot", "in a failing one", "Yes in a shot", "in a failing one", "Shots with a yes", "failing ones", "LER then"], DATA.decisions.map((d) => [d.name, ...[...d.asked, ...d.yes].map((x) => number(x, 3)), usual(d.some[0], d.ler), percent(d.some[1]), often(d.ler)])) : null,
      table("Kinds of cores", ["Faults", "Share", "Size", "Different sets"], DATA.patterns.map((p) => [mix(p.kinds), percent(p.share), p.size, p.distinct])))];
  }

  const draw = parts(root, { header, budget: () => budgetView(DATA, state), program, paths, how, tables });
  draw();
  return draw;
};
