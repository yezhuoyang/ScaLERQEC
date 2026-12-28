/* The page of a diagnosis of a program that decides */
VIEWS.program = (DATA, root) => {
  const state = { factors: DATA.reweight.kinds.map(() => 1), all: 1, measure: "share", line: null, pattern: 0, example: 0, every: false };
  const BOTH = [["var(--one)", "all shots that count"], ["var(--two)", "failing shots"]];

  /* The lines of the source. A part such as "f.py:3-7" stands for all lines of an expression */
  const covers = (name) => { const [, file, first, last] = /^(.*:)?(\d+)(?:-(\d+))?$/.exec(name); return Array.from({ length: Number(last || first) - Number(first) + 1 }, (_, i) => `${file || ""}${Number(first) + i}`); };
  const LINES = DATA.source.flatMap((file) => file.lines), textOf = new Map(LINES.map((x) => [x.name, x.text])), saysOf = (name) => (textOf.get(covers(name)[0]) || "").trim();
  const budgetOf = new Map(DATA.lines.flatMap((part) => covers(part.name).map((name, i) => [name, [part, i]]))), askOf = new Map(DATA.decisions.map((d) => [covers(d.name)[0], d]));
  const called = (name) => `${/-\d+$/.test(name) ? "Lines" : "Line"} ${name}`, often = (ler) => (ler === null ? "too few ordinary shots to tell" : number(ler, 2));
  /* A part of all shots. If at most one ordinary shot is there, the true average is hardly more than five */
  const N = DATA.experiment.shots, usual = (x, ler) => (ler === null && x * N < 1.5 ? `< ${percent(5 / N)}` : percent(x));

  const header = () => [heading("Why the program fails", "diagnosis.json", draw, [DATA.experiment.noise, DATA.experiment.decoding].filter(Boolean).join("  ·  ")), answer(DATA, "of the shots count")];

  /* Two bars for everything that has a share in all shots and in the failing ones */
  const pairs = (rows, tipOf) => h("div", {}, h("div", { class: "pairs" }, rows.map((row) => [
    row.pick ? h("button", { class: "left", onclick: row.pick, "aria-pressed": String(row.picked), text: row.name }) : h("span", { text: row.name }),
    h("span", { class: "track two", tabindex: 0, ...hover(() => tipOf(row)) }, row.pair.map((x, i) => h("i", { style: `width:${Math.min(100, 100 * x)}%;background:${BOTH[i][0]}` }))),
    h("span", { class: "num soft" }, row.pair.map((x) => h("div", { text: percent(x) })))])), key(BOTH));

  function program() {
    const MEASURES = { share: ["Error budget", (x) => x.share, "How much the logical error rate depends on the noise of each line."], in_cores: ["Decisive faults", (x) => x.in_cores, "Where the faults are without which there would have been no failure."] };
    const [title, value, says] = MEASURES[state.measure], top = Math.max(1e-12, ...DATA.lines.map(value)), again = (change) => { Object.assign(state, change); draw("program"); draw("asks"); };
    const row = ({ name, text }, at, all) => {
      const [part, i] = budgetOf.get(name) || [], ask = askOf.get(name), x = part ? value(part) / top : 0, open = part || ask, on = state.line === name;
      const gap = at && Number(/\d+$/.exec(name)[0]) > Number(/\d+$/.exec(all[at - 1].name)[0]) + 1; // another function begins
      return h(open ? "button" : "div", { class: gap ? "line gap" : "line", "aria-pressed": open ? String(on) : null, onclick: open ? () => again({ line: on ? null : name }) : null,
        ...(open ? hover(() => [part ? `${percent(value(part))} ${state.measure === "share" ? "of the error budget" : "of the decisive faults"}` : `true in ${percent(ask.some[1])} of the failing shots`, part ? called(part.name) : called(ask.name), part && ask ? `true in ${usual(ask.some[0], ask.ler)} of all shots, and in ${percent(ask.some[1])} of the failing ones` : null, "select to see more"]) : {}) },
        h("span", { class: "at", text: /\d+$/.exec(name)[0] }), h("span", { class: "heat", style: part ? `background:${shade(x)};color:${x > 0.02 ? onShade(x) : "var(--soft)"}` : null, text: part && i === 0 ? percent(value(part)) : "" }), h("span", { class: "says", text: text || " " }),
        ask ? h("span", { class: "ask", text: `true in ${usual(ask.some[0], ask.ler)} → ${percent(ask.some[1])}` }) : null);
    };
    const listing = DATA.source.map((file, i) => h("div", { class: "card" }, h("div", { class: "bar" }, i ? h("h2", { text: file.file.split(/[\\/]/).pop() }) : named("Where", `${title}: ${says}${DATA.decisions.length ? " On the right: in how many of all shots a question is answered with yes, and in how many of the failing ones." : ""}`), i ? null : choice("What the colours show", Object.fromEntries(Object.entries(MEASURES).map(([name, [text]]) => [name, text])), state.measure, (name) => again({ measure: name }))),
      h("div", { class: "code" }, file.lines.map(row))));
    return h("div", { class: "stack" }, listing.length ? listing : h("div", { class: "card soft", text: "The source of the program cannot be read." }));
  }
  /* The line that is selected, else the questions */
  function asks() {
    const again = (change) => { Object.assign(state, change); draw("program"); draw("asks"); };
    if (state.line !== null) return details(again);
    return DATA.decisions.length ? h("div", { class: "card" }, named("Answers with yes", "In how many shots each question is answered with yes, among all shots and among the failing ones."), pairs(DATA.decisions.map((d) => ({ name: d.name, d, pair: d.some, picked: false, pick: () => again({ line: covers(d.name)[0] }) })), ({ d }) => [`LER then: ${often(d.ler)}`, d.text || called(d.name), `asked ${number(d.asked[0], 3)} times in a shot, ${number(d.asked[1], 3)} times in a failing one`])) : null;
  }
  function details(again) {
    const [part] = budgetOf.get(state.line) || [], d = askOf.get(state.line), fact = (name, value) => h("tr", {}, h("td", { text: name }), h("td", { text: value }));
    const close = h("button", { class: "plain", text: "Close", onclick: () => again({ line: null }) });
    return [
      part ? h("div", { class: "card" }, h("div", { class: "bar" }, h("h3", { style: "margin:0;flex:1", text: `${called(part.name)}: its noise` }), d ? null : close), h("table", {}, h("tbody", {}, fact("Share of the error budget", percent(part.share)), fact("Power", `${number(part.power, 3)} ± ${number(part.error, 1)}`), fact("Faults per shot", number(part.rate, 3)), fact("Share of the decisive faults", percent(part.in_cores))))) : null,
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
    return h("div", { class: "card" }, named("Which way failing shots take", `The answers on the most frequent paths, each with its line. These are ${percent(sum(DATA.ways.map((w) => w.share[1])))} of the failing shots.`), h("div", { class: "wide" }, h("table", {}, h("thead", {}, h("tr", {}, ["Answers", "Failing shots", "All shots", "LER on this path"].map((text) => h("th", { text })))), h("tbody", {}, DATA.ways.map((w) => h("tr", {}, h("td", {}, h("div", { class: "chips" }, w.answers.length ? chips(w.answers) : "no question")), h("td", { text: percent(w.share[1]) }), h("td", { text: usual(w.share[0], w.ler) }), h("td", { text: w.ler === null ? "–" : number(w.ler, 2) })))))));
  }

  function how() {
    const p = DATA.patterns[state.pattern], x = p.examples[state.example], again = (change) => { Object.assign(state, change); draw("how"); };
    const FEW = 5, top = DATA.patterns[0].share;
    const list = DATA.patterns.slice(0, state.every ? undefined : FEW).map((q, i) => h("button", { class: "pattern", "aria-pressed": String(i === state.pattern), onclick: () => again({ pattern: i, example: 0 }) }, h("span", { class: "share", text: percent(q.share) }), h("span", { text: mix(q.kinds) || "no fault at all" }), h("span", { class: "track thin" }, h("i", { style: `width:${(100 * q.share) / top}%` }))));
    const lineOf = (f) => (/\(lines? ([^,)]*)/.exec(f.text) || [])[1];
    return h("div", { class: "row how" },
      h("div", { class: "card" }, named("How it fails", "Most faults of a failing shot do not matter. They are taken away as long as the shot still fails. These are the faults that are left, by kind: without any one of them, the shot would have been right."), h("div", { class: "list" }, list),
        DATA.patterns.length > FEW ? h("button", { class: "plain", style: "margin-top:8px", text: state.every ? "Fewer" : `All ${DATA.patterns.length} kinds`, onclick: () => again({ every: !state.every, pattern: state.every && state.pattern >= FEW ? 0 : state.pattern }) }) : null),
      h("div", { class: "card" }, h("div", { class: "bar" }, h("h2", { text: mix(p.kinds) || "No fault at all" }), p.examples.length > 1 ? choice("Example", Object.fromEntries(p.examples.map((_, i) => [i, `Example ${i + 1}`])), String(state.example), (i) => again({ example: Number(i) })) : null),
        h("ol", { class: "faults" }, x.faults.map((f, i) => h("li", {}, h("span", { class: "badge", text: i + 1 }), h("span", {}, f.text, lineOf(f) && saysOf(lineOf(f)) ? h("div", { class: "quote", text: saysOf(lineOf(f)) }) : null)))),
        x.faults.length ? null : h("p", { class: "soft", text: "The shot fails by the chance of its results alone." })));
  }

  function rest() {
    const part = (x) => [percent(x.share), number(x.power, 3), number(x.error, 1), number(x.rate, 3), percent(x.in_cores)], head = ["Share", "Power", "Error", "Faults per shot", "In cores"];
    const e = DATA.experiment, bad = Object.entries(DATA.mistakes), chart = (title, node) => h("div", { class: "card" }, h("h3", { text: title }), node);
    return more(h("div", { class: "columns" }, words(DATA.findings),
      facts([e.event ? ["Event", e.event] : null, ["Noise", e.noise], ["Decoding", e.decoding], ["Faults per shot", number(e.faults_per_shot, 3)], ["Failing shots", DATA.sample.failures.toLocaleString("en")], ["Paths of the failing shots", e.paths[1].toLocaleString("en")], ["Paths of ordinary shots", e.paths[0].toLocaleString("en")], ["Growth with the noise", `p^${DATA.power.value.toFixed(1)}`]]),
      strengths(DATA),
      chart("How failing shots end", bars(Object.entries(DATA.ends).map(([name, value]) => ({ name, value })), { tipOf: (r) => [percent(r.value), r.name] })),
      bad.length ? chart("Failing shots in which the decoder was wrong", bars(bad.map(([name, value]) => ({ name: /\d/.test(name) ? called(name) : name, value, says: /\d/.test(name) ? saysOf(name) : "so the failure comes from elsewhere" })), { tipOf: (r) => [percent(r.value), r.name, r.says] })) : null,
      chart("Error budget by qubit", columns(DATA.qubits.map((q) => ({ ...q, value: q.share })), { label: "Error budget by qubit", tipOf: (q) => [percent(q.share), `qubit ${q.name}`, `power ${number(q.power, 3)} ± ${number(q.error, 1)}`, `${number(q.rate, 2)} faults per shot`] })),
      chart("Decisive faults in a failing shot", columns(Object.entries(DATA.sizes).map(([name, value]) => ({ name, value })), { height: 130, label: "Number of decisive faults", tipOf: (r) => [percent(r.value), `of the failures need ${plural(Number(r.name), "fault")}`] }))),
      h("div", { class: "card" }, h("h3", { text: "All numbers" }),
      table("Kinds of noise", ["Noise", ...head, "LER without it", "if halved", "if doubled"], DATA.budget.map((b) => [b.name, ...part(b), ...["removed", "halved", "doubled"].map((k) => `${number(b.if[k].ler, 3)} (${between(changed(DATA.ler, b.if[k]))})`)])),
      table("Lines", ["Line", ...head], [...DATA.lines].sort((a, b) => b.power - a.power).map((x) => [x.name, ...part(x)])), table("Qubits", ["Qubit", ...head], [...DATA.qubits].sort((a, b) => b.power - a.power).map((x) => [x.name, ...part(x)])),
      DATA.decisions.length ? table("Decisions", ["Line", "Asked in a shot", "in a failing one", "Yes in a shot", "in a failing one", "Shots with a yes", "failing ones", "LER then"], DATA.decisions.map((d) => [d.name, ...[...d.asked, ...d.yes].map((x) => number(x, 3)), usual(d.some[0], d.ler), percent(d.some[1]), often(d.ler)])) : null,
      table("Kinds of cores", ["Faults", "Share", "Size", "Different sets"], DATA.patterns.map((p) => [mix(p.kinds), percent(p.share), p.size, p.distinct]))));
  }

  root.classList.add("board");
  const draw = parts(root, { header, budget: () => budgetView(DATA, state), asks, program, paths, how, rest });
  draw();
  return draw;
};
