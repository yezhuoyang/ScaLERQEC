/* The page of a diagnosis */
VIEWS.diagnosis = (DATA, root) => {
  const { SHOWN, KIND, SMALL, nearest, byId, isCheck, called, shape, qubitMap, roleKey } = lattice(DATA);
  const RAMPS = () => [0.001, 0.25, 0.5, 0.75, 1].map(shade);
  const rampKey = (top, text) => h("span", {}, "0", h("i", { class: "ramp", "data-stops": RAMPS().join(" "), style: `background:linear-gradient(90deg,${RAMPS().join(",")})` }), text(top));

  /* The parts of the page */
  const R = DATA.reweight, state = { factors: R.kinds.map(() => 1), all: 1, measure: "influence", round: null, block: null, pattern: 0, example: 0, every: false };

  const header = () => [heading("Why it fails", "diagnosis.json", draw, [DATA.experiment.noise, DATA.experiment.decoder, DATA.experiment.qubits ? plural(DATA.experiment.qubits, "qubit") : null, DATA.experiment.qubits ? plural(DATA.experiment.rounds, "round") : null].filter(Boolean).join("  ·  ")), answer(DATA)];

  const cellOf = new Map(DATA.cells.map(([q, t, x]) => [`${q},${t}`, x]));
  const checksOf = new Map(SHOWN.map((q) => [q.id, []]));
  const homeOf = (d) => { const some = d.qubits.map((i) => byId.get(i)).filter(Boolean), checks = some.filter(isCheck); return checks.length ? checks : some; };
  for (const d of DATA.detectors) { const home = homeOf(d); if (home.length && isCheck(home[0])) checksOf.get(home[0].id).push(d); }
  const hasChecks = SHOWN.some(isCheck), COUPLERS = DATA.couplers.filter((c) => c.power > 0 && c.qubits.every((q) => byId.has(q))).sort((a, b) => b.share - a.share);

  const block = () => (state.block === null ? null : DATA.blocks[state.block]), whole = () => state.measure === "couplers" || state.measure === "influence";
  const again = (change) => { Object.assign(state, change); draw("where"); draw("parts"); };

  function where() {
    const inRound = (d) => state.round === null || d.round === state.round;
    const mean = (q, what) => { const some = (checksOf.get(q.id) || []).filter(inRound); return some.length ? sum(some.map((d) => d[what])) / some.length : null; };
    const MEASURES = {
      influence: ["Influence", (q) => q.share, `How much the logical error rate depends on the noise of each ${KIND.toLowerCase()}.`],
      cores: ["Decisive faults", (q) => (state.round === null ? q.in_cores : cellOf.get(`${q.id},${state.round}`) || 0), "Where the faults are without which there would have been no failure."],
      ...(hasChecks ? { alarms: ["Detectors", (q) => mean(q, "rate"), "How often the detectors of each check fire."] } : {}),
      ...(COUPLERS.length ? { couplers: ["Pairs", () => null, "How much the logical error rate depends on the noise that hits both qubits of a pair, such as that of a two-qubit gate."] } : {}),
    };
    const [title, value, says] = MEASURES[state.measure], pairs = state.measure === "couplers", unsure = whole() && (pairs ? COUPLERS : SHOWN).some((x) => x.power < 2 * x.error);
    const pale = (q) => state.measure === "influence" && q.power < 2 * q.error;
    const [svg, top] = qubitMap({ values: value, block: block(), pale, lit: pairs ? COUPLERS : null, tall: 500, tipOf: (q) => q.qubits ? [`${percent(q.share)} of the error budget`, `noise on ${q.qubits.join(" and ")} together`, `power ${number(q.power, 2)} ± ${number(q.error, 1)}`, `${number(q.rate, 2)} faults per shot`] : [`${q.role === "observable" ? "Observable" : KIND} ${called(q)}${pairs ? "" : value(q) === null ? ": no detector" : `: ${percent(value(q))}`}`, KIND === "Detector" ? null : q.role, `influence ${percent(q.share)} (power ${number(q.power, 2)} ± ${number(q.error, 1)})`, `decisive faults ${percent(q.in_cores)}`, mean(q, "rate") === null ? null : `its detectors fire in ${percent(mean(q, "rate"))} of all shots, and in ${percent(mean(q, "in_failures"))} of the failing ones`, `${number(q.rate, 2)} faults per shot`] });
    const only = [state.round !== null ? `round ${DATA.rounds[state.round].name}` : null, block() ? block().name : null].filter(Boolean).join(", ");
    return h("div", { class: "card" }, h("div", { class: "bar" }, named("Where", `${title}: ${says}`),
      h("div", { class: "switch", role: "group", "aria-label": "What the colours show" }, Object.entries(MEASURES).map(([name, [text, , help]]) => h("button", { "aria-pressed": String(state.measure === name), text, onclick: () => again({ measure: name, round: name === "influence" || name === "couplers" ? null : state.round }), ...hover(() => [text, help]) }))),
      only ? h("button", { class: "plain", text: `Only ${only}  ×`, onclick: () => again({ round: null, block: null }) }) : null), svg, h("div", { class: "key" }, roleKey(), rampKey(top, percent), unsure ? h("span", { text: "pale: less than twice its error" }) : null));
  }

  /* The parts that can be seen on the map alone */
  const partsOf = () => [
    DATA.blocks.length ? h("div", { class: "card" }, h("h2", { text: "By block" }), h("div", { style: "max-height:300px;overflow:auto" }, bars(DATA.blocks.map((b) => ({ ...b, value: b.share })), { pick: (i) => again({ block: state.block === i ? null : i }), picked: state.block, tipOf: (b) => [`${percent(b.share)} of the error budget`, b.name, `power ${number(b.power, 3)} ± ${number(b.error, 1)}`, plural(b.qubits.length, "qubit"), "select to see it alone"] }))) : null,
    DATA.rounds.length > 1 ? h("div", { class: "card" }, h("h2", { text: "By round" }), columns(DATA.rounds.map((r) => ({ ...r, value: r.share })), { height: 110, label: "Error budget by round", picked: state.round, pick: (i) => again({ round: state.round === i ? null : i, measure: whole() ? "cores" : state.measure }), tipOf: (r) => [`${percent(r.share)} of the error budget`, `round ${r.name}`, `power ${number(r.power, 3)} ± ${number(r.error, 1)}`, "select to see it on the map"] })) : null];

  function how() {
    const FEW = 5, count = (faults) => faults.reduce((all, f) => ({ ...all, [f.kind]: (all[f.kind] || 0) + 1 }), {});
    const least = DATA.smallest && { kinds: count(DATA.smallest.faults), observables: DATA.smallest.observables, examples: [{ ...DATA.smallest, detectors: [] }] };
    const unseen = state.pattern === "smallest", p = unseen ? least : DATA.patterns[state.pattern], x = p.examples[state.example], next = (change) => { Object.assign(state, change); draw("how"); }, many = DATA.experiment.observables > 1;
    const fired = x.detectors.map((i) => DATA.detectors[i]), hit = new Set(x.faults.flatMap((f) => f.qubits.filter((_, k) => f.pauli[k] !== "I")));
    const wide = SHOWN.length > 400 && DATA.blocks.length ? DATA.blocks.filter((b) => b.qubits.some((q) => hit.has(q))) : [];
    const one = wide.length === 1 ? wide[0] : null;
    const overlay = (svg, r, scale) => {
      const names = new Map(), index = (i) => (r * scale < 10 ? "" : lowered(i + 1)); // which fault of the list it is, if there is space
      for (const d of fired) for (const q of homeOf(d)) svg.append(shape(q, (hit.has(q.id) ? 1.5 : 1.02) * r, { fill: "var(--three)", stroke: "var(--surface)", "stroke-width": 0.12 * r, class: "mark", ...hover(() => [`Detector ${d.id} fires`, `round ${d.round}`, `coordinates ${d.coordinates.join(", ")}`]) }));
      x.faults.forEach((f, i) => { if (f.qubits.length > 1) { const [a, b] = f.qubits.map((q) => byId.get(q)); if (a && b) svg.append(s("line", { x1: a.x, y1: a.y, x2: b.x, y2: b.y, stroke: "var(--two)", "stroke-width": 0.28 * r })); }
        f.qubits.forEach((q, k) => f.pauli[k] === "I" || names.set(q, [...(names.get(q) || []), [f, i, f.pauli ? f.pauli[k] : "!"]])); });
      for (const [q, some] of names) { const at = byId.get(q), size = ([0, 0.95, 0.72, 0.52][some.length] || 0.4) * r; if (!at) continue;
        svg.append(s("circle", { cx: at.x, cy: at.y, r: 1.02 * r, fill: "var(--two)", stroke: "var(--surface)", "stroke-width": 0.12 * r, class: "mark", ...hover(() => [`Qubit ${q}`, ...some.map(([f, i]) => `${i + 1}: ${f.text}`)]) }),
          size * scale < SMALL ? "" : s("text", { x: at.x, y: at.y + 0.33 * r, "text-anchor": "middle", style: `font-size:${size}px;fill:#fff;font-weight:650`, text: some.map(([, i, letter]) => (KIND === "Detector" ? i + 1 : letter + index(i))).join(KIND === "Detector" ? "," : "") })); }
    };
    const [svg] = qubitMap({ values: () => 0, overlay, block: one, tall: 400, tipOf: (q) => [`Qubit ${q.id}`, q.role] }), top = DATA.patterns[0].share;
    const row = (on, share, text, pick, bar) => h("button", { class: "pattern", "aria-pressed": String(on), onclick: pick }, h("span", { class: "share", text: share }), h("span", { text }), bar === null ? null : h("span", { class: "track thin" }, h("i", { style: `width:${100 * bar}%` })));
    const list = DATA.patterns.slice(0, state.every ? undefined : FEW).map((q, i) => row(i === state.pattern, percent(q.share), mix(q.kinds), () => next({ pattern: i, example: 0 }), q.share / top));
    const wrong = many ? `${unseen ? "flips" : "wrong about"} ${x.observables.map((k) => `L${k}`).join(", ")}` : null;
    return h("div", { class: "row how" },
      h("div", { class: "card" }, named("How it fails", "Most faults of a failing shot do not matter. They are taken away as long as the shot still fails. These are the faults that are left, by kind: without any one of them, the decoder would have been right."), h("div", { class: "list" }, list),
        DATA.patterns.length > FEW ? h("button", { class: "plain", style: "margin-top:8px", text: state.every ? "Fewer" : `All ${DATA.patterns.length} kinds`, onclick: () => next({ every: !state.every, pattern: state.every && state.pattern >= FEW ? 0 : state.pattern }) }) : null,
        least ? h("div", { class: "least" }, row(unseen, least.examples[0].faults.length, "faults that no detector notices: the smallest logical error", () => next({ pattern: "smallest", example: 0 }), null)) : null),
      h("div", { class: "card" }, h("div", { class: "bar" }, h("h2", { text: mix(p.kinds) }), p.examples.length > 1 ? choice("Example", Object.fromEntries(p.examples.map((_, i) => [i, `Example ${i + 1}`])), String(state.example), (i) => next({ example: Number(i) })) : null),
        svg, h("div", { class: "key" }, h("span", {}, s("svg", { viewBox: "0 0 14 14" }, s("circle", { cx: 7, cy: 7, r: 6, fill: "var(--two)" })), KIND === "Detector" ? "error" : x.faults.some((f) => !f.pauli) ? "fault, ! is a wrong outcome" : "fault"), unseen ? h("span", { text: "no detector fires" }) : h("span", {}, s("svg", { viewBox: "0 0 14 14" }, s("rect", { x: 1, y: 1, width: 12, height: 12, rx: 2, fill: "var(--three)" })), "detector fires"), wrong ? h("span", { text: wrong }) : null, one ? h("span", { text: `only ${one.name}` }) : null),
        DATA.rounds.length > 1 ? timeline(x, fired) : null,
        h("details", {}, h("summary", { text: plural(x.faults.length, "fault") }), h("ol", { class: "faults" }, x.faults.map((f, i) => h("li", {}, h("span", { class: "badge", text: i + 1 }), h("span", { text: f.text }))))))); }
  function timeline(x, fired) {
    const H = 64, L = 72, n = DATA.rounds.length;
    return h("div", { style: "margin-top:12px" }, fit((W) => {
      const step = (W - L) / n, svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "When the faults happen and the detectors fire" });
      svg.append(s("text", { x: 0, y: 17, text: "faults" }), s("text", { x: 0, y: 39, text: "detectors" }), s("text", { x: 0, y: H - 3, text: "round" }));
      if (step > 6) for (let t = 0; t <= n; t++) svg.append(s("line", { x1: L + t * step, x2: L + t * step, y1: 2, y2: 46, stroke: "var(--grid)" }));
      for (let t = 0; t < n; t += Math.ceil((8 + wide(String(n))) / step)) svg.append(s("text", { x: L + (t + 0.5) * step, y: H - 3, "text-anchor": "middle", text: t }));
      const lane = (items, y, colour, tipOf) => { const at = {}; items.forEach((it) => { (at[it.round] = at[it.round] || []).push(it); }); for (const [t, some] of Object.entries(at)) some.forEach((it, i) => svg.append(s("circle", { cx: L + (Number(t) + (i + 1) / (some.length + 1)) * step, cy: y, r: Math.max(2.5, Math.min(5, step / (some.length + 1) / 2)), fill: `var(${colour})`, stroke: "var(--surface)", "stroke-width": 1, class: "mark", ...hover(() => tipOf(it)) }))); };
      lane(x.faults, 13, "--two", (f) => [f.text]); lane(fired, 35, "--three", (d) => [`Detector ${d.id}`, `round ${d.round}`]);
      return svg;
    }));
  }

  function details() {
    const part = (x) => [percent(x.share), number(x.power, 3), number(x.error, 1), number(x.rate, 3), percent(x.in_cores)], head = ["Share", "Power", "Error", "Faults per shot", "In cores"];
    const e = DATA.experiment, chart = (title, node) => h("div", { class: "card" }, h("h3", { text: title }), node);
    return more(h("div", { class: "columns" }, words(DATA.findings),
      facts([e.event ? ["Event", e.event] : null, ["Noise", e.noise], ["Decoder", e.decoder], e.qubits ? ["Qubits", e.qubits.toLocaleString("en")] : null, e.qubits ? ["Rounds", e.rounds] : null, ["Detectors", e.detectors.toLocaleString("en")], ["Observables", e.observables.toLocaleString("en")], ["Faults per shot", number(e.faults_per_shot, 3)], ["Failing shots", DATA.sample.failures.toLocaleString("en")], ["Growth with the noise", `p^${DATA.power.value.toFixed(1)}`]]),
      strengths(DATA),
      DATA.steps.length > 1 ? chart("Error budget by step of a round", bars(DATA.steps.map((x) => ({ ...x, value: x.share })), { tipOf: (x) => [percent(x.share), x.name, `power ${number(x.power, 3)} ± ${number(x.error, 1)}`, `${number(x.rate, 2)} faults per shot`] })) : null,
      chart("Decisive faults in a failing shot", columns(Object.entries(DATA.sizes).map(([name, value]) => ({ name, value })), { height: 130, label: "Number of decisive faults", tipOf: (r) => [percent(r.value), `of the failures need ${plural(Number(r.name), "fault")}`] })),
      DATA.observables.length > 1 ? chart("Failures by observable", columns(DATA.observables.map((value, k) => ({ name: `L${k}`, value })), { height: 130, label: "Observables", tipOf: (r) => [percent(r.value), `of the failures are wrong about ${r.name}`] })) : null),
      h("div", { class: "card" }, h("h3", { text: "All numbers" }),
      table("Kinds of noise", ["Noise", ...head, "LER without it", "if halved", "if doubled"], DATA.budget.map((b) => [b.name, ...part(b), ...["removed", "halved", "doubled"].map((k) => `${number(b.if[k].ler, 3)} (${between(changed(DATA.ler, b.if[k]))})`)])),
      DATA.blocks.length ? table("Blocks", ["Block", ...head], DATA.blocks.map((b) => [b.name, ...part(b)])) : null,
      table("Rounds", ["Round", ...head], DATA.rounds.map((x) => [x.name, ...part(x)])), table("Steps of a round", ["Step", ...head], DATA.steps.map((x) => [x.name, ...part(x)])),
      COUPLERS.length ? table("Pairs of qubits", ["Pair", ...head], COUPLERS.slice(0, 2000).map((x) => [x.name, ...part(x)])) : null,
      table(KIND === "Qubit" ? "Qubits" : "Influence of the detectors", [KIND, "Role", ...head], [...SHOWN].sort((a, b) => b.power - a.power).map((q) => [called(q), q.role, ...part(q)])),
      table("Detectors", ["Detector", "Coordinates", "Round", "Fires", "Fires in failures"], [...DATA.detectors].sort((a, b) => b.in_failures - a.in_failures).slice(0, 2000).map((d) => [d.id, d.coordinates.join(", "), d.round, percent(d.rate), percent(d.in_failures)])),
      table("Kinds of cores", ["Faults", "Share", "Size", "Different sets"], DATA.patterns.map((p) => [mix(p.kinds), percent(p.share), p.size, p.distinct]))));
  }

  root.classList.add("board");
  const draw = parts(root, { header, budget: () => budgetView(DATA, state), parts: partsOf, where, how, details });
  draw();
  return draw;
};
