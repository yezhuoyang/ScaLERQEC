/* The page of a diagnosis */
VIEWS.diagnosis = (DATA, root) => {
  /* The qubits where they are */
  const SHOWN = DATA.qubits, byId = new Map(SHOWN.map((q) => [q.id, q]));
  const nearest = (() => {
    const pts = SHOWN.slice(0, 1500); let best = Infinity;
    for (let i = 0; i < pts.length; i++) for (let j = 0; j < i; j++) { const d = Math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y); if (d > 1e-6 && d < best) best = d; }
    return isFinite(best) ? best : 1;
  })();
  const links = DATA.links.filter(([a, b]) => byId.has(a) && byId.has(b)).map(([a, b]) => [byId.get(a), byId.get(b)]), near = links.filter(([a, b]) => Math.hypot(a.x - b.x, a.y - b.y) < 2.2 * nearest);
  const isCheck = (q) => /check/.test(q.role);
  function shape(q, r, attributes) {
    if (q.role === "X check") return s("rect", { x: q.x - r * 0.88, y: q.y - r * 0.88, width: 1.76 * r, height: 1.76 * r, rx: r * 0.22, ...attributes });
    if (q.role === "Z check") return s("rect", { x: q.x - r * 0.8, y: q.y - r * 0.8, width: 1.6 * r, height: 1.6 * r, rx: r * 0.2, transform: `rotate(45 ${q.x} ${q.y})`, ...attributes });
    if (q.role === "check") return s("rect", { x: q.x - r * 0.88, y: q.y - r * 0.88, width: 1.76 * r, height: 1.76 * r, rx: r * 0.5, ...attributes });
    return s("circle", { cx: q.x, cy: q.y, r, ...attributes });
  }
  function qubitMap({ values, tipOf, block, overlay, tall, pale = () => false }) {
    const mine = block ? SHOWN.filter((q) => block.qubits.includes(q.id)) : SHOWN, r = 0.4 * nearest, pad = 1.1 * nearest;
    const xs = mine.map((q) => q.x), ys = mine.map((q) => q.y), names = !block && DATA.blocks.length > 0;
    const x0 = Math.min(...xs) - pad, y0 = Math.min(...ys) - pad - (names ? 1.2 * nearest : 0), w = Math.max(Math.max(...xs) + pad - x0, 4 * nearest), t = Math.max(Math.max(...ys) + pad - y0, 3 * nearest);
    const svg = s("svg", { class: "map", viewBox: `${x0} ${y0} ${w} ${t}`, style: `max-height:${tall || 560}px`, role: "img", "aria-label": "Map of the qubits. All its numbers are in the table at the end of the page." });
    const inside = new Set(mine);
    svg.append(s("path", { d: near.filter(([a, b]) => inside.has(a) && inside.has(b)).map(([a, b]) => `M${a.x} ${a.y}L${b.x} ${b.y}`).join(""), stroke: "var(--grid)", "stroke-width": 0.09 * nearest, fill: "none" }));
    if (names) for (const part of DATA.blocks) {
      const q = part.qubits.map((i) => byId.get(i)).filter(Boolean); if (!q.length) continue;
      svg.append(s("text", { x: Math.min(...q.map((p) => p.x)) - r, y: Math.min(...q.map((p) => p.y)) - 1.4 * r, style: `font-size:${Math.max(1.15 * nearest, w / 80)}px`, text: part.name.replace(/ of .*/, "") }));
    }
    const top = Math.max(1e-12, ...mine.map((q) => values(q) || 0)), small = mine.length <= 130;
    for (const q of mine) {
      const v = values(q), x = v === null ? 0 : v / top;
      svg.append(shape(q, isCheck(q) ? 0.92 * r : r, { fill: v === null ? "var(--empty)" : shade(x), stroke: v === null || !(x > 0.02) ? "var(--axis)" : "none", "stroke-width": 0.03 * nearest, "fill-opacity": pale(q) ? 0.3 : null, class: "mark", ...hover(() => tipOf(q)) }));
      if (small && !overlay) svg.append(s("text", { x: q.x, y: q.y + 0.13 * nearest, "text-anchor": "middle", style: `font-size:${0.36 * nearest}px;fill:${v === null || !(x > 0.02) || pale(q) ? "var(--soft)" : onShade(x)}`, text: q.id }));
    }
    if (overlay) overlay(svg, r);
    return [svg, top];
  }
  const roleKey = () => [...new Set(SHOWN.map((q) => q.role))].map((role) => h("span", {}, s("svg", { viewBox: "-1.2 -1.2 2.4 2.4" }, shape({ x: 0, y: 0, role }, 1, { fill: "var(--soft)" })), role));
  const rampKey = (top, text) => h("span", {}, "0", h("i", { class: "ramp", style: `background:linear-gradient(90deg,${[0.001, 0.25, 0.5, 0.75, 1].map(shade).join(",")})` }), text(top));

  /* The parts of the page */
  const R = DATA.reweight, state = { factors: R.kinds.map(() => 1), all: 1, measure: "influence", round: null, block: null, pattern: 0, example: 0 };

  function header() {
    const e = DATA.experiment, l = DATA.ler, sizes = Object.entries(DATA.sizes), typical = sizes.reduce((a, b) => (b[1] > a[1] ? b : a)), least = sizes[0];
    return [
      heading("Why it fails", "diagnosis.json", draw),
      h("div", { class: "hero" }, h("div", {}, h("div", { class: "soft", text: l.kept === null ? "Logical error rate per shot" : "Logical error rate per kept shot" }), h("div", { class: "big", text: number(l.value) }), h("div", { class: "soft", text: `95 % interval ${number(l.low, 2)} to ${number(l.high, 2)}` })),
        h("div", { class: "tiles" },
          tile("Growth with the noise", ["like p", h("sup", { text: DATA.power.value.toFixed(1) })], `power ${DATA.power.value.toFixed(2)} ± ${number(DATA.power.error, 1)}`),
          tile("Faults behind a failure", typical[0], `in ${percent(typical[1])}` + (least[0] !== typical[0] ? `; at least ${least[0]} (${percent(least[1])})` : "")),
          l.kept === null ? null : tile("Shots that are kept", percent(l.kept), "after the post-selection"),
          tile("Faults in any shot", number(e.faults_per_shot, 3), "on average"))),
      h("p", { class: "facts", text: [e.noise, `decoder ${e.decoder}`, plural(e.qubits, "qubit"), plural(e.rounds, "round"), plural(e.detectors, "detector"), plural(e.observables, "observable"), `${plural(DATA.sample.failures, "failing shot")} examined`].join("  ·  ") }),
      h("ul", { class: "card findings" }, [...DATA.findings, ...l.warnings].map(capital).map((text) => h("li", { text }))),
    ];
  }

  function budget() {
    const top = Math.max(...DATA.budget.map((b) => b.share)), readouts = [], sliders = [];
    const live = h("div");
    const apply = () => {
      const f = state.factors.map((x) => x * state.all), now = reweigh(DATA, f), same = f.every((x) => x === 1), rough = now.error > 0.3 || !isFinite(now.error);
      live.replaceChildren(...[
        h("h3", { text: same ? "As it is" : "With these changes" }), h("div", { class: "live", text: number(DATA.ler.value * (same ? 1 : now.factor)) }),
        h("div", { class: "soft", text: same ? "Move the sliders to see what would help." : `${now.factor < 1 && now.factor > 0 ? `${number(1 / now.factor, 3)} times lower` : `${number(now.factor, 3)} times as high`}, ± ${percent(now.error)}` + (now.kept === null ? "" : `; keeps ${percent(now.kept)} of the shots`) }),
        rough ? h("div", { class: "warn", text: "▲ Too large a change for this sample. Run the changed noise itself." }) : null, h("div", { style: "height:12px" }), curves(state.factors, same)].filter(Boolean));
      readouts.forEach((show) => show());
    };
    const slider = (name, get, set) => {
      const text = h("span", { class: "num" }), input = h("input", { type: "range", min: 0, max: 2, step: 0.05, "aria-label": `Strength of ${name}`, oninput: () => { set(Number(input.value)); apply(); } });
      readouts.push(() => { input.value = get(); text.textContent = `× ${get().toFixed(2)}`; });
      return [input, text];
    };
    const rows = DATA.budget.map((b) => { const k = R.kinds.indexOf(b.name); return [
      h("span", { text: b.name }), h("span", { class: "track", tabindex: 0, ...hover(() => [`${percent(b.share)} of the error budget`, `power ${b.power.toFixed(3)} ± ${number(b.error, 1)}`, `halved: LER × ${number(b.if.halved.factor, 3)}`, `doubled: LER × ${number(b.if.doubled.factor, 3)}`, `without it: LER × ${number(b.if.removed.factor, 2)}`]) }, h("i", { style: `width:${Math.max(0, 100 * b.share / top)}%` })),
      h("span", { class: "num", text: percent(b.share) }), h("span", { class: "num soft rate", text: number(b.rate, 3) }), slider(b.name, () => state.factors[k], (x) => { state.factors[k] = x; })]; });
    const node = [h("h2", { text: "Error budget" }), h("p", { class: "lead", text: "Which noise the logical error rate depends on. The shares are exact derivatives, estimated from the failing shots. The sliders reweight the same shots, so the answer comes at once; the decoder stays the same." }),
      h("div", { class: "row budget" }, h("div", { class: "card" }, h("div", { class: "kinds" },
        ["Noise", "Share of the budget", "", "Faults per shot", "Strength", ""].map((text, i) => h("span", { class: "head" + (i === 3 ? " num rate" : ""), text })), rows,
        h("span", { class: "all" }), h("span", { text: "All noise" }), h("span"), h("span"), h("span", { class: "num soft rate", text: number(DATA.experiment.faults_per_shot, 3) }), slider("all noise", () => state.all, (x) => { state.all = x; })),
        h("div", { style: "margin-top:12px" }, h("button", { class: "plain", text: "Back to the start", onclick: () => { state.factors.fill(1); state.all = 1; apply(); } }))),
        h("div", { class: "card" }, live))];
    apply();
    return node;
  }

  /* The logical error rate against the strength of all noise, as far as the sample can tell */
  function curves(factors, same) {
    const xs = Array.from({ length: 25 }, (_, i) => 0.25 * 8 ** (i / 24));
    const line = (f) => xs.map((x) => ({ x, ...reweigh(DATA, f.map((a) => a * x)) })).filter((p) => p.error < 0.3 && p.factor > 0).map((p) => ({ x: p.x, y: p.factor * DATA.ler.value }));
    const series = [{ name: "as it is", colour: SERIES[0], curve: line(factors.map(() => 1)) }, same ? null : { name: "changed", colour: SERIES[1], curve: line(factors) }].filter((one) => one && one.curve.length > 1);
    return series.length ? lines(series, { width: 340, height: 210, ends: false, xlog: true, xs: [0.25, 2], xname: "strength of all noise", xtext: (x) => `× ${number(x, 2)}`, marks: [{ x: 1, text: "" }], label: "Logical error rate against the strength of all noise" }) : null;
  }

  const cellOf = new Map(DATA.cells.map(([q, t, x]) => [`${q},${t}`, x]));
  const checksOf = new Map(SHOWN.map((q) => [q.id, []]));
  const homeOf = (d) => { const some = d.qubits.map((i) => byId.get(i)).filter(Boolean), checks = some.filter(isCheck); return checks.length ? checks : some; };
  for (const d of DATA.detectors) { const home = homeOf(d); if (home.length && isCheck(home[0])) checksOf.get(home[0].id).push(d); }
  const hasChecks = SHOWN.some(isCheck);

  function where() {
    const block = state.block === null ? null : DATA.blocks[state.block], inRound = (d) => state.round === null || d.round === state.round;
    const mean = (q, what) => { const some = (checksOf.get(q.id) || []).filter(inRound); return some.length ? sum(some.map((d) => d[what])) / some.length : null; };
    const MEASURES = {
      influence: ["Influence", (q) => q.share, percent, "Share of the error budget: how much the logical error rate depends on the noise of this qubit. A fault on two qubits counts half for each."],
      cores: ["In cores", (q) => (state.round === null ? q.in_cores : cellOf.get(`${q.id},${state.round}`) || 0), percent, "Share of the faults without which there would have been no failure."],
      ...(hasChecks ? { alarms: ["Detectors", (q) => mean(q, "rate"), percent, "How often the detectors of a check fire in any shot."], failing: ["Detectors in failures", (q) => mean(q, "in_failures"), percent, "How often they fire in the shots that fail."] } : {}),
    };
    const [, value, text, says] = MEASURES[state.measure];
    const pale = (q) => state.measure === "influence" && q.power < 2 * q.error, unsure = SHOWN.some(pale);
    const [svg, top] = qubitMap({ values: value, block, pale, tipOf: (q) => [`${DATA.qubits[0].role === "detector" ? "Detector" : "Qubit"} ${q.id}: ${value(q) === null ? "no detector" : text(value(q))}`, q.role, `influence ${percent(q.share)} (power ${number(q.power, 2)} ± ${number(q.error, 1)})`, `in cores ${percent(q.in_cores)}`, `${number(q.rate, 2)} faults per shot`] });
    const again = (change) => { Object.assign(state, change); draw("where"); };
    return [h("h2", { text: "Where it happens" }), h("p", { class: "lead", text: says + (state.round !== null ? ` Only round ${DATA.rounds[state.round].name}.` : "") }),
      h("div", { class: "row where" },
        h("div", { class: "card" }, h("div", { class: "bar" }, h("div", { class: "switch", role: "group", "aria-label": "What the colours show" }, Object.entries(MEASURES).map(([name, [title]]) => h("button", { "aria-pressed": String(state.measure === name), text: title, onclick: () => again({ measure: name, round: name === "influence" ? null : state.round }) }))),
          state.round !== null || block ? h("button", { class: "plain", text: "Show everything", onclick: () => again({ round: null, block: null }) }) : null), svg, h("div", { class: "key" }, roleKey(), rampKey(top, text), state.measure === "influence" && unsure ? h("span", { text: "pale: less than twice its error" }) : null)),
        h("div", { class: "stack" },
          DATA.blocks.length ? h("div", { class: "card" }, h("h3", { text: "By block" }), h("div", { style: "max-height:300px;overflow:auto" }, bars(DATA.blocks.map((b) => ({ ...b, value: b.share })), { pick: (i) => again({ block: state.block === i ? null : i }), picked: state.block, tipOf: (b) => [`${percent(b.share)} of the error budget`, b.name, `power ${number(b.power, 3)} ± ${number(b.error, 1)}`, plural(b.qubits.length, "qubit")] }))) : null,
          DATA.rounds.length > 1 ? h("div", { class: "card" }, h("h3", { text: "By round" }), columns(DATA.rounds.map((r) => ({ ...r, value: r.share })), { label: "Error budget by round", every: Math.ceil(DATA.rounds.length / 14), picked: state.round, pick: (i) => again({ round: state.round === i ? null : i, measure: state.measure === "influence" ? "cores" : state.measure }), tipOf: (r) => [percent(r.share), `round ${r.name}`, `power ${number(r.power, 3)} ± ${number(r.error, 1)}`, "select to see it on the map"] })) : null,
          DATA.steps.length > 1 ? h("div", { class: "card" }, h("h3", { text: "By step of a round" }), bars(DATA.steps.map((x) => ({ ...x, value: x.share })), { tipOf: (x) => [percent(x.share), x.name, `power ${number(x.power, 3)} ± ${number(x.error, 1)}`, `${number(x.rate, 2)} faults per shot`] })) : null))];
  }

  function how() {
    const count = (faults) => faults.reduce((all, f) => ({ ...all, [f.kind]: (all[f.kind] || 0) + 1 }), {});
    const least = DATA.smallest && { kinds: count(DATA.smallest.faults), observables: DATA.smallest.observables, examples: [{ faults: DATA.smallest.faults, detectors: [] }] };
    const unseen = state.pattern === "smallest", p = unseen ? least : DATA.patterns[state.pattern], x = p.examples[state.example], again = (change) => { Object.assign(state, change); draw("how"); }, many = DATA.experiment.observables > 1;
    const fired = x.detectors.map((i) => DATA.detectors[i]), hit = new Set(x.faults.flatMap((f) => f.qubits.filter((_, k) => f.pauli[k] !== "I")));
    const wide = SHOWN.length > 400 && DATA.blocks.length ? DATA.blocks.filter((b) => b.qubits.some((q) => hit.has(q))) : [];
    const block = wide.length === 1 ? wide[0] : null;
    const overlay = (svg, r) => {
      const names = new Map();
      for (const d of fired) for (const q of homeOf(d)) svg.append(shape(q, (hit.has(q.id) ? 1.5 : 1.02) * r, { fill: "var(--three)", stroke: "var(--surface)", "stroke-width": 0.12 * r, class: "mark", ...hover(() => [`Detector ${d.id} fires`, `round ${d.round}`, `coordinates ${d.coordinates.join(", ")}`]) }));
      x.faults.forEach((f, i) => { if (f.qubits.length > 1) { const [a, b] = f.qubits.map((q) => byId.get(q)); if (a && b) svg.append(s("line", { x1: a.x, y1: a.y, x2: b.x, y2: b.y, stroke: "var(--two)", "stroke-width": 0.28 * r })); }
        f.qubits.forEach((q, k) => f.pauli[k] === "I" || names.set(q, [...(names.get(q) || []), [f, i, f.pauli ? f.pauli[k] : "!"]])); });
      for (const [q, some] of names) { const at = byId.get(q); if (!at) continue;
        svg.append(s("circle", { cx: at.x, cy: at.y, r: 1.02 * r, fill: "var(--two)", stroke: "var(--surface)", "stroke-width": 0.12 * r, class: "mark", ...hover(() => [`Qubit ${q}`, ...some.map(([f, i]) => `${i + 1}: ${f.text}`)]) }),
          s("text", { x: at.x, y: at.y + 0.33 * r, "text-anchor": "middle", style: `font-size:${(some.length > 1 ? 0.75 : 1) * r}px;fill:#fff;font-weight:650`, text: some.map(([, , letter]) => letter).join("") })); }
    };
    const [svg] = qubitMap({ values: () => 0, overlay, block, tall: 430, tipOf: (q) => [`Qubit ${q.id}`, q.role] });
    const list = DATA.patterns.map((q, i) => h("button", { class: "pattern", "aria-pressed": String(i === state.pattern), onclick: () => again({ pattern: i, example: 0 }) }, h("span", { class: "share", text: percent(q.share) }), h("span", { text: mix(q.kinds) }),
      h("span", { class: "soft", style: "font-size:12.5px", text: `${plural(q.size, "fault")}, ${plural(q.distinct, "different set")}` + (many ? `; wrong about ${q.observables.slice(0, 6).map((k) => `L${k}`).join(" ")}${q.observables.length > 6 ? " …" : ""}` : "") })));
    return [h("h2", { text: "How it fails" }), h("p", { class: "lead", text: "From every failing shot, faults were taken away as long as it still failed. What is left is a core: without any one of its faults, the decoder would have been right. Select a kind of core to see examples." }),
      h("div", { class: "row how" }, h("div", { class: "stack" }, h("div", { class: "card" }, h("h3", { text: "Kinds of cores, by their share of the failures" }), h("div", { class: "list" }, list)),
        h("div", { class: "card" }, h("h3", { text: "Faults in a core" }), columns(Object.entries(DATA.sizes).map(([name, value]) => ({ name, value })), { height: 110, label: "Number of faults in a core", tipOf: (r) => [percent(r.value), `of the failures need ${plural(Number(r.name), "fault")}`] })),
        least ? h("div", { class: "card" }, h("h3", { text: "The smallest logical error" }), h("button", { class: "pattern", "aria-pressed": String(unseen), onclick: () => again({ pattern: "smallest", example: 0 }) }, h("span", { class: "share", text: least.examples[0].faults.length }), h("span", { text: mix(least.kinds) }), h("span", { class: "soft", style: "font-size:12.5px", text: "no detector notices these faults" }))) : null),
        h("div", { class: "card" }, h("div", { class: "bar" }, h("h3", { style: "margin:0;flex:1", text: mix(p.kinds) }), p.examples.length > 1 ? h("div", { class: "switch", role: "group", "aria-label": "Example" }, p.examples.map((_, i) => h("button", { "aria-pressed": String(i === state.example), text: `Example ${i + 1}`, onclick: () => again({ example: i }) }))) : null),
          svg, h("div", { class: "key" }, h("span", {}, s("svg", { viewBox: "0 0 14 14" }, s("circle", { cx: 7, cy: 7, r: 6, fill: "var(--two)" })), "fault (! is a wrong outcome)"), h("span", {}, s("svg", { viewBox: "0 0 14 14" }, s("rect", { x: 1, y: 1, width: 12, height: 12, rx: 2, fill: "var(--three)" })), "check whose detector fires"), block ? h("span", { text: `only ${block.name}` }) : null),
          DATA.rounds.length > 1 ? timeline(x, fired) : null,
          h("ol", { class: "faults" }, x.faults.map((f, i) => h("li", {}, h("span", { class: "badge", text: i + 1 }), h("span", { text: f.text })))),
          h("p", { class: "soft", style: "margin-top:8px;font-size:13px", text: (fired.length ? `${plural(fired.length, "detector")} fire${fired.length === 1 ? "s" : ""}: ${fired.slice(0, 16).map((d) => d.id).join(", ")}${fired.length > 16 ? ", …" : ""}.` : "No detector fires.") + (many ? ` ${unseen ? "They flip" : "The decoder is then wrong about"} ${p.observables.map((k) => `L${k}`).join(", ")}.` : unseen ? " The logical outcome flips, so no decoder can correct this." : " The decoder is then wrong about the logical outcome.") })))];
  }
  function timeline(x, fired) {
    const W = 640, H = 64, L = 72, n = DATA.rounds.length, step = (W - L) / n, svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "When the faults happen and the detectors fire", style: "margin-top:12px" });
    svg.append(s("text", { x: 0, y: 17, text: "faults" }), s("text", { x: 0, y: 39, text: "detectors" }), s("text", { x: 0, y: H - 3, text: "round" }));
    for (let t = 0; t <= n; t++) svg.append(s("line", { x1: L + t * step, x2: L + t * step, y1: 2, y2: 46, stroke: "var(--grid)" }));
    for (let t = 0; t < n; t += Math.ceil(n / 20)) svg.append(s("text", { x: L + (t + 0.5) * step, y: H - 3, "text-anchor": "middle", text: t }));
    const lane = (items, y, colour, tipOf) => { const at = {}; items.forEach((it) => { (at[it.round] = at[it.round] || []).push(it); }); for (const [t, some] of Object.entries(at)) some.forEach((it, i) => svg.append(s("circle", { cx: L + (Number(t) + (i + 1) / (some.length + 1)) * step, cy: y, r: 5, fill: `var(${colour})`, stroke: "var(--surface)", "stroke-width": 1.5, class: "mark", ...hover(() => tipOf(it)) }))); };
    lane(x.faults, 13, "--two", (f) => [f.text]); lane(fired, 35, "--three", (d) => [`Detector ${d.id}`, `round ${d.round}`]);
    return svg;
  }

  function observables() {
    if (DATA.observables.length < 2) return null;
    return [h("h2", { text: "Which logical operators" }), h("p", { class: "lead", text: "In which part of the failures the decoder is wrong about each observable." }), h("div", { class: "card" }, h("div", { style: "max-width:430px" },
      columns(DATA.observables.map((value, k) => ({ name: `L${k}`, value })), { height: 110, label: "Observables", every: Math.ceil(DATA.observables.length / 16), tipOf: (r) => [percent(r.value), `of the failures are wrong about ${r.name}`] })))];
  }
  function tables() {
    const part = (x) => [percent(x.share), number(x.power, 3), number(x.error, 1), number(x.rate, 3), percent(x.in_cores)], head = ["Share", "Power", "Error", "Faults per shot", "In cores"];
    return [h("h2", { text: "All numbers" }), h("div", { class: "card" },
      table("Kinds of noise", ["Noise", ...head, "LER without it", "if halved", "if doubled"], DATA.budget.map((b) => [b.name, ...part(b), ...["removed", "halved", "doubled"].map((k) => `${number(b.if[k].ler, 3)} ± ${percent(b.if[k].error)}`)])),
      DATA.blocks.length ? table("Blocks", ["Block", ...head], DATA.blocks.map((b) => [b.name, ...part(b)])) : null,
      table("Rounds", ["Round", ...head], DATA.rounds.map((x) => [x.name, ...part(x)])), table("Steps of a round", ["Step", ...head], DATA.steps.map((x) => [x.name, ...part(x)])),
      table("Qubits", ["Qubit", "Role", ...head], [...SHOWN].sort((a, b) => b.power - a.power).map((q) => [q.id, q.role, ...part(q)])),
      table("Detectors", ["Detector", "Coordinates", "Round", "Fires", "Fires in failures"], [...DATA.detectors].sort((a, b) => b.in_failures - a.in_failures).slice(0, 2000).map((d) => [d.id, d.coordinates.join(", "), d.round, percent(d.rate), percent(d.in_failures)])),
      table("Kinds of cores", ["Faults", "Share", "Size", "Different sets"], DATA.patterns.map((p) => [mix(p.kinds), percent(p.share), p.size, p.distinct])))];
  }

  const draw = parts(root, { header, budget, where, how, observables, tables });
  draw();
  return draw;
};
