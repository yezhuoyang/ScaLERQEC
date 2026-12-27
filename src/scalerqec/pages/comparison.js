/* The page of a comparison: all designs side by side, and behind them the diagnosis of each */
VIEWS.comparison = (DATA, root) => {
  const D = DATA.designs.map((d, i) => ({ ...d, colour: SERIES[i % SERIES.length] })), KINDS = DATA.kinds;
  const state = { shown: null, factors: Object.fromEntries(KINDS.map((k) => [k, 1])), all: 1, along: "all noise" };
  /* the rule of scalerqec.curves.per_round: n parts, and k observables that can fail */
  const part = (ler, n, k) => { if (n === 1 || ler >= 1) return Math.min(1, ler); const wrong = -Math.expm1(Math.log1p(-ler) / k), less = Math.min(wrong, 1 - wrong), flips = less === 0.5 ? 0.5 : -Math.expm1(Math.log1p(-2 * less) / n) / 2; return -Math.expm1(k * Math.log1p(-(wrong > 0.5 ? 1 - flips : flips))); };
  const canFail = (e) => Math.max(1, Array.from({ length: e.observables }, (_, i) => `L${i}`).filter((name) => !e.postselect.includes(name)).length);
  const after = (d, factors) => { const now = reweigh(d.diagnosis, d.diagnosis.reweight.kinds.map((k) => factors[k] ?? 1)), all = changed(d.diagnosis.ler, now), [y, low, high] = [all.y, all.low, all.high].map((x) => part(x, d.per, canFail(d.diagnosis.experiment))); return { y, low, high, error: now.error, kept: now.kept }; };
  const wide = (d) => Math.log(d.ler[2] / d.ler[1]) / 3.92; /* the standard error of the logarithm */
  const per = D.every((d) => d.per === 1) ? "shot" : D.every((d) => d.per === d.diagnosis.experiment.rounds) ? "round" : "part of a shot", power = (d, k) => (d.diagnosis.budget.find((b) => b.name === k) || { power: 0, error: 0, rate: 0 });

  const tabs = h("div", { class: "bar", style: "margin-bottom:18px" }), body = h("div");
  let again = null;
  const show = (which) => {
    state.shown = which;
    tabs.replaceChildren(choice("What to show", Object.fromEntries([["all", "Comparison"], ...D.map((d, i) => [`design ${i}`, d.name])]), which === null ? "all" : `design ${which}`, (x) => show(x === "all" ? null : Number(x.slice(7)))));
    again = which === null ? parts(body, { header, budgets, whatIf, numbers }) : VIEWS.diagnosis(D[which].diagnosis, body);
    if (which === null) again();
  };

  function header() {
    const [a, b] = D, times = number(b.ler[0] / a.ler[0], 3), big = DATA.clear ? a.name : "No difference proved";
    return [heading("Which design is best?", "comparison.json", () => again()),
      h("div", { class: "hero" }, h("div", {}, h("div", { class: "soft", text: DATA.clear ? "The lowest logical error rate" : "The two lowest logical error rates" }), h("div", { class: "big", style: big.length > 14 ? "font-size:34px;white-space:normal" : null, text: big }), h("div", { class: "soft", text: DATA.clear ? `${times} times lower than ${b.name}` : `The estimates of ${a.name} and ${b.name} differ by a factor of ${times}` })),
        h("div", { class: "card" }, h("h3", { text: `Logical error rate per ${per}, with 95 % intervals` }), dots(D.map((d) => ({ name: d.name, colour: d.colour, y: d.ler[0], low: d.ler[1], high: d.ler[2] }))))),
      h("ul", { class: "card findings" }, DATA.findings.map(capital).map((text) => h("li", { text })))];
  }

  function budgets() {
    const most = Math.max(...KINDS.flatMap((k) => D.map((d) => power(d, k).power)), 1e-9);
    const row = (k) => [h("span", { text: k, style: "align-self:center" }), h("div", { style: "display:grid;gap:2px;padding:5px 0" }, D.map((d) => { const b = power(d, k); return h("div", { style: "display:grid;grid-template-columns:1fr 3.4em;gap:10px;align-items:center" },
      h("span", { class: "track", style: "height:11px", tabindex: 0, ...hover(() => [`${b.power.toFixed(3)} ± ${number(b.error, 1)}`, `${k} in ${d.name}`, `${percent(b.power / d.diagnosis.power.value)} of its error budget`, `${number(b.rate, 3)} faults per shot`]) }, h("i", { style: `width:${Math.max(0, (100 * b.power) / most)}%;background:${d.colour}` })), h("span", { class: "num soft", style: "font-size:12.5px;line-height:11px", text: b.power.toFixed(2) })); }))];
    return [h("h2", { text: "Error budgets side by side" }), h("p", { class: "lead", text: "By which power the logical error rate follows each kind of noise: at 2, one percent more of this noise means two percent more logical errors. The bars of a design add up to its power for all noise together." }),
      h("div", { class: "card" }, h("div", { style: "display:grid;grid-template-columns:minmax(80px,max-content) 1fr;gap:4px 18px;align-items:center" }, KINDS.map(row)), key(D.map((d) => [d.colour, d.name, true])))];
  }

  function whatIf() {
    const live = h("div"), readouts = [];
    const apply = () => {
      const f = Object.fromEntries(KINDS.map((k) => [k, state.factors[k] * state.all])), now = D.map((d) => ({ d, ...after(d, f) })), order = [...now].sort((a, b) => a.y - b.y), rough = now.some((x) => !(x.error < 0.3)), same = Object.values(f).every((x) => x === 1);
      const [one, two] = order, sure = same ? DATA.clear : Math.log(two.y / one.y) > 2 * Math.hypot(one.error, two.error, wide(one.d), wide(two.d));
      const along = (x) => Object.fromEntries(KINDS.map((k) => [k, f[k] * (state.along === "all noise" || state.along === k ? x : 1)])), xs = Array.from({ length: 31 }, (_, i) => 0.125 * 64 ** (i / 30));
      const series = D.map((d) => ({ name: d.name, colour: d.colour, curve: xs.map((x) => ({ x, ...after(d, along(x)) })).filter((p) => p.error < 0.3 && p.y > 0) })).filter((one) => one.curve.length > 1).map((one) => ({ ...one, band: one.curve }));
      live.replaceChildren(...[h("h3", { text: same ? "As it is" : "With these changes" }), h("div", { class: "live", text: order[0].d.name }),
        h("div", { class: "soft", text: `${sure ? "is the best" : "has the lowest estimate, but no difference is proved"}, with ${number(order[0].y)} (${between(order[0])}); ${order.slice(1).map((x) => `${x.d.name}: ${number(x.y)} (${between(x)})`).join(", ")}` }), rough ? h("div", { class: "warn", text: "▲ Too large a change for these samples. Run the changed noise itself." }) : null,
        h("div", { style: "height:14px" }), h("label", { class: "soft", style: "display:block;font-size:13px;margin-bottom:12px" }, "Along ", h("select", { style: "font:inherit;color:var(--ink);background:var(--surface);border:1px solid var(--axis);border-radius:7px;padding:3px 6px", onchange: (e) => { state.along = e.target.value; apply(); } }, ["all noise", ...KINDS].map((k) => h("option", { value: k, selected: k === state.along, text: k })))),
        series.length ? lines(series, { height: 330, ends: false, xlog: true, xs: [0.125, 8], yname: `logical error rate per ${per}`, xname: `strength of ${state.along}`, xtext: (x) => `× ${plain(x)}`, marks: [{ x: 1, text: "" }], label: `Logical error rates against the strength of ${state.along}` }) : null].filter(Boolean));
      settle(live);
      readouts.forEach((show) => show());
    };
    const slider = (name, get, set) => { const text = h("span", { class: "num" }), input = h("input", { type: "range", min: 0, max: 3, step: 0.05, "aria-label": `Strength of ${name}`, oninput: () => { set(Number(input.value)); apply(); } }); readouts.push(() => { input.value = get(); text.textContent = `× ${get().toFixed(2)}`; }); return [h("span", { text: name }), input, text]; };
    const node = [h("h2", { text: "What if the noise were different?" }), h("p", { class: "lead", text: "The sliders change the noise of all designs at once. Where two curves cross, the order changes. The decoders stay the same." }),
      h("div", { class: "row how" }, h("div", { class: "card" }, h("div", { style: "display:grid;grid-template-columns:minmax(80px,max-content) minmax(80px,1fr) 3.6em;gap:10px 14px;align-items:center" }, KINDS.map((k) => slider(k, () => state.factors[k], (x) => { state.factors[k] = x; })), h("span", { class: "all" }), slider("All noise", () => state.all, (x) => { state.all = x; })),
        h("div", { style: "margin-top:12px" }, h("button", { class: "plain", text: "Back to the start", onclick: () => { KINDS.forEach((k) => { state.factors[k] = 1; }); state.all = 1; apply(); } }))), h("div", { class: "card" }, live))];
    apply();
    return node;
  }

  const numbers = () => [h("h2", { text: "All numbers" }), h("div", { class: "card" },
    table("Designs", ["Design", `Rate per ${per}`, "95 % interval", "Power", "Kept", "Qubits", "Rounds", "Detectors", "Decoder"], D.map((d) => { const e = d.diagnosis.experiment; return [d.name, number(d.ler[0]), `${number(d.ler[1], 3)} to ${number(d.ler[2], 3)}`, d.diagnosis.power.value.toFixed(2), d.diagnosis.ler.kept === null ? "–" : percent(d.diagnosis.ler.kept), e.qubits, e.rounds, e.detectors, e.decoder]; }), true),
    table("Error budgets", ["Noise", ...D.map((d) => d.name)], KINDS.map((k) => [k, ...D.map((d) => `${power(d, k).power.toFixed(3)} ± ${number(power(d, k).error, 1)}`)])),
    DATA.changes.length ? table("Changes that would make another design the best", ["Noise", "Strength", "Then the best"], DATA.changes.map((c) => [c.noise === "noise" ? "all noise" : c.noise, `× ${number(c.factor, 2)}`, c.best])) : null)];

  root.replaceChildren(tabs, body);
  show(null);
  return () => again();
};
