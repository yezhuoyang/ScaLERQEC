/* The page of a sweep or of a threshold */
VIEWS.curves = (DATA, root) => {
  const T = DATA.threshold && DATA.threshold.p !== null ? DATA.threshold : null, per = `logical error rate per ${DATA.unit}`;
  const sizes = [...new Set(DATA.points.map((p) => p.size))].sort((a, b) => a - b), ps = [...new Set(DATA.points.map((p) => p.p))].sort((a, b) => a - b);
  const state = { axes: T ? "linear" : "log", target: DATA.target ?? 1e-12 }, better = DATA.trends.filter((t) => t.factor - 1 > 2 * t.error), name = (d) => `size ${plain(d)}`;
  const colour = (d) => ordered(sizes.indexOf(d), sizes.length), shown = (p) => ({ x: p.p, y: p.ler, low: p.low, high: p.high });
  const fitted = (d, p) => { const x = (p - T.p) * d ** (1 / T.nu); return T.curve[0] + T.curve[1] * x + T.curve[2] * x * x; };

  function header() {
    const best = better[0], lowest = DATA.points.filter((p) => p.ler > 0).reduce((a, b) => (a && a.ler <= b.ler ? a : b), null);
    const value = T ? T.p : best ? best.factor : null, error = T ? T.error : best && best.error;
    return [heading(DATA.threshold ? "Threshold" : "How it scales", DATA.threshold ? "threshold.json" : "curves.json", draw),
      h("div", { class: "hero" }, value === null ? h("div", {}, h("div", { class: "big", text: DATA.threshold ? "No threshold" : `${DATA.points.length} points` })) : h("div", {},
        h("div", { class: "soft", text: T ? "The curves cross at p =" : `With a size larger by 2, the ${per} falls by a factor of` }), h("div", { class: "big", text: T ? `${number(100 * value, 3)} %` : number(value, 3) }),
        h("div", { class: "soft", text: T ? `± ${number(100 * error, 2)} %, standard error` : `± ${number(error, 1)}, at p = ${plain(best.p)}` })),
        h("div", { class: "tiles" }, tile("Sizes", sizes.length > 4 ? `${plain(sizes[0])} to ${plain(sizes.at(-1))}` : sizes.map((d) => plain(d)).join(", "), plural(DATA.points.length, "point")),
          T ? tile("Critical exponent ν", T.nu.toFixed(2), "how fast the curves part") : null, T ? tile("Quality of the fit", `χ² = ${number(T.chi2, 3)}`, `for ${T.freedom} degrees of freedom`) : null,
          lowest ? tile("Lowest rate", number(lowest.ler), `${name(lowest.size)}, p = ${plain(lowest.p)}`) : null)),
      DATA.findings.length ? h("ul", { class: "card findings" }, DATA.findings.map(capital).map((text) => h("li", { text }))) : null];
  }

  function rates() {
    const linear = state.axes === "linear", series = sizes.map((d) => {
      const mine = DATA.points.filter((p) => p.size === d).map(shown), a = ps[0], b = ps.at(-1);
      return { name: name(d), colour: colour(d), points: mine, curve: T ? Array.from({ length: 60 }, (_, i) => a + ((b - a) * i) / 59).map((p) => ({ x: p, y: fitted(d, p) })) : mine.filter((p) => p.y > 0) };
    });
    return [h("h2", { text: "Logical error rates" }), h("p", { class: "lead", text: `Each point with its 95 % interval${T ? ", and the fitted curves. Below the crossing, larger codes are better" : ""}. An open triangle is an upper limit: no failure was seen.` }),
      h("div", { class: "card" }, h("div", { class: "bar" }, choice("Axes", { log: "Logarithmic", linear: "Linear in p" }, state.axes, (x) => { state.axes = x; draw("rates"); })),
        lines(series, { height: 460, xlog: !linear, ylog: !linear || !T, xname: "strength of the noise p", yname: per, marks: T ? [{ x: T.p, wide: T.error, text: "threshold" }] : [], label: per }))];
  }

  /* All sizes on one curve, if the variable is the distance to the threshold in units that depend on the size */
  function collapse() {
    if (!T) return null;
    const series = sizes.map((d) => ({ name: name(d), colour: colour(d), points: DATA.points.filter((p) => p.size === d).map((p) => ({ ...shown(p), x: (p.p - T.p) * d ** (1 / T.nu) })) })), xs = series.flatMap((one) => one.points.map((p) => p.x)), a = Math.min(...xs), b = Math.max(...xs);
    const law = Array.from({ length: 60 }, (_, i) => a + ((b - a) * i) / 59).map((x) => ({ x, y: T.curve[0] + T.curve[1] * x + T.curve[2] * x * x }));
    return [h("h2", { text: "One curve for all sizes" }), h("p", { class: "lead", text: "Near a threshold, all sizes follow one curve if p is replaced by (p − threshold) × size^(1/ν). Points of small sizes that leave it say that larger codes are needed." }),
      h("div", { class: "card" }, lines([...series, { name: "fit", colour: "var(--soft)", curve: law, dash: true }], { height: 330, ends: false, ylog: false, yname: per, xname: "(p − threshold) × size^(1/ν)", label: "Scaling plot", xtext: (x) => number(x, 2) }))];
  }

  function suppression() {
    if (DATA.trends.length < 2) return null;
    return [h("h2", { text: "What a larger code brings" }), h("p", { class: "lead", text: `By which factor the ${per} falls if the size grows by 2 (often called Λ), from a line through its logarithm. Below 1, a larger code is worse.` }),
      h("div", { class: "card" }, lines([{ name: "Λ", colour: SERIES[0], points: DATA.trends.map((t) => ({ x: t.p, y: t.factor, low: t.factor * Math.exp((-1.96 * t.error) / t.factor), high: t.factor * Math.exp((1.96 * t.error) / t.factor) })), curve: DATA.trends.map((t) => ({ x: t.p, y: t.factor })) }],
        { height: 280, xlog: !T, xname: "strength of the noise p", yname: "factor for size + 2", marks: [{ y: 1, text: "no gain" }], label: "Suppression by a larger size" }))];
  }

  /* Which size reaches a target? */
  function planner() {
    if (!better.length || T) return null;
    const odd = sizes.every((d) => d % 2 === 1), step = odd ? 2 : 1, meets = (t) => { const exact = (Math.log(state.target) - t.start) / t.slope, [a, b, c] = t.spread; return [exact, Math.max(0, a + 2 * exact * b + exact * exact * c) / t.slope ** 2]; };
    /* as Trend.needed: the error contains how much the result changes without the smallest size */
    const need = (t) => { const [exact, variance] = meets(t), rest = t.without_smallest; let more = 0; if (rest && rest.slope + 2 * Math.sqrt(rest.spread[2]) < 0) { const [other, wide] = meets(rest); more = Math.max(0, (other - exact) ** 2 - Math.max(0, wide / rest.scatter - variance / t.scatter)); } return { exact, error: Math.sqrt(variance + more), size: sizes[0] + step * Math.max(0, Math.ceil((exact - sizes[0]) / step - 1e-9)) }; };
    const body = h("div", { class: "row where" }), text = h("b"), few = better.length > 6 ? better.filter((_, i) => i % Math.ceil(better.length / 6) === 0) : better;
    const show = () => {
      text.textContent = plain(state.target);
      const far = Math.max(sizes.at(-1), ...few.map((t) => need(t).size).filter((d) => d < 200)), tint = (t) => ordered(few.indexOf(t), few.length);
      const series = few.map((t) => ({ name: `p = ${plain(t.p)}`, colour: tint(t), dash: true, curve: Array.from({ length: 50 }, (_, i) => sizes[0] + ((far - sizes[0]) * i) / 49).map((x) => ({ x, y: Math.exp(t.start + t.slope * x) })), points: DATA.points.filter((p) => p.p === t.p).map((p) => ({ x: p.size, y: p.ler, low: p.low, high: p.high })) }));
      body.replaceChildren(h("div", { class: "card" }, lines(series, { height: 360, ends: false, xname: "size", yname: per, ys: [state.target / 3, ...DATA.points.filter((p) => p.ler > 0 && few.some((t) => t.p === p.p)).map((p) => p.ler)], marks: [{ y: state.target, text: "target" }], label: `${per} against the size` })),
        h("div", { class: "card" }, h("h3", { text: `Sizes for ${plain(state.target)} per ${DATA.unit}` }), h("table", {}, h("thead", {}, h("tr", {}, ["p", "Size", "Exactly", ""].map((x) => h("th", { text: x })))), h("tbody", {}, better.map((t) => { const n = need(t); return h("tr", {}, [plain(t.p), plain(n.size), `${n.exact.toFixed(1)} ± ${number(n.error, 1)}`, n.size > sizes.at(-1) ? "extrapolated" : "measured"].map((x) => h("td", { text: x }))); })))));
      settle(body);
    };
    const input = h("input", { type: "range", min: 2, max: 20, step: 0.25, value: -Math.log10(state.target), style: "max-width:420px", "aria-label": "Target for the logical error rate", oninput: () => { state.target = 10 ** -Number(input.value); show(); } });
    show();
    return [h("h2", { text: "Which size is needed?" }), h("p", { class: "lead", text: "Below the threshold, the logarithm of the logical error rate falls nearly in a line with the size. The lines go on beyond the sizes that were measured: this is a forecast, not a measurement." }), h("div", { class: "bar" }, h("span", {}, "Target ", text), input), body];
  }

  const doubtful = DATA.points.some((p) => p.doubts.length);
  const numbers = () => [h("h2", { text: "All numbers" }), h("div", { class: "card" }, table("Points", ["Size", "p", "Logical error rate", "95 % interval", "Failures", "Shots", "Method", ...(doubtful ? ["Decoder"] : [])], DATA.points.map((p) => [plain(p.size), plain(p.p), number(p.ler), `${number(p.low, 3)} to ${number(p.high, 3)}`, p.failures === null ? "–" : p.failures.toLocaleString("en"), p.shots.toLocaleString("en"), p.method.replaceAll("_", " "), ...(doubtful ? [p.doubts.join(". ")] : [])])),
    table("Suppression", ["p", "Factor for size + 2", "Error"], DATA.trends.map((t) => [plain(t.p), number(t.factor), number(t.error, 1)])))];

  const draw = parts(root, { header, rates, collapse, suppression, planner, numbers });
  draw();
  return draw;
};
