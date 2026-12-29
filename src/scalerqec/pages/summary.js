/* The page of a summary: published and measured rates, and the ends that are proved */
VIEWS.summary = (DATA, root) => {
  const names = DATA.names, colour = (name) => ordered(names.indexOf(name), names.length), called = (by) => DATA.methods[by] || by, order = Object.keys(DATA.methods), rank = (v) => (order.includes(v.by) ? order.indexOf(v.by) : order.length);
  const near = (a, b) => Math.abs(a / b - 1) < 1e-6, sources = [...new Set([...DATA.values].sort((a, b) => rank(a) - rank(b)).map((v) => v.by))];
  const sampled = DATA.values.filter((v) => v.between !== null), good = sampled.filter((v) => v.between).length;

  /* A diamond is published, a square is plain Monte Carlo, a ring is a rare-event method */
  function shape(by, x, y, r = 4) {
    if (by === "published") return s("path", { d: `M${x} ${y - r - 1}l${r + 1} ${r + 1}l${-r - 1} ${r + 1}l${-r - 1} ${-r - 1}z`, fill: "var(--surface)", stroke: "var(--ink)", "stroke-width": 1.6 });
    if (by === "monte_carlo") return s("rect", { x: x - r, y: y - r, width: 2 * r, height: 2 * r, fill: "var(--two)", stroke: "var(--surface)", "stroke-width": 1.2 });
    return s("circle", { cx: x, cy: y, r, fill: "var(--surface)", stroke: "var(--ink)", "stroke-width": 1.6 });
  }
  const bounds = (e) => (e.low !== null && e.high !== null ? `${number(e.low, 3)} to ${number(e.high, 3)}` : e.low !== null ? `at least ${number(e.low, 3)}` : `at most ${number(e.high, 3)}`);

  function header() {
    const alerts_ = DATA.values.filter((v) => v.between === false).map((v) => `${v.name}, ${plain(v.x)}: ${called(v.by)} gives ${number(v.value)}, outside the proved ends`);
    return [heading("Summary", "summary.json", draw, DATA.title), sampled.length ? h("div", { class: "hero" }, h("div", {}, h("div", { class: "big", text: `${good} of ${sampled.length}` }), h("div", { class: "soft", text: "values fit to the proved ends" })), null) : null, alerts(alerts_)];
  }

  function chart() {
    const all = [...DATA.values.filter((v) => v.value > 0).flatMap((v) => [[v.x, v.value]]), ...DATA.ends.flatMap((e) => [e.low, e.high].filter((y) => y > 0).map((y) => [e.x, y]))];
    if (!all.length) return null;
    const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]), far = 1.16 * (Math.max(...xs) / Math.min(...xs)) ** 0.03, xa = Math.min(...xs) / far, xb = Math.max(...xs) * far, ya = Math.min(...ys) / 2.5, yb = Math.max(...ys) * 2.5;
    const picture = fit((width) => {
      const tall = Math.min(560, Math.max(320, 0.62 * width)), T = 26, B = tall - 40, up = ticks(ya, yb, true, Math.floor((B - T) / 42)).map((y) => [y, power(exactly(y))]), L = 12 + Math.max(...up.map(([, text]) => wide(text))), R = width - 14 - Math.max(...names.map(wide));
      const X = (x) => L + (Math.log(x / xa) / Math.log(xb / xa)) * (R - L), Y = (y) => B - (Math.log(y / ya) / Math.log(yb / ya)) * (B - T), svg = s("svg", { viewBox: `0 0 ${width} ${tall}`, role: "img", "aria-label": `${DATA.title}: ${DATA.rate}` });
      svg.append(s("text", { x: 0, y: 11, text: DATA.rate }), s("text", { x: (L + R) / 2, y: tall - 3, "text-anchor": "middle", text: DATA.x }));
      for (const [y, text] of up) svg.append(s("line", { x1: L, x2: R, y1: Y(y), y2: Y(y), stroke: "var(--grid)" }), s("text", { x: L - 7, y: Y(y) + 4, "text-anchor": "end", text }));
      for (const x of ticks(xa, xb, true, Math.floor((R - L) / 62))) svg.append(s("text", { x: X(x), y: B + 17, "text-anchor": "middle", text: power(exactly(x)) }));
      const over = [], tails = [];
      for (const name of names) {
        const mine = DATA.ends.filter((e) => e.name === name), band = mine.filter((e) => e.every && e.low > 0 && e.high > 0).sort((a, b) => a.x - b.x), c = colour(name);
        if (band.length) {
          svg.append(s("path", { d: [...band.map((e) => [e.x, e.high]), ...[...band].reverse().map((e) => [e.x, e.low])].map(([x, y], i) => `${i ? "L" : "M"}${X(x).toFixed(1)} ${Y(y).toFixed(1)}`).join("") + "z", fill: c, opacity: 0.32 }));
          for (const e of [band[Math.floor(band.length / 12)], band[band.length - 1 - Math.floor(band.length / 12)]]) over.push(proved(X(e.x), Y(e.high), 6), proved(X(e.x), Y(e.low), 6));
        }
        for (const e of mine.filter((e) => !e.every)) {
          if (e.low > 0 && e.high > 0) svg.append(s("line", { x1: X(e.x), x2: X(e.x), y1: Y(e.high), y2: Y(e.low), stroke: c, "stroke-width": 10, opacity: 0.32 }));
          /* If both ends are nearly the same, the signs stand above and below them */
          const close = e.low > 0 && e.high > 0 && Y(e.low) - Y(e.high) < 22, [a, b] = close ? [Y(e.high) - 11, Y(e.low) + 11] : [Y(e.high), Y(e.low)];
          if (e.high > 0) over.push(proved(X(e.x), a, 6)); if (e.low > 0) over.push(proved(X(e.x), b, 6));
        }
        const places = [...DATA.values.filter((v) => v.name === name && v.value > 0).map((v) => [v.x, v.value]), ...mine.filter((e) => e.low > 0 || e.high > 0).map((e) => [e.x, e.low > 0 && e.high > 0 ? Math.sqrt(e.low * e.high) : e.high || e.low])].sort((a, b) => b[0] - a[0]);
        if (places.length) tails.push({ name, y: Y(places[0][1]) });
      }
      for (const v of [...DATA.values].sort((a, b) => rank(b) - rank(a))) if (v.value > 0) {
        if (v.high > v.low) svg.append(s("line", { x1: X(v.x), x2: X(v.x), y1: Y(Math.min(yb, v.high)), y2: Y(Math.max(ya, v.low)), stroke: v.by === "monte_carlo" ? "var(--two)" : "var(--ink)", "stroke-width": 1.4 }));
        svg.append(shape(v.by, X(v.x), Y(v.value)));
      }
      svg.append(...over);
      tails.sort((a, b) => a.y - b.y).forEach((t, i) => { if (i) t.y = Math.max(t.y, tails[i - 1].y + 14); svg.append(s("text", { x: R + 8, y: t.y + 4, class: "strong", text: t.name })); });
      const stops = [...new Set([...DATA.values.map((v) => v.x), ...DATA.ends.filter((e) => !e.every).map((e) => e.x)])], cross = s("line", { y1: T, y2: B, stroke: "var(--soft)", opacity: 0 });
      const reads = (x) => [`${DATA.x.split(" ").at(-1)} = ${plain(x)}`, ...names.flatMap((name) => { const e = DATA.ends.find((e) => e.name === name && near(e.x, x)), some = DATA.values.filter((v) => v.name === name && near(v.x, x)).sort((a, b) => rank(a) - rank(b)); return [e ? `${name}: proved, ${bounds(e)}` : null, some.length ? `${name}: ${number(some[0].value)}, ${called(some[0].by)}${some.length > 1 ? ` and ${some.length - 1} more` : ""}` : null]; })];
      if (stops.length) svg.append(cross, s("rect", { class: "mark", x: L, y: T, width: R - L, height: B - T, fill: "transparent", style: "cursor:crosshair", onpointerleave: () => { hideTip(); cross.setAttribute("opacity", 0); }, onpointermove: (e) => {
        const box = svg.getBoundingClientRect(), u = ((e.clientX - box.left) / box.width) * width, x = stops.reduce((a, b) => (Math.abs(X(b) - u) < Math.abs(X(a) - u) ? b : a));
        cross.setAttribute("x1", X(x)); cross.setAttribute("x2", X(x)); cross.setAttribute("opacity", 1); showTip(e, reads(x)); } }));
      return svg;
    });
    const kinds = [["published", "published"], ["monte_carlo", "Monte Carlo"], ["other", "rare-event methods"]].filter(([by]) => (by === "other" ? sources.some((x) => !["published", "monte_carlo"].includes(x)) : sources.includes(by)));
    return h("div", { class: "card" }, named(DATA.rate[0].toUpperCase() + DATA.rate.slice(1), "The coloured band is what the theorems leave for the rate. Lean has checked both ends of it. Every point comes from a paper or from samples, with its 95 % interval, and none of them is used in a proof."), picture,
      key([...(DATA.ends.length ? [[s("rect", { x: 0, y: 3, width: 14, height: 8, fill: colour(names[names.length >> 1]), opacity: 0.4 }), "between the proved ends"], [proved(7, 7, 5.6), "proved by Lean"]] : []), ...kinds.map(([by, text]) => [shape(by, 7, 7), text])]));
  }

  /* One group for each rate and place: its bar between the proved ends, and one line for each source */
  function methods() {
    const groups = names.flatMap((name) => [...new Set(DATA.values.filter((v) => v.name === name && v.value > 0).map((v) => v.x))].sort((a, b) => b - a).map((x) => ({ name, x, rows: DATA.values.filter((v) => v.name === name && v.x === x && v.value > 0).sort((a, b) => rank(a) - rank(b)), end: DATA.ends.find((e) => e.name === name && near(e.x, x) && (e.low > 0 || e.high > 0)) }))).filter((g) => g.end || g.rows.length > 1);
    /* first one group of each rate */
    const turn = (g) => groups.filter((other) => other.name === g.name).indexOf(g); groups.map((g) => [turn(g), g]).sort((a, b) => a[0] - b[0]).forEach(([, g], i) => { groups[i] = g; });
    if (!groups.length) return null;
    const draw = (some) => fit((width) => {
      const middle = (g) => Math.exp(sum(g.rows.map((v) => Math.log(v.value))) / g.rows.length), known = some.flatMap((g) => { const m = middle(g); return [g.end && g.end.low > 0 ? g.end.low / m : null, g.end && g.end.high > 0 ? g.end.high / m : null, ...g.rows.map((v) => v.value / m)]; }).filter(Boolean);
      const xa = Math.min(0.45, ...known) / 1.25, xb = Math.max(2.2, ...known) * 1.25, L = 8 + Math.max(...some.flatMap((g) => g.rows.map((v) => wide(called(v.by))))), R = width - 14, X = (x) => L + (Math.log(Math.min(xb, Math.max(xa, x)) / xa) / Math.log(xb / xa)) * (R - L), tall = (g) => 17 * g.rows.length + 40, height = sum(some.map(tall)) + 24;
      const svg = s("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Every source, divided by the mean of all" });
      for (const x of ticks(xa, xb, true, Math.floor((R - L) / 60))) svg.append(s("line", { x1: X(x), x2: X(x), y1: 6, y2: height - 22, stroke: "var(--grid)" }), s("text", { x: X(x), y: height - 6, "text-anchor": "middle", text: exactly(x) }));
      let y = 0;
      for (const g of some) {
        const m = middle(g), top = y + 26, low = top + 17 * g.rows.length, mid = (top + low) / 2;
        svg.append(s("text", { x: 0, y: y + 16, class: "strong", text: `${g.name}, ${DATA.x.split(" ").at(-1)} = ${plain(g.x)}` }), g.end ? s("text", { x: R, y: y + 16, "text-anchor": "end", text: `proved: ${bounds(g.end)}` }) : "");
        if (g.end) { const a = g.end.low > 0 ? X(g.end.low / m) : L, b = g.end.high > 0 ? X(g.end.high / m) : R;
          svg.append(s("rect", { x: a, y: top - 2, width: Math.max(1, b - a), height: low - top + 4, fill: colour(g.name), opacity: 0.3 }));
          const close = b - a < 24; if (g.end.low > 0) svg.append(proved(close ? a - 11 : a, mid, 7)); if (g.end.high > 0) svg.append(proved(close ? b + 11 : b, mid, 7)); }
        g.rows.forEach((v, i) => { const at = top + 17 * i + 9; svg.append(s("text", { x: 0, y: at + 4, text: called(v.by) }), s("line", { x1: X(v.low / m), x2: X(v.high / m), y1: at, y2: at, stroke: v.by === "monte_carlo" ? "var(--two)" : "var(--ink)", "stroke-width": 1.6 }), shape(v.by, X(v.value / m), at, 3.6),
          s("rect", { class: "mark", x: 0, y: at - 8, width, height: 17, fill: "transparent", ...hover(() => [`${number(v.value)} (${number(v.low, 3)} to ${number(v.high, 3)})`, `${called(v.by)}, ${g.name}, ${plain(g.x)}`, v.between === null ? "Nothing is proved here" : v.between ? "It fits to the proved ends" : "It is outside the proved ends"]) })); });
        y += tall(g);
      }
      return svg;
    });
    const first = groups.slice(0, 6), rest = groups.slice(6);
    return [h("div", { class: "card" }, named("All methods side by side", "Each value divided by the mean of its group. The bar goes from the lower to the upper proved end."), draw(first), rest.length ? h("details", { class: "more", ontoggle: (e) => settle(e.target) }, h("summary", { text: plural(rest.length, "more group") }), draw(rest)) : null)];
  }

  const theorems = () => (Object.keys(DATA.says).length ? h("div", { class: "card" }, named("The theorems", "Lean has checked them. No sample is used in them."), Object.entries(DATA.says).map(([name, text]) => h("details", {}, h("summary", { text: name }), h("pre", { style: "white-space:pre-wrap;margin:8px 0", text })))) : null);
  const numbers = () => more(h("div", { class: "columns" }, words(DATA.findings)), h("div", { class: "card" }, h("h3", { text: "All numbers" }), table("Values", ["Rate", DATA.x, "Value", "95 % interval", "Source"], DATA.values.map((v) => [v.name, plain(v.x), number(v.value), `${number(v.low)} to ${number(v.high)}`, called(v.by)])),
    table("Proved ends", ["Rate", DATA.x, "Lower end", "Upper end"], DATA.ends.map((e) => [e.name, plain(e.x), e.low === null ? "–" : number(e.low), e.high === null ? "–" : number(e.high)]))));

  root.classList.add("stacked");
  const draw = parts(root, { header, chart, methods, theorems, numbers });
  draw();
  return draw;
};
