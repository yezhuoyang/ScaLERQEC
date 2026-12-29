/* The page of a paper: every published number with its error, ours with its error, and the word for it. A row opens to
   what was run. */
VIEWS.claims = (DATA, root) => {
  const rows = DATA.rows.map((r, i) => {
    const p = r.published, of = (c, value) => (value > 0 && c.value !== null ? { ...c, y: c.value / value, low: c.low / value, high: c.high / value } : null);
    return { ...r, i, group: DATA.groups[r.group], says: r.word + (r.marked ? " *" : ""), marks: r.cases.map((c) => of(c, p.value)).filter(Boolean), band: p.value > 0 ? [p.low / p.value, p.high / p.value] : null,
      others: r.others.map((x) => ({ ...x, marks: x.cases.map((c, k) => of(c, r.cases[k] && r.cases[k].value)).filter(Boolean) })) };
  });
  const count = (word) => rows.filter((r) => r.word === word).length, marked = rows.filter((r) => r.marked).length;
  const kinds = [...new Set(rows.map((r) => r.what))].map((what) => { const own = rows.filter((r) => r.what === what); return { what, rows: own, groups: new Set(own.map((r) => r.group)).size }; }), state = { word: "all", open: new Set(), source: new Set() };
  const full = (r) => [r.group.name, r.name].filter(Boolean).join(", ");

  const good = DATA.averages.filter((v) => v.word === "CONFIRMED").length, bad = DATA.averages.filter((v) => v.word === "REFUTED").length, whole = /curve/.test(DATA.wholes) ? "curves and tables" : "kinds of numbers";
  const paragraph = (text) => h("p", { style: `margin-bottom:10px;max-width:110ch${text.startsWith("- ") ? ";padding-left:22px;text-indent:-10px" : ""}` }, text.replace(/^- /, "• ").split("`").map((part, i) => (i % 2 ? h("span", { class: "quote", text: part }) : part)));

  const header = () => [location.hash === "#all" ? h("p", { style: "margin-bottom:14px" }, h("a", { href: "index.html", style: "color:var(--one)", text: "← All papers" })) : null, heading(DATA.paper, `${DATA.paper}.json`, () => draw()),
      h("h2", { style: "margin-top:12px;font-size:18px", text: DATA.title }), h("div", { class: "facts", text: `${by(DATA.authors)}, ${DATA.journal}` })];

  /* How many curves agree, how well, and what nobody may overlook */
  function measured() {
    const far = Math.max(...DATA.averages.map((v) => Math.abs(v.ratio - 1)));
    return [h("div", { style: "margin-top:32px" }, named("Cross-check by measurement", "These words and ratios come from samples. None of them is a proof.")), h("div", { class: "hero" }, h("div", {}, h("div", { class: "soft", text: `${capital(whole).slice(0, -1)} that agree` }), h("div", { class: "big", text: `${good} of ${DATA.averages.length}` })),
        h("div", {}, h("div", { class: "headline" }, bad ? `${bad} of ${DATA.averages.length} ${bad === 1 ? "does" : "do"} not agree: REFUTED` : far < 5e-5 ? "Equal to the paper" : `On average within ${number(100 * far, 2)} % of the paper`),
          h("div", { class: "soft" }, `${plural(rows.length, "number")}, each measured alone: ${WORDS.filter(count).map((w) => `${count(w)} ${w}`).join(", ")}`, why("The words", MEANING)))),
      DATA.alerts.length ? h("ul", { class: "alerts" }, DATA.alerts.map((text) => h("li", { text }))) : null];
  }

  /* All numbers of a kind together, and what was simulated */
  function together() {
    const list = DATA.averages.map((v) => { const mine = kinds.find((k) => k.what === v.what).rows; return { name: v.what, base: "the published number", word: v.word, note: v.short, says: v.text.slice(v.what.length + 2), middle: v.chance === null ? { y: v.ratio, low: v.ratio, high: v.ratio } : { ...v, y: v.ratio }, points: mine.flatMap((r) => r.marks.map((m) => ({ y: m.y, word: r.word, name: full(r) }))) }; });
    const all = list.flatMap((x) => [x.middle.low, x.middle.high, ...x.points.map((p) => p.y)]), [first, ...rest] = DATA.differs.split("\n");
    const known = h("p", {}, first, rest.length ? why("What is known about it", rest.join(" ")) : null), apart = DATA.picture && list.length > 6;  // then there is room below the circuit
    const plot = list.length ? h("div", { class: "card" }, named("Ours / published", `One stroke for each number. The disc is the average of all numbers of a line, with its 95 % interval if the paper gives errors. The word is for the whole line.${DATA.averages.some((v) => v.word === "REFUTED") ? " REFUTED, 1 of 12: one of the 12 numbers is REFUTED alone. REFUTED together, 12: none is alone, but all of them differ by more than chance explains." : ""}`),
      strips(list, axis(all, all), "Ours divided by the published number, for all numbers"), key([...strokes(WORDS.filter(count)), ["var(--ink)", "average", true]]), first && !apart ? h("div", { style: "margin-top:14px" }, known) : null) : null;
    const code = DATA.picture ? h("div", { class: "card" }, named("The qubits", [`${DATA.picture.title}: ${parts_of(DATA.picture)}.`, DATA.told[0]].filter(Boolean).join(" ")), picture(DATA.picture, true)) : null;
    return plot && code ? [h("style", { text: "@media(min-width:901px){.three{grid-template-rows:auto 1fr}.three>:first-child{grid-row:1/3}.three>:last-child{grid-area:1/2}}" }),
      h("div", { class: `row where${first && apart ? " three" : ""}`, style: "align-items:start" }, plot, first && apart ? h("div", { class: "card" }, known) : null, code)] : plot || code;
  }

  /* The curves as a paper draws them, one chart for each program: a line joins the published numbers, the points are ours */
  function drawn(kind) {
    const chart = (own, title) => {
      const values = (key) => [...new Set(own.map((r) => r.at[key]))], keys = own.length ? Object.keys(own[0].at).filter((key) => values(key).length > 1) : [], most = (some) => [...some].sort((a, b) => values(b).length - values(a).length)[0];
      const along = keys.includes("p") && values("p").length > 2 ? "p" : most(keys.filter((key) => own.every((r) => typeof r.at[key] === "number"))), name = (r) => keys.filter((key) => key !== along).map((key) => `${key} = ${r.at[key]}`).join(", ");
      if (!along || values(along).length < 3) return null;
      const names = [...new Set(own.map(name))], span = (list) => Math.max(...list) / Math.min(...list), some = names.map((one, i) => { const mine = own.filter((r) => name(r) === one).sort((a, b) => a.at[along] - b.at[along]); return { name: one || "ours", colour: ordered(i, names.length), curve: mine.map((r) => ({ x: r.at[along], y: r.published.value })), band: mine.map((r) => ({ x: r.at[along], low: r.published.low, high: r.published.high })), points: mine.map((r) => ({ x: r.at[along], y: r.cases[0].value, low: r.cases[0].low, high: r.cases[0].high })) }; });
      if (some.every((one) => one.curve.length < 3)) return null;
      if (some.length > 8) { const by = most(keys.filter((key) => key !== along)); return values(by).map((x) => chart(own.filter((r) => r.at[by] === x), [title, `${by} = ${x}`].filter(Boolean).join(", "))); }
      return h("div", {}, title ? h("h3", { style: "font-weight:500", text: title }) : null, lines(some, { height: 230, ends: false, xlog: span(values(along)) > 4, xname: along, yname: own[0].of, label: `${kind.what}: the published curves and our points` }));
    };
    const charts = [...new Set(kind.rows.map((r) => r.group))].flatMap((group) => chart(kind.rows.filter((r) => r.group === group && r.published.value > 0 && r.marks.length === 1), kind.groups > 1 ? group.name : "")).filter(Boolean);
    return charts.length > 1 ? h("div", { class: "several", style: "display:grid;gap:18px 26px;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr))" }, charts) : charts[0];
  }

  /* Rows of numbers, on the same axis for all rows of a kind. `cut` says where a row is open. */
  function forest(kind, list, first, last) {
    const own = kind.rows, longest = (f) => Math.max(...own.map((r) => wide(f(r))));
    const low = own.flatMap((r) => [...(r.band ? [r.band[0]] : []), ...r.marks.map((m) => m.low)]), high = own.flatMap((r) => [...(r.band ? [r.band[1]] : []), ...r.marks.map((m) => m.high)]), scale = axis(low, high);
    const name = longest((r) => r.name) + 14, theirs = Math.max(74, longest((r) => r.published.text)) + 18, ours = Math.max(70, longest((r) => r.ours)) + 18, word = 24 + longest((r) => r.says) * 1.06;
    return fit((width) => {
      const both = width - name - theirs - ours - word > 260, two = width - name - word < 260, left = two ? 4 : name + (both ? theirs + ours : 0), right = two ? width - 4 : width - word - 14;
      const X = scale.X(left, right), top = first ? 34 : 0, foot = last ? 22 : 2, tall = two ? 46 : 26, at = [], stops = steps(scale, right - left);
      let y = top;
      for (const r of list) { if (r.head) { at.push({ r, y, head: true }); y += 32; } at.push({ r, y }); y += tall; }
      const height = y + foot, svg = s("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `Ours divided by the published number: ${kind.what}` });
      const line = (x, from, to, colour) => svg.append(s("line", { x1: X(x), x2: X(x), y1: from, y2: to, stroke: colour }));
      if (first) { if (both) svg.append(s("text", { x: name, y: 12, text: "In the paper" }), s("text", { x: name + theirs, y: 12, text: "ScaLERQEC" })); svg.append(s("text", { x: (left + right) / 2, y: 12, "text-anchor": "middle", text: "ours / published" })); }
      for (const [show, h0] of [[first, 28], [last, height - 4]]) if (show) for (const x of stops) svg.append(s("text", { x: Math.min(width - 12, Math.max(12, X(x))), y: h0, "text-anchor": "middle", text: exactly(x) }));
      for (const { r, y, head } of at) {
        if (head) { const label = r.group.name, room = Math.floor((width - 7.6 * label.length - 14) / 6.4); svg.append(s("line", { x1: 0, x2: width, y1: y + 3, y2: y + 3, stroke: "var(--grid)" }), s("text", { x: 0, y: y + 21, class: "strong", "font-size": 13, text: label }), s("text", { x: 7.6 * label.length + 14, y: y + 21, text: short(r.group.head.replace(/^.*? ≔ /, ""), room) })); continue; }
        const middle = y + (two ? 32 : 13), on = state.open.has(r.i), rest = on ? "var(--wash)" : "transparent", back = s("rect", { class: "mark", x: 0, y, width, height: tall, rx: 6, fill: rest, tabindex: 0, role: "button", "aria-expanded": String(on), "aria-label": `${full(r)}, ${r.what}: ${r.says}` });
        const tell = (e) => { back.setAttribute("fill", "var(--wash)"); showTip(e, [r.marks.length ? `${r.marks.map((m) => number(m.y, 4)).join("; ")} times the published number` : "no ratio", full(r), `in the paper: ${r.published.text}`, `ScaLERQEC: ${r.ours}`, r.says]); }, leave = () => { back.setAttribute("fill", rest); hideTip(); }, press = () => { on ? state.open.delete(r.i) : state.open.add(r.i); draw("numbers"); };
        fill(back, { onpointermove: tell, onpointerleave: leave, onfocus: tell, onblur: leave, onclick: press, onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); press(); } } }, []);
        svg.append(back);
        const g = s("g", { "pointer-events": "none" }), from = two ? y + 21 : y, to = two ? y + 43 : y + tall;
        for (const x of stops) g.append(s("line", { x1: X(x), x2: X(x), y1: from, y2: to, stroke: "var(--grid)" }));
        if (r.band) g.append(s("rect", { x: X(r.band[0]), width: Math.max(2, X(r.band[1]) - X(r.band[0])), y: middle - 6, height: 12, rx: 2, fill: "var(--soft)", opacity: 0.2 }));
        g.append(s("line", { x1: X(1), x2: X(1), y1: from, y2: to, stroke: "var(--soft)" }), s("text", { x: 0, y: y + (two ? 14 : 17), class: "strong", text: r.name || "the number" }));
        if (both) g.append(s("text", { x: name, y: y + 17, text: r.published.text }), s("text", { x: name + theirs, y: y + 17, text: r.ours }));
        for (const m of r.marks) g.append(s("line", { x1: X(m.low), x2: X(m.high), y1: middle, y2: middle, stroke: INK[r.word], "stroke-width": 2 }), sign(r.word, X(m.y), middle));
        g.append(sign(r.word, width - word + 7, y + (two ? 10 : 13), 4.5), s("text", { x: width - word + 18, y: y + (two ? 14 : 17), class: r.word === "REFUTED" ? "strong" : null, text: r.says }));
        svg.append(g);
      }
      return svg;
    });
  }

  /* What was run for one number */
  function inside(r) {
    const list = (some) => h("div", { style: "display:grid;grid-template-columns:minmax(84px,max-content) minmax(0,1fr);gap:7px 16px;align-content:start;font-size:13px" }, some.filter((x) => x && x[1]).map(([title, text]) => [h("span", { class: "soft", text: title }), h("span", { style: "overflow-wrap:anywhere" }, text)]));
    const about = Object.fromEntries(r.group.facts), each = r.cases.length > 1, time = (c) => (c.seconds >= 1 ? `, ${c.seconds < 100 ? plain(c.seconds) : c.seconds.toFixed(0)} seconds` : ""), run = (c) => (c.when ? `${c.how || "The number of shots was not recorded"}${time(c)}${c.seed === null ? "" : `, seed ${c.seed}`}, ${c.when}${c.runs > 1 ? `. This is run ${c.runs}` : ""}` : "not measured yet");
    const seen = state.source.has(r.i), measured = r.others.filter((x) => x.cases.some((c) => c.value !== null)), alike = r.group.facts.length > 1 && about.for && r.cases.some((c) => c.numbers !== about.for);
    const bars = [{ name: "in the paper", ...r.published, y: r.published.value, colour: "var(--soft)" }, ...r.cases.map((c) => ({ name: each ? `ours, ${c.numbers}` : "ScaLERQEC", ...c, y: c.value, colour: INK[r.word] })), ...measured.flatMap((x) => x.cases.map((c) => ({ name: `choice ${x.choice + 1}`, ...c, y: c.value, colour: INK[x.word] })))].filter((x) => x.y > 0);
    const button = h("button", { class: "plain", style: "margin-top:14px", "aria-expanded": String(seen), text: seen ? "Hide the source" : "Show the source", onclick: () => { seen ? state.source.delete(r.i) : state.source.add(r.i); draw("numbers"); } });
    return h("div", { style: "border-left:2px solid var(--one);margin:4px 0 14px;padding:10px 0 6px 16px" }, h("div", { class: "row where" },
      h("div", {}, list([["The claim", r.claim], ["The measurement says", h("b", {}, icon(r.word), r.says)], r.more ? ["What it needs", r.more] : null, r.marked ? ["The mark *", `REFUTED with choice ${r.others.filter((x) => x.word === "REFUTED" && DATA.choices[x.choice].looked).map((x) => x.choice + 1).join(" and ")}, see the details`] : null,
        ...measured.map((x) => [`Choice ${x.choice + 1}`, [icon(x.word), `${x.word}: ${x.cases.map((c) => c.text).join("; ")}`]]),
        ...r.cases.flatMap((c) => [[each ? `Program, ${c.numbers}` : "The program", h("span", { class: "quote", style: "color:var(--ink)", text: c.program })], ["Measured", run(c)]]), ...r.group.facts.slice(1), alike ? ["", h("span", { class: "soft", text: `The last ${r.group.facts.length - 1} lines are those for ${about.for}. For the other numbers of this test they are alike.` })] : null]), r.group.source ? button : null),
      h("div", { class: "stack" }, bars.length > 1 ? h("div", {}, h("h3", { text: measured.length ? "This number, also with the other choices" : "This number" }), dots(bars, 1.02)) : null, [...new Set(r.cases.map((c) => c.picture))].filter((x) => x !== null).map((x) => picture(DATA.pictures[x])))),
      seen ? h("pre", { class: "code", style: "max-height:480px;overflow:auto;margin:14px 0 0", text: r.group.source }) : null);
  }

  function numbers() {
    const words = WORDS.filter(count), options = { all: `All ${rows.length}`, ...Object.fromEntries(words.map((w) => [w, `${w} ${count(w)}`])), ...(marked ? { marked: `CONFIRMED * ${marked}` } : {}) }, fits = (r) => state.word === "all" || (state.word === "marked" ? r.marked : r.word === state.word);
    const cards = kinds.map((kind) => {
      const list = kind.rows.filter(fits).map((r, i, all) => ({ ...r, head: !i || all[i - 1].group !== r.group })), out = [], sources = [...new Set(kind.rows.map((r) => r.source))], v = DATA.averages.find((x) => x.what === kind.what), plot = drawn(kind);
      let part = [], first = true;
      list.forEach((r, i) => { part.push(r); const last = i === list.length - 1; if (state.open.has(r.i) || last) { out.push(forest(kind, part, first, last)); part = []; first = false; } if (state.open.has(r.i)) out.push(inside(r)); });
      const help = [sources.length < 4 ? `${sources.join("; ")}.` : null, DATA.dates[kind.what] ? `${DATA.dates[kind.what]}.` : null, DATA.assumed[kind.what] ? `The errors in the paper: ${DATA.assumed[kind.what]}` : null, kind.rows.some((r) => r.group.written === "program") ? DATA.written.program : null].filter(Boolean).join(" ");
      return h("div", { class: "card", hidden: !list.length, style: plot && plot.className === "several" ? "grid-column:1/-1" : null }, h("h2", {}, v ? icon(v.word) : null, kind.what, help ? why("Where it is from", help) : null), plot,
        h("details", { open: !plot && kind.rows.length < 25, ontoggle: () => settle(root) }, h("summary", { text: list.length < kind.rows.length ? `${list.length} of ${plural(kind.rows.length, "number")}` : plural(kind.rows.length, "number") }), out));
    });
    const pick = (x) => { state.word = x; draw("numbers"); for (const one of root.querySelectorAll("#numbers .curves > .card > details")) one.open = x !== "all"; };
    return [h("div", { class: "bar", style: "margin:28px 0 12px" }, named("Every number", `${DATA.about} A line joins the published numbers, and the band around it is what they allow: their error, and the difference that the claim names. The points are ours, with their 95 % intervals. A row of a list opens to its program, its decoder and how it was measured.`.trim()),
      Object.keys(options).length > 2 ? choice("Which numbers", options, state.word, pick) : null, state.open.size ? h("button", { class: "plain", text: "Close all rows", onclick: () => { state.open.clear(); draw("numbers"); } }) : null),
      h("style", { text: ".curves{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));align-items:start}.curves>.card:has(>details[open]){grid-column:1/-1}.curves>[hidden]{display:none}" }), h("div", { class: "curves" }, cards)];
  }

  /* What the paper leaves open, and what the other way gives */
  function choices() {
    const points = (i) => kinds.map((kind) => ({ name: kind.what, base: "ours", points: kind.rows.flatMap((r) => r.others.filter((x) => x.choice === i).flatMap((x) => x.marks.map((m) => ({ y: m.y, word: x.word, name: full(r) })))) })).filter((x) => x.points.length).map((x) => ({ ...x, note: `${x.points.filter((p) => p.word === "REFUTED").length} of ${x.points.length} REFUTED` }));
    const lists = DATA.choices.map((_, i) => points(i)), all = lists.flat().flatMap((x) => x.points.map((p) => p.y)), scale = axis(all, all), when = (c) => (c.looked ? "Chosen after a look at the published numbers" : c.looked === null ? "Nobody wrote down whether it was chosen before or after a look at the published numbers" : "Chosen before the look at the published numbers");
    return DATA.choices.map((c, i) => h("div", { class: "card" }, named(`Choice ${i + 1}`, lists[i].length ? "The plot shows the number with the other way, divided by ours. A stroke is one number, a diamond one that would be REFUTED." : ""), h("p", { text: c.text }), h("p", { class: "soft", style: "margin:8px 0", text: `${when(c)}${c.about.length ? `. It matters for the ${c.about.join(" and the ")}` : ""}.` }), lists[i].length ? strips(lists[i], scale, `Choice ${i + 1}: the other way divided by ours`) : null));
  }

  function details() {
    const card = (title, texts) => (texts.length ? h("div", { class: "card" }, h("h3", { text: title }), texts.map(paragraph)) : null), items = (texts) => texts.map((text) => `- ${text}`), from = Object.groupBy(Object.entries(DATA.sources), ([, text]) => text);
    return more(h("style", { text: ".texts{columns:340px;column-gap:16px;margin-top:12px}.texts>.card{break-inside:avoid;margin-bottom:16px}" }), h("div", { class: "texts" }, card("The circuits, the noise and the decoder", DATA.told), card("In words", [DATA.differs.replaceAll("\n", " "), ...items(DATA.limits), ...items(DATA.together)].filter(Boolean)), choices(),
      card("How it was measured", [...DATA.errors, ...Object.entries(from).map(([text, some]) => `${some.length > 3 ? `${some[0][0]}, and ${some.length - 1} others` : some.map(([name]) => name).join("; ")}: ${text}`), ...DATA.notes])),
      programs(), h("div", { class: "card" }, table("All numbers", ["Program", "Which", "Number", "In the paper", "Source", "ScaLERQEC", "Word", "Shots", "Seed", "Time"], rows.map((r) => [r.group.name, r.name, r.what, r.published.text, r.source, r.ours, r.says, ...["how", "seed", "when"].map((k) => r.cases.map((c) => (c.when && c[k] !== null && String(c[k])) || "–").join("; "))]))));
  }

  /* What Lean says about the programs. A specification is written once for all sizes. */
  function programs() {
    const cell = (text, space = "normal") => h("td", { style: `text-align:left;vertical-align:top;white-space:${space}`, text }), said = (one, i) => (i && DATA.programs[i - 1].spec === one.spec ? "" : one.spec);
    return DATA.programs.length ? h("div", { class: "card" }, h("details", {}, h("summary", { text: "Programs and proofs" }), h("p", { class: "soft", style: "margin:8px 0", text: "For each curve or table, the smallest and the largest size, and the largest one that Lean has checked." }),
      h("div", { class: "wide" }, h("table", {}, h("thead", {}, h("tr", {}, ["Program", "The proof is about", "State", "Specification"].map((text) => h("th", { style: "text-align:left", text })))), h("tbody", {}, DATA.programs.map((one, i) => h("tr", {}, cell(one.program, "nowrap"), cell(one.covers), cell(one.status), h("td", { class: "quote", style: "text-align:left;vertical-align:top;white-space:pre", text: said(one, i) })))))))) : null;
  }

  document.title = `${DATA.paper}: ${DATA.title}`;
  root.classList.add("stacked");
  const draw = parts(root, { header, proofs: () => proofs_of(DATA.proved, rows.length), measured, together, numbers, details });
  draw();
  return draw;
};
