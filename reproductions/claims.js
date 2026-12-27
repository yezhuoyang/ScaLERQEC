/* The page of a paper: every published number with its error, ours with its error, and the word for it. A row opens to
   what was run. */
VIEWS.claims = (DATA, root) => {
  const WORDS = ["CONFIRMED", "REFUTED", "OPEN"], INK = { CONFIRMED: "var(--one)", REFUTED: "var(--bad)", OPEN: "var(--soft)" };
  const rows = DATA.rows.map((r, i) => {
    const p = r.published, of = (c, value) => (value > 0 && c.value !== null ? { ...c, y: c.value / value, low: c.low / value, high: c.high / value } : null);
    return { ...r, i, test: DATA.tests[r.test], says: r.word + (r.marked ? " *" : ""), marks: r.cases.map((c) => of(c, p.value)).filter(Boolean), band: p.value > 0 ? [p.low / p.value, p.high / p.value] : null,
      others: r.others.map((x) => ({ ...x, marks: x.cases.map((c, k) => of(c, r.cases[k] && r.cases[k].value)).filter(Boolean) })) };
  });
  const count = (word) => rows.filter((r) => r.word === word).length, marked = rows.filter((r) => r.marked).length, runs = rows.flatMap((r) => r.cases).filter((c) => c.when);
  const kinds = [...new Set(rows.map((r) => r.what))].map((what) => ({ what, rows: rows.filter((r) => r.what === what) })), state = { word: "all", open: new Set(), source: new Set() };
  const full = (r) => [r.test.name, r.name].filter(Boolean).join(", "), day = (when) => when.split(/[ ,]/)[0];

  /* A disc, a diamond or an open square: the word can be seen without its colour. The signs ✓ ○ ✗ are only for proofs. */
  function sign(word, x = 7, y = 7, r = 5) {
    const d = r + 1.5;
    if (word === "CONFIRMED") return s("circle", { cx: x, cy: y, r, fill: INK[word] });
    if (word === "REFUTED") return s("path", { d: `M${x} ${y - d}l${d} ${d}l${-d} ${d}l${-d} ${-d}z`, fill: INK[word] });
    return s("rect", { x: x - r + 1, y: y - r + 1, width: 2 * r - 2, height: 2 * r - 2, fill: "var(--surface)", stroke: INK.OPEN, "stroke-width": 2 });
  }
  const icon = (word) => s("svg", { viewBox: "0 0 14 14", style: "width:14px;height:14px;display:inline-block;vertical-align:-2px;margin-right:6px" }, sign(word));

  /* A logarithmic axis for ratios, around 1 */
  function axis(low, high) {
    const good = (list, y) => list.filter((x) => x > 0 && isFinite(x) && x > y / 30);
    let a = Math.min(0.999, ...good(low, 1)), b = Math.max(1.001, ...good(high, 1));
    const by = (b / a) ** 0.04; a /= by; b *= by;
    return { a, b, X: (left, right) => (y) => left + (Math.log(Math.min(b, Math.max(a, y)) / a) / Math.log(b / a)) * (right - left) };
  }
  const steps = (scale, room) => ticks(scale.a, scale.b, true, Math.max(4, Math.floor(room / 58)));

  /* Many ratios in one line for each kind of number: a stroke is one number, a diamond one that is REFUTED */
  function strips(list, scale, label) {
    const tall = 48;
    return fit((width) => {
      const X = scale.X(6, width - 6), height = tall * list.length + 18, svg = s("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
      for (const y of steps(scale, width)) svg.append(s("text", { x: Math.min(width - 14, Math.max(12, X(y))), y: height - 3, "text-anchor": "middle", text: plain(y) }));
      list.forEach((row, i) => {
        const top = tall * i, y = top + 32, most = Math.floor((width - wide(row.note || "") - 14) / 6.8);
        for (const x of steps(scale, width)) svg.append(s("line", { x1: X(x), x2: X(x), y1: top + 22, y2: top + 42, stroke: "var(--grid)" }));
        svg.append(s("line", { x1: X(1), x2: X(1), y1: top + 20, y2: top + 44, stroke: "var(--soft)" }), s("text", { x: 0, y: top + 12, style: "fill:var(--ink)", text: short(row.name, most) }), s("text", { x: width, y: top + 12, "text-anchor": "end", text: row.note || "" }));
        for (const p of row.points) svg.append(p.word === "REFUTED" ? sign(p.word, X(p.y), y, 3.5) : s("line", { x1: X(p.y), x2: X(p.y), y1: y - 7, y2: y + 7, stroke: INK[p.word], "stroke-width": 2, opacity: 0.6 }));
        if (row.middle) svg.append(s("line", { x1: X(row.middle.low), x2: X(row.middle.high), y1: y, y2: y, stroke: "var(--ink)", "stroke-width": 2.5 }), s("circle", { cx: X(row.middle.y), cy: y, r: 5, fill: "var(--ink)", stroke: "var(--surface)", "stroke-width": 1.5 }));
        const near = (e) => { const u = e.type === "focus" ? X(1) : ((e.clientX - svg.getBoundingClientRect().left) / svg.getBoundingClientRect().width) * width; return row.points.reduce((m, p) => (Math.abs(X(p.y) - u) < Math.abs(X(m.y) - u) ? p : m)); };
        const tell = (e) => { const p = near(e); showTip(e, [`${number(p.y, 4)} times ${row.base}`, p.name, p.word]); };
        svg.append(s("rect", { class: "mark", x: 0, y: top + 18, width, height: 28, fill: "transparent", tabindex: 0, "aria-label": `${row.name} ${row.note || ""}`, onpointermove: tell, onpointerleave: hideTip, onfocus: tell, onblur: hideTip }));
      });
      return svg;
    });
  }

  function header() {
    const refuted = rows.filter((r) => r.word === "REFUTED"), days = [...new Set(runs.map((c) => day(c.when)))].sort(), names = refuted.slice(0, 2).map((r) => `${full(r)}${r.marks[0] ? `: ${plain(r.marks[0].y)} times the published number` : ""}`);
    const span = days.length ? `Measured ${days[0]}${days.length > 1 ? ` to ${days.at(-1)}` : ""}` : "Nobody has measured it yet";
    return [heading(`${DATA.paper}, measured again`, `${DATA.paper}.json`, () => draw()), h("h2", { style: "margin-top:14px", text: DATA.title }), h("div", { class: "facts", text: `${DATA.authors}, ${DATA.journal}` }),
      h("div", { class: "hero" }, h("div", {}, h("div", { class: "soft", text: "Published numbers that are CONFIRMED" }), h("div", { class: "big", text: `${count("CONFIRMED")} of ${rows.length}` }), h("div", { class: "soft", text: `${span}, ScaLERQEC ${DATA.version}` })),
        h("div", { class: "tiles" }, tile([icon("REFUTED"), "REFUTED"], String(count("REFUTED")), names.length ? names.join("; ") + (refuted.length > 2 ? ", and more" : "") : "no number differs by more than both errors explain"),
          tile([icon("OPEN"), "OPEN"], String(count("OPEN")), count("OPEN") ? "more shots are needed, or a smaller error in the paper" : "every number has its word"),
          DATA.choices.some((c) => c.looked) ? tile([icon("CONFIRMED"), "CONFIRMED *"], String(marked), `would be REFUTED if we had chosen another way${DATA.choices.some((c) => c.looked && !c.measured) ? "; not every other way is measured yet" : ""}`) : null)),
      DATA.limits.length ? h("ul", { class: "card findings" }, DATA.limits.map((text) => h("li", { text }))) : null];
  }

  /* All numbers of a kind together */
  function together() {
    if (!DATA.averages.length) return null;
    const list = DATA.averages.map((v) => { const mine = kinds.find((k) => k.what === v.what).rows; return { name: v.what, base: "the published number", note: plural(v.count, "number"), middle: v.chance === null ? { y: v.ratio, low: v.ratio, high: v.ratio } : { ...v, y: v.ratio }, points: mine.flatMap((r) => r.marks.map((m) => ({ y: m.y, word: r.word, name: full(r) }))) }; });
    const all = list.flatMap((x) => [x.middle.low, x.middle.high, ...x.points.map((p) => p.y)]);
    return [h("h2", { text: "All numbers together" }), h("p", { class: "lead", text: "Ours divided by the published number. Small differences that all have the same sign are seen only here." }),
      h("div", { class: "card" }, strips(list, axis(all, all), "Ours divided by the published number, for all numbers"), key([[s("line", { x1: 7, x2: 7, y1: 1, y2: 13, stroke: INK.CONFIRMED, "stroke-width": 2 }), "one number"], count("REFUTED") ? [sign("REFUTED"), "one that is REFUTED"] : null, ["var(--ink)", "the average, with its 95 % interval if the paper gives errors", true]].filter(Boolean)), h("div", { style: "margin-top:16px" }, [...DATA.averages.map((v) => v.text), DATA.differs].filter(Boolean).map((text) => h("p", { style: "margin-top:8px;max-width:110ch", text }))))];
  }

  /* Rows of numbers, on the same axis for all rows of a kind. `cut` says where a row is open. */
  function forest(kind, list, first, last) {
    const own = kind.rows, longest = (f) => Math.max(...own.map((r) => wide(f(r))));
    const low = own.flatMap((r) => [...(r.band ? [r.band[0]] : []), ...r.marks.map((m) => m.low)]), high = own.flatMap((r) => [...(r.band ? [r.band[1]] : []), ...r.marks.map((m) => m.high)]), scale = axis(low, high);
    const name = longest((r) => r.name) + 14, theirs = Math.max(74, longest((r) => r.published.text)) + 18, ours = Math.max(70, longest((r) => r.ours)) + 18, word = 24 + longest((r) => r.says) * 1.06;
    return fit((width) => {
      const both = width - name - theirs - ours - word > 260, two = width - name - word < 260, left = two ? 4 : name + (both ? theirs + ours : 0), right = two ? width - 4 : width - word - 14;
      const X = scale.X(left, right), top = first ? 34 : 0, foot = last ? 22 : 2, tall = two ? 46 : 26, at = [], stops = steps(scale, right - left);
      let y = top, test = null;
      for (const r of list) { if (r.head) { at.push({ r, y, head: true }); y += 32; } at.push({ r, y }); y += tall; }
      const height = y + foot, svg = s("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `Ours divided by the published number: ${kind.what}` });
      const line = (x, from, to, colour) => svg.append(s("line", { x1: X(x), x2: X(x), y1: from, y2: to, stroke: colour }));
      if (first) { if (both) svg.append(s("text", { x: name, y: 12, text: "In the paper" }), s("text", { x: name + theirs, y: 12, text: "ScaLERQEC" })); svg.append(s("text", { x: (left + right) / 2, y: 12, "text-anchor": "middle", text: "ours / published" })); }
      for (const [show, h0] of [[first, 28], [last, height - 4]]) if (show) for (const x of stops) svg.append(s("text", { x: Math.min(width - 12, Math.max(12, X(x))), y: h0, "text-anchor": "middle", text: plain(x) }));
      for (const { r, y, head } of at) {
        if (head) { const label = r.test.name, room = Math.floor((width - 7.6 * label.length - 14) / 6.4); svg.append(s("line", { x1: 0, x2: width, y1: y + 3, y2: y + 3, stroke: "var(--grid)" }), s("text", { x: 0, y: y + 21, class: "strong", "font-size": 13, text: label }), s("text", { x: 7.6 * label.length + 14, y: y + 21, text: short(r.test.head.replace(/^.*? ≔ /, ""), room) })); continue; }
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

  /* The code with its checks, as on the page of a diagnosis */
  function picture(code) {
    const paint = (role) => ({ "X check": "var(--seven)", "Z check": "var(--six)", check: "var(--seven)" })[role], map = lattice(code), n = (what) => code.qubits.filter((q) => q.role === what).length;
    return h("div", {}, h("h3", { text: `The code: ${plural(n("data"), "qubit")}, ${plural(code.qubits.length - n("data"), "check")}` }), map.qubitMap({ values: () => null, paint: (q) => paint(q.role), tipOf: (q) => [`${q.role} ${q.id}`], tall: 300 })[0],
      h("div", { class: "key" }, map.roleKey((role) => ({ fill: paint(role) || "var(--empty)", stroke: "var(--axis)", "stroke-width": 0.12 }))));
  }

  /* What was run for one number */
  function inside(r) {
    const list = (some) => h("div", { style: "display:grid;grid-template-columns:minmax(84px,max-content) minmax(0,1fr);gap:7px 16px;align-content:start;font-size:13px" }, some.filter((x) => x && x[1]).map(([title, text]) => [h("span", { class: "soft", text: title }), h("span", { style: "overflow-wrap:anywhere" }, text)]));
    const about = Object.fromEntries(r.test.facts), each = r.cases.length > 1, time = (c) => (c.seconds >= 1 ? `, ${c.seconds < 100 ? plain(c.seconds) : c.seconds.toFixed(0)} seconds` : ""), run = (c) => (c.when ? `${c.how || "The number of shots was not recorded"}${time(c)}, seed ${c.seed}, ${c.when}${c.runs > 1 ? `. This is run ${c.runs}` : ""}` : "not measured yet");
    const seen = state.source.has(r.i), measured = r.others.filter((x) => x.cases.some((c) => c.value !== null)), alike = r.test.facts.length > 1 && about.for && r.cases.some((c) => c.numbers !== about.for);
    const bars = [{ name: "in the paper", ...r.published, y: r.published.value, colour: "var(--soft)" }, ...r.cases.map((c) => ({ name: each ? `ours, ${c.numbers}` : "ScaLERQEC", ...c, y: c.value, colour: INK[r.word] })), ...measured.flatMap((x) => x.cases.map((c) => ({ name: `choice ${x.choice + 1}`, ...c, y: c.value, colour: INK[x.word] })))].filter((x) => x.y > 0);
    const button = h("button", { class: "plain", style: "margin-top:14px", "aria-expanded": String(seen), text: seen ? "Hide the source" : "Show the source", onclick: () => { seen ? state.source.delete(r.i) : state.source.add(r.i); draw("numbers"); } });
    return h("div", { style: "border-left:2px solid var(--one);margin:4px 0 14px;padding:10px 0 6px 16px" }, h("div", { class: "row where" },
      h("div", {}, list([["The claim", r.claim], ["Its word", h("b", {}, icon(r.word), r.says)], r.more ? ["What it needs", r.more] : null, r.marked ? ["The mark *", `REFUTED with choice ${r.others.filter((x) => x.word === "REFUTED" && DATA.choices[x.choice].looked).map((x) => x.choice + 1).join(" and ")}, see below`] : null,
        ...measured.map((x) => [`Choice ${x.choice + 1}`, [icon(x.word), `${x.word}: ${x.cases.map((c) => c.text).join("; ")}`]]),
        ...r.cases.flatMap((c) => [[each ? `Program, ${c.numbers}` : "The program", h("span", { class: "quote", style: "color:var(--ink)", text: c.program })], ["Measured", run(c)]]), ...r.test.facts.slice(1), alike ? ["", h("span", { class: "soft", text: `The last ${r.test.facts.length - 1} lines are those for ${about.for}. For the other numbers of this test they are alike.` })] : null]), r.test.source ? button : null),
      h("div", { class: "stack" }, bars.length > 1 ? h("div", {}, h("h3", { text: measured.length ? "This number, also with the other choices" : "This number" }), dots(bars, 1.02)) : null, [...new Set(r.cases.map((c) => c.picture))].filter((x) => x !== null).map((x) => picture(DATA.pictures[x])))),
      seen ? h("pre", { class: "code", style: "max-height:480px;overflow:auto;margin:14px 0 0", text: r.test.source }) : null);
  }

  function numbers() {
    const words = WORDS.filter(count), options = { all: `All ${rows.length}`, ...Object.fromEntries(words.map((w) => [w, `${w} ${count(w)}`])), ...(marked ? { marked: `CONFIRMED * ${marked}` } : {}) }, fits = (r) => state.word === "all" || (state.word === "marked" ? r.marked : r.word === state.word);
    const cards = kinds.map((kind) => {
      const list = kind.rows.filter(fits).map((r, i, all) => ({ ...r, head: !i || all[i - 1].test !== r.test })), out = [], sources = [...new Set(kind.rows.map((r) => r.source))];
      if (!list.length) return null;
      let part = [], first = true;
      list.forEach((r, i) => { part.push(r); const last = i === list.length - 1; if (state.open.has(r.i) || last) { out.push(forest(kind, part, first, last)); part = []; first = false; } if (state.open.has(r.i)) out.push(inside(r)); });
      return h("div", { class: "card" }, h("h3", { style: "padding-right:52px;font-weight:500" }, kind.what, h("span", { class: "soft", style: "font-weight:400", text: sources.length < 3 ? `   ${sources.join("; ")}` : "" })), out);
    });
    return [h("h2", { text: "Every number" }), h("p", { class: "lead", text: `${DATA.about} A row opens to its program, its noise, its decoder and how it was measured.` }),
      h("div", { class: "bar" }, Object.keys(options).length > 2 ? choice("Which numbers", options, state.word, (x) => { state.word = x; draw("numbers"); }) : null, h("button", { class: "plain", text: "Close all rows", disabled: !state.open.size, onclick: () => { state.open.clear(); draw("numbers"); } })),
      key([[s("rect", { x: 0, y: 2, width: 14, height: 10, rx: 2, fill: "var(--soft)", opacity: 0.25 }), "what the published number allows: its error, and the difference that the claim names"], ["var(--one)", "our 95 % interval"], ...words.map((w) => [sign(w), w])]), h("div", { class: "stack", style: "margin-top:14px" }, cards)];
  }

  /* What the paper leaves open, and what the other way gives */
  function choices() {
    if (!DATA.choices.length) return null;
    const points = (i) => kinds.map((kind) => ({ name: kind.what, base: "ours", points: kind.rows.flatMap((r) => r.others.filter((x) => x.choice === i).flatMap((x) => x.marks.map((m) => ({ y: m.y, word: x.word, name: full(r) })))) })).filter((x) => x.points.length).map((x) => ({ ...x, note: `${x.points.filter((p) => p.word === "REFUTED").length} of ${x.points.length} REFUTED` }));
    const lists = DATA.choices.map((_, i) => points(i)), all = lists.flat().flatMap((x) => x.points.map((p) => p.y)), scale = axis(all, all);
    return [h("h2", { text: "What the paper leaves open" }), h("p", { class: "lead", text: "What was chosen here, and what the other way gives. The plots show the number with the other way, divided by ours: a stroke is one number, a diamond one that would be REFUTED." }),
      h("div", { class: "stack" }, DATA.choices.map((c, i) => h("div", { class: "card" }, h("div", { class: lists[i].length ? "row how" : null }, h("div", {}, h("h3", { text: `Choice ${i + 1}` }), h("p", { text: c.text }), h("p", { class: "soft", style: "margin-top:8px", text: `${c.looked ? "Chosen after a look at the published numbers" : "Chosen before the look at the published numbers"}${c.about.length ? `. It matters for the ${c.about.join(" and the ")}` : ""}.` })), lists[i].length ? strips(lists[i], scale, `Choice ${i + 1}: the other way divided by ours`) : null))))];
  }

  const measured = () => [h("h2", { text: "How it was measured" }), h("div", { class: "card" }, [DATA.errors, ...DATA.notes].map((text) => h("p", { style: "margin-bottom:10px", text })),
    table("All numbers", ["Test", "Which", "Number", "In the paper", "Source", "ScaLERQEC", "Word", "Shots", "Seed", "Time"], rows.map((r) => [r.test.name, r.name, r.what, r.published.text, r.source, r.ours, r.says, ...["how", "seed", "when"].map((k) => r.cases.map((c) => (c.when ? c[k] : "") || "–").join("; "))])))];

  document.title = `${DATA.paper}: ${DATA.counts}`;
  const draw = parts(root, { header, together, numbers, choices, measured });
  draw();
  return draw;
};
