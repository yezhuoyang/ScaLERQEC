/* Pictures of programs, codes, decoders and graphs. The mouse on a part lights all that it touches, in every picture and in
   the text. A click on a qubit, a star or an edge makes an error. What a part is, and what it touches, is written on it:
   see scalerqec/diagrams/_links.py */
VIEWS.diagram = (DATA, root) => {
  if (DATA.family) { // a program or a code with an open number: one member at a time
    const stage = h("div"), buttons = DATA.family.map((one, i) => h("button", { class: one.label.startsWith("✓") ? "plain good" : "plain", text: one.label, onclick: () => choose(i) }));
    const choose = (i) => {
      buttons.forEach((b, j) => b.setAttribute("aria-pressed", i === j));
      const place = h("div"); stage.replaceChildren(place); VIEWS.diagram({ ...DATA.family[i], style: DATA.style }, place);
    };
    root.replaceChildren(h("div", { class: "family" }, h("b", { text: DATA.title }), ...buttons), stage); choose(Math.max(0, DATA.family.findIndex((one) => one.label.endsWith("= 3"))));
    return () => {};
  }
  const page = document.documentElement, frame = (() => { try { return window.frameElement; } catch { return null; } })();
  const outer = frame && frame.ownerDocument.body, light = outer && outer.dataset.jpThemeLight;
  if (light) page.dataset.theme = light === "false" ? "dark" : "light";
  else if (outer && outer.classList.contains("vscode-dark")) page.dataset.theme = "dark";
  else if (!page.dataset.theme) page.dataset.theme = dark() ? "dark" : "light";
  document.body.classList.add("bare");

  /* The page */
  const PLAY = DATA.play, CODES = DATA.codes, SAME = DATA.same || {}, split = (text) => (text ? text.split(";").flatMap((x) => (SAME[x] ? [x, SAME[x]] : [x])) : []);
  /* The letters of an error, and the qubits of the codes that they are on. A circuit says what is left of it at the end */
  const letters = (e) => { const hit = /^([XYZ]+)\(([^)]*)\)/.exec(e.end === undefined ? e.name : e.end); return hit ? hit[2].split(", ").map((x, i) => [SAME[x] || x, hit[1][i]]) : []; };
  const html = (text) => { const t = document.createElement("template"); t.innerHTML = text; return t.content; };
  const bar = h("div", { class: "happens" });
  const boxes = new Map(DATA.parts.map((p) => {
    const lines = p.text.length ? h("div", { class: "listing" }) : null; if (lines) lines.append(html(p.text.join("")));
    const picture = h("div", { class: "picture" }); picture.append(html(p.svg));
    const close = h("button", { class: "plain", text: "Close", onclick: () => { box.hidden = true; } });
    const box = h("section", { class: `part ${p.kind}`, hidden: p.folded }, p.kind === "circuit" ? h("div", { class: "name" }, h("span", { text: p.title }), p.folded ? close : null) : null,
      h("div", { class: "beside" }, picture, lines ? h("details", { open: p.text.length <= 16 }, h("summary", { text: "The same as a program" }), lines) : null),
      p.notes.length ? h("div", { class: "notes" }, p.notes.map((text) => h("span", { text }))) : null);
    return [p.name, box];
  }));
  root.className = "diagram"; root.replaceChildren(h("style", { text: DATA.style }), bar, ...boxes.values());
  /* What answers a click is near the circuit: the code and the graph, and then the cards of the noise. The text waits if there is no room beside the circuit */
  const near = DATA.parts.filter((p) => !p.folded && /^(code|graph)$/.test(p.kind)).map((p) => boxes.get(p.name));
  for (const p of DATA.parts) if (p.cards) { const cards = h("section", { class: "part circuit" }); cards.append(html(p.cards)); (p.kind === "code" ? boxes.get(p.name) : near.at(-1) || boxes.get(p.name)).after(cards); }
  if (near.length) for (const [i, p] of DATA.parts.entries()) { const text = boxes.get(p.name).querySelector("details"); if (!i && text && text.offsetTop > text.previousSibling.offsetTop + 20) text.open = false; }

  /* A decoder that the page can run stands beside the graph, with its own text */
  const WATCH = DATA.watch, graph = WATCH && boxes.get(DATA.parts.find((p) => p.kind === "graph").name), program = WATCH && boxes.get(WATCH.part), its = program && program.querySelector(".listing");
  const text = WATCH && WATCH.text ? h("div") : its && its.cloneNode(true); if (WATCH && WATCH.text) text.append(html(WATCH.text.join(""))); if (text) { text.className = "rows"; graph.querySelector(".beside").append(text); }

  /* What belongs together */
  const things = [...root.querySelectorAll("[data-is],[data-of]")].map((node) => ({ node, is: split(node.dataset.is), of: split(node.dataset.of) }));
  const made = new Map(things.map((t) => [t.node, t])), byIs = new Map(), byOf = new Map();
  const put = (map, name, t) => { if (!map.has(name)) map.set(name, []); map.get(name).push(t); };
  if (PLAY) { // an error touches what it flips
    const flips = new Map(); for (const e of PLAY.errors) for (const name of [e.name, `E(${e.on})`]) flips.set(name, [...(flips.get(name) || []), ...e.d.map((i) => PLAY.detectors[i])]);
    for (const t of things) t.of.push(...new Set(t.is.flatMap((name) => flips.get(name) || [])));
  }
  for (const t of things) { t.is.forEach((x) => put(byIs, x, t)); t.of.forEach((x) => put(byOf, x, t)); }
  for (const node of root.querySelectorAll(".dg title")) { const at = node.parentNode; if (at.tagName !== "svg") at.dataset.tip = node.textContent; node.remove(); }

  const watch = WATCH ? watchDecoder(WATCH, PLAY, root, graph.querySelector(".picture"), text) : null;
  if (watch) { graph.classList.add("wide"); graph.querySelector(".beside").append(watch.panel); }

  let lit = [];
  const dim = (on, svgs) => svgs.forEach((x) => x.classList.toggle("on", on));
  function off() { for (const t of lit) t.node.classList.remove("lit"); dim(false, root.querySelectorAll(".dg.on")); lit = []; FIELDS.forEach((f) => f.hot(null)); hideTip(); }
  function show(t) {
    off();
    const some = new Set([t]);
    for (const x of t.is) { (byIs.get(x) || []).forEach((y) => some.add(y)); (byOf.get(x) || []).forEach((y) => some.add(y)); }
    for (const x of t.of) (byIs.get(x) || []).forEach((y) => some.add(y));
    lit = [...some].filter((x) => x.node); lit.forEach((x) => x.node.classList.add("lit"));
    dim(true, new Set(lit.filter((x) => x.node.matches("g")).map((x) => x.node.ownerSVGElement)));
    FIELDS.forEach((f) => f.hot(t));
  }

  /* Codes: qubits, checks and errors are drawn over the picture, so this is as fast for thousands of qubits */
  const NEXT = { XX: "", YY: "", ZZ: "", XY: "Z", YX: "Z", XZ: "Y", ZX: "Y", YZ: "X", ZY: "X" };
  const times = (a, b) => (!a ? b : !b ? a : NEXT[a + b]);
  const letterOf = (word, i) => (word[1].length === 1 ? word[1] : word[1][i]);
  const spelled = (word, most = 8) => { const all = word[0].map((q, i) => `${letterOf(word, i)}[${q}]`); return (all.length > most ? [...all.slice(0, most - 1), "…"] : all).join("·"); };
  for (const [name, C] of Object.entries(CODES)) {
    C.name = name; C.touch = Array.from({ length: C.n }, () => []);
    C.checks.forEach((word, i) => word[0].forEach((q) => C.touch[q].push(i)));
    C.qubit = new RegExp(`^${name}\\[(\\d+)\\]$`); C.check = new RegExp(`^S\\[(\\d+)\\]\\(${name}\\)$`);
    C.near = (q, to) => { let [x, y] = C.at[q]; if (C.around.length) { const [a, b] = C.around; x += a * Math.round((to[0] - x) / a); y += b * Math.round((to[1] - y) / b); } return [x, y]; };
    C.points = (i) => { const [qs] = C.checks[i], to = C.sites[i] || C.at[qs[0]]; return qs.map((q) => C.near(q, to)); };
    /* The checks and the logical operators that change their sign with these errors */
    C.flipped = (E) => {
      const odd = new Set(), differs = (word) => word[0].filter((q, i) => E.has(q) && E.get(q) !== letterOf(word, i)).length % 2 === 1;
      for (const i of new Set([...E.keys()].flatMap((q) => C.touch[q]))) if (differs(C.checks[i])) odd.add(i);
      const at = (i) => (C.k > 1 ? `[${i}]` : "");
      return [odd, ["X", "Z"].flatMap((bar) => C[bar].flatMap((word, i) => (differs(word) ? [`${bar}̄${at(i)}`] : [])))];
    };
  }
  const hull = (points) => { // the corners of a face, in the order around its middle
    const mx = sum(points.map((p) => p[0])) / points.length, my = sum(points.map((p) => p[1])) / points.length;
    return [...points].sort((a, b) => Math.atan2(a[1] - my, a[0] - mx) - Math.atan2(b[1] - my, b[0] - mx));
  };
  const burst = (x, y, r) => Array.from({ length: 22 }, (_, i) => { const a = (Math.PI * i) / 11, k = i % 2 ? 0.66 * r : r; return `${x + k * Math.sin(a)},${y - k * Math.cos(a)}`; }).join(" ");
  const variable = (letter) => `var(--${letter.toLowerCase()})`;

  class Field {
    constructor(node) {
      const C = (this.C = CODES[node.dataset.code]), P = (this.P = C.panels[node.dataset.panel]), field = node.querySelector(".field");
      Object.assign(this, { node, field, title: node.querySelector("text") });
      const [w, d] = C.size, inside = () => (C.around.length ? s("svg", { width: w, height: d, viewBox: `0 0 ${w} ${d}` }) : s("g"));
      this.op = field.appendChild(inside()); this.always = field.appendChild(inside()); this.over = field.appendChild(inside());
      const hit = s("rect", { width: w, height: d, fill: "transparent", class: "hit" }), at = (e) => { const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(field.getScreenCTM().inverse()); return this.pick(p.x, p.y); };
      hit.addEventListener("pointermove", (e) => { const t = at(e); if (!t) { if (this.now) off(); this.now = null; return; } if (!this.now || t.is[0] !== this.now.is[0]) show((this.now = t)); showTip(e, this.says(t)); });
      hit.addEventListener("pointerleave", () => { this.now = null; off(); });
      hit.addEventListener("click", (e) => { const t = at(e); if (t && t.qubit !== undefined) { clicked(C, t.qubit); showTip(e, this.says(t)); } });
      field.append(hit);
      const every = C[P.name[0]] || [];
      if (P.name[0] !== "S" && every.length > 1) { // the same picture for each logical qubit
        this.i = Number(/\[(\d+)\]/.exec(P.name)[1]);
        const step = (by) => s("text", { class: "turn", "text-anchor": "middle", y: 14, text: by > 0 ? "›" : "‹", onclick: () => this.choose((this.i + by + every.length) % every.length) });
        this.turns = [step(-1), step(1)]; node.append(...this.turns); this.place();
      }
    }
    place() { const x = this.title.getBBox().width; this.turns.forEach((t, i) => t.setAttribute("x", x + 16 + 20 * i)); }
    choose(i) {
      this.i = i; const word = this.C[this.P.name[0]][i], bar = `${this.P.name[0]}̄[${i}]`;
      this.P = { ...this.P, name: bar, letters: Object.fromEntries(word[0].map((q, j) => [q, letterOf(word, j)])) };
      this.title.replaceChildren(s("tspan", { class: this.P.name[0], text: bar }), ` = ${spelled(word, 6)}`); this.place();
      this.node.querySelectorAll(".op").forEach((x) => { x.style.display = "none"; });
      this.op.replaceChildren(...word[0].map((q, j) => this.square(q, letterOf(word, j))));
    }
    get r() { return this.C.r; }
    square(q, letter, at = this.C.at[q]) {
      const r = Math.max(this.r, 3), [x, y] = at;
      return s("g", {}, s("rect", { x: x - r, y: y - r, width: 2 * r, height: 2 * r, rx: 0.4 * r, style: `fill:${variable(letter)}` }), r > 7 ? s("text", { class: "b", x, y: y + 4.5, "text-anchor": "middle", style: "fill:var(--on)", text: letter }) : null);
    }
    star(q, letter) {
      const r = Math.max(1.45 * this.r, 7), [x, y] = this.C.at[q];
      return s("g", {}, s("polygon", { points: burst(x, y, r), style: "fill:var(--noisefill);stroke:var(--noise);stroke-width:1.6" }), r > 9 ? s("text", { class: `b ${letter}`, x, y: y + 4.3, "text-anchor": "middle", style: "font-size:12px", text: letter }) : null);
    }
    /* A check: its face, or lines to its qubits. `on` is for one with the value −1 */
    check(i, on) {
      if (this.C.ring) return null;
      const C = this.C, word = C.checks[i], points = C.points(i), out = s("g"), one = word[1].length === 1 ? variable(word[1]) : "var(--soft)", color = on ? "var(--measure)" : one;
      const moves = C.around.length ? [-1, 0, 1].flatMap((a) => [-1, 0, 1].map((b) => [a * C.around[0], b * C.around[1]])) : [[0, 0]];
      for (const [dx, dy] of moves) {
        const p = points.map(([x, y]) => [x + dx, y + dy]);
        if (C.local) out.append(s("path", { d: `M${(p.length > 2 ? hull(p) : p).map((x) => x.join(" ")).join("L")}Z`, "stroke-linejoin": "round", "stroke-linecap": "round",
          style: `fill:${color};stroke:${color};opacity:${on ? 0.6 : 0.5};stroke-width:${p.length > 2 ? 3 : (C.flat ? 3 : 1.7) * this.r}` }));
        else {
          const [a, b] = [C.sites[i][0] + dx, C.sites[i][1] + dy], m = Math.max(0.75 * this.r, 4.5);
          p.forEach(([x, y], j) => out.append(s("path", { d: `M${a} ${b}L${x} ${y}`, style: `stroke:${on ? color : variable(letterOf(word, j))};stroke-width:${on ? 1.1 : 1.8};stroke-opacity:${on ? 0.5 : 0.9}` })));
          out.append(s("rect", { x: a - m, y: b - m, width: 2 * m, height: 2 * m, transform: `rotate(45 ${a} ${b})`, style: `fill:${on ? color : "var(--paper)"};stroke:${color};stroke-width:2` }));
        }
      }
      return out;
    }
    pick(x, y) {
      const C = this.C, far = Math.max(1.5 * this.r, Math.min(9, 0.45 * C.step)); let best = far * far, q = -1, i = -1;
      C.at.forEach(([a, b], j) => { const d = (a - x) ** 2 + (b - y) ** 2; if (d < best) { best = d; q = j; } });
      if (!C.ring) C.sites.forEach(([a, b], j) => { const d = (a - x) ** 2 + (b - y) ** 2; if (d < best) { best = d; i = j; } });
      if (i >= 0) return this.asCheck([i]);
      if (q >= 0) return { is: [`${C.name}[${q}]`], of: [C.name], qubit: q };
      if (!C.local) return null;
      const inside = (p) => p.some(([a, b], j) => { const [c, d] = p[(j + 1) % p.length]; return (c - a) * (y - b) - (d - b) * (x - a) < 0; }) === false;
      const found = C.checks.flatMap((_, j) => (C.checks[j][0].length > 2 && inside(hull(C.points(j))) ? [j] : []));
      return found.length ? this.asCheck(found) : null;
    }
    asCheck(some) { const C = this.C; return { is: some.map((i) => `S[${i}](${C.name})`), of: [C.name, ...new Set(some.flatMap((i) => C.checks[i][0].map((q) => `${C.name}[${q}]`)))], checks: some }; }
    says(t) {
      const C = this.C;
      if (t.checks) return [t.checks.map((i) => `S[${i}]`).join(", "), ...t.checks.map((i) => spelled(C.checks[i], 9)), ...t.checks.filter((i) => C.odd && C.odd.has(i)).map((i) => `S[${i}] = −1`)];
      const some = C.touch[t.qubit], letter = this.P.letters[t.qubit], error = C.E && C.E.get(t.qubit);
      return [t.is[0], letter ? `${this.P.name} has ${letter} here` : "", `in ${plural(some.length, "check")}: ${some.slice(0, 6).map((i) => `S[${i}]`).join(", ")}${some.length > 6 ? ", …" : ""}`, error ? `error: ${error}` : "click: an error here"];
    }
    /* What the mouse is on */
    hot(t) {
      const C = this.C, out = []; let named = false;
      if (t) {
        const qubits = new Set(), checks = new Set(), errors = [];
        const all = (x) => x === C.name;
        for (const x of [...t.is, ...t.of]) { const q = C.qubit.exec(x), c = C.check.exec(x); if (q) qubits.add(Number(q[1])); if (c) checks.add(Number(c[1])); }
        for (const x of t.is) { const q = C.qubit.exec(x), e = /^([XYZ]+)\((.*)\)$/.exec(x); if (q) C.touch[q[1]].forEach((i) => checks.add(i));
          if (e) e[2].split(", ").forEach((name, i) => { const on = C.qubit.exec(name); if (on) errors.push([Number(on[1]), e[1][i]]); }); }
        if (C.ring) checks.forEach((i) => { if (this.P.name === `S[${i}]`) named = true; }); // each check has a picture of its own
        named = named || this.P.name && t.is.some((x) => x === `${this.P.name}(${C.name})` || x === `way ${this.P.name}(${C.name})`);
        if (errors.length === 1) { const [odd] = C.flipped(new Map(errors)); checks.clear(); if (C.ring) odd.forEach((i) => { if (this.P.name === `S[${i}]`) named = true; }); out.push(...[...odd].map((i) => this.check(i, true))); }
        else out.push(...[...checks].slice(0, 40).map((i) => this.check(i, C.odd && C.odd.has(i))));
        const one = checks.size === 1 ? C.checks[[...checks][0]] : null;
        for (const q of [...qubits].slice(0, 400)) {
          if (errors.length === 1 && errors[0][0] === q) { out.push(this.star(q, errors[0][1])); continue; }
          const [x, y] = C.at[q], j = one && t.checks ? one[0].indexOf(q) : -1, letter = j >= 0 ? letterOf(one, j) : this.P.letters[q];
          out.push(letter ? this.square(q, letter) : null, s("circle", { cx: x, cy: y, r: Math.max(1.25 * this.r, 4.5), style: "fill:none;stroke:var(--ink);stroke-width:2" }));
        }
        if (!out.length && t.is.some(all)) out.push(null);
      }
      this.field.classList.toggle("on", out.some(Boolean)); this.node.classList.toggle("lit", Boolean(named)); this.over.replaceChildren(...out.filter(Boolean));
    }
    /* What has happened */
    happened() { const C = this.C; if (Object.keys(this.P.errors).length) return; /* it has its own ones */
      if (C.ring) { const i = /^S\[(\d+)\]$/.exec(this.P.name); this.node.classList.toggle("minus", Boolean(i && C.odd && C.odd.has(Number(i[1])))); }
      this.always.replaceChildren(...(C.E ? [...[...C.odd].map((i) => this.check(i, true)), ...[...C.E].map(([q, letter]) => this.star(q, letter))].filter(Boolean) : [])); this.field.classList.toggle("play", Boolean(C.E && C.E.size)); }
  }
  const FIELDS = [...root.querySelectorAll(".panel")].map((node) => new Field(node));

  /* Errors: one of the theorem's, or any on the qubits of a code */
  let watched = null; const chosen = new Map(), free = !PLAY; // where it is ↦ the error
  const turn = (key, some) => { const now = chosen.get(key), i = now ? some.indexOf(now) : -1; if (i + 1 < some.length) chosen.set(key, some[i + 1]); else chosen.delete(key); happened(); };
  const FREE = new Map();
  function clicked(C, q) {
    const on = `${C.name}[${q}]`;
    if (free) { if (!FREE.has(on)) FREE.set(on, [..."XYZ"].map((letter) => ({ name: `${letter}(${on})`, on, d: [], v: [] }))); return turn(on, FREE.get(on)); }
    let some = PLAY.errors.filter((e) => e.on === on);
    if (!some.length) { // the first place in the circuit with an error on this qubit alone
      const alone = PLAY.errors.filter((e) => { const hit = /^[XYZ]\((\d+)\)/.exec(e.name); return hit && SAME[hit[1]] === on; });
      some = alone.filter((e) => e.on === alone[0].on && e.name.split(" in turn")[1] === alone[0].name.split(" in turn")[1]);
    }
    if (some.length) turn(some[0].on, some);
  }
  const xor = (lists, start = []) => { const out = new Set(start); for (const x of lists.flat()) if (!out.delete(x)) out.add(x); return [...out].sort((a, b) => a - b); };
  const chip = (kind, ...text) => h("span", { class: `step ${kind}` }, ...text), arrow = () => h("span", { class: "to", text: "→" });
  const count = (list, one, most = 6) => (list.length <= most ? list.join(", ") : `${list.length} ${one}`);

  function happened() {
    const some = [...chosen.values()], names = some.map((e) => e.name);
    for (const C of Object.values(CODES)) {
      const E = new Map();
      for (const e of some) for (const [name, letter] of letters(e)) { const on = C.qubit.exec(name); if (on) E.set(Number(on[1]), times(E.get(Number(on[1])), letter)); }
      for (const [q, letter] of E) if (!letter) E.delete(q);
      C.E = E; [C.odd, C.flips] = C.flipped(E);
    }
    FIELDS.forEach((f) => f.happened());
    const d = PLAY ? xor(some.map((e) => e.d), PLAY.begin) : [], v = PLAY ? xor(some.map((e) => e.v)) : [];
    const minus = new Set(d.map((i) => PLAY.detectors[i])), on = new Set(some.map((e) => `E(${e.on})`)), there = new Set(some.flatMap((e) => (e.parts || [[e.d, e.v]]).map(([a, b]) => `${a.join()};${b.join()}`)));
    for (const node of root.querySelectorAll(".dg .d")) node.classList.toggle("minus", minus.has(split(node.dataset.is)[0]));
    for (const node of root.querySelectorAll(".dg .star")) node.classList.toggle("there", split(node.dataset.is).some((x) => on.has(x)));
    for (const node of root.querySelectorAll(".dg .e")) node.classList.toggle("there", there.has(`${node.dataset.flips}`));
    if (watch && `${d}` !== watched) { watched = `${d}`; watch.set(d); }
    if (!some.length) return bar.replaceChildren(h("span", { class: "soft", text: hint }));
    const row = [chip("error", `✹ ${names.length < 6 ? names.join(" · ") : plural(names.length, "error")}`), arrow()];
    if (PLAY) {
      const bits = PLAY.detectors.length <= 24 && PLAY.reads ? `${PLAY.reads} = ${PLAY.detectors.map((_, i) => (d.includes(i) ? 1 : 0)).join("")}` : d.length ? `${count(d.map((i) => PLAY.detectors[i]), "detectors")} flipped` : "no detector is flipped";
      row.push(chip("result", bits), arrow());
      if (PLAY.decoder) {
        const key = d.join(), ran = watch ? watch.answer() : undefined, a = ran === undefined ? PLAY.answers[key] : ran, known = a !== undefined, text = (x) => (x === null ? "⊥" : PLAY.values.length === 1 ? x : PLAY.values.map((_, i) => (x >> i) & 1).join(""));
        row.push(chip("decoder", known ? `${PLAY.decoder} says ${PLAY.answer} = ${text(a)}` : `${PLAY.decoder} was not run for this`));
        if (known) { const left = v.reduce((x, i) => x ^ (1 << i), 0) ^ (a || 0), yes = a === null ? PLAY.none : PLAY.happens ? PLAY.happens[left] : left !== 0; row.push(arrow(), chip(yes ? "bad" : "good", yes ? `${PLAY.event} happens` : `repaired: ${PLAY.event} does not happen`)); }
      } else row.push(chip(v.length ? "bad" : "good", v.length ? `${v.map((i) => PLAY.values[i]).join(", ")} flipped` : `${PLAY.values.join(", ")} not flipped`));
    } else for (const C of Object.values(CODES)) if (C.E.size) {
      const odd = [...C.odd].sort((a, b) => a - b), all = C.X.length === C.k && C.Z.length === C.k;
      row.push(chip("result", odd.length ? `${count(odd.map((i) => `S[${i}]`), "checks")} = −1` : "every check is 1"));
      if (!odd.length) row.push(arrow(), C.flips.length ? chip("bad", `a logical error: it flips ${count(C.flips, "logical operators")}`) : chip("good", all ? "nothing changes: it is a product of checks" : "it flips none of the logical operators here"));
    }
    bar.replaceChildren(...row, h("button", { class: "plain", text: "Clear", onclick: () => { chosen.clear(); happened(); } }));
  }
  const known = new Set(PLAY ? PLAY.errors.map((x) => `E(${x.on})`) : []), stars = [...root.querySelectorAll(".star")].some((x) => split(x.dataset.is).some((name) => known.has(name)));
  const hint = PLAY && stars ? "Click on a star, a qubit or a line of the graph: an error happens there." : PLAY && root.querySelector(".e") ? "Click on a line of the graph: an error happens there." : FIELDS.length ? "Click on a qubit: an error happens there." : "";
  if (PLAY) root.querySelectorAll(".dg .e").forEach((node) => { const e = PLAY.edges[node.dataset.error]; node.dataset.flips = `${e[0].join()};${e[1].join()}`; });
  bar.hidden = !hint; if (PLAY) for (const i of PLAY.start || []) chosen.set(PLAY.errors[i].on, PLAY.errors[i]);
  happened();

  /* The mouse */
  const part = (e) => e.target.closest && !e.target.closest(".hit") && e.target.closest("[data-is],[data-of]");
  let now = null;
  root.addEventListener("pointerover", (e) => { if (e.target.closest(".hit")) return; const node = part(e); if (node === now) return; now = node; if (node) show(made.get(node)); else off(); });
  root.addEventListener("pointermove", (e) => { if (e.target.closest(".hit")) { now = null; return; } const at = e.target.closest("[data-tip]"); if (at) { const [first, ...others] = at.dataset.tip.split("\n"); showTip(e, [first, ...others]); } else hideTip(); });
  root.addEventListener("pointerleave", () => { now = null; off(); });
  root.addEventListener("click", (e) => {
    const opens = e.target.closest("[data-opens]"), star = e.target.closest(".star"), edge = e.target.closest(".e");
    if (star && PLAY) { const names = split(star.dataset.is), some = PLAY.errors.filter((x) => names.includes(`E(${x.on})`)); if (some.length) turn(some[0].on, some); }
    else if (edge && PLAY) { const some = PLAY.errors.filter((x) => `${x.d.join()};${x.v.join()}` === edge.dataset.flips), mine = some.find((x) => chosen.get(x.on) === x); if (mine) chosen.delete(mine.on); else { const e2 = some.find((x) => !chosen.has(x.on)) || some[0]; if (e2) chosen.set(e2.on, e2); } happened(); }
    else if (opens && boxes.has(opens.dataset.opens)) { const box = boxes.get(opens.dataset.opens); box.hidden = false; box.scrollIntoView({ block: "nearest", behavior: "smooth" }); box.classList.add("new"); setTimeout(() => box.classList.remove("new"), 900); }
  });

  /* In a notebook the frame is as high as the page */
  const all = document.getElementById("app") || root;
  const grow = () => { if (frame && root.isConnected) frame.style.height = `${Math.ceil(all.getBoundingClientRect().height) + 4}px`; };
  new ResizeObserver(grow).observe(root); grow();
  return () => {};
};
