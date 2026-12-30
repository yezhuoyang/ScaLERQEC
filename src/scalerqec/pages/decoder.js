/* Runs a decoder in DecoderIR in the page, with words of 32 bits and the limits of its loops, and writes down every step.
   The program is a tree of lists, see scalerqec/diagrams/_watch.py. Tests compare the answers with those of the machine code. */
const OPS = {
  "+": (a, b) => a + b, "−": (a, b) => a - b, "·": Math.imul, "×": Math.imul, "&": (a, b) => a & b, "|": (a, b) => a | b, "⊕": (a, b) => a ^ b,
  "<<": (a, b) => a << (b & 31), ">>": (a, b) => a >>> (b & 31), ">>±": (a, b) => a >> (b & 31), "^": (a, b) => a ** b,
  "=": (a, b) => a === b, "≠": (a, b) => a !== b, "<": (a, b) => a < b, "≤": (a, b) => a <= b, ">": (a, b) => a > b, "≥": (a, b) => a >= b,
  "<±": (a, b) => (a | 0) < (b | 0), "≤±": (a, b) => (a | 0) <= (b | 0), ">±": (a, b) => (a | 0) > (b | 0), "≥±": (a, b) => (a | 0) >= (b | 0),
};
/* The steps that it writes down: the line, the name that gets a value, its place in an array, and the value before and after */
const recorder = (most) => {
  const STOP = {}, trace = { line: [], name: [], place: [], before: [], after: [] }, R = { names: [], steps: 0, line: 0, trace };
  R.stop = (why) => { STOP.why = why; throw STOP; };
  R.named = (about) => R.names.push(about) - 1;
  R.note = (name, place, before, after) => {
    R.steps += 1; if (R.steps > 5e6) R.stop(""); if (trace.line.length >= most) return;
    trace.line.push(R.line); trace.name.push(name); trace.place.push(place); trace.before.push(before); trace.after.push(after);
  };
  R.asked = (yes) => { R.note(-1, -1, 0, yes ? 1 : 0); return yes; };
  R.done = (all) => { // the answer, or null and the reason, or neither if this page has stopped after 5 million steps
    let answer = null, why = "";
    try { answer = all() >>> 0; R.note(-1, -1, 0, answer); } catch (error) { if (error !== STOP) throw error; why = STOP.why; if (why) R.note(-1, -1, 0, 0); else answer = undefined; }
    return { answer, why, steps: R.steps, names: R.names, trace };
  };
  return R;
};
const someOf = (x, observables) => (observables < 32 ? x & (2 ** observables - 1) : x);

const runDecoder = (P, G, fired, most = 200000) => {
  const R = recorder(most), { stop, note, asked } = R;
  const shown = []; // the last value of each name, also after its loop
  let scope = "";
  const ids = new Map(), named = (about) => { // the same name in the same definition is the same row on the page
    const key = `${scope}${about.name} ${about.kind}`;
    if (!ids.has(key)) ids.set(key, R.named({ ...about, name: scope + about.name }));
    return ids.get(key);
  };
  const TABLES = { weight: G.weight, chance: G.weight, flips: G.flips }, SIZES = { edges: G.ends.length, detectors: G.near.length, observables: G.observables };

  const placed = (env, a, at, row) => (row === null ? value(env, at) : (Math.imul(value(env, row), a.width) + value(env, at)) >>> 0);
  const value = (env, e) => {
    if (typeof e === "number") return e;
    if (typeof e === "string") return env.get(e).value;
    const [sign, a, b, c] = e;
    if (sign === "@") { const of = env.get(a), i = placed(env, of, b, c); if (i < of.values.length) return of.values[i]; return of.ghost ? 0 : stop(`${a}[${i}] does not exist`); }
    if (sign === "g") { if (b === null) return SIZES[a]; const i = value(env, b); return i < TABLES[a].length ? TABLES[a][i] : stop(`g.${a}[${i}] does not exist`); }
    if (sign === "¬") return value(env, a) === 0 ? 1 : 0;
    if (sign === "∧") return value(env, a) && value(env, b) ? 1 : 0;
    if (sign === "∨") return value(env, a) || value(env, b) ? 1 : 0;
    return Number(OPS[sign](value(env, a), value(env, b))) >>> 0;
  };
  const array = (env, name, kind, size, width, ghost, per) => {
    const values = new Array(size).fill(0);
    env.set(name, { values, bits: kind === "bits", ghost, width, id: named({ name, kind, size, width, ghost, per }) });
  };
  const set = (env, name, x, ghost) => {
    if (!env.has(name)) env.set(name, { value: 0, id: named({ name, kind: "number", ghost }) });
    const to = env.get(name); note(to.id, -1, shown[to.id] || 0, x); shown[to.id] = to.value = x;
  };
  const called = (env, name, given) => { // a definition has names of its own, and the arrays that it gets
    const [parameters, body, answer] = P.parts[name], own = new Map(), at = R.line, outer = scope;
    const some = given.map((x) => (typeof x === "string" && (x === P.graph || env.get(x).values) ? env.get(x) : value(env, x)));
    scope = `${name}.`; parameters.forEach((p, i) => (typeof some[i] === "number" ? set(own, p, some[i], false) : own.set(p, some[i])));
    run(own, body, true); const out = value(own, answer); R.line = at; scope = outer; return out;
  };
  const given = (env, x) => (Array.isArray(x) && x[0] === "call" ? called(env, x[1], x[2]) : value(env, x));
  const turns = (env, limit) => { let left = limit === null ? Infinity : value(env, limit); return () => { if (left === 0) stop("the loop takes more turns than its limit"); left -= 1; }; };
  const run = (env, body, whole = false) => {
    const own = []; // names that end with this block
    const keep = (name) => { if (!env.has(name)) own.push(name); };
    for (const s of body) {
      const [kind, n] = s; if (n) R.line = n;
      if (kind === "array") { const [, , what, name, size, width, ghost, per] = s; keep(name); array(env, name, what, value(env, size), width === null ? 0 : value(env, width), ghost, per); }
      else if (kind === "set") { keep(s[2]); set(env, s[2], given(env, s[3]), s[4]); }
      else if (kind === "put") {
        const [, , name, at, row, from, ghost] = s, to = env.get(name), i = placed(env, to, at, row), x = given(env, from);
        if (i < to.values.length) { const now = to.bits ? x & 1 : x; note(to.id, i, to.values[i], now); to.values[i] = now; } else if (!ghost) stop(`${name}[${i}] does not exist`);
      } else if (kind === "call") called(env, s[2], s[3]);
      else if (kind === "require") { if (!asked(value(env, s[2]) !== 0)) stop("what it requires does not hold"); }
      else if (kind === "if") run(env, asked(value(env, s[2]) !== 0) ? s[3] : s[4]);
      else if (kind === "while") {
        const turn = turns(env, s[3]);
        for (;;) { R.line = n; if (!asked(value(env, s[2]) !== 0)) break; turn(); run(env, s[4]); }
      } else if (kind === "for") {
        const [, , name, first, last, limit, inside] = s, end = value(env, last), turn = turns(env, limit); let i = value(env, first);
        for (; i < end; i += 1) { turn(); R.line = n; set(env, name, i, false); run(env, inside); }
        env.delete(name);
      } else if (kind === "each") {
        const [, , name, what, of, inside] = s, list = G[what][value(env, of)] || stop(`g.${what} has no such list`);
        for (const x of list) { R.line = n; set(env, name, x, false); run(env, inside); }
        env.delete(name);
      }
    }
    if (!whole) for (const name of own) env.delete(name); // the answer can use them
  };

  const env = new Map([[P.graph, {}]]);
  array(env, P.syndrome, "bits", SIZES.detectors, 0, false, "detectors"); fired.forEach((d) => { env.get(P.syndrome).values[d] = 1; }); R.names[0].first = env.get(P.syndrome).values.slice();
  return R.done(() => { run(env, P.body, true); R.line = P.last; return someOf(value(env, P.answer), G.observables); });
};

/* The same for a decoder that finds everything in its memory, see scalerqec/diagrams/_in_memory.py. A word is shown as a place of the table around it */
const runMemory = (P, G, memory, most = 200000) => {
  const R = recorder(most), { stop, note, asked } = R, mem = memory.slice(), reg = [], shown = [], ids = new Map();
  const tables = P.tables.map(([name, begin, per, kind, width, seen], i) => {
    const end = i + 1 < P.tables.length ? P.tables[i + 1][1] : mem.length; return { begin, id: R.named({ name, kind, size: end - begin, width, per, seen, first: mem.slice(begin, end) }) };
  });
  const number = (name) => { if (!ids.has(name)) ids.set(name, R.named({ name, kind: "number" })); return ids.get(name); };
  const bind = (parameters, some, given) => Object.fromEntries(parameters.map((p, i) => [p, [some[i], given]])); // a part gets its values as they are written
  const value = (e, given) => {
    if (typeof e === "number") return e;
    const [sign, a, b] = e;
    if (sign === "x") return reg[a] || 0;
    if (sign === "mem") { const at = value(a, given); return at < mem.length ? mem[at] : stop(`mem[${at}] does not exist`); }
    if (sign === "given") return value(...given[a]);
    if (sign === "call") { const [parameters, body] = P.parts[a]; return value(body, bind(parameters, b, given)); }
    return Number(OPS[sign](value(a, given), value(b, given))) >>> 0;
  };
  const put = (place, x, given) => {
    if (place[0] === "given") return put(given[place[1]][0], x, given[place[1]][1]);
    const at = place[0] === "x" ? -1 : value(place[1], given), name = at < 0 ? place[2] : P.cells[at];
    if (at >= mem.length) stop(`mem[${at}] does not exist`);
    if (name) { const id = number(name); note(id, -1, shown[id] || 0, x); shown[id] = x; }
    else { let i = tables.length - 1; while (tables[i].begin > at) i -= 1; note(tables[i].id, at - tables[i].begin, mem[at], x); }
    if (at < 0) reg[place[1]] = x; else mem[at] = x;
  };
  const run = (body, given) => {
    for (const s of body) {
      const [kind, n] = s; if (n) R.line = n;
      if (kind === "put") put(s[2], value(s[3], given), given);
      else if (kind === "call") { const [parameters, inside] = P.parts[s[2]]; run(inside, bind(parameters, s[3], given)); }
      else if (kind === "given") run(...given[s[2]]);
      else if (kind === "require") { if (!asked(value(s[2], given) !== 0)) stop("what it requires does not hold"); }
      else if (kind === "if") run(asked(value(s[2], given) !== 0) ? s[3] : s[4], given);
      else if (kind === "while") for (;;) { if (n) R.line = n; if (!asked(value(s[2], given) !== 0)) break; run(s[3], given); }
      else if (kind === "down") { put(s[2], value(s[3], given), given); while (value(s[2], given)) { run(s[4], given); if (n) R.line = n; put(s[2], (value(s[2], given) - 1) >>> 0, given); } }
    }
  };
  return R.done(() => { run(P.body, {}); R.line = P.last; return someOf(value(P.answer, {}), G.observables); });
};
const memoryOf = (W, fired) => { // what is different in the memory for these detectors
  if (W.syndrome) { const mem = W.memory.slice(); fired.forEach((d) => { const at = W.syndrome + (d >> 5); mem[at] = (mem[at] | (1 << (d & 31))) >>> 0; }); return mem; }
  const shot = W.shots[fired.join()]; if (!shot) return null;
  const mem = W.memory.slice(0, shot[0]); for (let i = 1; i < shot.length; i += 2) mem[shot[i]] = shot[i + 1]; return mem;
};
const runWatched = (W, fired, most) => { if (!W.memory) return runDecoder(W.program, W.graph, fired, most); const mem = memoryOf(W, fired); return mem && runMemory(W.program, W.graph, mem, most); };

/* The same in the page: a slider over all steps, the line that runs, all values, and the values on the graph */
const watchDecoder = (WATCH, PLAY, root, picture, text) => {
  const P = WATCH.program, G = WATCH.graph, drawing = picture.querySelector("svg"), spell = (x) => (P.signed && x >>> 31 ? `−${2 ** 32 - x}` : x < 1e8 ? `${x}` : `0x${x.toString(16)}`);
  const lines = new Map((text ? [...text.children] : []).flatMap((row) => { const hit = /:(\d+)$/.exec(row.dataset.is || ""); return hit ? [[Number(hit[1]), row]] : []; }));
  const marks = new Map(); // the same steps in the drawing of the program
  for (const node of root.querySelectorAll(".dg [data-is]")) for (const name of node.dataset.is.split(";")) if (name.startsWith(`${WATCH.part}:`)) { const n = Number(name.split(":").at(-1)); marks.set(n, [...(marks.get(n) || []), node]); }
  let R = null, at = 0, values = [], rows = [], playing = 0, last = [];
  const put = { detectors: null, edges: null, bits: null }; // the arrays that are on the graph
  const several = {}; // of several arrays, one sees the one that was the last to change

  const HUES = [0, 6, 4, 3, 5, 7].map((i) => SERIES[i]); // the two others are for the edges

  /* Where the edges and the detectors are in the drawing */
  const key = (ends, flips) => `${ends.join()};${Array.from({ length: 31 }, (_, i) => i).filter((i) => (flips >>> i) & 1).join()}`;
  const edges = new Map(PLAY.edges.map((e, i) => [`${e[0].join()};${e[1].join()}`, i])), way = G.ends.map((ends, e) => drawing.querySelector(`.e[data-error="${edges.get(key(ends, G.flips[e]))}"]`));
  const spot = G.near.map((_, d) => drawing.querySelector(`.d[data-detector="${d}"] circle`));
  const under = s("g", { class: "watched" }), over = s("g", { class: "watched" }), nodes = drawing.querySelector(".d").parentNode;
  nodes.insertBefore(under, nodes.querySelector(".d")); nodes.append(over);
  const line = (e, look) => { const path = way[e] && [...way[e].querySelectorAll("path")].filter((x) => !x.getAttribute("style").includes("transparent")); return path ? path.map((x) => s("path", { d: x.getAttribute("d"), style: `fill:none;stroke-linecap:round;${look}` })) : []; };
  const paint = () => {
    const number = put.edges, bit = put.bits, label = put.detectors, out = [], top = [];
    if (number !== null) {
      const { kind, first } = R.names[number], { most, low } = rows[number]; // of what is left of a number, one sees what is gone, and of numbers with a sign those below zero
      const part = (x, e) => (kind === "rest" ? 1 - x / first[e] : P.signed ? (x >>> 31 ? (2 ** 32 - x) / low : 0) : x / most);
      values[number].forEach((x, e) => { const much = part(x, e); if (much > 0) out.push(...line(e, `stroke:var(--two);stroke-opacity:.75;stroke-width:${3 + 9 * Math.min(1, much)}`)); });
    }
    if (bit !== null) values[bit].forEach((x, e) => { if (x) out.push(...line(e, "stroke:var(--three);stroke-width:5")); });
    if (label !== null) {
      const some = values[label], often = new Map(); some.forEach((x, d) => { if (spot[d]) often.set(x, (often.get(x) || 0) + 1); });
      const groups = rows[label].groups ? [...often].filter(([, n]) => n > 1).map(([x]) => x) : [], most = rows[label].most;
      spot.forEach((c, d) => {
        if (!c) return; const x = some[d], i = groups.indexOf(x), cx = Number(c.getAttribute("cx")), cy = Number(c.getAttribute("cy")), r = Number(c.getAttribute("r"));
        const look = i >= 0 ? `stroke:${HUES[i % HUES.length]};stroke-width:5` : !rows[label].groups && x ? `stroke:var(--one);stroke-width:${2 + 4 * Math.min(1, x / most)}` : "";
        if (look) top.push(s("circle", { cx, cy, r: r + 4, style: `fill:none;${look}` }));
        const word = spell(x), wide = 7 * word.length + 6;
        top.push(s("rect", { x: cx + 0.7 * r, y: cy + 0.55 * r, width: wide, height: 15, rx: 4, style: "fill:var(--paper);stroke:var(--faint, #999);stroke-width:.8" }), s("text", { class: "sm", x: cx + 0.7 * r + wide / 2, y: cy + 0.55 * r + 11.5, "text-anchor": "middle", text: word }));
      });
    }
    under.replaceChildren(...out); over.replaceChildren(...top);
  };

  /* The panel */
  const slider = h("input", { type: "range", min: 0, value: 0, "aria-label": "step", oninput: () => { stop(); go(Number(slider.value)); } });
  const button = (text, title, onclick) => h("button", { class: "plain", text, title, "aria-label": title, onclick });
  const start = button("▶", "run it", () => (playing ? stop() : play())), where = h("span", { class: "soft" }), said = h("div", { class: "said" }), table = h("div", { class: "values" });
  const listing = text ? h("div", { class: "listing" }, text) : null, holds = h("div", { class: "holds", hidden: true }); let held = null;
  const hold = (n) => { // what holds in every turn of the loop that runs, the innermost one that says something
    const now = (WATCH.holds || []).findLast((x) => x[2].includes(n)) || null; if (now === held) return; held = now; holds.hidden = !now; if (!now) return;
    const good = WATCH.state === "proved", line = (word, inside, ...more) => { const x = h("div", { class: word }, ...more); x.insertAdjacentHTML("beforeend", inside); return x; };
    holds.classList.toggle("good", good);
    holds.replaceChildren(line("head", `<span class="code">${now[0]}</span>`, good ? s("svg", { viewBox: "0 0 16 16" }, proved(8, 8, 6.8)) : "", good ? "At the start of every turn, proved by Lean: " : "At the start of every turn, as the program says, not proved: "), ...now[1].map((x) => line("code", x)));
  };
  const panel = h("div", { class: "watch" },
    h("div", { class: "controls" }, h("b", { text: `Watch ${P.name}` }), button("⏮", "to the start", () => { stop(); go(0); }), button("‹", "one step back", () => { stop(); go(at - 1); }), start, button("›", "one step", () => { stop(); go(at + 1); }), button("⏭", "to the answer", () => { stop(); go(R.n); }), slider, where),
    said, listing, table, holds, h("div", { class: "soft small", text: "Click on a line: go to the next time that it runs. Click on an array: see it on the graph. The page runs the program itself. The compiled one gives the same answers, which is tested and not proved." }));
  if (text) text.addEventListener("click", (e) => {
    const hit = [...lines].find(([, row]) => row === e.target.closest(".row-of-text")); if (!hit) return; stop();
    const from = R.trace.line.indexOf(hit[0], at), next = from >= 0 ? from : R.trace.line.indexOf(hit[0]); if (next >= 0) go(next + 1);
  });

  const place = (i, k) => (R.names[i].width ? `${Math.floor(k / R.names[i].width)}, ${k % R.names[i].width}` : `${k}`);
  const cell = (i, k) => { const x = values[i][k]; return h("span", { class: `cell${x ? "" : " zero"}`, title: `${R.names[i].name}[${place(i, k)}] = ${x}`, text: spell(x) }); };
  const choose = (i) => { const slot = rows[i].slot; if (!slot) return; delete several[slot]; put[slot] = put[slot] === i ? null : i; rows.forEach(look); paint(); };
  const follow = () => { for (const [slot, some] of Object.entries(several)) { let k = at - 1; while (k > 0 && !some.includes(R.trace.name[k])) k -= 1; const i = k > 0 ? R.trace.name[k] : some[0]; if (put[slot] !== i) { put[slot] = i; rows.forEach(look); } } };
  const look = (row, i) => row.node && row.node.classList.toggle("shown", Object.values(put).includes(i));
  function setup() { // a row for each name, in the order in which they appear
    values = R.names.map((x) => (x.kind === "number" ? 0 : x.first ? x.first.slice() : new Array(x.size).fill(0)));
    const { name, place, after } = R.trace, writes = new Array(R.names.length).fill(0), most = new Array(R.names.length).fill(0), far = new Array(R.names.length).fill(-1), low = new Array(R.names.length).fill(1);
    for (let k = 0; k < R.n; k += 1) { const i = name[k]; if (i < 0) continue; writes[i] += 1; far[i] = Math.max(far[i], R.trace.place[k]); const x = after[k]; if (P.signed && x >>> 31) low[i] = Math.max(low[i], 2 ** 32 - x); else if (x < 0xffffffff && x > most[i]) most[i] = x; }
    rows = R.names.map((x, i) => {
      const on = x.per && x.size - (x.per === "edges" ? G.ends.length : G.near.length) < 2 && !x.width, slot = !on ? "" : x.per === "detectors" ? "detectors" : x.kind === "bits" ? "bits" : "edges";
      const size = x.kind === "number" || x.per || x.seen ? x.size : far[i] + 1; // the places that the run uses
      return { slot, size, writes: writes[i], most: most[i] || 1, low: low[i], groups: WATCH.groups.includes(x.name), wide: x.kind !== "number" && size > 64 };
    });
    for (const slot of ["detectors", "edges", "bits"]) { // the program says which ones, or those that change most often
      if (WATCH.show[slot] === null) { put[slot] = null; continue; }
      const all = Array.isArray(WATCH.show[slot]) ? WATCH.show[slot].map((name) => R.names.findIndex((x) => x.name === name)) : []; delete several[slot]; if (all.length) { several[slot] = all; put[slot] = all[0]; continue; }
      const some = rows.flatMap((row, i) => (row.slot === slot && R.names[i].name !== P.syndrome && row.writes && !WATCH.ends.includes(R.names[i].name) ? [i] : [])), named = some.find((i) => R.names[i].name === WATCH.show[slot]);
      put[slot] = named !== undefined ? named : some.sort((a, b) => rows[b].groups - rows[a].groups || rows[b].writes - rows[a].writes)[0] ?? null;
    }
    const numbers = h("div", { class: "numbers" }), arrays = [];
    rows.forEach((row, i) => {
      const x = R.names[i];
      if (x.kind === "number") { row.node = h("span", { class: "number", hidden: true }); numbers.append(row.node); return; }
      row.cells = h("span", { class: "cells" }); row.node = h("div", { class: `array${row.slot ? " can" : ""}`, onclick: () => choose(i) }, h("b", { text: x.name }), row.cells); if (row.writes || !x.first || x.seen || x.name === P.syndrome) arrays.push(row.node); write(i);
    });
    table.replaceChildren(numbers, ...arrays); rows.forEach(look);
  }
  function write(i) { // the whole row
    const row = rows[i], x = R.names[i];
    if (x.kind === "number") { row.node.textContent = `${x.name} = ${spell(values[i])}`; return; }
    if (row.wide) {
      const by = new Map(); if (x.width && x.kind === "bits") values[i].forEach((v, k) => { const r = Math.floor(k / x.width); if (v) by.set(r, [...(by.get(r) || []), k % x.width]); }); // the ones of each row
      const some = by.size ? [...by].map(([r, ones]) => `${r}: {${ones.join(", ")}}`) : values[i].flatMap((v, k) => (v ? [`${x.width ? `[${place(i, k)}]` : k}: ${spell(v)}`] : [])); row.cells.textContent = some.length ? some.slice(0, 40).join("  ") + (some.length > 40 ? `  … ${some.length} ${by.size ? "rows" : "numbers"}` : "") : `${x.size} zeros`; return;
    }
    const some = values[i].slice(0, row.size).map((_, k) => cell(i, k)); if (row.size < x.size) some.push(h("span", { class: "zero", text: row.size ? `… 0, ${x.size} places` : `${x.size} zeros` }));
    row.cells.replaceChildren(...some);
  }
  function mark(n) { for (const x of last) x.classList.remove("now"); last = n ? [lines.get(n), ...(marks.get(n) || [])].filter(Boolean) : []; for (const x of last) x.classList.add("now"); const row = lines.get(n); if (row && listing) { const y = row.offsetTop - listing.offsetTop; if (y < listing.scrollTop + 20 || y > listing.scrollTop + listing.clientHeight - 40) listing.scrollTop = y - listing.clientHeight / 2; } }
  function go(to) {
    to = Math.max(0, Math.min(R.n, to)); const T = R.trace, changed = new Map();
    const one = (k, x) => { const i = T.name[k], j = T.place[k]; if (i < 0) return; if (j < 0) values[i] = x; else values[i][j] = x; if (!changed.has(i)) changed.set(i, new Set()); changed.get(i).add(j); };
    while (at < to) { one(at, T.after[at]); at += 1; } while (at > to) { at -= 1; one(at, T.before[at]); }
    table.querySelectorAll(".new").forEach((x) => x.classList.remove("new"));
    for (const [i, some] of changed) { if (R.names[i].kind !== "number" && !rows[i].wide) for (const j of some) { if (j < rows[i].size) rows[i].cells.children[j].replaceWith(cell(i, j)); } else { write(i); rows[i].node.hidden = false; } }
    const k = at - 1, i = k >= 0 ? T.name[k] : -1, j = k >= 0 ? T.place[k] : -1;
    if (i >= 0) { const x = j >= 0 && j < rows[i].size && !rows[i].wide ? rows[i].cells.children[j] : rows[i].node; if (x) x.classList.add("new"); }
    said.replaceChildren(...(k < 0 ? [`The detectors that fired: ${R.fired.map((d) => PLAY.detectors[d]).join(", ") || "none"}`] : k === R.n - 1 && !R.cut ? [h("b", { text: R.answer === null ? `⊥: no answer, ${R.why}` : `The answer is ${R.answer}` })] : i >= 0 ? [h("b", { text: `${R.names[i].name}${j >= 0 ? `[${place(i, j)}]` : ""} ← ${spell(T.after[k])}` }), T.before[k] === T.after[k] ? " as before" : ` before: ${spell(T.before[k])}`] : [h("b", { text: T.after[k] ? "yes" : "no" })]));
    slider.value = at; where.textContent = `step ${at.toLocaleString("en")} of ${R.n.toLocaleString("en")}${R.cut ? ` (all: ${R.steps.toLocaleString("en")})` : ""}`; mark(k >= 0 ? T.line[k] : 0); hold(k >= 0 ? T.line[k] : 0);
    follow(); if (!to || [...changed.keys()].some((x) => Object.values(put).includes(x))) paint();
  }
  const stop = () => { if (playing) cancelAnimationFrame(playing); playing = 0; start.textContent = "▶"; };
  function play() { // all of it in half a minute, and never faster than one can see for a short run
    if (at >= R.n) go(0); start.textContent = "⏸"; let before = 0, rest = 0; const pace = Math.max(4, R.n / 30);
    const next = (now) => { if (!panel.isConnected) return; rest += before ? Math.min(0.1, (now - before) / 1000) * pace : 1; before = now; if (rest >= 1) { go(at + Math.floor(rest)); rest %= 1; } if (at >= R.n) stop(); else playing = requestAnimationFrame(next); };
    playing = requestAnimationFrame(next);
  }
  return {
    panel,
    answer: () => (panel.hidden ? undefined : R.answer), // undefined if the page can't run it
    set(fired) {
      stop(); const now = runWatched(WATCH, fired); panel.hidden = !now || now.answer === undefined; if (panel.hidden) { mark(0); under.replaceChildren(); over.replaceChildren(); return; }
      R = now; R.fired = fired; R.n = R.trace.line.length; R.cut = R.steps > R.n; at = 0; slider.max = R.n; setup(); go(0); go(R.n);
    },
  };
};
if (typeof module !== "undefined") module.exports = { runDecoder, runWatched };
