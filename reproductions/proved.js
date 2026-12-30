/* What is proved about the numbers of a paper: how many are reproduced, and each number between its ends */
const LAYERS = { code: "the code", program: "the program", noise: "the noise", decoder: "the decoder", rate: "the rate", link: "circuit = program with noise" };
const REPRODUCED = "A number is reproduced if Lean has checked both ends of it, or its exact value, as the last line of a derivation, and all that this line rests on: the code, the program, the noise, the decoder, and that the circuit in the theorem is this program with this noise. Samples do not count.";
const ends_of = (found) => [found.both ? `both ends of ${found.both}` : null, found.one ? `one end of ${found.one}` : null].filter(Boolean).join(", ");
const counted = (found, count) => h("div", { class: "hero" }, h("div", {}, h("div", { class: "soft" }, "Reproduced by a proof", why("Reproduced", REPRODUCED)), h("div", { class: "big", text: `${found.reproduced.toLocaleString("en")} of ${count.toLocaleString("en")}` }), found.codes ? h("div", { class: "soft", text: `and ${found.codes} statement${found.codes > 1 ? "s" : ""} about codes` }) : null),
  h("div", {}, h("div", { class: "headline", text: ends_of(found) ? `Proved for the circuit: ${ends_of(found)}` : found.reproduced || found.codes || found.least ? "" : "No end is proved yet" }), found.least ? h("div", { class: "headline", text: `One end of ${found.least}, with every layer proved` }) : null, found.reproduced || found.codes ? null : h("div", { class: "soft", text: capital(found.waits) }), found.bare ? h("div", { class: "soft", text: `${found.bare.toLocaleString("en")} of the ${count.toLocaleString("en")} numbers have no program in LogicalQ yet` }) : null, ...Object.entries(found.closed).map(([text, n]) => h("div", { class: "soft", text: `${n === count ? "All" : `${n.toLocaleString("en")} of the`} ${count.toLocaleString("en")} numbers: ${text}` }))));

/* Each published number is at 1, with its error. The bar is what the theorems leave for the rate. */
function intervals(rows) {
  const at = rows.map((r) => ({ ...r, y: r.ends.map((x) => (x === null ? null : Number(x) / r.published)), band: r.error ? r.error.map((x) => x / r.published) : null }));
  const known = (i) => at.flatMap((r) => [r.y[i], r.band && r.band[i]]).filter((x) => x !== null), scale = axis(known(0), known(1)), several = new Set(at.map((r) => r.item)).size > 1, name = Math.max(...at.map((r) => wide(r.name))) + 14;
  return fit((width) => {
    const two = width - name < 260, left = two ? 6 : name, X = scale.X(left + 18, width - 24), tall = two ? 40 : 26, stops = steps(scale, width - left); let y = 0;
    const places = at.map((r, i) => { if (several && (!i || at[i - 1].item !== r.item)) y += 26; const top = y; y += tall; return top; }), svg = s("svg", { viewBox: `0 0 ${width} ${y + 20}`, role: "img", "aria-label": "The proved ends of each number, divided by the published number" });
    for (const x of stops) svg.append(s("line", { x1: X(x), x2: X(x), y1: several ? 22 : 0, y2: y, stroke: "var(--grid)" }), s("text", { x: Math.min(width - 14, Math.max(12, X(x))), y: y + 15, "text-anchor": "middle", text: exactly(x) }));
    at.forEach((r, i) => {
      const top = places[i], m = top + tall - 13, [low, high] = r.y, a = low === null ? left : X(low), b = high === null ? width - 6 : X(high);
      if (several && (!i || at[i - 1].item !== r.item)) svg.append(s("text", { x: 0, y: top - 8, class: "strong", text: short(r.item, Math.floor(width / 6.8)) }));
      svg.append(s("text", { x: 0, y: two ? top + 13 : m + 4, text: r.name }), s("line", { x1: a, x2: b, y1: m, y2: m, stroke: "var(--one)", "stroke-width": 8, opacity: 0.32 }));
      for (const [x, end, side] of [[a, low, -1], [b, high, 1]]) if (end !== null) svg.append(s("line", { x1: x, x2: x, y1: m - 7, y2: m + 7, stroke: "var(--proved)", "stroke-width": 2 }), proved(x + 10 * side, m, 6.5));
      if (r.band) svg.append(s("line", { x1: X(r.band[0]), x2: X(r.band[1]), y1: m, y2: m, stroke: "var(--ink)", "stroke-width": 1.5 }));
      const open = Object.keys(LAYERS).filter((k) => !["proved", "not needed"].includes(r.layers[k][0])).map((k) => LAYERS[k]), lines = [`${r.ends[0] ? `${r.ends[0]} ≤ ` : ""}${number(r.published, 4)}${r.ends[1] ? ` ≤ ${r.ends[1]}` : ""}`, several ? `${r.item}, ${r.name}` : r.name, `The published number is ${r.where}`, r.facts, open.length ? `Not proved: ${open.join(", ")}` : "All of it is proved"];
      svg.append(s("circle", { cx: X(1), cy: m, r: 4, fill: "var(--ink)", stroke: "var(--surface)", "stroke-width": 2 }), s("rect", { class: "mark", x: 0, y: top, width, height: tall, fill: "transparent", tabindex: 0, "aria-label": lines.filter(Boolean).join(". "), ...hover(() => lines) }));
    });
    return svg;
  });
}
function proofs_of(found, count) {
  const rows = found.rows, sure = Object.keys(LAYERS).filter((k) => found.layers[k]);
  const card = rows.length ? h("div", { class: "card", style: "margin-top:16px" }, named("The ends, divided by the published number", "The bar is what the theorems leave for the logical error rate. A bar without a stroke at one side has no proved end there. No end comes from samples."), intervals(rows),
    key([["var(--ink)", "published, with its 95 % interval", true], ["var(--one)", "between the proved ends"], [proved(7, 7, 5.6), "proved by Lean"]]),
    h("p", { class: "facts", style: "margin-top:10px" }, "Proved for these numbers: ", Object.keys(LAYERS).map((k) => `${LAYERS[k]} ${found.layers[k]} of ${rows.length}`).join(" · ")),
    ...Object.entries(found.samples).map(([item, said]) => h("p", { class: "facts" }, `Samples of the paper against the proved rates, ${item}: ${said}`)),
    table("The theorems", ["Number", "Published", "Theorem"], rows.flatMap((r) => r.theorems.map((text) => [`${r.item}, ${r.name}`, number(r.published, 4), text])))) : null;
  return [counted(found, count), card];
}
