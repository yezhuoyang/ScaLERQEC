/* The page of a summary: published and measured rates, and the ends that are proved */
VIEWS.summary = (DATA, root) => {
  const { chart: picture, sides, called } = ratesOf(DATA);
  const sampled = DATA.values.filter((v) => v.between !== null), good = sampled.filter((v) => v.between).length;

  function header() {
    const alerts_ = DATA.values.filter((v) => v.between === false).map((v) => `${v.name}, ${plain(v.x)}: ${called(v.by)} gives ${number(v.value)}, outside the proved ends`);
    return [heading("Summary", "summary.json", draw, DATA.title), sampled.length ? h("div", { class: "hero" }, h("div", {}, h("div", { class: "big", text: `${good} of ${sampled.length}` }), h("div", { class: "soft", text: "values fit to the proved ends" })), null) : null, alerts(alerts_)];
  }

  const chart = () => {
    const drawn = picture();
    return drawn && h("div", { class: "card" }, named(DATA.rate[0].toUpperCase() + DATA.rate.slice(1), "The coloured band is what the theorems leave for the rate. Lean has checked both ends of it. Every point comes from a paper or from samples, with its 95 % interval, and none of them is used in a proof."), drawn);
  };

  const methods = () => {
    const drawn = sides();
    return drawn && h("div", { class: "card" }, named("All methods side by side", "Each value divided by the mean of its group. The bar goes from the lower to the upper proved end."), drawn);
  };

  const theorems = () => (Object.keys(DATA.says).length ? h("div", { class: "card" }, named("The theorems", "Lean has checked them. No sample is used in them."), Object.entries(DATA.says).map(([name, text]) => h("details", {}, h("summary", { text: name }), h("pre", { style: "white-space:pre-wrap;margin:8px 0", text })))) : null);
  const numbers = () => more(h("div", { class: "columns" }, words(DATA.findings)), h("div", { class: "card" }, h("h3", { text: "All numbers" }), table("Values", ["Rate", DATA.x, "Value", "95 % interval", "Source"], DATA.values.map((v) => [v.name, plain(v.x), number(v.value), `${number(v.low)} to ${number(v.high)}`, called(v.by)])),
    table("Proved ends", ["Rate", DATA.x, "Lower end", "Upper end"], DATA.ends.map((e) => [e.name, plain(e.x), e.low === null ? "–" : number(e.low), e.high === null ? "–" : number(e.high)]))));

  root.classList.add("stacked");
  const draw = parts(root, { header, chart, methods, theorems, numbers });
  draw();
  return draw;
};
