"""One can watch a decoder at work, and what the page shows is what the machine code does.

The page has a small program of its own that runs DecoderIR. Here it runs in Node.js on thousands of syndromes, for our decoders and for
random ones, and its answers have to be those of the compiled decoder.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import stim

import scalerqec
from scalerqec import Decoder, decoders, diagram, riscv
from scalerqec import decoder_tree as t
from scalerqec.decoder_language import Graph, WrittenProgram
from scalerqec.diagrams import _decoder, _in_memory, _show, _watch
from scalerqec.logicalq import noises
from tests.test_decoders.test_python import random_function
from tests.test_diagnosis.test_page import needs_a_browser
from tests.test_diagrams.example import Majority, Rep3Memory
from tests.test_diagrams.test_kinds import sound
from tests.test_diagrams.test_page import tried

JS = Path(scalerqec.__file__).parent / "pages" / "decoder.js"
RUN = """
const { runWatched } = require(process.argv[2]), cases = JSON.parse(require("fs").readFileSync(0, "utf8"));
const told = ({ W, fired, most }) => fired.map((f) => {
  const R = runWatched(W, f, most), T = R.trace, values = R.names.map((x) => (x.kind === "number" ? 0 : x.first ? x.first.slice() : new Array(x.size).fill(0)));
  const start = JSON.stringify(values); let sound = true;
  T.line.forEach((_, k) => { const i = T.name[k], j = T.place[k]; if (i < 0) return; const old = j < 0 ? values[i] : values[i][j]; sound &&= old === T.before[k]; if (j < 0) values[i] = T.after[k]; else values[i][j] = T.after[k]; });
  const end = Object.fromEntries(R.names.map((x, i) => [x.name, JSON.parse(JSON.stringify(values[i]))]));
  for (let k = T.line.length - 1; k >= 0; k--) { const i = T.name[k], j = T.place[k]; if (i < 0) continue; if (j < 0) values[i] = T.before[k]; else values[i][j] = T.before[k]; }
  return { answer: R.answer, why: R.why, steps: R.steps, lines: [...new Set(T.line)], shown: T.line.length, end, sound: sound && JSON.stringify(values) === start };
});
console.log(JSON.stringify(cases.map(told)));
"""
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not here")


def of_tree(of, g):
    """What the page has for a decoder with arrays."""
    return {"program": _watch.script(of.tree, *_decoder.numbered(of)), "graph": _watch.graph_of(g)}


def in_the_page(cases, folder, most=200_000):
    """What the program of the page says for decoders with a graph, and lists of detectors that fired."""
    script = folder / "run.js"
    script.write_text(RUN, encoding="utf-8")
    given = [{"W": w, "fired": fired, "most": most} for w, fired in cases]
    done = subprocess.run(
        ["node", str(script), str(JS)],
        input=json.dumps(given),
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert not done.returncode, done.stderr
    return json.loads(done.stdout)


def fired(rows):
    return [np.flatnonzero(row).tolist() for row in rows]


def compiled(of, g, rows):
    program = WrittenProgram(of.compile(unproved=True), g)
    predicted, silent = program.attempt(np.packbits(rows, axis=1, bitorder="little"))
    mask = (1 << g.observables) - 1
    return [
        None if q else int.from_bytes(x, "little") & mask
        for q, x in zip(silent, predicted, strict=True)
    ]


def memory(d, rounds):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=0.02,
        before_measure_flip_probability=0.01,
    )


MODELS = [
    memory(3, 1).detector_error_model(decompose_errors=True),
    memory(3, 3).detector_error_model(decompose_errors=True),
    _watch.example(5, True).model,
    _watch.example(3, True).model,
    _watch.example(5, False).model,
]
WATCHED = [x for x in decoders.ours() if isinstance(getattr(x, "tree", None), t.Program)]


@needs_node
@pytest.mark.parametrize("of", WATCHED, ids=lambda x: x.name)
def test_the_page_has_the_answers_of_the_machine_code(of, tmp_path):
    cases, wanted = [], []
    for model in MODELS:
        if of.name in ("Lightest", "Likeliest") and model.num_detectors > 8:
            continue
        g, rows = of.graph(model), model.compile_sampler(seed=4).sample(40)[0].astype(np.uint8)
        cases.append((of_tree(of, g), fired(rows)))
        wanted.append(compiled(of, g, rows))
    said = in_the_page(cases, tmp_path)
    assert [[x["answer"] for x in some] for some in said] == wanted
    assert all(x["sound"] and x["shown"] == min(x["steps"], 200_000) for y in said for x in y)
    lines = {n for y in said for x in y for n in x["lines"]}
    assert lines <= {*range(_decoder.numbered(of)[1] + 1)} and len(lines) > 5


IN_MEMORY = [x for x in decoders.ours() if x.name in _in_memory.LAYOUTS]


@needs_node
@pytest.mark.parametrize("of", IN_MEMORY, ids=lambda x: x.name)
def test_decoders_that_have_everything_in_their_memory(of, tmp_path):
    """The same answers, and also none if some words of what is given to the program are other ones."""
    if of.name == "Search":  # its proofs need numba
        pytest.importorskip("numba")
    cases, wanted, r = [], [], np.random.default_rng(2)
    for model in MODELS[:1] + MODELS[2:4]:
        run = of.compile(unproved=True)(model)
        rows = np.unique(model.compile_sampler(seed=4).sample(30)[0].astype(np.uint8), axis=0)
        answers, silent, _ = run._run(run._packed(rows, False), 1)
        shots = fired(rows)
        watch = _in_memory.data(of, run, shots)
        cases.append((watch, shots))
        wanted.append([None if q else int(x[0]) & 1 for x, q in zip(answers, silent, strict=True)])
        if of.name == "BpOsd":  # its memory has tables only
            continue
        shots, mask, others, want = [x for x in shots if x], 1, {}, []
        for some in shots:
            key = ",".join(map(str, some))
            _, *words = watch["shots"][key]
            size, at = watch["shots"][key][0], 2 * int(r.integers(len(words) // 2)) + 1
            words[at] ^= 1 << int(r.integers(4))
            memory = [*watch["memory"], *[0] * (size - len(watch["memory"]))]
            for k, x in zip(words[::2], words[1::2], strict=True):
                memory[k] = x
            try:
                registers, _ = riscv.run(run.code, memory)
                want.append(registers[24] & mask if registers[1] else None)
            except riscv.Fault:  # an address outside the memory
                want.append(None)
            others[key] = [size, *words]
        cases.append(({**watch, "shots": others}, shots))
        wanted.append(want)
    said = in_the_page(cases, tmp_path)
    assert [[x["answer"] for x in some] for some in said] == wanted
    assert all(x["sound"] for y in said for x in y)
    # how many of the changed ones have no answer depends on the samples, which are other ones on other processors
    assert None not in wanted[0] and (of.name == "BpOsd" or None in wanted[1])


@needs_node
def test_random_decoders_have_the_same_answers(tmp_path):
    """Every kind of step and value, words that are too large, loops that are too long, and places that do not exist."""
    cases, programs, wanted, r = [], [], [], np.random.default_rng(1)
    for seed in range(60):
        of = random_function(tmp_path, seed)
        for n, m in (2, 1), (6, 9):
            ends = [tuple(sorted({*map(int, r.integers(0, n, 2))})) for _ in range(m)]
            edges = [(e, int(r.integers(2**32)), int(r.integers(1, 2**32))) for e in ends]
            g, rows = Graph(n, 32, edges), r.integers(0, 2, (6, n), np.uint8)
            try:
                wanted.append(compiled(of, g, rows))
                cases.append((of_tree(of, g), fired(rows)))
                programs.append((of, g))
            except ValueError as error:  # a loop could take more than 2³² turns
                assert "more than 32 bits" in str(error)
    said = in_the_page(cases, tmp_path)
    for (of, g), want, got in zip(programs, wanted, said, strict=True):
        assert [x["answer"] for x in got] == want, f"{of}\n{g}\n{[x['why'] for x in got]}"
        assert all(x["sound"] for x in got)
    some = [x for y in wanted for x in y]
    assert some.count(None) > 50 and len({*some}) > 100  # both happen often
    why = {re.sub(r"\w+\[\d+\]", "x[i]", x["why"]) for y in said for x in y}
    assert why >= {
        "",
        "x[i] does not exist",
        "what it requires does not hold",
        "the loop takes more turns than its limit",
    }


@needs_node
def test_what_the_names_have_at_the_end(tmp_path):
    """The textbook decoder: x is whether the number of ones so far is odd, and w is how often it was."""
    g = Majority.graph(_watch.example(5, False).model)
    case = of_tree(Majority, g), [[1, 2], [0]]
    ((first, second),) = in_the_page([case], tmp_path)
    assert first["answer"] == 0 and first["end"] == {"s": [0, 1, 1, 0], "x": 0, "w": 1, "d": 3}
    assert second["answer"] == 1 and second["end"] == {"s": [1, 0, 0, 0], "x": 1, "w": 4, "d": 3}
    ((short, _),) = in_the_page([case], tmp_path, most=4)
    assert (short["shown"], short["answer"], short["steps"]) == (4, 0, first["steps"])


def test_what_the_page_gets():
    """The union-find decoder: what stands on the graph, and the names of clusters, which are no amounts."""
    of = decoders.union_find()
    d = sound(diagram(of))
    assert d._needs == ("decoder",) and "runDecoder" in d.to_html()
    assert d.watch["part"] == "UnionFind" and d.watch["groups"] == ["cluster"]
    assert d.watch["show"] == {"bits": "x", "detectors": "cluster", "edges": "grown"}
    assert len(d.watch["graph"]["ends"]) == len(d.play["edges"]) == 21
    assert [d.play["errors"][i]["name"] for i in d.play["start"]] == [
        "X(q[6])",
        "X(q[7])",
        "X(q[17])",
    ]
    numbers = {int(x) for p in d.parts for x in re.findall(r'data-is="UnionFind:(\d+)"', p.svg)}
    text = {int(x) for p in d.parts for x in re.findall(r"UnionFind:(\d+)", "".join(p.text))}
    assert numbers <= text and max(text) == d.watch["program"]["last"]


def test_a_comment_stands_above_its_loop():
    text = "".join(re.sub("<[^>]*>", "", x) for x in decoders.union_find().diagram().parts[1].text)
    assert "-- " in text


@pytest.mark.parametrize("of", decoders.ours(), ids=lambda x: x.name)
def test_every_decoder_alone_has_an_example(of):
    """Each one shows step by step how it repairs errors."""
    if of.name == "Search":  # its tables need numba
        pytest.importorskip("numba")
    d = diagram(of)
    assert d.parts[0].kind == "graph" and d.play["decoder"] == of.name
    assert d.watch["part"] == of.name and not d.play["answers"]
    kinds = "put|set|if|while|for|each|down|require|call|given"
    lines = re.findall(rf"\['(?:{kinds})', (\d+)", str(d.watch["program"]))
    text = "".join(d.watch.get("text", [x for p in d.parts for x in p.text]))
    assert len({*lines}) > 5
    assert {n for n in lines if n != "0"} <= {*re.findall(rf"{of.name}(?:: \w+)?:(\d+)", text)}


def test_a_decoder_for_one_kind_of_graph_gets_that_one():
    assert "repetition code" in diagram(Majority).parts[0].title
    assert diagram(Majority).watch["part"] == "Majority"


SILENT = "decoder Silent (g : Graph, s : Syndrome) ⊨ total ≔ {{ for d < g.detectors {{ require {0} }} ; return 0 }}"


def test_a_decoder_that_repairs_nothing():
    """It still has an example if it has answers, and none if it has no answer."""
    d = sound(diagram(decoders.decoder(SILENT.format("s[d] < 2"))))
    assert d.watch and d.parts[0].kind == "graph"
    d = sound(diagram(decoders.decoder(SILENT.format("s[d] = 0"))))
    assert not d.watch and d.play is None and d._needs == ()
    assert "runDecoder" not in d.to_html()


def test_everything_with_a_graph_can_be_watched():
    """A theorem, a circuit, a model of errors, and a decoder that has its circuit."""
    c, of = memory(3, 1), decoders.union_find()
    assert Rep3Memory.diagram().watch["part"] == "Majority"
    model = c.detector_error_model(decompose_errors=True)
    for d in (
        diagram(c, decoder=of),
        diagram(model, decoder=of),
        Decoder(c, of).diagram(),
        *(diagram(c, decoder=x) for x in IN_MEMORY[:2]),  # Matching and TwoPass
    ):
        assert d.watch["part"] in ("UnionFind", "Matching", "TwoPass")
        # the page finds each edge of the decoder in its picture
        shown = {(tuple(ends), sum(1 << i for i in v)) for ends, v in d.play["edges"]}
        there = zip(d.watch["graph"]["ends"], d.watch["graph"]["flips"], strict=True)
        assert {(tuple(ends), flips) for ends, flips in there} <= shown
        assert 100 < len(d.watch.get("shots", d.play["answers"])) <= 401
    d = diagram(c, decoder=decoders.bp_osd())
    assert d.watch["part"] == "BpOsd" and d.watch["syndrome"] and not d.watch["shots"]


OUTSIDE = decoders.outside(
    "decoder PyMatching (g : Graph₂, s : Syndrome) ⊨ lightest ≔ outside", "pymatching"
)


def test_what_is_too_large_or_not_for_the_decoder():
    of = decoders.lightest()
    large = memory(5, 5).detector_error_model(decompose_errors=True)
    assert _show.watched(of, large) is None  # its table has a number for each set of detectors
    assert _show.watched(Majority, large) is None or Majority.graph(large)
    assert _show.watched(decoders.bp_osd(), large) is None
    assert _show.watched(OUTSIDE, large) is None
    many = Graph(2, 32, [((0, 1), 1, 5)])
    assert _watch.data(decoders.union_find(), many, {}, 0) is None  # a page has whole numbers
    wrong = stim.DetectorErrorModel("error(0.1) D0 D1 D2")
    assert _show.watched(decoders.union_find(), wrong) is None  # an error with three detectors


def test_a_noise_model_needs_no_decoder():
    assert noises.SD6.diagram()._needs == ()


def test_only_programs_have_a_script():
    with pytest.raises(TypeError, match="only stand in a formula"):
        _watch._value(t.Old(t.Name("x")))
    with pytest.raises(TypeError, match="is no step"):
        _watch._step(t.Name("x"), {})


@needs_a_browser
@pytest.mark.parametrize(
    "name", ["UnionFind", "Blossom", "Majority", "Matching", "TwoPass", "BpOsd"]
)
def test_a_click_makes_the_decoder_work(name, tmp_path):
    """Each error alone, and pairs: the answer in the bar is that of the machine code, and the last step is the answer."""
    of = Majority if name == "Majority" else next(x for x in decoders.ours() if x.name == name)
    d = diagram(of)
    script = """
      const watch = document.querySelector(".watch"), lines = all(".e"), button = (title) => all("button", watch).find((x) => x.title === title);
      told.start = says(); told.panel = !!watch;
      const now = (i) => { told[i] = [says(), watch ? watch.querySelector(".said").textContent : "", watch ? all(".cell.new, .number.new, .array.new", watch).length : 0]; };
      const at = (n) => lines.find((x) => Number(x.dataset.error) === n);
      for (let i = 0; i < DATA.play.errors.length; i++) { clear(); go(at(i), "click"); now(i); go(at((i + 1) % DATA.play.errors.length), "click"); now(`${i}+`); }
      if (watch) {
        const step = () => Number(watch.querySelector("input").value), n = Number(watch.querySelector("input").max);
        told.last = step() === n; button("to the start").click(); told.first = step(); button("one step").click(); button("one step").click(); button("one step back").click(); told.one = step();
        const row = all(".listing [data-is]", watch).find((x) => x.textContent.includes("←")); go(row, "click"); told.now = row.classList.contains("now");
        for (const x of all(".array.can", watch)) { go(x, "click"); go(x, "click"); }
        const slider = watch.querySelector("input"); for (let i = 0; i <= 40; i++) { slider.value = Math.round(n * i / 40); slider.dispatchEvent(new Event("input")); if (/undefined|NaN|null/.test(watch.textContent)) wrong.push(watch.textContent.slice(0, 200)); }
        button("run it").click(); button("run it").click();
      }
    """
    told = tried(d, tmp_path, script)
    assert told["panel"]
    models = [_watch.example(*k) for k in _watch.EXAMPLES]
    model = next(x for x in models if x.name == d.parts[0].title)
    _, answers = _watch.asked(of, model, 2)
    errors = d.play["errors"]
    assert all(told["start"].count(errors[i]["name"]) for i in d.play["start"])
    for i, e in enumerate(errors):
        other = errors[(i + 1) % len(errors)]
        for key, some in (f"{i}", [e]), (f"{i}+", [e, other]):
            fired = {*some[0]["d"]} ^ {*(some[1]["d"] if len(some) > 1 else ())}
            answer = answers[tuple(sorted(fired))]
            bar, said, _ = told[key]
            assert f"{name} says c = {answer}" in bar, (key, bar)
            flips = sum(len(x["v"]) for x in some) % 2
            assert ("repaired" in bar) == (flips == answer), (key, bar)
            assert said == f"The answer is {answer}", (key, said)
    assert (told["last"], told["first"], told["one"], told["now"]) == (True, 0, 1, True)


@pytest.mark.parametrize("of", WATCHED, ids=lambda x: x.name)
def test_what_holds_in_every_turn_stands_beside_the_numbers(of):
    """Each loop with invariants has all of them, and comes before the loops inside of it. The page shows the last one that has the line."""
    said, last = _decoder.holds(of), _decoder.numbered(of)[1]
    assert sum(len(facts) for _, facts, _ in said) == len(
        re.findall(r"\binvariant ", re.sub(r"--.*", "", str(of.program)))
    )
    for i, (head, facts, own) in enumerate(said):
        assert head.startswith(("for ", "while ")) and facts and " max " not in head
        assert own == [*range(own[0], own[-1] + 1)] and 0 < own[0] <= own[-1] < last
        for _, _, other in said[i + 1 :]:
            assert {*other} < {*own} or not {*other} & {*own}


def test_the_page_says_whether_what_holds_is_proved():
    watch = decoders.one_turn().diagram().watch
    assert watch["state"] == "proved" and len(watch["holds"]) == 15
    head, facts, _ = watch["holds"][-1]
    assert "span" in head and all("⊕" in x or "=" in x or "≤" in x for x in facts)
    mine = decoders.decoder("""
decoder First (g : Graph, s : Syndrome) ≔ {
  n ← 0 ;
  for d < g.detectors
    invariant n ≤ d
  { n ← n + s[d] } ;
  return n > 1
}
""")
    watch = mine.diagram().watch
    assert watch["state"] == "open" and [len(x[1]) for x in watch["holds"]] == [1]
