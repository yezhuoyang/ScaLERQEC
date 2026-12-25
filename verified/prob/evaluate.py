"""Do the compiled samplers return what the functions in the theorems return if Lean evaluates them?

pattern.py is a copy of these functions in Python. Here Lean runs the functions themselves (Evaluate.lean): `Sampler.chunks`,
`LongSampler.chunk` and `EventSampler.exec`, with all calls of the programs that are printed as C code. This script gives them the
tables of the engine, arranged as the constructors in sampler.cpp do it, and compares the results with those of the engine, bit for
bit. Lean needs a while for a shot, so the fault tables are small.

usage: python evaluate.py     (after `lake build`; tests/test_engine/test_pattern.py does the same)
"""
import pathlib
import subprocess
import tempfile

import numpy as np
from pattern import M, Columns, random_table, seed_state, total
from scalerqec import _engine

HERE = pathlib.Path(__file__).resolve().parent

TABLES = {  # arguments of `random_table`
    "one word": dict(detectors=20, observables=1, columns=40, rate=0.004),
    "several words": dict(detectors=300, observables=2, columns=200, rate=0.001),
    "groups": dict(detectors=70, observables=2, columns=30, groups=4, rate=0.05),
    "coins": dict(detectors=90, observables=8, columns=10, coins=12, constant=9),
    "everything": dict(detectors=130, observables=2, columns=60, groups=6, coins=3, constant=5, rate=0.02),
    "long": dict(detectors=64 * 60 + 5, observables=3, columns=60, rate=0.0008),
    "long, period 3 words": dict(detectors=192 * 18, observables=3, columns=6, periods=18, rate=0.002),
}


# The functions down to `background` write the parts of a sampler as Evaluate.lean reads them: one list of numbers per line.


def alias(table):
    slots, shift, lo = table
    return [[len(slots).bit_length() - 1, shift, lo], slots.tolist()]


def pack(columns, words, place=lambda w: w):
    """`Model.Columns`: the words of every column that are not 0, and their places. All columns get the same number of them."""
    parts = [[(place(w), x >> 64 * w & M) for w in range(words) if x >> 64 * w & M] for x in columns]
    stride = max(1, *map(len, parts))
    pairs = [pair for part in parts for pair in part + [(0, 0)] * (stride - len(part))]
    return [[stride], [w for w, _ in pairs], [mask for _, mask in pairs]]


def block(t, chosen, shots):
    rates = [t.rate[c] for c in chosen]
    return [[len(chosen)], *alias(_engine.poisson_table(total(rates) * shots)), *alias(_engine.alias_table(rates)),
            *pack([t.columns[c] for c in chosen], t.words)]


def event_table(t, chosen, groups, group):
    columns = [t.columns[c] for c in chosen] + [0]  # the last one is the null column
    return [[len(chosen)], *alias(_engine.alias_table([t.rate[c] for c in chosen])), *pack(columns, t.words), [groups], group]


def background(t):
    lines = [[len(range(0, len(t.coins), 8))]]
    for i in range(0, len(t.coins), 8):
        sums = [0]  # number s is the sum of the coins that are set in the binary number s
        for coin in t.coins[i : i + 8]:
            sums += [x ^ coin for x in sums]
        lines += alias(_engine.alias_table([1.0] * len(sums))) + pack(sums, t.words)
    return lines + [[t.constant >> 64 * w & M for w in range(t.words)] if t.constant else []]


def numbers(rows):
    return np.frombuffer(rows.tobytes(), np.uint64).tolist()


def chunks(table, seed=11):
    """Two chunks of `Sampler`, which one thread computes one after the other: the input for Lean, and what the engine returns."""
    sampler = _engine.Sampler(table)
    t, n = Columns(table, sampler.layout), sampler.chunk_shots
    step, width, steps = t.steps()
    if len(steps) == 1:
        grouped = [c for c in range(len(t.rate)) if t.rate[c] and t.group[c]]
        lines = [[0, n.bit_length() - 1, t.words], [len(steps[0])]] + [line for b in steps[0] for line in block(t, b, n)]
        if grouped:
            lines += [[1], *event_table(t, grouped, table.groups, [t.group[c] for c in grouped])]
            lines += alias(_engine.poisson_table(total([t.rate[c] for c in grouped])))
        else:
            lines += [[0]]
        lines += background(t)
    else:
        lines = [[1, n.bit_length() - 1, t.words], [t.body, t.words - t.body, step, width], [len(steps)]]
        for i, blocks in enumerate(steps):
            lines += [[len(blocks)]]
            for b in blocks:  # the same columns once more, with the places of their words in the window
                lines += block(t, b, n)
                lines += pack([t.columns[c] for c in b], t.words, lambda w: w - i * step if w < t.body else w - t.body + width)
    lines += [[2], seed_state(seed, 1, 3), seed_state(seed, 1, 4)]
    rows = [numbers(sampler.rows(n, seed, first=c * n, threads=1)) for c in (3, 4)]
    return lines, rows if len(steps) > 1 else [r + [0] for r in rows]  # `Sampler::chunk` has one word more behind whole rows


def events(table, shots=40, seed=5):
    """A chunk of `EventSampler`, first with events that it draws, and then with these events given."""
    sampler = _engine.EventSampler(table)
    t, count = Columns(table, sampler.layout), _engine.poisson_counts(sampler.total_rate, shots, seed)
    lines = [[2, 0, t.words], *event_table(t, range(len(t.rate)), table.groups, t.group + [0]), *background(t)]
    lines += [count.tolist(), seed_state(seed, 2, 0), seed_state(seed, 3, 0)]
    rows, drawn, _ = sampler.sample(count, seed, threads=1)
    return lines, [drawn.tolist(), numbers(rows), numbers(sampler.render(count, drawn, seed, threads=1))]


def evaluate(problems):
    """What Lean computes for these inputs: lists of numbers."""
    with tempfile.TemporaryDirectory() as folder:
        file = pathlib.Path(folder) / "problems.txt"
        file.write_text("".join(" ".join(map(str, line)) + "\n" for lines in problems for line in lines))
        run = subprocess.run(["lake", "env", "lean", "--run", "Evaluate.lean", str(file)], cwd=HERE, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    out = iter(line for line in run.stdout.splitlines() if not line.startswith("Evaluate.lean"))  # its warnings about `sorry`
    return [[list(map(int, next(out).split())) for _ in range(int(next(out)))] for _ in problems]


def main():
    problems = {name: chunks(random_table(**shape)) for name, shape in TABLES.items()}
    problems["events"] = events(random_table(**TABLES["everything"]))
    results = evaluate([lines for lines, _ in problems.values()])
    for (name, (_, want)), got in zip(problems.items(), results, strict=True):
        assert got == want, name
        print(f"{name}: equal ({sum(map(len, want))} numbers)")


if __name__ == "__main__":
    main()
