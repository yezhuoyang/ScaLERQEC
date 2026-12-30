"""Asks Lean for the theorems of `scalerqec.certify.surface_memory`, one for each distance and decoder, and writes them into the package.

    python verified/rates/curves.py 3 5 7           looks for the coefficients, and proves the theorems with them
    python verified/rates/curves.py --again         proves again what is recorded, all distances or the given ones
    … --weights balanced                            only for these weights of the decoder
    … 7 9 --others 1/1000 1/2000                    only the lower ends that allow other errors, each for every p up to this one

A record has the coefficients, the printed derivations, the day, the time and the memory of Lean. The proof itself is not kept: Lean makes it
again in some seconds or minutes. This needs `scalerqec lean --build rates`, psutil, and up to 6 GB of memory.
"""

import argparse
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import replace
from fractions import Fraction
from threading import Event, Thread

import psutil

from scalerqec.certify import _curves as curves
from scalerqec.certify import _lean as lean


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("distances", type=int, nargs="*")
    parser.add_argument("--again", action="store_true")
    parser.add_argument("--weights", choices=[*curves.WEIGHTS])
    parser.add_argument("--others", type=Fraction, nargs="+", metavar="P")
    asked = parser.parse_args()
    lean.library()
    known = curves._records()
    if asked.others:
        for d in asked.distances:
            found = known[d, "uneven"]
            for limit in asked.others:
                found = with_other(found, curves.search_other(found, limit))
                store(found)
        return
    for w in [asked.weights] if asked.weights else curves.WEIGHTS:
        for d in asked.distances or [d for d, of in known if of == w]:
            of = known[d, w] if asked.again else curves.search(d, weights=w)
            with measured() as memory:
                found = curves.prove(replace(of, others=()))
            found = replace(found, memory=memory())
            for x in of.others:
                found = with_other(found, x)
            print(found, flush=True)
            store(found)


def with_other(curve: curves.RateCurve, other: curves.Others) -> curves.RateCurve:
    """The theorem with one more lower end, or with a new one for the same p."""
    with measured() as memory:
        new = curves.prove_other(curve, other)
    new = replace(new, memory=memory())
    print(f"d = {curve.distance}: {new}", flush=True)
    some = [x for x in curve.others if x.limit != new.limit] + [new]
    return replace(curve, others=tuple(sorted(some, key=lambda x: -x.limit)))


@contextmanager
def measured() -> Iterator[Callable[[], float]]:
    """The largest memory of a process that is started meanwhile, in GB, with one digit."""
    seen, done, me = {0}, Event(), psutil.Process()

    def look() -> None:
        while not done.wait(0.05):
            for one in me.children(recursive=True):
                with suppress(psutil.NoSuchProcess):
                    seen.add(one.memory_info().rss)

    thread = Thread(target=look)
    thread.start()
    try:
        yield lambda: round(max(seen) / 2**30, 1)
    finally:
        done.set()
        thread.join()


def store(found: curves.RateCurve) -> None:
    """Writes one theorem into the records of the package."""
    data = json.loads(curves.RECORDS.read_text("utf-8")) if curves.RECORDS.exists() else {}
    all_ = data.get("surface_memory", {})
    some = {**all_.get(found.weights, {}), str(found.distance): curves.written(found)}
    all_ = {**all_, found.weights: {d: some[d] for d in sorted(some, key=int)}}
    data = {
        "lean": found.lean,
        "surface_memory": {w: all_[w] for w in curves.WEIGHTS if w in all_},
    }
    text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    curves.RECORDS.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
