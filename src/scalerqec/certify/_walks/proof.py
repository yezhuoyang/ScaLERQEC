"""The lower end of a circuit from walks: the search, the files for Lean, and the check."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from statistics import median
from threading import Event
from typing import Any

import stim

from .. import _lean as lean
from .. import _quantum as quantum
from .._model import TooStrong, Unsupported, circuit_text, error_model, matching_graph, read_circuit
from .._strip import Strip, edge_prices, find_strip
from .classes import join_gaps
from .doors import Doors, Route, Stop
from .flips import Independent, independent
from .forms import FIRST, Forms
from .grid import Grid, places_of, spots
from .limits import Limits
from .marks import Marks
from .numbers import long_numbers, pack
from .parts import likely_part, shifted
from .ruler import Ruler
from .shares import Shares
from .table import Table
from .ways import ways

_BITS = 40  # the prices and the rates of the marks are multiples of 2^-40
_DIGITS = 12  # the bound in the theorem is a multiple of 10^-12, or finer if it is small
_THEOREM = 10_000  # the milliseconds for one theorem, see _costs
_SPACE = 1500  # the megabytes for one theorem: Lean keeps all numbers that it has computed for one
_MODULE = 120_000  # the milliseconds for one Lean process
_ROWS = 150_000_000  # the bytes of the rows that one Lean process computes
_STEP, _STEPS = 0.7, 12  # the limits for the noise that best_walks tries


@dataclass
class Walks:
    """A certificate for a lower end of the logical error rate."""

    circuit: stim.Circuit
    every: bool
    """Whether the lower end holds for every decoder, or only for those that read only the strip."""
    strip: Strip
    part: Strip
    """The part of the strip whose faults count, see :mod:`.parts`. Usually it is all."""
    shift: list[int]
    """The detectors that the observable is taken together with, see :func:`.parts.shifted`."""
    flips: Independent
    limits: Limits
    ruler: Ruler
    table: Table

    @property
    def keep(self) -> list[int]:
        """The detectors that a decoder may read."""
        if self.every:
            return list(range(self.circuit.num_detectors))
        return sorted(self.strip.detectors)

    @property
    def readers(self) -> str:
        """The decoders for which the lower end holds, in words."""
        if self.every:
            return "every decoder"
        return "each decoder that reads only the detectors of the strip, as matching does"

    @property
    def exact(self) -> Fraction:
        """What the table gives."""
        return self.table.bound

    @property
    def bound(self) -> Fraction:
        """The claim: :attr:`exact`, rounded down to nine digits or so."""
        y = 10**_DIGITS
        while 0 < self.exact * y < 10**8:
            y *= 10
        return Fraction(int(self.exact * y), y)


def _lanes(grid: Grid, ratio: tuple[int, int]) -> int:
    """The number of lanes on each side of the middle one. A walk is far from the middle if one of
    its two parts is much more likely than the other, which has more or rarer faults. With this many
    lanes less than 0.1 % of the walks are lost (measured for the distances 3 to 9 and noise of 0.001
    and 0.0001).
    """
    rare = -math.log(median(grid.price) / grid.unit)
    return math.ceil(0.15 * (grid.top + 5) * rare / math.log(ratio[0] / ratio[1]))


def find_walks(
    circuit: stim.Circuit,
    *,
    every: bool = False,
    shared: bool = False,
    most: float | None = None,
    ratio: tuple[int, int] = (17, 15),
    mid: int | None = None,
    base: int | None = None,
    bits: int = 28,
    fine: int = 20,
    width: int = 80,
    loss: float = 1e-6,
    steps: int = 12,
    cut: float = 0.003,
) -> Walks:
    """Compute the certificate for the memory circuit of a surface code, or for a circuit with a part
    of this form, such as the value of one block after a lattice surgery.

    Args:
        circuit: The circuit, with one observable and coordinates for its qubits.
        every: Compute a lower end for every decoder. It is much smaller than the one for the
            decoders that read only the detectors of the strip, as matching does, because it counts
            only the flips that no other detector sees.
        shared: With ``every``: also count flips that other detectors see, if two of them look the
            same there, see :mod:`.shares`. The lower end is larger, and so is the certificate.
        most: Use only so much of the noise of each operation, see :func:`best_walks`.
        ratio: The step between two lanes, see :class:`.doors.Route`. Small steps lose less.
        mid: The lanes on each side of the middle one. Walks that leave the lanes do not count. By
            default there are enough of them for the distance and the noise, about 80 for distance 5
            and noise of 0.001.
        base: The bits of the weights of a run, by default 20, or 26 with ``shared``.
        bits: The bits of the numbers in the lanes.
        fine: The bits of the prices in the kernel's sums. The limits for several rivals grow by a
            factor of three for each level, and so do their errors. Therefore large distances need
            more bits here and in ``bits`` than small ones.
        width: The bits of a lane. They become more if the sums at a door need it.
        loss: Gaps with similar prices of single rivals share a limit for them, so that Lean has less
            to compute. This is how much of all walks one step of this may lose, see
            :func:`.classes.join_gaps`; with 0 each gap has its own prices.
        steps: With ``shared`` the number of steps in the search for the shares.
        cut: With ``shared`` how much of all walks the search may drop, so that the certificate is
            smaller, see :class:`.shares.Shares`.

    Raises:
        Unsupported: if the circuit or its matching graph does not have the form that is needed.
    """
    model, _ = error_model(circuit)
    strip = find_strip(matching_graph(model))
    if shared and not every:
        raise ValueError("flips that other detectors see are of use only for every decoder")
    asked, shift = circuit, [d for d, s in zip(strip.detectors, strip.side, strict=True) if s]
    if shift:
        asked = shifted(circuit, shift)
        strip = find_strip(matching_graph(error_model(asked)[0]))
    part, places = strip, places_of(strip, spots(circuit))
    if places is None:
        price = edge_prices(strip, read_circuit(asked))
        part, places = likely_part(strip, asked, price)
    if every:
        flips = independent(asked, part, every=True, shared=shared, most=most)
    else:
        only = None if part is strip else part
        flips = independent(asked, strip, most=most, within=only)
    marks = Marks(part, flips.text, _BITS) if shared else None
    grid = Grid(part, marks.price if marks else flips.price, places, _BITS)
    limits, ruler = Limits(grid), Ruler(grid, fine, 32 if fine <= 20 else 64)
    if mid is None:
        mid = _lanes(grid, ratio)
    route: Doors
    if marks:
        base = 26 if base is None else base
        route = Shares(grid, ruler, ratio, mid, base, bits, marks, steps, cut)
    else:
        route = Route(grid, ruler, ratio, mid, 20 if base is None else base, bits)
    while True:
        join_gaps(route, loss)
        table = Table(route, Forms(route, limits), width)
        if isinstance(route, Shares) and route.trim():
            continue
        while table.needs > table.width:
            table = Table(route, table.forms, table.needs)
        # wider lanes have other weights, and small ones can be zero again
        if table.width == width or not (isinstance(route, Shares) and route.trim()):
            break
        width = table.width
    return Walks(circuit, every, strip, part, shift, flips, limits, ruler, table)


def best_walks(circuit: stim.Circuit, *, every: bool = False, **options: Any) -> Walks:
    """The certificate with the largest lower end if the search may ignore a part of the noise.

    A decoder can add noise itself, so a lower end for less noise is one for the circuit, too. Each
    fault makes the walks with it more likely, but it is also a rival that all others have to pay
    for. If the noise is strong, then the bound is larger without a part of it. This function
    calls :func:`find_walks` with lower and lower limits for the noise of an operation, as long as
    that helps, which takes at least three searches.

    Args:
        circuit: The circuit.
        every: See :func:`find_walks`.
        options: Other options of :func:`find_walks`.

    Raises:
        TooStrong: if there is no positive bound for any limit that is tried.
        Unsupported: if the circuit does not have the form that is needed.
    """
    rates = [
        ins.gate_args_copy()[0]
        for ins in circuit.flattened()
        if stim.gate_data(ins.name).is_noisy_gate and any(ins.gate_args_copy())
    ]
    if not rates:
        raise Unsupported("a circuit without noise has no lower end")
    best: Walks | None = None
    top = most = max(rates)

    def better(limit: float) -> bool:
        nonlocal best, most
        try:
            most_of = None if limit == top else limit
            walks = find_walks(circuit, every=every, most=most_of, **options)
        except TooStrong:
            return False
        if walks.exact <= (best.exact if best else 0):
            return False
        best, most = walks, limit
        return True

    for step in range(_STEPS):
        if not better(top * _STEP**step) and best:
            break
    if best is None:
        raise TooStrong("the walks give no positive lower end for this noise")
    for limit in (most * _STEP**0.5, most / _STEP**0.5):
        if limit < top and better(limit):
            break
    return best


_HEADER = """open DecoderProof LerProof LerProof.Grid
set_option maxRecDepth 100000
set_option maxHeartbeats 0
set_option Elab.async false
"""

_CHECKS = """
theorem kinds_ok : ∀ K ∈ kinds, K.ok {circuit}.den flips.circuit.den = true := by
  have : (kinds.all fun K => K.ok {circuit}.den flips.circuit.den) = true := by decide +kernel
  exact List.all_eq_true.1 this
theorem less_noise :
    scatterOk {circuit}.den flips.circuit.den kinds {circuit}.ops flips.circuit.ops hints = true := by
  decide +kernel
theorem detectors : flips.circuit.detectors = {detectors} := by decide +kernel
theorem observables : flips.circuit.observables = {circuit}.observables := by decide +kernel
theorem single : flips.circuit.ops.all Op.single = true := by decide +kernel
theorem dens : 0 < {circuit}.den ∧ 0 < flips.circuit.den := by decide +kernel
theorem grid : B.sheet.gridOk = true := by decide +kernel
theorem ruler : B.ruler.allOk = true := by decide +kernel
theorem shape : B.sheet.book.shapeOk = true := by decide +kernel
theorem levels : (List.range (B.sheet.top + 1)).all B.sheet.book.levelsOk = true := by decide +kernel
theorem blocks : B.blocks.shapeOk = true := by decide +kernel
theorem starts : B.blocks.starts.all B.blocks.startOk = true := by decide +kernel
theorem masks : (List.range (B.blocks.count - 1)).all B.blocks.maskOk = true := by decide +kernel
theorem outs : (List.range (B.sheet.n + 2)).all B.blocks.outsOk = true := by decide +kernel
theorem ring : B.route.ringOk = true := by decide +kernel
theorem steps : B.account.shapeOk = true := by decide +kernel
theorem start : B.balance.startOk = true := by decide +kernel
theorem wide : 0 < B.account.width ∧ B.account.bits + B.route.base + B.account.fine < B.account.width := by
  decide +kernel
"""

_ALONE = """theorem named : B.sheet.namedOk spots flips.symptoms = true := by decide +kernel
theorem prices : B.sheet.lessFrom flips.circuit.den 0 flips.symptoms = true := by decide +kernel
"""

_SHARED = """theorem splits : B.pool.splitsOk spots flips.circuit.den B.out flips.symptoms B.ks = true := by
  decide +kernel
theorem bonds : B.pool.bondsOk = true := by decide +kernel
theorem marks : B.pool.marksOk = true := by decide +kernel
theorem free : (B.pool.crew B.balance.start).held = 0 := by decide +kernel
"""

_END = """
theorem forms : B.forms.ok B.sheet.book B.ruler.fine B.sheet.top = true :=
  Forms.ok_parts (by decide +kernel) gaps runs
theorem covers : B.sheet.book.Covers B.sheet.grid B.sheet.π :=
  Blocks.Facts.covers (T := B.blocks) ⟨grid, blocks, starts, masks, outs, rooms, places, bars⟩
{facts}
theorem proper : run.circuit.Proper := Circuit.proper_of_all (by decide +kernel)

/-- {program} -/
noncomputable abbrev noisy : Experiment := {noisy}

/-- The lower end for every decoder that gets this `s`, about the errors `T`: `D` is any function of `s`. -/
theorem lower_errors (D : Nat → Option Nat) : Derives D noisy noisy.noneOrOther .ge ({x} / {y}) :=
  {end} proper D ({shift}{gives}, single, _, _, _, _, _, _, _, flips.pass.read, flips.pass.rows,
    flips.pass.accounts, flips.pass.stretches⟩ (scatter_sound dens.1 dens.2 kinds_ok less_noise) detectors
    observables (by decide) value){done}

{last}
#print axioms lower
show_born lower "lower.txt"
show_statement run "statement.txt"
"""

_SHIFT = {
    True: "Circuit.gives_together one shift (fun _ => rfl) (",
    False: "Circuit.gives_together one shift (within_mask (by decide +kernel)) (",
}
"""The step from the observable together with some detectors to the observable, for every decoder and
for the readers of the strip."""

_CHECKED = """theorem facts : B.balance.Checked :=
  Grid.Balance.facts grid ruler shape (fun j hj => upto levels j (Nat.lt_succ_of_le hj)) covers ring
    teams forms steps wide doors rivals start
"""

_POOLED = """theorem facts : B.balance.Facts :=
  Grid.Balance.prices grid ruler shape (fun j hj => upto levels j (Nat.lt_succ_of_le hj)) covers ring
    forms steps wide doors rivals start
theorem shares : B.pool.Facts :=
  Grid.Pool.facts facts rfl gates crews bonds marks
"""


def _frames(stops: list[Stop], stop: Stop) -> tuple[int, int]:
    """How many rows of the ruler Lean compares for the single rivals of the first arcs behind a
    door, and of the last arcs in front of it.
    """
    first = sum(
        len(stops[fan.next].outs) if len(lot.arcs) == 1 else 1
        for fan in stop.fans
        for lot in fan.lots
    )
    return len(stop.ins) * first, len(stop.tails) * len(stop.outs)


def _costs(walks: Walks) -> dict[str, list[tuple[int, int]]]:
    """The time that Lean needs for the checks of each door, of each team, and of each form of a gap
    or a run, in milliseconds, and the memory in megabytes where it matters.
    """
    route = walks.table.route
    stops = route.stops
    # the numbers with a lane for each edge are larger than the rows of the walks from distance 7 on
    edges = walks.ruler.size * walks.ruler.wide / 8e6
    row = (2 * route.mid + 1) * walks.table.width / 8e6

    def main(i: int, stop: Stop) -> tuple[int, int]:
        lots = sum(len(fan.lots) for fan in stop.fans)
        rows = FIRST + 2 * walks.table.count + len(stop.ins) + len(stop.outs) + len(stop.tails)
        forms = len({gap for gap, _ in walks.table.forms.of[i]})
        # measured for distance 7: 80 numbers as large as all rows of the door for each form
        return 50 + 16 * len(stop.fans) + 7 * lots, int(2 * lots + 160 * forms * rows * row)

    def rivals(stop: Stop) -> tuple[int, int]:
        frames = sum(_frames(stops, stop))
        gaps = sum(map(len, stop.ins)) + sum(map(len, stop.outs))
        time = 50 + gaps + 2 * len(stop.tails) + (0.1 + 13 * edges) * frames
        # each comparison of many frames keeps about 16 numbers
        return int(time), int(16 * (edges + row) * frames)

    reach = walks.limits.reach
    lanes = reach.lanes * reach.width / 8e6  # the megabytes for the sums of a place

    def place(y: int) -> tuple[int, int]:
        groups = reach.under[y] + reach.beside[y]
        numbers = 5 * sum(len(xs) for _, xs in groups) + 15 * len(groups) + 100
        return 5 + int(numbers * (0.05 + lanes)), int(numbers * lanes)

    def team(members: list[int]) -> tuple[int, int]:
        return 5 + sum(len(fan.lots) for i in members for fan in stops[i].fans), 0

    def gate(stop: Stop) -> tuple[int, int]:
        return 20 + 10 * sum(len(lot.picks) for fan in stop.fans for lot in fan.lots), 0

    def crew(members: list[int], kinds: int) -> tuple[int, int]:
        picks = sum(len(lot.picks) for i in members for fan in stops[i].fans for lot in fan.lots)
        numbers = picks * kinds * (route.grid.bits + 12) / 8e6
        return int(10 + picks + kinds), int(3 * numbers)

    n, top = route.grid.n, route.grid.top
    more = {}
    if isinstance(route, Shares):
        more["gates"] = [gate(stop) for stop in stops]
        more["crews"] = [crew(c.members, len(c.kinds)) for c in route.crews]
    elif isinstance(route, Route):
        more["teams"] = [team(team_.members) for team_ in route.teams]
    return more | {
        "rooms": [(5, int(60 * lanes))] * (n + 2),
        "places": [place(y) for y in range(n + 1)],
        "bars": [(10 + n, int(4 * n * lanes))] * (top + 1),
        "doors": [main(i, stop) for i, stop in enumerate(stops)],
        "rivals": [rivals(stop) for stop in stops],
        # measured for distance 7, with 33 states of a window
        "gaps": [(500, 500)] * len(walks.table.forms.gaps),
        "runs": [(250, 250)] * len(walks.table.forms.runs),
    }


def _parts(costs: list[tuple[int, int]], time: int) -> list[tuple[int, int]]:
    """Cut a list into parts that need at most so much time, and not too much memory. Returns where
    each part starts and where it ends.
    """
    cuts, sums = [0], (0, 0)
    for i, cost in enumerate(costs):
        more = sums[0] + cost[0], sums[1] + cost[1]
        if i > cuts[-1] and (more[0] > time or more[1] > _SPACE):
            cuts.append(i)
            more = cost
        sums = more
    return list(pairwise([*cuts, len(costs)]))


def _door_in_parts(s: int, shared: bool) -> tuple[list[str], str]:
    """The checks of a door that are too large for one theorem, and the term that joins them."""
    stop = f"(B.route.stop {s})"
    checks = [
        f"B.route.stopFits {s} {stop}" if shared else f"B.route.stopOk B.route.calm {s} {stop}",
        f"B.route.gapsOk {s} {stop} && B.balance.lowDoorOk {s} && B.account.roomOk {s}",
        f"B.account.ownRowsOk {s}",
        f"B.account.gapRowsOk {s}",
    ]
    join = "Balance.partFits_of" if shared else "Balance.partOk_of"
    return checks, " ".join([join, *(f"doors_{s}_{i}" for i in range(4))])


def _rivals_in_parts(s: int, stop: Stop, parts: int) -> tuple[list[str], str]:
    """The same for the single rivals of the runs at a door, in at least so many slices."""
    checks = [
        f"Nat.beq (B.route.stop {s}).ins.length {len(stop.ins)} && "
        f"Nat.beq (B.route.stop {s}).tailCount {len(stop.tails)}"
    ]
    terms = [f"Balance.rivals_of rivals_{s}_0"]
    for check, count in (("soloOk", len(stop.ins)), ("tailsOk", len(stop.tails))):
        size, slices = max(1, -(-count // parts)), ""
        for low in range(0, max(1, count), size):
            slice_ = f"(Account.Slices.one rivals_{s}_{len(checks)})"
            slices = f"({slices}.join {slice_})" if slices else slice_
            checks.append(f"B.account.{check} {s} {low} {min(size, count - low)}")
        terms.append(slices)
    return checks, " ".join(terms)


def _checked(
    name: str, check: str, limit: str, costs: list[tuple[int, int]], stops: list[Stop]
) -> tuple[list[str], str]:
    """The Lean files with one kind of check, and the theorem that all numbers below a limit pass."""
    rivals = name == "rivals"
    claim = "B.balance.RivalsOk" if rivals else f"(fun i => ({check}) i = true)"
    theorems: list[str] = []
    times: list[tuple[int, int]] = []
    joined = ""
    for i, (low, after) in enumerate(_parts(costs, _THEOREM)):
        time = sum(time for time, _ in costs[low:after])
        space = sum(space for _, space in costs[low:after])
        checks: list[str] = []
        # a door at the far side has no runs, and other checks
        if space > _SPACE and name == "doors" and stops[low].fans:
            checks, term = _door_in_parts(low, "partFits" in check)
        elif space > _SPACE and rivals:
            checks, term = _rivals_in_parts(low, stops[low], -(-space // _SPACE))
        if checks:
            theorems += (f"{name}_{low}_{k} : ({c})" for k, c in enumerate(checks))
            term = f"Part.one ({term})"
        else:
            theorems.append(f"{name}{i} : (List.range' {low} {after - low}).all ({check})")
            term = f"(part {name}{i}).mono Balance.rivals_one" if rivals else f"part {name}{i}"
        # Lean gives the memory back only at the end of a process, so each part of a large door has its own
        count = max(1, len(checks))
        times += [(time // count, _SPACE if checks and not rivals else 0)] * count
        term = f"h.join ({term})" if joined else term
        joined += f"  have h : Part {claim} 0 {after} := {term}\n"
    files = [
        f"import WalksData\n{_HEADER}"
        + "".join(f"theorem {text} = true := by\n  decide +kernel\n" for text in theorems[low:high])
        for low, high in _parts(times, _MODULE)
    ]
    return files, (
        f"theorem {name} (i : Nat) (hi : i < {limit}) : {claim} i := by\n"
        f"{joined}  exact h i (Nat.zero_le i) hi\n"
    )


def _tables(table: Table) -> dict[str, str]:
    """The Lean files that compute all numbers of the certificate. Each one goes on where the one
    before it ends.
    """
    library = "ToldCircuit" if isinstance(table.route, Shares) else "AnyDecoder"
    files = {
        "WalksTables": f"""import LerProof.{library}
import LerProof.LoadWays
{_HEADER}
strip_tables B "ways.txt"
door_tables B "ways.txt"
"""
    }
    last = "WalksTables"
    sizes = [
        (2 * max(map(len, rows)) * table.block // 8, 0)
        for rows in zip(table.own, table.gap, strict=True)
    ]
    for i, (low, after) in enumerate(_parts(sizes, _ROWS)):
        files[f"WalksRows{i}"] = f"import {last}\n{_HEADER}\ndoor_rows B {low} {after}\n"
        last = f"WalksRows{i}"
    return files


def _modules(walks: Walks, last: str) -> dict[str, str]:
    """The other Lean files in the order in which they are compiled: the circuit, the checks of the
    doors, of their teams and of the forms in parts, and the rest with the theorem. All of them need
    the last one of the files with the tables.
    """
    grid = walks.table.route.grid
    mask = sum(1 << d for d in walks.keep)
    kinds = ", ".join(f"⟨{k.rates}, {k.flips}, {k.left}, {k.scale}⟩" for k in walks.flips.kinds)
    x, y = walks.bound.numerator, walks.bound.denominator
    first = f"import {last}\n"
    shift = ""
    if walks.shift:
        first += "import LerProof.Shift\n"
        shift = f"def shift : Nat := {sum(1 << d for d in walks.shift)}\n"
        shift += "theorem one : run.circuit.observables.length = 1 := by decide +kernel\n"
    out = {
        "WalksData": f"""{first}import LerProof.Blocks
import LerProof.LoadSymptoms
import LerProof.Task
{_HEADER}
stim_circuit run "circuit.stim"
matching_graph flips "edges.txt"
circuit_symptoms flips "flips.stim" "edges.txt"
door_account B
def spots : Nat := {pack(20, grid.detectors)}
def mask : Nat := {mask}
{shift}def kinds : List AsFlips := [{kinds}]
def hints : List (Nat × Nat × Nat) := {walks.flips.hints}
theorem upto {{p : Nat → Bool}} {{n : Nat}} (h : (List.range n).all p = true) (i : Nat) (hi : i < n) :
    p i = true :=
  List.all_eq_true.1 h i (List.mem_range.2 hi)
"""
    }
    parts: list[str] = []
    ends: list[str] = []
    costs = _costs(walks)
    shared = isinstance(walks.table.route, Shares)
    form = "fun i => B.forms.{0}Ok B.sheet.book B.ruler.fine B.sheet.top i (B.forms.{0} i)"
    shares = (
        (
            ("gates", "B.pool.gateOk", "B.route.count"),
            ("crews", "fun i => B.pool.crewOk i (B.pool.crews.get i)", "B.pool.crewCount"),
        )
        if shared
        else (("teams", "fun i => B.route.teamOk i (B.route.team i)", "B.route.crews"),)
    )
    for name, check, limit in (
        ("rooms", "B.blocks.roomOk", "B.sheet.n + 2"),
        ("places", "B.blocks.placeOk", "B.sheet.n + 1"),
        ("bars", "B.blocks.barOk", "B.sheet.top + 1"),
        ("doors", f"B.balance.{'partFits' if shared else 'partOk'}", "B.route.count"),
        ("rivals", "B.balance.rivalsOk", "B.route.count"),
        *shares,
        ("gaps", form.format("gap"), "B.forms.gapCount"),
        ("runs", form.format("run"), "B.forms.runCount"),
    ):
        files, theorem = _checked(name, check, limit, costs[name], walks.table.route.stops)
        for k, text in enumerate(files):
            parts.append(f"Walks{name.capitalize()}{k}")
            out[parts[-1]] = text
        ends.append(theorem)
    asked = "(run.circuit.together shift)" if walks.shift else "run.circuit"
    kept = asked if walks.every else f"({asked}.keep mask)"
    checks = _CHECKS.format(detectors=f"{kept}.detectors", circuit=asked)
    checks += _SHARED if shared else _ALONE
    out["WalksChecks"] = f"import WalksData\n{_HEADER}{checks}"
    step = quantum.last_step(walks.circuit)
    out["WalksResults"] = (
        f"import WalksData\nimport LerProof.{step.module}\nimport LerProof.DerivesQuantum\n{_HEADER}\n{step.head}"
    )
    imports = "".join(f"import {module}\n" for module in parts)
    if walks.every:
        noisy, program, end = "", "`T ← noise ; s := ∂T`: the circuit with its noise.", "_every"
    else:
        noisy, end = f".only {mask}", ""
        program = f"`T ← noise ; s := ∂T & {mask}`: the detectors in the mask."
    if shared:
        gives = "shares.gives_every facts rfl free ⟨⟨_, _, splits⟩"
    else:
        gives = f"facts.gives_{'every' if walks.every else 'strip'} ⟨named, prices"
    last = step.theorem(
        "lower",
        "lower_errors D",
        "(D : Nat → Option Nat)",
        "D" if walks.every else f"(fun d => D (d &&& {mask}))",
        f"(Circuit.{'shows_all' if walks.every else 'shows_only'} proper{'' if walks.every else ' _'})",
        f".ge ({x} / {y})",
    )
    end = _END.format(
        last=f"/-- The lower end for every such decoder: the probability of the results by Born's rule. -/\n{last}",
        facts=_POOLED if shared else _CHECKED,
        program=program,
        noisy=f"(run.circuit.withNoise proper){noisy}",
        end=f"lower_end{end}",
        gives=gives.replace(" ", f" (x := {x}) (y := {y}) ", 1),
        shift=_SHIFT[walks.every] if walks.shift else "",
        done=")" if walks.shift else "",
        x=x,
        y=y,
    )
    out["WalksProof"] = f"""import WalksChecks
import WalksResults
import LerProof.ShowBorn
{imports}{_HEADER}
theorem value : {x} * 2 ^ B.balance.unit ≤ {y} * B.balance.floorN := by decide +kernel
{chr(10).join(ends)}
{end}"""
    return out


def write_walks(folder: Path, walks: Walks) -> list[list[str]]:
    """Write the circuit, the certificate and the Lean files. Returns the names of the Lean modules
    in groups. The modules of a group need those of the groups before it. The last one,
    ``WalksProof``, has the theorem.
    """
    folder.mkdir(parents=True, exist_ok=True)

    def put(name: str, text: str) -> None:
        (folder / name).write_text(text, encoding="utf8", newline="\n")

    route = walks.table.route
    if isinstance(route, Shares):
        shown = [
            ([d for d in walks.keep if s.detectors >> d & 1], [0] * s.observable)
            for s in route.symptoms.symptoms
        ]
    else:
        edges = (walks.part.edges[e] for e in route.grid.order)
        shown = [(list(e.detectors), list(e.observables)) for e in edges]
    put("circuit.stim", circuit_text(walks.circuit))
    put("flips.stim", walks.flips.text)
    put(
        "edges.txt",
        "".join(f"1 | {' '.join(map(str, a))} | {' '.join(map(str, b))}\n" for a, b in shown),
    )
    with long_numbers():
        put("ways.txt", "\n".join(ways(walks.table)) + "\n")
        tables = _tables(walks.table)
        modules = _modules(walks, [*tables][-1])
        for name, text in (tables | modules).items():
            put(f"{name}.lean", text)
    first, *parts, last = modules
    return [*([module] for module in (*tables, first)), parts, [last]]


def _marks(folder: Path, first: list[str], modules: list[str]) -> dict[str, str]:
    """For each module a number that changes with all that its proofs depend on. All others need the
    first ones.
    """
    common = sha256(lean.fingerprint().encode())
    for name in (
        "circuit.stim",
        "flips.stim",
        "edges.txt",
        "ways.txt",
        *(f"{m}.lean" for m in first),
    ):
        common.update((folder / name).read_bytes())
    return {
        module: sha256(common.digest() + (folder / f"{module}.lean").read_bytes()).hexdigest()
        for module in modules
    }


def prove_walks(
    folder: Path,
    circuit: stim.Circuit,
    walks: Walks | None = None,
    *,
    memory: int = 6000,
    workers: int = 1,
) -> lean.Proved:
    """Have Lean check the lower end from walks. The theorem is ``lower`` in
    ``folder/WalksProof.lean``.

    :attr:`Walks.readers` says for which decoders the bound holds. With ``every=False`` these are the
    decoders that read only the detectors of the strip, and the theorem says nothing about others.

    The checks are in many files, and each one that Lean has accepted is kept. If the work is
    interrupted, a second call with the same folder goes on with the next file.

    Args:
        folder: Where the files are written.
        circuit: The circuit.
        walks: The certificate, by default ``best_walks(circuit)``.
        memory: The limit for each Lean process, in megabytes.
        workers: How many Lean processes run at the same time. Each one needs 2 GB at distance 5 and
            up to 4 GB at distance 7.

    Raises:
        LeanError: if Lean refuses the certificate, if the proof uses other axioms than those of
            Lean's logic, or if the theorem is about another circuit.
    """
    walks = walks or best_walks(circuit)
    *first, parts, (last,) = write_walks(folder, walks)
    start, bound = time.time(), walks.bound
    del walks  # at distance 9 these are 2 GB, which Lean can use
    tables = [module for modules in first for module in modules]
    marks = _marks(folder, tables, [*tables, *parts])

    def check(module: str) -> None:
        done, mark = folder / f"{module}.done", marks[module]
        if (folder / f"{module}.olean").exists() and done.exists() and done.read_text() == mark:
            return
        lean.compile_file(folder, module, memory=memory, stop=stop)
        done.write_text(mark)

    pool, stop = ThreadPoolExecutor(max_workers=workers), Event()
    try:
        for modules in (*first, parts):
            for work in [pool.submit(check, module) for module in modules]:
                while not work.done():  # on Windows, Ctrl-C does not end a wait for a thread
                    time.sleep(0.01)
                work.result()  # which raises the first error
    except KeyboardInterrupt:
        stop.set()
        raise
    finally:
        pool.shutdown(cancel_futures=True)
    said = lean.compile_file(folder, last, memory=memory)
    found = lean.proved(folder, "lower", said, time.time() - start)
    if found.value != bound:
        raise lean.LeanError(f"the theorem has the bound {found.value} instead of {bound}")
    lean.compare(folder / "statement.txt", read_circuit(circuit))
    quantum.compare(folder, circuit)
    return found
