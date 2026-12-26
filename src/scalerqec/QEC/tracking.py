"""What is known about the qubits of a circuit: the method of Gottesman and Knill, with a list of
outcomes for every operator.

A Pauli operator is an integer with two bits for every qubit, X = 1 and Z = 2 (Y = 3), qubit 0 at
the lowest bits. Signs are left out: they say which value of a certain sum of outcomes is the right
one, and Stim finds this out.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import reduce
from itertools import chain
from operator import or_, xor
from typing import Any, NamedTuple

BITS = {"X": 1, "Z": 2, "Y": 3}


def operator_on(letter: str, places: Iterable[int]) -> int:
    """The operator with this letter on these qubits."""
    return sum(BITS[letter] << 2 * int(q) for q in places)


def clash(a: int, b: int) -> bool:
    """Whether two operators anticommute: they differ on an odd number of the qubits that both act
    on.
    """
    # on the lower bit of every qubit; the upper bits have no meaning
    both = (a & (b >> 1)) ^ ((a >> 1) & b)
    size = (both.bit_length() + 1) // 2
    return (both & (((1 << (2 * size)) - 1) // 3)).bit_count() % 2 == 1


class Span:
    """Vectors over two values, as integers, with elimination."""

    def __init__(self, vectors: Iterable[int] = ()) -> None:
        self.pivots: dict[int, tuple[int, int]] = {}
        self.count = 0
        for v in vectors:
            self.add(v)

    def add(self, v: int) -> bool:
        """Whether the vector is independent of all before it.

        Its number is the number of calls so far.
        """
        rest, used = self.reduce(v)
        if rest:
            self.pivots[rest.bit_length()] = rest, used ^ (1 << self.count)
        self.count += 1
        return rest > 0

    @property
    def rank(self) -> int:
        """The number of independent vectors."""
        return len(self.pivots)

    def basis(self) -> list[int]:
        """Independent vectors with the same sums as those that were added."""
        return [v for v, _ in self.pivots.values()]

    def reduce(self, v: int) -> tuple[int, int]:
        """What is left of v after adding vectors of the span, and the numbers of those that sum to
        the difference. Vectors that differ by one of the span leave the same, and the rest of a sum
        is the sum of the rests.
        """
        used, todo = 0, v
        while todo:
            size = todo.bit_length()
            if size in self.pivots:
                other, others = self.pivots[size]
                v, todo, used = v ^ other, todo ^ other, used ^ others
            else:
                todo ^= 1 << (size - 1)
        return v, used


def relations(vectors: Iterable[int]) -> list[int]:
    """A basis of the sets of vectors whose sum is zero, one bit for every vector."""
    span, found = Span(), []
    for i, v in enumerate(vectors):
        if not span.add(v):
            found.append(span.reduce(v)[1] | 1 << i)
    return found


class Known(NamedTuple):
    """An operator whose value is the sum of some outcomes.

    It rests on nothing that is older than the step `age`: no outcome and no preparation.
    """

    operator: int
    records: frozenset[int]
    age: int = 0


def split(known: list[Known], value: Callable[[int], int]) -> tuple[list[Known], list[Known]]:
    """Operators with independent values, and products of the others with these that have the value
    0. The value is linear.
    """
    span, independent, zero = Span(), [], []
    for x in known:
        v = value(x.operator)
        rest, used = span.reduce(v)
        if rest:
            span.add(v)
            independent.append(x)
            continue
        operator, records, age = x
        for n, other in enumerate(independent):
            if used >> n & 1:
                operator, records, age = (
                    operator ^ other.operator,
                    records ^ other.records,
                    min(age, other.age),
                )
        zero.append(Known(operator, records, age))
    return independent, zero


def newest_first(known: Iterable[Known]) -> list[Known]:
    """In this order `split` multiplies each operator only by newer ones."""
    return sorted(known, key=lambda x: -x.age)


def qubits(operator: int) -> Iterator[int]:
    """The qubits on which an operator acts, in rising order."""
    while operator:
        q = ((operator & -operator).bit_length() - 1) // 2
        yield q
        operator &= ~(3 << 2 * q)


def clashes(others: Sequence[int]) -> Callable[[int], int]:
    """A function that tells with which of these operators another one anticommutes, one bit for
    each. Only those that share a qubit are looked at.
    """
    at = _by_qubit(others)

    def found(operator: int) -> int:
        near = {i for q in qubits(operator) for i in at.get(q, ())}
        return sum(1 << i for i in near if clash(operator, others[i]))

    return found


def _by_qubit(operators: Iterable[int]) -> dict[int, list[int]]:
    at = defaultdict(list)
    for i, operator in enumerate(operators):
        for q in qubits(operator):
            at[q].append(i)
    return at


class Certain(NamedTuple):
    """Outcomes with a certain sum, and the label of the check that completes it."""

    records: frozenset[int]
    label: Any


class Check(NamedTuple):
    """The value of a check: the outcomes whose sum it is (None: nothing tells it yet), the label of
    the check, and its age, as for `Known`.
    """

    records: frozenset[int] | None
    label: Any
    age: int = 0


class Tracker:
    """What is known in a circuit that grows step by step.

    There are two kinds of knowledge. The checks have their values whatever the logical qubits do,
    and an outcome that they foretell completes a detector. The operators in `logic` say something
    about the logical qubits, often together with reference qubits that the circuit does not touch,
    and an outcome that they foretell completes an observable. No product of all these operators is
    the identity. So no observable is a product of detectors.

    The caller says after each step which logical operators the code has now. A product of checks
    that are not measured any more becomes a part of `logic` if it clashes with one of them: after a
    lattice surgery, this is the product of logical operators that was measured.

    Often there are several ways to tell a value. The one that rests on the newest outcomes and
    preparations is kept. Otherwise the detectors of a long circuit would reach back further and
    further, and one error would change more and more of them.

    If the checks of a code depend on each other, as on a torus, some sums of outcomes of one and
    the same round are certain. They are not looked for in every round, as in `css_memory`, but only
    when qubits are read.

    Attributes:
        checks: For every check what tells its value.
        logic: Operators of logical and reference qubits with a known value.
        told: The same for reference qubits alone: what the outcomes have told about the state at
            the beginning.
        observables: Sums of outcomes that are certain because of `logic`.
        references: Two bits for every reference qubit.
        step: How often something new was learned.
    """

    def __init__(self) -> None:
        self.checks: dict[int, Check] = {}
        self.logic: list[Known] = []
        self.told: list[Known] = []
        self.observables: list[frozenset[int]] = []
        self.references = self.step = 0

    def copy(self) -> Tracker:
        """A tracker with the same knowledge that can go on in another way."""
        other = Tracker()
        other.checks, other.references, other.step = dict(self.checks), self.references, self.step
        other.logic, other.told, other.observables = (
            list(self.logic),
            list(self.told),
            list(self.observables),
        )
        return other

    def gate(self, image: Callable[[int], int]) -> None:
        """Every operator P becomes U P U^-1."""
        self.checks = {image(operator): check for operator, check in self.checks.items()}
        self.logic = [Known(image(x.operator), x.records) for x in self.logic]

    def learn(self, checks: Iterable[tuple[int, frozenset[int] | None, Any]]) -> None:
        """New checks, such as those of new qubits: the operator of each, the outcomes that tell its
        value, and its label.
        """
        self.step += 1
        self.checks |= {
            operator: Check(records, label, self.step) for operator, records, label in checks
        }

    def prepare(
        self,
        singles: dict[int, Any],
        operators: Sequence[int],
        labels: Sequence[Any],
        logicals: Sequence[int],
    ) -> list[int]:
        """New qubits, each with an operator (and a label for it) whose value is known.

        Of the products of these, some are products of the checks that come next, some say something
        about the logical qubits, and these are returned, and the others are random after the first
        round.
        """
        told, meaning = clashes(operators), clashes(logicals)
        hurt = [Known(x, frozenset()) for x in singles if told(x)]
        random, products = split(hurt, told)
        lasting, sure = split(
            [Known(x, frozenset()) for x in singles if not told(x)] + products, meaning
        )
        self.logic += lasting
        group = Span(singles)
        # checks with a known value, as they are
        whole = {x: label for x, label in zip(operators, labels) if not group.reduce(x)[0]}
        span = Span(whole)
        whole |= {x.operator: singles.get(x.operator) for x in sure if span.add(x.operator)}
        self.learn(
            (x, frozenset(), label)
            for x, label in (whole | {x.operator: singles[x.operator] for x in random}).items()
        )
        return [x.operator for x in lasting]

    def unknown(self, operators: Sequence[int]) -> list[int]:
        """Those of these checks whose value no outcome tells yet."""
        nearby = _Nearby(self.checks)
        return [
            x
            for x in operators
            if (self.checks[x].records if x in self.checks else nearby.explain(x)[1]) is None
        ]

    def hit(self, operator: int, records: Iterable[int]) -> None:
        """This operator has hit the qubits if the sum of these outcomes is 1.

        So they tell the signs of all operators that anticommute with it.
        """
        records = frozenset(records)
        self.checks = {
            x: c._replace(records=c.records ^ records)
            if c.records is not None and clash(x, operator)
            else c
            for x, c in self.checks.items()
        }
        self.logic = [
            Known(x.operator, x.records ^ records) if clash(x.operator, operator) else x
            for x in self.logic
        ]

    def measure(
        self,
        operators: Sequence[int],
        values: Iterable[Iterable[int]],
        labels: Sequence[Any],
        logicals: Sequence[int],
        partly: bool = False,
    ) -> list[Certain]:
        """All checks of a code are measured: for each of them the outcomes whose sum is its value.

        They replace the checks that were known before. If they are only a part of the checks
        (`partly`), what is known about the others stays. Returns the detectors.
        """
        values = [frozenset(records) for records in values]
        self.step += 1
        new = {
            operator: Check(records, label, self.step)
            for operator, records, label in zip(operators, values, labels)
        }
        nearby: _Nearby | None = None
        found: list[Certain] = []
        fresh: list[int] = []
        news: dict[int, Any] = {}
        for i, (operator, records, label) in enumerate(zip(operators, values, labels)):
            if operator in self.checks:
                before = self.checks[operator].records
            else:
                nearby = nearby or _Nearby(self.checks)
                known, before = nearby.explain(operator)
                if not known:
                    fresh.append(operator)
            if before is None:
                news[i] = label
            else:
                found.append(Certain(before ^ records, label))
        left = newest_first(
            Known(operator, x.records, x.age)
            for operator, x in self.checks.items()
            if operator not in new and x.records is not None
        )
        if fresh:
            told = clashes(fresh)
            products = self._commute([x for x in left if told(x.operator)], told)
            left = [x for x in left if not told(x.operator)] + products
        meaning = clashes(logicals)
        rest: dict[int, Check] = {}
        lasting: list[Known] = []
        if partly:
            ours, span = reduce(or_, operators, 0), Span(operators)
            ours |= ours >> 1 | ours << 1
            others, mine = (
                [x for x in left if (not x.operator & ours) == apart] for apart in (True, False)
            )
            part = lambda x: span.reduce(x)[0]
            kept, left = split(split(others, part)[0] + mine, part) if mine else ([], [])
            told = clashes(fresh)
            rest = {
                x: c
                for x, c in self.checks.items()
                if c.records is None and x not in new and not told(x)
            }
            rest |= {
                x.operator: Check(
                    x.records,
                    self.checks[x.operator].label if x.operator in self.checks else None,
                    x.age,
                )
                for x in others + kept
            }
        else:
            # what says something about the logical qubits, and products of the rest that say
            # nothing about them
            lasting, left = split(left, meaning)
        # what was known may be a product of several checks that are new, each of which is random
        if news and left:
            nearby = _Nearby({x: Check(frozenset([i]), None) for i, x in enumerate(operators)})
            span = Span()
            for operator, before, _ in left:
                factors = nearby.explain(operator)[1] or frozenset()
                random = [i for i in news if i in factors]
                if random and span.add(sum(1 << i for i in random)):
                    found.append(
                        Certain(reduce(xor, (values[i] for i in factors), before), news[random[0]])
                    )
        self.checks = new | rest
        self.logic += lasting
        if fresh or lasting:
            self._settle(meaning)
        return found

    def ask(self, operator: int, records: frozenset[int]) -> frozenset[int] | None:
        """An operator that commutes with all checks is measured.

        Returns the outcomes with a certain sum if its value was known. Otherwise it is now.
        """
        self.step += 1
        self._commute([], lambda x: int(clash(x, operator)))
        span = Span()
        records_of: list[frozenset[int] | None] = []
        for x, some in chain(
            ((x.operator, x.records) for x in [*self.logic, *self.told]),
            ((x, c.records) for x, c in self.checks.items()),
        ):
            span.add(x)
            records_of.append(some)
        rest, used = span.reduce(operator)
        if rest:
            self.logic.append(Known(operator, records, self.step))
            return None
        for i, part in enumerate(records_of):
            if used >> i & 1:
                if part is None:
                    return None
                records = records ^ part
        return records

    def read(
        self,
        outcomes: dict[int, tuple[int, int]],
        operators: Sequence[int],
        logicals: Sequence[int],
    ) -> list[Certain]:
        """Single qubits are measured, and leave the circuit: for each of them the letter (1, 2 or
        3) and the number of its outcome. The checks and the logical operators are those of the code
        after that. Returns the detectors.
        """

        def told(operator: int) -> int:
            return sum(
                1 << q
                for q in qubits(operator)
                if q in outcomes and operator >> 2 * q & 3 != outcomes[q][0]
            )

        def rest(x: Known) -> Known:
            mine = [q for q in qubits(x.operator) if q in outcomes]
            return Known(
                x.operator ^ sum(outcomes[q][0] << 2 * q for q in mine),
                x.records ^ {outcomes[q][1] for q in mine},
                x.age,
            )

        self.step += 1
        found: list[Certain] = []
        hurt: list[Known] = []
        fresh: set[int] = set()
        before, self.checks = self.checks, {}

        def keep(operator: int, records: frozenset[int] | None, label: Any, age: int) -> None:
            """What is left of a check on the other qubits.

            If nothing is, or if it is known already, the outcomes complete a detector.
            """
            left, now, _ = rest(Known(operator, records or frozenset()))
            others = self.checks.get(left) if left else Check(frozenset(), None)
            if others is None or others.records is None and records is not None:
                self.checks[left] = Check(None if records is None else now, label, age)
                if left != operator:
                    fresh.add(left)
            elif records is not None and others.records is not None:
                found.append(Certain(now ^ others.records, label))
                if left and (age, -len(now)) > (others.age, -len(others.records)):
                    self.checks[left] = Check(now, others.label or label, age)

        for operator, check in before.items():
            if not told(operator):
                keep(operator, *check)
            elif check.records is not None:
                hurt.append(Known(operator, check.records, check.age))
        products = self._commute(hurt, told)
        self.logic = [rest(x) for x in self.logic]
        meaning = clashes(logicals)
        lasting, products = split(
            newest_first(products), lambda x: meaning(rest(Known(x, frozenset())).operator)
        )
        self.logic += map(rest, lasting)
        for x in products:
            keep(x.operator, x.records, None, x.age)
        if fresh:
            found += self._compare(fresh, {*operators})
        self._settle(meaning)
        return found

    def _compare(self, fresh: set[int], code: set[int]) -> list[Certain]:
        """Operators whose value has just become known can be products of others with a known value,
        and complete detectors. Of the factors, one that is no check of the code goes. If the checks
        of a code depend on each other, they all stay.
        """
        known = sorted(
            (x for x, c in self.checks.items() if c.records is not None),
            key=lambda x: (0, x in fresh) if x in code else (1, -self.checks[x].age),
        )
        span, found = Span(), []
        for x in known:
            rest, used = span.reduce(x)
            span.add(x)
            if rest or (x in code and x not in fresh):
                continue
            factors = {
                y: self.checks[y] for y in (x, *(y for i, y in enumerate(known) if used >> i & 1))
            }
            values = {y: c.records for y, c in factors.items() if c.records is not None}  # all
            total = reduce(xor, values.values())
            found.append(Certain(total, next((c.label for c in factors.values() if c.label), None)))
            if x not in code:
                oldest = min(reversed(factors), key=lambda y: factors[y].age)
                if oldest != x:  # the others tell its value, too
                    self.checks[oldest] = Check(
                        total ^ values[oldest],
                        factors[oldest].label,
                        min(c.age for y, c in factors.items() if y != oldest),
                    )
                del self.checks[x]
        return [x for x in found if x.records]

    def _commute(self, hurt: list[Known], told: Callable[[int], int]) -> list[Known]:
        """After new measurements, only operators that commute with them are known.

        Logical operators are multiplied by checks, and by each other if this is not enough. `told`
        says with which of the measurements an operator clashes; all checks in `hurt` do. Returns
        their products that do not.
        """
        helpers, products = split(newest_first(hurt), told)
        clear: list[Known] = []
        others: list[Known] = []
        for x in self.logic:
            (others if told(x.operator) else clear).append(x)
        self.logic = clear + split(helpers + others, told)[1]
        return products

    def _settle(self, meaning: Callable[[int], int]) -> None:
        """Logical operators whose product is a product of checks: the outcomes of these checks are
        what was measured.
        """
        self.logic, trivial = split(self.logic, meaning)
        if not trivial:
            return
        nearby = _Nearby(self.checks)
        for operator, records, _ in trivial:
            if data := operator & ~self.references:
                known, before = nearby.explain(data)
                if not known and data != operator:
                    raise RuntimeError(
                        "a product of logical operators commutes with all of them, but it is no "
                        "product of checks: this is a bug, please report it"
                    )
                # such as the state of a qubit from the preparation, before the checks were measured
                if not known:
                    self.checks[data] = Check(records, None)
                    nearby = _Nearby(self.checks)
                if before is None:
                    continue
                records ^= before
            self._tell(Known(operator & self.references, records))

    def _tell(self, x: Known) -> None:
        rest, used = Span(y.operator for y in self.told).reduce(x.operator)
        if rest:
            self.told.append(x)
            return
        records = x.records
        for i, y in enumerate(self.told):
            if used >> i & 1:
                records ^= y.records
        self.observables.append(records)


class _Nearby:
    """Finds products of checks, close to the operator that they explain."""

    def __init__(self, checks: dict[int, Check]) -> None:
        self.operators, self.records = list(checks), [x.records for x in checks.values()]
        self.at = _by_qubit(self.operators)

    def explain(self, operator: int) -> tuple[bool, frozenset[int] | None]:
        """Whether an operator is a product of checks, and the outcomes that tell its value, if they
        are known.
        """
        span = Span()
        members: list[int] = []
        ring = self._around([operator], set())
        if any(clash(operator, self.operators[i]) for i in ring):
            return False, None
        seen = set(ring)
        while ring:
            for i in ring:
                span.add(self.operators[i])
            members += ring
            rest, used = span.reduce(operator)
            if not rest:
                total: frozenset[int] = frozenset()
                for n, i in enumerate(members):
                    if used >> n & 1:
                        part = self.records[i]
                        if part is None:
                            return True, None
                        total ^= part
                return True, total
            ring = self._around([self.operators[i] for i in ring], seen)
            seen.update(ring)
        return False, None

    def _around(self, operators: Iterable[int], seen: set[int]) -> list[int]:
        return sorted(
            {i for operator in operators for q in qubits(operator) for i in self.at.get(q, ())}
            - seen
        )
