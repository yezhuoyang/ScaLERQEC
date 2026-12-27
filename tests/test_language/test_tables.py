"""Functions from bits to bits, as tables."""

import itertools
import random

import numpy as np
import pytest

from scalerqec.language.tables import Table


@pytest.mark.parametrize(("inputs", "outputs"), [(0, 1), (1, 1), (3, 2), (5, 8), (4, 70), (10, 3)])
def test_a_table_has_the_values_of_its_function(inputs, outputs):
    chance = random.Random(inputs)
    wires = [[chance.randrange(2) for _ in range(inputs)] for _ in range(outputs)]

    def function(*bits):
        return [any(b and w for b, w in zip(bits, row)) ^ (len(row) % 2) for row in wires]

    table = Table.of(function, inputs, outputs)
    rows = list(itertools.product((False, True), repeat=inputs))
    chance.shuffle(rows)
    found = table(np.array(rows, bool).reshape(len(rows), inputs))
    assert found.dtype == bool
    assert found.tolist() == [function(*row) for row in rows]


def test_the_first_bit_is_the_lowest():
    table = Table.of(lambda a, b, c: (b, c and not a), 3, 2)
    assert table.values == (0, 0, 1, 1, 2, 0, 3, 1)
    assert table == Table(3, 2, (0, 0, 1, 1, 2, 0, 3, 1))
    assert table([[0, 1, 1]]).tolist() == [[True, True]]


def test_one_result_without_a_list():
    assert Table.of(lambda a, b: a != b, 2, 1).values == (0, 1, 1, 0)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Table.of(lambda *b: b[0], 17, 1), "0 to 16 bits as arguments, not 17"),
        (lambda: Table.of(lambda a: a, 1, 0), "at least one bit"),
        (
            lambda: Table.of(lambda a: (a, a), 1, 1),
            r"gives \(False, False\) for \(0,\), which is not 1",
        ),
        (lambda: Table.of(lambda a: 2, 1, 1), "gives 2 for"),
        (lambda: Table.of(lambda a: [a], 1, 2), r"gives \[False\] for \(0,\), which is not 2 bits"),
        (lambda: Table.of(lambda a: None, 1, 1), "gives None for"),
        (lambda: Table(1, 1, (0,)), "has 2 values, not 1"),
        (lambda: Table(1, 1, (0, 2)), "the value 2 has more bits than the function gives, 1"),
        (lambda: Table.of(lambda a: a, 1, 1)([True]), "needs rows of 1 bits"),
    ],
)
def test_wrong_tables(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_the_largest_table():
    table = Table.of(lambda *bits: sum(bits) % 2, 16, 1)
    rows = np.random.default_rng(1).integers(0, 2, (1000, 16))
    assert (table(rows)[:, 0] == rows.sum(1) % 2).all()
