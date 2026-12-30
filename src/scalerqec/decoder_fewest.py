"""The search for the fewest errors, for every number of errors: ``decoders.fewest(errors, near)``.

It is one program with two numbers in it, and it has one derivation in Lean for all of them: ``Fewest K q`` in
``DecoderProof/Fewest.lean``, for up to ``K`` errors and ``2^q`` errors at each detector.
"""

from __future__ import annotations

from collections.abc import Callable

from .decoder_words import (
    Errors,
    Graph,
    L,
    Syndrome,
    answer,
    array,
    bits,
    boundary,
    comes_before,
    ghost,
    invariant,
    require,
    rest,
    size,
    total,
)
from .language.words import at_most, ensures, implies, xor


def turns(errors: int, near: int) -> int:
    """How many turns the search takes at most, and one more. ``errors`` edges may be chosen, and ``near`` are tried at each detector.

    With one edge that may still come, it is known without a turn if an edge is the last one. So for ``a`` more edges a level takes
    ``near·u(a) + 1`` turns, where ``u(a)`` is the sum of 0, 2, ``2·near``, ``2·near²``, …, with ``a`` terms.
    """
    found, below = 1, 0
    for a in range(errors + 1):
        found += near * below + 1
        below += 2 * near ** (a - 1) if a else 0
    return found


def proved(K: int, q: int) -> bool:
    """Whether the derivation covers these numbers: the turns must fit into a word."""
    return 0 <= K < 2000 and 2 <= q < 20 and turns(K, 2**q) < 2**32


def program(K: int, q: int) -> Callable[..., int]:
    """The search for sets with at most ``K`` edges in graphs with at most ``2^q`` edges at each detector."""
    NEAR, OPEN, LEVELS, TURNS = 2**q, K + 1, K + 2, turns(K, 2**q)

    def explains(g, s, x):
        return all(s[d] == xor(x[i] for i in g.near[d]) for d in range(g.detectors))

    def few(g):
        return all(sum(1 for h in g.near[d]) <= NEAR for d in range(g.detectors))

    def below(ways, a):
        return ways * sum(2 << q * i >> q for i in range(a))

    def passes(g, t, c, most, j, h):
        return c + sum(1 for u in g.ends[h]) + most <= most * j + 2 * sum(t[u] for u in g.ends[h])

    def left(g, s, e, m, a, d):
        # what is left of the syndrome at d, with the edges above level a
        return s[d] ^ xor(
            (a < u) * (u < m + 1) * xor(i == e[u] for i in g.near[d]) for u in range(LEVELS)
        )

    def new(e, m, a, h):
        # the edge h is not chosen above level a
        return all(e[u] != h for u in range(LEVELS) if a < u and u <= m)

    def Fewest(g: Graph, s: Syndrome, T: Errors) -> int:
        """The first of the smallest sets with this syndrome, by a search. Up to m edges are allowed, first m = 0, then one more each time.
        At level j the edges e[j + 1], …, e[m] are chosen, and j more may come. Take the first detector that is still lit: a set
        with this syndrome and these edges has another edge there. So try each edge there, in the order of their numbers, and go
        back if there is none. An edge is no use if j − 1 more edges cannot put out what it leaves lit.
        """
        ensures(
            total,
            answer is None
            or any(
                boundary(C) == s
                and answer == L(C)
                and all(
                    size(C) < size(T) or (size(C) == size(T) and comes_before(C, T))
                    for T in Errors
                    if boundary(T) == s
                )
                for C in Errors
            ),
        )
        ensures(
            answer is not None,
            when=s == boundary(T)
            and size(T) <= K
            and g.edges < 2**20
            and g.detectors < 2**20
            and all(size(g.near[d]) <= NEAR for d in range(g.detectors)),
        )
        require(g.edges < 2**20 and g.detectors < 2**20)
        x = bits(g.edges)  # the chosen edges
        t = bits(g.detectors)  # what is left of the syndrome
        e = array(LEVELS)
        v = ghost(array(LEVELS))  # the first detector that was lit when e[j] was chosen
        tried = array(LEVELS)  # at level j all edges below tried[j] have been tried
        ways = array(NEAR)
        todo = ghost(array(LEVELS))
        most = 0  # the most detectors at an edge
        for h in range(g.edges):
            invariant(
                most <= g.detectors and all(sum(1 for d in g.ends[i]) <= most for i in range(h))
            )
            invariant(all(x[i] == 0 for i in range(g.edges)))
            n = 0
            for _d in g.ends[h]:
                invariant(n + sum(1 for b in rest) == sum(1 for b in g.ends[h]))
                n += 1
            if most < n:
                most = n
        for d in range(g.detectors):
            invariant(all(t[u] == s[u] for u in range(d)))
            t[d] = s[d]
        found = 0
        m = 0
        j = 0
        tried[0] = 0
        todo[0] = NEAR
        move = g.edges
        while not found and m <= K:
            at_most(TURNS)
            invariant(
                most <= g.detectors
                and all(sum(1 for d in g.ends[i]) <= most for i in range(g.edges))
            )
            invariant(rest <= TURNS)
            invariant(m < LEVELS and j <= m)
            # an edge that has just moved has not changed t yet
            invariant(
                all(
                    t[d] == s[d] ^ xor(x[i] ^ (i == move) for i in g.near[d])
                    for d in range(g.detectors)
                )
            )
            invariant(sum(x[i] for i in range(g.edges)) + j == m)
            invariant(
                all(
                    any(j < a and a <= m and e[a] == i for a in range(LEVELS))
                    for i in range(g.edges)
                    if x[i] == 1
                )
            )
            invariant(
                all(
                    e[a] < g.edges and x[e[a]] == 1 and all(e[b] != e[a] for b in range(a) if j < b)
                    for a in range(LEVELS)
                    if j < a and a <= m
                )
            )
            # a set T with this syndrome does not have fewer than m edges
            invariant(implies(explains(g, s, T), m <= sum(T[i] for i in range(g.edges))))
            # The search is ordered: at each level where edges have been tried, v[a] is the first detector that is lit there. The chosen
            # edge is at v[a], and it is the last one that has been tried.
            invariant(
                all(
                    tried[a] == 0
                    or (
                        v[a] < g.detectors
                        and left(g, s, e, m, a, v[a]) == 1
                        and all(left(g, s, e, m, a, d) == 0 for d in range(g.detectors) if d < v[a])
                    )
                    for a in range(LEVELS)
                    if j <= a and a <= m
                )
            )
            invariant(
                all(
                    v[a] < g.detectors
                    and any(i == e[a] for i in g.near[v[a]])
                    and tried[a] == e[a] + 1
                    for a in range(LEVELS)
                    if j < a and a <= m
                )
            )
            # So T is still to come: at some level a the edges above are those of T with the smallest numbers, and no edge of T has
            # been tried there.
            invariant(
                implies(
                    explains(g, s, T),
                    implies(
                        sum(T[i] for i in range(g.edges)) <= m,
                        any(
                            j <= a
                            and a <= m
                            and all(
                                v[b] < g.detectors
                                and e[b] < g.edges
                                and T[e[b]] == 1
                                and all(
                                    e[b] <= h for h in g.near[v[b]] if T[h] == 1 and new(e, m, b, h)
                                )
                                for b in range(LEVELS)
                                if a < b and b <= m
                            )
                            and (
                                tried[a] == 0
                                or (
                                    v[a] < g.detectors
                                    and all(
                                        tried[a] <= h
                                        for h in g.near[v[a]]
                                        if T[h] == 1 and new(e, m, a, h)
                                    )
                                )
                            )
                            for a in range(LEVELS)
                        ),
                    ),
                )
            )
            invariant(implies(found != 0 or j == 0 and 0 < m, explains(g, s, x)))
            # todo[a] edges are left to be tried at level a, and this is enough for the limit of the turns
            invariant(
                implies(
                    few(g),
                    all(
                        todo[a] <= NEAR
                        and (
                            (tried[a] == 0 and todo[a] == NEAR)
                            or (
                                0 < tried[a]
                                and v[a] < g.detectors
                                and sum(tried[a] < h + 1 for h in g.near[v[a]]) <= todo[a]
                            )
                        )
                        for a in range(LEVELS)
                        if j <= a and a <= m
                    ),
                )
            )
            invariant(
                implies(
                    few(g),
                    found != 0
                    or (j == 0 and 0 < m and 0 < rest)
                    or (
                        sum(
                            (j < a + 1) * (a < m + 1) * (below(todo[a], a) + 1) for a in range(OPEN)
                        )
                        + sum((m < a) * (below(NEAR, a) + 1) for a in range(OPEN))
                        < rest
                    ),
                )
            )
            if move < g.edges:
                for d in g.ends[move]:
                    invariant(
                        all(
                            t[u] == s[u] ^ xor(x[i] for i in g.near[u]) ^ xor(b == u for b in rest)
                            for u in range(g.detectors)
                        )
                    )
                    t[d] ^= 1
            c = 0  # how many detectors are lit, and the first of them
            lit = g.detectors
            for d in range(g.detectors):
                invariant(
                    all(t[u] == s[u] ^ xor(x[i] for i in g.near[u]) for u in range(g.detectors))
                )
                invariant(c == sum(t[u] for u in range(d)))
                invariant(
                    c == 0
                    or (
                        lit < g.detectors
                        and lit < d
                        and t[lit] == 1
                        and all(t[u] == 0 for u in range(g.detectors) if u < lit)
                    )
                )
                if t[d]:
                    if c == 0:
                        lit = d
                    c += 1
            if c == 0:
                found = 1
                move = g.edges
            else:
                low = tried[j]  # the edges there below this one have been tried
                n = 0
                for h in g.near[lit]:
                    invariant(low == tried[j])
                    invariant(n + sum(1 for i in rest) <= sum(1 for i in g.near[lit]))
                    invariant(all(any(b == i for b in g.near[lit]) for i in rest))
                    invariant(
                        all(
                            ways[i] < g.edges
                            and low <= ways[i]
                            and x[ways[i]] == 0
                            and any(h == ways[i] for h in g.near[lit])
                            for i in range(NEAR)
                            if i < n
                        )
                    )
                    invariant(
                        all(
                            any(i < n and ways[i] == h for i in range(NEAR))
                            or any(i == h for i in rest)
                            for h in g.near[lit]
                            if low <= h and x[h] == 0
                        )
                    )
                    if low <= h and not x[h]:
                        ways[n] = h
                        n += 1
                move = g.edges  # the first way that is of use
                for i in range(NEAR):
                    invariant(
                        all(
                            any(b < n and ways[b] == h for b in range(NEAR))
                            for h in g.near[lit]
                            if low <= h and x[h] == 0
                        )
                    )
                    invariant(
                        move == g.edges
                        or (
                            any(h == move for h in g.near[lit])
                            and move < g.edges
                            and low <= move
                            and x[move] == 0
                            and 0 < j
                            and passes(g, t, c, most, j, move)
                        )
                    )
                    invariant(
                        all(
                            ways[b] < g.edges
                            and implies(passes(g, t, c, most, j, ways[b]), move <= ways[b])
                            for b in range(i)
                            if b < n and 0 < j
                        )
                    )
                    if i < n:
                        h = ways[i]
                        on = 0
                        off = 0
                        for d in g.ends[h]:
                            invariant(h < g.edges and h == ways[i])
                            invariant(on + sum(t[b] for b in rest) == sum(t[b] for b in g.ends[h]))
                            invariant(on + off + sum(1 for b in rest) == sum(1 for b in g.ends[h]))
                            if t[d]:
                                on += 1
                            else:
                                off += 1
                        if h < move and 0 < j and c + off + most <= most * j + on:
                            move = h
                if move < g.edges:
                    x[move] = 1
                    e[j] = move
                    v[j] = lit
                    tried[j] = move + 1
                    todo[j] -= 1
                    j -= 1
                    tried[j] = 0
                    todo[j] = NEAR
                else:
                    j += 1
                    if j <= m:
                        move = e[j]
                        x[move] = 0
                    else:
                        m += 1
                        j = m
                        tried[j] = 0
                        todo[j] = NEAR
        require(found)
        o = 0
        for h in range(g.edges):
            invariant(found != 0 and o == xor(x[i] * g.flips[i] for i in range(h)))
            if x[h]:
                o ^= g.flips[h]
        return o

    return Fewest


__all__ = ["program", "proved", "turns"]
