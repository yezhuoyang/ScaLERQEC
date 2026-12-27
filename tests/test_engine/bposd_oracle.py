"""The BP+OSD decoder of the engine (QEPG/engine/bposd.cpp) once more in numpy, as simple as
possible: nothing is updated, everything is computed anew. The engine must give the same
corrections, bit for bit.
"""

import numpy as np

MOST = 32767  # the largest reliability, in units of 1/64
RAREST = 16383  # the largest one of an error before any message


def rounded(x):
    return np.floor(np.asarray(x) + 0.5).astype(np.int64)


def mix(z):
    """SplitMix64."""
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9 % 2**64
    z = (z ^ z >> 27) * 0x94D049BB133111EB % 2**64
    return z ^ z >> 31


class Oracle:
    """checks: bool[detectors, errors], flips: bool[observables, errors], p: the probability of
    every error. `iterations` and `scale` have one number for every start. `osd` is a number as in
    scalerqec.bp_osd.OSD.
    """

    def __init__(
        self, checks, flips, p, iterations, scale, order, further=0, parallel=False, osd=0
    ):
        self.checks, self.flips, self.iterations, self.scale, self.order = (
            np.asarray(checks, bool),
            flips,
            iterations,
            scale,
            order,
        )
        self.further, self.parallel, self.osd = further, parallel, osd
        ratio = np.log1p(-np.asarray(p, float)) - np.log(p)
        self.prior, self.weight = np.minimum(RAREST, rounded(64 * ratio)), rounded(2**20 * ratio)
        # of a message to each error
        self.limit = (MOST - self.prior) // np.maximum(1, self.checks.sum(axis=0))
        # as sets of bits
        self.columns = [
            sum(1 << int(c) for c in np.flatnonzero(column)) for column in self.checks.T
        ]

    def propagate(self, fired, start):
        """Belief propagation for some syndromes at once, bool[shots, detectors].

        For each: the errors that it finds, or None; and the sum of the posteriors in the last
        iterations, or only the last ones if all detectors send their messages at once.
        """
        detectors, errors = self.checks.shape
        sequence = (
            sorted(range(detectors), key=lambda c: mix((start << 32 | c) + 0x9E3779B97F4A7C15))
            if start
            else range(detectors)
        )
        message = np.zeros((len(fired), detectors, errors), np.int64)
        total, found = np.zeros((len(fired), errors), np.int64), [None] * len(fired)
        for k in range(1, self.iterations[start] + 1):
            scale = rounded(32768 * (self.scale[start] or 1 - 2.0**-k))
            before = message.copy()
            for c in sequence:
                mine, seen = np.flatnonzero(self.checks[c]), before if self.parallel else message
                # what all other checks say about these errors
                others = self.prior[mine] + np.delete(seen, c, axis=1)[:, :, mine].sum(axis=1)
                size, negative = np.abs(others), others < 0
                # among the other errors
                least = np.where(np.eye(len(mine), dtype=bool), MOST, size[:, None, :]).min(
                    axis=2, initial=MOST
                )
                odd = fired[:, c, None] ^ negative.sum(axis=1, keepdims=True) % 2 ^ negative
                message[:, c, mine] = np.where(odd, -1, 1) * np.minimum(
                    least * scale // 32768, self.limit[mine]
                )
            posterior = self.prior + message.sum(axis=1)
            assert abs(posterior).max(initial=0) <= MOST
            going = np.array([errors is None for errors in found])
            if self.parallel:
                total[going] = posterior[going]
            elif k > self.iterations[start] - 16:
                total[going] += posterior[going] // 16
            explained = ((posterior < 0) @ self.checks.T.astype(np.int64) % 2 == fired).all(axis=1)
            for shot in np.flatnonzero(going & explained):
                found[shot] = np.flatnonzero(posterior[shot] < 0)
        return list(zip(found, total))

    def search(self, fired, total):
        """Ordered statistics decoding: the first errors in the order of `total` that explain the
        syndrome, then better ones. They may use what the first errors span, and `further`
        independent ones after them.
        """
        # (sum of some pivots, bits that say which ones); no two sums have the same highest bit
        pivots, basis = [], []

        def reduced(bits):
            used = 0
            for vector, combination in sorted(basis, reverse=True):
                if bits ^ vector < bits:
                    bits, used = bits ^ vector, used ^ combination
            return bits, used

        syndrome, solution, enough = (
            sum(1 << int(c) for c in np.flatnonzero(fired)),
            None,
            len(total),
        )
        for j in np.lexsort((np.arange(len(total)), total)):
            rest, used = reduced(self.columns[j])
            if rest:
                basis.append((rest, used ^ 1 << len(pivots)))
                pivots.append(int(j))
                rest, used = reduced(syndrome)
                if not rest and solution is None:
                    solution, enough = self._chosen(used, pivots), len(pivots) + self.further
                if len(pivots) >= enough:
                    break
        if solution is None:
            raise ValueError("no errors explain the syndrome")
        # Every other error that is a sum of pivots makes a cycle with them: a set of errors that no
        # detector sees.
        others = [j for j in range(len(total)) if j not in pivots]
        cycles = [
            (j, self._chosen(used, pivots))
            for j in others
            for rest, used in [reduced(self.columns[j])]
            if not rest
        ]
        for j, cycle in cycles:
            cycle[j] = True
        if self.osd:
            cycles.sort(key=lambda known: (total[known[0]], known[0]))
            best, first = solution, [cycle for _, cycle in cycles[: self.order]]
            if self.osd == 1:  # one change at most
                others = [solution ^ cycle for _, cycle in cycles]
                others += [
                    solution ^ first[k] ^ first[i] for i in range(len(first)) for k in range(i)
                ]
            else:  # all sets of changes. One more or less than before at a time, for the ties
                others = [solution]
                for k in range(1, 2 ** len(first)):
                    others.append(others[-1] ^ first[(k & -k).bit_length() - 1])
            for other in others:  # the first one of the lightest
                if self.weight[other].sum() < self.weight[best].sum():
                    best = other
            return np.flatnonzero(best)
        while cycles:
            cost = np.where(solution, -self.weight, self.weight)
            ranked = sorted(
                ((int(cost[cycle].sum()), j, cycle) for j, cycle in cycles),
                key=lambda ranks: ranks[:2],
            )
            gain, _, best = ranked[0]
            if gain >= 0:
                for i in range(min(self.order, len(ranked))):
                    for k in range(i):
                        both = ranked[k][2] ^ ranked[i][2]
                        if cost[both].sum() < min(gain, 0):
                            gain, best = int(cost[both].sum()), both
            if gain >= 0:
                break
            solution = solution ^ best
        return np.flatnonzero(solution)

    def _chosen(self, used, pivots):
        chosen = np.zeros(self.checks.shape[1], bool)
        chosen[[j for i, j in enumerate(pivots) if used >> i & 1]] = True
        return chosen

    def corrections(self, fired):
        """The errors that explain every syndrome, bool[shots, errors]."""
        fired = np.asarray(fired, bool)
        # (weight, start, observables, errors) of all solutions of a shot
        found: list[list] = [[] for _ in fired]
        todo = np.flatnonzero(fired.any(axis=1))
        for start in range(len(self.scale)):
            again = []
            for shot, (errors, total) in zip(
                todo, self.propagate(fired[todo], start) if len(todo) else []
            ):
                done = errors is not None and start == 0
                if errors is None and self.osd == 3:  # belief propagation alone has no answer
                    again.append(shot)
                    continue
                if errors is None:
                    errors = self.search(fired[shot], total)
                found[shot].append(
                    (
                        int(self.weight[errors].sum()),
                        start,
                        tuple(self.flips[:, errors].sum(axis=1) % 2),
                        errors,
                    )
                )
                weight, _, observables, _ = min(found[shot])  # the first one of the lightest
                if (
                    not done
                    and sum(
                        solution[0] == weight and solution[2] == observables
                        for solution in found[shot]
                    )
                    < 3
                ):
                    again.append(shot)
            todo = np.array(again, int)
        best = np.zeros((len(fired), self.checks.shape[1]), bool)
        for shot, solutions in enumerate(found):
            if solutions:
                best[shot, min(solutions)[3]] = True
        return best
