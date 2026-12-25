# Leakage, T gates and other rotations

Some errors are no Pauli errors. An ion or a transmon can leave the states 0 and 1: it *leaks*, its gates stop working, and
it may come back many gates later. And a circuit with T gates is no Clifford circuit. Stim simulates neither.
`scalerqec.leakage` simulates both, without approximation, and passes the shots on to the methods of
[rare_events.md](rare_events.md). So it also finds logical error rates (LERs) that plain Monte Carlo cannot reach.

## A first example

A surface code in which both qubits of every CX leak with probability 1e-4. The partner of a leaked qubit becomes random.

```python
import stim
from scalerqec import rare
from scalerqec.leakage import experiment, repump

p = 1e-3
circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_z", distance=3, rounds=3, after_clifford_depolarization=p,
    before_round_data_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p,
)
lines = []
for op in circuit.flattened():
    lines.append(str(op))
    if op.name == "CX":
        qubits = [str(q.value) for q in op.targets_copy()]
        both_ways = " ".join(f"{a} {b} {b} {a}" for a, b in zip(qubits[::2], qubits[1::2]))
        lines.append(f"LEAKAGE_INTERACTION(0.25, 0.25, 0.25, 0) {both_ways}")
        lines.append(f"LEAKAGE(0.0001) {' '.join(qubits)}")
text = "\n".join(lines)

e = experiment(text)
print(rare.ladder(e, seconds=15))
print(rare.monte_carlo(e, seconds=15))
print(rare.ladder(rare.Experiment(circuit), seconds=15))  # without leakage
```

```text
ladder: LER = 1.524e-03, 95 % interval [1.52e-03, 1.53e-03], 10056345 decodes, 15.0 s
monte_carlo: LER = 1.523e-03, 95 % interval [1.516e-03, 1.531e-03], 11827340 decodes, 15.0 s
ladder: LER = 7.6993e-04, 95 % interval [7.6975e-04, 7.7010e-04], 2060708 decodes, 4.1 s
```

There are ten times fewer leaks than other errors, but they double the LER. The reset in every round brings the
measurement qubits back; the data qubits stay leaked to the end. `python -m examples.leakage_memory` shows what it helps to
return them after every round, also for larger codes.

`logical_error_rate(text)` chooses the method for you, as for all other circuits ([automatic.md](automatic.md)). Options
such as `transitions` are passed on.

## The instructions

The circuit is a text in the language of Stim with these additions. They are those of
[Clifft](https://github.com/unitaryfoundation/clifft), a simulator for such circuits.

| Instruction | What it does |
|---|---|
| `LEAKAGE(p) q ...` | Each qubit leaks with probability p. |
| `LEAKAGE_INTERACTION(x, y, z, s) a b ...` | For every pair: if a has leaked and b has not, b gets an X, Y or Z error with these probabilities. Independently of this error, it leaks with probability s, too. Write `a b b a` for both directions. |
| `LEVEL_TRANSITION[name] q ...` | Jumps between the levels, with the probabilities in `transitions={name: matrix}`. |
| `HERALD_LEAKAGE_EVENT q ...` | A measurement result for each qubit: 1 if it has leaked. |
| `T`, `T_DAG`, `R_X(a)`, `R_Y(a)`, `R_Z(a)`, `R_XX(a)`, `R_YY(a)`, `R_ZZ(a)`, `TPP`, `TPP_DAG`, `R_PAULI(a)` | exp(−iπaP/2) for a Pauli operator P. So a = 1/4 is a T gate, a = 1/2 a Clifford gate, a = 1 is P itself. `TPP X0*Z1` and `R_PAULI(0.1) X0*Z1` name P. |
| `CH`, `CCX`, `CCZ` | Controlled H, Toffoli, and CCZ. |

The rules:

* **A gate or an error that involves a leaked qubit does nothing at all**, also not to the other qubit. Only
  `LEAKAGE_INTERACTION` says what happens to it.
* `CH`, `CCX` and `CCZ` are short for several gates, as in Clifft, and the rule holds for each of them. If one of the qubits has
  leaked, the gates between the others still act. `CCZ a b c` is
  `T a b c`, `CX a b`, `T_DAG b`, `CX a b`, `CX a c`, `T_DAG c`, `CX b c`, `T c`, `CX a c`, `T_DAG c`, `CX b c`;
  `CCX a b c` is `H c`, `CCZ a b c`, `H c`; and `CH a b` is `R_Y(0.25) b`, `CX a b`, `R_Y(-0.25) b`.
* **A leaked qubit reads 1 with probability `leaked_one`** (default 1/2), in every basis.
* Resets (`R`, `RX`, `MR`, ...) bring a leaked qubit back to the state that they prepare.
* `repump(to_zero, to_one)` is the matrix for a pulse that returns a leaked qubit to 0 or 1 with these probabilities, and
  does nothing to the others. A matrix may do more: `matrix[to][from]` is the probability to jump between the levels
  0, 1, *leaked from 0*, *leaked from 1* and *lost*. What a column lacks to 1 is the probability that nothing happens. So leave
  the diagonal at 0: `matrix[0][0]` would be a jump from 0 to 0, which destroys superpositions.
* `leaked_one` can be three numbers, for the levels *leaked from 0*, *leaked from 1* and *lost*.
* A *lost* qubit is like a leaked one, with three differences: resets do not bring it back, `HERALD_LEAKAGE_EVENT` reads 0, and
  `LEAKAGE_INTERACTION` does nothing to its partners.
* Classical control works as in Stim: `CX rec[-1] 3`.
* Detectors and observables are compared with the same circuit without noise, as in Stim. In a circuit with rotations, they
  can be random even without noise. Then they are compared with the value that they have in more than 90 % of the noiseless
  shots. If strong rotations leave no such value, the nearest Clifford gates decide. An observable without a usual value is
  refused.
* `MPP`, `MXX`, `MYY`, `MZZ` and heralded errors are refused on qubits that may have leaked at that time, because nobody has
  defined what they do then. Also refused: `OBSERVABLE_INCLUDE` with Pauli operators, and Clifft's `U3`, `EXP_VAL` and
  `READOUT_NOISE`. The error message names the line of the circuit.

## The decoder does not know about leakage

A decoder needs an error model, and there is none for leakage. If you pass no decoder, it is built for the *folded*
circuit, `folded(text)`:

* `LEAKAGE(p)` becomes `DEPOLARIZE1(3p/4)`: with probability p the qubit becomes completely random.
* Interactions, transitions and heralds are left out (a herald reads 0 there).
* A rotation becomes the nearest Clifford gate and a Pauli error with the weight sin² of the rest of the angle. A T gate
  becomes S.

The shots are sampled from the circuit with leakage; only the decoder believes in the folded one. You can pass any other
decoder instead: `experiment(text, decoder)` takes the same decoders as `rare.Experiment`, and also a
`scalerqec.decoding.Decoder` that was made for another error model. Then the folded circuit is not needed. A decoder must always
give the same answer for the same detectors. If yours does not, because it has a time limit, for example, only `monte_carlo` is
right, and only with `Decoder(folded(text), decoder, remember=False)`.

Leaked qubits can make detectors fire in a way that no error of the folded circuit explains: a single check of a code on a ring, for
example, where every error flips two. Matching and BP+OSD have no answer then, and the run stops with an error. Pass a decoder for a
model with more errors, such as `Decoder(folded(text))` with an `X_ERROR` before every measurement in the folded circuit.

**The folded circuit is no substitute for sampling the leaks.** For the surface code of the example (p = 1e-3, leaks
1e-4, rounds = distance) its own LER is too low, and more so for larger codes, because the errors of a qubit that stays leaked
are correlated in time:

| Distance | Leaked data qubits | LER, sampled | LER, folded | Ratio |
|---|---|---|---|---|
| 3 | stay leaked | 1.525(2)e-3 | 8.697(1)e-4 | 1.753 ± 0.002 |
| 5 | stay leaked | 4.92(2)e-4 | 1.642(3)e-4 | 3.00 ± 0.01 |
| 7 | stay leaked | 1.90(2)e-4 | 2.42(1)e-5 | 7.9 ± 0.1 |
| 3 | 90 % return after every round | 1.289(2)e-3 | 8.697(1)e-4 | 1.483 ± 0.002 |
| 5 | 90 % return after every round | 3.18(1)e-4 | 1.642(3)e-4 | 1.94 ± 0.01 |
| 7 | 90 % return after every round | 6.23(6)e-5 | 2.42(1)e-5 | 2.58 ± 0.03 |

Each number is the mean of a `ladder` and a `monte_carlo` run, which agree. In brackets: standard errors of the last digits.

If leaked qubits return after a few gates, the difference can be small: see [the circuits of QCCD](#the-circuits-of-qccd).

**Heralds** are ignored by the decoder of the folded circuit. To discard shots with a detected leak, turn the heralds into
detectors and name these: `experiment(text, postselect=[5, 6, 7])`. The LER is that of the shots that are kept.

## Which method

As without leakage, a shot is a list of independent random events: here every leak and every Pauli error, at its place in the
circuit. A jump of `LEVEL_TRANSITION` out of 0 or 1 is such an event, too, if it is equally likely from both levels, like the loss
of an atom. What a leaked qubit does to its partners, when it returns and what it reads is drawn anew for every shot. The LER is
the sum over n of P(n events) f(n), and the methods find f(n) = P(failure | n events).

| Method | With leakage |
|---|---|
| `monte_carlo` | good down to an LER of 1e-6 or 1e-7, depending on the size of the circuit |
| `stratified` | the best choice if one or two events are enough for a failure, for magic state factories, and with coherent errors |
| `ladder` | the best choice for codes at low noise |
| `splitting`, `importance` | work, too, as a check: either of them can miss a kind of failure ([rare_events.md](rare_events.md)) |
| `ansatz` | the same extrapolation as without leakage; refuses post-selection |
| `exact`, `min_weight` | refuse: they need to know what every fault flips |

`cross_check` compares all that work.

`result.at(s)` is the LER if all events are s times as frequent (more precisely: their rates, as in
[rare_events.md](rare_events.md#what-is-computed)). What happens to a leaked qubit does not change with s: the
probabilities of `LEAKAGE_INTERACTION`, `leaked_one`, and the jumps of `LEVEL_TRANSITION` out of the leaked levels.

**Jumps that depend on the state are no events.** A qubit that decays from 1 to 0, and is excited from 0 to 1 less often or never,
is changed even if nothing jumps: it is then less likely to be in 1. No shot is without this, so s cannot make it rarer, and it
stays as it is. The LER at scale 1 is right. But `result.at(0.1)` is not the LER of a device where all errors are ten times as
rare: only the events are. For such a device, run the circuit again with a smaller matrix.

**Long circuits.** A qubit that stays leaked for more than about 32 rounds makes a shot slow, though not wrong. In a surface code
of distance 3 whose data qubits never return, a shot with one leak takes 2 µs for 30 rounds, 35 µs for 40 rounds and 0.5 ms for
100 rounds. If leaked qubits are brought back, this does not happen.

**Rotations are no events.** If a circuit contains unwanted rotations (coherent errors), it can fail without any event, and its
LER does not go to 0 with s. `stratified` measures this part directly. `ladder` and `splitting` hardly meet it if it is rare, so
their upper limits are high at low noise.

## T gates and other rotations

Circuits with rotations are simulated by another sampler. It stores the state of the *active* qubits, a vector of 2^k
numbers. Clifford gates and measurements of stabilizers cost no active qubits, a T gate costs one if it does something new,
and a measurement can give one back. So not the number of T gates counts, but how many of them act at the same time. One
thread of our machine sampled:

| Circuit | Active qubits | Shots per second |
|---|---|---|
| 15-to-1 factory (15 T gates, 15 qubits), Z errors 1e-3 after the T gates | 4 | 15,000,000 |
| the same with `LEAKAGE(1.2e-4)` after every CX | 4 | 3,600,000 |
| surface code, distance 3, 3 rounds, `R_X(0.03)` on the data in every round | 3 | 4,100,000 |
| surface code, distance 5, 5 rounds, the same | 5 | 55,000 |
| surface code, distance 7, 2 rounds, the same | 7 | 34,000 |
| 8 layers of H, T and random CZ on 10 qubits (80 T gates), `DEPOLARIZE1(0.001)` after every layer | 10 | 37,000 to 100,000 |
| the same on 12 qubits (96 T gates) | 12 | 1,400 |
| on 14 qubits | 14 | 330 |
| on 16 qubits | 16 | 80 |
| on 18 qubits | 18 | 20 |

Up to about 10 active qubits, a shot only looks up probabilities as long as earlier shots took the same course. Beyond that, every
active qubit makes a shot at least twice as slow. More than `max_active=20` are refused.
`e.model.sampler.active_qubits` tells how many a circuit needs.

### A magic state factory

The 15-to-1 factory turns fifteen noisy T gates into one good T state. The fourteen checks must be quiet, else the state is
thrown away. If the only errors are Z errors of probability p after the T gates, the error of the output is known exactly; it is
35 p³ for small p. The circuit is in [`examples/leakage_factory.py`](../examples/leakage_factory.py):

```py
from examples.leakage_factory import factory
from scalerqec.leakage import experiment
from scalerqec.rare import stratified

e = experiment(factory(after_t="Z_ERROR(0.001) {q}"), postselect=range(14))
result = stratified(e, seconds=15)
```

The numbers in brackets are standard errors of the last digits; each of our results took 15 seconds. The last column is the closed
form, or 6,000,000 shots of Clifft (200,000 in the first row).

| Noise | States kept | Error of the output | Method | For comparison |
|---|---|---|---|---|
| Z errors 0.05 | 46.6 % | 5.139(5)e-3 | `stratified` | exact 5.140e-3, Clifft 5.3(2)e-3 |
| Z errors 1e-3 | 98.5 % | 3.50(6)e-8 | `stratified` | exact 3.511e-8 |
| Z errors 1e-4 | 99.85 % | 3.7(2)e-11 | `stratified` | exact 3.501e-11 |
| Z errors 1e-3, leaks 1.2e-4 | 97.4 % | 5.00(3)e-4 | `stratified` | Clifft 5.05(9)e-4 |
| Z errors 1e-3, leaks 1.2e-3 | 88.2 % | 5.01(3)e-3 | `monte_carlo` | Clifft 4.98(3)e-3 |
| Z errors 1e-3, `DEPOLARIZE2(1e-3)` | 92.5 % | 5.77(1)e-4 | `stratified` | Clifft 5.77(10)e-4 |
| Z errors 1e-3, `DEPOLARIZE2(1e-3)`, leaks 1.2e-4 with random partners | 91.2 % | 7.61(4)e-4 | `stratified` | Clifft 7.59(12)e-4 |

Leaks and `DEPOLARIZE2` come after every CX, on both qubits. A leak rate of 1.2e-4 is enough to make the output 14,000 times worse
than the T gates alone would: a single leak on the output qubit causes no alarm.

For such circuits, take `stratified`, or `monte_carlo` if the error is large enough for it. Look at the interval, not only at the
value. In the third row it reaches up to 2.1e-10, six times the exact value, and a warning says why: none of 215,000 shots with
two errors was wrong, but this cannot exclude that one in 60,000 is, and at so little noise even that would count.

`importance` comes closer in the same time (3.51e-8 and 3.50e-11), but its upper limits are 4 and 300 times as large as that: it
learns from the failures that it meets, and nearly all of them have three errors. `ladder` and `splitting` have a hard time,
because one more error mostly causes an alarm. For the second row, `splitting` gave 3.49(2)e-8 with a warning that failures of
fewer than three errors could add as much again, and `ladder` 1.3e-8 with an upper limit of 4.8e-7.

## What makes the results trustworthy

* The samplers are exact algorithms, not approximations: the law of the shots is that of the circuit, up to rounding errors.
* **Proved** in Lean ([verified](../verified/README.md)): the C functions that draw the number of events in each shot and choose
  them. The leakage and T gate samplers call the same functions as the ordinary one. Their own rules are **not proved**, they
  are tested.
* **Tested** against programs that share no code with them (`tests/test_engine`): simulations of small random circuits with
  density matrices, which give the probability of every outcome; Stim, for prescribed leaks and errors in large circuits; and
  Clifft.
* The whole chain, with decoder and methods, is tested in `tests/test_leakage` against exact LERs from density matrices. Example:
  a repetition code with leaking qubits has the LER 4.778e-3, and 7.740e-5 at a tenth of the noise. The averages of 80 short runs
  of each method (half a second each) deviate from these values by at most 1.3 standard errors, which are 0.1 to 0.7 % at full
  noise and 0.2 to 1.8 % at a tenth, and 92 to 100 % of the 95 % intervals contain them. With post-selection on heralds and with
  coherent errors it is similar.
* For larger circuits, the frequencies of all detectors and observables, and those of all pairs of them, agree with the shots of
  Clifft: the surface codes of QCCD (below) with 40 times the leaks at distance 3 and 10 times at distance 5, its colour code of
  distance 5, its hypergraph product code, and a memory of 45 rounds whose data qubits never return. Clifft drew 38,000 to 172,000
  shots for each of them.
* With 40 times the leaks, nearly all failures of the surface code of distance 3 come from leaks. Then `monte_carlo` gives
  0.03602(4) and `ladder` 0.0359(1). With the decoder for the usual leaks, 3.82(8) % of Clifft's shots fail, and 3.74(4) % of
  ours.

## The circuits of QCCD

QCCD compiles memory experiments for machines with trapped ions. Its noise model leaks: ions leak in gates and while they wait, a
gate with a leaked ion disturbs its partner, and a cooling step returns leaked ions with probability 0.88. The shots come from
Clifft, and the decoder believes in the folded circuit. How wrong would the LER of the folded circuit be? Here are both, for
circuits with the noise model `qccd-noise@9`. The decoders are those that this package chooses: PyMatching for the surface codes,
else BP+OSD. The LER is that of the whole experiment, and a shot fails if any observable is wrong. In brackets: standard errors of
the last digits.

| Circuit | Events per shot | LER, leaks sampled | LER, folded | Ratio |
|---|---|---|---|---|
| surface code, distance 3 | 0.20 | 5.713(13)e-4 | 5.567(7)e-4 | 1.026 ± 0.003 |
| the same with RZZ gates | 0.19 | 5.175(9)e-4 | 5.067(7)e-4 | 1.021 ± 0.002 |
| surface code, distance 5 | 1.25 | 1.119(11)e-4, `ladder` 1.113(6)e-4 | 1.091(9)e-4, `ladder` 1.081(3)e-4 | 1.029 ± 0.006 |
| surface code, distance 7 | 4.00 | 1.72(5)e-5, `ladder` 1.737(19)e-5 | 1.69(6)e-5, `ladder` 1.684(13)e-5 | 1.03 ± 0.01 |
| colour code, distance 3 | 0.24 | 9.811(6)e-3 | 9.601(6)e-3 | 1.0219 ± 0.0009 |
| colour code, distance 5 | 1.20 | 1.182(4)e-3 | 1.183(4)e-3 | 0.999 ± 0.005 |
| colour code, distance 7 | 4.39 | 2.48(4)e-4 | 2.42(4)e-4 | 1.02 ± 0.02 |
| hypergraph product code [[58,16,3]] | 3.76 | 3.038(5)e-2 | 3.042(5)e-2 | 0.999 ± 0.002 |
| BB72 code [[72,12,6]] | 10.1 | 3.28(3)e-4 | 3.18(3)e-4 | 1.03 ± 0.01 |

The numbers without a name are from `monte_carlo`. At half the noise, the same `ladder` runs give 1.431(9)e-5 for distance 5 and
1.11(1)e-6 for distance 7 (folded: 1.371(5)e-5 and 1.057(9)e-6), and `monte_carlo` 1.45(2)e-5 and 1.20(8)e-6.

For these circuits, folding is a good approximation: where the error bars can tell a difference, the LER of the folded circuit is
2 to 4 % too low. This is so because the cooling steps return leaked ions within a few gates. Other values for the matrix of these
steps change the LER a lot, and the folded circuit does not notice:

| Returned by a cooling step | LER / LER of the folded circuit, distance 3 | distance 5 |
|---|---|---|
| 88 % (QCCD) | 1.026 ± 0.003 | 1.029 ± 0.006 |
| 44 % | 1.518 ± 0.004 | 1.57 ± 0.02 |
| never | 3.77 ± 0.01 | 10.98 ± 0.06 |

**The decoder matters more.** For the colour, hypergraph product and BB72 codes, QCCD names another decoder: the BP+OSD of the
package `ldpc` with product-sum, 30 iterations and `osd_cs` of order 7. With it, the LERs are about 1.6 to 2.8 times higher:
2.702(2)e-2 and 2.01(4)e-3 for the colour codes of distance 3 and 5, 8.04(14)e-2 for the hypergraph product code, and 5.3(5)e-4
for BB72. The shots are not the reason: QCCD's decoder fails 3,027 times and ours 1,181 times on the same 38,000 shots of Clifft
for the hypergraph product code, and 332 and 216 times on 172,000 shots for the colour code of distance 5. So name the decoder
next to an LER.

**Clifft**, with the decoders of QCCD, found 411 failures in 700,000 shots for distance 3 (5.9(3)e-4), 29 in 290,000 for distance
5 (1.0(2)e-4), 418 in 15,000 and 332 in 172,000 for the colour codes of distance 3 and 5 (2.8(1)e-2 and 1.9(1)e-3), and 3,437 in
43,000 for the hypergraph product code (8.0(1)e-2).

**Time.** CPU time on our machine. The last two columns compare runs of the table (leaks sampled, with decoding) with the time
that Clifft would need for so many shots, without decoding:

| Circuit | Shots per second and thread, sampling alone | Clifft | Shots drawn | Failures | Our time | Clifft |
|---|---|---|---|---|---|---|
| surface code, distance 3 | 19,000,000 | 4,600 | 320,000,000 | 183,000 | 2 min | 19 hours |
| surface code, distance 5 | 6,100,000 | 710 | 98,000,000 | 10,900 | 2 min | 38 hours |
| surface code, distance 7 | 1,700,000 | 210 | 72,000,000 | 1,240 | 5 min | 95 hours |
| BB72 | 620,000 | 91 | 32,000,000 | 10,500 | 9 min | 98 hours |

`ladder` needed 2 minutes for 0.5 % at distance 5, and 4 minutes for 1.1 % at distance 7. For BB72 the decoder takes most of the
time.

## Using it in QCCD

```py
from scalerqec.leakage import qccd_sampler

sampler = qccd_sampler(text, transitions)  # in place of LeakageCircuit(text, transitions).sampler
draw = sampler(seed=7, threads=1)
detectors, observables = draw(20_000)  # boolean arrays, relative to the noiseless circuit
```

It keeps the rules of QCCD's own sampler: every draw takes its seed from `numpy.random.default_rng(seed)`, the shots do not depend
on the number of threads, `threads` must be a positive integer, and circuits with random detectors are refused. With the same seed
the shots are others than Clifft's; only their law is the same.

QCCD's own checks accept it. We ran them on a copy: all 19 tests in its `tests/test_qec_leakage.py` pass with this sampler in the
place of Clifft's, and its script for one share of the shots (`reproduce_run.py`) counts 1,100 failures in 2,000,000 shots for the
surface code of distance 3, 223 in 2,000,000 for distance 5, and 350 in 12,000 for the colour code (with the decoders that QCCD
names). This agrees with the numbers above.

What would have to change in QCCD (commit 7bd74ebd) to use it. We changed nothing there.

1. **The server accepts only Clifft.** `submit_result` in `qccd/official/campaigns.py` rejects a result for a leaking circuit
   unless `result["sampler"]["name"]` is `"clifft"`. It needs a second name there, with its version. The digest `clifft_sha256` of
   the circuit can stay.
2. **The records name Clifft.** `sampler_record` in `qccd/qec/reproduce_run.py`, `kit_record` in `qccd/qec/leakage.py` and the
   field `clifft_version` in `qccd/qec/decode.py` would have to say which sampler drew the shots, and `reproduce.py` would have to
   put this package into the requirements of a kit.
3. **Results are counts.** The server adds up the integers `errors` and `shots` of all results (`pool`). `monte_carlo` fits into
   this. The other methods return an LER with an interval, and there is no field for that. `stratified` would be the easiest to
   add: its raw data are again integers, failures and shots for every number n of events. They can be added up over all results,
   and LER = Σ P(n) failures(n)/shots(n).
4. **The noiseless reference.** QCCD takes it from four noiseless shots that must agree. A detector that is random without noise
   passes this check in one of eight cases. `qccd_sampler` compares 1,000 noiseless shots.
