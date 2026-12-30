# Dynamic circuits

A dynamic circuit decides with `if` and `while` on its own measurement results: it repeats a preparation until a check passes, measures
again after a flag, or applies a gate that a decoder asks for. In ScaLERQEC it is a Python function. `logical_error_rate` and `diagnose`
take it like any other circuit.

![A notebook: a program with while is typed, which prepares a cat state again until its check passes. It is run and prints a logical error rate of 4.0e-5. Then diagnose is run, and its page shows the source with the lines that matter, and how often each question is answered with yes](images/dynamic.gif)

```python
from itertools import product
from scalerqec import SD6NoiseModel, dynamic, logical_error_rate

# whether two of the four qubits have an X error, from the parities of neighbours
TWO_ERRORS = {(a, b, d): sum((a, a ^ b, a ^ b ^ d)) == 2 for a, b, d in product((0, 1), repeat=3)}

@dynamic(most=20)
def cat(c):
    """A cat state of four qubits, prepared again until its check passes."""
    bad = True
    while bad:
        c.count("attempts")
        c("""
            R 0 1 2 3 4
            TICK
            H 0
            TICK
            CX 0 1
            TICK
            CX 1 2
            TICK
            CX 2 3 0 4
            TICK
            CX 3 4
        """)
        bad = c("M 4")
    parities = c("MPP[ideal] Z0*Z1 Z1*Z2 Z2*Z3")
    c.fail(when=c.compute(TWO_ERRORS, *parities))

answer = logical_error_rate(cat, noise=SD6NoiseModel(1e-3))
print(answer)
answer.details["program"]["counts"]["attempts"]     # 1.014 on average
```

```text
LER = 3.997e-05, 95 % interval [3.997e-05, 3.997e-05]
  event: the program itself says so
  method: exact. The probabilities of all paths, results and faults were added up: there is no statistical error.
  noise: SD6NoiseModel, p = 0.001; decoder: none (the program corrects itself); 0.2 s
```

**The function runs once for each path that shots can take, not once for each shot.** So it must do nothing but describe the circuit: no
`print`, no random numbers, no change of a list or of anything else outside of it. What can be noticed of this is refused with a sentence.

`diagram(cat)` draws the program, with a frame for each `if` and `while`: [this example](https://yezhuoyang.github.io/ScaLERQEC/diagrams/cat.html), [a repair by the results](https://yezhuoyang.github.io/ScaLERQEC/diagrams/repair.html).

## What a program can do

Its first argument, here `c`, runs pieces of a circuit in Stim's language and returns their results.

| Call | Meaning |
|---|---|
| `a = c("M 4")`, `a, b = c("M 4 5")` | runs a text, or a `stim.Circuit`, and returns its results |
| `if a:`, `while a ^ b:`, `a and b`, `table[a, b]` | a decision: the program goes on in one way for 0, and in another one for 1 |
| `a ^ b`, `a & b`, `a \| b`, `~a`, `a == b` | a new bit, without a decision |
| `c.compute(f, a, b, d)` | any function of bits, without a decision: a dict, an array, or a Python function for many shots at once |
| `c.x(3, when=a)`, `c.y`, `c.z` | a Pauli operator if `a` is 1. This changes the Pauli frame: it takes no time and has no noise. For a real gate, write `if a: c("X 3")` |
| `c.syndrome(a, b)` | results that the decoder may see |
| `c.detector(a, b)` | the same, but as a detector that you have found yourself |
| `c.decode(a, b)` | what the sum of these results would be without errors, as far as the decoder can tell now |
| `c.observable(0, a, b)` | adds results to a logical observable |
| `c.fail(when=a)`, `c.discard(when=a)` | ends the shot, as a failure or as one that does not count |
| `c.count("rounds")` | counts something: the answer has its mean over the shots |

A program can call another one with `other(c, ...)`. Loops with `for`, lists, classes and the rest of Python work as always, because Python
runs them. {class}`~scalerqec.feedback.program.Machine` has the details of all methods.

**Prefer bits to decisions.** Every decision can double the number of paths. A correction from a table needs none:
`c.x(range(5), when=c.compute(table, *syndrome))`.

**Keep only what you still need.** Paths join again where all variables of the program are the same. A list that remembers all answers
keeps them apart, and the function runs once for every place that some path comes to. If only the last two answers matter, write
`answers = answers[-2:]`. Lists of results are no problem: they differ from shot to shot, and not from path to path. But a result and the
number 0 are not the same: if one branch measures something and the other does not, let the other one write `c("MPAD 0")`, a result that
is always 0. Paths only join inside of functions with `@dynamic`, so give it to your helper functions that decide, too.

**Loops end.** `most` in `@dynamic(most=20)` is how often a `while` may run its body, counted anew each time that the program comes to
it. The default is 100. `then` says what happens to a shot that needs more, and the text form says the same:

| `@dynamic(most=20, …)` | in a text | a shot that needs more |
|---|---|---|
| `then="fail"`, the default | `WHILE bad MAX 20 THEN FAIL {` | is a failure |
| `then="discard"` | `WHILE bad MAX 20 THEN DISCARD {` | does not count |
| `then="go on"` | `WHILE bad MAX 20 THEN GO ON {` | leaves the loop, and goes on with what it has |

`answer.details["program"]["ends"]` says how often a shot has failed or was discarded for this reason, and the answer has a warning if it
is more than a tenth of the logical error rate. With `then="go on"`, nobody asks for the condition after the last turn. This is the
default of `@program(most=3)` in [LogicalQ](language.md), where the promise has to hold for these shots, too.

**Decisions take no time**, unless you write `@dynamic(wait=2)`: then all qubits wait for two time steps at every decision, with the idle
noise of the noise model. With a noise model every `c(...)` ends a time step, as if a `TICK` stood behind it.

**Noise** is in the texts, or comes from `noise=`, as for every circuit. Operations with the tag `[ideal]` have none. If a noise model reports its
erasures, the decoder sees the reports, and `c(...)` returns only the results of your text.

## Who corrects the errors?

There are three ways, and the answer says after `decoder:` which one it was.

**The program itself.** If it names no syndrome, its observables count as they are. It can correct with tables, such as the code of five
qubits with flags does:

```python
@dynamic
def correct(c):
    """One round of error correction for the [[5,1,3]] code, with one flag qubit."""
    for k in range(4):
        fired, flag = c(check(k, flagged=True))
        if fired | flag:                                   # then measure everything, without flags
            syndrome = [c(check(j, flagged=False)) for j in range(4)]
            c.x(range(5), when=c.compute(TABLE_X[k], flag, *syndrome))
            c.z(range(5), when=c.compute(TABLE_Z[k], flag, *syndrome))
            return
```

**A decoder at the end.** `c.syndrome(...)` names the results of checks. Each of them can be random. What the decoder gets are the sums
that are always 0 or always 1 on this path if there are no errors, such as the sum of one check in two rounds. ScaLERQEC finds them, and
every path gets a decoder of its own. `decoder=` is as for circuits: PyMatching if it suits the path, otherwise BP+OSD, or your own.

**A decoder in the loop.** `c.decode(...)` asks the decoder in the middle of the program, and the program can act on the answer:

```python
ROUND = "R 3 4 5\nTICK\nCX 0 3 1 4\nTICK\nCX 1 3 2 4 0 5\nTICK\nM 3 4 5"      # Z0*Z1, Z1*Z2 and the logical operator Z0

@dynamic
def zero(c):
    """A logical 0 of the repetition code, by a logical measurement and a gate that depends on it."""
    c("RX 0 1 2")
    for _ in range(3):
        *checks, z = c(ROUND)
        c.syndrome(*checks, z)
    if c.decode(z):                     # 0 or 1 by chance
        c("X 0 1 2")                    # a real gate, with its noise
    for _ in range(3):
        c.syndrome(*c(ROUND))
    data = c("M 0 1 2")
    c.syndrome(data[0] ^ data[1], data[1] ^ data[2])
    c.observable(0, data[0])
```

```text
LER = 5.243e-05, 95 % interval [4.76e-05, 5.78e-05]
  decoder: PyMatching (1 decoder in the program; a decoder of its own for each of 2 paths, with 17 detectors)
```

Name all that the decoder may use before you ask, also the earlier values of the same logical operator, as `z` here. Then one flipped result
does not change the answer.

**What if the answer in the middle differs from the error that happened?** The program goes on with it, as a real machine would, and only the end decides whether the shot has
failed. If the answer chose a Pauli operator, as here, little is lost: the decoder at the end knows what the program has done, and
undoes it on paper. After any other gate it is too late for that. The report below says in how many of the failing shots an answer in the
middle differed from the error.

This is not the same as to count every such decision, which gives a larger number. If you want that number, make the decision itself what
the program is judged by: measure the truth without noise, and let the shot fail if the answer is another one.

```python
@dynamic
def decision(c):
    c("R[ideal] 0 1 2\nH[ideal] 0\nCX[ideal] 0 1 0 2")           # a perfect code word, and its logical Z is random
    for _ in range(3):
        *checks, z = c(ROUND)
        c.syndrome(*checks, z)
    answer = c.decode(z)
    a, b, d = c("M[ideal] 0 1 2")                                # perfect results, only to judge the answer
    c.fail(when=answer ^ (a & b | b & d | a & d))
```

```text
LER = 2.072e-04, 95 % interval [2.072e-04, 2.072e-04]
```

The start matters here. The majority is the logical value only if the checks are +1 without errors. After `RX 0 1 2` as above they are
random, and the majority would differ from the logical value in one shot of four, whatever the decoder says.

## As text

The same in Stim's language, with `IF`, `WHILE` and names for results. {mod}`scalerqec.language.clifford` has all of it.

```python
cat = dynamic("""
    LET bad = 1
    WHILE bad MAX 20 THEN FAIL {
        R 0 1 2 3 4
        TICK
        H 0
        TICK
        CX 0 1
        TICK
        CX 1 2
        TICK
        CX 2 3 0 4
        TICK
        CX 3 4
        TICK
        bad = M 4
    }
    MPP[ideal] Z0*Z1 Z1*Z2 Z2*Z3
    two = CALL two_errors rec[-3] rec[-2] rec[-1]
    FAIL IF two
""", functions={"two_errors": TWO_ERRORS})
```

`c.decode` is `value = DECODE rec[-1] a b`, or `DECODE[bposd] rec[-1] a b` with a decoder of its own, and `c.syndrome` is `SYNDROME a b`.
`logical_error_rate` and `diagnose` also take the text itself, or a file with it.

## How it is computed

The function runs once for every path, and leaves a graph: pieces of the circuit without decisions, and what comes next for each answer.
Paths join again as soon as nothing that the program still reads differs. So a hundred rounds, each with an `if`, are not 2¹⁰⁰ paths, but
a hundred pieces, unless a decoder needs to know the whole path. The C++ engine plays the shots piece by piece with Pauli frames.

| Method | When |
|---|---|
| `exact` | the sum over all paths, results and faults, for small programs: no statistical error |
| `monte_carlo` | ordinary shots |
| `stratified`, `importance`, `ladder`, `splitting` | rare failures, as for circuits ([rare_events.md](rare_events.md)) |

`logical_error_rate` chooses between them and checks the result with a second one, as for circuits ([automatic.md](automatic.md)).

**What a decoder costs.** To make one takes some milliseconds for a small path, and about 35 ms for one with 150 results. With n decisions
there are up to 2ⁿ paths, each with a decoder of its own. Only those count that shots take, and at low noise these are few. A run warns
if it needs thousands of them. A program that corrects itself does not have this cost.

**What does not work yet**: T gates and leakage in a program, and the methods `min_weight` and `sectors`, which need a fixed list of
faults.

## Why does it fail?

`diagnose(program, noise=...)`, or `answer.diagnose()`, explains a program with the same words as a circuit ([diagnosis.md](diagnosis.md)),
and instead of a map of qubits it has the source:

```python
from scalerqec import diagnose

report = diagnose(cat, noise=SD6NoiseModel(1e-3), seconds=20)
print(report)
report.save("report.html")
report.what_if({"idle": 0.5})
```

* **The error budget** by kinds of noise, by lines of the source, and by qubits. All parts are derivatives of the logical error rate, as for
  circuits. The page has sliders for other strengths of the noise.
* **The decisions**: how often every `if` and `while` was answered with yes, in all shots and in the failing ones, and the logical error
  rate after a yes.
* **The paths** that failing shots take.
* **How failing shots end**: an observable that differs from the answer of the decoder, `c.fail()`, or a loop that went on for too long. With `c.decode`, also in how many of them
  the answer of the decoder in the program differed from the error, and where.
* **How it fails**: the smallest sets of faults, each with its line and the turn of the loop ("time 2").

`diagnose` can also tell if a program is not fault-tolerant: "One fault alone can cause a logical error", with an example.

The page is one file that needs nothing else. The JSON file has the format `"scalerqec program diagnosis 1"`. `ler`, `sample`, `findings`,
`power`, `budget`, `selection`, `sizes`, `patterns` and `reweight` are as in [a diagnosis](diagnosis_reference.md#the-json-files), and:

| Key | Content |
|---|---|
| `experiment` | `noise`, `decoder`, `decoding` (what was decoded), `postselect` (empty), `paths` (how many different ones were seen among ordinary and among failing shots), `shots` (how many ordinary shots that count were looked at) and `faults_per_shot` |
| `lines` | the error budget by lines: `name` ("12", or "12-15" for an expression with several lines, or "f.py:12" if there are several files), and the numbers of a part as in `budget` |
| `qubits` | the same for the qubits |
| `decisions` | for each line that asks: `name`, `text`, and pairs [all shots, failing shots]: `asked` and `yes`, how often in a shot it was asked and answered with yes; `some`, the part of the shots with at least one yes; `turns`, a list with the parts of the shots that said yes 0, 1, 2, … times (the last one: 12 or more); and `ler`, the logical error rate after a yes, or null if too few ordinary shots had one (then the first number of `some` may be too small) |
| `ways` | the paths that failing shots take most often: `answers`, a list of [line, 0 or 1], `share` in all and in failing shots, and `ler` |
| `ends` | how failing shots end, each with its share |
| `mistakes` | with `c.decode`: in which part of the failing shots the answer of a decoder differed from the error at each line, and in which part it never was |
| `source` | for each file its name and its `lines`, each with `name` and `text` |

`ProgramDiagnosis.load("x.json")` in {mod}`scalerqec.feedback.diagnosis` reads the file again.

## Why the methods for rare failures stay right

The methods of `scalerqec.rare` choose the faults of a shot themselves. They need a fixed list of *columns*, each with
a rate, and draw from it. A circuit has such a list: one column for every fault. A program has none, because which
faults a shot can have depends on its path, and the path depends on the faults before. So a column of a program is a
*place*:

> column (k, j) is the fault number j, counted from 0, among the faults with the rate r_k that the shot meets on its
> path, whatever this fault does there.

In one shot this can be an error of a CX gate in the first round, and in another one an error of a measurement in the
third. This section proves that the results stay exact all the same. It uses nothing but this: independent random
numbers stay independent if the order in which they are read depends on those read before, as long as none is read
twice.

### The law of a program

**Records.** A fault with the rate r happens N times, and N is a Poisson variable with the mean r. If faults do not
exclude each other, only the parity of N matters, and a fault of probability q has the rate −½ ln(1 − 2q). If they do,
such as the 15 errors of one depolarized CX gate, they form a *group*, and only the first event of a group counts. To
have both at once, give every event a time between 0 and 1 that has no other meaning. The *record* of a fault is the
set of its times: a Poisson process with the rate r. The number of times is N, and the first event of a group is the
one with the smallest time in all its records.

All faults with the rate r_k and of one sort (in a group, or not) are of the *kind* k. Let μ_k be the law of their
records. A random measurement result is a fair coin. Coins are a kind as well, whose records are 0 or 1.

**Programs.** For this proof a program is one of two things:

* *stop(o)*: the shot is over, with the outcome o. The outcome says whether it failed, was discarded or was right.
* *read(k, next)*: the next fault or coin that the shot meets is of the kind k. When its record is x, the shot goes on
  as the program next(x).

Every program with `if` and `while` has this form: what a shot has read until now determines all its results, so also
its path, and what comes next. Its *depth*, the largest number of records that a shot can read, is finite, because
every loop has a limit.

In the law P of a program every record is new: read(k, next) draws x from μ_k, independently of all that came before,
and goes on as next(x).

### The path does not matter

Now take a table of independent records M[k,j] for all kinds k and j = 0, 1, 2, …, where M[k,j] has the law μ_k.
Play a program with it: if a shot comes to read(k, next), and has met j faults of the kind k before, it takes x =
M[k,j].

> **Lemma.** Played with the table, a program has the law P: all that a shot reads, in this order, and so its outcome,
> has the same distribution as with new records.

*Proof.* We show more: this holds if counting begins at any numbers a = (a_k), that is, if the first record of the
kind k is M[k,a_k], and so on. The proof is by induction on the depth of the program.

If the depth is 0, the program is stop(o), and nothing is read.

Otherwise it is read(k, next). It takes x = M[k,a_k], which has the law μ_k, as in P. After that the shot is next(x),
a program of smaller depth, that begins to count at a', where a'_k = a_k + 1 and all other numbers are as in a. So it
reads only places (l, j) with j ≥ a'_l. The place (k, a_k) is not among them. So all records that the rest can read
are independent of x. For every fixed x, the rest of the shot is therefore next(x), played with a table of independent
records from a' on, and by the induction hypothesis it has the law P of next(x). With Fubini's theorem we take the
mean over x: first x from μ_k, then the rest from the law of next(x). This is the law P of read(k, next). ∎

It does not matter that next(x) decides which place is read next, that the shot reads more or fewer places than
others, or that the place (k, 5) is a different fault in another shot. What matters is that no place is read twice,
and the numbers j take care of this.

### From the table to a list and a seed

Choose any numbers C_k. The places (k, j) with j < C_k become the columns c, each with the rate r_c = r_k. Let Λ = Σ
C_k r_k be the sum of their rates.

**The list.** The records of all columns are independent Poisson processes. Together they are one Poisson process with
the rate Λ, in which every event belongs to the column c with the probability r_c/Λ, independently of all others. In
other words: a list of n columns, where n is a Poisson variable with the mean Λ and every entry is drawn by itself in
proportion to the rates. This is the list L that the methods draw. Its order is that of the times, and more is not
needed: a shot asks only how often a fault happened and which event of a group came first. Events at places that the
shot does not come to are in the list, too. They do nothing.

**The seed.** Coins and the places with j ≥ C_k are not in the list. The engine makes them when the shot comes to
them, from the seed S of the shot. Let us call these events *late*. Between two of them there is an exponential
distance in the sum of the rates that the shot has passed, which is again a Poisson process. If a late event falls
into a group that has had m − 1 events, it takes the lead with the probability 1/m. This is right, because the last of
m independent times is the smallest with this probability, in whatever order the others are.

So there is a fixed function F with

    outcome of a shot = F(L, S),

and the lemma says:

> **Theorem.** Let n be a Poisson variable with the mean Λ, L a list of n independent columns with the probabilities
> r_c/Λ, and S an independent seed. Then F(L, S) has the law of the outcome of the program, for every choice of the
> numbers C_k that does not depend on this shot.

The C_k decide about speed only. They come from about 80,000 shots with seeds of their own: they are the largest
numbers of places that these shots passed.

### What follows for each method

Let g be any function of the outcome, for example 1 if the shot failed and was kept. By the theorem

    E g = Σ Pois(n; Λ) g(n),        g(n) = E[g(F(L, S)) | n events].

This is the formula on which `scalerqec.rare` rests ([what is computed](rare_events.md#what-is-computed)), and nothing
else about the faults is used there. In detail:

* **`stratified`** estimates each g(n) from random lists of n columns, which is right by definition.
* **`importance`** draws lists from another law and gives each a weight, the ratio of the two probabilities. The
  outcome is the same function F, so the weighted mean has the right expectation.
* **`ladder`** deletes random events from lists. A random list of n columns without a random one of them is a random
  list of n − 1 columns, whatever F is. Deleting an event can change the path, and then the events after it hit other
  faults. This does not matter: F says what the new list does. What `ladder` assumes for circuits, it assumes here
  too, and tests it.
* **`splitting`** changes lists by moves that keep the law of (L, S), and refuses those after which the shot does not
  fail.
* **Discarded shots.** The logical error rate is E[failed and kept] / E[kept]. Each of the two is a mean of the kind
  above and is estimated without bias. Their ratio has a bias that falls like 1/shots, as for every post-selected
  circuit.
* **All small sets.** If no late fault can happen and a shot uses at most m coins, then S matters only through the
  first m coins. They are the lowest m bits of the seed, so the 2^m seeds 0, 1, …, 2^m − 1 give exact means over S. In
  this way `stratified` tries all lists of one or two events, and can say for certain that no single fault makes a
  program fail. It does so only if there are at most 6 coins and no groups.

**Other strengths of the noise.** If all rates are multiplied by s, g(n) stays the same and only Pois(n; sΛ) changes,
as long as there are no late faults. Late faults keep the rate that they had. So at the noise of the program itself
nothing is missing, and at another one a few faults have the wrong rate. How many this can be is measured with 16,384
shots, and the answer says it if their share is above 0.0001.

**What is lost.** A column has no fixed meaning. So there is no table that tells what a fault flips, and no method
that needs one: `min_weight`, `exact` and `sectors` do not take programs. (`logical_error_rate` has an exact sum over
paths of its own.)

### How the result depends on each noise

Let a shot pass m_k faults of the kind k, of which N_k happen, late or not. By the lemma, with the rates r'_k in place
of r_k the same course of the shot is

    Π (r'_k / r_k)^N_k exp(−(r'_k − r_k) m_k)

times as probable. The derivative of this at r' = r gives, for every g,

    d ln E g / d ln r_k = E[(N_k − r_k m_k) g] / E g.

This is by which power the logical error rate follows the noise of the kind k. Faults that the shot does not come to
do not count, neither in N_k nor in m_k.

### What was tested

The proof is about F, and F is a program with mistakes like any other. So the law of the outcomes was compared with
the exact sum over all paths, results and faults, which has none of this:

* 100 random programs with nested `if`, `while` and called functions, with independent and exclusive faults, and with
  discarded shots. Each has random C_k, also 0, so that listed and late events mix. The smallest of the 100 p-values
  of a χ² test with 100,000 shots is 0.011, and their distribution is flat.
* 8 kinds of noise so strong that several events fall into the same group in many shots.

80 of the programs and all 8 kinds of noise are in `tests/test_feedback/test_experiment.py`. The same file compares
every method with the exact sum for a program with a loop, once with discarded shots and once without.

**`splitting`** is the method whose error is hardest to know, because its shots have common ancestors. Its intervals were compared with exact
values in 1000 runs of 2 s, each with a seed of its own. In a perfect method, z = (result − exact) / error has the standard deviation 1.07
here, because the errors come from 16 families of shots, and 95 % of the intervals contain the exact value.

| Program | Exact LER | Runs | Mean result / exact | Standard deviation of z | In the interval |
|---|---|---|---|---|---|
| cat state, prepared until its check passes, p = 1e-5 | 5.0e-5 | 500 | 1.0006 ± 0.0008 | 1.03 | 97 % |
| the same with p = 0.002 | 0.00998 | 100 | 0.9975 ± 0.0016 | 1.02 | 97 % |
| the same, but a fifth attempt is a failure, p = 1e-4 | 5.0e-4 | 100 | 0.9993 ± 0.0015 | 0.93 | 98 % |
| the same with p = 1e-5 | 5.0e-5 | 100 | 1.0019 ± 0.0015 | 0.87 | 96 % |
| [[5,1,3]] code with flags, p = 1e-5 | 3.99e-8 | 100 | 1.0007 ± 0.0018 | 0.95 | 98 % |
| the same with p = 0.001 | 3.87e-4 | 100 | 1.0002 ± 0.0019 | 1.04 | 94 % |

**Published numbers.** The rules that stop the rounds of Shor-style error correction early (arXiv:2208.05601) are such programs, with up to
25 rounds for d = 9. [reproductions.md](reproductions.md) compares their pseudothresholds and average numbers of rounds.

**Diagnosis.** The budget was compared with derivatives of the exact sum, for the kinds of noise and with discarded shots, and what-ifs with the exact
sum for the other noise. `tests/test_feedback/test_diagnosis.py` repeats this.
