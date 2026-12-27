# Dynamic circuits

A dynamic circuit decides with `if` and `while` on its own measurement results. `scalerqec.feedback` has the language
and all ways to compute its logical error rate.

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