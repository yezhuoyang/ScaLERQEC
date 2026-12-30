# The rules in a printed proof

Each line of a proof names the rule that it follows by, and the lines that the rule uses:

```text
  4  ∀ T: { s = ∂T } Majority { E ⇔ |T| > 1 }                     by H-weaken, lines 1, 2 and 3: |T·A| ≤ 1 if |T| > 1
  5  ℙ[ |T| > 1 ] = 3·p²·(1 − p) + p³                             by H-sum
  6  ℙ[E] = ℙ[ |T| > 1 ] = 3·p² − 2·p³                            by H-promise, lines 4 and 5
```

`print(hoare.TABLE["H-promise"])`, after `from scalerqec.language import hoare`, shows a rule with all that it needs.

## How likely an event is

T are the errors that happen, ∂T is what the decoder gets of them, L(T) is what they do to the logical qubit, c is the answer of the decoder D, and E is the event.

| Rule | What the line says | Why | Rests on |
|---|---|---|---|
| H-flow | `{ Z̄(q) = (−1)^x } q, d ← c(q) with errors T { d = ∂T, Z̄(q) = (−1)^(x ⊕ L(T)) }` | What the program does, and what the errors change of it: ∂T are the results that T flips, and L(T) says whether T changes the sign. | the program and the noise. The kernel computes it |
| H-decoder | `∀ T, φ: { s = ∂T } D { c = L(T) }` | What the decoder promises for the errors T with φ, such as \|T\| ≤ 1. | the proof of the decoder |
| H-order | `∀ T, \|T\| ≤ k: \|T ∖ B\| ≤ 1, for k = 2 or 3` | B is the basis that an elimination finds, and it takes the errors with more fired checks first. After few errors T no other error has as many fired checks as they have, so they come first, and at most one of them is outside of B. | how many checks the errors flip and share, which the kernel looks at |
| H-sum | `ℙ[φ] = the sum of ℙ[T] over all T with φ` | φ is about the errors only, such as \|T\| > 1. | **basic** |
| H-promise | `ℙ[E] ≤ v` | After errors with φ the promise of the decoder says whether E happens. If it does not, E needs other errors. If it does, then ℙ[E] ≥ ℙ[φ]. | H-sum, H-minus, H-groups |
| H-twins | `ℙ[E] ≥ the smaller one of ℙ[T] and ℙ[T'], and the sum of these over many pairs` | The decoder gets the same bits for both, so it gives both the same answer. This holds for every decoder. | H-groups, with two errors in a family |
| H-weaken | `ℙ[E] ≤ v`, from `ℙ[A] ≤ u` | A happens whenever E does, and u ≤ v. For `≥` it is the other way round. | H-sum, H-minus |
| H-both | `ℙ[E] = v` | The upper and the lower end are the same number. | what `=` means |
| H-union | `ℙ[A ∨ B] ≤ a + b` | Two events together are at most as likely as the sum. | H-sum, H-minus |
| H-minus | `ℙ[A ∧ B] ≤ a − b` | What A has without B is missing in A ∧ B. | **basic** |
| H-groups | `ℙ[E] ≥ k·w, if each T ∈ F has ℙ[T] ≥ w, and the sum of these over many families F` | The decoder gives all of them the same answer. If its promise excludes some answers, the others are the possible ones. | **basic** |
| H-noise | `ℙ[E] is the same number for both` | For E it does not matter which error it was, only what it flips. | what the noise is, not which errors are named |
| H-independent | `ℙ[E] is the same number for independent errors` | At most one of X, Y and Z happens at a place. If instead each one happens by itself with a probability q, the same is flipped equally often. For p/3 each, `(1 − 2·q)² = 1 − 4·p/3`. | what the noise is |
| H-large | `ℙ[ ∂T = 0 ] ≤ v for r ≤ p ≤ u` | The probability that nothing is seen is a mean of products, with a factor for each place. More noise makes no factor larger in size. So the value for the least p is an end for all the others. | what the noise is |
| H-unit | `f(ℙ[E]) ≤ f(v)` | f is the formula of a paper for one of several rounds or copies. It is a statement about the number ℙ[E], not about the copies. For 3 rounds, ℙ[E] ≤ 0.01 gives (1 − 0.98^(1/3))/2 ≤ 0.00336 for one. | what `≤` means |
| H-share | `a/C(n, k) ≤ ℙ[ E \| \|T\| = k ] ≤ b/C(n, k)` | If all errors have one kind and one probability p, all sets with k errors are equally likely. So the value is the share of the sets for which E happens, and it is the same for every p. With k = 3 of n = 36 qubits there are C(36, 3) = 7140 sets. | what a probability under a condition is |
| H-turns | `𝔼[ rounds ] = 1 + ℙ[ again = 1 after turn 1 ] + … + ℙ[ again = 1 after turns 1, …, m − 1 ]` | The mean number of turns is 1 plus the probabilities of further turns. | what a mean and a loop with a limit are |
| H-calls | `𝔼[ rounds ] = k + ℙ[ W₁ ] + ℙ[ W₂ ] + …` | The mean number of calls: k calls are always there, and each other one counts with the probability that a run takes its way W through the decisions. For example, `𝔼[ rounds ] = 2 + ℙ[ a ≠ b ] + ℙ[ a ≠ b ∧ b ≠ c ]`. | what a mean and a decision are |
| H-words | `𝔼[ rounds ] ≤ a sum of products of E₁, E₂, …` | A round is measured until a rule ends it, and the rule only looks at which neighbouring results differ. For each such pattern the number of rounds is known. Eₖ is the probability that k comparisons in a row see no difference, and comparisons that are not neighbours are independent. For example, `𝔼[ rounds ] ≤ 5 − E₁ + 2·E₁² − 3·E₂`. | what a mean and a decision are |
| H-ways | `ℙ[E] = ℙ[ W₁ ∧ E ] + ℙ[ W₂ ∧ E ] + …` | Each run takes exactly one way W through the decisions, and each way is a circuit without decisions. So the ends for the ways are added. For example, `ℙ[E] = ℙ[ a ≠ b ∧ E ] + ℙ[ a = b ∧ E ]`. | what a decision is |
| H-mean | `𝔼[N] = q(1) + … + q(m)` | N ≤ m, and `ℙ[ j ≤ N ] = q(j)`. The mean of a number that counts is the sum of the probabilities that it is 1 or more, 2 or more, and so on. If one more turn of at most 3 has probability u = 0.18 each time, `𝔼[ rounds ] = 1 + u + u² = 1.2124`. | what a mean is |
| Born's rule | `{ input } ↦ { ℙ[φ] ≤ v }` | The probability of φ in the final state is that of the event E about the errors and the answer. | what a state and a measurement are |
| by the kernel | such as `∀ T, \|T\| = 2: ∃ T', …` | No rule, but a fact about the errors and what each of them flips: for example, X and Y on a qubit flip the same results, so they are one error with probability 2·p/3. No decoder runs there. | the table of the errors, computed by Lean |

The three basic rules are enough for every true `ℙ[E] ≤ v` and `ℙ[E] ≥ v` about a finite list of errors, a number p, and a decoder that always ends, with an answer or with ⊥. The others make a proof short.

## Programs and decoders

| Rule | What the line says | Why |
|---|---|---|
| H-skip | `{ P } skip { P }` | A program that does nothing changes nothing. |
| H-seq | `{ P } c ; d { Q }` | What holds after the first part has to be what the second part needs. |
| H-if | `{ P } if b { c } else { d } { Q }` | Both branches have to lead to the same. |
| H-weaken | `{ P } c { Q }` | One can know more before the program, and forget something after it. |

**Only programs with qubits.** A and B are operators, and m and e are results.

| Rule | What the line says | Why |
|---|---|---|
| H-init | `{ A } q ← \|0⟩ { A }`, `{ A } q ← \|0⟩ { Z(q)·A }` | A does not contain the qubit q. Afterwards Z(q) is 1, so it can be added. |
| H-meas | `{ A } m ← M(P) { A }`, `{ A } m ← M(P) { (−1)^m·P·A }` | What commutes with P stays. Afterwards P is (−1)^m, so it can be added with this sign. |
| H-gate | `{ A } U { B }` | The gate U makes B from A. |
| H-pauli | `{ (−1)^e·A } P^e { A }` | P is applied if the sum e is 1. This changes the sign of A. What commutes with P stays. |
| H-abort | `{ A } abort { B }` | A discarded shot is not counted, so nothing has to be known for it. |
| H-cases | `{ A } c { B }` | There is one proof for each value of the sum e. |
| H-never | `{ A } c { e = 1 → B }` | The sum e is always 0. So nothing has to be known for e = 1. |
| H-rec | `{ A } c(n) { B }` | The program calls itself with the number before, and what is said of it can be used for this call. |
| H-repeat | `{ A } repeat n { c } { (−1)^(e[0] ⊕ … ⊕ e[n − 1]) A }` | The same commands n times, each time with their own results: e[r] is the sum e of round r. It is true for every n. |
| H-loop | `{ A } b ; repeat n { c } ; d { B }` | I is the invariant: it is true after b, every turn of the loop keeps it, and d turns it into B. It is true for every n. |

**Only decoders.** P and Q are formulas about the variables.

| Rule | What the line says | Why |
|---|---|---|
| H-assign | `{ Q[x := e] } x ← e { Q }` | What is wanted of x has to hold for e. The places in e exist, or the program gives up. |
| H-store | `{ i < n → Q[a := a with e at i] } a[i] ← e { Q }` | The array a has n entries. After this step it is as before, but for the entry i, which is e. |
| H-require | `{ b → Q } require b { Q }` | After it, b is known: the program gives up if b is 0. |
| H-while | `{ I } while b { c } { I ∧ ¬ b }` | The invariant I holds before every turn. The number v gets smaller in every turn, so the loop ends. |
| H-for | `{ I[i := 0] } for i < n { c } { I[i := n] }` | In the invariant I, i is the number of turns that are done. |
| H-frame | `{ P ∧ R } c { Q ∧ R }` | What a part of a program does not touch stays as it is. |

## Codes

| Rule | What the line says | Why |
|---|---|---|
| C-rows | `the checks are the rows of the matrices` | Lean multiplies the matrices of the text, and compares the result with the checks. |
| C-commute | `all checks can be 1 together` | The checks are observables, and every two of them commute. |
| C-count | `n − k checks are independent` | Each of these errors is seen by only one check, so no check is a product of the others. Every other check of the code is a product of these. |
| C-logical | `X̄ and Z̄ are the operators of k qubits` | Also all X̄[i] commute with each other, and so do all Z̄[i]. |
| C-operator | `distance ≤ d` | The error E changes a logical qubit, and no check sees it. |
| C-distance | `distance ≥ d` | The next rule says how this is known: C-search, C-halves, C-copies or C-branch. |
| C-search | `distance ≥ d` | Every error on fewer than d qubits is a product of two of them. |
| C-halves | `distance ≥ d` | If every check has only X or only Z, then X errors and Z errors can be looked at one after the other. |
| C-copies | `distance ≥ d` | An error that changes the logical qubit touches every copy. |
| C-branch | `distance ≥ d` | A violated check needs one more error on one of its qubits, so only these are tried. |
| C-product | `distance ≥ d` | This is for the hypergraph product of A and B, by a theorem in Lean (Tillich and Zémor). |
| C-inside | `distance ≥ c·d` | Every qubit of C is a block of D. A theorem in Lean says for all C and D that this is a code with the logical qubits of C. An error on fewer than d qubits of a block that no check sees does nothing to this block, so an error on fewer than c·d qubits changes fewer than c qubits of C. |
| C-weight | `weight ≤ w` | The qubits of every check are counted. |
| C-degree | `degree ≤ w` | The checks on every qubit are counted. |
| C-CSS | `CSS` | Every check has only X or only Z. |
| C-library | `all promises of the family` | A theorem of the library is about every size of the family. Lean compares the operators one by one. |
