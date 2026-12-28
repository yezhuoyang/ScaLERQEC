import LogicalQ.Audit
import LogicalQ.NoiseText
import LogicalQ.NoiseEquations
import LogicalQ.Text
/-!
# LogicalQ: circuits with a specification

| File | Content |
|---|---|
| `Kernel` | six commands, one rule for each, and what a specification means; a checker that tries all results |
| `Circuit` | the same commands as data, results as sums, and what a line `{ assertion } command` says. **To be read** |
| `Derivation` | a checker for such lines, for all results at once; it is proved from the rules of `Kernel` |
| `Rules` | the names of the rules in a printed proof |
| `Hoare` | what each rule means: a theorem about `{ A } c { B }` |
| `Gates` | the names of the gates. **To be read** |
| `Spec` | what a specification means, part by part as it is written. **To be read** |
| `Text` | the text of a circuit in the language of Stim, and of a specification. Lean compares both with what people get. **To be read** |
| `Term` | from a specification to what the checker reads |
| `Matrices` | each gate is its usual matrix, up to a phase |
| `Loop` | programs that call themselves: a proof for every number of turns |
| `Repeat` | the same program again and again: one round is proved, and then every number of rounds is |
| `Rounds` | the same as `Repeat`, computed quickly: for programs with many checks |
| `Example` | right and wrong derivations |
| `Code` | what each promise of a code means: `⟦n, k, d⟧`, X̄ and Z̄, `weight ≤ w`, … **To be read** |
| `Certificate` | one rule for each of these promises, for a code that is written down |
| `Branch` | the distance of larger codes: a search with symmetries that ends early |
| `Complete` | every true promise about a code has a certificate that these rules accept |
| `Tables` | checks that are given by matrices: what each sign means. **To be read** |
| `TableProof`, `Numbers` | the same matrices, computed quickly |
| `Block` | from the lines of a proof to the whole specification, also for blocks of codes and for results that never happen |
| `Many` | up to 64 lines of a specification go through a circuit together: for programs with many qubits and checks |
| `Seen` | which signs fixed Pauli errors change: the same in every course of events, so a detector has one value. **To be read** up to `passes` |
| `AllFlows` | every true specification of a circuit has a proof with these rules |
| `Source` | the same for programs as they are written: what their steps mean, and `Source.complete` |
| `library` | codes with their proofs |
| `library/Concatenated` | what a code inside a code is, and its distance, for all pairs of codes. **To be read** up to `code` |
| `Noise` | what a noise model is, what each of its promises means, and what the rules of a text say. **To be read** |
| `NoiseLaw`, `NoiseRules`, `NoiseCases`, `NoiseProof` | the promises for every circuit follow from finitely many inequalities, and how these are proved |
| `NoiseTable`, `NoiseShort`, `NoiseWrong`, `NoiseSmall` | the table of a model is right, also in its short forms; examples against wrong promises; three lines are enough for them |
| `NoiseStim` | a circuit with noise as Stim reads it, and when it has the noise of a model. **To be read** |
| `NoiseText` | the text of a model, of its table and of a circuit with noise, which is compared with what people see. **To be read** |
| `NoiseEquations` | promises such as `gate₂ = p`: at every such place, something happens with this probability, not more and not less. Its first part and `Model.upper` are **to be read** |
| `NoiseFits`, `NoiseLoops` | a checker for circuits with noise, which looks at every loop once |
| `NoiseResults` | the detectors and observables of such a circuit, and how likely each outcome is for quantum mechanics. **To be read** |
| `NoiseFast` | a check for the same that is fast in the kernel |
| `ErrorRate` | the logical error rate of a program with noise and a decoder: what it is, by Born's rule, and how it is computed for every value of a parameter. **To be read** up to `Model.ErrorRate` |
| `Twins` | the logical error rate from promises: an upper end for every decoder that corrects `t` errors, and a lower one for every decoder at all |
| `SameCircuit` | whether a circuit is a program with a specification |
| `Decoded` | the promise `corrects(t)` is a Hoare triple of the program of the decoder in DecoderIR. **To be read**: the hypothesis of `Corrects.of_triple` |
| `NoiseOutputs` | the same for the fault table that is sampled |
| `NoiseExample` | right and wrong models |
| `Risk` | the logic for probabilities at the end of an experiment: its rules, and that they are sound. **To be read** up to `Derives` |
| `Ties` | the rule H-ties: of `T` and `T ⊕ z`, only one gets the same answer |
| `Closed`, `Counts` | the search for all small sets of errors that no check sees, for the kernel, and why it finds all |
| `Fewest` | a decoder that finds the fewest errors: an upper end from these sets |
| `Leading` | the halves of the smallest sets in groups with one syndrome: the same first term for the upper end and for the lower one |
| `StepsFast`, `StepsFewest` | the lines of a derivation for such a decoder |
| `Audit` | the axioms of the theorems |
-/
