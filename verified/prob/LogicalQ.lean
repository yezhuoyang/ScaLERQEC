import LogicalQ.Audit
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
| `Example` | right and wrong derivations |
| `Code` | what each promise of a code means: `⟦n, k, d⟧`, X̄ and Z̄, `weight ≤ w`, … **To be read** |
| `Certificate` | one rule for each of these promises, for a code that is written down |
| `Branch` | the distance of larger codes: a search with symmetries that ends early |
| `Complete` | every true promise about a code has a certificate that these rules accept |
| `Tables` | checks that are given by matrices: what each sign means. **To be read** |
| `TableProof`, `Numbers` | the same matrices, computed quickly |
| `Block` | from the lines of a proof to the whole specification, also for blocks of codes and for results that are certain |
| `library` | codes with their proofs |
| `Audit` | the axioms of the theorems |
-/
