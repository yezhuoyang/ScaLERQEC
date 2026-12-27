import LogicalQ.Audit
import LogicalQ.Text
/-!
# LogicalQ: circuits with a specification

| File | Content |
|---|---|
| `Kernel` | six commands, one rule for each, and what a specification means; a checker that tries all results |
| `Circuit` | the same commands as data, results as sums, and what a line `{ assertion } command` says. **To be read** |
| `Derivation` | a checker for such lines, for all results at once; it is proved from the rules of `Kernel` |
| `Gates` | the names of the gates. **To be read** |
| `Text` | the text of a circuit in the language of Stim, which is compared with the circuit that people get. **To be read** |
| `Matrices` | each gate is its usual matrix, up to a phase |
| `Loop` | programs that call themselves: a proof for every number of turns |
| `Example` | right and wrong derivations |
| `Code` | what each promise of a code means: `⟦n, k, d⟧`, X̄ and Z̄, `weight ≤ w`, … **To be read** |
| `Certificate` | one rule for each of these promises, for a code that is written down |
| `Block` | what a flow means if the inputs are blocks of a code, and results that are certain. **To be read** |
| `library` | codes with their proofs |
| `Audit` | the axioms of the theorems |
-/
