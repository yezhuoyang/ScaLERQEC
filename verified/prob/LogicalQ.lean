import LogicalQ.Audit
import LogicalQ.NoiseText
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
| `Noise` | what a noise model is, what each of its promises means, and what the rules of a text say. **To be read** |
| `NoiseLaw`, `NoiseRules`, `NoiseCases`, `NoiseProof` | the promises for every circuit follow from finitely many inequalities, and how these are proved |
| `NoiseTable`, `NoiseWrong`, `NoiseSmall` | the table of a model is right; examples against wrong promises; three lines are enough for them |
| `NoiseStim` | a circuit with noise as Stim reads it, and when it has the noise of a model. **To be read** |
| `NoiseText` | the text of a model, of its table and of a circuit with noise, which is compared with what people see. **To be read** |
| `NoiseFits`, `NoiseLoops` | a checker for circuits with noise, which looks at every loop once |
| `NoiseOutputs` | the detectors and observables of such a circuit, and its fault table |
| `NoiseExample` | right and wrong models |
| `Audit` | the axioms of the theorems |
-/
