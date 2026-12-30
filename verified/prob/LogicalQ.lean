import LogicalQ.Audit
import LogicalQ.NoiseText
import LogicalQ.NoiseEquations
import LogicalQ.Text
import DecoderProof.Corrected -- the text of a theorem about an error rate has the text of its decoder in it
import DecoderProof.UnionFind
import DecoderProof.Fewest
import DecoderProof.OneTurn
import DecoderProof.OneTurnSweep
import DecoderProof.Likeliest
import DecoderProof.TablesQuick
import LogicalQ.StepsRounds
import LogicalQ.StepsSets
import LogicalQ.StepsFirst
import LogicalQ.StepsExact
import LogicalQ.StepsSum
import LogicalQ.StepsNear
import LogicalQ.NearLines
import LogicalQ.StepsGroups
import LogicalQ.StepsKept
import LogicalQ.StepsTable
import LogicalQ.ForColors
import LogicalQ.StepsColors
import LogicalQ.StepsKeptNear
import LogicalQ.WeighsFast
import LogicalQ.PieceSame
import LogicalQ.StepsStretch
import LogicalQ.StepsSame
import LogicalQ.StepsNoMore
import LogicalQ.StretchExample
import LogicalQ.StepsWays
import LogicalQ.Least
import LogicalQ.CourseOnce
import LogicalQ.StepsGiven
import LogicalQ.StepsHalves
import LogicalQ.DecisionPaths
import LogicalQ.DecisionProgram
import LogicalQ.DecisionLines
import LogicalQ.DecisionsExample
import LogicalQ.DecisionNumbers
import LogicalQ.OpsFast
import LogicalQ.DecisionMean
import LogicalQ.DecisionRates
import LogicalQ.Average
import LogicalQ.AverageExample
import LogicalQ.Crossing
import LogicalQ.Counter
import LogicalQ.CounterText
import LogicalQ.ForSmallest
import LogicalQ.StepsFlips
import LogicalQ.ForFewest
import LogicalQ.ColorLines
import LogicalQ.KeptExactly
import LogicalQ.Distillation
import LogicalQ.ToricText
import LogicalQ.CondSums
import LogicalQ.AverageCalls
import LogicalQ.AverageCallsExample
import LogicalQ.RateCalls
import LogicalQ.EveryRate
import LogicalQ.Digits
import LogicalQ.KeptShare
import LogicalQ.SpectrumRun
import LogicalQ.Curve
import LogicalQ.FewErrors
import LogicalQ.CurveFew
import LogicalQ.CurveTables
import LogicalQ.RangeWeights
import LogicalQ.RangeCurve
import LogicalQ.RangeLines
import LogicalQ.PerRound
import LogicalQ.CurveRate
import LogicalQ.CurveUnits
import LogicalQ.SpectrumEvents
import LogicalQ.SpectrumWide
import LogicalQ.KeptRange
import LogicalQ.FewTimes
import LogicalQ.FewAnswers
import LogicalQ.KeptFew
import LogicalQ.RangeKinds
import LogicalQ.KeptCurve
import LogicalQ.library.SurfaceWords
import LogicalQ.RangedLines
import LogicalQ.BridgeQuick
import LogicalQ.BridgeEdges
import LogicalQ.BridgeNear
import LogicalQ.BridgeTime
import LogicalQ.BridgePacked
import LogicalQ.BridgeCounts
import LogicalQ.BridgeNearCounts
import LogicalQ.QuickTable
import LogicalQ.CurveCrossing
import LogicalQ.CurveRoundsExample
import LogicalQ.WeighsShort
import LogicalQ.WeighsOnce
import LogicalQ.RangedOnce
import LogicalQ.RepeatLines
import LogicalQ.SameTable
import LogicalQ.RepeatInLine
import LogicalQ.AdaptiveTables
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
| `Memory` | a preparation, any number of rounds, and the last measurements: a loop with an invariant |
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
| `Experiment` | an assertion about the final state of a program with noise and a decoder, such as a logical error rate: the text, what it means, and how it is printed. **To be read** |
| `FinalState` | what the final state is, and the probability of an event by Born's rule. Its first part is **to be read**, the rest proves that this is a sum over the errors |
| `Counter` | a program that counts, such as `rounds ← rounds + 1`: the triples are about its circuit, and the counter is between two numbers. Its first part is **to be read** |
| `CounterText` | the counter of a program that Python has written: `counted` is the circuit with what each step adds, and `shown` prints it |
| `Decisions` | programs with `if` and loops beside noise: what they mean, and the rules H-if, H-mean and H-turns as theorems about it. Its first part is **to be read** |
| `DecisionPaths` | the rules H-if and H-mean for all decisions of a program at once: sums over circuits without decisions. The ways through a program are **to be read** |
| `DecisionProgram` | a program with a counter as a tree of decisions, and when it is the same as one with time steps and noise. **To be read** |
| `DecisionLines` | the lines of a derivation about a loop, with a rule for each: H-sum, H-turns, H-mean. `While.Mean` is the theorem, **to be read** |
| `DecisionsExample` | `Pair`: prepare two qubits until their check is 1, at most three times. `PairRounds` is the mean number of rounds for every rate `p`, line by line |
| `DecisionNumbers` | from a sum of the kernel (`LerProof.Factors`) to the probability that a run takes a way through the program: `Model.ends_within` |
| `OpsFast` | the operations of a program, quickly for the kernel |
| `DecisionMean` | `Counted.Mean`: ends of the mean of a counter, for a program with `if`, from a sum of the kernel for each decision; and that a program is what stands beside the noise. Its first part is **to be read** |
| `DecisionRates` | `Counted.Rate`: the same for the probability of an event about the final state and the bits that the program returns. Its first part is **to be read** |
| `Average` | the text of an assertion about a mean, `{ 𝔼[ rounds ] = 1 + u + u² }`, and of the lines of its derivation. **To be read** |
| `AverageExample` | `PairRounds` as it is printed, with the theorem behind each line |
| `AverageCalls` | the same for the mean number of calls of a program with `if`: which calls there are after each decision. **To be read** up to its text |
| `AverageCallsExample` | the smallest one: a third round of the repetition code if the first two differ, line by line |
| `RateCalls` | the text of an assertion about an error rate for such a program, a last program without noise and a decoder, and the rule H-ways. **To be read** up to its text |
| `EveryRate` | one table of errors for every p: the kernel compares it with the circuit at one p, and it holds for every smaller one |
| `CondSums` | an XOR of results in an `if` is one sum: then the kernel needs little memory for such programs |
| `Crossing` | a probability is continuous in `p`, so it is equal to `p` between two values of `p` where it is smaller and larger |
| `SameCircuit` | whether the circuit with noise is this program. **To be read** |
| `EachQubit` | ∀ and ∃ over the logical qubits of a block, and what Lean refuses: a qubit that is not there, or ∀ in the place of ∃ |
| `SameNoise` | circuits with less noise than the text says, or with noise somewhere else: Lean refuses them |
| `Risk` | a logic for such probabilities, H-sum, H-promise, H-twins, …: its rules are true, and complete for every decoder that always answers. **To be read** up to `Derives` |
| `Weights`, `Places` | the sums, and the rules for noise that is the same at every place |
| `Steps` | each line of a printed derivation as a statement, and one theorem for each rule |
| `NoiseOutputs` | the same for the fault table that is sampled |
| `NoiseExample` | right and wrong models |
| `Ties` | the rule H-ties: of `T` and `T ⊕ z`, only one gets the same answer |
| `Closed`, `Counts` | the search for all small sets of errors that no check sees, for the kernel, and why it finds all |
| `Fewest` | a decoder that finds the fewest errors: an upper end from these sets |
| `Leading` | the halves of the smallest sets in groups with one syndrome: the same first term for the upper end and for the lower one |
| `StepsFast`, `StepsFewest` | the lines of a derivation for such a decoder |
| `AllSets`, `StepsSets` | the same for a small code: all sets of errors stand in the text, and both ends come from counting them |
| `FirstSets`, `StepsFirst` | the exact rate for a small code, if the decoder promises the first smallest set: then the errors decide whether the event happens |
| `LongSum`, `Losing`, `StepsExact` | the exact rate for a code with few checks, such as 31 qubits and 15 checks, if smallest sets with one syndrome flip the same: one number holds what all sets of errors flip |
| `AsCircuit`, `StepsSum` | both ends from a sum over all syndromes that the kernel does (`LerProof.Syndromes`), why the weights of a decoder are those of the noise, and lower ends for every function that could be a decoder |
| `StepsNear`, `NearLines` | the same for every decoder whose set of edges is close to a lightest one, and its derivation line by line |
| `StepsGroups` | the same for several observables at once, where lightest sets with one syndrome can flip different ones, as on a torus |
| `WeighsFast` | the same check of the edges and their weights, for large tables: in parts, and with a table for the products of the edges |
| `StepsKept`, `KeptShots` | the shots that are kept if all bits of the decoder are 0: how often this is, and the rate of an event in these shots, with the smallest example |
| `StepsKeptNear`, `KeptDecoded` | the same if only the first bits have to be 0 and a decoder gets all of them: again both numbers in one theorem, with the smallest example |
| `InjectedExample` | the smallest memory with an injected state: one check is known after the preparation, two are read at the end, and Lean refuses the other one as known |
| `SetsExample` | a noise model with sets of qubits: the text says which ones, with other sets the assertion does not hold, and without them it has no proof |
| `RangeExample` | an assertion for `0 ≤ p ≤ 1` with a noise model for `p ≤ 1/2`: it does not hold, and what this comparison does not see |
| `StepsTable` | both ends if the promise of the decoder leaves several answers open: a table has the possible ones for each syndrome |
| `ForColors`, `StepsColors` | the assertion about a decoder for color codes and every other one with the same promise, and both ends for all of them |
| `ForSmallest` | the same assertion with smallest sets in the place of lightest ones, where all errors are equally likely. **To be read** up to `Experiment.HoldsForSmallest` |
| `ColorLines` | its derivation, as lines with rules that people read |
| `Digits` | one theorem for all `p`: the kernel adds up an event once, with a large number for the odds, and the digits of the result are the coefficients of the rate |
| `Curve` | one theorem for all `p ≤ p₀`, also for places with several rates: a rate is the probability of no error times a series without negative coefficients, so its first terms are a lower end, and one upper end at `p₀` is enough for all smaller `p` |
| `CurveTables` | the table of all patterns, with digits: how likely each pattern of a few detectors is, for all `p` at once |
| `RangeNear` | which answers are sure for the weights of every `p ≤ p₀`: fewer edges win, and the rest of a weight has two whole numbers as its ends |
| `RangeWeights` | these two numbers for each edge, checked by the kernel for all `p ≤ p₀` together |
| `RangeTables` | the kernel counts the patterns with a sure answer: one table for each number of errors |
| `RangeCurve` | from these counts to both ends of a rate, for every `p ≤ p₀` |
| `ForRange` | the assertion for all small `p`: the decoder is made for any `p′ ≤ p₀`, and the ends are formulas in `p`. **To be read** up to `Experiment.textAt` |
| `RangeEnds` | the kernel compares the counts with the numbers in these formulas, and one published `p` with the formulas |
| `RangeLines` | the derivation of this assertion |
| `PerRound` | the unit of a paper: the rate for each round, and for any of some copies. **To be read** up to `PerRound` |
| `Cycles`, `StepsCycles` | both ends for a larger code from the small sets `z` that no check sees: more than half of one, or half of it and one of the answers for `T` and `T ⊕ z` |
| `StepsFlips` | X, Y and Z on each qubit, seen in one basis: one error with probability `u = 2·p/3`, so all rules for one error at each place are rules for this noise |
| `ForFewest` | the rate for every decoder that takes a smallest set, from the same lines as for the one of the text. **To be read** up to `Experiment.textForFewest` |
| `Logarithms` | a check that a whole number is `k·ln((1 − P)/P)`, rounded |
| `Backwards`, `BackwardsFast` | random results whose comparisons are known: the kernel goes back through the circuit, with all signs, and with one walk for all comparisons |
| `RoundFlow`, `EachRound`, `RoundFast` | a loop of rounds with noise: the kernel goes back through one round |
| `PieceTree`, `PieceWays`, `PieceCount` | the search in the graph of one round, for the kernel, and what it counts |
| `PieceSame` | the same graph with other names of its qubits and checks, such as that of the X checks: no second search |
| `RoundSets`, `LayerCounts`, `RoundErrors` | from one round to all rounds, with flipped results |
| `GraphCases`, `SetNoise`, `FewestNoise` | why such a decoder and any other one end in the event, for these sets |
| `HalfSum`, `FewestSum`, `SharpSum`, `FarGroups`, `FarErrors` | the sums over these sets, for both ends |
| `RoundPrices` | the same if errors on qubits and flipped results have different probabilities |
| `RoundNumbers`, `Polys` | both ends as polynomials, and the kernel compares them |
| `Together` | outcomes with the same effect, such as X and Y in front of a Z check, are one error with the sum of their probabilities |
| `StepsRounds` | the lines of a derivation with a loop of rounds |
| `Independent`, `OwnRates` | the errors at one gate, of which at most one happens, have the same law as independent errors, if `p` is small |
| `Every` | what is true for every table of answers can be derived for every decoder, with the rule H-groups |
| `Overlaps`, `Near`, `Sharing` | a lower end for the probability that one of many sets of errors happens, if the sets have errors in common |
| `Ways`, `WaysLost`, `WaysShared`, `WaysTable`, `WaysPacked` | families of sets of three errors with one syndrome, and what flips what: the checks for the kernel |
| `WaysLower`, `WaysRule` | a lower end for every decoder from these families |
| `StepsStretch` | the table of errors, one round after the other, for circuits with gates |
| `StepsSame` | a quick check that a long circuit is the one of the text, if its operations are in the order of the program |
| `StretchExample` | an example by hand: two rounds of three qubits with flipped results |
| `StepsWays` | the lines of a derivation with noise at every operation |
| `Least` | the lower end for every decoder that reads the bits: for every `p`, for one `p`, and for one round |
| `CourseOnce` | the comparison of the circuit with the text in several theorems, so that a whole memory with many qubits needs less memory in the kernel |
| `SyndromeCounts`, `SyndromeEnds`, `StepsShares` | both ends for a code with few checks, for every decoder that takes a smallest set: for each syndrome the kernel counts the sets of `k` errors |
| `ErrorCount` | what `ℙ[E \| \|T\| = k]` means for a noise model, and that it is a number without `p`, if there is one kind of error. **To be read** up to `Model.Share` |
| `StepsGiven` | an assertion about this probability, for every decoder that takes a smallest set: the text, what it means, and the theorem. **To be read** up to `Experiment.HoldsGiven` |
| `StepsHalves` | the same for larger codes and the first `k`: `ℙ[ E \| \|T\| = k ] = Σ (\|F\| − 1) / C(n, k)`, where `F` are the families of halves of the smallest sets that no check sees |
| `Characters`, `StepsKeptExact`, `KeptExactly` | the shots that are kept, exactly and for every `p`: both probabilities are sums over all XORs of the bits, with the smallest example |
| `Distillation` | magic state distillation with density matrices, as in arXiv:1905.06903: the error of the output is a quotient of two polynomials. **To be read** up to `Protocol.error` |
| `MeasureAll` | the program that measures all checks of a code, with its specification, for every code |
| `OneLayer` | one error at each qubit and then all checks, for any number of qubits: the probability at the end as a sum over sets of errors |
| `Rings`, `Loops` | both ends from sets `z` that no check sees, for an open number of qubits: at least half of one, for every decoder, and all loops of a graph with four edges at each check |
| `PauliWords` | from the operators of a code to its program and its circuit with noise |
| `Torus`, `ToricEvery` | the toric code of every distance: its rings, its loops, and what its program sees of the errors |
| `ToricRate` | both ends for every distance, for every decoder and for each one with a smallest set. The upper one goes to 0 for `p ≤ 0.0285` |
| `ToricText` | the same two theorems with their derivations, printed. **To be read** up to `upper`, and the text at the end |
| `StepsShare`, `KeptShare` | an assertion about the share of the kept shots alone: its text, its lines and the theorem, with the smallest example |
| `Spectrum`, `SpectrumTables`, `SpectrumRun` | `ℙ[ ∂T = 0 ]` for circuits with many checks: the mean over all sets `χ` of checks of a product over the places of errors, summed in a table with a slot for each bit of `χ` that later places need, with the smallest example |
| `FewErrors` | both ends from the cases with two errors at most, for circuits with more detectors than a table of all patterns can have: the kernel searches for the lightest edges of each case |
| `ProgramCurve` | the rate of any event of a program is a `Curve` in `p`, for every program without a rate of its own at a place |
| `LightestForAll` | which sets of edges a decoder can take for every `p ≤ p₀`, if its weights are `ln((1 − P)/P)` at this `p`: a check with whole numbers at `p₀` |
| `CurveFew` | from both of them two ends for all `p ≤ p₀`, with `p²` and `p³`, from the cases with two errors |
| `SpectrumDigits`, `SpectrumCurve` | the same sum with `p = −L·2^b`: its digits are the first numbers of the curve, for every `p`, with the smallest example |
| `CurveShare`, `KeptCurve` | the assertion for every `p ≤ p₀`, with both ends as in `Curve`, its lines, the theorem, and each single `p` from it, with the smallest example |
| `ForNear` | an assertion that names no decoder: it is about every one that stays close to a lightest set of edges, for the weights at each `p`. **To be read** up to `HoldsForNear` |
| `EdgesForAll` | the weights `ln((1 − P)/P)` from two whole numbers for each edge, and why a set that is lighter at `p₀` and has no more edges stays lighter for `p ≤ p₀` |
| `RangedLines` | one theorem for every `p ≤ p₀` from the cases with two errors at most, with its derivation, for circuits with many detectors |
| `Bridge`, `BridgeSame` | the probability of an event in a program with noise is the one in a circuit of LerProof, for every `p`; two circuits with other names and another order have the same law |
| `BridgeLaps`, `BridgeMemory` | the same for a program with any number of rounds: its table, its noise, and its law, which is that of the rotated memory of LerProof if three parts match |
| `BridgeSteps`, `BridgeStored`, `BridgeAsked`, `BridgeCalls` | an assertion about a memory for every number of rounds: its operations, the bits that the decoder gets, and that the circuit is that of the memory. The kernel looks at three parts |
| `BridgeQuiet`, `BridgeRate` | without errors nothing is flipped, for every number of rounds; and so a bound for the circuit of LerProof is one for the program with its noise |
| `BridgeCurve` | **the final theorem**: both ends for every number of rounds and every `p`, for every decoder with a lightest set of edges. Its header says what is left to do for one distance |
| `BridgeFound`, `BridgeOrder` | the kernel finds the numbers of the three parts itself, and a program may number its checks in another order than the graph |
| `BridgeEvery`, `BridgeSaid` | **one theorem for a distance**: the program, the noise, the decoders and the ends as formulas of `n` and `p`, and the text that people read |
| `BridgeQuick` | the same checks with less work, and in pieces, for larger distances |
| `BridgeTime` | the operations of a part are the same if they are the same in each time step |
| `BridgePacked` | the errors of a part are compared with one large number for all qubits |
| `BridgeCounts`, `BridgeNearCounts` | the counts for both ends come from files without mathlib |
| `LightestSure` | the second lower end of LerProof, for every decoder that answers with a lightest set of edges |
| `BridgeFlips`, `BridgeEdges` | **the edges of the graph are what single errors flip**, in the circuit of LerProof for every odd distance, and in the program, for every number of rounds |
| `NearWeights`, `NearCount`, `NearInside`, `NearCurve` | the counts of LerProof if the weights of the edges are only known to be between two tables: then each chain of errors from side to side may weigh a little more |
| `BridgeNear` | **one theorem for a distance and for many decoders**: as `BridgeEvery`, for all weights between two tables, also those that a program calculates from `p` and rounds |
| `CurveRate` | the same for the rate of an event in the kept shots: two sums give the numbers of both, and one last term is enough. Without a decoder |
| `CurveUnits` | the same if some errors flip only the event: the numbers for `d` alone are changed, so that `P₀` is the same for both |
| `SpectrumWide` | the numbers of a curve, if a half of the table has more than 2²⁴ bits |
| `SpectrumEvents` | the first numbers of an event about the last few bits, if the others are 0: the same sum with another table at the start, with the smallest example |
| `KeptRange` | the rate in the kept shots with a decoder for the rest, for every `p ≤ p₀`: what every decoder answers for the few bits that are left, for any `p′`, and then two sums. **To be read** from `Experiment.HoldsForKeptRange` on |
| `FewTimes` | the numbers of an event for one and two errors, from a table of all errors that is sorted by what the kept shots exclude |
| `FewAnswers` | what every set of edges close to a lightest one says about `L`, for a few hundred patterns: some edges give the answer, and no set with the other one is about as light |
| `KeptFew` | the rate in the kept shots if many bits are left for the decoder: one and two errors exactly, three or more only as shots that are kept |
| `RangeKinds` | both ends for every p if the places have several rates, such as 5·p and p/10: the probability of no error, times a sum whose first numbers follow from the counts |
| `RateCurve`, `CurveSums`, `CurveLines` | the rate of an event as `N₂·(p/S)²·(1 − p)ⁿ⁻² + …`: the kernel counts the numbers once for all `p`, from sums of signs |
| `CurveRounds` | the same for rounds with the same noise: one matrix for a round, so that the work grows with the number of rounds. Its header says how to use it, and `CurveRoundsExample` is the smallest example |
| `CurveCalls` | lines about all `p` for a program that decides how many rounds it needs, and each single `p` from them |
| `CurveCrossing` | a pseudothreshold: the rate is at most `c·p` up to one `p`, and at least `c·p` from another one |
| `QuickTable` | the errors of a circuit and its table are compared in one walk back through the circuit |
| `RoundMeans`, `RepeatRounds`, `RepeatRules` | the mean number of rounds if a rule about equal results ends them: for each word of comparisons the counter is between two sums, and runs of equal results with a comparison between them are independent, so the number of rounds makes no table larger |
| `AfterCalls`, `RepeatAny` | a few calls after any others: errors before them change the checks only by a sign, and the kernel looks at all signs at once. So `k + 1` calls are enough for a run of `k` equal results and any number of rounds |
| `RepeatLarge` | an upper end for a run and all large `p` up to 1, from the same places with less noise |
| `RepeatCalls`, `RepeatLines` | the assertion about this mean, its lines and the theorem, for every `p ≤ p₀` and for each single `p`. **To be read** in `RepeatCalls` |
| `WeighsShort` | the weights of the edges from the first binary digits of each probability, for large circuits and rates with many digits |
| `WeighsOnce` | the edges and their weights for a very large circuit: one table less, and each logarithm once |
| `RangedOnce` | the two numbers of each edge for all `p ≤ p₀`, for a large circuit: each error is looked at only for its own edges |
| `SameTable` | the errors of a circuit with gates are the rows of a table, in one walk back through the circuit |
| `RepeatInLine` | the round of a long repetition is a call, one check after the other |
| `AnyEvent`, `AnyEventTables` | how likely any event about some outputs is while all others are 0, for every p: the sum of `SpectrumDigits` begins with a table of the event |
| `AdaptiveRate`, `AdaptiveTables` | the rate of a program that decides what it measures next and returns its own correction, for every p: each way through it is one condition about its results. **To be read** in `AdaptiveRate` |
| `Audit` | the axioms of the theorems |
-/
