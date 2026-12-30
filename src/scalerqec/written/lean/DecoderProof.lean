-- graphs, corrections and the contract of minimum-weight decoding
import DecoderProof.Graph
import DecoderProof.Lightest
import DecoderProof.Cuts
import DecoderProof.Hills
-- the processor, DecoderIR, its logic and its compiler
import DecoderProof.Machine
import DecoderProof.IR
import DecoderProof.Compile
import DecoderProof.Safe
import DecoderProof.Partial
import DecoderProof.Paced
import DecoderProof.Emulate
-- matching, correlated matching, and the search for hypergraphs
import DecoderProof.Checker
import DecoderProof.CheckerSound
import DecoderProof.Certified
import DecoderProof.Correlated
import DecoderProof.SearchChecker
import DecoderProof.Searched
-- programs with tables, and BP+OSD
import DecoderProof.Quick
import DecoderProof.Tabled
import DecoderProof.Triples
import DecoderProof.BpOsd
-- what a decoder promises
import DecoderProof.Promises
import DecoderProof.Written
import DecoderProof.Settled
import DecoderProof.Corrected
-- decoders from a text: names, formulas, ghosts and the logic for them
import DecoderProof.Text
import DecoderProof.Notation
import DecoderProof.Named
import DecoderProof.Formula
import DecoderProof.GraphSums
import DecoderProof.Derived
import DecoderProof.Placed
import DecoderProof.PlacedExample
import DecoderProof.Simulated
import DecoderProof.Laid
import DecoderProof.Promised
import DecoderProof.Sized
import DecoderProof.Meant
-- errors below half of the distance: lightest corrections, programs that have an answer, and union-find
import DecoderProof.Below
import DecoderProof.Sure
import DecoderProof.Loops
import DecoderProof.Clusters
import DecoderProof.Forest
import DecoderProof.Grown
import DecoderProof.Netted
import DecoderProof.UnionFindText
import DecoderProof.UnionFindLoops
import DecoderProof.UnionFindGrow
import DecoderProof.UnionFindPeel
import DecoderProof.UnionFind
-- derivations that speak of every set of edges: what each answer is, and that there is one.  A table for all syndromes
import DecoderProof.Answered
import DecoderProof.Certain
import DecoderProof.AllSets
import DecoderProof.TableText
import DecoderProof.Table
-- how likely each answer is, and the most likely one from a table
import DecoderProof.Chances
import DecoderProof.LikeliestText
import DecoderProof.Likeliest
-- elimination in the order of the weights: the heaviest edge of the correction is as light as possible
import DecoderProof.Lowest
import DecoderProof.BitRows
import DecoderProof.Eliminate
import DecoderProof.EliminationText
import DecoderProof.Elimination
-- one turn of belief propagation, which gives another order
import DecoderProof.OneTurnText
import DecoderProof.OneTurn
-- elimination to the last edge and a sweep after it: no more errors than those that happened, if these come first in the order
import DecoderProof.OneOutside
import DecoderProof.NoMore
import DecoderProof.Sweep
import DecoderProof.OneTurnSweepText
import DecoderProof.OneTurnSweep
-- the fewest edges, by a search with a stack, for every number of edges
import DecoderProof.Fewer
import DecoderProof.First
import DecoderProof.Order
import DecoderProof.Levels
import DecoderProof.Steps
import DecoderProof.FewestText
import DecoderProof.Fewest
-- the tables of a large graph, with the lists of its edges in the file
import DecoderProof.TablesQuick
-- minimum-weight matching as one program: matchings without trees, sums of paths, the loops, and what the compiled program gives
import DecoderProof.Rows
import DecoderProof.RowsWeigh
import DecoderProof.RowsRise
import DecoderProof.RowsStages
import DecoderProof.Ways
import DecoderProof.Pairing
import DecoderProof.Loosely
import DecoderProof.Names
import DecoderProof.BlossomText
import DecoderProof.BlossomLoops
import DecoderProof.BlossomSearch
import DecoderProof.BlossomStages
import DecoderProof.BlossomPaths
import DecoderProof.BlossomAnswer
import DecoderProof.BlossomSays
import DecoderProof.BlossomTurns
import DecoderProof.BlossomDerived
import DecoderProof.Blossom
import DecoderProof.Uniform
-- the decoder for color codes: six matchings, each with the text and the proof of the one above under other names; its derivation, and all answers for a syndrome
import DecoderProof.Renamed
import DecoderProof.ColorText
import DecoderProof.ColorPaths
import DecoderProof.ColorLoops
import DecoderProof.ColorWalks
import DecoderProof.ColorSums
import DecoderProof.ColorRight
import DecoderProof.Color
import DecoderProof.ColorSays
import DecoderProof.ColorDerived
import DecoderProof.Cover
import DecoderProof.ColorAnswers
import DecoderProof.ColorLayers
-- the same promise, said with the errors in the place of the nodes
import DecoderProof.ByColor
import DecoderProof.ColorSteps
-- the text of a decoder that has its tables in the memory
import DecoderProof.Memory
-- Lean runs the machine code, for tests of other processors
import DecoderProof.ImageFast
import DecoderProof.Load
import DecoderProof.LoadQuick
import DecoderProof.Replay
