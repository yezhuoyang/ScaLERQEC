-- what the theorems say, and the logic
import LerProof.Spec
import LerProof.Prob
import LerProof.Logic
import LerProof.Explore
import LerProof.Model
import LerProof.Obligations
-- matching graphs and the chain argument
import LerProof.Graph
import LerProof.Chain
import LerProof.Price
import LerProof.Dist
import LerProof.Project
import LerProof.OneBasis
import LerProof.Answers
-- the program that checks each answer of `matching`
import DecoderProof.Certified
-- certificates for detector error models
import LerProof.Lanes
import LerProof.Check
import LerProof.Eval
import LerProof.SoundDist
import LerProof.SoundRuns
import LerProof.SoundPot
import LerProof.SoundPrices
import LerProof.SoundStatement
import LerProof.Sound
import LerProof.Load
-- certificates for circuits
import LerProof.Circuit
import LerProof.Stim
import LerProof.Channel
import LerProof.Extract
import LerProof.SoundSweep
import LerProof.SoundExtract
-- how many faults a failure needs
import LerProof.Order
import LerProof.CheckOrder
import LerProof.SoundOrder
import LerProof.Faults
import LerProof.LoadCircuit
-- local tables: each node sees only its neighbourhood, so large codes fit
import LerProof.Local
import LerProof.LocalPrice
import LerProof.LocalOrder
import LerProof.LocalCheck
import LerProof.LocalDist
import LerProof.LocalFit
import LerProof.LocalRuns
import LerProof.LocalPot
import LerProof.LocalSound
import LerProof.LocalCount
-- a faster backward pass through the circuit
import LerProof.Bare
import LerProof.Fast
import LerProof.Backward
import LerProof.Track
import LerProof.SoundSets
import LerProof.SoundPass
import LerProof.SoundView
import LerProof.SoundJoins
import LerProof.SoundBackward
import LerProof.LocalCircuit
import LerProof.LoadBackward
import LerProof.LoadLocal
-- a sharper bound: only the chain with the fewest faults counts
import LerProof.Shortest
import LerProof.Fewest
import LerProof.FewestSearch
import LerProof.FewestPrice
import LerProof.FewestCheck
import LerProof.FewestDist
import LerProof.FewestWays
import LerProof.FewestFit
import LerProof.FewestRules
import LerProof.FewestRuns
import LerProof.FewestPot
import LerProof.FewestCosts
import LerProof.FewestCount
import LerProof.FewestCircuit
import LerProof.LoadFewest
-- the same certificate for a circuit with weaker noise
import LerProof.Weaker
import LerProof.LoadWeaker
-- exact results for small circuits
import LerProof.Vec
import LerProof.Table
import LerProof.Exact
import LerProof.Trial
import LerProof.Marks
import LerProof.Weigh
import LerProof.Word
import LerProof.Joint
import LerProof.SoundJoint
import LerProof.Results
import LerProof.Several
import LerProof.LoadWord
import LerProof.LoadExact
-- the intervals of specifications
import LerProof.Interval
import LerProof.Allowed
import LerProof.Approx
import LerProof.Locally
import LerProof.FewFaults
import LerProof.LoadInterval
-- noisy circuits as programs, and their proof obligations
import LerProof.Program
import LerProof.Couple
import LerProof.Symptoms
import LerProof.Rules
import LerProof.SoundSymptoms
import LerProof.LoadSymptoms
-- counting logical operators: a bound for quantum LDPC codes
import LerProof.Cycles
import LerProof.Union
import LerProof.Forest
import LerProof.ForestState
import LerProof.SoundCycles
import LerProof.SoundState
import LerProof.SoundForest
import LerProof.Symmetry
import LerProof.Sums
import LerProof.ForestTables
import LerProof.SoundDigits
import LerProof.SoundTables
import LerProof.SoundCluster
import LerProof.Closings
import LerProof.SoundClosings
import LerProof.LoadCluster
-- classes of half logical operators: bounds from below and from above for independent symptoms
import LerProof.Product
import LerProof.Pairs
import LerProof.Reading
import LerProof.Splits
import LerProof.Cost
import LerProof.Meter
import LerProof.Grid
import LerProof.Levels
import LerProof.Fares
import LerProof.Walks
import LerProof.Once
import LerProof.Masses
import LerProof.Ledger
import LerProof.Tolls
import LerProof.Bounds
import LerProof.Sheet
import LerProof.Packed
import LerProof.Ruler
import LerProof.Doors
import LerProof.Charges
import LerProof.Rows
import LerProof.Reach
import LerProof.Blocks
import LerProof.Forms
import LerProof.Account
import LerProof.Balance
import LerProof.Sides
import LerProof.Merge
import LerProof.Scatter
import LerProof.AsFlips
import LerProof.AnyDecoder
-- marks outside of the strip: a larger lower end for every decoder
import LerProof.ToldMass
import LerProof.Told
import LerProof.ToldMerge
import LerProof.ToldSides
import LerProof.ToldRoute
import LerProof.ToldShares
import LerProof.ToldWeights
import LerProof.ToldSplit
import LerProof.ToldCircuit
import LerProof.SoundLaw
import LerProof.Halves
import LerProof.HalvesAbove
import LerProof.MajorityExists
import LerProof.Ties
import LerProof.SoundHalves
import LerProof.SoundFloor
import LerProof.SoundAbove
import LerProof.SoundTies
import LerProof.LoadHalves
-- what a sample proves
import LerProof.Sampled
import LerProof.LoadSampled
import LerProof.Strata
import LerProof.LoadStrata
-- faults that flip nothing do not count
import LerProof.Hidden
import LerProof.LoadHidden
-- limits from both sides, from draws of failures
import LerProof.Binomial
import LerProof.Drawn
import LerProof.DrawnCircuit
import LerProof.LoadDrawn
-- limits from both sides from draws of the list behind a union bound
import LerProof.DrawnRule
import LerProof.Acting
import LerProof.DrawnCluster
-- specifications that know the noise: weights that follow the prices
import LerProof.Follows
-- union bounds with the own prices of the symptoms, and for weights that follow the noise
import LerProof.Indep
import LerProof.Cover
import LerProof.Listed
import LerProof.LoadPriced
-- one decoder: its rate is the bound times the probability that a draw is accepted and the decoder is wrong
import LerProof.DrawnDecoder
import LerProof.DrawnListed
import LerProof.LoadDrawnCluster
-- the statement as text
import LerProof.Show
import LerProof.ShowOperations
import LerProof.Task
-- bounds from below for every decoder
import LerProof.Window
import LerProof.WindowCircuit
import LerProof.WindowGeneral
import LerProof.WindowLines
import LerProof.WindowTrellis
import LerProof.WindowClass
import LerProof.WindowPaths
import LerProof.WindowShare
import LerProof.WindowMoments
import LerProof.SoundWindow
import LerProof.SoundLines
import LerProof.SoundTrellis
import LerProof.SoundSlabs
import LerProof.SoundClass
import LerProof.SoundTotals
import LerProof.SoundPaths
import LerProof.Strip
import LerProof.Shift
import LerProof.Mixture
import LerProof.LoadWindow
import LerProof.Bulk
import LerProof.LoadTerms
-- the probabilities are those of quantum mechanics
import LerProof.Born
import LerProof.Fixed
import LerProof.LoadQuantum
import LerProof.GateFrames
import LerProof.ProductFrames
import LerProof.Source
import LerProof.SourceFrames
import LerProof.SourceBorn
import LerProof.SourceCheck
import LerProof.SourceRead
