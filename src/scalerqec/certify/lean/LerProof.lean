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
-- tables of numbers
import LerProof.Vec
import LerProof.Table
import LerProof.Exact
-- noisy circuits as programs, and their proof obligations
import LerProof.Program
import LerProof.Couple
import LerProof.Symptoms
import LerProof.Rules
import LerProof.SoundSymptoms
import LerProof.LoadSymptoms
-- cycles and forests in the graph
import LerProof.Sums
-- walks through the graph, and the table of their shares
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
-- marks outside of the strip: larger shares for the decoders that read every detector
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
-- the statement as text
import LerProof.Show
import LerProof.Task
-- which fault of each operation happens
import LerProof.Window
import LerProof.WindowCircuit
import LerProof.WindowGeneral
-- the judgement in which every bound ends
import LerProof.Derives
import LerProof.DerivesCircuit
import LerProof.Strip
import LerProof.Shift
import LerProof.Mixture
import LerProof.Bulk
import LerProof.LoadTerms
import LerProof.Stored
import LerProof.StripTables
import LerProof.WayTables
import LerProof.LoadWays
-- shares of twins, tables of chains, and the two ends
import LerProof.Twins
import LerProof.Chains
import LerProof.Ends
import LerProof.OneEvent
import LerProof.ShowDerivation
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
-- the last step of a derivation: the event about the results
import LerProof.Values
import LerProof.DerivesQuantum
import LerProof.ShowBorn
import LerProof.ShowUnit
-- every distance: one bound for a graph, and for the circuits of the surface code
import LerProof.EveryDistance
import LerProof.EveryErrors
import LerProof.EveryMatching
import LerProof.EveryTwins
import LerProof.EveryLower
import LerProof.EveryPieces
import LerProof.EveryGap
import LerProof.EverySteps
import LerProof.EveryMemory
import LerProof.EveryPass
import LerProof.EveryFlips
import LerProof.EveryResults
import LerProof.EveryLayers
import LerProof.EveryLoads
import LerProof.EveryWeights
import LerProof.EveryCircuit
import LerProof.EveryShakes
import LerProof.EveryDecoder
import LerProof.EveryStrip
import LerProof.EveryCount
import LerProof.EveryNumbers
import LerProof.EveryNoise
import LerProof.EveryStraight
import LerProof.EveryWays
import LerProof.EveryWindow
import LerProof.EveryLeast
import LerProof.EveryCut
import LerProof.EveryCalm
import LerProof.EveryBridge
import LerProof.EveryMeets
import LerProof.EveryRounds
import LerProof.EverySure
import LerProof.EverySquare
import LerProof.EveryTally
import LerProof.EveryCertain
import LerProof.EveryHarris
import LerProof.EveryApart
import LerProof.EveryEdges
import LerProof.EveryArcs
import LerProof.EveryTours
import LerProof.EveryOnce
import LerProof.EveryRaise
import LerProof.EveryUnion
import LerProof.EveryDigits
import LerProof.EveryRows
import LerProof.EveryMask
import LerProof.EveryTurn
import LerProof.EveryRing
import LerProof.EveryPlane
import LerProof.EveryClosed
import LerProof.EveryTable
import LerProof.EveryRun
import LerProof.EveryGoals
import LerProof.EveryLand
import LerProof.EveryShore
import LerProof.EveryWord
import LerProof.EveryHarm
import LerProof.EveryScore
import LerProof.EveryStock
import LerProof.EveryTiers
import LerProof.EveryTree
import LerProof.EveryWords
import LerProof.EveryLegs
import LerProof.EveryTrace
import LerProof.EveryStops
import LerProof.EveryTube
import LerProof.EveryNearby
import LerProof.EveryChains
import LerProof.EverySpoiled
import LerProof.EveryAnswer
import LerProof.EveryAlone
import LerProof.EveryFees
import LerProof.EveryOthers
-- the rate itself, for few detectors: a sum over all their patterns
import LerProof.Syndromes
import LerProof.SyndromesLaw
import LerProof.SyndromesTables
import LerProof.SyndromesLeast
import LerProof.SyndromesShort
import LerProof.SyndromesEnds
import LerProof.SyndromesBlossom
import LerProof.SyndromesNear
import LerProof.SyndromesHalves
import LerProof.SyndromesGroups
import LerProof.SyndromesKept
import LerProof.ShowSyndromes
import LerProof.LoadSyndromes
import LerProof.LoadGroups
-- the same for a table of the answers that a promise leaves open, and for two layers of detectors: the decoder for color codes
import LerProof.Rated
import LerProof.TwoLayers
import LerProof.ColorRate
-- an end for a circuit is an end for each table of the same errors
import LerProof.SameLaw
import LerProof.SameQuick
-- tables of sets: the places of the bits, and not the sets as numbers
import LerProof.MaskOf
-- shots that are kept only if no detector fires
import LerProof.Kept
-- how likely it is that several conditions on the results hold
import LerProof.Factors
-- the same for larger circuits, some detectors at a time
import LerProof.FixedWindows
import LerProof.SourceWindows
import LerProof.ValuesWindows
import LerProof.NamesWindows
import LerProof.LoadWindows
-- one curve for each distance of a memory: every `p` and every number of rounds in one theorem
import LerProof.EveryCurve
-- the same without the ways that leave the memory at its first or last round
import LerProof.EveryInside
import LerProof.EveryCube
import LerProof.EveryShort
-- the same for every decoder that answers with a lightest set of edges, with both ends
import LerProof.EveryLightest
-- the same for every distance, with its constants for each strength of the noise
import LerProof.EveryStrength
import LerProof.EveryModel
import LerProof.EveryModelLeast
import LerProof.ShowNumbers
-- a lower end for every decoder, from regions of detectors
import LerProof.Regions
