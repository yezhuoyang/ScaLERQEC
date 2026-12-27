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
-- decoders from a text: names, formulas, ghosts and the logic for them
import DecoderProof.Text
import DecoderProof.Notation
import DecoderProof.Named
import DecoderProof.Formula
import DecoderProof.GraphSums
import DecoderProof.Derived
import DecoderProof.Placed
import DecoderProof.Simulated
import DecoderProof.Laid
import DecoderProof.Promised
import DecoderProof.Meant
-- the text of a decoder that has its tables in the memory
import DecoderProof.Memory
-- Lean runs the machine code, for tests of other processors
import DecoderProof.ImageFast
import DecoderProof.Load
import DecoderProof.LoadQuick
import DecoderProof.Replay
