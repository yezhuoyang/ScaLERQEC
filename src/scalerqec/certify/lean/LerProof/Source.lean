import LerProof.ProductFrames
/-!
# The circuit in the file, with all gates and signs

`Circuit` has only H, S, CX, CZ, R and M. Here is the circuit that people write, in the language of `ScalerCore/Circuit.lean`: Stim's gates with their
matrices, measurements of products with a sign, resets in any basis. `Source.probability` is the probability of an event about the results by Born's rule,
and people have to read the definitions up to it. `Source.quantum` is the same for an event about detectors and observables, compared with another run.

`Source.reduce` is the circuit that `readStim` makes of it. `Source.born` (in `SourceBorn.lean`) proves that both have the same probabilities.

Covered are the 46 unitary gates of `ScalerCore.Clifford.table` (`reduced_names`), SPP, SPP_DAG, all measurements and resets of X, Y, Z and of products on
different qubits, MPAD, and Pauli noise. Not covered are gates that a result controls, heralded noise, and noise that depends on earlier noise
(ELSE_CORRELATED_ERROR). There is no way to write them here.
-/
namespace LerProof

open ScalerCore.Clifford (Gate Factor Product after mean zeros)
open Born (Step meanOf)

/-- An instruction with one target, one pair or one product. `wrong / den` is the probability that the result is recorded wrongly. -/
inductive Line
  | gate1 (g : Gate) (q : Nat)
  | gate2 (g : Gate) (a b : Nat)
  | spp (dag : Bool) (P : Product)
  | reset (a : Factor)
  | measure (neg : Bool) (P : Product) (wrong : Nat)
  | measureReset (neg : Bool) (a : Factor) (wrong : Nat)
  | pad (v : Bool) (wrong : Nat)
  /-- At most one of the faults occurs. -/
  | noise (faults : List Fault)

/-- What the instruction does without noise. -/
def Line.steps : Line → List Step
  | .gate1 g q => [.gate1 g q]
  | .gate2 g a b => [.gate2 g a b]
  | .spp dag P => [.spp dag P]
  | .reset a => [.reset a]
  | .measure neg P _ => [.measure neg P]
  | .measureReset neg a _ => [.measure neg [a], .reset a]
  | .pad v _ => [.pad v]
  | .noise _ => []

/-- Result number `r` is recorded wrongly. -/
def wrongly (r p : Nat) : List Fault := if p = 0 then [] else [⟨p, [], [], [r]⟩]

/-- The faults behind it, of which at most one occurs. There are `r` results before. -/
def Line.faults (r : Nat) : Line → List Fault
  | .measure _ _ p | .measureReset _ _ p | .pad _ p => wrongly r p
  | .noise l => l
  | _ => []

/-- A circuit with noise. The results are numbered from 0. -/
structure Source where
  den : Nat
  lines : List Line
  detectors : List (List Nat)
  observables : List (List Nat)

/-- The probability that `A` is true for the recorded results. `done` is the circuit so far, with the errors that have happened, and
`m` tells which results are recorded wrongly. The `n` qubits begin in the state `|0…0⟩`. -/
def lineProbability (n den : Nat) (A : (Nat → Bool) → Bool) : List Line → List Step → (Nat → Bool) → Rat
  | [], done, m => mean n done (zeros n) fun s _ => if A fun i => s i ^^ m i then 1 else 0
  | l :: lines, done, m =>
    meanOf den (lineProbability n den A lines (done ++ l.steps) m)
      (fun a => lineProbability n den A lines (done ++ l.steps ++ a.steps) (invert m a.m)) (l.faults (after done).recs) 1

/-- The probability that `A` is true for the recorded results, by Born's rule. -/
def Source.probability (S : Source) (n : Nat) (A : (Nat → Bool) → Bool) : Rat := lineProbability n S.den A S.lines [] fun _ => false

/-- The probability of the event `E d x`, where `d` are the detectors and `x` the observables. Both are the parities of the results,
compared with those of the run `o`, which is one without noise. -/
def Source.quantum (S : Source) (n : Nat) (o : Nat → Bool) (E : Nat → Nat → Bool) : Rat :=
  S.probability n fun s => E (parities (fun i => s i ^^ o i) S.detectors) (parities (fun i => s i ^^ o i) S.observables)

/-- The circuit without noise. -/
def Source.steps (S : Source) : List Step := S.lines.flatMap Line.steps

/-- The results `o` are possible without noise. -/
def Source.Possible (S : Source) (n : Nat) (o : Nat → Bool) : Prop :=
  ∃ b ∈ ScalerCore.Clifford.branches 0 S.steps {} ⟨fun _ => false, fun _ => false, zeros n⟩,
    b.recs = o ∧ ScalerCore.Clifford.norm n b.state ≠ 0

/-! ## The reduction -/

/-- Noise, if there is any. -/
def noiseOf : List Fault → List Op
  | [] => []
  | a :: l => [.noise (a :: l)]

/-- `act` on the `Z` of the last qubit of a product. The part before its noise, and the part behind it. -/
def toLast (P : Product) (act : Nat → Op) : List Op := match P.getLast? with
  | none => []
  | some last => Born.enter P.dropLast last ++ [act last.qubit]

def fromLast (P : Product) : List Op := match P.getLast? with
  | none => []
  | some last => Born.leave P.dropLast last

/-- The operations before the noise of the instruction. -/
def Line.before (r : Nat) : Line → List Op
  | .gate1 g q => (Born.reduce1 g.name q).getD []
  | .gate2 g a b => (Born.reduce2 g.name a b).getD []
  | .spp _ P => toLast P .S ++ fromLast P
  | .reset a => .R a.qubit :: Born.turn a
  | .measure _ P _ => toLast P fun q => .M q r
  | .measureReset _ a _ => Born.turn a ++ [.M a.qubit r]
  | .pad _ _ | .noise _ => []

/-- The operations behind it. -/
def Line.behind : Line → List Op
  | .measure _ P _ => fromLast P
  | .measureReset _ a _ => .R a.qubit :: Born.turn a
  | _ => []

def Line.reduce (r : Nat) (l : Line) : List Op := l.before r ++ noiseOf (l.faults r) ++ l.behind

/-- The number of results after the instruction, if there were `r` before it. -/
def Line.results (r : Nat) : Line → Nat
  | .measure _ _ _ | .measureReset _ _ _ | .pad _ _ => r + 1
  | _ => r

def reduceAll : List Line → Nat → List Op
  | [], _ => []
  | l :: lines, r => l.reduce r ++ reduceAll lines (l.results r)

/-- What `readStim` makes of the circuit. -/
def Source.reduce (S : Source) : Circuit := ⟨S.den, reduceAll S.lines 0, S.detectors, S.observables⟩

/-- The instruction is one on the first `n` qubits: the gate is in the table, and a product has X, Y and Z on different qubits. -/
def Line.Fits (n : Nat) (l : Line) : Prop := (∀ s ∈ l.steps, s.physical n) ∧ match l with
  | .spp _ P | .measure _ P _ => P ≠ [] ∧ Born.Proper P
  | .measureReset _ a _ => a.x = true ∨ a.z = true
  | .noise faults => ∀ a ∈ faults, (∀ q ∈ a.x, q < n) ∧ ∀ q ∈ a.z, q < n
  | _ => True

end LerProof
