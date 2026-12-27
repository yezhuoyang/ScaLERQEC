import LogicalQ.Noise
/-!
# A circuit with noise, as Stim reads it

This page says what lines such as `DEPOLARIZE1(p/10) 0 1` and `M(p) 0` do, and what it means that a circuit has the noise of a model:
`Model.IsNoiseOf`.  It has to be read.  What follows from it is in `NoiseFits.lean`.

Two circuits have the same noise if the errors between their operations have the same law, all of them together.  Errors with no operation between
them multiply, and their sign does not matter, so they are bits that add up.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb

/-! ## Errors and where they are -/

/-- A place for errors: before the line `line` of the circuit without noise, or `inside` of this line, between the measurement and the reset of `MR`.
After the last line is before the next one. -/
structure Gap where
  line : ℕ
  inside : Bool := false
deriving DecidableEq

inductive Bit
  /-- an X or a Y at this place, on qubit `q` -/
  | x (gap : Gap) (q : ℕ)
  /-- a Z or a Y -/
  | z (gap : Gap) (q : ℕ)
  /-- the result of a measurement is wrong: the group `group` of the line `line` -/
  | result (line group : ℕ)
  /-- the report of an operation whose first qubit is `q`, for what happens at this place -/
  | report (gap : Gap) (q : ℕ)
deriving DecidableEq

/-- All errors of a circuit, and the reports. -/
abbrev Errors := Bit → ZMod 2

def Letter.errors (gap : Gap) (q : ℕ) : Letter → Errors
  | I => 0
  | X => Pi.single (.x gap q) 1
  | Z => Pi.single (.z gap q) 1
  | Y => Pi.single (.x gap q) 1 + Pi.single (.z gap q) 1

/-- A place of the model, and where it is in the circuit. -/
structure Placed where
  site : Site
  before : Gap
  after : Gap
  result : Bit

/-- What a part of an event does.  (`rotate` and `leak` are no errors of this kind.  No rule of a text has them.) -/
def Placed.act (s : Placed) : Act → Errors
  | .error .before p q => p.errors s.before q
  | .error _ p q => p.errors s.after q
  | .wrong => Pi.single s.result 1
  | .report .before => Pi.single (.report s.before (s.site.qubits.headD 0)) 1
  | .report _ => Pi.single (.report s.after (s.site.qubits.headD 0)) 1
  | _ => 0
def Placed.errors (s : Placed) (e : Event) : Errors := (e.map s.act).sum

/-- The places of the line `i`.  Noise after an operation is before the next line.  So is noise at a mark. -/
def Line.placed (i : ℕ) : Line → List Placed
  | .op g groups false => groups.zipIdx.flatMap fun x => g.halves.map fun h =>
      ⟨⟨[.op g h], x.1⟩, ⟨i, h = .reset⟩, if h = .measure then ⟨i, true⟩ else ⟨i + 1, false⟩, .result i x.2⟩
  | .mark name groups => groups.map fun qs => ⟨⟨[.mark name], qs⟩, ⟨i + 1, false⟩, ⟨i + 1, false⟩, .result i 0⟩
  | _ => []

/-- All places of a circuit: those of `sites`, in the same order.  The noise of qubits that rest is before the `TICK` that ends their time step. -/
def placed (resting : List ℕ) (circuit : List Line) (step : List Line := []) (i : ℕ := 0) : List Placed := match circuit with
  | [] => []
  | .tick :: c => (rest resting step).map (⟨·, ⟨i, false⟩, ⟨i, false⟩, .result i 0⟩) ++ placed resting c [] (i + 1)
  | l :: c => l.placed i ++ placed resting c (step ++ [l]) (i + 1)

def Placed.sites (S : List Placed) : List Site := S.map (·.site)

/-- All errors, if this happens at the places. -/
def Placed.all (S : List Placed) (f : Fin (sites S).length → Event) : Errors :=
  ∑ i : Fin (sites S).length, (S[i.1]'(by simpa [sites] using i.2)).errors (f i)

/-! ## The lines of Stim -/

/-- The instructions with noise.  `E(p) X0 Z1` is `E [X, Z] p` for the qubits `[0, 1]`. -/
inductive Instruction
  | X_ERROR (p : Rate)
  | Y_ERROR (p : Rate)
  | Z_ERROR (p : Rate)
  | DEPOLARIZE1 (p : Rate)
  | DEPOLARIZE2 (p : Rate)
  | PAULI_CHANNEL_1 (ps : List Rate)
  | PAULI_CHANNEL_2 (ps : List Rate)
  | E (word : List Letter) (p : Rate)
deriving DecidableEq

/-- The operators that can happen to a group of qubits, each with its probability.  At most one of them happens. -/
def Instruction.outcomes : Instruction → List (List Letter × Rate)
  | X_ERROR p => [([.X], p)]
  | Y_ERROR p => [([.Y], p)]
  | Z_ERROR p => [([.Z], p)]
  | DEPOLARIZE1 p => [.X, .Y, .Z].map fun a => ([a], .div p (.num 3 0))
  | DEPOLARIZE2 p => (errors 2).map (·, .div p (.num 15 0))
  | PAULI_CHANNEL_1 ps => (errors 1).zip ps
  | PAULI_CHANNEL_2 ps => (errors 2).zip ps
  | E word p => [(word, p)]

/-- Stim refuses larger probabilities. -/
def Instruction.most : Instruction → ℕ × ℕ
  | DEPOLARIZE1 _ => (3, 4)
  | DEPOLARIZE2 _ => (15, 16)
  | _ => (1, 1)

/-- One source of errors.  All of them are independent. -/
inductive Source
  | fault (gap : Gap) (qubits : List ℕ) (most : ℕ × ℕ) (outcomes : List (List Letter × Rate))
  | wrong (line group : ℕ) (p : Rate)
  /-- one of all pairs of an operator and a right or wrong result, all equally likely -/
  | pair (gap : Gap) (qubits : List ℕ) (line group : ℕ) (p : Rate)
  /-- with the probability `p`, one of all operators, all equally likely, and a report; or one of the outcomes, without a report -/
  | erased (gap : Gap) (qubits : List ℕ) (p : Rate) (outcomes : List (List Letter × Rate))
deriving DecidableEq

/-- `XZ` at the qubits 3 and 4: an X on 3 and a Z on 4. -/
def wordErrors (gap : Gap) (word : List Letter) (qs : List ℕ) : Errors := ((word.zip qs).map fun x => x.1.errors gap x.2).sum

/-- The errors that come from it. -/
noncomputable def Source.law (V : Values) : Source → PMF Errors
  | fault gap qs most outcomes => (Choice.law ⟨outcomes.map fun x => (put .there x.1 qs, x.2.at V), most.1 / most.2⟩).map
      (Placed.errors ⟨⟨[], qs⟩, gap, gap, .result 0 0⟩)
  | wrong line group p => (Choice.law ⟨[([.wrong], p.at V)], 1⟩).map (Placed.errors ⟨⟨[], []⟩, ⟨0, false⟩, ⟨0, false⟩, .result line group⟩)
  | pair gap qs line group p => (Choice.law ⟨((letters qs.length).map (put .there · qs, p.at V / (2 * 4 ^ qs.length)))
      ++ (letters qs.length).map (.wrong :: put .there · qs, p.at V / (2 * 4 ^ qs.length)), 1⟩).map
      (Placed.errors ⟨⟨[], qs⟩, gap, gap, .result line group⟩)
  | erased gap qs p outcomes => (Choice.law ⟨mixed .there qs (p.at V) ++ outcomes.map fun x => (put .there x.1 qs, x.2.at V), 1⟩).map
      (Placed.errors ⟨⟨[], qs⟩, gap, gap, .result 0 0⟩)

/-- A line of a circuit with noise. -/
inductive Noisy
  /-- without noise -/
  | line (l : Line)
  /-- `DEPOLARIZE2(p) 0 1 2 3` is for the groups `[[0, 1], [2, 3]]` -/
  | noise (what : Instruction) (groups : List (List ℕ))
  /-- `M(p) 0 1`: each result is wrong with probability `p`.  With noise `inside`, `MR(p) 0` is written as `M(p) 0`, this noise, and `R 0`. -/
  | reads (p : Option Rate) (g : Gate) (groups : List (List ℕ)) (inside : List (Instruction × List (List ℕ)))
  /-- `MXX[uniform(p)] 0 1`: with probability `p`, one of all pairs of an operator on these qubits, after the measurement, and a right or wrong result.
  Stim has no such line.  `NoiseOutputs.lean` says how it is written there. -/
  | uniform (p : Rate) (g : Gate) (groups : List (List ℕ))
  /-- `HERALDED_ERASE(p) 3 4` for the groups `[[3], [4]]`: with probability `p`, the qubits of a group become completely mixed, and Stim reports it with one
  more result.  In `HERALDED_ERASE2[ZI : q, others : r](p) 3 4`, for the group `[3, 4]`, both qubits do and there is one result for them, or one of the
  other errors happens, without a report.  (Stim has no such line.  With one more qubit, there is a circuit for it.)  `heralds` are the detectors behind
  the line, each with the number of the group whose result it is: for `n` groups, `DETECTOR[herald] rec[-n]` is about the group 0. -/
  | erase (p : Rate) (parts : List (List Letter × Rate)) (others : Option Rate) (groups : List (List ℕ)) (heralds : List ℕ)
deriving DecidableEq

/-- `REPEAT n { … }`, or, for `times = 1`, lines without a loop.  A loop inside of a loop is written out. -/
structure Part where
  times : ℕ := 1
  lines : List Noisy
deriving DecidableEq

/-- All lines, one round after the other. -/
def unroll (c : List Part) : List Noisy := c.flatMap fun p => (List.replicate p.times p.lines).flatten

def Instruction.sources (gap : Gap) (what : Instruction) (groups : List (List ℕ)) : List Source :=
  groups.map fun qs => .fault gap qs what.most what.outcomes

/-- The errors without a report, on `w` qubits: `others` are all but those with a rate of their own. -/
def besides (w : ℕ) (parts : List (List Letter × Rate)) (others : Option Rate) : List (List Letter × Rate) := parts ++ match others with
  | some r => ((errors w).filter (· ∉ parts.map (·.1))).map (·, r)
  | none => []

/-- All sources of errors, where `i` counts the lines without noise. -/
def sources (circuit : List Noisy) (i : ℕ := 0) : List Source := match circuit with
  | [] => []
  | .line _ :: c => sources c (i + 1)
  | .noise what groups :: c => what.sources ⟨i, false⟩ groups ++ sources c i
  | .reads p _ groups inside :: c => p.toList.flatMap (fun p => groups.zipIdx.map fun x => .wrong i x.2 p) ++
      inside.flatMap (fun x => x.1.sources ⟨i, true⟩ x.2) ++ sources c (i + 1)
  | .uniform p _ groups :: c => (groups.zipIdx.map fun x => .pair ⟨i + 1, false⟩ x.1 i x.2 p) ++ sources c (i + 1)
  | .erase p parts others groups _ :: c => (groups.map fun qs => .erased ⟨i, false⟩ qs p (besides qs.length parts others)) ++ sources c i

/-- Where the reports are. -/
def Source.report : Source → Option (Gap × ℕ)
  | erased gap qs .. => some (gap, qs.headD 0)
  | _ => none

/-- Every report of the line has a detector of its own: none is missing, and none is used twice. -/
def Noisy.Heard : Noisy → Prop
  | erase _ _ _ groups heralds => heralds.Perm (List.range groups.length)
  | _ => True
instance (l : Noisy) : Decidable l.Heard := by unfold Noisy.Heard; split <;> infer_instance

/-- That is so for all lines, and no two reports are at the same place for the same qubit. -/
def Reported (circuit : List Noisy) : Prop := (∀ l ∈ circuit, l.Heard) ∧ ((sources circuit).filterMap Source.report).Nodup
instance (circuit : List Noisy) : Decidable (Reported circuit) := by unfold Reported; infer_instance

/-- The circuit without its noise. -/
def clean : List Noisy → List Line
  | [] => []
  | .line l :: c => l :: clean c
  | .noise .. :: c | .erase .. :: c => clean c
  | .reads _ g groups _ :: c => .op g groups :: clean c
  | .uniform _ g groups :: c => .op g groups :: clean c

/-- **The errors in a circuit, for Stim.** -/
noncomputable def stim (V : Values) (circuit : List Noisy) : PMF Errors :=
  (indep fun i : Fin (sources circuit).length => (sources circuit)[i].law V).map fun f => ∑ i, f i

/-! ## The noise of a model in a circuit -/

/-- The sets and the tables of qubits that a circuit needs, with all entries that count. -/
structure Data where
  sets : List (String × List (List ℕ)) := []
  turns : List (String × List (ℕ × ℕ)) := []

/-- These values have these sets and tables. -/
def Data.Fits (D : Data) (V : Values) : Prop :=
  (∀ x ∈ D.sets, V.set x.1 = {qs | qs ∈ x.2}) ∧ ∀ x ∈ D.turns, ∀ y ∈ x.2, V.turn x.1 y.1 = y.2

/-- The groups of a line have no common qubit, so it does not matter which of them is first. -/
def Line.Apart : Line → Prop
  | .op _ groups _ => groups.flatten.Nodup
  | _ => True
instance (l : Line) : Decidable l.Apart := by unfold Line.Apart; split <;> infer_instance

/-- **The noise of this circuit is that of the model**, for all values of the parameters: the model accepts the circuit without noise, and all errors
and reports together have the law that the rules say, whatever the results are.  Qubits outside of `resting` have no noise while they rest. -/
def Model.IsNoiseOf (M : Model) (D : Data) (resting : List ℕ) (circuit : List Noisy) : Prop :=
  ((∀ l ∈ clean circuit, l.Apart) ∧ Reported circuit) ∧ ∀ V, D.Fits V →
    let S := placed resting (clean circuit)
    M.Accepts V (Placed.sites S) ∧ ∀ results, stim (M.values V) circuit = (M.noise V (Placed.sites S) results).map (Placed.all S)

/-- These are the places for which the promises are proved. -/
theorem placed_sites (resting : List ℕ) (c step : List Line) (i : ℕ) : Placed.sites (placed resting c step i) = sites resting c step := by
  have one : ∀ (l : Line) i, Placed.sites (l.placed i) = l.sites := fun l i => by
    cases l with
    | op g groups ideal =>
      cases ideal
      · simp only [Placed.sites, Line.placed, Line.sites, List.map_flatMap, List.map_map]
        rw [← List.zipIdx_map_fst 0 groups, List.flatMap_map, List.zipIdx_map_fst]
        rfl
      · rfl
    | mark name groups => simp [Placed.sites, Line.placed, Line.sites]
    | _ => rfl
  induction c generalizing step i with
  | nil => rfl
  | cons l c ih =>
    have more : ∀ a b, Placed.sites (a ++ b) = Placed.sites a ++ Placed.sites b := fun _ _ => List.map_append
    cases l with
    | tick =>
      simp only [placed, sites, more, ih]
      congr 1
      exact (List.map_map ..).trans (List.map_id _)
    | _ => simp only [placed, sites, more, ih, one]

end LogicalQ.Noise
