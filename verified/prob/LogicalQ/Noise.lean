import Mathlib.Analysis.SpecialFunctions.Pow.Real
import ScalerProb.Indep
/-!
# What a noise model means, and what its promises mean

    noise SI1000 (p : ℝ) ⊨ p ≤ 1/5, independent, local, each ≤ 5·p, Pauli, ideal if p = 0 ≔
      gate₂ ↦ depolarize₂(p) after ; gate₁ ↦ depolarize(p/10) after ; reset ↦ flip(2·p) after ; …

This page has to be read.  Its first part does not know what a rule is: it says what noise is, and what `independent`, `local`, `each ≤ e`,
`unreported ≤ e`, `total ≤ e`, `Pauli` and `ideal` mean, for noise of every kind.  Its second part says which noise the rules of a text mean.

**Noise.**  A circuit has *places*: an operation on one group of qubits, a qubit in one time step, or a qubit at a mark.  An *event* is what
happens at a place, for example an X on qubit 3 after the operation.  Noise says for every place, and all of them together, how likely each
event is; it may depend on the results of the measurements.  So it can have correlations of every kind, in space and in time.

**More than that.**  Noise whose probabilities depend on the state of the qubits, such as amplitude damping, needs a more general `Noise`: for
every place a list of Kraus operators, and every course of events multiplies the state by one operator for each place; its probability is the
norm of what remains, as for a measurement in `Kernel.lean`.  An event with probability `r` and operator `U` is the Kraus operator `√r U`, so
the noise here is the special case in which every operator is a number times a unitary one.  Then `independent` says that the operators belong
to one place each, `local` that they act on its qubits, and `each ≤ e` that the part that is no multiple of 1 has at most the norm `e`.  The
rules, the places and the names of the promises stay as they are.  This is not built.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb
open scoped ENNReal

/-! ## Operations -/

/-- The names of Stim for operations. -/
inductive Gate
  | H | S | S_DAG | X | Y | Z | I | SQRT_X | SQRT_X_DAG | SQRT_Y | SQRT_Y_DAG | C_XYZ | C_ZYX | C_NXYZ | C_NZYX | C_XNYZ | C_XYNZ | C_ZNYX
  | C_ZYNX | H_XY | H_YZ | H_NXY | H_NXZ | H_NYZ
  | CX | CY | CZ | XCX | XCY | XCZ | YCX | YCY | YCZ | SWAP | ISWAP | ISWAP_DAG | CXSWAP | CZSWAP | SWAPCX | II
  | SQRT_XX | SQRT_XX_DAG | SQRT_YY | SQRT_YY_DAG | SQRT_ZZ | SQRT_ZZ_DAG
  | SPP | SPP_DAG
  | R | RX | RY | M | MX | MY | MR | MRX | MRY | MPP | MXX | MYY | MZZ
deriving DecidableEq

inductive Kind | gate₁ | gate₂ | rotation | reset | measure | both | joint
deriving DecidableEq

open Gate in
def Gate.kind : Gate → Kind
  | CX | CY | CZ | XCX | XCY | XCZ | YCX | YCY | YCZ | SWAP | ISWAP | ISWAP_DAG | CXSWAP | CZSWAP | SWAPCX | II => .gate₂
  | SQRT_XX | SQRT_XX_DAG | SQRT_YY | SQRT_YY_DAG | SQRT_ZZ | SQRT_ZZ_DAG => .gate₂
  | SPP | SPP_DAG => .rotation
  | R | RX | RY => .reset
  | M | MX | MY => .measure
  | MR | MRX | MRY => .both
  | MPP | MXX | MYY | MZZ => .joint
  | _ => .gate₁

/-- Can the operation act on `w` qubits? -/
def Gate.takes (g : Gate) (w : ℕ) : Bool := match g.kind with
  | .gate₂ => w == 2
  | .rotation => 1 ≤ w
  | .joint => if g = .MPP then 1 ≤ w else w == 2
  | _ => w == 1

/-- Does it measure or reset its qubits? -/
def Gate.reads (g : Gate) : Bool := match g.kind with
  | .reset | .measure | .both | .joint => true
  | _ => false

/-- A measurement that also resets, such as `MRX`, is two operations: the measurement `MX`, then the reset `RX`. -/
inductive Half | whole | measure | reset
deriving DecidableEq

def Gate.halves (g : Gate) : List Half := if g.kind = .both then [.measure, .reset] else [.whole]

/-- What a rule can call an operation: by its class, or by its name. -/
inductive Name
  | all (k : Kind)
  | only (g : Gate)
deriving DecidableEq

open Gate in
/-- The names of an operation on `w` qubits.  A rotation of one or two qubits is a gate. -/
def called (g : Gate) (h : Half) (w : ℕ) : List Name := .only g :: match h, g with
  | .measure, MR => [.only M, .all .measure]
  | .measure, MRX => [.only MX, .all .measure]
  | .measure, MRY => [.only MY, .all .measure]
  | .reset, MR => [.only R, .all .reset]
  | .reset, MRX => [.only RX, .all .reset]
  | .reset, MRY => [.only RY, .all .reset]
  | _, _ => if g.kind = .rotation then (if w = 1 then [.all .gate₁] else if w = 2 then [.all .gate₂] else []) else [.all g.kind]

/-! ## Circuits and their places -/

/-- A line of a circuit without loops.  `groups` are the qubits of each operation: `CX 0 1 2 3` has `[[0, 1], [2, 3]]`.  An operation with
the tag `ideal` has no noise.  A `note` is everything that takes no time: detectors, coordinates, and gates that a result controls. -/
inductive Line
  | op (g : Gate) (groups : List (List ℕ)) (ideal : Bool := false)
  | tick
  | mark (name : String) (groups : List (List ℕ))
  | note
deriving DecidableEq

/-- What a place asks the rules for. -/
inductive Ask
  | op (g : Gate) (h : Half)
  /-- a qubit without an operation, in a time step with these operations, and their numbers of qubits -/
  | idle (during : List (Gate × ℕ))
  /-- a qubit that is not measured or reset, in a time step in which others are -/
  | wait
  | mark (name : String)
deriving DecidableEq

/-- A place.  A qubit that is idle and also waits is one place. -/
structure Site where
  asks : List Ask
  qubits : List ℕ
deriving DecidableEq

namespace Line
def sites : Line → List Site
  | op g groups false => groups.flatMap fun qs => g.halves.map fun h => ⟨[.op g h], qs⟩
  | mark name groups => groups.map fun qs => ⟨[.mark name], qs⟩
  | _ => []
/-- The qubits with an operation. -/
def busy : Line → List ℕ
  | op _ groups _ => groups.flatten
  | _ => []
/-- The operations that are not ideal. -/
def during : Line → List (Gate × ℕ)
  | op g groups false => groups.map fun qs => (g, qs.length)
  | _ => []
/-- The qubits that are measured or reset. -/
def read : Line → List ℕ
  | op g groups false => if g.reads then groups.flatten else []
  | _ => []
end Line

/-- The qubits that rest in a time step.  A time step with nothing but ideal operations takes no time. -/
def rest (resting : List ℕ) (step : List Line) : List Site :=
  let during := step.flatMap Line.during
  let busy := step.flatMap Line.busy
  let read := step.flatMap Line.read
  if during = [] ∧ busy ≠ [] then [] else resting.filterMap fun q =>
    let asks := (if q ∈ busy then [] else [.idle during]) ++ if during.any (·.1.reads) ∧ q ∉ read then [.wait] else []
    if asks = [] then none else some ⟨asks, [q]⟩

/-- All places of a circuit.  A time step ends with `TICK`; what follows the last `TICK` is none.  `resting` are the qubits that have noise
while they rest. -/
def sites (resting : List ℕ) (circuit : List Line) (step : List Line := []) : List Site := match circuit with
  | [] => []
  | .tick :: c => rest resting step ++ sites resting c
  | l :: c => l.sites ++ sites resting c (step ++ [l])

/-! ## Noise of every kind -/

inductive Letter | I | X | Y | Z
deriving DecidableEq
/-- Before the operation, after it, or, if there is none, just there. -/
inductive Side | before | after | there
deriving DecidableEq

/-- A part of an event.  The last two are no Pauli errors.  What later operations do with a qubit that has leaked, a model with `leak` has to
say; no rule of a text has these two today. -/
inductive Act
  | error (side : Side) (p : Letter) (q : ℕ)
  /-- the result of the measurement is reported wrong -/
  | wrong
  /-- people get to know that something has happened at this place, for example because an atom is missing, but not what -/
  | report (side : Side)
  | rotate (side : Side) (p : Letter) (angle : ℝ) (q : ℕ)
  | leak (side : Side) (q : ℕ)

def Act.qubits : Act → List ℕ
  | error _ _ q | rotate _ _ _ q | leak _ q => [q]
  | wrong | report _ => []
def Act.isPauli : Act → Prop
  | error .. | wrong | report _ => True
  | _ => False
def Act.isReport : Act → Bool
  | report _ => true
  | _ => false

/-- What happens at a place, in this order.  `[]`: nothing. -/
abbrev Event := List Act

/-- Nobody gets a report. -/
def Quiet (e : Event) : Prop := ∀ a ∈ e, a.isReport = false

/-- **Noise** of a circuit with these places: what happens at all of them together, if these are the results of the measurements.  (What
happens at a place must not depend on results that come later.) -/
abbrev Noise (S : List Site) := List Bool → PMF (Fin S.length → Event)

/-- The probability of `A`. -/
noncomputable def prob {α : Type*} (P : PMF α) (A : Set α) : ℝ := (P.toOuterMeasure A).toReal

namespace Noise
variable {S : List Site} (μ : Noise S)

/-- `independent`: what happens at one place says nothing about the others, and does not depend on results. -/
def Independent : Prop := ∃ P : Fin S.length → PMF Event, ∀ results, μ results = indep P
/-- `local`: whatever can happen at a place acts only on its qubits. -/
def Local : Prop := ∀ results f, μ results f ≠ 0 → ∀ i, ∀ a ∈ f i, ∀ q ∈ a.qubits, q ∈ S[i].qubits
/-- `each ≤ e`: at each place, something happens with probability `e` at most.  `e` may depend on the number of its qubits. -/
def Each (e : ℕ → ℝ) : Prop := ∀ results i, prob (μ results) {f | f i ≠ []} ≤ e S[i].qubits.length
/-- `unreported ≤ e`: at each place, something happens without a report with probability `e` at most.  This is a probability for one operation, and not
the share of the errors that have no report. -/
def Unreported (e : ℕ → ℝ) : Prop := ∀ results i, prob (μ results) {f | f i ≠ [] ∧ Quiet (f i)} ≤ e S[i].qubits.length
/-- `total ≤ e`: the number of places where something happens is `e` at most, on average. -/
def Total (e : ℝ) : Prop := ∀ results, ∑ i, prob (μ results) {f | f i ≠ []} ≤ e
/-- `Pauli`: whatever can happen is a Pauli operator, a wrong result, or a report. -/
def Pauli : Prop := ∀ results f, μ results f ≠ 0 → ∀ i, ∀ a ∈ f i, a.isPauli
/-- `ideal`: nothing happens. -/
def Ideal : Prop := ∀ results, μ results = PMF.pure fun _ => []
end Noise

/-! ## Numbers and conditions, as they are written -/

/-- A qubit: its name, its number, or an entry of a table such as `twin(a)`. -/
inductive Qubit
  | name (x : String)
  | num (n : ℕ)
  | entry (table : String) (q : Qubit)
deriving DecidableEq

inductive Rate
  /-- `n / 10^digits`: `0.003` is `num 3 3` -/
  | num (n digits : ℕ)
  | name (x : String)
  /-- `h(a)` or `g(a, b)` -/
  | entry (table : String) (qs : List Qubit)
  | neg (a : Rate)
  | add (a b : Rate)
  | sub (a b : Rate)
  | mul (a b : Rate)
  | div (a b : Rate)
  | pow (a b : Rate)
  | sqrt (a : Rate)
  | exp (a : Rate)
  | max (a b : Rate)
  | min (a b : Rate)
  /-- parentheses that are not needed -/
  | same (a : Rate)
deriving DecidableEq

inductive Cond
  | le (a b : Rate)
  | ge (a b : Rate)
  | eq (a b : Rate)
  | ne (a b : Rate)
  /-- `a = b` for qubits -/
  | is (a b : Qubit)
  | isnt (a b : Qubit)
  | mem (qs : List Qubit) (set : String)
  | out (qs : List Qubit) (set : String)
  | not (c : Cond)
  | and (c d : Cond)
  | or (c d : Cond)
  | same (c : Cond)
deriving DecidableEq

/-- Values for all names of a text. -/
structure Values where
  number : String → ℝ
  table : String → List ℕ → ℝ
  set : String → Set (List ℕ)
  turn : String → ℕ → ℕ
  qubit : String → ℕ

namespace Values
variable (V : Values)
def let_ (x : String) (r : ℝ) : Values := { V with number := fun y => if y = x then r else V.number y }
/-- `gate₂(a, b)` at the qubits 3 and 4: `a` is 3, and `b` is 4. -/
def bind (names : List String) (qs : List ℕ) : Values := { V with qubit := fun y => ((names.zip qs).lookup y).getD (V.qubit y) }
end Values

def Qubit.at (V : Values) : Qubit → ℕ
  | name x => V.qubit x
  | num n => n
  | entry t q => V.turn t (q.at V)

/-- `a / 0` is 0 here; a text that divides by 0 is refused when it gets its numbers. -/
noncomputable def Rate.at (V : Values) : Rate → ℝ
  | num n d => n / 10 ^ d
  | name x => V.number x
  | entry t qs => V.table t (qs.map (·.at V))
  | neg a => -a.at V
  | add a b => a.at V + b.at V
  | sub a b => a.at V - b.at V
  | mul a b => a.at V * b.at V
  | div a b => a.at V / b.at V
  | pow a b => a.at V ^ b.at V
  | sqrt a => √(a.at V)
  | exp a => Real.exp (a.at V)
  | max a b => Max.max (a.at V) (b.at V)
  | min a b => Min.min (a.at V) (b.at V)
  | same a => a.at V

def Cond.at (V : Values) : Cond → Prop
  | le a b => a.at V ≤ b.at V
  | ge a b => a.at V ≥ b.at V
  | eq a b => a.at V = b.at V
  | ne a b => a.at V ≠ b.at V
  | is a b => a.at V = b.at V
  | isnt a b => a.at V ≠ b.at V
  | mem qs s => qs.map (·.at V) ∈ V.set s
  | out qs s => qs.map (·.at V) ∉ V.set s
  | not c => ¬c.at V
  | and c d => c.at V ∧ d.at V
  | or c d => c.at V ∨ d.at V
  | same c => c.at V

/-! ## Rules, as they are written -/

/-- `Z(a)·X(b)`.  A letter without a qubit, as in `{Z : p}`, has the name "". -/
abbrev Operator := List (Letter × String)

inductive Channel
  | depolarize (r : Rate)
  | depolarize₂ (r : Rate)
  | flip (r : Rate)
  | wrong (r : Rate)
  | uniform (r : Rate)
  /-- `{Z(a) : p, others : q}` -/
  | choice (parts : List (Operator × Rate)) (others : Option Rate)
  /-- `erase(r)`: with probability `r`, all qubits of the operation become completely mixed, and people get one report for all of them.  In
  `{erased : r, Z(a) : p, others : q}`, this is one of the events, and the other ones have no report. -/
  | erase (r : Rate) (parts : List (Operator × Rate)) (others : Option Rate)
deriving DecidableEq

/-- A channel, on which side of the operation it is, and its tag. -/
structure Happens where
  channel : Channel
  side : Side
  tag : String := ""
deriving DecidableEq

inductive Spot
  | op (names : List Name)
  | idle (during : List Name)
  | wait
  | mark (name : String)
deriving DecidableEq

/-- `gate₂(a, b) if (a, b) ∈ near ↦ …` -/
structure Rule where
  spot : Spot
  qubits : List String := []
  cond : Option Cond := none
  happens : List Happens
deriving DecidableEq

inductive Promise
  /-- `p ≤ 1/5`: what the other promises are about -/
  | range (a b : Rate)
  | independent
  | local
  | pauli
  | each (e : Rate)
  | unreported (e : Rate)
  | total (e : Rate)
  /-- `ideal if p = 0 ∧ q = 0` -/
  | ideal (zero : List String)
  /-- `assume` before a promise: nobody proves it -/
  | assumed (p : Promise)
deriving DecidableEq

inductive Kinds | number | table | table₂ | set | set₂ | turn
deriving DecidableEq

/-- A noise model. -/
structure Model where
  name : String
  parameters : List (List String × Kinds) := []
  promises : List Promise := []
  lets : List (String × Rate) := []
  rules : List Rule
deriving DecidableEq

/-! ## Which noise the rules mean -/

/-- At most one of these events happens, each with its probability. -/
structure Choice where
  outcomes : List (Event × ℝ)
  /-- the largest probability that Stim allows for this channel -/
  most : ℝ := 1

namespace Choice
variable (c : Choice)
/-- The probability that one of them happens. -/
def sum : ℝ := (c.outcomes.map (·.2)).sum
/-- The numbers are probabilities. -/
def Valid : Prop := (∀ o ∈ c.outcomes, 0 ≤ o.2) ∧ c.sum ≤ 1 ∧ c.sum ≤ c.most

theorem Valid.total {c : Choice} (h : c.Valid) :
    ∑ i : Option (Fin c.outcomes.length), i.elim (.ofReal (1 - c.sum)) (fun i => .ofReal c.outcomes[i].2) = (1 : ℝ≥0∞) := by
  have h0 : ∀ i ∈ Finset.univ, (0 : ℝ) ≤ c.outcomes[(i : Fin c.outcomes.length)].2 := fun i _ => h.1 _ (List.getElem_mem _)
  have hs : ∑ i : Fin c.outcomes.length, c.outcomes[i].2 = c.sum := Fin.sum_univ_fun_getElem c.outcomes (·.2)
  rw [Fintype.sum_option]
  simp only [Option.elim]
  rw [← ENNReal.ofReal_sum_of_nonneg h0, hs, ← ENNReal.ofReal_add (by linarith [h.2.1]) (hs ▸ Finset.sum_nonneg h0)]
  simp

open Classical in
/-- What happens.  (Numbers that are no probabilities mean nothing.  Every theorem says that they are.) -/
noncomputable def law : PMF Event :=
  if h : c.Valid then
    (PMF.ofFintype (fun i : Option (Fin c.outcomes.length) => i.elim (.ofReal (1 - c.sum)) fun i => .ofReal c.outcomes[i].2) h.total).map
      fun i => i.elim [] fun i => c.outcomes[i].1
  else PMF.pure []
end Choice

/-- Several of them, one after the other, and none knows of the others. -/
noncomputable def law : List Choice → PMF Event
  | [] => PMF.pure []
  | c :: cs => c.law.bind fun a => (law cs).map (a ++ ·)

/-- All words of `n` letters. -/
def letters : ℕ → List (List Letter)
  | 0 => [[]]
  | n + 1 => [.I, .X, .Y, .Z].flatMap fun p => (letters n).map (p :: ·)
/-- All but the one that does nothing. -/
def errors (n : ℕ) : List (List Letter) := (letters n).filter fun w => w.any (· ≠ .I)

/-- `XZ` at the qubits 3 and 4: an X on 3 and a Z on 4. -/
def put (side : Side) (word : List Letter) (qs : List ℕ) : Event :=
  ((word.zip qs).filter (·.1 ≠ .I)).map fun x => .error side x.1 x.2

/-- An operator as a word: its letters at these names. -/
def Operator.word (p : Operator) (names : List String) : List Letter :=
  names.map fun x => ((p.find? (·.2 = x)).map (·.1)).getD .I

/-- Do these operators act on every qubit alone, as in `{Z : p}`? -/
def alone (names : List String) (parts : List (Operator × Rate)) : Bool := names = [] || parts.any (·.1.any (·.2 = ""))

/-- The words of `others`: all but the named ones. -/
def leftOver (names : List String) (parts : List (Operator × Rate)) : List (List Letter) :=
  (errors names.length).filter (· ∉ parts.map (·.1.word names))

/-- `{Z(a) : p, others : q}` as words with their rates, where `names` are the qubits. -/
def words (names : List String) (parts : List (Operator × Rate)) (others : Option Rate) : List (List Letter × Rate) :=
  parts.map (fun x => (x.1.word names, x.2)) ++ match others with
    | some r => (leftOver names parts).map (·, r)
    | none => []

noncomputable def choose (V : Values) (side : Side) (qs : List ℕ) (words : List (List Letter × Rate)) : Choice :=
  ⟨words.map fun x => (put side x.1 qs, x.2.at V), 1⟩

/-- The names for words: a letter without a qubit has the name "". -/
def wordNames (names : List String) (parts : List (Operator × Rate)) : List String := if alone names parts then [""] else names

/-- Qubits are completely mixed if one of all operators happens, all equally likely.  One of them does nothing, but it has a report, too. -/
noncomputable def mixed (side : Side) (qs : List ℕ) (r : ℝ) : List (Event × ℝ) :=
  (letters qs.length).map fun w => (put side w qs ++ [.report side], r / 4 ^ qs.length)

/-- What a channel does to the qubits `qs`, which the rule calls `names`.  `basis` is the operator that a `flip` is. -/
noncomputable def Channel.choices (V : Values) (basis : Letter) (names : List String) (qs : List ℕ) (side : Side) : Channel → List Choice
  | depolarize r => qs.map fun q => ⟨(errors 1).map fun w => (put side w [q], r.at V / 3), 3 / 4⟩
  | depolarize₂ r => [⟨(errors 2).map fun w => (put side w qs, r.at V / 15), 15 / 16⟩]
  | flip r => qs.map fun q => ⟨[([.error side basis q], r.at V)], 1⟩
  | wrong r => [⟨[([.wrong], r.at V)], 1⟩]
  | uniform r => [⟨((letters qs.length).map (put .after · qs, r.at V / (2 * 4 ^ qs.length)))
      ++ (letters qs.length).map (.wrong :: put .after · qs, r.at V / (2 * 4 ^ qs.length)), 1⟩]
  | choice parts others =>
    if alone names parts then qs.map fun q => choose V side [q] (words [""] parts others)
    else [choose V side qs (words names parts others)]
  | erase r parts others => [⟨mixed side qs (r.at V) ++ (choose V side qs (words (wordNames names parts) parts others)).outcomes, 1⟩]

/-- Can this channel be there?  `flip` needs a measurement or a reset in one basis, `wrong` and `uniform` need a result, and operators can only
name the qubits of the rule.  With `erased`, they have to name them if there are several: there is one report for all. -/
def Channel.possible (a : Ask) (names : List String) (w : ℕ) : Channel → Bool
  | depolarize₂ _ => w == 2
  | flip _ => match a with
    | .op g _ => g.reads && g ≠ .MPP
    | _ => false
  | wrong _ => match a with
    | .op g _ => g.reads && g.kind ≠ .reset
    | _ => false
  | uniform _ => match a with
    | .op g _ => g.kind = .joint && w ≤ 2
    | _ => false
  | choice parts _ => parts.all fun x => x.1.all fun y => y.2 ∈ if alone names parts then [""] else names
  | erase _ parts others => (parts.all fun x => x.1.all fun y => y.2 ∈ wordNames names parts) &&
      (!alone names parts || w == 1 || parts.isEmpty && others.isNone)
  | depolarize _ => true

/-- The operator that a measurement or a reset in this basis notices. -/
def Ask.basis : Ask → Letter
  | .op g _ => if g ∈ [.RX, .MX, .MRX, .MXX] then .Z else .X
  | _ => .X

/-- A rule that has the name `MR` itself: what is before belongs to the measurement, and what is after to the reset. -/
def Happens.counts (h : Happens) (names : List Name) : Ask → Bool
  | .op g .measure => !(.only g ∈ names && h.side = .after)
  | .op g .reset => (match h.channel with | .wrong _ | .uniform _ => false | _ => true) && !(.only g ∈ names && h.side = .before)
  | _ => true

def Spot.names : Spot → List Name
  | op names | idle names => names
  | _ => []

/-- Is the rule about such a place, on `w` qubits?  `at round ↦ …` is about marks with one qubit.  For two, a rule has to name them. -/
def Rule.about (r : Rule) (a : Ask) (w : ℕ) : Bool :=
  (r.qubits = [] || r.qubits.length = w) && match r.spot, a with
    | .op names, .op g h => (called g h w).any (· ∈ names)
    | .idle names, .idle during => names = [] || during.any fun (g, w) => g.halves.any fun h => (called g h w).any (· ∈ names)
    | .wait, .wait => true
    | .mark x, .mark y => x = y && (r.qubits ≠ [] || w = 1)
    | _, _ => false

namespace Model
variable (M : Model) (V : Values)

/-- The values of all names, also of those with `let`. -/
noncomputable def values : Values := M.lets.foldl (fun V x => V.let_ x.1 (x.2.at V)) V

def Fits (qs : List ℕ) (a : Ask) (r : Rule) : Prop := r.about a qs.length ∧ ∀ c ∈ r.cond, c.at ((M.values V).bind r.qubits qs)

open Classical in
/-- **The first rule that fits counts.** -/
noncomputable def first (qs : List ℕ) (a : Ask) : Option Rule := M.rules.find? fun r => M.Fits V qs a r

noncomputable def answer (qs : List ℕ) (a : Ask) : List Choice := match M.first V qs a with
  | some r => (r.happens.filter (·.counts r.spot.names a)).flatMap fun h =>
      h.channel.choices ((M.values V).bind r.qubits qs) a.basis r.qubits qs h.side
  | none => []

/-- All that can happen at a place. -/
noncomputable def choices (s : Site) : List Choice := s.asks.flatMap (M.answer V s.qubits)

/-- **The noise that the text means.**  All places are independent of each other. -/
noncomputable def noise (S : List Site) : Noise S := fun _ => indep fun i => law (M.choices V S[i])

/-- If rules name this mark, then one of them has to be about so many qubits. -/
def Knows (s : Site) : Prop := ∀ name, .mark name ∈ s.asks → (∃ r ∈ M.rules, r.spot = .mark name) → ∃ r ∈ M.rules, r.about (.mark name) s.qubits.length

/-- The model has a rule for every operation of the circuit, and every operation has as many qubits as it can.  Other circuits are refused. -/
def Accepts (S : List Site) : Prop := ∀ s ∈ S, (s.qubits ≠ [] ∧ M.Knows s) ∧ ∀ a ∈ s.asks,
  (∀ g h, a = .op g h → g.takes s.qubits.length ∧ (M.first V s.qubits a).isSome) ∧
  ∀ r ∈ M.first V s.qubits a, ∀ h ∈ r.happens, h.counts r.spot.names a → h.channel.possible a r.qubits s.qubits.length

/-! ## What is proved about a model -/

/-- The names of the tables of rates. -/
def tables : List String := M.parameters.flatMap fun x => if x.2 = .table ∨ x.2 = .table₂ then x.1 else []
def numbers : List String := M.parameters.flatMap fun x => if x.2 = .number then x.1 else []

/-- Every number and every entry of a table is ≥ 0, and in the range of the text: `h ≤ 1/500` is about all entries. -/
def InRange : Prop := (∀ x ∈ M.numbers, 0 ≤ V.number x) ∧ (∀ x ∈ M.tables, ∀ qs, 0 ≤ V.table x qs) ∧ ∀ p ∈ M.promises, match p with
  | .range a b => ∀ qs, a.at { V with number := fun x => if x ∈ M.tables then V.table x qs else V.number x } ≤ b.at V
  | _ => True

end Model

/-- What a promise says about noise. -/
def Promise.Holds (V : Values) {S : List Site} (μ : Noise S) : Promise → Prop
  | range _ _ => True
  | independent => μ.Independent
  | «local» => μ.Local
  | pauli => μ.Pauli
  | each e => μ.Each fun w => e.at (V.let_ "w" w)
  | unreported e => μ.Unreported fun w => e.at (V.let_ "w" w)
  | total e => μ.Total (e.at V)
  | ideal zero => (∀ x ∈ zero, V.number x = 0) → μ.Ideal
  | assumed _ => True

/-- **What the proof of a model says.**  For all values in the range, for every circuit that the model accepts, and for every choice of the
qubits that have noise while they rest: all numbers are probabilities, and the noise is as the text promises. -/
def Model.Promised (M : Model) : Prop := ∀ V, M.InRange V → ∀ resting circuit, M.Accepts V (sites resting circuit) →
  (∀ s ∈ sites resting circuit, ∀ c ∈ M.choices V s, c.Valid) ∧
  ∀ p ∈ M.promises, p.Holds V (M.noise V (sites resting circuit))

end LogicalQ.Noise
