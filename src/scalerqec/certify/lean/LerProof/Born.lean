import LerProof.Answers
import ScalerCore.FrameSampler
/-!
# The rate of a circuit is the probability that quantum mechanics gives

`Circuit.expect` carries the difference to a run without faults through the circuit. `Circuit.quantum` says nothing about
differences: it sums over what can happen at every noisy operation, and takes the probabilities of the results from Born's rule, for
the state vector of the circuit with these errors at their places. `Circuit.quantum_eq` proves that both give the same number for each
event. So the logical error rate, and the two rates of a decoder that may have no answer, are probabilities of quantum mechanics.

People have to read the definitions up to `Circuit.quantum`, `mean` in `ScalerCore/CircuitQuantum.lean`, and the theorem.
-/
namespace LerProof.Born

open ScalerCore.Clifford (Gate Factor Product Pos Frame Branch GInt I after mean zeros)

/-- An operation for quantum mechanics. -/
abbrev Step := ScalerCore.Clifford.Op

/-! ## The definition -/

/-- The gates of a circuit, as rows of the table with their unitary matrices. -/
def hadamard : Gate := ⟨"H", 1, 2, [[1, 1], [1, -1]], [2, 1], 0⟩
def phase : Gate := ⟨"S", 1, 1, [[1, 0], [0, I]], [3, 2], 0⟩
def cx : Gate := ⟨"CX", 2, 1, [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], [5, 2, 4, 10], 0⟩
def cz : Gate := ⟨"CZ", 2, 1, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]], [9, 2, 6, 8], 0⟩

/-- The operation without its noise, after `r` results. A result that no operation measures is 0. -/
def _root_.LerProof.Op.steps (r : Nat) : Op → List Step
  | .H q => [.gate1 hadamard q]
  | .S q => [.gate1 phase q]
  | .CX a b => [.gate2 cx a b]
  | .CZ a b => [.gate2 cz a b]
  | .R q => [.reset ⟨q, false, true⟩]
  | .M q i => List.replicate (i - r) (.pad false) ++ [.measure false [⟨q, false, true⟩]]
  | .noise _ => []

/-- The Pauli errors of a fault. -/
def _root_.LerProof.Fault.steps (a : Fault) : List Step :=
  a.x.map (fun q => .error [⟨q, true, false⟩]) ++ a.z.map fun q => .error [⟨q, false, true⟩]

/-- The mean over the faults of a noisy operation, of which at most one happens. `rest` is the probability of all other cases. -/
def meanOf (den : Nat) (none : Rat) (one : Fault → Rat) : List Fault → Rat → Rat
  | [], rest => rest * none
  | a :: l, rest => (a.p : Rat) / den * one a + meanOf den none one l (rest - (a.p : Rat) / den)

/-- The probability that `A` is true for the recorded results. `done` is the circuit so far, with the errors that have happened, and
`m` tells which results are recorded wrongly. The `n` qubits begin in the state `|0…0⟩`. -/
def probability (n den : Nat) (A : (Nat → Bool) → Bool) : List Op → List Step → (Nat → Bool) → Rat
  | [], done, m => mean n done (zeros n) fun s _ => if A fun i => s i ^^ m i then 1 else 0
  | .noise faults :: ops, done, m =>
    meanOf den (probability n den A ops done m) (fun a => probability n den A ops (done ++ a.steps) (invert m a.m)) faults 1
  | op :: ops, done, m => probability n den A ops (done ++ op.steps (after done).recs) m

/-- The probability of the event `E d x`, where `d` are the detectors and `x` the observables. Both are the parities of the results,
compared with those of the run `o`, which is one without noise. -/
def _root_.LerProof.Circuit.quantum (C : Circuit) (n : Nat) (o : Nat → Bool) (E : Nat → Nat → Bool) : Rat :=
  probability n C.den (fun s => E (parities (fun i => s i ^^ o i) C.detectors) (parities (fun i => s i ^^ o i) C.observables))
    C.ops [] fun _ => false

/-- The number of results after the operation, if there were `r` before it. -/
def _root_.LerProof.Op.results (r : Nat) : Op → Nat
  | .M _ i => i + 1
  | _ => r

/-- The circuit without noise, after `r` results. -/
def quiet : List Op → Nat → List Step
  | [], _ => []
  | op :: ops, r => op.steps r ++ quiet ops (op.results r)

/-- The results `o` are possible without noise. -/
def _root_.LerProof.Circuit.Possible (C : Circuit) (n : Nat) (o : Nat → Bool) : Prop :=
  ∃ b ∈ ScalerCore.Clifford.branches 0 (quiet C.ops 0) {} ⟨fun _ => false, fun _ => false, zeros n⟩,
    b.recs = o ∧ ScalerCore.Clifford.norm n b.state ≠ 0

/-- An odd number of the listed results is 1. -/
def odd (s : Nat → Bool) (l : List Nat) : Bool := l.foldr (fun i b => s i ^^ b) false

/-- Without noise, all results that are possible give the same detectors and observables. -/
def _root_.LerProof.Circuit.Fixed (C : Circuit) (n : Nat) : Prop :=
  ∀ o o', C.Possible n o → C.Possible n o' → ∀ l ∈ C.detectors ++ C.observables, odd o l = odd o' l

/-- The operation is one on the first `n` qubits, and results have rising numbers, after `r` results. -/
def _root_.LerProof.Op.Fits (n r : Nat) : Op → Prop
  | .H q | .S q | .R q => q < n
  | .CX a b | .CZ a b => a ≠ b ∧ a < n ∧ b < n
  | .M q i => q < n ∧ r ≤ i
  | .noise l => ∀ a ∈ l, (∀ q ∈ a.x, q < n) ∧ ∀ q ∈ a.z, q < n

def Fits (n : Nat) : List Op → Nat → Prop
  | [], _ => True
  | op :: ops, r => op.Fits n r ∧ Fits n ops (op.results r)

/-! ## One operation -/

open ScalerCore.Clifford (run step put ideal IsIdeal)
open ScalerCore.Clifford.Frame (ofX ofZ ofRec ofProduct keep)

theorem in_table : hadamard ∈ ScalerCore.Clifford.table ∧ phase ∈ ScalerCore.Clifford.table ∧ cx ∈ ScalerCore.Clifford.table ∧
    cz ∈ ScalerCore.Clifford.table := by decide +kernel

/-- The same difference in both languages, where `m` has the results that were recorded wrongly. -/
structure Same (s : PauliFrame) (f : Frame) (m : Nat → Bool) : Prop where
  x : s.x = f.x
  z : s.z = f.z
  m : s.m = fun i => f.recs i ^^ m i

theorem run_pads (k : Nat) (p : Pos) (f : Frame) : run 0 (List.replicate k (.pad false)) p f = f := by
  induction k generalizing p with
  | zero => rfl
  | succ k ih => exact ih _

theorem after_append (c c' : List Step) (p : Pos) : after (c ++ c') p = after c' (after c p) := List.foldl_append

theorem after_pads (k : Nat) (p : Pos) : after (List.replicate k (.pad false)) p = { p with recs := p.recs + k } := by
  induction k generalizing p with
  | zero => rfl
  | succ k ih =>
    rw [List.replicate_succ, show after (.pad false :: List.replicate k (.pad false)) p =
      after (List.replicate k (.pad false)) { p with recs := p.recs + 1 } from rfl, ih]
    simp only [Nat.add_assoc, Nat.add_comm 1 k]

/-- **The frame rule of a circuit is the one that is proved from Born's rule.** -/
theorem spread_steps {n : Nat} {p : Pos} {op : Op} (h : op.Fits n p.recs) {s : PauliFrame} {f : Frame} {m : Nat → Bool}
    (same : Same s f m) : Same (op.spread s) (run 0 (op.steps p.recs) p f) m := by
  obtain ⟨sx, sz, sm⟩ := s
  obtain ⟨fx, fz, fm, fo⟩ := f
  obtain ⟨hx, hz, hm⟩ := same
  simp only at hx hz hm
  subst hx hz hm
  cases op with
  | noise l => exact ⟨rfl, rfl, rfl⟩
  | H q =>
    constructor <;> funext i <;> simp only [Op.spread, Op.steps, run, step, put] <;>
      split <;> cases sx q <;> cases sz q <;> rfl
  | S q =>
    constructor <;> funext i <;> simp only [Op.spread, Op.steps, run, step, put]
    · split
      · next e => subst e; cases sx i <;> cases sz i <;> rfl
      · rfl
    · split
      · next e => subst e; cases sx i <;> cases sz i <;> rfl
      · rfl
  | CX a b =>
    have := h.1
    constructor <;> funext i <;> simp only [Op.spread, Op.steps, run, step, put]
    · by_cases ea : i = a <;> by_cases eb : i = b <;> simp_all <;>
        cases sx a <;> cases sz a <;> cases sx b <;> cases sz b <;> rfl
    · by_cases ea : i = a <;> by_cases eb : i = b <;> simp_all <;>
        cases sx a <;> cases sz a <;> cases sx b <;> cases sz b <;> rfl
  | CZ a b =>
    have := h.1
    constructor <;> funext i <;> simp only [Op.spread, Op.steps, run, step, put]
    · by_cases ea : i = a <;> by_cases eb : i = b <;> simp_all <;>
        cases sx a <;> cases sz a <;> cases sx b <;> cases sz b <;> rfl
    · by_cases ea : i = a <;> by_cases eb : i = b <;> simp_all <;>
        cases sx a <;> cases sz a <;> cases sx b <;> cases sz b <;> rfl
  | R q => constructor <;> rfl
  | M q i =>
    have hi : p.recs + (i - p.recs) = i := by have := h.2; omega
    rw [Op.steps, ScalerCore.Clifford.run_append, run_pads, after_pads]
    constructor <;> funext j <;> simp only [Op.spread, run, step, hi]
    · simp
    · simp
    · by_cases e : j = i <;> simp [e, ScalerCore.Clifford.Product.anti]
      ac_rfl

/-! ## Faults -/

theorem invert_xor (f g : Nat → Bool) (l : List Nat) (i : Nat) : invert (fun i => f i ^^ g i) l i = (invert f l i ^^ g i) := by
  induction l with
  | nil => rfl
  | cons q l ih => simp only [invert, ih]; split <;> simp

theorem run_flips (l : List Nat) (p : Pos) (f : Frame) :
    run 0 (l.map fun q => .error [⟨q, true, false⟩]) p f = { f with x := invert f.x l } := by
  induction l generalizing f with
  | nil => rfl
  | cons q l ih =>
    simp only [List.map_cons, run, step, show ScalerCore.Clifford.Op.next (.error [⟨q, true, false⟩]) p = p from rfl, ih]
    apply Frame.ext <;> funext i <;> simp [ofProduct, ScalerCore.Clifford.Frame.ofFactor, invert]
    rw [show (f ^^^ ofX q).x = fun i => f.x i ^^ (ofX q).x i from funext fun i => by simp, invert_xor]
    by_cases h : i = q <;> simp [h, ofX, ScalerCore.Clifford.only]

theorem run_phases (l : List Nat) (p : Pos) (f : Frame) :
    run 0 (l.map fun q => .error [⟨q, false, true⟩]) p f = { f with z := invert f.z l } := by
  induction l generalizing f with
  | nil => rfl
  | cons q l ih =>
    simp only [List.map_cons, run, step, show ScalerCore.Clifford.Op.next (.error [⟨q, false, true⟩]) p = p from rfl, ih]
    apply Frame.ext <;> funext i <;> simp [ofProduct, ScalerCore.Clifford.Frame.ofFactor, invert]
    rw [show (f ^^^ ofZ q).z = fun i => f.z i ^^ (ofZ q).z i from funext fun i => by simp, invert_xor]
    by_cases h : i = q <;> simp [h, ofZ, ScalerCore.Clifford.only]

theorem hit_steps {s : PauliFrame} {f : Frame} {m : Nat → Bool} (same : Same s f m) (a : Fault) (p : Pos) :
    Same (s.hit a) (run 0 a.steps p f) (invert m a.m) := by
  rw [Fault.steps, ScalerCore.Clifford.run_append, run_flips, run_phases]
  refine ⟨by rw [PauliFrame.hit, same.x], by rw [PauliFrame.hit, same.z], ?_⟩
  funext i
  simp only [PauliFrame.hit, same.m]
  rw [show (fun i => f.recs i ^^ m i) = fun i => m i ^^ f.recs i from funext fun i => Bool.xor_comm .., invert_xor, Bool.xor_comm]

theorem fault_steps (a : Fault) : ∀ op ∈ a.steps, op.isFault = true := by
  simp only [Fault.steps, List.mem_append, List.mem_map]
  rintro _ (⟨q, -, rfl⟩ | ⟨q, -, rfl⟩) <;> rfl

theorem after_faults {c : List Step} (h : ∀ op ∈ c, op.isFault = true) (p : Pos) : after c p = p := by
  induction c generalizing p with
  | nil => rfl
  | cons op c ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    rw [show after (op :: c) p = after c (op.next p) from rfl, ScalerCore.Clifford.next_fault h.1, ih h.2]

theorem ideal_append (c c' : List Step) : ideal (c ++ c') = ideal c ++ ideal c' := List.filter_append ..

theorem ideal_faults {c : List Step} (h : ∀ op ∈ c, op.isFault = true) : ideal c = [] := by
  simpa [ideal] using h

theorem steps_ideal (op : Op) (r : Nat) : IsIdeal (op.steps r) := by
  cases op <;> simp [IsIdeal, Op.steps, ScalerCore.Clifford.Op.isFault]
  rintro _ (⟨-, rfl⟩ | rfl) <;> rfl

theorem steps_physical {n : Nat} {op : Op} {r : Nat} (h : op.Fits n r) : ∀ s ∈ op.steps r, s.physical n := by
  obtain ⟨t₁, t₂, t₃, t₄⟩ := in_table
  cases op with
  | noise l => simp [Op.steps]
  | H q => simpa [Op.steps, ScalerCore.Clifford.Op.physical, hadamard] using ⟨t₁, h⟩
  | S q => simpa [Op.steps, ScalerCore.Clifford.Op.physical, phase] using ⟨t₂, h⟩
  | CX a b => simpa [Op.steps, ScalerCore.Clifford.Op.physical, cx] using ⟨t₃, h⟩
  | CZ a b => simpa [Op.steps, ScalerCore.Clifford.Op.physical, cz] using ⟨t₄, h⟩
  | R q => simpa [Op.steps, ScalerCore.Clifford.Op.physical] using show q < n from h
  | M q i =>
    simp only [Op.steps, List.mem_append, List.mem_singleton]
    rintro s (hs | rfl)
    · rw [(List.mem_replicate.1 hs).2]; trivial
    · exact ⟨by simp [Product.distinct], by simpa using h.1⟩

theorem fault_physical {n : Nat} {a : Fault} (h : (∀ q ∈ a.x, q < n) ∧ ∀ q ∈ a.z, q < n) : ∀ s ∈ a.steps, s.physical n := by
  simp only [Fault.steps, List.mem_append, List.mem_map]
  rintro _ (⟨q, hq, rfl⟩ | ⟨q, hq, rfl⟩)
  · exact ⟨by simp [Product.distinct], by simpa using h.1 q hq⟩
  · exact ⟨by simp [Product.distinct], by simpa using h.2 q hq⟩

theorem after_steps {n : Nat} {op : Op} {p : Pos} (h : op.Fits n p.recs) :
    after (op.steps p.recs) p = { p with recs := op.results p.recs } := by
  cases op <;> first | rfl | skip
  rename_i q i
  have hi : p.recs + (i - p.recs) = i := by have := h.2; omega
  rw [Op.steps, after_append, after_pads, hi]; rfl

/-! ## The sum over all faults -/

theorem meanOf_eq {den : Nat} {f : PauliFrame → Rat} {s : PauliFrame} {none : Rat} {one : Fault → Rat} (h₀ : none = f s)
    {l : List Fault} (h : ∀ a ∈ l, one a = f (s.hit a)) (rest : Rat) : meanOf den none one l rest = oneOf den f s l rest := by
  induction l generalizing rest with
  | nil => rw [meanOf, oneOf, h₀]
  | cons a l ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    rw [meanOf, oneOf, h.1, ih h.2]

/-- If the results without noise are known as far as `A` looks at them, all probabilities follow from the frames. -/
theorem probability_eq {n den : Nat} {A B : (Nat → Bool) → Bool} {ideal_ : List Step}
    (known : ∀ m, mean n ideal_ (zeros n) (fun s _ => if A fun i => s i ^^ m i then 1 else 0) = if B m then 1 else 0)
    {ops : List Op} : ∀ {done : List Step} {s : PauliFrame} {m : Nat → Bool}, (∀ op ∈ done, op.physical n) → (after done).dets = 0 →
      Fits n ops (after done).recs → ideal done ++ quiet ops (after done).recs = ideal_ → Same s (run 0 done {} 0) m →
      probability n den A ops done m = outcome den (fun s => if B s.m then 1 else 0) ops s := by
  induction ops with
  | nil =>
    intro done s m hp hd _ hi same
    rw [quiet, List.append_nil] at hi
    rw [probability, outcome, ScalerCore.Clifford.mean_faults hp, hi, ← known, same.m]
    simp only [ScalerCore.Clifford.faults, hd, Bool.xor_assoc]
  | cons op ops ih =>
    intro done s m hp hd hf hi same
    obtain ⟨h₁, h₂⟩ := hf
    by_cases hn : ∃ l, op = .noise l
    · obtain ⟨l, rfl⟩ := hn
      rw [probability, outcome]
      refine meanOf_eq (ih hp hd h₂ hi same) (fun a ha => ?_) 1
      have hq := fault_physical (h₁ a ha)
      have hw : after (done ++ a.steps) = after done := by rw [after_append, after_faults (fault_steps a)]
      refine ih ?_ (by rw [hw, hd]) (by rw [hw]; exact h₂) ?_ ?_
      · intro op' h'
        rcases List.mem_append.1 h' with h' | h'
        · exact hp op' h'
        · exact hq op' h'
      · rw [hw, ideal_append, ideal_faults (fault_steps a), List.append_nil]; exact hi
      · rw [ScalerCore.Clifford.run_append]; exact hit_steps same a _
    · have e₁ : probability n den A (op :: ops) done m = probability n den A ops (done ++ op.steps (after done).recs) m := by
        cases op <;> first | rfl | exact absurd ⟨_, rfl⟩ hn
      have e₂ : outcome den (fun s => if B s.m then 1 else 0) (op :: ops) s =
          outcome den (fun s => if B s.m then 1 else 0) ops (op.spread s) := by
        cases op <;> first | rfl | exact absurd ⟨_, rfl⟩ hn
      have hw : after (done ++ op.steps (after done).recs) = { after done with recs := op.results (after done).recs } := by
        rw [after_append, after_steps h₁]
      rw [e₁, e₂]
      refine ih ?_ (by rw [hw]; exact hd) (by rw [hw]; exact h₂) ?_ ?_
      · intro op' h'
        rcases List.mem_append.1 h' with h' | h'
        · exact hp op' h'
        · exact steps_physical h₁ op' h'
      · rw [hw, ideal_append, ScalerCore.Clifford.ideal_eq (steps_ideal op _), List.append_assoc]; exact hi
      · rw [ScalerCore.Clifford.run_append]; exact spread_steps h₁ same

/-! ## The theorem -/

theorem odd_xor (s t : Nat → Bool) (l : List Nat) : odd (fun i => s i ^^ t i) l = (odd s l ^^ odd t l) := by
  induction l with
  | nil => rfl
  | cons i l ih => simp only [odd, List.foldr_cons] at ih ⊢; rw [ih]; ac_rfl

theorem parities_congr {s t : Nat → Bool} {sets : List (List Nat)} (h : ∀ l ∈ sets, odd s l = odd t l) :
    parities s sets = parities t sets := by
  induction sets with
  | nil => rfl
  | cons l sets ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    have := h.1
    simp only [odd] at this
    simp only [parities, this, ih h.2]

theorem quiet_ideal (ops : List Op) (r : Nat) : IsIdeal (quiet ops r) := by
  induction ops generalizing r with
  | nil => simp [quiet, IsIdeal]
  | cons op ops ih =>
    intro s hs
    rcases List.mem_append.1 hs with hs | hs
    · exact steps_ideal op r s hs
    · exact ih _ s hs

theorem quiet_physical {n : Nat} {ops : List Op} {r : Nat} (h : Fits n ops r) : ∀ s ∈ quiet ops r, s.physical n := by
  induction ops generalizing r with
  | nil => simp [quiet]
  | cons op ops ih =>
    intro s hs
    rcases List.mem_append.1 hs with hs | hs
    · exact steps_physical h.1 s hs
    · exact ih h.2 s hs

theorem quiet_after {n : Nat} {ops : List Op} {p : Pos} (h : Fits n ops p.recs) : (after (quiet ops p.recs) p).dets = p.dets := by
  induction ops generalizing p with
  | nil => rfl
  | cons op ops ih =>
    rw [quiet, after_append, after_steps h.1]
    exact ih (p := { p with recs := op.results p.recs }) h.2

/-- Some results are possible without noise. -/
theorem _root_.LerProof.Circuit.exists_possible (C : Circuit) {n : Nat} (fits : Fits n C.ops 0) : ∃ o, C.Possible n o := by
  have h := ScalerCore.Clifford.total_ne_zero 0 (quiet_physical fits) (fun _ => false) fun _ => false
  refine Classical.byContradiction fun no => h ?_
  have all : ∀ b ∈ ScalerCore.Clifford.branches 0 (quiet C.ops 0) {} ⟨fun _ => false, fun _ => false, zeros n⟩,
      ScalerCore.Clifford.norm n b.state = 0 := fun b hb => Classical.byContradiction fun hn => no ⟨_, b, hb, rfl, hn⟩
  generalize ScalerCore.Clifford.branches 0 (quiet C.ops 0) {} ⟨fun _ => false, fun _ => false, zeros n⟩ = l at all
  clear h no
  induction l with
  | nil => rfl
  | cons b l ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at all
    have := ih all.2
    simp only [ScalerCore.Clifford.weight, List.map_cons, List.sum_cons, all.1] at this ⊢
    rw [this]; rfl

theorem weight_known {n : Nat} {φ : (Nat → Bool) → (Nat → Bool) → Int} {v : Int} {l : List Branch}
    (h : ∀ b ∈ l, ScalerCore.Clifford.norm n b.state ≠ 0 → φ b.recs b.out = v) :
    ScalerCore.Clifford.weight n φ l = v * ScalerCore.Clifford.weight n (fun _ _ => 1) l := by
  induction l with
  | nil => simp [ScalerCore.Clifford.weight]
  | cons b l ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    have ih := ih h.2
    simp only [ScalerCore.Clifford.weight, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih, Int.mul_add, Int.one_mul]
    by_cases hb : ScalerCore.Clifford.norm n b.state = 0
    · simp [hb]
    · rw [h.1 hb]

/-- **Every event about detectors and observables has the probability that quantum mechanics gives.** The results are compared with
those of any run without noise. -/
theorem _root_.LerProof.Circuit.quantum_eq (C : Circuit) {n : Nat} (fits : Fits n C.ops 0) (fixed : C.Fixed n) {o : Nat → Bool}
    (possible : C.Possible n o) (E : Nat → Nat → Bool) :
    C.quantum n o E = C.expect fun d x => if E d x then 1 else 0 := by
  have key := probability_eq (n := n) (den := C.den) (ideal_ := quiet C.ops 0)
    (A := fun s => E (parities (fun i => s i ^^ o i) C.detectors) (parities (fun i => s i ^^ o i) C.observables))
    (B := fun m => E (parities m C.detectors) (parities m C.observables)) ?_ (ops := C.ops) (done := []) (s := .none)
    (m := fun _ => false) (by simp) rfl fits rfl ⟨rfl, rfl, rfl⟩
  · exact key
  · intro m
    have dets : (after (quiet C.ops 0)).dets = 0 := quiet_after (p := {}) fits
    simp only [mean, dets]
    rw [weight_known (v := if E (parities m C.detectors) (parities m C.observables) then 1 else 0)]
    · have total := ScalerCore.Clifford.total_ne_zero 0 (quiet_physical fits) (fun _ => false) fun _ => false
      have total : (ScalerCore.Clifford.weight n (fun _ _ => 1) (ScalerCore.Clifford.branches 0 (quiet C.ops 0) {}
        ⟨fun _ => false, fun _ => false, zeros n⟩) : Rat) ≠ 0 := by exact_mod_cast total
      split <;> simp [Rat.div_def, Rat.mul_inv_cancel _ total]
    · intro b hb h
      have same : ∀ l ∈ C.detectors ++ C.observables, odd (fun i => (b.recs i ^^ m i) ^^ o i) l = odd m l := by
        intro l hl
        have := fixed _ _ ⟨b, hb, rfl, h⟩ possible l hl
        rw [odd_xor, odd_xor, this]
        cases odd o l <;> cases odd m l <;> rfl
      have dets := parities_congr fun l hl => same l (List.mem_append_left _ hl)
      have obs := parities_congr fun l hl => same l (List.mem_append_right _ hl)
      show (if E (parities (fun i => (b.recs i ^^ m i) ^^ o i) C.detectors) (parities (fun i => (b.recs i ^^ m i) ^^ o i) C.observables) = true
        then (1 : Int) else 0) = _
      rw [dets, obs]

/-! ## The rates of a decoder

`d` are the detectors and `x` the observables. The decoder `D` always answers, and `A` may have no answer. -/

/-- The answer is not `x`. -/
theorem _root_.LerProof.Circuit.ler_eq (C : Circuit) (D : Nat → Nat) : C.ler D = C.expect fun d x => if D d != x then 1 else 0 := by
  rw [Circuit.ler, Circuit.expect]
  congr 1
  funext s
  by_cases h : D (parities s.m C.detectors) = parities s.m C.observables <;> simp [h]

/-- There is an answer, and it is not `x`. -/
theorem _root_.LerProof.Circuit.otherAnswer_eq (C : Circuit) (A : Nat → Option Nat) :
    C.otherAnswer A = C.expect fun d x => if (A d).any (· != x) then 1 else 0 := by
  rw [Circuit.otherAnswer, Circuit.expect]
  congr 1
  funext s
  cases A (parities s.m C.detectors) with
  | none => simp
  | some a => by_cases h : a = parities s.m C.observables <;> simp [h]

/-- There is no answer, or it is not `x`. -/
theorem _root_.LerProof.Circuit.noneOrOther_eq (C : Circuit) (A : Nat → Option Nat) :
    C.noneOrOther A = C.expect fun d x => if A d != some x then 1 else 0 := by
  rw [Circuit.noneOrOther, Circuit.expect]
  congr 1
  funext s
  by_cases h : A (parities s.m C.detectors) = some (parities s.m C.observables) <;> simp [h]

end LerProof.Born
