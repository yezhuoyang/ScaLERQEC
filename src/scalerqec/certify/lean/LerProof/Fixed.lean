import LerProof.Born
import LerProof.Bare
/-!
# Whether the detectors are fixed without noise

`Circuit.quantum_eq` is about circuits in which all runs without noise give the same detectors. `fixedOk` decides this with one
pass through the circuit, from its end to its start, and `fixed_of_ok` proves that the pass is right. The kernel can compute it for the
circuits of a certificate.

A measurement of `Z` leaves a state that `Z` does not change, and so does a reset. So a run without noise differs from another one
by such operators `Z`, at the places behind them and at the start (`ScalerCore.Clifford.known_all`). The pass keeps, for each qubit, which
detectors an `X` or a `Z` there flips from here on. None may see the `Z` behind a measurement, behind a reset, and at the start.
-/
namespace LerProof.Born

open ScalerCore.Clifford (Pos Frame Known after run step IsIdeal finalGroup nextGroup zErrors)
open ScalerCore.Clifford.Frame (ofX ofZ ofRec ofProduct keep)

/-! ## What the runs without noise have in common -/

/-- The difference changes none of these parities. -/
def Silent (sets : List (List Nat)) (f : Frame) : Prop := ∀ l ∈ sets, odd f.recs l = false

theorem Silent.xor {sets : List (List Nat)} {f g : Frame} (hf : Silent sets f) (hg : Silent sets g) : Silent sets (f ^^^ g) := by
  intro l hl
  rw [show (f ^^^ g).recs = fun i => f.recs i ^^ g.recs i from funext fun i => by simp, odd_xor, hf l hl, hg l hl]; rfl

theorem odd_none (l : List Nat) : odd (fun _ => false) l = false := by
  induction l with
  | nil => rfl
  | cons i l ih => simpa [odd] using ih

theorem Silent.zero (sets : List (List Nat)) : Silent sets 0 := fun l _ => odd_none l

theorem Silent.keep {sets : List (List Nat)} {f : Frame} (hf : Silent sets f) (b : Bool) : Silent sets (keep b f) := by
  cases b
  · simpa using Silent.zero sets
  · simpa using hf

/-- The place after an operation. -/
def _root_.LerProof.Op.next (op : Op) (p : Pos) : Pos := { p with recs := op.results p.recs }

/-- Nobody sees the `Z` behind a measurement or a reset. -/
def Unseen (sets : List (List Nat)) : List Op → Pos → Prop
  | [], _ => True
  | op :: ops, p =>
    (∀ q, op = .R q ∨ (∃ i, op = .M q i) → Silent sets (run 0 (quiet ops (op.next p).recs) (op.next p) (ofZ q))) ∧
      Unseen sets ops (op.next p)

theorem finalGroup_append (c c' : List Step) (p : Pos) (T : Frame → Prop) :
    finalGroup 0 (c ++ c') p T = finalGroup 0 c' (after c p) (finalGroup 0 c p T) := by
  induction c generalizing p T with
  | nil => rfl
  | cons op c ih => exact ih _ _

theorem group_pads (k : Nat) (p : Pos) {T : Frame → Prop} {f : Frame}
    (h : finalGroup 0 (List.replicate k (.pad false)) p T f) : T f := by
  induction k generalizing p T with
  | zero => exact h
  | succ k ih =>
    obtain ⟨g, hg, e, rfl⟩ := ih _ h
    cases e <;> simpa [step, ScalerCore.Clifford.Op.gauge, ofProduct] using hg

theorem ofProduct_z (q : Nat) : ofProduct [⟨q, false, true⟩] = ofZ q := by simp [ofProduct, ScalerCore.Clifford.Frame.ofFactor]

theorem steps_group {op : Op} {p : Pos} {T : Frame → Prop} {f : Frame} (h : finalGroup 0 (op.steps p.recs) p T f) :
    ∃ g, T g ∧ ∃ e q, f = run 0 (op.steps p.recs) p g ^^^ keep e (ofZ q) ∧ (e = true → op = .R q ∨ ∃ i, op = .M q i) := by
  cases op with
  | noise l => exact ⟨f, h, false, 0, by simp [Op.steps, run], by simp⟩
  | R q =>
    obtain ⟨g, hg, e, rfl⟩ := h
    exact ⟨g, hg, e, q, by simp [Op.steps, run, ScalerCore.Clifford.Op.gauge, ofProduct_z], fun _ => .inl rfl⟩
  | M q i =>
    rw [Op.steps, finalGroup_append] at h
    obtain ⟨g, hg, e, rfl⟩ := h
    refine ⟨g, group_pads _ _ hg, e, q, ?_, fun _ => .inr ⟨i, rfl⟩⟩
    rw [Op.steps, ScalerCore.Clifford.run_append, run_pads]
    simp [run, ScalerCore.Clifford.Op.gauge, ofProduct_z]
  | _ =>
    obtain ⟨g, hg, e, rfl⟩ := h
    exact ⟨g, hg, false, 0, by cases e <;> simp [Op.steps, run, ScalerCore.Clifford.Op.gauge, ofProduct], by simp⟩

theorem run_cons {n : Nat} {op : Op} {p : Pos} (h : op.Fits n p.recs) (ops : List Op) (f : Frame) :
    run 0 (quiet (op :: ops) p.recs) p f = run 0 (quiet ops (op.next p).recs) (op.next p) (run 0 (op.steps p.recs) p f) := by
  rw [quiet, ScalerCore.Clifford.run_append, after_steps h]; rfl

theorem final_silent {n : Nat} {sets : List (List Nat)} {ops : List Op} : ∀ {p : Pos} {T : Frame → Prop}, Fits n ops p.recs →
    Unseen sets ops p → (∀ f, T f → Silent sets (run 0 (quiet ops p.recs) p f)) →
    ∀ f, finalGroup 0 (quiet ops p.recs) p T f → Silent sets f := by
  induction ops with
  | nil => intro p T _ _ hT f hf; exact hT f hf
  | cons op ops ih =>
    intro p T fits hu hT f hf
    rw [quiet, finalGroup_append, after_steps fits.1] at hf
    refine ih (p := op.next p) fits.2 hu.2 ?_ f hf
    intro f hf
    obtain ⟨g, hg, e, q, rfl, he⟩ := steps_group hf
    have h₁ := hT g hg
    rw [run_cons fits.1] at h₁
    rw [ScalerCore.Clifford.run_xor 0 (quiet_ideal _ _), ScalerCore.Clifford.run_keep 0 (quiet_ideal _ _)]
    refine h₁.xor ?_
    cases e
    · simpa using Silent.zero sets
    · simpa using hu.1 q (he rfl)

theorem silent_zErrors {sets : List (List Nat)} {c : List Step} (h : IsIdeal c) {n : Nat}
    (hq : ∀ q < n, Silent sets (run 0 c {} (ofZ q))) : ∀ f, zErrors n f → Silent sets (run 0 c {} f) := by
  induction n with
  | zero =>
    intro f hf
    have : f = 0 := by
      apply Frame.ext
      · exact hf.1
      · funext q; exact hf.2.2.2 q (Nat.zero_le q)
      · exact hf.2.1
      · exact hf.2.2.1
    rw [this, ScalerCore.Clifford.run_zero 0 h]; exact Silent.zero sets
  | succ n ih =>
    intro f hf
    have e : f = { f with z := ScalerCore.Clifford.put f.z n false } ^^^ keep (f.z n) (ofZ n) := by
      apply Frame.ext <;> funext q <;> simp [ScalerCore.Clifford.put]
      by_cases hq : q = n <;> simp [hq]
    rw [e, ScalerCore.Clifford.run_xor 0 h, ScalerCore.Clifford.run_keep 0 h]
    refine (ih (fun q hq' => hq q (by omega)) { f with z := ScalerCore.Clifford.put f.z n false }
      ⟨hf.1, hf.2.1, hf.2.2.1, fun q hq' => ?_⟩).xor ((hq n (by omega)).keep _)
    simp only [ScalerCore.Clifford.put]; split
    · rfl
    · exact hf.2.2.2 q (by omega)

/-- If nobody sees such a `Z`, all runs without noise give the same detectors. -/
theorem fixed_of_unseen {C : Circuit} {n : Nat} (fits : Fits n C.ops 0)
    (start : ∀ q < n, Silent (C.detectors ++ C.observables) (run 0 (quiet C.ops 0) {} (ofZ q)))
    (unseen : Unseen (C.detectors ++ C.observables) C.ops {}) : C.Fixed n := by
  rintro _ _ ⟨b, hb, rfl, h⟩ ⟨b', hb', rfl, h'⟩ l hl
  obtain ⟨f, hf, hs⟩ := ScalerCore.Clifford.known_all 0 (quiet_ideal C.ops 0) (quiet_physical fits) {}
    (ScalerCore.Clifford.known_start n _ rfl) hb hb' h h'
  have := final_silent (p := {}) fits unseen (silent_zErrors (quiet_ideal _ _) start) f hf l hl
  rw [hs.recs, odd_xor, this, Bool.xor_false]

/-! ## Sets of detectors as numbers -/

/-- Bit `k` is for the set number `k`. -/
theorem parities_bit (s : Nat → Bool) (sets : List (List Nat)) (k : Nat) : (parities s sets).testBit k = odd s (sets.getD k []) := by
  induction sets generalizing k with
  | nil => simp [parities, odd]
  | cons l sets ih =>
    cases k with
    | zero =>
      simp only [parities, Nat.testBit_zero, List.getD_cons_zero, odd]
      split <;> rename_i h <;> simp_all [Nat.add_mod]
    | succ k =>
      rw [Nat.testBit_succ, List.getD_cons_succ, ← ih]
      congr 1
      simp only [parities]
      split <;> omega

/-- The set of qubit `q`, in a number with `K` bits for each qubit. `low` is `2 ^ K - 1`. -/
def lane (K low x q : Nat) : Nat := Nat.land (Nat.shiftRight x (Nat.mul K q)) low

/-- Add the set `v` to that of qubit `q`. -/
def mix (K x q v : Nat) : Nat := Nat.xor x (Nat.shiftLeft v (Nat.mul K q))

theorem lane_bit (K x q k : Nat) : (lane K (2 ^ K - 1) x q).testBit k = (decide (k < K) && x.testBit (K * q + k)) := by
  show ((x >>> (K * q)) &&& (2 ^ K - 1)).testBit k = _
  rw [Nat.testBit_and, Nat.testBit_two_pow_sub_one, Nat.testBit_shiftRight, Bool.and_comm]

theorem lane_mix {K v : Nat} (hv : v < 2 ^ K) (x q r : Nat) :
    lane K (2 ^ K - 1) (mix K x q v) r = if r = q then lane K (2 ^ K - 1) x q ^^^ v else lane K (2 ^ K - 1) x r := by
  apply Nat.eq_of_testBit_eq
  intro k
  rw [lane_bit, show mix K x q v = x ^^^ v <<< (K * q) from rfl, Nat.testBit_xor, Nat.testBit_shiftLeft]
  by_cases hk : k < K
  · by_cases h : r = q
    · subst h
      rw [if_pos rfl, Nat.testBit_xor, lane_bit]
      simp [hk]
    · rw [if_neg h, lane_bit]
      have : (decide (K * r + k ≥ K * q) && v.testBit (K * r + k - K * q)) = false := by
        rcases Nat.lt_or_gt_of_ne h with h | h
        · have : K * (r + 1) ≤ K * q := Nat.mul_le_mul_left K h
          rw [Nat.mul_add] at this
          simp; omega
        · have : K * (q + 1) ≤ K * r := Nat.mul_le_mul_left K h
          rw [Nat.mul_add] at this
          rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hv (Nat.pow_le_pow_right (by decide) (by omega))), Bool.and_false]
      rw [this, Bool.xor_false]
  · have h₁ : (lane K (2 ^ K - 1) x q ^^^ v).testBit k = false := by
      rw [Nat.testBit_xor, lane_bit, Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hv (Nat.pow_le_pow_right (by decide) (by omega)))]
      simp [hk]
    split
    · rw [h₁]; simp [hk]
    · rw [lane_bit]; simp [hk]

theorem lane_lt (K x q : Nat) : lane K (2 ^ K - 1) x q < 2 ^ K := by
  have : lane K (2 ^ K - 1) x q ≤ 2 ^ K - 1 := Nat.and_le_right
  have := Nat.two_pow_pos K
  omega

theorem lane_zero (K q : Nat) : lane K (2 ^ K - 1) 0 q = 0 := by
  apply Nat.eq_of_testBit_eq; intro k; rw [lane_bit]; simp

/-- For each result, the sets that contain it, from set number `j` on. -/
def table (K : Nat) : List (List Nat) → Nat → Nat
  | [], _ => 0
  | l :: sets, j => l.foldr (fun i t => mix K t i (Nat.pow 2 j)) (table K sets (Nat.succ j))

theorem table_list {K j : Nat} (hj : j < K) (l : List Nat) (t i k : Nat) :
    (lane K (2 ^ K - 1) (l.foldr (fun i t => mix K t i (Nat.pow 2 j)) t) i).testBit k =
      ((lane K (2 ^ K - 1) t i).testBit k ^^ (decide (k = j) && odd (ofRec i).recs l)) := by
  induction l with
  | nil => simp [odd]
  | cons a l ih =>
    rw [List.foldr_cons, lane_mix (show Nat.pow 2 j < 2 ^ K from Nat.pow_lt_pow_right (by decide) hj)]
    have e : odd (ofRec i).recs (a :: l) = (decide (a = i) ^^ odd (ofRec i).recs l) := by
      simp [odd]
    rw [e]
    by_cases h : i = a
    · subst h
      rw [if_pos rfl, Nat.testBit_xor, ih, show Nat.pow 2 j = 2 ^ j from rfl, Nat.testBit_two_pow]
      by_cases hk : k = j
      · subst hk; simp
      · simp [hk, Ne.symm hk]
    · rw [if_neg h, ih, show decide (a = i) = false from decide_eq_false (Ne.symm h), Bool.false_xor]

theorem table_eq {K : Nat} {sets : List (List Nat)} (h : sets.length ≤ K) (i : Nat) :
    lane K (2 ^ K - 1) (table K sets 0) i = parities (ofRec i).recs sets := by
  suffices ∀ j k, sets.length + j ≤ K → (lane K (2 ^ K - 1) (table K sets j) i).testBit k =
      (decide (j ≤ k) && odd (ofRec i).recs (sets.getD (k - j) [])) by
    apply Nat.eq_of_testBit_eq
    intro k
    rw [this 0 k h, parities_bit]; simp
  clear h
  induction sets with
  | nil => intro j k _; rw [table, lane_zero]; simp [odd]
  | cons l sets ih =>
    intro j k h
    rw [List.length_cons] at h
    rw [table, table_list (by omega), ih (Nat.succ j) k (by omega)]
    rcases Nat.lt_trichotomy k j with hk | hk | hk
    · simp [show ¬ j ≤ k by omega, show ¬ Nat.succ j ≤ k by omega, show k ≠ j by omega]
    · subst hk; simp [show ¬ k + 1 ≤ k by omega]
    · obtain ⟨d, rfl⟩ : ∃ d, k = j + 1 + d := ⟨k - (j + 1), by omega⟩
      rw [show j + 1 + d - Nat.succ j = d by omega, show j + 1 + d - j = d + 1 by omega, List.getD_cons_succ]
      simp [show j + 1 ≤ j + 1 + d by omega, show j ≤ j + 1 + d by omega, show ¬ j + 1 + d = j by omega]

/-! ## The pass -/

section
variable (K low R : Nat)

/-- One operation, backwards. `X` and `Z` have, for each qubit, the detectors that an `X` or a `Z` behind the operation flips, and `R`
has them for each result. `k` goes on with these sets before the operation. -/
noncomputable def back (op : Op) (k : Nat → Nat → Bool) (X Z : Nat) : Bool :=
  Op.rec
    (fun q => k (mix K X q (Nat.xor (lane K low X q) (lane K low Z q))) (mix K Z q (Nat.xor (lane K low X q) (lane K low Z q))))
    (fun q => k (mix K X q (lane K low Z q)) Z)
    (fun a b => k (mix K X a (lane K low X b)) (mix K Z b (lane K low Z a)))
    (fun a b => k (mix K (mix K X a (lane K low Z b)) b (lane K low Z a)) Z)
    (fun q => if! (Nat.beq (lane K low Z q) 0) then (k (mix K X q (lane K low X q)) Z) else false)
    (fun q i => if! (Nat.beq (lane K low Z q) 0) then (k (mix K X q (lane K low R i)) Z) else false)
    (fun _ => k X Z) op

/-- All operations. The numbers are evaluated at each of them. -/
noncomputable def pass (ops : List Op) : (Nat → Nat → Bool) → Bool :=
  List.rec (fun k => k 0 0)
    (fun op _ ih k => ih (back K low R op fun X Z =>
      if! (Nat.ble 0 X) then (if! (Nat.ble 0 Z) then (k X Z) else false) else false)) ops

end

noncomputable def allBelow (n : Nat) (l : List Nat) : Bool := List.rec true (fun q _ ih => if! (Nat.blt q n) then ih else false) l

noncomputable def faultsBelow (n : Nat) (l : List Fault) : Bool :=
  List.rec true (fun a _ ih => if! (allBelow n a.x) then (if! (allBelow n a.z) then ih else false) else false) l

/-- `Fits`. -/
noncomputable def fitsOk (n : Nat) (ops : List Op) : Nat → Bool :=
  List.rec (fun _ => true)
    (fun op _ ih r => Op.rec
      (fun q => if! (Nat.blt q n) then (ih r) else false)
      (fun q => if! (Nat.blt q n) then (ih r) else false)
      (fun a b => if! (Nat.beq a b) then false else (if! (Nat.blt a n) then (if! (Nat.blt b n) then (ih r) else false) else false))
      (fun a b => if! (Nat.beq a b) then false else (if! (Nat.blt a n) then (if! (Nat.blt b n) then (ih r) else false) else false))
      (fun q => if! (Nat.blt q n) then (ih r) else false)
      (fun q i => if! (Nat.blt q n) then (if! (Nat.ble r i) then (ih (Nat.succ i)) else false) else false)
      (fun faults => if! (faultsBelow n faults) then (ih r) else false)
      op) ops

/-- The circuit fits on `n` qubits, and its detectors are fixed without noise. -/
noncomputable def _root_.LerProof.Circuit.fixedOk (C : Circuit) (n : Nat) : Bool :=
  if! (fitsOk n C.ops 0) then
    (pass (C.detectors ++ C.observables).length (Nat.sub (Nat.pow 2 (C.detectors ++ C.observables).length) 1)
      (table (C.detectors ++ C.observables).length (C.detectors ++ C.observables) 0) C.ops fun _ Z => Nat.beq Z 0) else false

/-! ## The pass is right -/

theorem both {a b : Bool} : (if! a then b else false : Bool) = true ↔ a = true ∧ b = true := by cases a <;> simp

theorem blt_iff {a b : Nat} : Nat.blt a b = true ↔ a < b := by rw [Nat.blt_eq]

theorem not_both {a b : Bool} : (if! a then false else b : Bool) = true ↔ a = false ∧ b = true := by cases a <;> simp

theorem allBelow_iff {n : Nat} {l : List Nat} : allBelow n l = true ↔ ∀ q ∈ l, q < n := by
  induction l with
  | nil => simp [allBelow]
  | cons q l ih =>
    rw [show allBelow n (q :: l) = (if! (Nat.blt q n) then (allBelow n l) else false : Bool) from rfl, both, ih, blt_iff]
    simp

theorem faultsBelow_iff {n : Nat} {l : List Fault} :
    faultsBelow n l = true ↔ ∀ a ∈ l, (∀ q ∈ a.x, q < n) ∧ ∀ q ∈ a.z, q < n := by
  induction l with
  | nil => simp [faultsBelow]
  | cons a l ih =>
    rw [show faultsBelow n (a :: l) = (if! (allBelow n a.x) then (if! (allBelow n a.z) then (faultsBelow n l) else false) else false : Bool)
      from rfl, both, both, ih, allBelow_iff, allBelow_iff]
    simp [and_assoc]

theorem fits_of_ok {n : Nat} {ops : List Op} {r : Nat} (h : fitsOk n ops r = true) : Fits n ops r := by
  induction ops generalizing r with
  | nil => trivial
  | cons op ops ih =>
    cases op with
    | H q => obtain ⟨h₁, h₂⟩ := both.1 h; exact ⟨blt_iff.1 h₁, ih h₂⟩
    | S q => obtain ⟨h₁, h₂⟩ := both.1 h; exact ⟨blt_iff.1 h₁, ih h₂⟩
    | R q => obtain ⟨h₁, h₂⟩ := both.1 h; exact ⟨blt_iff.1 h₁, ih h₂⟩
    | CX a b =>
      obtain ⟨h₀, h⟩ := not_both.1 h
      obtain ⟨h₁, h⟩ := both.1 h
      obtain ⟨h₂, h⟩ := both.1 h
      exact ⟨⟨Nat.ne_of_beq_eq_false h₀, blt_iff.1 h₁, blt_iff.1 h₂⟩, ih h⟩
    | CZ a b =>
      obtain ⟨h₀, h⟩ := not_both.1 h
      obtain ⟨h₁, h⟩ := both.1 h
      obtain ⟨h₂, h⟩ := both.1 h
      exact ⟨⟨Nat.ne_of_beq_eq_false h₀, blt_iff.1 h₁, blt_iff.1 h₂⟩, ih h⟩
    | M q i =>
      obtain ⟨h₁, h⟩ := both.1 h
      obtain ⟨h₂, h⟩ := both.1 h
      exact ⟨⟨blt_iff.1 h₁, Nat.le_of_ble_eq_true h₂⟩, ih h⟩
    | noise faults =>
      obtain ⟨h₁, h⟩ := both.1 h
      exact ⟨faultsBelow_iff.1 h₁, ih h⟩

/-- The sets that a difference flips. -/
def flipped (sets : List (List Nat)) (f : Frame) : Nat := parities f.recs sets

theorem flipped_xor (sets : List (List Nat)) (f g : Frame) : flipped sets (f ^^^ g) = flipped sets f ^^^ flipped sets g := by
  apply Nat.eq_of_testBit_eq
  intro k
  rw [Nat.testBit_xor, flipped, flipped, flipped, parities_bit, parities_bit, parities_bit, ← odd_xor]
  rfl

theorem flipped_silent {sets : List (List Nat)} {f : Frame} (h : flipped sets f = 0) : Silent sets f := by
  intro l hl
  obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hl
  have := parities_bit f.recs sets k
  rw [show parities f.recs sets = 0 from h, Nat.zero_testBit] at this
  simpa [hk] using this.symm

theorem flipped_none (sets : List (List Nat)) {f : Frame} (h : f.recs = fun _ => false) : flipped sets f = 0 := by
  apply Nat.eq_of_testBit_eq
  intro k
  rw [flipped, parities_bit, h, odd_none, Nat.zero_testBit]

/-- What an operation makes of an `X` before it. -/
def _root_.LerProof.Op.imageX (r : Nat) : Op → Frame
  | .H q => if r = q then ofZ q else ofX r
  | .S q => if r = q then ofX q ^^^ ofZ q else ofX r
  | .CX a b => if r = a then ofX a ^^^ ofX b else ofX r
  | .CZ a b => if r = b then ofX b ^^^ ofZ a else if r = a then ofX a ^^^ ofZ b else ofX r
  | .R q => if r = q then 0 else ofX r
  | .M q i => if r = q then ofX q ^^^ ofRec i else ofX r
  | .noise _ => ofX r

/-- What an operation makes of a `Z` before it. -/
def _root_.LerProof.Op.imageZ (r : Nat) : Op → Frame
  | .H q => if r = q then ofX q else ofZ r
  | .CX a b => if r = b then ofZ b ^^^ ofZ a else ofZ r
  | .R q => if r = q then 0 else ofZ r
  | _ => ofZ r

theorem run_one (op : Step) (p : Pos) (f : Frame) : run 0 [op] p f = step 0 op p f := rfl

theorem steps_images {n : Nat} {op : Op} {p : Pos} (h : op.Fits n p.recs) (r : Nat) :
    run 0 (op.steps p.recs) p (ofX r) = op.imageX r ∧ run 0 (op.steps p.recs) p (ofZ r) = op.imageZ r := by
  cases op with
  | noise l => exact ⟨rfl, rfl⟩
  | H q =>
    simp only [Op.steps, run_one, ScalerCore.Clifford.step_gate1, Op.imageX, Op.imageZ]
    constructor <;> split <;> simp [hadamard, Nat.testBit]
  | S q =>
    simp only [Op.steps, run_one, ScalerCore.Clifford.step_gate1, Op.imageX, Op.imageZ]
    refine ⟨?_, ?_⟩
    · split <;> simp [phase, Nat.testBit]
    · split
      · next e => subst e; simp [phase, Nat.testBit]
      · rfl
  | CX a b =>
    have hab : a ≠ b := h.1
    simp only [Op.steps, run_one, ScalerCore.Clifford.step_gate2 0 cx hab, Op.imageX, Op.imageZ]
    constructor <;> by_cases ha : r = a <;> by_cases hb : r = b <;>
      simp_all [cx, Nat.testBit, ScalerCore.Clifford.ofNibble, ScalerCore.Clifford.Frame.xor_comm]
  | CZ a b =>
    have hab : a ≠ b := h.1
    simp only [Op.steps, run_one, ScalerCore.Clifford.step_gate2 0 cz hab, Op.imageX, Op.imageZ]
    constructor <;> by_cases ha : r = a <;> by_cases hb : r = b <;>
      simp_all [cz, Nat.testBit, ScalerCore.Clifford.ofNibble, ScalerCore.Clifford.Frame.xor_comm]
  | R q =>
    simp only [Op.steps, run_one, ScalerCore.Clifford.step_reset, Op.imageX, Op.imageZ]
    exact ⟨trivial, trivial⟩
  | M q i =>
    have hi : p.recs + (i - p.recs) = i := by have := h.2; omega
    simp only [Op.steps, ScalerCore.Clifford.run_append, run_pads, after_pads, run_one, step, hi, Op.imageX, Op.imageZ]
    constructor
    · by_cases e : r = q
      · subst e; simp [ScalerCore.Clifford.Product.anti]
      · simp [ScalerCore.Clifford.Product.anti, e, Ne.symm e]
    · simp [ScalerCore.Clifford.Product.anti]

/-- Nothing happens to an inverted result. -/
theorem steps_result (op : Op) (r : Nat) (p : Pos) (i : Nat) : run 0 (op.steps r) p (ofRec i) = ofRec i := by
  cases op with
  | noise l => rfl
  | M q j =>
    rw [Op.steps, ScalerCore.Clifford.run_append, run_pads, run_one, ScalerCore.Clifford.step_noPauli 0 rfl _ _ rfl rfl]
    simp
  | _ => rw [Op.steps, run_one, ScalerCore.Clifford.step_noPauli 0 rfl _ _ rfl rfl]; simp

theorem quiet_result (ops : List Op) (r : Nat) (p : Pos) (i : Nat) : run 0 (quiet ops r) p (ofRec i) = ofRec i := by
  induction ops generalizing r p with
  | nil => rfl
  | cons op ops ih => rw [quiet, ScalerCore.Clifford.run_append, steps_result, ih]

/-- `X` and `Z` have the sets that an error at the place `p` flips, for each qubit. -/
structure Sees (K : Nat) (sets : List (List Nat)) (ops : List Op) (p : Pos) (X Z : Nat) : Prop where
  x : ∀ q, lane K (2 ^ K - 1) X q = flipped sets (run 0 (quiet ops p.recs) p (ofX q))
  z : ∀ q, lane K (2 ^ K - 1) Z q = flipped sets (run 0 (quiet ops p.recs) p (ofZ q))

theorem sees_cons {n K : Nat} {sets : List (List Nat)} (hK : sets.length ≤ K) {op : Op} {ops : List Op} {p : Pos}
    (h : op.Fits n p.recs) {X Z : Nat} (sees : Sees K sets ops (op.next p) X Z) {k : Nat → Nat → Bool}
    (hb : back K (2 ^ K - 1) (table K sets 0) op k X Z = true) :
    ∃ X' Z', Sees K sets (op :: ops) p X' Z' ∧ k X' Z' = true ∧
      ∀ q, op = .R q ∨ (∃ i, op = .M q i) → flipped sets (run 0 (quiet ops (op.next p).recs) (op.next p) (ofZ q)) = 0 := by
  have hx r := sees.x r
  have hz r := sees.z r
  have image (f g : Frame) : flipped sets (run 0 (quiet ops (op.next p).recs) (op.next p) (f ^^^ g)) =
      flipped sets (run 0 (quiet ops (op.next p).recs) (op.next p) f) ^^^
        flipped sets (run 0 (quiet ops (op.next p).recs) (op.next p) g) := by
    rw [ScalerCore.Clifford.run_xor 0 (quiet_ideal _ _), flipped_xor]
  have none : flipped sets (run 0 (quiet ops (op.next p).recs) (op.next p) 0) = 0 := by
    rw [ScalerCore.Clifford.run_zero 0 (quiet_ideal _ _)]; exact flipped_none sets rfl
  have mk {X' Z' : Nat} (h₁ : ∀ r, lane K (2 ^ K - 1) X' r = flipped sets (run 0 (quiet ops (op.next p).recs) (op.next p) (op.imageX r)))
      (h₂ : ∀ r, lane K (2 ^ K - 1) Z' r = flipped sets (run 0 (quiet ops (op.next p).recs) (op.next p) (op.imageZ r))) :
      Sees K sets (op :: ops) p X' Z' :=
    ⟨fun r => by rw [run_cons h, (steps_images h r).1, h₁], fun r => by rw [run_cons h, (steps_images h r).2, h₂]⟩
  have lt := lane_lt K
  cases op with
  | noise l => exact ⟨X, Z, mk hx hz, hb, by simp⟩
  | H q =>
    refine ⟨_, _, mk (fun r => ?_) (fun r => ?_), hb, by simp⟩
    all_goals
      rw [lane_mix (show Nat.xor _ _ < 2 ^ K from Nat.xor_lt_two_pow (lt _ _) (lt _ _))]
      by_cases e : r = q
      · subst e
        simp only [if_true, Op.imageX, Op.imageZ, ← hx, ← hz]
        apply Nat.eq_of_testBit_eq; intro j
        simp only [Nat.testBit_xor, show ∀ a b, Nat.xor a b = a ^^^ b from fun _ _ => rfl]
        cases Nat.testBit (lane K (2 ^ K - 1) X r) j <;> cases Nat.testBit (lane K (2 ^ K - 1) Z r) j <;> rfl
      · simp only [if_neg e, Op.imageX, Op.imageZ, hx, hz]
  | S q =>
    refine ⟨_, _, mk (fun r => ?_) hz, hb, by simp⟩
    rw [lane_mix (lt _ _)]
    by_cases e : r = q
    · subst e; simp only [if_true, Op.imageX, image, hx, hz]
    · simp only [if_neg e, Op.imageX, hx]
  | CX a b =>
    refine ⟨_, _, mk (fun r => ?_) (fun r => ?_), hb, by simp⟩
    · rw [lane_mix (lt _ _)]
      by_cases e : r = a
      · subst e; simp only [if_true, Op.imageX, image, hx]
      · simp only [if_neg e, Op.imageX, hx]
    · rw [lane_mix (lt _ _)]
      by_cases e : r = b
      · subst e; simp only [if_true, Op.imageZ, image, hz]
      · simp only [if_neg e, Op.imageZ, hz]
  | CZ a b =>
    have hab : a ≠ b := h.1
    refine ⟨_, _, mk (fun r => ?_) hz, hb, by simp⟩
    rw [lane_mix (lt _ _), lane_mix (lt _ _), lane_mix (lt _ _)]
    by_cases e : r = b
    · subst e; simp only [if_true, if_neg hab.symm, Op.imageX, image, hx, hz]
    · by_cases e' : r = a
      · subst e'; simp only [if_neg e, if_true, Op.imageX, image, hx, hz]
      · simp only [if_neg e, if_neg e', Op.imageX, hx]
  | R q =>
    obtain ⟨h₀, hb⟩ := both.1 hb
    have h₀ : lane K (2 ^ K - 1) Z q = 0 := Nat.eq_of_beq_eq_true h₀
    refine ⟨_, _, mk (fun r => ?_) (fun r => ?_), hb, ?_⟩
    · rw [lane_mix (lt _ _)]
      by_cases e : r = q
      · subst e; simp only [if_true, Op.imageX, none, Nat.xor_self]
      · simp only [if_neg e, Op.imageX, hx]
    · by_cases e : r = q
      · subst e; simp only [if_true, Op.imageZ, none, h₀]
      · simp only [if_neg e, Op.imageZ, hz]
    · rintro r (e | ⟨i, e⟩)
      · cases e; rw [← hz, h₀]
      · cases e
  | M q i =>
    obtain ⟨h₀, hb⟩ := both.1 hb
    have h₀ : lane K (2 ^ K - 1) Z q = 0 := Nat.eq_of_beq_eq_true h₀
    refine ⟨_, _, mk (fun r => ?_) hz, hb, ?_⟩
    · rw [lane_mix (lt _ _), table_eq hK]
      by_cases e : r = q
      · subst e
        simp only [if_true, Op.imageX, image, hx]
        rw [quiet_result]; rfl
      · simp only [if_neg e, Op.imageX, hx]
    · rintro r (e | ⟨i, e⟩)
      · cases e
      · cases e; rw [← hz, h₀]

theorem pass_sound {n K : Nat} {sets : List (List Nat)} (hK : sets.length ≤ K) {ops : List Op} :
    ∀ {p : Pos} {k : Nat → Nat → Bool}, Fits n ops p.recs → pass K (2 ^ K - 1) (table K sets 0) ops k = true →
      ∃ X Z, Sees K sets ops p X Z ∧ Unseen sets ops p ∧ k X Z = true := by
  induction ops with
  | nil =>
    intro p k _ h
    exact ⟨0, 0, ⟨fun q => by rw [lane_zero]; exact (flipped_none sets rfl).symm,
      fun q => by rw [lane_zero]; exact (flipped_none sets rfl).symm⟩, trivial, h⟩
  | cons op ops ih =>
    intro p k fits h
    obtain ⟨X, Z, sees, unseen, hb⟩ := ih (p := op.next p) fits.2 h
    obtain ⟨X', Z', sees', hk, h₀⟩ := sees_cons hK fits.1 sees hb
    have hk : k X' Z' = true := by
      revert hk
      cases k X' Z' <;> cases Nat.ble 0 X' <;> cases Nat.ble 0 Z' <;> simp
    exact ⟨X', Z', sees', ⟨fun q hq => flipped_silent (h₀ q hq), unseen⟩, hk⟩

/-- **The pass decides that the detectors are fixed without noise.** -/
theorem _root_.LerProof.Circuit.fixed_of_ok {C : Circuit} {n : Nat} (h : C.fixedOk n = true) : Fits n C.ops 0 ∧ C.Fixed n := by
  obtain ⟨h₁, h⟩ := both.1 h
  have fits := fits_of_ok h₁
  obtain ⟨X, Z, sees, unseen, h⟩ := pass_sound (Nat.le_refl _) (p := {}) fits h
  refine ⟨fits, fixed_of_unseen fits (fun q _ => flipped_silent ?_) unseen⟩
  have := sees.z q
  rw [show Z = 0 from Nat.eq_of_beq_eq_true h, lane_zero] at this
  exact this.symm

/-- **Each event about detectors and observables has the probability of quantum mechanics**, if the pass accepts the circuit. -/
theorem _root_.LerProof.Circuit.born {C : Circuit} {n : Nat} (h : C.fixedOk n = true) :
    (∃ o, C.Possible n o) ∧ ∀ o, C.Possible n o → ∀ E, C.quantum n o E = C.expect fun d x => if E d x then 1 else 0 :=
  have ⟨fits, fixed⟩ := C.fixed_of_ok h
  ⟨C.exists_possible fits, fun _ possible => C.quantum_eq fits fixed possible⟩

end LerProof.Born
