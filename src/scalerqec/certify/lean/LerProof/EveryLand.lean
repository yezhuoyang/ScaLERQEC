import LerProof.EveryGoals
/-!
# The tables of the arcs

A table has one row for each distance: how likely it is, for the prices `fees / den`, that an arc loses at most `L - 1`, `L`, `L + 1`, …  `places` is the program for the arcs between two
places of a curve, `shores` the one for the arcs from a place to a side.  `places_spec` and `shores_spec` say that each number of the table is at least as large as the sum over the
list `arcs`.
-/
namespace LerProof.Memory
open DecoderProof

variable {W : Weights} {d r : Nat}

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-! ## One row -/

/-- `n` digits of `X` from the position `p` on. -/
noncomputable def cutOut (b n X p : Nat) : Nat := Nat.land (Nat.shiftRight X (Nat.mul b p)) (Nat.sub (2 ^ (b * n)) 1)

theorem cutOut_dig (b n X p : Nat) {j : Nat} (hj : j < n) : dig (2 ^ b) (cutOut b n X p) j = dig (2 ^ b) X (p + j) := by
  show dig (2 ^ b) (X >>> (b * p) &&& (2 ^ (b * n) - 1)) j = _
  rw [Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow, Nat.pow_mul, Nat.pow_mul]
  have := dig_dig (E := 2 ^ b) (len := n) (X / (2 ^ b) ^ p) 0 hj
  rw [Nat.mul_zero, Nat.zero_add, dig_shift] at this
  rw [Nat.add_comm, ← this]
  congr 1
  rw [dig, Nat.pow_zero, Nat.div_one]

theorem cutOut_lt (b n X p : Nat) : cutOut b n X p < (2 ^ b) ^ n := by
  show X >>> (b * p) &&& (2 ^ (b * n) - 1) < _
  rw [Nat.and_two_pow_sub_one_eq_mod, ← Nat.pow_mul]; exact Nat.mod_lt _ (Nat.two_pow_pos _)

/-- The digits of `R` and of `t` together are not larger than those of `A`. -/
noncomputable def rowFits (b n R t A : Nat) : Bool := slight (high b n (b - 2)) R && slight (high b n (b - 2)) t && under (high b n (b - 1)) (Nat.add R t) A

theorem rowFits_spec {b n R t A : Nat} (hb : 2 ≤ b) (hR : R < (2 ^ b) ^ n) (ht : t < (2 ^ b) ^ n) (hA : A < (2 ^ b) ^ n) (h : rowFits b n R t A = true) (j : Nat) :
    dig (2 ^ b) R j + dig (2 ^ b) t j ≤ dig (2 ^ b) A j := by
  simp only [rowFits, Bool.and_eq_true] at h
  obtain ⟨⟨h₁, h₂⟩, h₃⟩ := h
  have a := slight_lt (by omega) hR h₁
  have c := slight_lt (by omega) ht h₂
  have half : 2 ^ (b - 2) + 2 ^ (b - 2) = 2 ^ (b - 1) := by rw [← Nat.two_mul, ← Nat.pow_succ']; congr 1; omega
  have whole : 2 ^ (b - 1) ≤ 2 ^ b := Nat.pow_le_pow_right (by decide) (by omega)
  have sum := dig_add (E := 2 ^ b) (A := R) (B := t) fun i => by have := a i; have := c i; omega
  have := under_le (A := R + t) (by omega) (fun i => by rw [sum]; have := a i; have := c i; omega) hA h₃ j
  rwa [sum] at this

namespace Plan
variable {P : Plan} {fees : List Nat}

variable (P) in
/-- What is added for the long gaps, for `n` losses from the position `i` on. -/
noncomputable def tailRow (i n : Nat) : Nat := LerProof.value P.frame.bits ((List.range n).map fun j => P.tailAt (i + j))

variable (P) in
/-- One row of a table, as a number. -/
noncomputable def tableRow (row : List Nat) : Nat := LerProof.value P.frame.bits row

/-- All members of a list. -/
noncomputable def allOf {β : Type} (l : List β) (p : β → Bool) : Bool := l.rec true fun a _ s => p a && s

theorem allOf_spec {β : Type} {l : List β} {p : β → Bool} (h : allOf l p = true) : ∀ a ∈ l, p a = true := by
  induction l with
  | nil => exact nofun
  | cons a l ih =>
    obtain ⟨h, h'⟩ := (Bool.and_eq_true _ _).mp h
    exact List.forall_mem_cons.2 ⟨h, ih h'⟩

/-! ## Two places of a curve -/

/-- How a place of a curve may be displaced from another one that is `x` levels lower: at most one additional step. -/
def Apart (x : Nat) (y z : Int) : Prop := -1 ≤ y ∧ y ≤ x + 1 ∧ -1 ≤ z ∧ z ≤ x + 1 ∧ (0 ≤ y ∧ y ≤ x ∨ 0 ≤ z ∧ z ≤ x)

instance (x : Nat) (y z : Int) : Decidable (Apart x y z) := by unfold Apart; infer_instance

/-- The numbers of a row, each less than `2 ^ b`. -/
noncomputable def lowRow (b : Nat) (row : List Nat) : Bool := allOf row fun a => Nat.blt a (2 ^ b)

private theorem of_blt {a b : Nat} (h : Nat.blt a b = true) : a < b := Nat.le_of_ble_eq_true h

theorem tableRow_dig {row : List Nat} (h : lowRow P.frame.bits row = true) (j : Nat) : dig P.frame.E (P.tableRow row) j = row.getD j 0 :=
  (value_dig fun a ha => of_blt (allOf_spec h a ha)).2 j

variable (P W) in
/-- **The program for two places**: `T` has a row for each number of levels between them; the first number is for the loss `L - 1`, which has the position `i`. -/
noncomputable def spans (D : Nat) (fees : List Nat) (ρ i n : Nat) (T : List (List Nat)) : Bool :=
  force (P.tailRow i n) fun t => (Nat.blt t (2 ^ (P.frame.bits * n)) && lowRow P.frame.bits ((List.range n).map fun j => P.tailAt (i + j))) && P.run W D fees ρ (P.reached W ρ) fun _ Y =>
    allOf (List.range T.length) fun x => force (P.tableRow (T.getD x [])) fun A => (lowRow P.frame.bits (T.getD x []) && Nat.blt A (2 ^ (P.frame.bits * n))) &&
      allOf (List.range (x + 3)) fun y : Nat => allOf (List.range (x + 3)) fun z : Nat => !decide (Apart x (y - 1) (z - 1)) ||
        rowFits P.frame.bits n (cutOut P.frame.bits n Y (pos (P.frame.len W) P.frame.m (P.frame.num ((x : Int), (y : Int) - 1, (z : Int) - 1)) (i + W.top + 1))) t A

variable (P W) in
/-- What the numbers of a plan have to fulfil, for places as goals. -/
def Spanning (D : Nat) (fees : List Nat) (ρ i n : Nat) : Prop := P.Small W D fees ∧ P.Firm W D fees 1 ∧ ρ ≤ P.frame.cut ∧ P.frame.low ≤ P.frame.size ∧ P.frame.size - P.frame.low ≤ P.frame.cut + 1 ∧ 0 < P.frame.low + P.frame.cut ∧
  (2 * D + 1) * ((2 * D + 1) * (2 * P.frame.layers + 1)) * ((P.frame.size - P.frame.low) * (P.den * 2 ^ P.fine)) + 1 < P.frame.E ∧ P.frame.cut ≤ i ∧ i + n ≤ P.frame.cut + P.frame.size

theorem inner_near {A B : Point} (hA : Inner d r A) (hB : Inner d r B) : ((B.1 : Int) - A.1).natAbs ≤ d - 2 ∧ ((B.2.1 : Int) - A.2.1).natAbs ≤ d - 2 := by
  simp only [Inner, Here] at hA hB; omega

/-- **What `spans` says about the arcs** between two places of a curve. -/
theorem spans_spec (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {q : Nat → Rat} (hq : Fees d r q fees (1 / P.den)) {ρ i n : Nat} {T : List (List Nat)} (ready : P.Spanning W (d - 2) fees ρ i n)
    (h : P.spans W (d - 2) fees ρ i n T = true) {b : Nat} (_ : b < (heavy W d r).n) {A : Point} (hA : Inner d r A) (hB : Inner d r (place d r b)) {x : Nat} {y z : Int} (hx : x < T.length)
    (up : (place d r b).1 = A.1 + x) (hy : ((place d r b).2.1 : Int) = A.2.1 + y) (hz : ((place d r b).2.2 : Int) = A.2.2 + z) (apart : Apart x y z) (k : Nat) {j : Nat} (hj : j < n) :
    upTo q (arcs (sides W d r good odd hd) (toPlace (sides W d r good odd hd) ρ b) ρ k A) (P.lossAt (i + j)) * (P.den * (2 ^ P.fine : Nat)) ≤ ((T.getD x []).getD j 0 : Nat) := by
  obtain ⟨small, firm, long, order, size, low₀, few, low, high⟩ := ready
  have m₀ := small.fits.m₀
  have hlen : P.frame.len W = P.frame.cut + P.frame.size + W.top + 1 := rfl
  have bits := small.bits
  rw [spans, force_eq, Bool.and_eq_true, Bool.and_eq_true] at h
  obtain ⟨⟨tLt, tLow⟩, h⟩ := h
  obtain ⟨H, Y, rings, checks⟩ := run_ring small firm long (fun _ => aim_based small firm Rat.le_refl long order size low₀ few) h
  have checks := allOf_spec checks x (List.mem_range.2 hx)
  simp only [force_eq, Bool.and_eq_true] at checks
  obtain ⟨⟨aLow, aLt⟩, checks⟩ := checks
  have here := apart
  unfold Apart at here
  have checks := allOf_spec (allOf_spec checks (y + 1).toNat (List.mem_range.2 (by omega))) (z + 1).toNat (List.mem_range.2 (by omega))
  rw [show (((y + 1).toNat : Nat) : Int) - 1 = y by omega, show (((z + 1).toNat : Nat) : Int) - 1 = z by omega, decide_eq_true apart, Bool.not_true, Bool.false_or] at checks
  have row := rowFits_spec (by omega) (cutOut_lt _ _ _ _) (by rw [← Nat.pow_mul]; exact of_blt tLt) (by rw [← Nat.pow_mul]; exact of_blt aLt) checks j
  rw [cutOut_dig _ _ _ _ hj] at row
  have tail : dig (2 ^ P.frame.bits) (P.tailRow i n) j = P.tailAt (i + j) := by
    have := tableRow_dig tLow j
    rw [show ((List.range n).map fun j => P.tailAt (i + j)).getD j 0 = P.tailAt (i + j) by simp [List.getD_eq_getElem?_getD, hj]] at this
    exact this
  rw [tail, show dig (2 ^ P.frame.bits) (P.tableRow (T.getD x [])) j = _ from tableRow_dig aLow j,
    show pos (P.frame.len W) P.frame.m (P.frame.num ((x : Int), y, z)) (i + W.top + 1) + j = pos (P.frame.len W) P.frame.m (P.frame.num ((x : Int), y, z)) (i + j + W.top + 1) by unfold pos; omega] at row
  -- the goal is seen from every place
  have starts : ∀ A, Inner d r A → ∀ m : Int, (if (toPlace (sides W d r good odd hd) ρ b).free A = true ∧ ((toPlace (sides W d r good odd hd) ρ b).reach A : Int) ≤ m then 1 else 0) +
      lastly (r := r) good odd hd q (toPlace (sides W d r good odd hd) ρ b) 0 A m ≤ P.aim W (d - 2) ρ (sight P.frame true (P.frame.spot (place d r b)) A) m := by
    intro A hA m
    rw [show lastly (r := r) good odd hd q (toPlace (sides W d r good odd hd) ρ b) 0 A m = 0 from rfl, Rat.add_zero]
    split
    · next h =>
      unfold aim
      obtain ⟨n₁, n₂⟩ := inner_near hA hB
      rw [if_pos]
      · exact Rat.le_refl
      refine ⟨(((place d r b).1 : Int) - A.1, ((place d r b).2.1 : Int) - A.2.1, ((place d r b).2.2 : Int) - A.2.2), n₁, n₂, ?_, ?_, h.2⟩
      · congr 1
        simp only [sight, if_true, Frame.num, Frame.spot, phi, Int.mul_sub]; omega
      · have free : ρ ≤ W.gap ((A.1 : Int) - (place d r b).1) ((A.2.1 : Int) - (place d r b).2.1) ((A.2.2 : Int) - (place d r b).2.2) := of_decide_eq_true h.1
        rw [← Weights.gap_neg] at free
        simp only [Weights.gapOf]
        rwa [show ((place d r b).1 : Int) - A.1 = -(A.1 - (place d r b).1) by omega, show ((place d r b).2.1 : Int) - A.2.1 = -(A.2.1 - (place d r b).2.1) by omega,
          show ((place d r b).2.2 : Int) - A.2.2 = -(A.2.2 - (place d r b).2.2) by omega]
    · unfold aim; split
      · decide
      · exact Rat.le_refl
  have bound := arcs_ring good odd hd hq _ true _ rings starts hA k (i := i + j) (by omega) (by omega)
  rw [show lastly (r := r) good odd hd q (toPlace (sides W d r good odd hd) ρ b) ρ A (P.lossAt (i + j)) = 0 from rfl, Rat.zero_mul, Rat.zero_add] at bound
  refine Rat.le_trans bound ?_
  rw [← Rat.natCast_add]
  refine Rat.natCast_le_natCast.2 (Nat.le_trans (Nat.le_of_eq ?_) row)
  congr 2
  refine congrArg (fun k => pos _ _ k _) ?_
  simp only [sight, if_true, Frame.num, Frame.spot, phi]
  rw [up, Int.natCast_add, hy, hz, Int.mul_add, Int.mul_add, Int.mul_add]; omega
end Plan
end LerProof.Memory
