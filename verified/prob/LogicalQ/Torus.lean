import LogicalQ.Loops
import LogicalQ.library.Toric
/-!
# The torus, for every distance

The places of the toric code with the distance `d = m + 1`: `.inl (i, j)` is the edge between the X checks `(i − 1, j)` and `(i, j)`, and `.inr (i, j)` the one between `(i, j)` and
`(i, j + 1)`, all numbers modulo `d`.  A Z on an edge flips its two checks.

* `between`: so the places are edges between checks, and each check has four.
* `far`: a set that no check sees, and that flips X̄[0] or X̄[1], has at least `d` places: it meets each of the `d` lines that are parallel to the operator.
* `ring_closed`, `ring_line`: the `2·d` rings.  Each has `d` places, no check sees it, and it flips just one of the two operators.
* `lost_every`: **the lower end for every decoder**, `1 − ((1 + (1 − 2·F)ᵈ)/2)²`
* `lost_smallest`: **the upper end for every decoder of a smallest set**, `2·d/3·tᵈ/(1 − t)`
-/
namespace LogicalQ.Torus
open Finset Layers.Far
variable {m : ℕ}

/-- The places: two for each check -/
abbrev Edge (m : ℕ) := (Fin (m + 1) × Fin (m + 1)) ⊕ (Fin (m + 1) × Fin (m + 1))
/-- The four places of the X check `(r, c)` -/
def star (c : Fin (m + 1) × Fin (m + 1)) : Finset (Edge m) := {.inl c, .inl (c.1 + 1, c.2), .inr c, .inr (c.1, c.2 - 1)}

theorem mem_star_left {i j : Fin (m + 1)} {c : Fin (m + 1) × Fin (m + 1)} : (.inl (i, j) : Edge m) ∈ star c ↔ j = c.2 ∧ (i = c.1 ∨ i = c.1 + 1) := by
  obtain ⟨r, c⟩ := c
  simp only [star, mem_insert, mem_singleton, Sum.inl.injEq, Prod.mk.injEq, reduceCtorEq, or_false]; tauto
theorem mem_star_right {i j : Fin (m + 1)} {c : Fin (m + 1) × Fin (m + 1)} : (.inr (i, j) : Edge m) ∈ star c ↔ i = c.1 ∧ (j = c.2 ∨ j = c.2 - 1) := by
  obtain ⟨r, c⟩ := c
  simp only [star, mem_insert, mem_singleton, Sum.inr.injEq, Prod.mk.injEq, reduceCtorEq, false_or]; tauto

section
variable (one : (1 : Fin (m + 1)) ≠ 0)
include one

theorem next_ne (i : Fin (m + 1)) : i + 1 ≠ i := fun h => one (add_eq_left.1 h)
theorem last_ne (i : Fin (m + 1)) : i - 1 ≠ i := fun h => one (sub_eq_self.1 h)

/-- **Each place is an edge between two checks, and each check has four places.** -/
def between : Between (Edge m) (Fin (m + 1) × Fin (m + 1)) where
  check := star
  first := Sum.elim id id
  other q c := match q with
    | .inl (i, j) => if c.1 = i then (i - 1, j) else (i, j)
    | .inr (i, j) => if c.2 = j then (i, j + 1) else (i, j)
  at_first q := by rcases q with ⟨i, j⟩ | ⟨i, j⟩ <;> simp [star]
  at_other q c h := by
    obtain ⟨r, c⟩ := c
    rcases q with ⟨i, j⟩ | ⟨i, j⟩
    · obtain ⟨rfl, h⟩ := mem_star_left.1 h
      rcases h with rfl | rfl
      · simp [mem_star_left, last_ne one]
      · simp [mem_star_left, next_ne one, (next_ne one r).symm]
    · obtain ⟨rfl, h⟩ := mem_star_right.1 h
      rcases h with rfl | rfl
      · simp [mem_star_right, next_ne one]
      · simp [mem_star_right, last_ne one, (last_ne one c).symm]
  only q c h c' h' := by
    obtain ⟨r, c⟩ := c; obtain ⟨r', c'⟩ := c'
    rcases q with ⟨i, j⟩ | ⟨i, j⟩
    · obtain ⟨rfl, h⟩ := mem_star_left.1 h; obtain ⟨e, k⟩ := mem_star_left.1 h'
      clear h'
      simp only at e h k; subst e
      rcases h with rfl | rfl <;> rcases k with h' | h'
      · simp [h']
      · simp [h']
      · subst h'; right; simp [(next_ne one r).symm]
      · simp [add_right_cancel h']
    · obtain ⟨rfl, h⟩ := mem_star_right.1 h; obtain ⟨e, k⟩ := mem_star_right.1 h'
      clear h'
      simp only at e h k; subst e
      rcases h with rfl | rfl <;> rcases k with h' | h'
      · simp [h']
      · simp [h']
      · subst h'; right; simp [(last_ne one c).symm]
      · simp [sub_left_inj.1 h']
  few c := card_le_four
end

/-! ## The two operators, and the lines that are parallel to them -/

/-- X̄[0] is on the places `.inl (0, j)`, and X̄[1] on the places `.inr (i, 0)`. -/
def line : Fin 2 → Finset (Edge m) := ![univ.image fun j => .inl (0, j), univ.image fun i => .inr (i, 0)]
/-- All places of the two operators -/
def both (m : ℕ) : Finset (Edge m) := line 0 ∪ line 1

theorem line_both (a : Fin 2) : line a ⊆ both m := by
  fin_cases a
  · exact subset_union_left
  · exact subset_union_right
theorem both_card : #(both m) = 2 * (m + 1) := by
  have a : #(line (m := m) 0) = m + 1 := by simp only [line, Matrix.cons_val_zero]; rw [card_image_of_injective _ fun i j h => by simpa using h]; simp
  have b : #(line (m := m) 1) = m + 1 := by simp only [line, Matrix.cons_val_one, Matrix.cons_val_zero]; rw [card_image_of_injective _ fun i j h => by simpa using h]; simp
  rw [both, card_union_of_disjoint, a, b]
  · ring
  · rw [disjoint_left]; intro q h h'
    simp only [line, Matrix.cons_val_zero, Matrix.cons_val_one, mem_image, mem_univ, true_and] at h h'
    obtain ⟨j, rfl⟩ := h; obtain ⟨i, h'⟩ := h'; cases h'

/-- 1 for a place of the set `z`, as a number modulo 2 -/
def at' (z : Finset (Edge m)) (q : Edge m) : ZMod 2 := if q ∈ z then 1 else 0

theorem sum_at (z s : Finset (Edge m)) : ((#(z ∩ s) : ℕ) : ZMod 2) = ∑ q ∈ s, at' z q := by
  simp only [at', sum_ite_mem, sum_const, nsmul_eq_mul, mul_one, inter_comm]
theorem odd_iff {k : ℕ} : k % 2 = 1 ↔ ((k : ℕ) : ZMod 2) = 1 := by
  rw [show (1 : ZMod 2) = ((1 : ℕ) : ZMod 2) by simp, ZMod.natCast_eq_natCast_iff]; rfl
theorem even_iff {k : ℕ} : k % 2 = 0 ↔ ((k : ℕ) : ZMod 2) = 0 := by
  rw [show (0 : ZMod 2) = ((0 : ℕ) : ZMod 2) by simp, ZMod.natCast_eq_natCast_iff]; rfl

variable (one : (1 : Fin (m + 1)) ≠ 0)
include one

/-- What a check sees, as a sum over its four places -/
theorem four (z : Finset (Edge m)) (i j : Fin (m + 1)) :
    ((#(z ∩ star (i, j)) : ℕ) : ZMod 2) = at' z (.inl (i, j)) + at' z (.inl (i + 1, j)) + at' z (.inr (i, j)) + at' z (.inr (i, j - 1)) := by
  rw [sum_at, star, sum_insert, sum_insert, sum_insert, sum_singleton]
  · ring
  · simp [(last_ne one j).symm]
  · simp
  · simp [(next_ne one i).symm]

/-- **All `d` lines that are parallel to an operator have the same parity.**  So a set that flips it has a place on each of them. -/
theorem far {z : Finset (Edge m)} (closed : (between one).Closed z) (lost : Lost line z) : m + 1 ≤ #z := by
  have all (f : Edge m → Fin (m + 1)) (h : ∀ i, ∃ q ∈ z, f q = i) : m + 1 ≤ #z := by
    have : (univ : Finset (Fin (m + 1))) ⊆ z.image f := fun i _ => mem_image.2 (h i)
    have := (card_le_card this).trans card_image_le
    rwa [card_univ, Fintype.card_fin] at this
  have some (g : Fin (m + 1) → Edge m) (h : ∑ j, at' z (g j) = 1) : ∃ j, g j ∈ z := by
    by_contra no
    push Not at no
    have : ∑ j, at' z (g j) = 0 := sum_eq_zero fun j _ => if_neg (no j)
    exact absurd (this.symm.trans h) (by decide)
  obtain ⟨a, h⟩ := lost
  rw [odd_iff, sum_at] at h
  fin_cases a
  · refine all (Sum.elim Prod.fst Prod.fst) fun i => ?_
    have row : ∀ i : Fin (m + 1), ∑ j, at' z (.inl (i, j)) = 1 := fun i => by
      induction i using Fin.induction with
      | zero =>
        simp only [line, Fin.zero_eta, Matrix.cons_val_zero] at h
        rwa [sum_image fun i _ j _ e => by simpa using e] at h
      | succ i ih =>
        have sum : ∑ j, (at' z (.inl (i.castSucc, j)) + at' z (.inl (i.castSucc + 1, j)) + at' z (.inr (i.castSucc, j)) + at' z (.inr (i.castSucc, j - 1))) = 0 :=
          sum_eq_zero fun j _ => (four one z _ _).symm.trans (even_iff.1 (closed _))
        rw [sum_add_distrib, sum_add_distrib, sum_add_distrib, Fintype.sum_equiv (Equiv.subRight (1 : Fin (m + 1))) (fun j => at' z (.inr (i.castSucc, j - 1))) (fun j => at' z (.inr (i.castSucc, j)))
          fun j => rfl, ih, add_assoc, CharTwo.add_self_eq_zero, add_zero, Fin.coeSucc_eq_succ] at sum
        rw [CharTwo.add_eq_zero] at sum; exact sum.symm
    obtain ⟨j, hj⟩ := some _ (row i)
    exact ⟨_, hj, rfl⟩
  · refine all (Sum.elim Prod.snd Prod.snd) fun j => ?_
    have column : ∀ j : Fin (m + 1), ∑ i, at' z (.inr (i, j)) = 1 := fun j => by
      induction j using Fin.induction with
      | zero =>
        simp only [line, Fin.mk_one, Matrix.cons_val_one, Matrix.cons_val_zero] at h
        rwa [sum_image fun i _ j _ e => by simpa using e] at h
      | succ j ih =>
        have sum : ∑ i, (at' z (.inl (i, j.succ)) + at' z (.inl (i + 1, j.succ)) + at' z (.inr (i, j.succ)) + at' z (.inr (i, j.succ - 1))) = 0 :=
          sum_eq_zero fun i _ => (four one z _ _).symm.trans (even_iff.1 (closed _))
        rw [sum_add_distrib, sum_add_distrib, sum_add_distrib, Fintype.sum_equiv (Equiv.addRight (1 : Fin (m + 1))) (fun i => at' z (.inl (i + 1, j.succ))) (fun i => at' z (.inl (i, j.succ)))
          fun j => rfl, CharTwo.add_self_eq_zero, zero_add, show j.succ - 1 = j.castSucc by rw [← Fin.coeSucc_eq_succ, add_sub_cancel_right], ih] at sum
        rwa [CharTwo.add_eq_zero] at sum
    obtain ⟨i, hi⟩ := some _ (column j)
    exact ⟨_, hi, rfl⟩

/-! ## The rings -/

omit one in
/-- **The `2·d` rings**: all places `.inl (i, k)` with the same `k`, and all places `.inr (k, j)` with the same `k` -/
def ring (a : Fin 2) (k : Fin (m + 1)) : Finset (Edge m) := if a = 0 then univ.image fun i => .inl (i, k) else univ.image fun j => .inr (k, j)

omit one in
theorem ring_card (a : Fin 2) (k : Fin (m + 1)) : #(ring a k) = m + 1 := by
  unfold ring; split_ifs <;> rw [card_image_of_injective _ fun i j h => by simpa using h] <;> simp
omit one in
theorem at_ring (a : Fin 2) (k i j : Fin (m + 1)) : at' (ring a k) (.inl (i, j)) = (if a = 0 ∧ j = k then 1 else 0) ∧ at' (ring a k) (.inr (i, j)) = if a = 1 ∧ i = k then 1 else 0 := by
  fin_cases a <;> simp [at', ring, eq_comm]
/-- **No check sees a ring.** -/
theorem ring_closed (a : Fin 2) (k : Fin (m + 1)) : (between one).Closed (ring a k) := fun c => by
  obtain ⟨i, j⟩ := c
  show #(ring a k ∩ star (i, j)) % 2 = 0
  rw [even_iff, four one]
  simp only [at_ring]
  rw [CharTwo.add_self_eq_zero, zero_add, CharTwo.add_self_eq_zero]
omit one in
/-- **A ring flips one of the two operators, and not the other.** -/
theorem ring_line (a b : Fin 2) (k : Fin (m + 1)) : #(ring a k ∩ line b) % 2 = if a = b then 1 else 0 := by
  have : ((#(ring a k ∩ line b) : ℕ) : ZMod 2) = if a = b then 1 else 0 := by
    rw [sum_at]
    fin_cases b
    · simp only [line, Fin.zero_eta, Matrix.cons_val_zero]
      rw [sum_image fun i _ j _ e => by simpa using e]
      simp only [at_ring]
      by_cases h : a = 0 <;> simp [h]
    · simp only [line, Fin.mk_one, Matrix.cons_val_one, Matrix.cons_val_zero]
      rw [sum_image fun i _ j _ e => by simpa using e]
      simp only [at_ring]
      by_cases h : a = 1 <;> simp [h]
  split_ifs at this ⊢ with h
  · exact odd_iff.2 this
  · exact even_iff.2 this
omit one in
theorem rings_apart {a b : Fin 2} {k l : Fin (m + 1)} (h : a ≠ b ∨ k ≠ l) : Disjoint (ring a k) (ring b l) := by
  rw [disjoint_left]; intro q hq hq'
  have x : at' (ring a k) q = 1 := if_pos hq
  have y : at' (ring b l) q = 1 := if_pos hq'
  have one' : ∀ p : Prop, ∀ _ : Decidable p, (if p then (1 : ZMod 2) else 0) = 1 → p := fun p _ e => by
    by_contra no; rw [if_neg no] at e; exact absurd e (by decide)
  rcases q with ⟨i, j⟩ | ⟨i, j⟩ <;> simp only [at_ring] at x y <;> obtain ⟨rfl, rfl⟩ := one' _ _ x <;> obtain ⟨rfl, rfl⟩ := one' _ _ y <;> simp at h

/-! ## Both ends -/

omit one in
/-- **The event**: the decoder has no answer, or for one of the two operators its answer is not what `T` flips. -/
def Missed (answer : Finset (Edge m) → Option ℕ) (T : Finset (Edge m)) : Prop := match answer T with
  | none => True
  | some c => ∃ k : Fin 2, decide (#(T ∩ line k) % 2 = 1) ≠ c.testBit k

/-- **The lower end, for every decoder.**  It gets only what the checks see.  A ring changes nothing for the checks, and one of the two operators: so the answer is not right before or after. -/
theorem lost_every {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1 / 2) {answer : Finset (Edge m) → Option ℕ}
    (seen : ∀ S T, (∀ c, #(S ∩ star c) % 2 = #(T ∩ star c) % 2) → answer S = answer T) {X : Finset (Finset (Edge m))} (is : ∀ T, Missed answer T → T ∈ X) :
    1 - ((1 + (1 - 2 * most p (m + 1)) ^ (m + 1)) / 2) ^ 2 ≤ ∑ T ∈ X, chance (fun _ => p) univ T := by
  let x (k : Fin 2) (T : Finset (Edge m)) : Bool := (match answer T with | none => false | some c => c.testBit k) ^^ decide (#(T ∩ line k) % 2 = 1)
  have turn (a k : Fin 2) (l : Fin (m + 1)) (T : Finset (Edge m)) : x k (symmDiff T (ring a l)) = (x k T ^^ decide (a = k)) := by
    have same : answer (symmDiff T (ring a l)) = answer T := seen _ _ fun c => by
      rw [parity_symmDiff]; have := ring_closed one a l c; change #(ring a l ∩ star c) % 2 = 0 at this; omega
    have flip : decide (#(symmDiff T (ring a l) ∩ line k) % 2 = 1) = (decide (#(T ∩ line k) % 2 = 1) ^^ decide (a = k)) := by
      rw [parity_symmDiff, Nat.add_mod, ring_line]
      rcases Nat.mod_two_eq_zero_or_one #(T ∩ line k) with e | e <;> by_cases h : a = k <;> simp [e, h]
    simp only [x, same, flip, Bool.xor_assoc]
  let Z (a : Fin 2) : List (Finset (Edge m)) := (List.finRange (m + 1)).map (ring a)
  have apart (a : Fin 2) : (Z a).Pairwise Disjoint := List.pairwise_map.2 ((List.nodup_finRange _).imp fun ne => rings_apart (.inr ne))
  have mem {a : Fin 2} {z} (h : z ∈ Z a) : ∃ l, z = ring a l := by obtain ⟨l, -, rfl⟩ := List.mem_map.1 h; exact ⟨l, rfl⟩
  have least := rings_least (r := fun _ => p) h0 h1 (fun _ => rfl) (n := m + 1) (x₀ := x 0) (x₁ := x 1) (Z₀ := Z 0) (Z₁ := Z 1) (Z₂ := Z 0 ++ Z 1)
    (fun z hz => by
      have : z ∈ Z 0 ∨ z ∈ Z 1 := by simp only [List.mem_append] at hz; tauto
      rcases this with h | h <;> obtain ⟨l, rfl⟩ := mem h <;> exact ring_card _ _) (apart 0) (apart 1)
    (List.pairwise_append.2 ⟨apart 0, apart 1, fun z hz z' hz' => by obtain ⟨l, rfl⟩ := mem hz; obtain ⟨l', rfl⟩ := mem hz'; exact rings_apart (.inl (by decide))⟩)
    (fun z hz T => by obtain ⟨l, rfl⟩ := mem hz; rw [turn]; simp) (fun z hz T => by obtain ⟨l, rfl⟩ := mem hz; rw [turn]; simp)
    (fun z hz T => by rcases List.mem_append.1 hz with hz | hz <;> obtain ⟨l, rfl⟩ := mem hz <;> rw [turn, turn] <;> simp)
  have size (a : Fin 2) : (Z a).length = m + 1 := by simp [Z]
  rw [List.length_append, size, size] at least
  refine le_trans (le_of_eq ?_) (least.trans (sum_le_sum_of_subset_of_nonneg (fun T hT => is T ?_) fun T _ _ => chance_nonneg (fun _ => h0) (fun _ => by linarith) _ _))
  · rw [pow_add]; ring
  · have := (mem_filter.1 hT).2
    unfold Missed
    simp only [x] at this
    generalize answer T = o at this ⊢
    cases o with
    | none => trivial
    | some c =>
      by_contra no
      push Not at no
      rw [no 0, no 1] at this
      simp at this

/-- **The upper end, for every decoder of a smallest set**: `C` has the same checks as the errors `T`, no other such set is smaller, and the decoder says what `C` flips.  If this is not
what `T` flips, then `T` has at least half of a loop around the torus. -/
theorem lost_smallest {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1 / 2) (small : 6 * √(p * (1 - p)) < 1) {X : Finset (Finset (Edge m))}
    (is : ∀ T ∈ X, ∃ C : Finset (Edge m), (∀ c, #(C ∩ star c) % 2 = #(T ∩ star c) % 2) ∧ (∀ S : Finset (Edge m), (∀ c, #(S ∩ star c) % 2 = #(T ∩ star c) % 2) → #C ≤ #S) ∧
      ∃ k : Fin 2, #(C ∩ line k) % 2 ≠ #(T ∩ line k) % 2) :
    ∑ T ∈ X, chance (fun _ => p) univ T ≤ 2 * (m + 1) / 3 * ((6 * √(p * (1 - p))) ^ (m + 1) / (1 - 6 * √(p * (1 - p)))) := by
  have := loops_most (G := between one) h0 h1 (r := fun _ => p) (fun _ => rfl) line_both (Nat.succ_pos m) (fun z => far one) small X fun T hT => by
    obtain ⟨C, same, least, lost⟩ := is T hT
    exact half_loop (G := between one) same least lost
  rw [both_card] at this
  push_cast at this
  exact this
end LogicalQ.Torus
