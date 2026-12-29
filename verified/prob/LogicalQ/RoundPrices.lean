import LogicalQ.FewestSum
/-!
# How likely half of a set is, if errors and flipped results have different probabilities

An error on a qubit has the probability `x₁·u`, and a flipped result `x₂·u`.  A smallest unseen set `z` with `a` errors and `b` flipped results needs half of its places, and this
has a probability of at most `costOf x a b · u^h` with `h = ⌈(a + b)/2⌉`.

* `hits_two`: the sum over all choices of `k` places, some of the one kind and some of the other.
* `topOf_right`: over `s` steps `z` has at least `3·s` flipped results.  More of them do not make half of `z` more likely, up to a number that is computed (`topOf`).
* `sum_kinds`: so the sum over all `z` is a sum over two numbers, the errors on qubits and the steps.
-/
namespace LogicalQ.Layers
open Finset Far

/-! ## Two kinds of places -/
section
variable {ι : Type*} [DecidableEq ι] {r : ι → ℝ} {A B : Finset ι} {p q : ℝ}

theorem hits_two (apart : Disjoint A B) (ha : ∀ i ∈ A, r i = p) (hb : ∀ i ∈ B, r i = q) (k : ℕ) :
    hits r (A ∪ B) k = ∑ i ∈ range (k + 1), ((#A).choose i * (#B).choose (k - i) : ℕ) * (p ^ i * q ^ (k - i)) := by
  rw [hits, ← sum_fiberwise_of_maps_to (g := fun x => #(x ∩ A)) (t := range (k + 1)) fun x hx =>
    mem_range.2 (Nat.lt_succ_of_le ((card_le_card inter_subset_left).trans_eq (mem_powersetCard.1 hx).2))]
  refine sum_congr rfl fun i hi => ?_
  have le : i ≤ k := Nat.lt_succ_iff.1 (mem_range.1 hi)
  have parts : ∀ x ∈ ((A ∪ B).powersetCard k).filter (fun x => #(x ∩ A) = i), x ∩ A ∪ x ∩ B = x ∧ #(x ∩ B) = k - i := fun x hx => by
    obtain ⟨h, e⟩ := mem_filter.1 hx
    obtain ⟨sub, c⟩ := mem_powersetCard.1 h
    have u : x ∩ A ∪ x ∩ B = x := by rw [← inter_union_distrib_left]; exact inter_eq_left.2 sub
    have := card_union_of_disjoint (apart.mono (inter_subset_right (s₁ := x)) (inter_subset_right (s₁ := x)))
    rw [u, c, e] at this
    exact ⟨u, by omega⟩
  have each : ∀ x ∈ ((A ∪ B).powersetCard k).filter (fun x => #(x ∩ A) = i), ∏ j ∈ x, r j = p ^ i * q ^ (k - i) := fun x hx => by
    obtain ⟨u, c⟩ := parts x hx
    conv_lhs => rw [← u]
    rw [prod_union (apart.mono inter_subset_right inter_subset_right), prod_congr rfl fun j hj => ha j (mem_inter.1 hj).2, prod_congr rfl fun j hj => hb j (mem_inter.1 hj).2,
      prod_const, prod_const, c, (mem_filter.1 hx).2]
  rw [sum_congr rfl each, sum_const, nsmul_eq_mul]
  congr 2
  rw [← card_powersetCard, ← card_powersetCard, ← card_product]
  refine card_nbij' (fun x => (x ∩ A, x ∩ B)) (fun y => y.1 ∪ y.2) (fun x hx => ?_) (fun y hy => ?_) (fun x hx => (parts x hx).1) fun y hy => ?_
  · exact mem_product.2 ⟨mem_powersetCard.2 ⟨inter_subset_right, (mem_filter.1 hx).2⟩, mem_powersetCard.2 ⟨inter_subset_right, (parts x hx).2⟩⟩
  all_goals
    obtain ⟨h1, h2⟩ := mem_product.1 hy
    obtain ⟨s1, c1⟩ := mem_powersetCard.1 h1
    obtain ⟨s2, c2⟩ := mem_powersetCard.1 h2
    have cutA : (y.1 ∪ y.2) ∩ A = y.1 := by
      rw [union_inter_distrib_right, inter_eq_left.2 s1, disjoint_iff_inter_eq_empty.1 (apart.symm.mono_left s2), union_empty]
    have cutB : (y.1 ∪ y.2) ∩ B = y.2 := by
      rw [union_inter_distrib_right, inter_eq_left.2 s2, disjoint_iff_inter_eq_empty.1 (apart.mono_left s1), empty_union]
  · refine mem_filter.2 ⟨mem_powersetCard.2 ⟨union_subset_union s1 s2, ?_⟩, by rw [cutA, c1]⟩
    rw [card_union_of_disjoint (apart.mono s1 s2), c1, c2]; omega
  · exact Prod.ext cutA cutB
end

/-! ## Numbers that the kernel computes -/

/-- `n choose k`, by a product. -/
def ch (n k : ℕ) : ℕ := n.descFactorial k / k.factorial
theorem ch_eq (n k : ℕ) : ch n k = n.choose k := (Nat.choose_eq_descFactorial_div_factorial n k).symm

/-- So often `u^k` is in the sum over all choices of `k` out of `a` errors and `b` flipped results. -/
def mixed (x : ℕ × ℕ) (a b k : ℕ) : ℕ := ((List.range (k + 1)).map fun i => ch a i * ch b (k - i) * (x.1 ^ i * x.2 ^ (k - i))).sum

theorem mixed_right (x : ℕ × ℕ) (a b k : ℕ) (u : ℝ) :
    ∑ i ∈ range (k + 1), ((a.choose i * b.choose (k - i) : ℕ) : ℝ) * ((x.1 * u) ^ i * (x.2 * u) ^ (k - i)) = mixed x a b k * u ^ k := by
  rw [mixed, sum_list, Nat.cast_sum, sum_mul]
  refine sum_congr rfl fun i hi => ?_
  have : u ^ k = u ^ i * u ^ (k - i) := by rw [← pow_add]; congr 1; have := mem_range.1 hi; omega
  rw [ch_eq, ch_eq, this]; push_cast; rw [mul_pow, mul_pow]; ring

/-- The price of a set with `a` errors and `b` flipped results.  If all its places have the same probability, one half is enough of each pair of halves. -/
def costOf (x : ℕ × ℕ) (a b : ℕ) : ℕ :=
  if b = 0 ∨ x.1 = x.2 then ch (2 * ((a + b + 1) / 2) - 1) ((a + b + 1) / 2) * x.1 ^ ((a + b + 1) / 2) else mixed x a b ((a + b + 1) / 2)

theorem costOf_same {x : ℕ × ℕ} {a b : ℕ} (h : b = 0 ∨ x.1 = x.2) (u : ℝ) : (costOf x a b : ℝ) * u ^ ((a + b + 1) / 2) = half (x.1 * u) (a + b) := by
  rw [costOf, if_pos h, ch_eq, half, mul_pow]; push_cast; ring

/-- The least number that is at least `c/d`. -/
def upTo (c d : ℕ) : ℕ := (c + d - 1) / d
theorem upTo_right {c d : ℕ} (h : 0 < d) : c ≤ upTo c d * d := by
  have := Nat.div_add_mod (c + d - 1) d
  have := Nat.mod_lt (c + d - 1) h
  rw [upTo, Nat.mul_comm]; omega

/-- The price of a set with `a` errors over `s` steps, for all numbers of flipped results that are possible, if `u ≤ 1/M`. -/
def topOf (x : ℕ × ℕ) (M W a s : ℕ) : ℕ := if s = 0 then costOf x a 0 else
  ((List.range (2 * W - a - 3 * s + 1)).map fun j => upTo (costOf x a (3 * s + j)) (M ^ ((a + (3 * s + j) + 1) / 2 - (a + 3 * s + 1) / 2))).foldr max 0

theorem le_foldr_max {l : List ℕ} {k : ℕ} (h : k ∈ l) : k ≤ l.foldr max 0 := by
  induction l with
  | nil => cases h
  | cons a l ih => rcases List.mem_cons.1 h with rfl | h <;> simp only [List.foldr_cons] <;> [exact le_max_left _ _; exact (ih h).trans (le_max_right _ _)]

theorem topOf_right {x : ℕ × ℕ} {M W a b s : ℕ} {u : ℝ} (h0 : 0 ≤ u) (h1 : M * u ≤ 1) (hM : 0 < M) (le : a + b ≤ 2 * W) (three : 3 * s ≤ b) (still : s = 0 → b = 0) :
    (costOf x a b : ℝ) * u ^ ((a + b + 1) / 2) ≤ topOf x M W a s * u ^ ((a + 3 * s + 1) / 2) := by
  rw [topOf]
  split
  · rename_i s0; rw [still s0, s0]
  · set e := (a + b + 1) / 2 - (a + 3 * s + 1) / 2 with he
    have split : (a + b + 1) / 2 = e + (a + 3 * s + 1) / 2 := by omega
    have mem : upTo (costOf x a b) (M ^ e) ∈ (List.range (2 * W - a - 3 * s + 1)).map fun j => upTo (costOf x a (3 * s + j)) (M ^ ((a + (3 * s + j) + 1) / 2 - (a + 3 * s + 1) / 2)) :=
      List.mem_map.2 ⟨b - 3 * s, List.mem_range.2 (by omega), by rw [show 3 * s + (b - 3 * s) = b by omega]⟩
    have big := le_foldr_max mem
    have small : ((M : ℝ) * u) ^ e ≤ 1 := pow_le_one₀ (by positivity) h1
    have cost : (costOf x a b : ℝ) ≤ upTo (costOf x a b) (M ^ e) * (M : ℝ) ^ e := by exact_mod_cast upTo_right (c := costOf x a b) (Nat.pos_of_ne_zero (pow_ne_zero e hM.ne'))
    rw [split, pow_add, ← mul_assoc]
    refine mul_le_mul_of_nonneg_right ?_ (by positivity)
    calc (costOf x a b : ℝ) * u ^ e ≤ upTo (costOf x a b) (M ^ e) * (M : ℝ) ^ e * u ^ e := by gcongr
      _ = upTo (costOf x a b) (M ^ e) * ((M : ℝ) * u) ^ e := by rw [mul_pow]; ring
      _ ≤ upTo (costOf x a b) (M ^ e) * 1 := by gcongr
      _ ≤ _ := by rw [mul_one]; exact_mod_cast big

/-! ## The sum over all sets -/

/-- The price of all sets whose half has `h` places: `kind s a` sets have `a` errors over `s` steps. -/
def priceOf (x : ℕ × ℕ) (M W : ℕ) (kind : ℕ → ℕ → ℕ) (h : ℕ) : ℕ := ((List.range (2 * W / 3 + 1)).map fun s => ((List.range (2 * W + 1)).map fun a =>
  if (a + 3 * s + 1) / 2 = h then kind s a * topOf x M W a s else 0).sum).sum

theorem sum_kinds {α : Type*} {S : Finset α} {errors steps results : α → ℕ} {x : ℕ × ℕ} {M W : ℕ} {kind : ℕ → ℕ → ℕ} {u : ℝ} (h0 : 0 ≤ u) (h1 : M * u ≤ 1) (hM : 0 < M)
    (le : ∀ z ∈ S, errors z + results z ≤ 2 * W) (three : ∀ z ∈ S, 3 * steps z ≤ results z ∧ (steps z = 0 → results z = 0))
    (few : ∀ s a, #(S.filter fun z => errors z = a ∧ steps z = s) ≤ kind s a) :
    ∑ z ∈ S, (costOf x (errors z) (results z) : ℝ) * u ^ ((errors z + results z + 1) / 2) ≤ ∑ h ∈ range (W + 1), (priceOf x M W kind h : ℝ) * u ^ h := by
  set P : Finset (ℕ × ℕ) := (range (2 * W / 3 + 1) ×ˢ range (2 * W + 1)).filter fun c => c.2 + 3 * c.1 ≤ 2 * W with hP
  have a1 : ∑ z ∈ S, (costOf x (errors z) (results z) : ℝ) * u ^ ((errors z + results z + 1) / 2) ≤
      ∑ z ∈ S, (topOf x M W (errors z) (steps z) : ℝ) * u ^ ((errors z + 3 * steps z + 1) / 2) :=
    sum_le_sum fun z hz => topOf_right h0 h1 hM (le z hz) (three z hz).1 (three z hz).2
  have maps : ∀ z ∈ S, (steps z, errors z) ∈ P := fun z hz => by
    have := le z hz
    have := (three z hz).1
    exact mem_filter.2 ⟨mem_product.2 ⟨mem_range.2 (by dsimp only; omega), mem_range.2 (by dsimp only; omega)⟩, by dsimp only; omega⟩
  have a2 : ∑ z ∈ S, (topOf x M W (errors z) (steps z) : ℝ) * u ^ ((errors z + 3 * steps z + 1) / 2) ≤
      ∑ c ∈ P, (kind c.1 c.2 * topOf x M W c.2 c.1 : ℝ) * u ^ ((c.2 + 3 * c.1 + 1) / 2) := by
    rw [← sum_fiberwise_of_maps_to maps]
    refine sum_le_sum fun c _ => ?_
    have all : ∀ z ∈ S.filter (fun z => (steps z, errors z) = c), (topOf x M W (errors z) (steps z) : ℝ) * u ^ ((errors z + 3 * steps z + 1) / 2) =
        topOf x M W c.2 c.1 * u ^ ((c.2 + 3 * c.1 + 1) / 2) := fun z hz => by rw [← (mem_filter.1 hz).2]
    have same : S.filter (fun z => (steps z, errors z) = c) = S.filter fun z => errors z = c.2 ∧ steps z = c.1 :=
      filter_congr fun z _ => by rw [Prod.ext_iff]; exact and_comm
    have many : (#(S.filter fun z => (steps z, errors z) = c) : ℝ) ≤ kind c.1 c.2 := by rw [same]; exact_mod_cast few c.1 c.2
    rw [sum_congr rfl all, sum_const, nsmul_eq_mul, mul_assoc]
    exact mul_le_mul_of_nonneg_right many (by positivity)
  refine (a1.trans a2).trans (le_of_eq ?_)
  have each : ∀ h ∈ range (W + 1), (priceOf x M W kind h : ℝ) * u ^ h =
      ∑ c ∈ P, if (c.2 + 3 * c.1 + 1) / 2 = h then (kind c.1 c.2 * topOf x M W c.2 c.1 : ℝ) * u ^ ((c.2 + 3 * c.1 + 1) / 2) else 0 := fun h hh => by
    have hh := mem_range.1 hh
    rw [hP, sum_filter, sum_product, priceOf, sum_list, Nat.cast_sum, sum_mul]
    refine sum_congr rfl fun s _ => ?_
    rw [sum_list, Nat.cast_sum, sum_mul]
    refine sum_congr rfl fun a _ => ?_
    by_cases e : (a + 3 * s + 1) / 2 = h
    · rw [if_pos e, if_pos (by dsimp only; omega), if_pos e, e]; push_cast; ring
    · rw [if_neg e, if_neg e]; simp
  rw [sum_congr rfl each, sum_comm]
  refine sum_congr rfl fun c hc => ?_
  have := (mem_filter.1 hc).2
  rw [sum_ite_eq, if_pos (mem_range.2 (by omega))]

/-! ## The places of all rounds -/
section
variable {n m R : ℕ}

/-- The places of errors on qubits, and those of results. -/
def onQubits (n m R : ℕ) : Finset (Fin (R * (n + m))) := univ.filter fun j => j.val % (n + m) < n
def onResults (n m R : ℕ) : Finset (Fin (R * (n + m))) := univ.filter fun j => ¬ j.val % (n + m) < n

theorem place_on (t : Fin R) (k : Fin n ⊕ Fin m) : (place n m R (t, k)).val % (n + m) < n ↔ k.isLeft = true := by
  cases k with
  | inl q => rw [place_error, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]; simp
  | inr i => rw [place_result, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]; simp

theorem support_on (z : Bits (R * (n + m))) : #(support z ∩ onQubits n m R) = errorsIn z ∧ #(support z ∩ onResults n m R) = resultsIn z := by
  have cut (P : Fin (R * (n + m)) → Prop) [DecidablePred P] : support z ∩ univ.filter P = univ.filter fun j => z j ≠ 0 ∧ P j := by ext j; simp [support]
  constructor
  · rw [onQubits, cut, card_filter, sum_place, errorsIn]
    refine sum_congr rfl fun t _ => ?_
    simp only [place_on, Sum.isLeft_inl, Sum.isLeft_inr, Bool.false_eq_true, and_true, and_false, if_false, sum_const_zero, add_zero]
    rw [wt, card_filter]; rfl
  · rw [onResults, cut, card_filter, sum_place, resultsIn]
    refine sum_congr rfl fun t _ => ?_
    simp only [place_on, Sum.isLeft_inl, Sum.isLeft_inr, Bool.false_eq_true, not_true_eq_false, not_false_eq_true, and_true, and_false, if_false, sum_const_zero, zero_add]
    rw [wt, card_filter]; rfl

theorem support_parts (z : Bits (R * (n + m))) : (support z ∩ onQubits n m R) ∪ (support z ∩ onResults n m R) = support z ∧
    Disjoint (support z ∩ onQubits n m R) (support z ∩ onResults n m R) := by
  refine ⟨?_, (disjoint_filter_filter_not univ univ fun j : Fin (R * (n + m)) => j.val % (n + m) < n).mono inter_subset_right inter_subset_right⟩
  rw [← inter_union_distrib_left, onQubits, onResults, filter_union_filter_not_eq, inter_univ]

/-- How likely it is that half of `z` happens, if an error has the probability `x₁·u` and a flipped result `x₂·u`. -/
theorem hits_cost {x : ℕ × ℕ} {u : ℝ} {r : Fin (R * (n + m)) → ℝ} (rate : ∀ j, r j = ((if j.val % (n + m) < n then x.1 else x.2 : ℕ) : ℝ) * u) (z : Bits (R * (n + m))) (k : ℕ) :
    hits r (support z) k = mixed x (errorsIn z) (resultsIn z) k * u ^ k := by
  obtain ⟨whole, apart⟩ := support_parts z
  obtain ⟨c1, c2⟩ := support_on z
  conv_lhs => rw [← whole]
  rw [hits_two apart (p := x.1 * u) (q := x.2 * u) (fun j hj => by rw [rate, if_pos (mem_filter.1 (mem_inter.1 hj).2).2])
    (fun j hj => by rw [rate, if_neg (mem_filter.1 (mem_inter.1 hj).2).2]) k, c1, c2, mixed_right]
end
end LogicalQ.Layers
