import LogicalQ.FarErrors
/-!
# A lower end from groups that overlap

A group `k` has places `P k` and some sets `Y k` of errors in these places.  With the same errors `F` elsewhere, all `h ∪ F` have one syndrome, so whatever the answer is, some of
them are lost: together at least `L k`, as a probability.  The errors `F` can be anything, so they cost nothing.  But one set of errors can belong to two groups, if it
has a set of each in it.  Then it is counted twice.  So (`overlaps`)

    Σ_k L k − 1/2 · Σ_{k ≠ k'} Σ_{h ∈ Y k, h' ∈ Y k'} Π_{i ∈ h ∪ h'} r i  ≤  ℙ[lost]

This is the inequality of Bonferroni.  Each place has its own probability.
-/
namespace LogicalQ.Layers.Far
open Finset
variable {ι κ C S : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [DecidableEq κ]

/-- Errors in `P`, and errors elsewhere. -/
theorem chance_parts (r : ι → ℝ) {P h F : Finset ι} (hh : h ⊆ P) (hF : F ⊆ Pᶜ) : chance r univ (h ∪ F) = chance r P h * chance r Pᶜ F := by
  have rest : univ \ (h ∪ F) = (P \ h) ∪ (Pᶜ \ F) := by
    ext i
    have a := @hh i
    have b := @hF i
    simp only [mem_sdiff, mem_union, mem_compl, mem_univ, true_and] at a b ⊢
    tauto
  have apart : Disjoint (P \ h) (Pᶜ \ F) := disjoint_left.2 fun i a b => mem_compl.1 (mem_sdiff.1 b).1 (mem_sdiff.1 a).1
  have apart' : Disjoint h F := disjoint_left.2 fun i a b => mem_compl.1 (hF b) (hh a)
  rw [chance, chance, chance, prod_union apart', rest, prod_union apart]
  ring

theorem parts_inj {P h F h' F' : Finset ι} (hh : h ⊆ P) (hF : F ⊆ Pᶜ) (hh' : h' ⊆ P) (hF' : F' ⊆ Pᶜ) (e : h ∪ F = h' ∪ F') : h = h' ∧ F = F' := by
  have inner : ∀ {h F}, h ⊆ P → F ⊆ Pᶜ → (h ∪ F) ∩ P = h ∧ (h ∪ F) \ P = F := fun {h F} hh hF => by
    refine ⟨ext fun i => ?_, ext fun i => ?_⟩
    · have a := @hh i; have b := @hF i
      simp only [mem_inter, mem_union, mem_compl] at a b ⊢; tauto
    · have a := @hh i; have b := @hF i
      simp only [mem_sdiff, mem_union, mem_compl] at a b ⊢; tauto
  have i1 := inner hh hF
  have i2 := inner hh' hF'
  rw [e] at i1
  exact ⟨i1.1.symm.trans i2.1, i1.2.symm.trans i2.2⟩

open Classical in
/-- **The inequality of Bonferroni**, for one set of errors. -/
theorem count_twice (A : κ → Prop) (E : Prop) : (∑ k, if E ∧ A k then (1 : ℝ) else 0) - 1 / 2 * (∑ k, ∑ k' ∈ univ.erase k, if A k ∧ A k' then (1 : ℝ) else 0) ≤ if E then 1 else 0 := by
  set X := univ.filter A with hX
  have pairs : (∑ k, ∑ k' ∈ univ.erase k, if A k ∧ A k' then (1 : ℝ) else 0) = (#X : ℝ) * ((#X : ℝ) - 1) := by
    have one (k : κ) : (∑ k' ∈ univ.erase k, if A k ∧ A k' then (1 : ℝ) else 0) = if A k then (#X : ℝ) - 1 else 0 := by
      by_cases a : A k
      · have : (univ.erase k).filter A = X.erase k := by ext i; simp [hX, and_comm]
        simp only [a, true_and, if_true]
        rw [← sum_filter, this, sum_const, card_erase_of_mem (by simp [hX, a]), nsmul_eq_mul, mul_one, Nat.cast_sub (card_pos.2 ⟨k, by simp [hX, a]⟩), Nat.cast_one]
      · simp [a]
    rw [sum_congr rfl fun k _ => one k, ← sum_filter, sum_const, nsmul_eq_mul]
  rw [pairs]
  by_cases e : E
  · simp only [e, true_and, if_true]
    rw [← sum_filter, sum_const, nsmul_eq_mul, mul_one]
    -- `n − n·(n − 1)/2 ≤ 1` for each number `n`
    have key : ∀ n : ℕ, (n : ℝ) - 1 / 2 * ((n : ℝ) * ((n : ℝ) - 1)) ≤ 1 := fun n => by
      match n with
      | 0 => norm_num
      | 1 => norm_num
      | n + 2 => push_cast; nlinarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n), mul_nonneg (Nat.cast_nonneg n : (0 : ℝ) ≤ n) (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
    exact key _
  · simp only [e, false_and, if_false, sum_const_zero, zero_sub]
    have : (0 : ℝ) ≤ (#X : ℝ) * ((#X : ℝ) - 1) := by
      rcases Nat.eq_zero_or_pos #X with h | h
      · simp [h]
      · have one : (1 : ℝ) ≤ (#X : ℝ) := by exact_mod_cast h
        exact mul_nonneg (Nat.cast_nonneg _) (by linarith)
    linarith

variable {r : ι → ℝ} (h0 : ∀ i, 0 ≤ r i) (h1 : ∀ i, r i ≤ 1) {P : κ → Finset ι} {Y : κ → Finset (Finset ι)} (inside : ∀ k, ∀ h ∈ Y k, h ⊆ P k)
include h0 h1 inside

open Classical in
omit [Fintype κ] [DecidableEq κ] in
/-- What is lost in one group, with all errors elsewhere. -/
theorem lost_in_group {seen : Finset ι → S} (answer : S → C) {bad : Finset ι → C → Prop} (k : κ) {L : ℝ} (alike : ∀ F ⊆ (P k)ᶜ, ∀ h ∈ Y k, ∀ h' ∈ Y k, seen (h ∪ F) = seen (h' ∪ F))
    (lost : ∀ F ⊆ (P k)ᶜ, ∀ c, L ≤ ∑ h ∈ (Y k).filter fun h => bad (h ∪ F) c, chance r (P k) h) :
    L ≤ ∑ T, if bad T (answer (seen T)) ∧ T ∩ P k ∈ Y k then chance r univ T else 0 := by
  have pos : ∀ T, 0 ≤ chance r (univ : Finset ι) T := chance_nonneg h0 h1 _
  set X := ((P k)ᶜ.powerset ×ˢ Y k).filter fun x => bad (x.2 ∪ x.1) (answer (seen (x.2 ∪ x.1))) with hX
  have mem : ∀ x ∈ X, x.1 ⊆ (P k)ᶜ ∧ x.2 ∈ Y k ∧ bad (x.2 ∪ x.1) (answer (seen (x.2 ∪ x.1))) := fun x hx => by
    obtain ⟨a, b⟩ := mem_filter.1 hx
    obtain ⟨a, c⟩ := mem_product.1 a
    exact ⟨mem_powerset.1 a, c, b⟩
  have inj : Set.InjOn (fun x : Finset ι × Finset ι => x.2 ∪ x.1) X := fun x hx y hy e => by
    obtain ⟨a, b⟩ := parts_inj (inside k _ (mem _ hx).2.1) (mem _ hx).1 (inside k _ (mem _ hy).2.1) (mem _ hy).1 e
    exact Prod.ext b a
  calc L = ∑ F ∈ (P k)ᶜ.powerset, chance r (P k)ᶜ F * L := by rw [← sum_mul, chance_all, one_mul]
    _ ≤ ∑ F ∈ (P k)ᶜ.powerset, chance r (P k)ᶜ F * ∑ h ∈ (Y k).filter (fun h => bad (h ∪ F) (answer (seen (h ∪ F)))), chance r (P k) h := by
        refine sum_le_sum fun F hF => mul_le_mul_of_nonneg_left ?_ (chance_nonneg h0 h1 _ _)
        have hF := mem_powerset.1 hF
        rcases (Y k).eq_empty_or_nonempty with e | ⟨h', hh'⟩
        · have := lost F hF (answer (seen F)); rwa [e, filter_empty, sum_empty] at this ⊢
        · rw [filter_congr fun h hh => by rw [alike F hF h hh h' hh']]
          exact lost F hF _
    _ = ∑ x ∈ X, chance r univ (x.2 ∪ x.1) := by
        rw [hX, sum_filter, sum_product]
        refine sum_congr rfl fun F hF => ?_
        rw [mul_sum, sum_filter]
        refine sum_congr rfl fun h hh => ?_
        split_ifs
        · rw [chance_parts r (inside k h hh) (mem_powerset.1 hF), mul_comm]
        · rfl
    _ = ∑ T ∈ X.image fun x => x.2 ∪ x.1, chance r univ T := (sum_image inj).symm
    _ ≤ _ := by
        rw [← sum_filter]
        refine sum_le_sum_of_subset_of_nonneg (fun T hT => ?_) fun T _ _ => pos T
        obtain ⟨x, hx, rfl⟩ := mem_image.1 hT
        obtain ⟨a, b, c⟩ := mem _ hx
        refine mem_filter.2 ⟨mem_univ _, c, ?_⟩
        have : (x.2 ∪ x.1) ∩ P k = x.2 := by
          ext i
          have u := @inside k _ b i; have v := @a i
          simp only [mem_inter, mem_union, mem_compl] at u v ⊢; tauto
        rwa [this]

open Classical in
omit [Fintype κ] [DecidableEq κ] inside in
/-- Errors in two groups. -/
theorem in_two_groups (k k' : κ) : (∑ T, if T ∩ P k ∈ Y k ∧ T ∩ P k' ∈ Y k' then chance r univ T else 0) ≤ ∑ h ∈ Y k, ∑ h' ∈ Y k', ∏ i ∈ h ∪ h', r i := by
  have pos : ∀ T, 0 ≤ chance r (univ : Finset ι) T := chance_nonneg h0 h1 _
  rw [← sum_filter]
  refine (sum_le_sum_of_subset_of_nonneg (t := (Y k).biUnion fun h => (Y k').biUnion fun h' => univ.powerset.filter (h ∪ h' ⊆ ·)) (fun T hT => ?_) fun T _ _ => pos T).trans ?_
  · obtain ⟨-, a, b⟩ := mem_filter.1 hT
    exact mem_biUnion.2 ⟨_, a, mem_biUnion.2 ⟨_, b, mem_filter.2 ⟨by simp, union_subset inter_subset_left inter_subset_left⟩⟩⟩
  · refine (sum_all_le pos _ _).trans (sum_le_sum fun h _ => (sum_all_le pos _ _).trans (sum_le_sum fun h' _ => le_of_eq ?_))
    exact chance_above r (subset_univ _)

open Classical in
/-- **The lower end.** -/
theorem overlaps {seen : Finset ι → S} (answer : S → C) {bad : Finset ι → C → Prop} {L : κ → ℝ} (alike : ∀ k, ∀ F ⊆ (P k)ᶜ, ∀ h ∈ Y k, ∀ h' ∈ Y k, seen (h ∪ F) = seen (h' ∪ F))
    (lost : ∀ k, ∀ F ⊆ (P k)ᶜ, ∀ c, L k ≤ ∑ h ∈ (Y k).filter fun h => bad (h ∪ F) c, chance r (P k) h) :
    (∑ k, L k) - 1 / 2 * (∑ k, ∑ k' ∈ univ.erase k, ∑ h ∈ Y k, ∑ h' ∈ Y k', ∏ i ∈ h ∪ h', r i) ≤ ∑ T, if bad T (answer (seen T)) then chance r univ T else 0 := by
  have pos : ∀ T, 0 ≤ chance r (univ : Finset ι) T := chance_nonneg h0 h1 _
  have one := sum_le_sum fun k (_ : k ∈ (univ : Finset κ)) => lost_in_group h0 h1 inside answer (bad := bad) k (alike k) (lost k)
  have two := sum_le_sum fun k (_ : k ∈ (univ : Finset κ)) => sum_le_sum fun k' (_ : k' ∈ univ.erase k) => in_two_groups h0 h1 (P := P) (Y := Y) k k'
  have all : ∑ T, chance r univ T * ((∑ k, if bad T (answer (seen T)) ∧ T ∩ P k ∈ Y k then (1 : ℝ) else 0) -
      1 / 2 * (∑ k, ∑ k' ∈ univ.erase k, if T ∩ P k ∈ Y k ∧ T ∩ P k' ∈ Y k' then (1 : ℝ) else 0)) ≤ ∑ T, if bad T (answer (seen T)) then chance r univ T else 0 := by
    refine sum_le_sum fun T _ => ?_
    have h := mul_le_mul_of_nonneg_left (count_twice (fun k => T ∩ P k ∈ Y k) (bad T (answer (seen T)))) (pos T)
    have e : chance r univ T * (if bad T (answer (seen T)) then (1 : ℝ) else 0) = if bad T (answer (seen T)) then chance r univ T else 0 := by split_ifs <;> simp
    rw [← e]
    convert h
  refine le_trans ?_ all
  have e1 : ∑ T, chance r univ T * (∑ k, if bad T (answer (seen T)) ∧ T ∩ P k ∈ Y k then (1 : ℝ) else 0) =
      ∑ k, ∑ T, if bad T (answer (seen T)) ∧ T ∩ P k ∈ Y k then chance r univ T else 0 := by
    rw [sum_comm]
    exact sum_congr rfl fun T _ => by rw [mul_sum]; exact sum_congr rfl fun k _ => by split_ifs <;> simp
  have e2 : ∑ T, chance r univ T * (∑ k, ∑ k' ∈ univ.erase k, if T ∩ P k ∈ Y k ∧ T ∩ P k' ∈ Y k' then (1 : ℝ) else 0) =
      ∑ k, ∑ k' ∈ univ.erase k, ∑ T, if T ∩ P k ∈ Y k ∧ T ∩ P k' ∈ Y k' then chance r univ T else 0 := by
    rw [sum_congr rfl fun k _ => sum_comm, sum_comm]
    refine sum_congr rfl fun T _ => ?_
    rw [mul_sum]
    refine sum_congr rfl fun k _ => ?_
    rw [mul_sum]
    exact sum_congr rfl fun k' _ => by split_ifs <;> simp
  have split : ∑ T, chance r univ T * ((∑ k, if bad T (answer (seen T)) ∧ T ∩ P k ∈ Y k then (1 : ℝ) else 0) -
      1 / 2 * (∑ k, ∑ k' ∈ univ.erase k, if T ∩ P k ∈ Y k ∧ T ∩ P k' ∈ Y k' then (1 : ℝ) else 0)) =
      (∑ T, chance r univ T * (∑ k, if bad T (answer (seen T)) ∧ T ∩ P k ∈ Y k then (1 : ℝ) else 0)) -
        1 / 2 * ∑ T, chance r univ T * (∑ k, ∑ k' ∈ univ.erase k, if T ∩ P k ∈ Y k ∧ T ∩ P k' ∈ Y k' then (1 : ℝ) else 0) := by
    rw [mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun T _ => by ring
  rw [split, e1, e2]
  linarith
end LogicalQ.Layers.Far
