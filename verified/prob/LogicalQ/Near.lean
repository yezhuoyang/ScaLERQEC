import LogicalQ.Overlaps
/-!
# The lower end from groups of few errors, with numbers

The places have probabilities `r i` between `m i·u·(1 − m i·u)` and `m i·U`, with whole numbers `m i`.  From them come

* `chance_least`: how likely the errors `h` are, and no other of the group,
* `lost_least`: how likely it is that an answer is about another class of the group,
* `union_most`: how likely two groups are at once.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Layers.Far
open Finset
variable {ι κ C S G : Type*} [DecidableEq ι]

/-- The probabilities of the places, compared with whole numbers. -/
structure Shares (r : ι → ℝ) (m : ι → ℕ) (u U : ℝ) : Prop where
  pos : 0 ≤ u
  more : u ≤ U
  nonneg : ∀ i, 0 ≤ r i
  one : ∀ i, r i ≤ 1
  low : ∀ i, m i * u * (1 - m i * u) ≤ r i
  high : ∀ i, r i ≤ m i * U

variable {r : ι → ℝ} {m : ι → ℕ} {u U : ℝ}

/-- `1 − Σ x ≤ Π (1 − x)` -/
theorem prod_least {x : ι → ℝ} (P : Finset ι) (h0 : ∀ i ∈ P, 0 ≤ x i) (h1 : ∀ i ∈ P, x i ≤ 1) : 1 - ∑ i ∈ P, x i ≤ ∏ i ∈ P, (1 - x i) := by
  induction P using Finset.induction_on with
  | empty => simp
  | insert a P no ih =>
    have ih := ih (fun i hi => h0 i (mem_insert_of_mem hi)) fun i hi => h1 i (mem_insert_of_mem hi)
    have a0 := h0 a (mem_insert_self _ _); have a1 := h1 a (mem_insert_self _ _)
    have s0 : 0 ≤ ∑ i ∈ P, x i := sum_nonneg fun i hi => h0 i (mem_insert_of_mem hi)
    rw [sum_insert no, prod_insert no]
    nlinarith

/-- The errors `h` of the group happen, and no others of the places `P`. -/
theorem chance_least (s : Shares r m u U) {P h : Finset ι} (inside : h ⊆ P) {most : ℕ} (sum : ∑ i ∈ P, m i ≤ most) (few : most * U ≤ 1) :
    ((∏ i ∈ h, m i : ℕ) : ℝ) * (u ^ #h * (1 - most * U)) ≤ chance r P h := by
  have U0 : 0 ≤ U := s.pos.trans s.more
  have each : ∀ i ∈ P, (m i : ℝ) * U ≤ 1 := fun i hi => by
    have : m i ≤ most := (single_le_sum (f := m) (fun _ _ => Nat.zero_le _) hi).trans sum
    have : (m i : ℝ) ≤ most := by exact_mod_cast this
    nlinarith
  have small : ∀ i ∈ P, (m i : ℝ) * u ≤ m i * U := fun i _ => mul_le_mul_of_nonneg_left s.more (Nat.cast_nonneg _)
  have all : 1 - most * U ≤ ∏ i ∈ P, (1 - (m i : ℝ) * U) := by
    refine le_trans ?_ (prod_least P (fun i _ => mul_nonneg (Nat.cast_nonneg _) U0) each)
    rw [← sum_mul, ← Nat.cast_sum]
    have : ((∑ i ∈ P, m i : ℕ) : ℝ) ≤ most := by exact_mod_cast sum
    nlinarith
  have a : (∏ i ∈ h, ((m i : ℝ) * u)) * ∏ i ∈ h, (1 - (m i : ℝ) * U) ≤ ∏ i ∈ h, r i := by
    rw [← prod_mul_distrib]
    refine prod_le_prod (fun i hi => mul_nonneg (mul_nonneg (Nat.cast_nonneg _) s.pos) (sub_nonneg.2 (each i (inside hi)))) fun i hi => le_trans ?_ (s.low i)
    exact mul_le_mul_of_nonneg_left (sub_le_sub_left (small i (inside hi)) 1) (mul_nonneg (Nat.cast_nonneg _) s.pos)
  have b : ∏ i ∈ P \ h, (1 - (m i : ℝ) * U) ≤ ∏ i ∈ P \ h, (1 - r i) :=
    prod_le_prod (fun i hi => sub_nonneg.2 (each i (sdiff_subset hi))) fun i _ => sub_le_sub_left (s.high i) 1
  have c : (∏ i ∈ h, (1 - (m i : ℝ) * U)) * ∏ i ∈ P \ h, (1 - (m i : ℝ) * U) = ∏ i ∈ P, (1 - (m i : ℝ) * U) := by
    rw [mul_comm, prod_sdiff inside]
  have d : ((∏ i ∈ h, m i : ℕ) : ℝ) * u ^ #h = ∏ i ∈ h, ((m i : ℝ) * u) := by rw [prod_mul_distrib, prod_const, Nat.cast_prod]
  have d0 : 0 ≤ ∏ i ∈ h, ((m i : ℝ) * u) := prod_nonneg fun i _ => mul_nonneg (Nat.cast_nonneg _) s.pos
  have b0 : 0 ≤ ∏ i ∈ P \ h, (1 - (m i : ℝ) * U) := prod_nonneg fun i hi => sub_nonneg.2 (each i (sdiff_subset hi))
  calc _ = (∏ i ∈ h, ((m i : ℝ) * u)) * (1 - most * U) := by rw [← d, mul_assoc]
    _ ≤ (∏ i ∈ h, ((m i : ℝ) * u)) * ∏ i ∈ P, (1 - (m i : ℝ) * U) := mul_le_mul_of_nonneg_left all d0
    _ = ((∏ i ∈ h, ((m i : ℝ) * u)) * ∏ i ∈ h, (1 - (m i : ℝ) * U)) * ∏ i ∈ P \ h, (1 - (m i : ℝ) * U) := by rw [← c, mul_assoc]
    _ ≤ (∏ i ∈ h, r i) * ∏ i ∈ P \ h, (1 - r i) := mul_le_mul a b b0 (prod_nonneg fun i _ => s.nonneg i)

/-- **What a group loses**, for each answer `c`: of two errors with different classes, `bad` holds for one. -/
theorem lost_least (s : Shares r m u U) {Y : Finset (Finset ι)} {P : Finset ι} (inside : ∀ h ∈ Y, h ⊆ P) {w most : ℕ} (size : ∀ h ∈ Y, #h = w)
    (sum : ∑ i ∈ P, m i ≤ most) (few : most * U ≤ 1) {class_ : Finset ι → G} [DecidableEq G] {bad : Finset ι → Prop} [DecidablePred bad]
    (twin : ∀ h ∈ Y, ∀ h' ∈ Y, class_ h ≠ class_ h' → bad h ∨ bad h') {A : ℕ} (all : A ≤ ∑ h ∈ Y, ∏ i ∈ h, m i)
    (other : ∀ h' ∈ Y, A ≤ ∑ h ∈ Y with class_ h ≠ class_ h', ∏ i ∈ h, m i) :
    (A : ℝ) * (u ^ w * (1 - most * U)) ≤ ∑ h ∈ Y with bad h, chance r P h := by
  have X0 : 0 ≤ u ^ w * (1 - most * U) := mul_nonneg (pow_nonneg s.pos _) (sub_nonneg.2 few)
  have key : A ≤ ∑ h ∈ Y with bad h, ∏ i ∈ h, m i := by
    by_cases good : ∀ h ∈ Y, bad h
    · rwa [filter_true_of_mem good]
    · push Not at good
      obtain ⟨h', hh', no⟩ := good
      refine (other h' hh').trans (sum_le_sum_of_subset fun h hh => ?_)
      obtain ⟨a, b⟩ := mem_filter.1 hh
      exact mem_filter.2 ⟨a, (twin h a h' hh' b).resolve_right no⟩
  calc (A : ℝ) * _ ≤ ((∑ h ∈ Y with bad h, ∏ i ∈ h, m i : ℕ) : ℝ) * (u ^ w * (1 - most * U)) := mul_le_mul_of_nonneg_right (by exact_mod_cast key) X0
    _ = ∑ h ∈ Y with bad h, ((∏ i ∈ h, m i : ℕ) : ℝ) * (u ^ w * (1 - most * U)) := by rw [Nat.cast_sum, sum_mul]
    _ ≤ _ := sum_le_sum fun h hh => by
      have hh := (mem_filter.1 hh).1
      rw [← size h hh]; exact chance_least s (inside h hh) sum few

/-- **Two sets of three errors at once**, by how many errors they share. -/
theorem union_most (s : Shares r m u U) {H : Finset (Finset ι)} (size : ∀ h ∈ H, #h = 3) {two one all : ℕ}
    (share2 : ∑ h ∈ H, ∑ h' ∈ H with #(h ∩ h') = 2, ∏ i ∈ h ∪ h', m i ≤ two) (share1 : ∑ h ∈ H, ∑ h' ∈ H with #(h ∩ h') = 1, ∏ i ∈ h ∪ h', m i ≤ one)
    (sum : ∑ h ∈ H, ∏ i ∈ h, m i ≤ all) :
    ∑ h ∈ H, ∑ h' ∈ H.erase h, ∏ i ∈ h ∪ h', r i ≤ two * U ^ 4 + one * U ^ 5 + all ^ 2 * U ^ 6 := by
  have U0 : 0 ≤ U := s.pos.trans s.more
  have most : ∀ X : Finset ι, ∏ i ∈ X, r i ≤ ((∏ i ∈ X, m i : ℕ) : ℝ) * U ^ #X := fun X => by
    rw [Nat.cast_prod, ← prod_const, ← prod_mul_distrib]
    exact prod_le_prod (fun i _ => s.nonneg i) fun i _ => s.high i
  have each : ∀ h ∈ H, ∀ h' ∈ H.erase h, ∏ i ∈ h ∪ h', r i ≤ ((if #(h ∩ h') = 2 then ∏ i ∈ h ∪ h', m i else 0 : ℕ) : ℝ) * U ^ 4 +
      ((if #(h ∩ h') = 1 then ∏ i ∈ h ∪ h', m i else 0 : ℕ) : ℝ) * U ^ 5 + (((∏ i ∈ h, m i) * ∏ i ∈ h', m i : ℕ) : ℝ) * U ^ 6 := fun h hh h' hh' => by
    obtain ⟨ne, hh'⟩ := mem_erase.1 hh'
    have a := size h hh; have b := size h' hh'
    have c := card_union_add_card_inter h h'
    have less : #(h ∩ h') ≠ 3 := fun e => ne (by
      have e1 : h ∩ h' = h := eq_of_subset_of_card_le inter_subset_left (by omega)
      have e2 : h ∩ h' = h' := eq_of_subset_of_card_le inter_subset_right (by omega)
      rw [← e2, e1])
    have le : #(h ∩ h') ≤ 3 := (card_le_card inter_subset_left).trans a.le
    have last : (0 : ℝ) ≤ (((∏ i ∈ h, m i) * ∏ i ∈ h', m i : ℕ) : ℝ) * U ^ 6 := by positivity
    have := most (h ∪ h')
    obtain e | e | e : #(h ∩ h') = 2 ∨ #(h ∩ h') = 1 ∨ #(h ∩ h') = 0 := by omega
    · rw [show #(h ∪ h') = 4 by omega] at this
      rw [if_pos e, if_neg (by omega), Nat.cast_zero, zero_mul, add_zero]; linarith
    · rw [show #(h ∪ h') = 5 by omega] at this
      rw [if_neg (by omega), if_pos e, Nat.cast_zero, zero_mul, zero_add]; linarith
    · rw [show #(h ∪ h') = 6 by omega, prod_union (f := m) (disjoint_iff_inter_eq_empty.2 (card_eq_zero.1 e))] at this
      rw [if_neg (by omega), if_neg (by omega), Nat.cast_zero, zero_mul, zero_mul, zero_add, zero_add]; exact this
  have n2 : (0 : ℝ) ≤ U ^ 4 := by positivity
  have n1 : (0 : ℝ) ≤ U ^ 5 := by positivity
  have n0 : (0 : ℝ) ≤ U ^ 6 := by positivity
  have wide (f : Finset ι → Finset ι → ℕ) : ∑ h ∈ H, ∑ h' ∈ H.erase h, f h h' ≤ ∑ h ∈ H, ∑ h' ∈ H, f h h' := sum_le_sum fun h _ => sum_le_sum_of_subset (erase_subset _ _)
  have i2 := (wide fun h h' => if #(h ∩ h') = 2 then ∏ i ∈ h ∪ h', m i else 0).trans (le_of_eq_of_le (sum_congr rfl fun h _ => (sum_filter _ _).symm) share2)
  have i1 := (wide fun h h' => if #(h ∩ h') = 1 then ∏ i ∈ h ∪ h', m i else 0).trans (le_of_eq_of_le (sum_congr rfl fun h _ => (sum_filter _ _).symm) share1)
  have i0 := (wide fun h h' => (∏ i ∈ h, m i) * ∏ i ∈ h', m i).trans (le_of_eq_of_le (sum_mul_sum ..).symm (Nat.mul_le_mul sum sum))
  refine (sum_le_sum fun h hh => sum_le_sum (each h hh)).trans ?_
  simp only [sum_add_distrib, ← sum_mul, ← Nat.cast_sum]
  refine add_le_add (add_le_add (mul_le_mul_of_nonneg_right (by exact_mod_cast i2) n2) (mul_le_mul_of_nonneg_right (by exact_mod_cast i1) n1)) (mul_le_mul_of_nonneg_right ?_ n0)
  rw [sq]; exact_mod_cast i0
/-- **The lower end from groups**: `A k` of the ways of the group `k` are lost with every answer, its places have the shares `near k` together, and `two`, `one` and `all`
count the ways of two sets that share two errors, one error, or none. -/
theorem groups_least [Fintype ι] [Fintype κ] [DecidableEq κ] [DecidableEq G] (s : Shares r m u U) {Y : κ → Finset (Finset ι)} (size : ∀ k, ∀ h ∈ Y k, #h = 3)
    (apart : ∀ k k', k ≠ k' → Disjoint (Y k) (Y k')) {near A : κ → ℕ} (sum : ∀ k, ∑ i ∈ (Y k).biUnion id, m i ≤ near k) (few : ∀ k, near k * U ≤ 1) {class_ : Finset ι → G}
    (own : ∀ k, A k ≤ ∑ h ∈ Y k, ∏ i ∈ h, m i) (other : ∀ k, ∀ h' ∈ Y k, A k ≤ ∑ h ∈ Y k with class_ h ≠ class_ h', ∏ i ∈ h, m i)
    {seen : Finset ι → S} (answer : S → C) {bad : Finset ι → C → Prop} (twin : ∀ T T' c, class_ T ≠ class_ T' → bad T c ∨ bad T' c)
    (alike : ∀ k, ∀ F ⊆ ((Y k).biUnion id)ᶜ, ∀ h ∈ Y k, ∀ h' ∈ Y k, seen (h ∪ F) = seen (h' ∪ F))
    (unlike : ∀ k, ∀ F ⊆ ((Y k).biUnion id)ᶜ, ∀ h ∈ Y k, ∀ h' ∈ Y k, class_ h ≠ class_ h' → class_ (h ∪ F) ≠ class_ (h' ∪ F)) {two one all : ℕ}
    (share2 : ∑ h ∈ univ.biUnion Y, ∑ h' ∈ univ.biUnion Y with #(h ∩ h') = 2, ∏ i ∈ h ∪ h', m i ≤ two)
    (share1 : ∑ h ∈ univ.biUnion Y, ∑ h' ∈ univ.biUnion Y with #(h ∩ h') = 1, ∏ i ∈ h ∪ h', m i ≤ one) (ways : ∑ h ∈ univ.biUnion Y, ∏ i ∈ h, m i ≤ all) :
    ((∑ k, A k : ℕ) : ℝ) * u ^ 3 - ((∑ k, A k * near k : ℕ) : ℝ) * u ^ 3 * U - 1 / 2 * (two * U ^ 4 + one * U ^ 5 + all ^ 2 * U ^ 6) ≤
      ∑ T, open Classical in if bad T (answer (seen T)) then chance r univ T else 0 := by
  classical
  have inside : ∀ k, ∀ h ∈ Y k, h ⊆ (Y k).biUnion id := fun k h hh i hi => mem_biUnion.2 ⟨h, hh, hi⟩
  have main := overlaps s.nonneg s.one inside answer (bad := bad) (L := fun k => (A k : ℝ) * (u ^ 3 * (1 - near k * U))) alike fun k F hF c =>
    lost_least s (inside k) (size k) (sum k) (few k) (class_ := class_) (bad := fun h => bad (h ∪ F) c) (fun h hh h' hh' ne => twin _ _ c (unlike k F hF h hh h' hh' ne)) (own k) (other k)
  have more : ∑ k, ∑ k' ∈ univ.erase k, ∑ h ∈ Y k, ∑ h' ∈ Y k', ∏ i ∈ h ∪ h', r i ≤ ∑ h ∈ univ.biUnion Y, ∑ h' ∈ (univ.biUnion Y).erase h, ∏ i ∈ h ∪ h', r i := by
    rw [sum_biUnion fun k _ k' _ ne => apart k k' ne]
    refine sum_le_sum fun k _ => ?_
    rw [sum_comm]
    refine sum_le_sum fun h hh => ?_
    rw [← sum_biUnion fun a _ b _ ne => apart a b ne]
    refine sum_le_sum_of_subset_of_nonneg (fun h' hh' => ?_) fun h' _ _ => prod_nonneg fun i _ => s.nonneg i
    obtain ⟨k', hk', hh'⟩ := mem_biUnion.1 hh'
    exact mem_erase.2 ⟨fun e => disjoint_left.1 (apart k' k (mem_erase.1 hk').1) hh' (e ▸ hh), mem_biUnion.2 ⟨k', mem_univ _, hh'⟩⟩
  have three : ∀ h ∈ univ.biUnion Y, #h = 3 := fun h hh => by obtain ⟨k, -, hh⟩ := mem_biUnion.1 hh; exact size k h hh
  have second := more.trans (union_most s three share2 share1 ways)
  refine le_trans ?_ main
  have first : ∑ k, (A k : ℝ) * (u ^ 3 * (1 - near k * U)) = ((∑ k, A k : ℕ) : ℝ) * u ^ 3 - ((∑ k, A k * near k : ℕ) : ℝ) * u ^ 3 * U := by
    push_cast
    rw [sum_mul, sum_mul, sum_mul, ← sum_sub_distrib]
    exact sum_congr rfl fun k _ => by ring
  rw [first]
  linarith
end LogicalQ.Layers.Far
