import LogicalQ.FarErrors
/-!
# How often two ways share errors

The ways `H` are sets of three errors, and an error `i` has `m i` parts.  Two ways that share two errors have a pair of errors in common: a list of the pairs, each with all errors that make it a
way, gives a bound for these (`share_two`).  Two ways that share one error: `share_one`.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Layers.Far
open Finset
variable {ι : Type*} [DecidableEq ι]

theorem sum_biUnion_most {α β : Type*} [DecidableEq α] (f : α → ℕ) (s : Finset β) (g : β → Finset α) : ∑ a ∈ s.biUnion g, f a ≤ ∑ b ∈ s, ∑ a ∈ g b, f a := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert b s no ih =>
    rw [biUnion_insert, sum_insert no]
    refine le_trans ?_ (Nat.add_le_add_left ih _)
    rw [← sum_union_inter]; exact Nat.le_add_right _ _

theorem sum_image_most {α β : Type*} [DecidableEq α] (f : α → ℕ) (s : Finset β) (g : β → α) : ∑ a ∈ s.image g, f a ≤ ∑ b ∈ s, f (g b) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert b s no ih =>
    rw [image_insert, sum_insert no]
    by_cases h : g b ∈ s.image g
    · rw [insert_eq_of_mem h]; omega
    · rw [sum_insert h]; omega

theorem sum_toFinset_most {α : Type*} [DecidableEq α] (f : α → ℕ) : ∀ l : List α, ∑ a ∈ l.toFinset, f a ≤ (l.map f).sum
  | [] => by simp
  | a :: l => by
    have ih := sum_toFinset_most f l
    rw [List.toFinset_cons, List.map_cons, List.sum_cons]
    by_cases h : a ∈ l.toFinset
    · rw [insert_eq_of_mem h]; omega
    · rw [sum_insert h]; omega

/-- Two different errors of a set, each with its parts. -/
theorem sum_different (m : ι → ℕ) (C : Finset ι) : ∑ t ∈ (C ×ˢ C).filter (fun t => t.1 ≠ t.2), m t.1 * m t.2 = (∑ c ∈ C, m c) ^ 2 - ∑ c ∈ C, m c ^ 2 := by
  have all : ∑ t ∈ C ×ˢ C, m t.1 * m t.2 = (∑ c ∈ C, m c) ^ 2 := by rw [sq, sum_mul_sum, sum_product]
  have same : ∑ t ∈ (C ×ˢ C).filter (fun t => ¬ t.1 ≠ t.2), m t.1 * m t.2 = ∑ c ∈ C, m c ^ 2 := by
    refine sum_nbij' (fun t => t.1) (fun c => (c, c)) (fun t ht => ?_) (fun c hc => ?_) (fun t ht => ?_) (fun c _ => rfl) fun t ht => ?_
    · exact (mem_product.1 (mem_filter.1 ht).1).1
    · simp [hc]
    · have := not_not.1 (mem_filter.1 ht).2; exact Prod.ext rfl this
    · have := not_not.1 (mem_filter.1 ht).2; rw [← this, sq]
  have := sum_filter_add_sum_filter_not (C ×ˢ C) (fun t => t.1 ≠ t.2) fun t => m t.1 * m t.2
  omega

variable {H : Finset (Finset ι)} (size : ∀ h ∈ H, #h = 3)
include size

/-- **Ways that share two errors.**  `Q` has each pair `x` that is a part of a way, with all errors that make it a way. -/
theorem share_two (m : ι → ℕ) (Q : List (Finset ι × Finset ι)) (cover : ∀ x, (∃ h ∈ H, ∃ c ∈ h, h.erase c = x) → ∃ q ∈ Q, q.1 = x ∧ ∀ h ∈ H, ∀ c ∈ h, h.erase c = x → c ∈ q.2) :
    ∑ h ∈ H, ∑ h' ∈ H with #(h ∩ h') = 2, ∏ i ∈ h ∪ h', m i ≤ (Q.map fun q => (∏ i ∈ q.1, m i) * ((∑ c ∈ q.2, m c) ^ 2 - ∑ c ∈ q.2, m c ^ 2)).sum := by
  set T : Finset ι × Finset ι → Finset (ι × ι) := fun q => ((q.2 ×ˢ q.2).filter fun t => t.1 ≠ t.2).filter fun t => t.1 ∉ q.1 ∧ t.2 ∉ q.1
  set f : Finset ι × Finset ι → ℕ := fun x => ∏ i ∈ x.1 ∪ x.2, m i
  have pairs : ∑ h ∈ H, ∑ h' ∈ H with #(h ∩ h') = 2, ∏ i ∈ h ∪ h', m i = ∑ x ∈ (H ×ˢ H).filter (fun x => #(x.1 ∩ x.2) = 2), f x := by
    rw [sum_filter, sum_product]
    exact sum_congr rfl fun h _ => sum_filter _ _
  have sub : (H ×ˢ H).filter (fun x => #(x.1 ∩ x.2) = 2) ⊆ Q.toFinset.biUnion fun q => (T q).image fun t => (insert t.1 q.1, insert t.2 q.1) := by
    rintro ⟨h, h'⟩ hx
    obtain ⟨hx, two⟩ := mem_filter.1 hx
    obtain ⟨hh, hh'⟩ := mem_product.1 hx
    simp only at two hh hh'
    have part : ∀ g ∈ H, h ∩ h' ⊆ g → ∃ c ∈ g, g.erase c = h ∩ h' := fun g hg sub => by
      have : #(g \ (h ∩ h')) = 1 := by rw [card_sdiff_of_subset sub, two, size g hg]
      obtain ⟨c, hc⟩ := card_eq_one.1 this
      have mem : c ∈ g \ (h ∩ h') := hc ▸ mem_singleton_self c
      refine ⟨c, (mem_sdiff.1 mem).1, ?_⟩
      rw [erase_eq, ← hc, sdiff_sdiff_eq_self sub]
    obtain ⟨c, hc, e⟩ := part h hh inter_subset_left
    obtain ⟨c', hc', e'⟩ := part h' hh' inter_subset_right
    obtain ⟨q, hq, qe, all⟩ := cover (h ∩ h') ⟨h, hh, c, hc, e⟩
    refine mem_biUnion.2 ⟨q, List.mem_toFinset.2 hq, mem_image.2 ⟨(c, c'), mem_filter.2 ⟨mem_filter.2 ⟨mem_product.2 ⟨all h hh c hc e, all h' hh' c' hc' e'⟩, ?_⟩, ?_⟩, ?_⟩⟩
    · intro same
      simp only at same
      have : c ∈ h ∩ h' := mem_inter.2 ⟨hc, same ▸ hc'⟩
      rw [← e] at this
      exact notMem_erase c h this
    · simp only [qe]
      exact ⟨fun x => notMem_erase c h (e ▸ x), fun x => notMem_erase c' h' (e' ▸ x)⟩
    · simp only [qe]
      exact Prod.ext (by rw [← e]; exact insert_erase hc) (by rw [← e']; exact insert_erase hc')
  rw [pairs]
  refine (sum_le_sum_of_subset sub).trans ((sum_biUnion_most _ _ _).trans ((sum_le_sum fun q _ => (sum_image_most _ _ _).trans ?_).trans (sum_toFinset_most _ Q)))
  rw [← sum_different, mul_sum]
  refine le_trans (le_of_eq (sum_congr rfl fun t ht => ?_)) (sum_le_sum_of_subset (filter_subset _ _))
  obtain ⟨ht, no, no'⟩ := mem_filter.1 ht
  have ne := (mem_filter.1 ht).2
  show ∏ i ∈ insert t.1 q.1 ∪ insert t.2 q.1, m i = _
  have e : insert t.1 q.1 ∪ insert t.2 q.1 = insert t.1 (insert t.2 q.1) := by
    ext i; simp only [mem_union, mem_insert]; tauto
  rw [e, prod_insert (by simp only [mem_insert, not_or]; exact ⟨ne, no⟩), prod_insert no']
  ring

/-- **Ways that share one error.** -/
theorem share_one (m : ι → ℕ) {most : ℕ} (one : ∀ a, ∑ h ∈ H with a ∈ h, ∏ i ∈ h.erase a, m i ≤ most) :
    ∑ h ∈ H, ∑ h' ∈ H with #(h ∩ h') = 1, ∏ i ∈ h ∪ h', m i ≤ 3 * most * ∑ h ∈ H, ∏ i ∈ h, m i := by
  rw [mul_sum]
  refine sum_le_sum fun h hh => ?_
  have cover : H.filter (fun h' => #(h ∩ h') = 1) ⊆ h.biUnion fun a => H.filter fun h' => a ∈ h' ∧ h ∩ h' = {a} := fun h' hh' => by
    obtain ⟨hh', e⟩ := mem_filter.1 hh'
    obtain ⟨a, ha⟩ := card_eq_one.1 e
    have mem : a ∈ h ∩ h' := ha ▸ mem_singleton_self a
    exact mem_biUnion.2 ⟨a, (mem_inter.1 mem).1, mem_filter.2 ⟨hh', (mem_inter.1 mem).2, ha⟩⟩
  refine (sum_le_sum_of_subset cover).trans ((sum_biUnion_most _ _ _).trans ?_)
  have each : ∀ a ∈ h, ∑ h' ∈ H with a ∈ h' ∧ h ∩ h' = {a}, ∏ i ∈ h ∪ h', m i ≤ most * ∏ i ∈ h, m i := fun a _ => by
    refine le_trans ?_ (Nat.mul_le_mul_right _ (one a))
    rw [sum_mul]
    refine le_trans (le_of_eq (sum_congr rfl fun h' hh' => ?_)) (sum_le_sum_of_subset fun h' hh' => mem_filter.2 ⟨(mem_filter.1 hh').1, (mem_filter.1 hh').2.1⟩)
    obtain ⟨-, mem, e⟩ := mem_filter.1 hh'
    have rest : h' \ h = h'.erase a := by
      rw [erase_eq, ← e]
      ext i; simp only [mem_sdiff, mem_inter]; tauto
    rw [← union_sdiff_self_eq_union, prod_union disjoint_sdiff, rest, mul_comm]
  refine (sum_le_sum each).trans (le_of_eq ?_)
  rw [sum_const, size h hh, smul_eq_mul]; ring
end LogicalQ.Layers.Far
