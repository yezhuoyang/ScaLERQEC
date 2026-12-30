import LogicalQ.RoundSets
/-!
# In how many ways lit checks can be put out

A set of errors that lights no check, and that is not made of two such sets, is a `Piece`.  Here each error lights three checks, at most `r` errors light the same
check, and two errors have at most one check in common.  Some errors `x` are given, and they light `l` checks.  Then `F k l` bounds how many pieces have the errors `x` and
`k` more.  `F` is a table, and `Table` is all that has to be checked: take a lit check, and look at the errors there.  `a₂` of them put out two other checks,
`a₁` put out one, and the others none.  All these other checks are different, so `a₁ + 2·a₂ < l`.
-/
namespace LogicalQ.Layers
open Finset
variable {n m : ℕ}

/-- What sets of errors light, if each single error `q` lights `M q`. -/
def act (M : Fin n → Bits m) : Bits n →+ Bits m where
  toFun x := fun i => ∑ q, x q * M q i
  map_zero' := by funext i; simp
  map_add' x y := by funext i; simp [add_mul, sum_add_distrib]

theorem act_one (M : Fin n → Bits m) (q : Fin n) : act M (Pi.single q 1) = M q := by
  funext i
  show ∑ q', (Pi.single q 1 : Bits n) q' * M q' i = _
  rw [sum_eq_single q (fun q' _ h => by rw [Pi.single_eq_of_ne h, zero_mul]) fun h => absurd (mem_univ q) h, Pi.single_eq_same, one_mul]

/-- The table `F` is large enough, for up to `K` more errors. -/
structure Table (r K : ℕ) (F : ℕ → ℕ → ℕ) : Prop where
  none : 1 ≤ F 0 0
  next : ∀ k < K, ∀ l a₁ a₂, a₁ + a₂ ≤ r → a₁ + 2 * a₂ ≤ l → a₂ * F k (l - 2) + a₁ * F k l + (r - a₁ - a₂) * F k (l + 2) ≤ F (k + 1) (l + 1)

/-- The graph: each error lights three checks, `r` errors at a check, and no two errors with two checks in common. -/
structure Sparse (r : ℕ) (M : Fin n → Bits m) : Prop where
  three : ∀ q, wt (M q) = 3
  few : ∀ v, (univ.filter fun q => M q v ≠ 0).card ≤ r
  apart : ∀ q q', q ≠ q' → ∀ v u, v ≠ u → M q v ≠ 0 → M q u ≠ 0 → M q' v ≠ 0 → M q' u = 0

/-- One more error. -/
theorem part_more {x z : Bits n} {q : Fin n} (part : Part x z) (no : x q = 0) (yes : z q ≠ 0) :
    Part (x + Pi.single q 1) z ∧ wt (x + Pi.single q 1) = wt x + 1 ∧ x + Pi.single q 1 ≠ 0 := by
  classical
  have here : (x + Pi.single q 1 : Bits n) q = 1 := by rw [Pi.add_apply, no, Pi.single_eq_same, zero_add]
  have other : ∀ q', q' ≠ q → (x + Pi.single q 1 : Bits n) q' = x q' := fun q' h => by rw [Pi.add_apply, Pi.single_eq_of_ne h, add_zero]
  refine ⟨fun q' h => ?_, ?_, fun h => ?_⟩
  · by_cases e : q' = q
    · subst e; exact yes
    · rw [other q' e] at h; exact part q' h
  · have : (univ.filter fun q' => (x + Pi.single q 1 : Bits n) q' ≠ 0) = insert q (univ.filter fun q' => x q' ≠ 0) := by
      ext q'
      simp only [mem_filter, mem_univ, true_and, mem_insert]
      by_cases e : q' = q
      · subst e; simp [here]
      · rw [other q' e]; simp [e]
    rw [wt, this, card_insert_of_notMem (by simp [no]), wt]
  · rw [h] at here; exact absurd (show (0 : ZMod 2) = 1 from here) (by decide)

/-- An error that is missing at a lit check. -/
theorem missing {M : Fin n → Bits m} {x z : Bits n} (closed : act M z = 0) (part : Part x z) {v : Fin m} (lit : act M x v ≠ 0) : ∃ q, M q v ≠ 0 ∧ x q = 0 ∧ z q ≠ 0 := by
  have h : act M (z - x) v ≠ 0 := by rw [map_sub, closed, zero_sub, Pi.neg_apply]; exact neg_ne_zero.2 lit
  obtain ⟨q, -, hq⟩ := exists_ne_zero_of_sum_ne_zero (show ∑ q, (z - x) q * M q v ≠ 0 from h)
  have bit : ∀ a b : ZMod 2, (a ≠ 0 → b ≠ 0) → b - a ≠ 0 → a = 0 ∧ b ≠ 0 := by decide
  exact ⟨q, right_ne_zero_of_mul hq, bit _ _ (part q) (left_ne_zero_of_mul hq)⟩

/-- What is lit after one more error. -/
theorem wt_more (a b : Bits m) : wt (a + b) + 2 * (univ.filter fun i => a i ≠ 0 ∧ b i ≠ 0).card = wt a + wt b := by
  classical
  have bit : ∀ a b : ZMod 2, (if a + b ≠ 0 then 1 else 0) + 2 * (if a ≠ 0 ∧ b ≠ 0 then 1 else 0) = (if a ≠ 0 then 1 else 0) + if b ≠ 0 then 1 else 0 := by decide
  simp only [wt, card_filter]
  rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => bit (a i) (b i)

section
variable {M : Fin n → Bits m} {r K : ℕ} {F : ℕ → ℕ → ℕ}

open Classical in
/-- **The bound**: `k` more errors, for `l` lit checks. -/
theorem close (T : Table r K F) (G : Sparse r M) : ∀ k ≤ K, ∀ x : Bits n, x ≠ 0 → (univ.filter fun z => Piece (act M) z ∧ Part x z ∧ wt z = wt x + k).card ≤ F k (wt (act M x)) := by
  intro k
  induction k with
  | zero =>
    intro _ x _
    by_cases dark : act M x = 0
    · rw [dark, wt_zero]
      refine le_trans (card_le_one.2 fun z hz z' hz' => ?_) T.none
      obtain ⟨-, -, h1, h2⟩ := mem_filter.1 hz
      obtain ⟨-, -, h3, h4⟩ := mem_filter.1 hz'
      rw [← h1.whole (by omega), ← h3.whole (by omega)]
    · rw [filter_eq_empty_iff.2, card_empty]
      · exact Nat.zero_le _
      · rintro z - ⟨h1, h2, h3⟩
        rw [h2.whole (by omega)] at dark; exact dark h1.closed
  | succ k ih =>
    intro hk x some
    by_cases dark : act M x = 0
    · rw [filter_eq_empty_iff.2, card_empty]
      · exact Nat.zero_le _
      · rintro z - ⟨h1, h2, h3⟩
        rcases h1.one x h2 dark with h | h
        · exact some h
        · rw [h] at h3; omega
    · obtain ⟨v, hv⟩ := Function.ne_iff.1 dark
      have hv : act M x v ≠ 0 := hv
      set lit := univ.filter fun u => act M x u ≠ 0 with hlit
      have size : wt (act M x) = (lit.erase v).card + 1 := (card_erase_add_one (mem_filter.2 ⟨mem_univ v, hv⟩)).symm
      set l := (lit.erase v).card with hl
      -- the errors at the check `v`, and how many other checks they put out
      set at_ := univ.filter fun q => M q v ≠ 0 ∧ x q = 0 with hat
      set others : Fin n → Finset (Fin m) := fun q => (lit.erase v).filter fun u => M q u ≠ 0 with hothers
      have count : at_.card ≤ r := (card_le_card fun q h => mem_filter.2 ⟨mem_univ q, (mem_filter.1 h).2.1⟩).trans (G.few v)
      have all : ∑ q ∈ at_, (others q).card ≤ l := by
        rw [← card_biUnion]
        · exact card_le_card (biUnion_subset.2 fun q _ => filter_subset _ _)
        · intro q hq q' hq' ne
          refine disjoint_left.2 fun u h h' => ?_
          obtain ⟨h1, h2⟩ := mem_filter.1 h
          exact (mem_filter.1 h').2 (G.apart q q' ne v u (ne_of_mem_erase h1).symm (mem_filter.1 hq).2.1 h2 (mem_filter.1 hq').2.1)
      have after : ∀ q ∈ at_, wt (act M (x + Pi.single q 1)) + 2 * (others q).card = l + 2 ∧ (others q).card ≤ 2 := fun q hq => by
        have h := wt_more (act M x) (M q)
        have both : (univ.filter fun i => act M x i ≠ 0 ∧ M q i ≠ 0) = insert v (others q) := by
          ext u
          simp only [hothers, hlit, mem_filter, mem_univ, true_and, mem_insert, mem_erase]
          by_cases e : u = v
          · subst e; simp [(mem_filter.1 hq).2.1, hv]
          · simp [e]
        have fresh : v ∉ others q := fun h => ne_of_mem_erase (mem_filter.1 h).1 rfl
        rw [both, card_insert_of_notMem fresh, G.three, size] at h
        rw [map_add, act_one]
        have : (insert v (others q)).card ≤ 3 := by
          rw [← G.three q, ← both]; exact card_le_card fun u h => mem_filter.2 ⟨mem_univ u, (mem_filter.1 h).2.2⟩
        rw [card_insert_of_notMem fresh] at this
        omega
      have cover : (univ.filter fun z => Piece (act M) z ∧ Part x z ∧ wt z = wt x + (k + 1)) ⊆ at_.biUnion fun q =>
          univ.filter fun z => Piece (act M) z ∧ Part (x + Pi.single q 1) z ∧ wt z = wt (x + Pi.single q 1) + k := fun z hz => by
        obtain ⟨-, h1, h2, h3⟩ := mem_filter.1 hz
        obtain ⟨q, q1, q2, q3⟩ := missing h1.closed h2 hv
        obtain ⟨p1, p2, -⟩ := part_more h2 q2 q3
        exact mem_biUnion.2 ⟨q, mem_filter.2 ⟨mem_univ q, q1, q2⟩, mem_filter.2 ⟨mem_univ z, h1, p1, by omega⟩⟩
      set a₂ := (at_.filter fun q => (others q).card = 2).card with ha₂
      set a₁ := (at_.filter fun q => (others q).card = 1).card with ha₁
      set a₀ := (at_.filter fun q => (others q).card = 0).card with ha₀
      have split : ∀ f : ℕ → ℕ, ∑ q ∈ at_, f (others q).card = a₂ * f 2 + a₁ * f 1 + a₀ * f 0 := fun f => by
        rw [ha₂, ha₁, ha₀, card_filter, card_filter, card_filter, sum_mul, sum_mul, sum_mul, ← sum_add_distrib, ← sum_add_distrib]
        refine sum_congr rfl fun q hq => ?_
        have := (after q hq).2
        rcases (by omega : (others q).card = 0 ∨ (others q).card = 1 ∨ (others q).card = 2) with h | h | h <;> simp [h]
      have e1 : a₂ + a₁ + a₀ = at_.card := by have := split fun _ => 1; simp at this; omega
      have e2 : a₂ * 2 + a₁ ≤ l := by have := split id; simp at this; omega
      calc _ ≤ ∑ q ∈ at_, F k (wt (act M (x + Pi.single q 1))) := (card_le_card cover).trans (card_biUnion_le.trans (sum_le_sum fun q hq =>
            ih (by omega) _ fun h => by
              have := congrFun h q
              rw [Pi.add_apply, (mem_filter.1 hq).2.2, Pi.single_eq_same, zero_add] at this; exact absurd (show (1 : ZMod 2) = 0 from this) (by decide)))
        _ = ∑ q ∈ at_, (fun j => F k (l + 2 - 2 * j)) (others q).card := sum_congr rfl fun q hq => by
            have := (after q hq).1
            show F k _ = F k _
            congr 1; omega
        _ = a₂ * F k (l - 2) + a₁ * F k l + a₀ * F k (l + 2) := (split fun j => F k (l + 2 - 2 * j)).trans (by simp)
        _ ≤ a₂ * F k (l - 2) + a₁ * F k l + (r - a₁ - a₂) * F k (l + 2) := Nat.add_le_add_left (Nat.mul_le_mul_right _ (by omega)) _
        _ ≤ _ := by rw [size]; exact T.next k hk l a₁ a₂ (by omega) (by omega)
end

/-! ## The table, for the kernel -/

/-- A table of numbers, and 0 outside. -/
def look (rows : List (List ℕ)) (k l : ℕ) : ℕ := (rows.getD k []).getD l 0

/-- The row `k` has no more than `3·k + 1` numbers: more checks cannot be put out.  Row `k + 1` comes from row `k`. -/
def goodTable (r K : ℕ) (rows : List (List ℕ)) : Bool := decide (1 ≤ look rows 0 0) && (List.range K).all fun k =>
  decide ((rows.getD k []).length ≤ 3 * k + 1) && (List.range (3 * k + 3)).all fun l => (List.range (r + 1)).all fun a₂ => (List.range (r + 1 - a₂)).all fun a₁ =>
    Nat.ble (l + 1) (a₁ + 2 * a₂) || Nat.ble (a₂ * look rows k (l - 2) + a₁ * look rows k l + (r - a₁ - a₂) * look rows k (l + 2)) (look rows (k + 1) (l + 1))

theorem goodTable_right {r K : ℕ} {rows : List (List ℕ)} (h : goodTable r K rows = true) : Table r K (look rows) := by
  simp only [goodTable, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range, Bool.or_eq_true, Nat.ble_eq] at h
  obtain ⟨h0, h⟩ := h
  refine ⟨h0, fun k hk l a₁ a₂ h1 h2 => ?_⟩
  obtain ⟨short, h⟩ := h k hk
  by_cases hl : l < 3 * k + 3
  · exact (h l hl a₂ (by omega) a₁ (by omega)).resolve_left (by omega)
  · have out : ∀ j, 3 * k + 1 ≤ j → look rows k j = 0 := fun j hj => by
      rw [look, List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega)]; rfl
    rw [out _ (by omega), out _ (by omega), out _ (by omega)]; simp
end LogicalQ.Layers
