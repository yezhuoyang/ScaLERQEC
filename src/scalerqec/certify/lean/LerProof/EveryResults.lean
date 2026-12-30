import LerProof.EveryFlips
import LerProof.WindowGeneral
/-!
# What the results of a memory say

Inverting one result changes what the decoder sees: the result of a check `Z` changes this check in two layers, the result of a
data qubit after the last round its two checks in the last layer, and a result of a check `X` nothing.
-/
namespace LerProof.Memory
open DecoderProof Track

variable {d r t : Nat}

/-- Is an odd number of the listed results inverted, if only result `i` is? -/
def among (i : Nat) (l : List Nat) : Bool := l.foldr (fun k b => decide (k = i) ^^ b) false

theorem testBit_parities (m : Nat → Bool) (sets : List (List Nat)) (k : Nat) :
    (parities m sets).testBit k = (sets[k]?).elim false fun l => l.foldr (fun i b => m i ^^ b) false := by
  induction sets generalizing k with
  | nil => simp [parities]
  | cons l sets ih =>
    have small : (if l.foldr (fun i b => m i ^^ b) false then 1 else 0) < 2 := by split <;> omega
    cases k with
    | zero =>
      rw [parities, Nat.testBit_zero, Nat.add_mul_mod_self_left]
      cases h : l.foldr (fun i b => m i ^^ b) false <;> simp [h]
    | succ k =>
      rw [parities, Nat.testBit_succ, Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt small, Nat.zero_add, ih]; rfl

theorem among_append (i : Nat) (l l' : List Nat) : among i (l ++ l') = (among i l ^^ among i l') := by
  unfold among
  induction l with
  | nil => simp
  | cons a l ih => simp only [List.cons_append, List.foldr_cons, ih, Bool.xor_assoc]

/-- A result that is listed at most once. -/
theorem among_map {α : Type} [DecidableEq α] {l : List α} {f : α → Nat} (nodup : l.Nodup) (inj : ∀ x ∈ l, ∀ y ∈ l, f x = f y → x = y) (i : Nat) :
    among i (l.map f) = decide (∃ x ∈ l, f x = i) := by
  induction l with
  | nil => simp [among]
  | cons a l ih =>
    obtain ⟨new, nodup⟩ := List.nodup_cons.1 nodup
    have := ih nodup fun x hx y hy => inj x (.tail _ hx) y (.tail _ hy)
    unfold among at this ⊢
    rw [List.map_cons, List.foldr_cons, this]
    by_cases h : f a = i
    · have : ¬ ∃ x ∈ l, f x = i := fun ⟨x, hx, e⟩ => new (inj a (.head _) x (.tail _ hx) (h.trans e.symm) ▸ hx)
      simp [h, this]
    · simp [h]

/-! ## Results have different numbers -/

theorem result_inj {t t' : Nat} {q q' : Cell} (h : q ∈ board d) (h' : q' ∈ board d) : result d t q = result d t' q' ↔ t = t' ∧ q = q' := by
  constructor
  · intro e
    have lt {q : Cell} (h : q ∈ board d) : num d q < (2 * d + 1) ^ 2 := by
      have := mem_board.1 h
      calc num d q ≤ 2 * d * (2 * d + 1) + 2 * d := Nat.add_le_add (Nat.mul_le_mul_right _ this.2) this.1
        _ < _ := by rw [Nat.pow_two, Nat.add_mul (2 * d) 1]; omega
    unfold result at e
    have t : t = t' := by
      have a := congrArg (· / (2 * d + 1) ^ 2) e
      simp only [Nat.mul_comm _ ((2 * d + 1) ^ 2)] at a
      rwa [Nat.mul_add_div (Nat.pow_pos (by omega)), Nat.mul_add_div (Nat.pow_pos (by omega)), Nat.div_eq_of_lt (lt h), Nat.div_eq_of_lt (lt h')] at a
    subst t
    refine ⟨rfl, ?_⟩
    rw [← seat_num (mem_board.1 h).1, ← seat_num (mem_board.1 h').1, Nat.add_left_cancel e]
  · rintro ⟨rfl, rfl⟩; rfl


/-! ## Places and what is seen of them -/

/-- A side, or a check in one of the layers. -/
def Real (d r : Nat) (P : Point) : Prop := P.1 = 0 ∨ d ≤ P.1 ∨ P ∈ places d r

theorem code_low (odd : d % 2 = 1) {P : Point} {k : Nat} (hk : k < (places d r).length) :
    (code d r P).testBit k = decide ((places d r)[k] = P) := by
  have inside := (mem_places odd).1 (List.getElem_mem hk)
  unfold code
  by_cases near : P.1 = 0
  · rw [if_pos near, Nat.testBit_two_pow, decide_eq_false (by omega), decide_eq_false fun e => by rw [e] at inside; omega]
  by_cases far : d ≤ P.1
  · rw [if_neg near, if_pos far, Nat.zero_testBit, decide_eq_false fun e => by rw [e] at inside; omega]
  · rw [if_neg near, if_neg far, Nat.testBit_two_pow]
    refine decide_eq_decide.2 ⟨fun e => ?_, fun e => ?_⟩
    · subst e; exact at_idxOf (List.idxOf_lt_length_iff.1 hk) hk
    · rw [← e]; exact idxOf_at places_nodup k hk

theorem code_top {P : Point} (h : Real d r P) : (code d r P).testBit (places d r).length = decide (P.1 = 0) := by
  unfold code
  by_cases near : P.1 = 0
  · rw [if_pos near, Nat.testBit_two_pow]; simp [near]
  by_cases far : d ≤ P.1
  · rw [if_neg near, if_pos far, Nat.zero_testBit, decide_eq_false near]
  · rw [if_neg near, if_neg far, Nat.testBit_two_pow, decide_eq_false near]
    have := List.idxOf_lt_length_iff.2 ((h.resolve_left near).resolve_left far)
    exact decide_eq_false (by omega)

theorem code_high {P : Point} (h : Real d r P) {k : Nat} (hk : (places d r).length < k) : (code d r P).testBit k = false := by
  unfold code
  by_cases near : P.1 = 0
  · rw [if_pos near, Nat.testBit_two_pow]; exact decide_eq_false (by omega)
  by_cases far : d ≤ P.1
  · rw [if_neg near, if_pos far, Nat.zero_testBit]
  · rw [if_neg near, if_neg far, Nat.testBit_two_pow]
    have := List.idxOf_lt_length_iff.2 ((h.resolve_left near).resolve_left far)
    exact decide_eq_false (by omega)

/-- The check at a place. -/
theorem cell_check (odd : d % 2 = 1) {S : Point} (h : S ∈ places d r) : CheckZ d (cell S) ∧ S.2.1 ≤ S.2.2 ∧ S.2.2 ≤ S.2.1 + r := by
  have := (mem_places odd).1 h
  unfold Here at this; unfold CheckZ cell; simp only; omega

theorem place_eq (odd : d % 2 = 1) {S : Point} (h : S ∈ places d r) {q : Cell} (hq : CheckZ d q) (t : Nat) :
    S = seen q.1 q.2 t ↔ S.2.2 - S.2.1 = t ∧ cell S = q := by
  have := (mem_places odd).1 h
  obtain ⟨l, a, b⟩ := S; obtain ⟨x, y⟩ := q
  unfold Here at this; unfold CheckZ at hq; simp only [seen, cell, Prod.mk.injEq] at *; omega

theorem mem_board_of {q : Cell} (h : Data d q ∨ CheckZ d q ∨ CheckX d q) : q ∈ board d := by
  rw [mem_board]; unfold Data CheckZ CheckX at h; omega

theorem mem_corners {q c : Cell} : q ∈ corners d c ↔
    Data d q ∧ (q = (c.1 - 1, c.2 - 1) ∨ q = (c.1 + 1, c.2 - 1) ∨ q = (c.1 - 1, c.2 + 1) ∨ q = (c.1 + 1, c.2 + 1)) := by
  rw [corners, List.mem_filter, decide_eq_true_eq, and_comm]; simp only [List.mem_cons, List.not_mem_nil, or_false]

theorem corners_nodup {c : Cell} (hc : CheckZ d c) : (corners d c).Nodup := by
  refine List.Pairwise.filter _ (show List.Nodup _ from ?_)
  unfold CheckZ at hc
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq, not_false_eq_true, List.nodup_nil, and_true]
  omega

/-- Which changes a result is part of. -/
theorem among_change (odd : d % 2 = 1) {S : Point} (h : S ∈ places d r) {q : Cell} (hq : q ∈ board d) (t : Nat) :
    among (result d t q) (change d r S) =
      ((if S.2.2 < S.2.1 + r then decide (S.2.2 - S.2.1 = t ∧ cell S = q) else decide (r - 1 = t ∧ q ∈ corners d (cell S))) ^^
        decide (S.2.1 < S.2.2 ∧ S.2.2 - S.2.1 - 1 = t ∧ cell S = q)) := by
  have hS := (cell_check odd h).1
  have one (t' : Nat) : among (result d t q) [result d t' (cell S)] = decide (t' = t ∧ cell S = q) := by
    simp only [among, List.foldr_cons, List.foldr_nil, Bool.xor_false]
    exact decide_eq_decide.2 (result_inj (mem_board_of (.inr (.inl hS))) hq)
  rw [change, among_append]
  congr 1
  · split
    · exact one _
    · rw [among_map (corners_nodup hS) (fun x hx y hy e => ((result_inj (mem_board_of (.inl (mem_corners.1 hx).1)) (mem_board_of (.inl (mem_corners.1 hy).1))).1 e).2)]
      refine decide_eq_decide.2 ⟨fun ⟨x, hx, e⟩ => ?_, fun ⟨e, hx⟩ => ⟨q, hx, by rw [e]⟩⟩
      obtain ⟨now, rfl⟩ := (result_inj (mem_board_of (.inl (mem_corners.1 hx).1)) hq).1 e
      exact ⟨now, hx⟩
  · split
    · next later => rw [one]; simp only [later, true_and]
    · next later => simp only [later, false_and, decide_false]; rfl

theorem among_logical {q : Cell} (hq : q ∈ board d) (t : Nat) :
    among (result d t q) (logical d r) = decide (r - 1 = t ∧ Data d q ∧ q.1 = 1) := by
  have mem {q : Cell} : q ∈ (datas d).filter (fun q => q.1 = 1) ↔ Data d q ∧ q.1 = 1 := by
    rw [List.mem_filter, mem_datas, decide_eq_true_eq]
  rw [logical, among_map (datas_nodup.filter _) fun x hx y hy e =>
    ((result_inj (mem_board_of (.inl (mem.1 hx).1)) (mem_board_of (.inl (mem.1 hy).1))).1 e).2]
  refine decide_eq_decide.2 ⟨fun ⟨x, hx, e⟩ => ?_, fun ⟨e, hx⟩ => ⟨q, mem.2 hx, by rw [e]⟩⟩
  obtain ⟨now, rfl⟩ := (result_inj (mem_board_of (.inl (mem.1 hx).1)) hq).1 e
  exact ⟨now, mem.1 hx⟩

/-! ## What inverting a result changes -/

section
variable {a b : Nat}

/-- A result that is part of the changes `P` and `Q`. -/
theorem turns_eq (odd : d % 2 = 1) {P Q : Point} (hP : Real d r P) (hQ : Real d r Q) {i : Nat}
    (low : ∀ S ∈ places d r, among i (change d r S) = (decide (S = P) ^^ decide (S = Q)))
    (top : among i (logical d r) = (decide (P.1 = 0) ^^ decide (Q.1 = 0))) : (memory d r a b).turns i = code d r P ^^^ code d r Q := by
  refine Nat.eq_of_testBit_eq fun k => ?_
  rw [Nat.testBit_xor]
  show (parities _ ((places d r).map (change d r) ++ [logical d r])).testBit k = _
  rw [testBit_parities]
  by_cases h : k < (places d r).length
  · rw [List.getElem?_append_left (by simpa using h), List.getElem?_map, List.getElem?_eq_getElem h, code_low odd h, code_low odd h]
    exact low _ (List.getElem_mem h)
  by_cases e : k = (places d r).length
  · subst e
    rw [List.getElem?_append_right (by simp), List.length_map, Nat.sub_self, code_top hP, code_top hQ]
    exact top
  · rw [List.getElem?_eq_none (by simp; omega), code_high hP (by omega), code_high hQ (by omega)]; rfl

/-- The result of a check `Z`. -/
theorem turns_Z (odd : d % 2 = 1) (ht : t < r) {q : Cell} (hq : CheckZ d q) :
    (memory d r a b).turns (result d t q) = code d r (seen q.1 q.2 t) ^^^ code d r (seen q.1 q.2 (t + 1)) := by
  have real (t' : Nat) (h : t' ≤ r) : Real d r (seen q.1 q.2 t') := by
    refine .inr (.inr ((mem_places odd).2 ?_))
    unfold CheckZ at hq; simp only [Here, seen]; omega
  refine turns_eq odd (real t (by omega)) (real (t + 1) ht) (fun S hS => ?_) ?_
  · obtain ⟨-, h₁, h₂⟩ := cell_check odd hS
    rw [among_change odd hS (mem_board_of (.inr (.inl hq)))]
    congr 1
    · split
      · exact decide_eq_decide.2 (place_eq odd hS hq t).symm
      · refine decide_eq_decide.2 ⟨fun h => absurd (mem_corners.1 h.2).1 (not_data_Z hq), fun h => ?_⟩
        have := (place_eq odd hS hq t).1 h; omega
    · refine decide_eq_decide.2 (Iff.trans ?_ (place_eq odd hS hq (t + 1)).symm)
      constructor <;> rintro ⟨h, h'⟩ <;> refine ⟨by omega, ?_⟩
      · exact h'.2
      · exact ⟨by omega, h'⟩
  · rw [among_logical (mem_board_of (.inr (.inl hq))), decide_eq_false fun h => not_data_Z hq h.2.1]
    unfold CheckZ at hq
    rw [decide_eq_false (show ¬ (seen q.1 q.2 t).1 = 0 by simp only [seen]; omega), decide_eq_false (show ¬ (seen q.1 q.2 (t + 1)).1 = 0 by simp only [seen]; omega)]; rfl

/-- The result of a check `X` is part of nothing. -/
theorem turns_X (odd : d % 2 = 1) {q : Cell} (hq : CheckX d q) : (memory d r a b).turns (result d t q) = 0 := by
  have side : Real d r (0, 0, 0) := .inl rfl
  refine (turns_eq odd side side (fun S hS => ?_) ?_).trans (Nat.xor_self _)
  · have no : ¬ cell S = q := fun e => not_Z_X hq (e ▸ (cell_check odd hS).1)
    rw [among_change odd hS (mem_board_of (.inr (.inr hq))), Bool.xor_self]
    have data : ¬ q ∈ corners d (cell S) := fun h => not_data_X hq (mem_corners.1 h).1
    simp [no, data]
  · rw [among_logical (mem_board_of (.inr (.inr hq))), decide_eq_false fun h => not_data_X hq h.2.1]; rfl

set_option maxHeartbeats 1000000 in
/-- The result of a data qubit after the last round. -/
theorem turns_data (odd : d % 2 = 1) (hr : 1 ≤ r) {q : Cell} (hq : Data d q) :
    (memory d r a b).turns (result d (r - 1) q) = flip d r (r - 1) 4 q := by
  have hq' := hq
  unfold Data at hq'
  have key {P Q : Point} (hP : Real d r P) (hQ : Real d r Q) (last : P.2.2 = P.2.1 + r ∧ Q.2.2 = Q.2.1 + r) (ne : P ≠ Q)
      (two : ∀ S ∈ places d r, S.2.2 = S.2.1 + r → (q ∈ corners d (cell S) ↔ S = P ∨ S = Q))
      (top : q.1 = 1 ↔ P.1 = 0) (top' : Q.1 ≠ 0) : (memory d r a b).turns (result d (r - 1) q) = code d r P ^^^ code d r Q := by
    refine turns_eq odd hP hQ (fun S hS => ?_) ?_
    · obtain ⟨z, h₁, h₂⟩ := cell_check odd hS
      have no : ¬ cell S = q := fun e => not_data_Z z (e ▸ hq)
      rw [among_change odd hS (mem_board_of (.inl hq))]
      simp only [no, and_false, decide_false, Bool.xor_false, true_and]
      split
      · next h =>
        rw [decide_eq_false (show ¬ S = P from fun e => by subst e; omega), decide_eq_false (show ¬ S = Q from fun e => by subst e; omega)]; rfl
      · next h =>
        have := two S hS (by omega)
        by_cases h : S = P
        · rw [decide_eq_true (this.2 (.inl h)), decide_eq_true h, decide_eq_false fun e => ne (h.symm.trans e)]; rfl
        · rw [decide_eq_false h, Bool.false_xor]; exact decide_eq_decide.2 (this.trans (or_iff_right h))
    · rw [among_logical (mem_board_of (.inl hq)), decide_eq_false top', Bool.xor_false]
      exact decide_eq_decide.2 ⟨fun h => top.1 h.2.2, fun h => ⟨rfl, hq, top.2 h⟩⟩
  have real {x y : Nat} (h : (x + y) % 4 = 0 ∧ x % 2 = 0 ∧ y ≤ 2 * d) : Real d r (seen x y r) := by
    by_cases near : x = 0
    · exact .inl (by simp only [seen]; omega)
    by_cases far : 2 * d ≤ x
    · exact .inr (.inl (by simp only [seen]; omega))
    · refine .inr (.inr ((mem_places odd).2 ?_)); simp only [Here, seen]; omega
  have two {P Q : Point} (h : ∀ S : Point, (1 ≤ S.1 ∧ S.1 < d ∧ S.1 ≤ 2 * S.2.1 ∧ S.2.2 = S.2.1 + r) → ((q.1 = 2 * S.1 - 1 ∨ q.1 = 2 * S.1 + 1) ∧
      (q.2 + 1 = 4 * S.2.1 - 2 * S.1 ∨ q.2 = 4 * S.2.1 - 2 * S.1 + 1) ↔ S = P ∨ S = Q)) :
      ∀ S ∈ places d r, S.2.2 = S.2.1 + r → (q ∈ corners d (cell S) ↔ S = P ∨ S = Q) := fun S hS e => by
    have := (mem_places odd).1 hS
    unfold Here at this
    rw [← h S ⟨by omega, by omega, by omega, e⟩, mem_corners]
    simp only [cell, Prod.ext_iff]; unfold Data; omega
  have now : r - 1 + 1 = r := by omega
  rcases data_or hq with m | m
  · rw [flip_A hq m, if_neg (by omega), if_neg (by omega), now]
    refine key (real (by omega)) (real (by omega)) ⟨rfl, rfl⟩ (fun e => ?_) (two fun S hS => ?_) ?_ ?_
    · simp only [seen, Prod.mk.injEq] at e; omega
    · simp only [seen, Prod.ext_iff]; omega
    · simp only [seen]; omega
    · simp only [seen]; omega
  · rw [flip_B hq m, if_neg (by omega), if_neg (by omega), now]
    refine key (real (by omega)) (real (by omega)) ⟨rfl, rfl⟩ (fun e => ?_) (two fun S hS => ?_) ?_ ?_
    · simp only [seen, Prod.mk.injEq] at e; omega
    · simp only [seen, Prod.ext_iff]; omega
    · simp only [seen]; omega
    · simp only [seen]; omega

end

end LerProof.Memory
