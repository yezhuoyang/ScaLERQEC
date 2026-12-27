import LogicalQ.library.Product
/-!
# The toric codes `⟦2·a·b, 2, min a b⟧`, for all `a` and `b`

Written by an AI agent.  Nobody has to read the proofs below: Lean has checked them.  What has to be read is `Code.lean`.

The toric code is the hypergraph product of two rings of bits: each check of a ring compares two neighbors.  A word that no check of the ring
sees is the same everywhere, so it is 0 or has a one at every bit.  The rest is the theorem in `Product.lean`.
-/
namespace LogicalQ
open Finset Matrix

namespace Toric
variable {m : ℕ}

/-- The checks of a ring of bits: check `r` compares bit `r` and the next one. -/
def ring (m : ℕ) : Matrix (Fin (m + 1)) (Fin (m + 1)) (ZMod 2) := fun r c => (if c = r then 1 else 0) + if c = r + 1 then 1 else 0

theorem ring_mul {K : Type} (A : Matrix (Fin (m + 1)) K (ZMod 2)) (r : Fin (m + 1)) (k : K) : (ring m * A) r k = A r k + A (r + 1) k := by
  simp [mul_apply, ring, add_mul, sum_add_distrib]
theorem ring_mul' {K : Type} (A : Matrix (Fin (m + 1)) K (ZMod 2)) (c : Fin (m + 1)) (k : K) : ((ring m)ᵀ * A) c k = A c k + A (c - 1) k := by
  have e : ∀ r : Fin (m + 1), (c = r + 1) ↔ (c - 1 = r) := fun r => sub_eq_iff_eq_add.symm
  simp [mul_apply, ring, add_mul, sum_add_distrib, e]

theorem next {r : Fin (m + 1)} (h : r ≠ Fin.last m) : (r + 1).val = r.val + 1 :=
  Fin.val_add_one_of_lt (lt_of_le_of_ne (Fin.le_last r) h)

def solved (m : ℕ) : Solved (ring m) Unit Unit where
  G := fun _ _ => 1
  G' := fun _ _ => 1
  P := fun _ => Fin.last m
  P' := fun _ => Fin.last m
  L := fun _ => 0
  L' := fun _ => 0
  H := fun c r => if r < c then 1 else 0
  H' := fun r c => if c ≤ r ∧ r ≠ Fin.last m then 1 else 0
  word := by ext r k; rw [ring_mul]; exact CharTwo.add_self_eq_zero _
  word' := by ext r k; rw [ring_mul']; exact CharTwo.add_self_eq_zero _
  at_P := by simp
  at_P' := by simp
  at_L := by simp
  at_L' := by simp
  inverse := fun s r h => by
    have l := next (Ne.symm (h ()))
    rw [ring_mul]; simp only [Fin.lt_def, l, Fin.ext_iff]
    by_cases a : r.val < s.val
    · rw [if_pos a, if_pos (by omega), if_neg (by omega)]; rfl
    · by_cases b : s.val = r.val
      · rw [if_neg a, if_pos (by omega), if_pos b]; rfl
      · rw [if_neg a, if_neg (by omega), if_neg b]; rfl
  inverse' := fun s r h => by
    have h := Ne.symm (h ())
    rw [ring_mul']
    by_cases z : s = 0
    · subst z
      have e : (0 : Fin (m + 1)) - 1 = Fin.last m := by rw [sub_eq_iff_eq_add]; exact (Fin.last_add_one m).symm
      rw [e, show (if r ≤ Fin.last m ∧ Fin.last m ≠ Fin.last m then (1 : ZMod 2) else 0) = 0 from if_neg fun k => k.2 rfl, add_zero]
      by_cases a : r = 0
      · subst a; rw [if_pos ⟨le_rfl, h⟩, if_pos rfl]
      · rw [if_neg fun k => a (Fin.le_zero_iff.1 k.1), if_neg (Ne.symm a)]
    · have p : (s - 1).val + 1 = s.val := by
        have l : s - 1 ≠ Fin.last m := fun k => z (by rw [sub_eq_iff_eq_add, Fin.last_add_one] at k; exact k)
        have := next l; rw [sub_add_cancel] at this; exact this.symm
      have q : s - 1 ≠ Fin.last m := fun k => by rw [k, Fin.val_last] at p; have := s.isLt; omega
      simp only [Fin.le_def, h, q, ne_eq, not_false_eq_true, and_true, Fin.ext_iff]
      by_cases a : r.val ≤ (s - 1).val
      · rw [if_pos (by omega), if_pos a, if_neg (by omega)]; rfl
      · by_cases b : s.val = r.val
        · rw [if_pos (by omega), if_neg a, if_pos b]; rfl
        · rw [if_neg (by omega), if_neg a, if_neg b]; rfl

/-- A word that is not 0 is on all bits. -/
theorem all_or_none {v : Fin (m + 1) → ZMod 2} (h : ∀ r, v (r + 1) = v r) (w : size v < m + 1) : v = 0 := by
  have e : ∀ r, v r = v 0 := fun r => by
    induction r using Fin.induction with
    | zero => rfl
    | succ i ih => rw [← ih, ← Fin.coeSucc_eq_succ]; exact h _
  by_contra n
  have z : v 0 ≠ 0 := fun z => n (funext fun r => by rw [e, z]; rfl)
  have : size v = m + 1 := by
    rw [size, filter_true_of_mem fun r _ => by rw [e]; exact z, card_univ, Fintype.card_fin]
  omega
theorem detects : Detects (ring m) (m + 1) := fun v h => all_or_none fun r => by
  have := congrFun h r
  rw [show (ring m *ᵥ v) r = (ring m * of fun c (_ : Unit) => v c) r () from rfl, ring_mul] at this
  exact (CharTwo.add_eq_zero.1 this).symm
theorem detects' : Detects (ring m)ᵀ (m + 1) := fun v h => all_or_none fun r => by
  have := congrFun h (r + 1)
  rw [show ((ring m)ᵀ *ᵥ v) (r + 1) = ((ring m)ᵀ * of fun c (_ : Unit) => v c) (r + 1) () from rfl, ring_mul', add_sub_cancel_right] at this
  exact CharTwo.add_eq_zero.1 this

/-- All pairs but the last one. -/
def most (m l : ℕ) : List (Fin (m + 1) × Fin (l + 1)) := (pairs (m + 1) (l + 1)).filter (· ≠ (Fin.last m, Fin.last l))
theorem mem_most {l : ℕ} (p) : p ∈ most m l ↔ p ≠ (Fin.last m, Fin.last l) := by simp [most, mem_pairs]
theorem one_most {l : ℕ} : (most m l).Nodup := one_pairs.filter _
theorem length_most {l : ℕ} : (most m l).length = (m + 1) * (l + 1) - 1 := by
  rw [← List.toFinset_card_of_nodup one_most, show (most m l).toFinset = univ.erase (Fin.last m, Fin.last l) by ext p; simp [mem_most],
    card_erase_of_mem (mem_univ _), card_univ, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin]

/-- The toric code on `a` rows and `b` columns.  Qubit `b·i + j` is on one kind of edges, and qubit `a·b + b·i + j` on the other.  The last
X check and the last Z check are products of the others. -/
def rectangle : (a b : ℕ) → Code (a * b + a * b) 2
  | m + 1, l + 1 => Solved.code (solved m) (solved l) (inRow ..) (both (most m l) (most m l)) [.inl ((), ()), .inr ((), ())]
      [.inl (Fin.last m, Fin.last l), .inr (Fin.last m, Fin.last l)]
  | _, _ => ⟨fun _ => .one, fun _ => .one, fun _ => .one, []⟩

theorem lists (m l : ℕ) : Solved.Lists (solved m) (solved l) ((m + 1) * (l + 1) + (m + 1) * (l + 1)) 2 (both (most m l) (most m l))
    [.inl ((), ()), .inr ((), ())] := by
  have pos : 0 < (m + 1) * (l + 1) := by positivity
  refine ⟨by omega, ?_, rfl, one_both one_most one_most, fun p => ?_, by decide⟩
  · rw [both, List.length_append, List.length_map, List.length_map, length_most]; omega
  · rcases p with ⟨r, c⟩ | ⟨i, s⟩
    · simp [both, mem_most, Solved.Kept, solved, eq_comm]
    · simp [both, mem_most, Solved.Kept, solved, eq_comm]; tauto

/-- **The toric code on `a` rows and `b` columns has the distance of its shorter side.** -/
theorem rectangle_valid (a b : ℕ) (ha : 0 < a) (hb : 0 < b) : (rectangle a b).Is (min a b) := by
  obtain ⟨m, rfl⟩ : ∃ m, a = m + 1 := ⟨a - 1, by omega⟩
  obtain ⟨l, rfl⟩ : ∃ l, b = l + 1 := ⟨b - 1, by omega⟩
  have g := lists m l
  have x : min (m + 1) (l + 1) ≤ m + 1 := min_le_left _ _
  have y : min (m + 1) (l + 1) ≤ l + 1 := min_le_right _ _
  refine ⟨g.commute, g.count, g.logical, g.lower (detects.less x) (detects.less y) (detects'.less x) (detects'.less y), ?_⟩
  rcases le_total (m + 1) (l + 1) with h | h
  · rw [min_eq_left h]; exact g.upperZ 0 ((size_unit_right (b := (0 : Fin (l + 1))) _).trans_le ((card_filter_le _ _).trans (by simp)))
  · rw [min_eq_right h]; exact g.upperX 0 ((size_unit_left (a := (0 : Fin (m + 1))) _).trans_le ((card_filter_le _ _).trans (by simp)))

theorem ring_row (r : Fin (m + 1)) : size (ring m r) ≤ 2 :=
  (card_le_card (t := {r, r + 1}) fun c k => by
    by_contra n; simp only [mem_insert, mem_singleton, not_or] at n; exact (mem_filter.1 k).2 (by simp [ring, n.1, n.2])).trans card_le_two
theorem ring_column (c : Fin (m + 1)) : size (fun r => ring m r c) ≤ 2 :=
  (card_le_card (t := {c, c - 1}) fun r k => by
    by_contra n; simp only [mem_insert, mem_singleton, not_or] at n
    have a : c ≠ r := Ne.symm n.1
    have b : c ≠ r + 1 := fun h => n.2 (by rw [h, add_sub_cancel_right])
    exact (mem_filter.1 k).2 (by simp [ring, a, b])).trans card_le_two
theorem rectangle_weight : ∀ a b, (rectangle a b).Weight 4
  | _ + 1, _ + 1 => Solved.weight ring_row ring_column ring_row ring_column le_rfl
  | 0, _ => fun s m => by simp [rectangle, Code.every] at m
  | _ + 1, 0 => fun s m => by simp [rectangle, Code.every] at m
theorem rectangle_css : ∀ a b, (rectangle a b).CSS
  | _ + 1, _ + 1 => Solved.css
  | 0, _ => fun s m => by simp [rectangle, Code.every] at m
  | _ + 1, 0 => fun s m => by simp [rectangle, Code.every] at m

/-- **The toric code on a square: `⟦2·d², 2, d⟧`, for every `d`.** -/
def code (d : ℕ) : Code (d * d + d * d) 2 := rectangle d d
theorem valid (d : ℕ) (h : 0 < d) : (code d).Is d := by have := rectangle_valid d d h h; rwa [min_self] at this
theorem weight (d : ℕ) : (code d).Weight 4 := rectangle_weight d d
theorem css (d : ℕ) : (code d).CSS := rectangle_css d d
end Toric
end LogicalQ
