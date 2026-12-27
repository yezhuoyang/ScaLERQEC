import LogicalQ.library.Toric
/-!
# The planar codes `⟦a·b + (a−1)·(b−1), 1, min a b⟧`, for all `a` and `b`

Written by an AI agent.  Nobody has to read the proofs below: Lean has checked them.  What has to be read is `Code.lean`.

The planar code is the hypergraph product of two repetition codes: `a` bits in a row, and each check compares two neighbors.  A word that no check
sees is the same everywhere, so it is 0 or has `a` ones.  The rest is the theorem in `Product.lean`.
-/
namespace LogicalQ
open Finset Matrix

section
variable {R C K K' : Type} [Fintype R] [Fintype C] {h : Matrix R C (ZMod 2)} {d : ℕ}
/-- If no check is a product of others, then `hᵀ` sees every word. -/
theorem Solved.free [DecidableEq R] [DecidableEq C] [DecidableEq K] [DecidableEq K'] (s : Solved h K K') [IsEmpty K'] : Detects hᵀ d := fun v z _ => by
  have one : h * s.H = (1 : Matrix R R (ZMod 2)) := by ext a b; rw [s.inverse a b fun q => isEmptyElim q, one_apply]
  rw [← one_mulVec v, ← transpose_one, ← one, transpose_mul, ← mulVec_mulVec, z, mulVec_zero]
end

namespace Planar
variable {m l : ℕ}

/-- The checks of the repetition code: check `r` compares bit `r` and bit `r + 1`. -/
def path (m : ℕ) : Matrix (Fin m) (Fin (m + 1)) (ZMod 2) := fun r c => (if c = r.castSucc then 1 else 0) + if c = r.succ then 1 else 0

theorem path_mul {K : Type} (A : Matrix (Fin (m + 1)) K (ZMod 2)) (r : Fin m) (k : K) : (path m * A) r k = A r.castSucc k + A r.succ k := by
  simp [mul_apply, path, add_mul, sum_add_distrib]
theorem path_mul' {K : Type} (A : Matrix (Fin m) K (ZMod 2)) (i : Fin m) (k : K) :
    ((path m)ᵀ * A) i.succ k = (if h : i.val + 1 < m then A ⟨i + 1, h⟩ k else 0) + A i k := by
  simp only [mul_apply, path, transpose_apply, add_mul, sum_add_distrib, ite_mul, one_mul, zero_mul, Fin.succ_inj]
  congr 1
  · split
    · rename_i h
      rw [sum_eq_single (⟨i + 1, h⟩ : Fin m)]
      · exact if_pos (Fin.ext rfl)
      · intro r _ n; rw [if_neg fun e => n (Fin.ext (by have := congrArg Fin.val e; simpa using this.symm))]
      · simp
    · rename_i h
      refine sum_eq_zero fun r _ => ?_
      rw [if_neg fun e => h (by have := congrArg Fin.val e; have := r.isLt; simp at *; omega)]
  · simp

def solved (m : ℕ) : Solved (path m) Unit Empty where
  G := fun _ _ => 1
  G' := fun _ => Empty.elim
  P := fun _ => 0
  P' := Empty.elim
  L := fun _ => 0
  L' := Empty.elim
  H := fun c r => if r.val < c.val then 1 else 0
  H' := fun r c => if r.val < c.val then 1 else 0
  word := by ext r k; rw [path_mul]; exact CharTwo.add_self_eq_zero _
  word' := by ext r k; exact k.elim
  at_P := by simp
  at_P' := fun a => a.elim
  at_L := by simp
  at_L' := fun a => a.elim
  inverse := fun s r _ => by
    rw [path_mul]; simp only [Fin.val_castSucc, Fin.val_succ, Fin.ext_iff]
    by_cases a : r.val < s.val
    · rw [if_pos a, if_pos (by omega), if_neg (by omega)]; rfl
    · by_cases b : s.val = r.val
      · rw [if_neg a, if_pos (by omega), if_pos b]; rfl
      · rw [if_neg a, if_neg (by omega), if_neg b]; rfl
  inverse' := fun s r h => by
    obtain ⟨i, rfl⟩ := Fin.exists_succ_eq.2 (Ne.symm (h ()))
    rw [path_mul']; have := r.isLt; have := i.isLt
    simp only [Fin.val_succ, Fin.ext_iff]
    by_cases a : i.val + 1 < r.val
    · rw [dif_pos (by omega), if_pos a, if_pos (by omega), if_neg (by omega)]; rfl
    · by_cases b : i.val + 1 = r.val
      · rw [if_pos (by omega), if_pos b]; split <;> simp
      · rw [if_neg (by omega), if_neg b]; split <;> simp

theorem detects : Detects (path m) (m + 1) := fun v h w => by
  have e : ∀ r, v r = v 0 := fun r => by
    induction r using Fin.induction with
    | zero => rfl
    | succ i ih =>
      rw [← ih]
      have := congrFun h i
      rw [show (path m *ᵥ v) i = (path m * of fun c (_ : Unit) => v c) i () from rfl, path_mul] at this
      exact (CharTwo.add_eq_zero.1 this).symm
  by_contra n
  have z : v 0 ≠ 0 := fun z => n (funext fun r => by rw [e, z]; rfl)
  have : size v = m + 1 := by
    rw [size, filter_true_of_mem fun r _ => by rw [e]; exact z, card_univ, Fintype.card_fin]
  omega

/-- The planar code on a rectangle.  Qubit `b·i + j` is a bit of both codes, and qubit `a·b + (b−1)·i + j` is a check of both. -/
def rectangle : (a b : ℕ) → Code (a * b + (a - 1) * (b - 1)) 1
  | m + 1, l + 1 => Solved.code (solved m) (solved l) (inRow ..) (both (pairs m (l + 1)) (pairs (m + 1) l)) [.inl ((), ())] []
  | _, _ => ⟨fun _ => .one, fun _ => .one, fun _ => .one, []⟩

theorem lists (m l : ℕ) : Solved.Lists (solved m) (solved l) ((m + 1) * (l + 1) + m * l) 1 (both (pairs m (l + 1)) (pairs (m + 1) l)) [.inl ((), ())] := by
  have len : ∀ {x y : ℕ}, (pairs x y).length = x * y := fun {x y} => by
    rw [← List.toFinset_card_of_nodup one_pairs, show (pairs x y).toFinset = univ by ext p; simp [mem_pairs], card_univ, Fintype.card_prod,
      Fintype.card_fin, Fintype.card_fin]
  have pos : 0 < (m + 1) * (l + 1) := by positivity
  refine ⟨by omega, ?_, rfl, one_both one_pairs one_pairs, fun p => ?_, by decide⟩
  · rw [both, List.length_append, List.length_map, List.length_map, len, len, eq_comm, Nat.sub_eq_iff_eq_add (by omega)]; ring
  · rcases p with ⟨r, c⟩ | ⟨i, s⟩
    · simp only [both, List.mem_append, List.mem_map, Sum.inl.injEq, exists_eq_right, mem_pairs, true_or, Solved.Kept, true_iff]; exact fun a => a.elim
    · simp only [both, List.mem_append, List.mem_map, Sum.inr.injEq, exists_eq_right, mem_pairs, or_true, Solved.Kept, true_iff]; exact fun a => a.elim

/-- **The planar code on every rectangle has the distance of its shorter side.** -/
theorem rectangle_valid (a b : ℕ) (ha : 0 < a) (hb : 0 < b) : (rectangle a b).Is (min a b) := by
  obtain ⟨m, rfl⟩ : ∃ m, a = m + 1 := ⟨a - 1, by omega⟩
  obtain ⟨l, rfl⟩ : ∃ l, b = l + 1 := ⟨b - 1, by omega⟩
  have g := lists m l
  refine ⟨g.commute, g.count, g.logical, g.lower (detects.less (min_le_left _ _)) (detects.less (min_le_right _ _)) (solved m).free (solved l).free, ?_⟩
  rcases le_total (m + 1) (l + 1) with h | h
  · rw [min_eq_left h]; exact g.upperZ 0 ((size_unit_right (b := (0 : Fin (l + 1))) _).trans_le ((card_filter_le _ _).trans (by simp)))
  · rw [min_eq_right h]; exact g.upperX 0 ((size_unit_left (a := (0 : Fin (m + 1))) _).trans_le ((card_filter_le _ _).trans (by simp)))

theorem path_row (r : Fin m) : size (path m r) ≤ 2 :=
  (card_le_card (t := {r.castSucc, r.succ}) fun c k => by
    by_contra n; simp only [mem_insert, mem_singleton, not_or] at n; exact (mem_filter.1 k).2 (by simp [path, n.1, n.2])).trans card_le_two
theorem path_column (c : Fin (m + 1)) : size (fun r => path m r c) ≤ 2 := by
  have one : ∀ (f : Fin m → Fin (m + 1)), Function.Injective f → (univ.filter fun r => c = f r).card ≤ 1 := fun f h =>
    card_le_one.2 fun a x b y => h ((mem_filter.1 x).2.symm.trans (mem_filter.1 y).2)
  refine (card_le_card (t := (univ.filter fun r => c = r.castSucc) ∪ univ.filter fun r => c = r.succ) fun r k => ?_).trans
    ((card_union_le _ _).trans (Nat.add_le_add (one _ (Fin.castSucc_injective m)) (one _ (Fin.succ_injective m))))
  by_contra n; simp only [mem_union, mem_filter, mem_univ, true_and, not_or] at n; exact (mem_filter.1 k).2 (by simp [path, n.1, n.2])

theorem rectangle_weight : ∀ a b, (rectangle a b).Weight 4
  | _ + 1, _ + 1 => Solved.weight path_row path_column path_row path_column le_rfl
  | 0, _ => fun s m => by simp [rectangle, Code.every] at m
  | _ + 1, 0 => fun s m => by simp [rectangle, Code.every] at m
theorem rectangle_css : ∀ a b, (rectangle a b).CSS
  | _ + 1, _ + 1 => Solved.css
  | 0, _ => fun s m => by simp [rectangle, Code.every] at m
  | _ + 1, 0 => fun s m => by simp [rectangle, Code.every] at m

/-- **The planar code on a square: `⟦d² + (d − 1)², 1, d⟧`, for every `d`.** -/
def code (d : ℕ) : Code (d * d + (d - 1) * (d - 1)) 1 := rectangle d d
theorem valid (d : ℕ) (h : 0 < d) : (code d).Is d := by have := rectangle_valid d d h h; rwa [min_self] at this
theorem weight (d : ℕ) : (code d).Weight 4 := rectangle_weight d d
theorem css (d : ℕ) : (code d).CSS := rectangle_css d d
end Planar
end LogicalQ
