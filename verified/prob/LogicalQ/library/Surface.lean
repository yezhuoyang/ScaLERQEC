import LogicalQ.library.Parts
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.List.GetD
import Mathlib.Logic.Equiv.Fin.Basic
/-!
# The surface codes `⟦a·b, 1, min a b⟧`, for all `a` and `b`, and their XZZX form `⟦d², 1, d⟧`, for every `d`

Written by an AI agent.  Nobody has to read the proofs below: Lean has checked them.  What has to be read is `Code.lean`.

The proof for the distance: each of the `a` rows with X is the same logical operator, up to checks.  An error that changes it has to touch
each row, so it is on at least `a` qubits.  In the same way for the `b` columns with Z.
-/
namespace LogicalQ
open Finset

/-! ## Exchange X and Z on some qubits -/
section
variable {n k : ℕ} (T : Fin n → Bool)

/-- What a Hadamard gate on each qubit of `T` does to a Pauli operator. -/
def Pauli.swap (p : Pauli n) : Pauli n :=
  ⟨p.a + twice (∑ q, if T q then p.x q * p.z q else 0), fun q => if T q then p.z q else p.x q, fun q => if T q then p.x q else p.z q⟩
def Code.swap (C : Code n k) : Code n k := ⟨fun i => (C.S i).swap T, fun j => (C.X j).swap T, fun j => (C.Z j).swap T, C.T.map (·.swap T)⟩

theorem same_iff (a b : ZMod 2) : a = b ↔ a + b = 0 := by revert a b; decide
theorem Pauli.swap_comm (p q : Pauli n) : (p.swap T).comm (q.swap T) = p.comm q := by
  simp only [Pauli.comm, decide_eq_decide]
  rw [same_iff, same_iff (p.z ⬝ᵥ q.x)]
  simp only [dotProduct, swap, ← sum_add_distrib]
  refine Eq.congr (sum_congr rfl fun i _ => ?_) rfl
  split <;> ring
theorem Pauli.swap_good (p : Pauli n) : (p.swap T).good = p.good := by
  have same : (p.swap T).z ⬝ᵥ (p.swap T).x = p.z ⬝ᵥ p.x := by
    simp only [dotProduct, swap]; refine sum_congr rfl fun i _ => ?_; split <;> ring
  have none : ∀ v : Fin n → ZMod 2, v + v = 0 := fun v => funext fun _ => CharTwo.add_self_eq_zero _
  have two : ∀ (a : ZMod 4) (b : ZMod 2), a + twice b + (a + twice b) = a + a := by decide
  simp only [good, mul, same, none, one, decide_eq_decide, Pauli.mk.injEq, and_true]
  rw [show (p.swap T).a = p.a + twice _ from rfl, two]
theorem Pauli.swap_weight (p : Pauli n) : (p.swap T).weight = p.weight := by
  simp only [weight, swap]; congr 1; ext q; by_cases h : T q <;> simp [h, or_comm]
theorem Pauli.swap_swap (p : Pauli n) : ∃ e : Pauli n, (∀ r : Pauli n, (r.swap T).comm p = r.comm e) ∧ e.weight = p.weight := by
  refine ⟨p.swap T, fun r => ?_, p.swap_weight T⟩
  rw [← Pauli.swap_comm T]
  simp only [Pauli.comm, decide_eq_decide]
  have : (r.swap T).swap T = ⟨((r.swap T).swap T).a, r.x, r.z⟩ := by
    refine Pauli.ext rfl ?_ ?_ <;> funext q <;> simp only [swap] <;> split <;> rfl
  rw [this]

/-- The exchange changes no parameter of the code. -/
theorem Code.Parts.swap {C : Code n k} {d : ℕ} (h : C.Parts d) : (C.swap T).Parts d where
  size := h.size
  none := by simp [Code.swap, h.none]
  good := by simpa only [Code.swap, Pauli.swap_good] using h.good
  checks := by simpa only [Code.swap, Pauli.swap_comm] using h.checks
  logical := by simpa only [Code.swap, Pauli.swap_comm] using h.logical
  pairs := by simpa only [Code.swap, Pauli.swap_comm] using h.pairs
  free i := by
    obtain ⟨e, g⟩ := h.free i
    exact ⟨e.swap T, by simpa only [Code.swap, Pauli.swap_comm] using g⟩
  distance e w s := by
    obtain ⟨e', g, v⟩ := e.swap_swap T
    simp only [Code.swap, g] at s ⊢
    exact h.distance e' (v ▸ w) s
end

/-- The same checks, and the names X̄ and Z̄ exchanged. -/
def Code.dual {n k : ℕ} (C : Code n k) : Code n k := ⟨C.S, C.Z, C.X, C.T⟩
theorem Code.Parts.dual {n k d : ℕ} {C : Code n k} (h : C.Parts d) : C.dual.Parts d where
  size := h.size
  none := h.none
  good := ⟨h.good.1, h.good.2.2, h.good.2.1⟩
  checks := h.checks
  logical i j := (h.logical i j).symm
  pairs j j' := by
    refine ⟨(h.pairs j j').2.1, (h.pairs j j').1, ?_⟩
    have := (h.pairs j' j).2.2
    simp only [Code.dual, Pauli.comm, decide_eq_true_eq] at this ⊢
    rw [eq_comm, this, ne_comm]
  free := h.free
  distance e w s j := (h.distance e w s j).symm

/-- With Z̄ on at most `d` qubits, the distance is `d`. -/
theorem Code.Parts.is' {n k d : ℕ} {C : Code n k} (h : C.Parts d) (j : Fin k) (w : (C.Z j).weight ≤ d) : C.Is d where
  commute := ⟨h.good.1, h.checks⟩
  count := ⟨h.size, h.free, by simp [h.none]⟩
  logical := ⟨fun j => ⟨h.good.2.1 j, h.good.2.2 j⟩, h.logical, h.pairs⟩
  lower := h.distance
  upper := ⟨C.Z j, w, fun i => (h.logical i j).2, j, fun q => (h.pairs j j).2.2.1 q.1 rfl⟩

/-! ## A code whose checks are a list -/
section
variable {n k d : ℕ} {α : Type}

def Code.list (S : List (Pauli n)) (X Z : Pauli n) : Code n k := ⟨fun i => S.getD i .one, fun _ => X, fun _ => Z, []⟩

theorem Code.Parts.different {C : Code n k} (h : C.Parts d) {i i' : Fin (n - k)} (e : C.S i = C.S i') : i = i' := by
  obtain ⟨w, g⟩ := h.free i
  by_contra c; exact (g i).1 (e ▸ (g i').2 (Ne.symm c)) rfl

/-- The same checks in another order.  `g i` is the place of check `i`, and `f` gives the check at a place. -/
theorem Code.Parts.listed {C : Code n k} (h : C.Parts d) {X Z : Pauli n} (hX : ∀ j, C.X j = X) (hZ : ∀ j, C.Z j = Z) (P : List α) (f : α → Pauli n)
    (g : Fin (n - k) → α) (one : P.Nodup) (all : ∀ p, p ∈ P ↔ ∃ i, g i = p) (e : ∀ i, C.S i = f (g i)) :
    (Code.list (P.map f) X Z : Code n k).Parts d := by
  have inj : Function.Injective g := fun i i' q => h.different (by rw [e, e, q])
  have len : P.length = n - k := by
    rw [((List.perm_ext_iff_of_nodup one (List.nodup_ofFn.2 inj)).2 fun p => by rw [all, List.mem_ofFn]).length_eq, List.length_ofFn]
  have get : ∀ i : Fin (n - k), ∃ j, g j = P[i.val]'(by rw [len]; exact i.isLt) := fun i => (all _).1 (List.getElem_mem _)
  choose σ hσ using get
  have S : ∀ i, (Code.list (P.map f) X Z : Code n k).S i = C.S (σ i) := by
    intro i; rw [e, hσ]; simp only [Code.list]
    rw [List.getD_eq_getElem _ _ (by rw [List.length_map, len]; exact i.isLt), List.getElem_map]
  have σi : ∀ i i', σ i = σ i' ↔ i = i' := by
    intro i i'; refine ⟨fun q => ?_, fun q => q ▸ rfl⟩
    have := hσ i; rw [q, hσ i'] at this; exact Fin.ext ((List.Nodup.getElem_inj_iff one).1 this.symm)
  have X' : ∀ j, (Code.list (P.map f) X Z : Code n k).X j = C.X j := fun j => (hX j).symm
  have Z' : ∀ j, (Code.list (P.map f) X Z : Code n k).Z j = C.Z j := fun j => (hZ j).symm
  have onto : ∀ i, ∃ i', σ i' = i := Finite.surjective_of_injective (f := σ) fun i i' => (σi i i').1
  exact {
    size := h.size
    none := rfl
    good := ⟨fun i => by rw [S]; exact h.good.1 _, fun j => by rw [X']; exact h.good.2.1 j, fun j => by rw [Z']; exact h.good.2.2 j⟩
    checks := fun i i' => by rw [S, S]; exact h.checks _ _
    logical := fun i j => by rw [S, X', Z']; exact h.logical _ j
    pairs := fun j j' => by rw [X', X', Z', Z']; exact h.pairs j j'
    free := fun i => by
      obtain ⟨w, q⟩ := h.free (σ i)
      exact ⟨w, fun i' => by rw [S, q, ne_eq, ne_eq, σi]⟩
    distance := fun w l s j => by
      rw [X', Z']; exact h.distance w l (fun i => by obtain ⟨i', rfl⟩ := onto i; rw [← S]; exact s i') j }

theorem Pauli.comm_self (p : Pauli n) : p.comm p := by simp [Pauli.comm, dotProduct_comm]

/-- What has to be shown for a code with one logical qubit whose checks are a list. -/
theorem Code.Parts.of_list {P : List α} {f : α → Pauli n} {X Z : Pauli n} (size : 1 ≤ n) (len : P.length = n - 1) (one : P.Nodup)
    (good : ∀ p, (f p).good) (good' : X.good ∧ Z.good) (checks : ∀ p ∈ P, ∀ p' ∈ P, (f p).comm (f p'))
    (logical : ∀ p ∈ P, (f p).comm X ∧ (f p).comm Z) (pair : ¬ X.comm Z) (free : ∀ p ∈ P, ∃ e, ∀ p' ∈ P, (f p').comm e ↔ p' ≠ p)
    (distance : ∀ e : Pauli n, e.weight < d → (∀ p ∈ P, (f p).comm e) → X.comm e ∧ Z.comm e) : (Code.list (P.map f) X Z : Code n 1).Parts d := by
  have at_ : ∀ i : Fin (n - 1), i.val < P.length := fun i => by rw [len]; exact i.isLt
  have S : ∀ i, (Code.list (P.map f) X Z : Code n 1).S i = f (P[i.val]'(at_ i)) := by
    intro i; simp only [Code.list]
    rw [List.getD_eq_getElem _ _ (by rw [List.length_map]; exact at_ i), List.getElem_map]
  have mem : ∀ i : Fin (n - 1), P[i.val]'(at_ i) ∈ P := fun i => List.getElem_mem _
  exact {
    size := size
    none := rfl
    good := ⟨fun i => by rw [S]; exact good _, fun _ => good'.1, fun _ => good'.2⟩
    checks := fun i i' => by rw [S, S]; exact checks _ (mem i) _ (mem i')
    logical := fun i _ => by rw [S]; exact logical _ (mem i)
    pairs := fun j j' => by
      have : j = j' := Subsingleton.elim _ _
      exact ⟨X.comm_self, Z.comm_self, ⟨fun h => absurd h pair, fun h => absurd this h⟩⟩
    free := fun i => by
      obtain ⟨e, h⟩ := free _ (mem i)
      exact ⟨e, fun i' => by rw [S, h _ (mem i'), ne_eq, ne_eq, List.Nodup.getElem_inj_iff one, Fin.ext_iff]⟩
    distance := fun e w s _ => distance e w fun p m => by
      obtain ⟨i, l, rfl⟩ := List.getElem_of_mem m
      have := s ⟨i, by rw [← len]; exact l⟩
      rwa [S] at this }
end

/-! ## The surface code -/
namespace Surface
variable {a b d : ℕ}

/-- A pattern on `a` rows and `b` columns.  Qubit `b·i + j` is in row `i` and in column `j`. -/
def grid (a b : ℕ) (u v : ℕ → ZMod 2) : Fin (a * b) → ZMod 2 := fun q => u (q / b) * v (q % b)
/-- number `r` only -/
def one (r : ℕ) : ℕ → ZMod 2 := fun i => if i = r then 1 else 0
/-- number `r - 1` and number `r` -/
def two (r : ℕ) : ℕ → ZMod 2 := fun i => if i = r ∨ i + 1 = r then 1 else 0

/-- The check at the corner between the rows `r - 1` and `r` and the columns `c - 1` and `c`: X if `r + c` is odd, else Z.  At the
border it is on two qubits. -/
def tile (a b : ℕ) (p : ℕ × ℕ) : Pauli (a * b) :=
  if (p.1 + p.2) % 2 = 1 then ⟨0, grid a b (two p.1) (two p.2), 0⟩ else ⟨0, 0, grid a b (two p.1) (two p.2)⟩
/-- rows from `a` to `b` and columns from `a'` to `b'`, one after the other -/
def corners (a b a' b' : ℕ) : List (ℕ × ℕ) := (List.range' a (b + 1 - a)).flatMap fun r => (List.range' a' (b' + 1 - a')).map fun c => (r, c)

/-- First the checks with X, then those with Z. -/
def places (a b : ℕ) : List (ℕ × ℕ) :=
  (corners 1 (a - 1) 0 b).filter (fun p => (p.1 + p.2) % 2 = 1) ++ (corners 0 a 1 (b - 1)).filter fun p => (p.1 + p.2) % 2 = 0
/-- X̄ is the first row, and Z̄ is the first column. -/
def rectangle (a b : ℕ) : Code (a * b) 1 := .list ((places a b).map (tile a b)) ⟨0, grid a b (one 0) 1, 0⟩ ⟨0, 0, grid a b 1 (one 0)⟩
def code (d : ℕ) : Code (d * d) 1 := rectangle d d

/-- every second qubit -/
def second (d : ℕ) (q : Fin (d * d)) : Bool := (q.val / d + q.val % d) % 2 = 0
/-- First the checks inside, then the upper, the lower, the left and the right border. -/
def places' (d : ℕ) : List (ℕ × ℕ) :=
  corners 1 (d - 1) 1 (d - 1) ++ (corners 0 0 1 (d - 1)).filter (fun p => p.2 % 2 = 0) ++ (corners d d 1 (d - 1)).filter (fun p => (d + p.2) % 2 = 0) ++
    (corners 1 (d - 1) 0 0).filter (fun p => p.1 % 2 = 1) ++ (corners 1 (d - 1) d d).filter fun p => (p.1 + d) % 2 = 1
/-- The surface code with X and Z exchanged on every second qubit, those where row + column is even.  So every check inside is XZZX, and
X̄ is a column. -/
def xzzx (d : ℕ) : Code (d * d) 1 :=
  .list ((places' d).map fun p => (tile d d p).swap (second d)) (.swap (second d) ⟨0, 0, grid d d 1 (one 0)⟩) (.swap (second d) ⟨0, grid d d (one 0) 1, 0⟩)

/-! ### Numbers of common qubits -/

def line (d : ℕ) (u v : ℕ → ZMod 2) : ZMod 2 := ∑ i ∈ range d, u i * v i

theorem line_comm (u v) : line d u v = line d v u := sum_congr rfl fun _ _ => mul_comm _ _
theorem line_one {r : ℕ} (h : r < d) (v) : line d (one r) v = v r := by
  simp only [line, one, ite_mul, one_mul, zero_mul]; rw [sum_ite_eq' (range d) r]; simp [h]
theorem two_succ (r : ℕ) : two (r + 1) = one (r + 1) + one r := by
  funext i; simp only [two, one, Pi.add_apply]
  by_cases a : i = r + 1
  · have : i ≠ r := by omega
    simp [a]
  · by_cases b : i = r <;> simp [a, b]
theorem line_add (u u' v) : line d (u + u') v = line d u v + line d u' v := by
  simp only [line, ← sum_add_distrib, Pi.add_apply, add_mul]
theorem line_two {r : ℕ} (h : 0 < r) (h' : r < d) (v) : line d (two r) v = v r + v (r - 1) := by
  obtain ⟨r, rfl⟩ : ∃ s, r = s + 1 := ⟨r - 1, by omega⟩
  rw [two_succ, line_add, line_one h', line_one (by omega)]; rfl
theorem twice_one : (1 : ZMod 2) + 1 = 0 := rfl
theorem line_two_one {r : ℕ} (h : 0 < r) (h' : r < d) : line d (two r) 1 = 0 := by rw [line_two h h']; rfl
theorem line_one_two {r : ℕ} (h : 0 < r) (h' : r < d) : line d 1 (two r) = 0 := by rw [line_comm, line_two_one h h']
theorem line_two_two {r s : ℕ} (h : 0 < r) (h' : r < d) : line d (two r) (two s) = if s = r + 1 ∨ s + 1 = r then 1 else 0 := by
  rw [line_two h h']; simp only [two]
  by_cases a : s = r
  · subst a; have : s - 1 + 1 = s := by omega
    simp [this, twice_one]
  · by_cases b : s = r + 1
    · have : ¬ (r - 1 = s ∨ r - 1 + 1 = s) := by omega
      simp [b]; omega
    · by_cases c : s + 1 = r
      · have : ¬ (r = s ∨ r + 1 = s) := by omega
        have e : r - 1 = s := by omega
        simp [this, e, c]
      · have u : ¬ (r = s ∨ r + 1 = s) := by omega
        have v : ¬ (r - 1 = s ∨ r - 1 + 1 = s) := by omega
        simp only [u, v, b, c, or_self, if_false, add_zero]

theorem grid_dot (u v u' v' : ℕ → ZMod 2) : grid a b u v ⬝ᵥ grid a b u' v' = line a u u' * line b v v' := by
  simp only [dotProduct, grid, line, ← Fin.sum_univ_eq_sum_range (fun i => _ * _)]
  rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type, sum_mul_sum]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  have p : 0 < b := j.pos
  simp only [finProdFinEquiv_apply_val]
  rw [Nat.add_mul_div_left _ _ p, Nat.div_eq_of_lt j.isLt, Nat.zero_add, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt j.isLt]
  ring

/-! ### Rows and columns -/

theorem all_columns (p : ℕ) {j : ℕ} (h : j < b) : ∑ c ∈ (range (b + 1)).filter (fun c => c % 2 = p % 2), two c j = 1 := by
  have : ∀ c ∈ (range (b + 1)).filter (fun c => c % 2 = p % 2), two c j = if c = j + (j + p) % 2 then 1 else 0 := by
    intro c m; simp only [mem_filter] at m; simp only [two]; congr 1; rw [eq_iff_iff]; omega
  rw [sum_congr rfl this, sum_ite_eq', if_pos (by simp only [mem_filter, mem_range]; omega)]

/-- If `f` meets no check in two rows, then it meets both rows in the same way. -/
theorem next {f : Fin (a * b) → ZMod 2} {p : ℕ} (o : p < 2) (h : ∀ r c, 0 < r → r < a → c ≤ b → (r + c) % 2 = p → grid a b (two r) (two c) ⬝ᵥ f = 0)
    {i : ℕ} (l : i + 1 < a) : grid a b (one (i + 1)) 1 ⬝ᵥ f = grid a b (one i) 1 ⬝ᵥ f := by
  have all : grid a b (two (i + 1)) 1 = ∑ c ∈ (range (b + 1)).filter (fun c => c % 2 = (i + 1 + p) % 2), grid a b (two (i + 1)) (two c) := by
    funext q
    have pos : 0 < b := Nat.pos_of_ne_zero fun z => by have := q.isLt; simp [z] at this
    have : q.val % b < b := Nat.mod_lt _ pos
    rw [sum_apply]; simp only [grid, ← mul_sum]; rw [all_columns _ this]; rfl
  have zero : grid a b (two (i + 1)) 1 ⬝ᵥ f = 0 := by
    rw [all, sum_dotProduct]; refine sum_eq_zero fun c m => ?_
    simp only [mem_filter, mem_range] at m
    exact h _ _ (by omega) l (by omega) (by omega)
  rw [same_iff, ← add_dotProduct, ← zero]; congr 1; funext q
  simp only [grid, two_succ, Pi.add_apply, add_mul]

/-- An error on fewer than `a` qubits misses a row. -/
theorem row {f : Fin (a * b) → ZMod 2} {p : ℕ} (o : p < 2) (h : ∀ r c, 0 < r → r < a → c ≤ b → (r + c) % 2 = p → grid a b (two r) (two c) ⬝ᵥ f = 0)
    (w : (univ.filter fun q => f q ≠ 0).card < a) : grid a b (one 0) 1 ⬝ᵥ f = 0 := by
  by_contra k
  have all : ∀ i < a, grid a b (one i) 1 ⬝ᵥ f ≠ 0 := by
    intro i; induction i with
    | zero => exact fun _ => k
    | succ i ih => intro l; rw [next o h l]; exact ih (by omega)
  refine absurd w (not_lt.2 ?_)
  calc a = (range a).card := (card_range a).symm
    _ ≤ ((univ.filter fun q => f q ≠ 0).image fun q : Fin (a * b) => q.val / b).card := card_le_card fun i m => by
        obtain ⟨q, _, hq⟩ := exists_ne_zero_of_sum_ne_zero (all i (mem_range.1 m))
        simp only [mem_image, mem_filter, mem_univ, true_and]
        refine ⟨q, right_ne_zero_of_mul hq, ?_⟩
        by_contra c; exact hq (by simp [grid, one, c])
    _ ≤ _ := card_image_le

/-- Rows become columns. -/
def turn (a b : ℕ) : Fin (a * b) ≃ Fin (b * a) := finProdFinEquiv.symm.trans ((Equiv.prodComm _ _).trans finProdFinEquiv)
theorem grid_turn (u v : ℕ → ZMod 2) (q : Fin (a * b)) : grid b a u v (turn a b q) = grid a b v u q := by
  obtain ⟨⟨i, j⟩, rfl⟩ := finProdFinEquiv.surjective q
  have p : 0 < a := i.pos
  have p' : 0 < b := j.pos
  simp only [turn, Equiv.trans_apply, Equiv.symm_apply_apply, Equiv.prodComm_apply, Prod.swap, grid, finProdFinEquiv_apply_val]
  rw [Nat.add_mul_div_left _ _ p, Nat.add_mul_div_left _ _ p', Nat.div_eq_of_lt j.isLt, Nat.div_eq_of_lt i.isLt, Nat.add_mul_mod_self_left,
    Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt j.isLt, Nat.mod_eq_of_lt i.isLt, Nat.zero_add, Nat.zero_add, mul_comm]
theorem dot_turn (u v : ℕ → ZMod 2) (f : Fin (a * b) → ZMod 2) : grid b a u v ⬝ᵥ (f ∘ (turn a b).symm) = grid a b v u ⬝ᵥ f := by
  simp only [dotProduct]; rw [← (turn a b).sum_comp]
  exact sum_congr rfl fun q _ => by rw [grid_turn, Function.comp_apply, Equiv.symm_apply_apply]
theorem column {f : Fin (a * b) → ZMod 2} {p : ℕ} (o : p < 2) (h : ∀ c r, 0 < c → c < b → r ≤ a → (c + r) % 2 = p → grid a b (two r) (two c) ⬝ᵥ f = 0)
    (w : (univ.filter fun q => f q ≠ 0).card < b) : grid a b 1 (one 0) ⬝ᵥ f = 0 := by
  rw [← dot_turn]
  refine row o (fun c r x y z t => by rw [dot_turn]; exact h c r x y z t) (lt_of_le_of_lt (le_of_eq ?_) w)
  exact card_bij (fun q _ => (turn a b).symm q) (by simp) (fun _ _ _ _ e => (turn a b).symm.injective e) fun q m => ⟨turn a b q, by simpa using m, by simp⟩

/-! ### The places of the checks -/

theorem mem_corners {a b a' b' : ℕ} {p : ℕ × ℕ} : p ∈ corners a b a' b' ↔ (a ≤ p.1 ∧ p.1 ≤ b) ∧ a' ≤ p.2 ∧ p.2 ≤ b' := by
  obtain ⟨r, c⟩ := p
  simp only [corners, List.mem_flatMap, List.mem_map, List.mem_range'_1, Prod.mk.injEq]
  constructor
  · rintro ⟨r', x, c', y, rfl, rfl⟩; omega
  · intro h; exact ⟨r, by omega, c, by omega, rfl, rfl⟩
theorem one_corners (a b a' b' : ℕ) : (corners a b a' b').Nodup := by
  refine List.nodup_flatMap.2 ⟨fun r _ => (List.nodup_range' ..).map fun _ _ h => (Prod.mk.inj h).2, ?_⟩
  refine (List.nodup_range' ..).imp fun {r r'} n => ?_
  intro p x y; simp only [List.mem_map] at x y
  obtain ⟨_, _, rfl⟩ := x; obtain ⟨_, _, h⟩ := y; exact n (Prod.mk.inj h).1.symm
theorem mem_places {p : ℕ × ℕ} (ha : 0 < a) (hb : 0 < b) : p ∈ places a b ↔
    (p.1 + p.2) % 2 = 1 ∧ (0 < p.1 ∧ p.1 < a ∧ p.2 ≤ b) ∨ (p.1 + p.2) % 2 = 0 ∧ (0 < p.2 ∧ p.2 < b ∧ p.1 ≤ a) := by
  simp only [places, List.mem_append, List.mem_filter, mem_corners, decide_eq_true_eq]; omega
theorem one_places : (places a b).Nodup := by
  refine List.Nodup.append ((one_corners ..).filter _) ((one_corners ..).filter _) fun p x y => ?_
  simp only [List.mem_filter, decide_eq_true_eq] at x y; omega

theorem odd_row (r m : ℕ) : (((List.range' 0 (m + 1)).map fun c => (r, c)).filter fun p : ℕ × ℕ => (p.1 + p.2) % 2 = 1).length = (m + 1 + r % 2) / 2 := by
  induction m with
  | zero => rcases Nat.mod_two_eq_zero_or_one r with h | h <;> simp [h]
  | succ m ih =>
    rw [List.range'_concat, List.map_append, List.filter_append, List.length_append, ih]
    rcases Nat.mod_two_eq_zero_or_one (r + (m + 1)) with h | h <;> simp [h] <;> omega
theorem even_row (r m : ℕ) : (((List.range' 1 m).map fun c => (r, c)).filter fun p : ℕ × ℕ => (p.1 + p.2) % 2 = 0).length = (m + r % 2) / 2 := by
  induction m with
  | zero => rcases Nat.mod_two_eq_zero_or_one r with h | h <;> simp [h]
  | succ m ih =>
    rw [List.range'_concat, List.map_append, List.filter_append, List.length_append, ih]
    rcases Nat.mod_two_eq_zero_or_one (r + (1 + m)) with h | h <;> simp [h] <;> omega
/-- There are as many checks as there have to be. -/
theorem length_places (ha : 0 < a) (hb : 0 < b) : (places a b).length = a * b - 1 := by
  obtain ⟨m, rfl⟩ : ∃ m, a = m + 1 := ⟨a - 1, by omega⟩
  obtain ⟨l, rfl⟩ : ∃ l, b = l + 1 := ⟨b - 1, by omega⟩
  have key : (((List.range' 1 m).flatMap fun r => (List.range' 0 (l + 1 + 1)).map fun c => (r, c)).filter fun p : ℕ × ℕ => (p.1 + p.2) % 2 = 1).length +
      (((List.range' 0 (m + 2)).flatMap fun r => (List.range' 1 l).map fun c => (r, c)).filter fun p : ℕ × ℕ => (p.1 + p.2) % 2 = 0).length + 1 =
      (m + 1) * (l + 1) := by
    clear ha hb
    induction m with
    | zero =>
      have e := even_row 0 l
      have e' := even_row 1 l
      rw [show List.range' 0 (0 + 2) = [0, 1] from rfl, List.flatMap_cons, List.flatMap_cons, List.filter_append, List.filter_append, List.length_append,
        List.length_append, e, e']
      simp; omega
    | succ m ih =>
      have e := odd_row (1 + 1 * m) (l + 1)
      have e' := even_row (0 + 1 * (m + 2)) l
      rw [List.range'_concat (n := m), List.range'_concat (n := m + 2), List.flatMap_append, List.flatMap_append, List.filter_append, List.filter_append,
        List.length_append, List.length_append, List.flatMap_singleton, List.flatMap_singleton, e, e', add_mul (m + 1) 1, ← ih]
      omega
  simp only [places, corners, List.length_append, Nat.add_sub_cancel, Nat.sub_zero]
  exact Nat.eq_sub_of_add_eq key

/-! ### All parameters -/

/-- An X check and a Z check have no qubit in common, or two. -/
theorem even {r c r' c' : ℕ} (x : 0 < r) (y : r < a) (x' : 0 < c') (y' : c' < b) (o : (r + c) % 2 = 1) (e : (r' + c') % 2 = 0) :
    grid a b (two r) (two c) ⬝ᵥ grid a b (two r') (two c') = 0 := by
  rw [grid_dot, line_two_two x y, line_comm, line_two_two x' y']
  split <;> split <;> first | rfl | (exfalso; omega)

/-- rows (or columns) from `r` on -/
def from' (r : ℕ) : ℕ → ZMod 2 := fun i => if r ≤ i then 1 else 0
theorem string {r c r' c' p : ℕ} (x' : 0 < r') (y' : r' < a) (z : c ≤ b) (pos : 0 < b) (e : (r + c) % 2 = p) (e' : (r' + c') % 2 = p) :
    line a (two r') (from' r) * line b (two c') (one (min c (b - 1))) = if r' = r ∧ c' = c then 1 else 0 := by
  rw [line_two x' y', line_comm (two c'), line_one (by omega)]; simp only [from', two]
  by_cases h : r' = r
  · subst h
    have : ¬ r' ≤ r' - 1 := by omega
    simp only [le_refl, this, if_true, if_false, add_zero, one_mul, true_and]; congr 1; rw [eq_iff_iff]; omega
  · have : (r ≤ r') ↔ r ≤ r' - 1 := by omega
    simp only [this, h, false_and, if_false]; split <;> simp [twice_one]

theorem good_x {n : ℕ} (v : Fin n → ZMod 2) : (⟨0, v, 0⟩ : Pauli n).good := by
  have : v + v = 0 := funext fun _ => CharTwo.add_self_eq_zero _
  simp [Pauli.good, Pauli.mul, this, Pauli.one, twice]
theorem good_z {n : ℕ} (v : Fin n → ZMod 2) : (⟨0, 0, v⟩ : Pauli n).good := by
  have : v + v = 0 := funext fun _ => CharTwo.add_self_eq_zero _
  simp [Pauli.good, Pauli.mul, this, Pauli.one, twice]
theorem tile_x {p : ℕ × ℕ} (o : (p.1 + p.2) % 2 = 1) : tile a b p = ⟨0, grid a b (two p.1) (two p.2), 0⟩ := if_pos o
theorem tile_z {p : ℕ × ℕ} (e : (p.1 + p.2) % 2 = 0) : tile a b p = ⟨0, 0, grid a b (two p.1) (two p.2)⟩ := if_neg (by omega)

theorem parts (ha : 0 < a) (hb : 0 < b) : (rectangle a b).Parts (min a b) := by
  have zero : (1 : ZMod 2) ≠ 0 := by decide
  refine .of_list (Nat.mul_pos ha hb) (length_places ha hb) one_places (fun p => ?_) ⟨good_x _, good_z _⟩ (fun p m p' m' => ?_) (fun p m => ?_) ?_
    (fun p m => ?_) fun e w s => ?_
  · rw [tile]; split; exacts [good_x _, good_z _]
  · rcases (mem_places ha hb).1 m with ⟨o, h⟩ | ⟨o, h⟩ <;> rcases (mem_places ha hb).1 m' with ⟨o', h'⟩ | ⟨o', h'⟩
    · simp [tile_x o, tile_x o', Pauli.comm]
    · simp [tile_x o, tile_z o', Pauli.comm, dotProduct_comm (grid a b (two p'.1) (two p'.2)), even h.1 h.2.1 h'.1 h'.2.1 o o']
    · simp [tile_z o, tile_x o', Pauli.comm, dotProduct_comm (grid a b (two p.1) (two p.2)), even h'.1 h'.2.1 h.1 h.2.1 o' o]
    · simp [tile_z o, tile_z o', Pauli.comm]
  · rcases (mem_places ha hb).1 m with ⟨o, h⟩ | ⟨o, h⟩
    · simp [tile_x o, Pauli.comm, grid_dot, line_one_two h.1 h.2.1]
    · simp [tile_z o, Pauli.comm, grid_dot, line_two_one h.1 h.2.1]
  · simp only [Pauli.comm, dotProduct_zero, decide_eq_true_eq]
    rw [grid_dot, line_comm 1, line_one ha, line_one hb]; exact fun k => zero k.symm
  · rcases (mem_places ha hb).1 m with ⟨o, h⟩ | ⟨o, h⟩
    · refine ⟨⟨0, 0, grid a b (from' p.1) (one (min p.2 (b - 1)))⟩, fun p' m' => ?_⟩
      rcases (mem_places ha hb).1 m' with ⟨o', h'⟩ | ⟨o', h'⟩
      · simp only [tile_x o', Pauli.comm, dotProduct_zero, decide_eq_true_eq]
        rw [grid_dot, line_comm (from' _), line_comm (one _), string h'.1 h'.2.1 h.2.2 hb o o', ne_eq, Prod.ext_iff]
        split <;> rename_i q <;> simp [q]
      · simp only [tile_z o', Pauli.comm, dotProduct_zero, decide_true, true_iff]
        rintro rfl; omega
    · refine ⟨⟨0, grid a b (one (min p.1 (a - 1))) (from' p.2), 0⟩, fun p' m' => ?_⟩
      rcases (mem_places ha hb).1 m' with ⟨o', h'⟩ | ⟨o', h'⟩
      · simp only [tile_x o', Pauli.comm, zero_dotProduct, decide_true, true_iff]
        rintro rfl; omega
      · simp only [tile_z o', Pauli.comm, zero_dotProduct, decide_eq_true_eq]
        rw [grid_dot, mul_comm, string (p := 0) h'.1 h'.2.1 h.2.2 ha (by rw [Nat.add_comm]; exact o) (by rw [Nat.add_comm]; exact o'), ne_eq,
          Prod.ext_iff]
        split <;> rename_i q <;> simp <;> tauto
  · have wx : (univ.filter fun q => e.x q ≠ 0).card < b :=
      lt_of_le_of_lt (card_le_card fun q m => by simp at m ⊢; exact .inl m) (lt_of_lt_of_le w (min_le_right _ _))
    have wz : (univ.filter fun q => e.z q ≠ 0).card < a :=
      lt_of_le_of_lt (card_le_card fun q m => by simp at m ⊢; exact .inr m) (lt_of_lt_of_le w (min_le_left _ _))
    simp only [Pauli.comm, zero_dotProduct, decide_eq_true_eq]
    constructor
    · rw [dotProduct_comm]
      refine (row (p := 1) (by omega) (fun r c x y z t => ?_) wz).symm
      have := s (r, c) ((mem_places ha hb).2 (.inl ⟨t, x, y, z⟩))
      simp only [tile_x (p := (r, c)) t, Pauli.comm, zero_dotProduct, decide_eq_true_eq] at this
      rw [dotProduct_comm]; exact this.symm
    · rw [dotProduct_zero]
      refine column (p := 0) (by omega) (fun c r x y z t => ?_) wx
      have t' : (r + c) % 2 = 0 := by rw [Nat.add_comm]; exact t
      have := s (r, c) ((mem_places ha hb).2 (.inr ⟨t', x, y, z⟩))
      simpa only [tile_z (p := (r, c)) t', Pauli.comm, dotProduct_zero, decide_eq_true_eq] using this

theorem xzzx_parts (d : ℕ) (h : 0 < d) : (xzzx d).Parts d := by
  have p := (parts h h).swap (second d)
  rw [min_self] at p
  have at_ : ∀ i : Fin (d * d - 1), i.val < (places d d).length := fun i => by rw [length_places h h]; exact i.isLt
  refine p.dual.listed (fun _ => rfl) (fun _ => rfl) (places' d) _ (fun i => (places d d)[i.val]'(at_ i)) ?_ (fun q => ?_) fun i => ?_
  · refine List.Nodup.append (List.Nodup.append (List.Nodup.append (List.Nodup.append (one_corners ..) ((one_corners ..).filter _) ?_)
      ((one_corners ..).filter _) ?_) ((one_corners ..).filter _) ?_) ((one_corners ..).filter _) ?_ <;> intro p x y <;>
      simp only [List.mem_append, List.mem_filter, mem_corners, decide_eq_true_eq] at x y <;> omega
  · have : (∃ i : Fin (d * d - 1), (places d d)[i.val]'(at_ i) = q) ↔ q ∈ places d d := by
      rw [List.mem_iff_getElem]
      exact ⟨fun ⟨i, e⟩ => ⟨i, at_ i, e⟩, fun ⟨i, l, e⟩ => ⟨⟨i, by rw [← length_places h h]; exact l⟩, e⟩⟩
    rw [this, mem_places h h]
    simp only [places', List.mem_append, List.mem_filter, mem_corners, decide_eq_true_eq]; omega
  · simp only [Code.dual, Code.swap, rectangle, Code.list]
    rw [List.getD_eq_getElem _ _ (by rw [List.length_map]; exact at_ i), List.getElem_map]

/-! ### Weights -/

/-- Z̄ is one column. -/
theorem column_weight (a b : ℕ) : (⟨0, 0, grid a b 1 (one 0)⟩ : Pauli (a * b)).weight ≤ a := by
  refine (Pauli.weight_le ((List.range a).map (b * ·)) fun q k => ?_).trans (by simp)
  have m : q.val % b = 0 := by
    by_contra c; exact k.elim (fun k => k rfl) fun k => k (by simp [grid, one, c])
  exact List.mem_map.2 ⟨q / b, List.mem_range.2 (Nat.div_lt_of_lt_mul (lt_of_lt_of_eq q.isLt (Nat.mul_comm a b))), by have := Nat.div_add_mod q.val b; omega⟩
/-- X̄ is one row. -/
theorem row_weight (a b : ℕ) : (⟨0, grid a b (one 0) 1, 0⟩ : Pauli (a * b)).weight ≤ b := by
  refine (Pauli.weight_le (List.range b) fun q k => ?_).trans (by simp)
  have m : q.val / b = 0 := by
    by_contra c; exact k.elim (fun k => k (by simp [grid, one, c])) fun k => k rfl
  have pos : 0 < b := Nat.pos_of_ne_zero fun z => by have := q.isLt; simp [z] at this
  exact List.mem_range.2 ((Nat.div_eq_zero_iff_lt pos).1 m)

/-- **The surface code on `a` rows and `b` columns has the distance of its shorter side.** -/
theorem rectangle_valid (a b : ℕ) (ha : 0 < a) (hb : 0 < b) : (rectangle a b).Is (min a b) := by
  rcases le_total a b with h | h
  · exact (parts ha hb).is' 0 (by rw [min_eq_left h]; exact column_weight a b)
  · exact (parts ha hb).is 0 (by rw [min_eq_right h]; exact row_weight a b)
theorem valid (d : ℕ) (h : 0 < d) : (code d).Is d := by have := rectangle_valid d d h h; rwa [min_self] at this
theorem short (d : ℕ) : (code d).Short d := ⟨0, rfl, row_weight d d⟩
theorem xzzx_valid (d : ℕ) (h : 0 < d) : (xzzx d).Is d :=
  (xzzx_parts d h).is 0 (by simp only [xzzx, Code.list, Pauli.swap_weight]; exact column_weight d d)

/-- A check is on two rows and two columns. -/
theorem tile_weight (p : ℕ × ℕ) : (tile a b p).weight ≤ 4 := by
  obtain ⟨r, c⟩ := p
  have on : ∀ q : Fin (a * b), (grid a b (two r) (two c) q ≠ 0) → q.val ∈ [b * r + c, b * r + (c - 1), b * (r - 1) + c, b * (r - 1) + (c - 1)] := by
    intro q k
    have e := Nat.div_add_mod q.val b
    have u : q.val / b = r ∨ q.val / b + 1 = r := by by_contra c; exact k (by simp [grid, two, c])
    have v : q.val % b = c ∨ q.val % b + 1 = c := by by_contra c; exact k (by simp [grid, two, c])
    generalize q.val / b = i at e u; generalize q.val % b = j at e v
    rw [← e]; rcases u with rfl | rfl <;> rcases v with rfl | rfl <;> simp
  refine Pauli.weight_le [b * r + c, b * r + (c - 1), b * (r - 1) + c, b * (r - 1) + (c - 1)] fun q k => on q ?_
  simp only [tile] at k; split at k <;> simpa using k
theorem getD_all {α : Type} {n : ℕ} {p : Pauli n → Prop} {l : List α} {f : α → Pauli n} (h : ∀ a, p (f a)) (o : p .one) (i : ℕ) : p ((l.map f).getD i .one) := by
  by_cases k : i < (l.map f).length
  · rw [List.getD_eq_getElem _ _ k, List.getElem_map]; exact h _
  · rwa [List.getD_eq_default _ _ (Nat.le_of_not_lt k)]
theorem weight_one {n : ℕ} : (Pauli.one : Pauli n).weight = 0 := by simp [Pauli.weight, Pauli.one]
theorem rectangle_weight (a b : ℕ) : (rectangle a b).Weight 4 :=
  Code.every_all rfl fun i => getD_all (p := fun s => s.weight ≤ 4) tile_weight (weight_one.trans_le (by omega)) i
theorem weight (d : ℕ) : (code d).Weight 4 := rectangle_weight d d
theorem xzzx_weight (d : ℕ) : (xzzx d).Weight 4 :=
  Code.every_all rfl fun i => getD_all (p := fun s => s.weight ≤ 4) (fun p => (Pauli.swap_weight (second d) (tile d d p)).trans_le (tile_weight p))
    (weight_one.trans_le (by omega)) i
theorem rectangle_css (a b : ℕ) : (rectangle a b).CSS :=
  Code.every_all rfl fun i => getD_all (p := fun s => s.z = 0 ∨ s.x = 0) (fun p => by simp only [tile]; split; exacts [.inl rfl, .inr rfl]) (.inl rfl) i
theorem css (d : ℕ) : (code d).CSS := rectangle_css d d

end Surface
end LogicalQ
