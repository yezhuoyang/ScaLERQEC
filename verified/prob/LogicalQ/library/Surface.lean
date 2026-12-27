import LogicalQ.library.Parts
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.List.GetD
import Mathlib.Logic.Equiv.Fin.Basic
/-!
# The surface codes `⟦d², 1, d⟧` and their XZZX form, for every `d`

Written by an AI agent.  Nobody has to read the proofs below: Lean has checked them.  What has to be read is `Code.lean`.

The proof for the distance: `d` rows with Z are the same logical operator, up to checks.  An error that changes it has to touch each
row, so it is on at least `d` qubits.  In the same way for the columns with X.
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
end

/-! ## The surface code -/
namespace Surface
variable {d : ℕ}

/-- A pattern on `d × d` qubits.  Qubit `d·i + j` is in row `i` and in column `j`. -/
def grid (u v : ℕ → ZMod 2) : Fin (d * d) → ZMod 2 := fun q => u (q / d) * v (q % d)
/-- number `r` only -/
def one (r : ℕ) : ℕ → ZMod 2 := fun i => if i = r then 1 else 0
/-- number `r - 1` and number `r` -/
def two (r : ℕ) : ℕ → ZMod 2 := fun i => if i = r ∨ i + 1 = r then 1 else 0

/-- The check at the corner between the rows `r - 1` and `r` and the columns `c - 1` and `c`: X if `r + c` is odd, else Z.  At the
border it is on two qubits. -/
def tile (d : ℕ) (p : ℕ × ℕ) : Pauli (d * d) :=
  if (p.1 + p.2) % 2 = 1 then ⟨0, grid (two p.1) (two p.2), 0⟩ else ⟨0, 0, grid (two p.1) (two p.2)⟩
/-- The same with X and Z exchanged. -/
def face (d : ℕ) (p : ℕ × ℕ) : Pauli (d * d) :=
  if (p.1 + p.2) % 2 = 0 then ⟨0, grid (two p.1) (two p.2), 0⟩ else ⟨0, 0, grid (two p.1) (two p.2)⟩
/-- rows from `a` to `b` and columns from `a'` to `b'`, one after the other -/
def corners (a b a' b' : ℕ) : List (ℕ × ℕ) := (List.range' a (b + 1 - a)).flatMap fun r => (List.range' a' (b' + 1 - a')).map fun c => (r, c)

/-- First the checks with X, then those with Z. -/
def places (d : ℕ) : List (ℕ × ℕ) :=
  (corners 1 (d - 1) 0 d).filter (fun p => (p.1 + p.2) % 2 = 1) ++ (corners 0 d 1 (d - 1)).filter fun p => (p.1 + p.2) % 2 = 0
/-- X̄ is the first row, and Z̄ is the first column. -/
def code (d : ℕ) : Code (d * d) 1 := .list ((places d).map (tile d)) ⟨0, grid (one 0) 1, 0⟩ ⟨0, 0, grid 1 (one 0)⟩

/-- every second qubit -/
def odd (d : ℕ) (q : Fin (d * d)) : Bool := (q.val / d + q.val % d) % 2 = 1
/-- First the checks inside, then the upper, the lower, the left and the right border. -/
def places' (d : ℕ) : List (ℕ × ℕ) :=
  corners 1 (d - 1) 1 (d - 1) ++ (corners 0 0 1 (d - 1)).filter (fun p => p.2 % 2 = 0) ++ (corners d d 1 (d - 1)).filter (fun p => (d + p.2) % 2 = 0) ++
    (corners 1 (d - 1) 0 0).filter (fun p => p.1 % 2 = 1) ++ (corners 1 (d - 1) d d).filter fun p => (p.1 + d) % 2 = 1
/-- The surface code with X and Z exchanged on every second qubit, those where row + column is even.  So every check inside is XZZX.
(`face` has X and Z exchanged on all qubits, so here it is changed on the others.) -/
def xzzx (d : ℕ) : Code (d * d) 1 :=
  .list ((places' d).map fun p => (face d p).swap (odd d)) (.swap (odd d) ⟨0, grid 1 (one 0), 0⟩) (.swap (odd d) ⟨0, 0, grid (one 0) 1⟩)

/-- The code with the checks `face`, and here number `i` has a simple formula.  There is a check for every `a` from 1 to `d - 1` and `b`
from 0 to `d`. -/
def square (d : ℕ) : Code (d * d) 1 where
  S i :=
    let a := i / (d + 1) + 1; let b := i % (d + 1)
    if (a + b) % 2 = 0 then ⟨0, grid (two b) (two a), 0⟩ else ⟨0, 0, grid (two a) (two b)⟩
  X _ := ⟨0, grid 1 (one 0), 0⟩
  Z _ := ⟨0, 0, grid (one 0) 1⟩
def corner (d : ℕ) (i : Fin (d * d - 1)) : ℕ × ℕ :=
  let a := i / (d + 1) + 1; let b := i % (d + 1); if (a + b) % 2 = 0 then (b, a) else (a, b)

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

theorem grid_dot (u v u' v' : ℕ → ZMod 2) : (grid u v : Fin (d * d) → ZMod 2) ⬝ᵥ grid u' v' = line d u u' * line d v v' := by
  simp only [dotProduct, grid, line, ← Fin.sum_univ_eq_sum_range (fun i => _ * _)]
  rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type, sum_mul_sum]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  have p : 0 < d := j.pos
  simp only [finProdFinEquiv_apply_val]
  rw [Nat.add_mul_div_left _ _ p, Nat.div_eq_of_lt j.isLt, Nat.zero_add, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt j.isLt]
  ring

/-! ### Rows -/

theorem parts (p : ℕ) {j : ℕ} (h : j < d) : ∑ b ∈ (range (d + 1)).filter (fun b => b % 2 = p % 2), two b j = 1 := by
  have : ∀ b ∈ (range (d + 1)).filter (fun b => b % 2 = p % 2), two b j = if b = j + (j + p) % 2 then 1 else 0 := by
    intro b m; simp only [mem_filter] at m; simp only [two]; congr 1; rw [eq_iff_iff]; omega
  rw [sum_congr rfl this, sum_ite_eq', if_pos (by simp only [mem_filter, mem_range]; omega)]

/-- If `f` meets no check in two rows, then it meets both rows in the same way. -/
theorem next {f : Fin (d * d) → ZMod 2} {p : ℕ} (o : p < 2) (h : ∀ a b, 0 < a → a < d → b ≤ d → (a + b) % 2 = p → grid (two a) (two b) ⬝ᵥ f = 0)
    {i : ℕ} (l : i + 1 < d) : grid (one (i + 1)) 1 ⬝ᵥ f = grid (one i) 1 ⬝ᵥ f := by
  have all : (grid (two (i + 1)) 1 : Fin (d * d) → ZMod 2) =
      ∑ b ∈ (range (d + 1)).filter (fun b => b % 2 = (i + 1 + p) % 2), grid (two (i + 1)) (two b) := by
    funext q
    have : q.val % d < d := Nat.mod_lt _ (by omega)
    rw [sum_apply]; simp only [grid, ← mul_sum]; rw [parts _ this]; rfl
  have zero : (grid (two (i + 1)) 1 : Fin (d * d) → ZMod 2) ⬝ᵥ f = 0 := by
    rw [all, sum_dotProduct]; refine sum_eq_zero fun b m => ?_
    simp only [mem_filter, mem_range] at m
    exact h _ _ (by omega) l (by omega) (by omega)
  rw [same_iff, ← add_dotProduct, ← zero]; congr 1; funext q
  simp only [grid, two_succ, Pi.add_apply, add_mul]

theorem row {f : Fin (d * d) → ZMod 2} {p : ℕ} (o : p < 2) (h : ∀ a b, 0 < a → a < d → b ≤ d → (a + b) % 2 = p → grid (two a) (two b) ⬝ᵥ f = 0)
    (w : (univ.filter fun q => f q ≠ 0).card < d) : grid (one 0) 1 ⬝ᵥ f = 0 := by
  by_contra k
  have all : ∀ i < d, grid (one i) 1 ⬝ᵥ f ≠ 0 := by
    intro i; induction i with
    | zero => exact fun _ => k
    | succ i ih => intro l; rw [next o h l]; exact ih (by omega)
  refine absurd w (not_lt.2 ?_)
  calc d = (range d).card := (card_range d).symm
    _ ≤ ((univ.filter fun q => f q ≠ 0).image fun q : Fin (d * d) => q.val / d).card := card_le_card fun i m => by
        obtain ⟨q, _, hq⟩ := exists_ne_zero_of_sum_ne_zero (all i (mem_range.1 m))
        simp only [mem_image, mem_filter, mem_univ, true_and]
        refine ⟨q, right_ne_zero_of_mul hq, ?_⟩
        by_contra c; exact hq (by simp [grid, one, c])
    _ ≤ _ := card_image_le

/-- Rows become columns. -/
def turn (d : ℕ) : Fin (d * d) ≃ Fin (d * d) := finProdFinEquiv.symm.trans ((Equiv.prodComm _ _).trans finProdFinEquiv)
theorem grid_turn (u v : ℕ → ZMod 2) (q : Fin (d * d)) : grid u v (turn d q) = grid v u q := by
  obtain ⟨⟨i, j⟩, rfl⟩ := finProdFinEquiv.surjective q
  have p : 0 < d := j.pos
  simp only [turn, Equiv.trans_apply, Equiv.symm_apply_apply, Equiv.prodComm_apply, Prod.swap, grid, finProdFinEquiv_apply_val]
  rw [Nat.add_mul_div_left _ _ p, Nat.add_mul_div_left _ _ p, Nat.div_eq_of_lt j.isLt, Nat.div_eq_of_lt i.isLt, Nat.add_mul_mod_self_left,
    Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt j.isLt, Nat.mod_eq_of_lt i.isLt, Nat.zero_add, Nat.zero_add, mul_comm]
theorem dot_turn (u v : ℕ → ZMod 2) (f : Fin (d * d) → ZMod 2) : grid u v ⬝ᵥ (f ∘ turn d) = grid v u ⬝ᵥ f := by
  simp only [dotProduct]; rw [← (turn d).sum_comp fun q => grid v u q * f q]
  exact sum_congr rfl fun q _ => by rw [grid_turn]; rfl
theorem column {f : Fin (d * d) → ZMod 2} {p : ℕ} (o : p < 2) (h : ∀ a b, 0 < a → a < d → b ≤ d → (a + b) % 2 = p → grid (two b) (two a) ⬝ᵥ f = 0)
    (w : (univ.filter fun q => f q ≠ 0).card < d) : grid 1 (one 0) ⬝ᵥ f = 0 := by
  rw [← dot_turn]
  refine row o (fun a b x y z t => by rw [dot_turn]; exact h a b x y z t) (lt_of_le_of_lt (le_of_eq ?_) w)
  exact card_bij (fun q _ => turn d q) (by simp) (fun _ _ _ _ e => (turn d).injective e) fun q m => ⟨(turn d).symm q, by simpa using m, by simp⟩

/-! ### All parameters -/

/-- Number `i` is the check for `a` and `b`. -/
theorem place (h : 0 < d) (i : Fin (d * d - 1)) : i.val / (d + 1) + 1 < d ∧ i.val % (d + 1) ≤ d := by
  have l := i.isLt
  have e : d * d - 1 = (d - 1) * (d + 1) := by obtain ⟨m, rfl⟩ : ∃ m, d = m + 1 := ⟨d - 1, by omega⟩; simp; ring_nf; omega
  exact ⟨by have := (Nat.div_lt_iff_lt_mul (by omega : 0 < d + 1)).2 (lt_of_lt_of_eq l e); omega, Nat.lt_succ_iff.1 (Nat.mod_lt _ (by omega))⟩
theorem number (h : 0 < d) {a b : ℕ} (x : 0 < a) (y : a < d) (z : b ≤ d) :
    ∃ i : Fin (d * d - 1), i.val / (d + 1) + 1 = a ∧ i.val % (d + 1) = b := by
  obtain ⟨a, rfl⟩ : ∃ m, a = m + 1 := ⟨a - 1, by omega⟩
  have e : d * d - 1 = (d - 1) * (d + 1) := by obtain ⟨m, rfl⟩ : ∃ m, d = m + 1 := ⟨d - 1, by omega⟩; simp; ring_nf; omega
  have l : b + (d + 1) * a < d * d - 1 := by
    rw [e]; calc b + (d + 1) * a < (d + 1) + (d + 1) * a := by omega
      _ = (a + 1) * (d + 1) := by ring
      _ ≤ _ := Nat.mul_le_mul_right _ (by omega)
  refine ⟨⟨_, l⟩, ?_, ?_⟩
  · simp only; rw [Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt (by omega), Nat.zero_add]
  · simp only; rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
theorem check_ext {i i' : Fin (d * d - 1)} : i' = i ↔ i'.val / (d + 1) = i.val / (d + 1) ∧ i'.val % (d + 1) = i.val % (d + 1) := by
  refine ⟨fun h => h ▸ ⟨rfl, rfl⟩, fun h => Fin.ext ?_⟩
  rw [← Nat.div_add_mod i'.val (d + 1), h.1, h.2, Nat.div_add_mod]

/-- An X check and a Z check have no qubit in common, or two. -/
theorem even {a b a' b' : ℕ} (x : 0 < a) (y : a < d) (x' : 0 < a') (y' : a' < d) (e : (a + b) % 2 = 0) (o : (a' + b') % 2 ≠ 0) :
    (grid (two a') (two b') : Fin (d * d) → ZMod 2) ⬝ᵥ grid (two b) (two a) = 0 := by
  rw [grid_dot, line_two_two x' y', line_comm, line_two_two x y]
  split <;> split <;> first | rfl | (exfalso; omega)

/-- rows (or columns) from `a` on -/
def from' (a : ℕ) : ℕ → ZMod 2 := fun i => if a ≤ i then 1 else 0
theorem string {a b a' b' p : ℕ} (x' : 0 < a') (y' : a' < d) (z : b ≤ d) (e : (a + b) % 2 = p) (e' : (a' + b') % 2 = p) :
    line d (two a') (from' a) * line d (two b') (one (min b (d - 1))) = if a' = a ∧ b' = b then 1 else 0 := by
  rw [line_two x' y', line_comm (two b'), line_one (by omega)]; simp only [from', two]
  by_cases h : a' = a
  · subst h
    have : ¬ a' ≤ a' - 1 := by omega
    simp only [le_refl, this, if_true, if_false, add_zero, one_mul, true_and]; congr 1; rw [eq_iff_iff]; omega
  · have : (a ≤ a') ↔ a ≤ a' - 1 := by omega
    simp only [this, h, false_and, if_false]; split <;> simp [twice_one]

theorem good_x (v : Fin (d * d) → ZMod 2) : (⟨0, v, 0⟩ : Pauli (d * d)).good := by
  have : v + v = 0 := funext fun _ => CharTwo.add_self_eq_zero _
  simp [Pauli.good, Pauli.mul, this, Pauli.one, twice]
theorem good_z (v : Fin (d * d) → ZMod 2) : (⟨0, 0, v⟩ : Pauli (d * d)).good := by
  have : v + v = 0 := funext fun _ => CharTwo.add_self_eq_zero _
  simp [Pauli.good, Pauli.mul, this, Pauli.one, twice]

theorem square_parts (d : ℕ) (h : 0 < d) : (square d).Parts d where
  size := Nat.mul_pos h h
  none := rfl
  good := ⟨fun i => by dsimp only [square]; split; exacts [good_x _, good_z _], fun _ => good_x _, fun _ => good_z _⟩
  checks i i' := by
    have p := place h i; have p' := place h i'
    dsimp only [square]; split <;> split <;> rename_i a b <;> simp only [Pauli.comm, dotProduct_zero, zero_dotProduct, decide_eq_true_eq]
    · rw [even (Nat.succ_pos _) p.1 (Nat.succ_pos _) p'.1 a b]
    · rw [even (Nat.succ_pos _) p'.1 (Nat.succ_pos _) p.1 b a]
  logical i j := by
    have p := place h i
    dsimp only [square]; split <;> simp only [Pauli.comm, dotProduct_zero, zero_dotProduct, decide_eq_true_eq, true_and, and_true]
    · rw [grid_dot, line_comm 1, line_two_one (Nat.succ_pos _) p.1, mul_zero]
    · rw [grid_dot, line_two_one (Nat.succ_pos _) p.1, zero_mul]
  pairs j j' := by
    have : j = j' := Subsingleton.elim _ _
    subst this
    simp only [square, Pauli.comm, dotProduct_zero, zero_dotProduct, decide_true, true_and, ne_eq, not_true, iff_false, decide_eq_true_eq]
    rw [grid_dot, line_one h, line_comm, line_one h]; decide
  free i := by
    have p := place h i
    by_cases t : (i.val / (d + 1) + 1 + i.val % (d + 1)) % 2 = 0
    · refine ⟨⟨0, 0, grid (one (min (i.val % (d + 1)) (d - 1))) (from' (i.val / (d + 1) + 1))⟩, fun i' => ?_⟩
      have p' := place h i'
      dsimp only [square]; split <;> rename_i t' <;> simp only [Pauli.comm, dotProduct_zero, decide_eq_true_eq]
      · rw [grid_dot, mul_comm, line_comm, line_comm (one _), string (Nat.succ_pos _) p'.1 p.2 t t', ne_eq, check_ext]
        split <;> rename_i q <;> simp <;> omega
      · simp only [true_iff, ne_eq]; rintro rfl; exact t' t
    · refine ⟨⟨0, grid (from' (i.val / (d + 1) + 1)) (one (min (i.val % (d + 1)) (d - 1))), 0⟩, fun i' => ?_⟩
      have p' := place h i'
      dsimp only [square]; split <;> rename_i t' <;> simp only [Pauli.comm, dotProduct_zero, zero_dotProduct, decide_eq_true_eq]
      · simp only [true_iff, ne_eq]; rintro rfl; exact t t'
      · rw [grid_dot, string (Nat.succ_pos _) p'.1 p.2 (Nat.mod_two_ne_zero.1 t) (Nat.mod_two_ne_zero.1 t'), ne_eq, check_ext]
        split <;> rename_i q <;> simp <;> omega
  distance e w s j := by
    have wx : (univ.filter fun q => e.x q ≠ 0).card < d := lt_of_le_of_lt (card_le_card fun q m => by simp at m ⊢; exact .inl m) w
    have wz : (univ.filter fun q => e.z q ≠ 0).card < d := lt_of_le_of_lt (card_le_card fun q m => by simp at m ⊢; exact .inr m) w
    simp only [square, Pauli.comm, zero_dotProduct, dotProduct_zero, decide_eq_true_eq]
    constructor
    · rw [dotProduct_comm, column (p := 0) (by omega) _ wz]
      intro a b x y z t
      obtain ⟨i, rfl, rfl⟩ := number h x y z
      have := s i; simp only [square, t, if_true, Pauli.comm, zero_dotProduct, decide_eq_true_eq] at this
      rw [dotProduct_comm]; exact this.symm
    · rw [row (p := 1) (by omega) _ wx]
      intro a b x y z t
      obtain ⟨i, rfl, rfl⟩ := number h x y z
      have := s i; simp only [square, t, one_ne_zero, if_false, Pauli.comm, dotProduct_zero, decide_eq_true_eq] at this
      exact this

theorem corner_right (i : Fin (d * d - 1)) : (square d).S i = face d (corner d i) := by
  simp only [square, corner, face]; split <;> rename_i h
  · rw [if_pos (by rw [Nat.add_comm]; exact h)]
  · rfl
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
/-- The places of all checks. -/
def Place (d : ℕ) (p : ℕ × ℕ) : Prop :=
  p.1 ≤ d ∧ p.2 ≤ d ∧ ((p.1 + p.2) % 2 = 0 ∧ 0 < p.2 ∧ p.2 < d ∨ (p.1 + p.2) % 2 = 1 ∧ 0 < p.1 ∧ p.1 < d)
theorem corner_place (h : 0 < d) (p : ℕ × ℕ) : Place d p ↔ ∃ i, corner d i = p := by
  obtain ⟨r, c⟩ := p
  constructor
  · rintro ⟨x, y, ⟨z, u, v⟩ | ⟨z, u, v⟩⟩ <;> simp only at x y z u v
    · obtain ⟨i, hi, hi'⟩ := number h u v x
      exact ⟨i, by simp only [corner, hi, hi']; rw [if_pos (by omega)]⟩
    · obtain ⟨i, hi, hi'⟩ := number h u v y
      exact ⟨i, by simp only [corner, hi, hi']; rw [if_neg (by omega)]⟩
  · rintro ⟨i, q⟩
    have p := place h i
    simp only [corner] at q
    generalize i.val / (d + 1) = a at p q; generalize i.val % (d + 1) = b at p q
    split at q <;> obtain ⟨rfl, rfl⟩ := Prod.mk.inj q <;> simp only [Place] <;> omega

theorem swap_x (v : Fin (d * d) → ZMod 2) : (⟨0, v, 0⟩ : Pauli (d * d)).swap (fun _ => true) = ⟨0, 0, v⟩ := by
  simp [Pauli.swap, twice]; rfl
theorem swap_z (v : Fin (d * d) → ZMod 2) : (⟨0, 0, v⟩ : Pauli (d * d)).swap (fun _ => true) = ⟨0, v, 0⟩ := by
  simp [Pauli.swap, twice]; rfl
theorem face_swap (p : ℕ × ℕ) : (face d p).swap (fun _ => true) = tile d p := by
  simp only [face, tile]; split <;> rename_i h
  · rw [swap_x, if_neg (by omega)]
  · rw [swap_z, if_pos (by omega)]

theorem parts' (d : ℕ) (h : 0 < d) : (code d).Parts d := by
  refine ((square_parts d h).swap fun _ => true).dual.listed (fun _ => swap_z _) (fun _ => swap_x _) (places d) (tile d) (corner d) ?_ (fun p => ?_)
    fun i => by rw [← face_swap, ← corner_right]; rfl
  · refine List.Nodup.append ((one_corners ..).filter _) ((one_corners ..).filter _) fun p x y => ?_
    simp only [List.mem_filter, decide_eq_true_eq] at x y; omega
  · rw [← corner_place h]; simp only [places, List.mem_append, List.mem_filter, mem_corners, decide_eq_true_eq, Place]; omega

theorem xzzx_parts (d : ℕ) (h : 0 < d) : (xzzx d).Parts d := by
  refine ((square_parts d h).swap (odd d)).listed (fun _ => rfl) (fun _ => rfl) (places' d) _ (corner d) ?_ (fun p => ?_) fun i => by
    rw [← corner_right]; rfl
  · refine List.Nodup.append (List.Nodup.append (List.Nodup.append (List.Nodup.append (one_corners ..) ((one_corners ..).filter _) ?_)
      ((one_corners ..).filter _) ?_) ((one_corners ..).filter _) ?_) ((one_corners ..).filter _) ?_ <;> intro p x y <;>
      simp only [List.mem_append, List.mem_filter, mem_corners, decide_eq_true_eq] at x y <;> omega
  · rw [← corner_place h]; simp only [places', List.mem_append, List.mem_filter, mem_corners, decide_eq_true_eq, Place]; omega

/-! ### Weights -/

/-- X̄ of `square` is one column. -/
theorem column_weight (d : ℕ) : (⟨0, grid 1 (one 0), 0⟩ : Pauli (d * d)).weight ≤ d := by
  refine (Pauli.weight_le ((List.range d).map (d * ·)) fun q k => ?_).trans (by simp)
  have q' := q.isLt
  have m : q.val % d = 0 := by
    by_contra c; exact k.elim (fun k => k (by simp [grid, one, c])) fun k => k rfl
  exact List.mem_map.2 ⟨q / d, List.mem_range.2 (Nat.div_lt_of_lt_mul q'), by have := Nat.div_add_mod q.val d; omega⟩

/-- X̄ is one row. -/
theorem row_weight (d : ℕ) : (⟨0, grid (one 0) 1, 0⟩ : Pauli (d * d)).weight ≤ d := by
  refine (Pauli.weight_le (List.range d) fun q k => ?_).trans (by simp)
  have m : q.val / d = 0 := by
    by_contra c; exact k.elim (fun k => k (by simp [grid, one, c])) fun k => k rfl
  have pos : 0 < d := Nat.pos_of_ne_zero fun z => by have := q.isLt; simp [z] at this
  exact List.mem_range.2 ((Nat.div_eq_zero_iff_lt pos).1 m)

theorem valid (d : ℕ) (h : 0 < d) : (code d).Is d := (parts' d h).is 0 (row_weight d)
theorem xzzx_valid (d : ℕ) (h : 0 < d) : (xzzx d).Is d :=
  (xzzx_parts d h).is 0 (by simp only [xzzx, Code.list, Pauli.swap_weight]; exact column_weight d)

/-- A check is on two rows and two columns. -/
theorem face_weight (p : ℕ × ℕ) : (face d p).weight ≤ 4 := by
  obtain ⟨a, b⟩ := p
  have on : ∀ q : Fin (d * d), (grid (two a) (two b) q ≠ 0) → q.val ∈ [d * a + b, d * a + (b - 1), d * (a - 1) + b, d * (a - 1) + (b - 1)] := by
    intro q k
    have e := Nat.div_add_mod q.val d
    have r : q.val / d = a ∨ q.val / d + 1 = a := by by_contra c; exact k (by simp [grid, two, c])
    have s : q.val % d = b ∨ q.val % d + 1 = b := by by_contra c; exact k (by simp [grid, two, c])
    generalize q.val / d = u at e r; generalize q.val % d = v at e s
    rw [← e]; rcases r with rfl | rfl <;> rcases s with rfl | rfl <;> simp
  refine Pauli.weight_le [d * a + b, d * a + (b - 1), d * (a - 1) + b, d * (a - 1) + (b - 1)] fun q k => on q ?_
  simp only [face] at k; split at k <;> simpa using k
theorem tile_weight (p : ℕ × ℕ) : (tile d p).weight ≤ 4 := by rw [← face_swap, Pauli.swap_weight]; exact face_weight p
theorem getD_all {α : Type} {n : ℕ} {p : Pauli n → Prop} {l : List α} {f : α → Pauli n} (h : ∀ a, p (f a)) (o : p .one) (i : ℕ) : p ((l.map f).getD i .one) := by
  by_cases k : i < (l.map f).length
  · rw [List.getD_eq_getElem _ _ k, List.getElem_map]; exact h _
  · rwa [List.getD_eq_default _ _ (Nat.le_of_not_lt k)]
theorem weight_one {n : ℕ} : (Pauli.one : Pauli n).weight = 0 := by simp [Pauli.weight, Pauli.one]
theorem weight (d : ℕ) : (code d).Weight 4 :=
  Code.every_all rfl fun i => getD_all (p := fun s => s.weight ≤ 4) tile_weight (weight_one.trans_le (by omega)) i
theorem xzzx_weight (d : ℕ) : (xzzx d).Weight 4 :=
  Code.every_all rfl fun i => getD_all (p := fun s => s.weight ≤ 4) (fun p => (Pauli.swap_weight (odd d) (face d p)).trans_le (face_weight p)) (weight_one.trans_le (by omega)) i
theorem css (d : ℕ) : (code d).CSS :=
  Code.every_all rfl fun i => getD_all (p := fun s => s.z = 0 ∨ s.x = 0) (fun p => by simp only [tile]; split; exacts [.inl rfl, .inr rfl]) (.inl rfl) i

end Surface
end LogicalQ
