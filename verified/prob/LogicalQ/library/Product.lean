import LogicalQ.Code
import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.LinearAlgebra.Basis.VectorSpace
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Field.ZMod
import Mathlib.Data.ZMod.Basic
import Mathlib.Data.List.GetD
/-!
# The distance of hypergraph product codes, for all matrices

Written by an AI agent.  Nobody has to read the proofs below: Lean has checked them.  What has to be read is `Code.lean`.

Let `h₁` and `h₂` be the check matrices of two classical codes.  The qubits of their product are the pairs (bit of 1, bit of 2) and the pairs
(check of 1, check of 2), and its checks are `[h₁ ⊗ 1 | 1 ⊗ h₂ᵀ]` for X and `[1 ⊗ h₂ | h₁ᵀ ⊗ 1]` for Z (Tillich and Zémor, arXiv:0903.0566).
If all errors on fewer than `d` bits are noticed by `h₁`, by `h₂`, by `h₁ᵀ` and by `h₂ᵀ`, then the product has at least the distance `d`.

The proof for Z errors: an error is a pair of matrices `u`, `v`, and no check sees it if `h₁ u = v h₂`.  Fewer than `d` rows of `u` are not 0, so
`h₁` has an inverse `L` there.  Put `w = L v`.  Then `u = w h₂`, and `v - h₁ w` has fewer than `d` columns that are not 0, and is not seen
by `h₂ᵀ`.  So it is 0, and the error is the product `w` of checks.
-/
namespace LogicalQ
open Finset Matrix
set_option linter.unusedSectionVars false

section
variable {R C R₁ C₁ R₂ C₂ : Type} [Fintype R] [Fintype C] [Fintype R₁] [Fintype C₁] [Fintype R₂] [Fintype C₂]
variable [DecidableEq R] [DecidableEq C] [DecidableEq R₁] [DecidableEq C₁] [DecidableEq R₂] [DecidableEq C₂] {d : ℕ}

/-- On how many places is `v` not 0? -/
def size (v : C → ZMod 2) : ℕ := (univ.filter fun c => v c ≠ 0).card

/-- The checks `h` notice every error on fewer than `d` bits: the classical code has at least the distance `d`, or no word but 0. -/
def Detects (h : Matrix R C (ZMod 2)) (d : ℕ) : Prop := ∀ v, h *ᵥ v = 0 → size v < d → v = 0

/-- On fewer than `d` bits, `h` can be inverted. -/
theorem Detects.inverse {h : Matrix R C (ZMod 2)} (a : Detects h d) (I : Finset C) (i : I.card < d) :
    ∃ L : Matrix C R (ZMod 2), ∀ v : C → ZMod 2, (∀ c, c ∉ I → v c = 0) → L *ᵥ (h *ᵥ v) = v := by
  let W : Submodule (ZMod 2) (C → ZMod 2) :=
    { carrier := {v | ∀ c, c ∉ I → v c = 0}
      add_mem' := fun x y c m => by simp [x c m, y c m]
      zero_mem' := fun _ _ => rfl
      smul_mem' := fun t _ x c m => by simp [x c m] }
  have inj : LinearMap.ker (h.mulVecLin ∘ₗ W.subtype) = ⊥ := by
    refine LinearMap.ker_eq_bot'.2 fun ⟨v, m⟩ z => Subtype.ext (a v (by simpa using z) (lt_of_le_of_lt (card_le_card fun c n => ?_) i))
    by_contra k; exact (mem_filter.1 n).2 (m c k)
  obtain ⟨g, hg⟩ := LinearMap.exists_leftInverse_of_injective (K := ZMod 2) (h.mulVecLin ∘ₗ W.subtype) inj
  refine ⟨LinearMap.toMatrix' (W.subtype ∘ₗ g), fun v m => ?_⟩
  have := congrArg (fun f => (f ⟨v, m⟩ : W)) hg
  simp only [LinearMap.comp_apply, LinearMap.id_apply, mulVecLin_apply, Submodule.subtype_apply] at this
  rw [LinearMap.toMatrix'_mulVec, LinearMap.comp_apply, this]; rfl

/-- **An error that no check sees, on fewer than `d` qubits, is a product of checks.** -/
theorem product {h₁ : Matrix R₁ C₁ (ZMod 2)} {h₂ : Matrix R₂ C₂ (ZMod 2)} (a : Detects h₁ d) (b : Detects h₂ᵀ d)
    {u : Matrix C₁ C₂ (ZMod 2)} {v : Matrix R₁ R₂ (ZMod 2)} (e : h₁ * u = v * h₂)
    (su : (univ.filter fun p : C₁ × C₂ => u p.1 p.2 ≠ 0).card < d) (sv : (univ.filter fun p : R₁ × R₂ => v p.1 p.2 ≠ 0).card < d) :
    ∃ w : Matrix C₁ R₂ (ZMod 2), u = w * h₂ ∧ v = h₁ * w := by
  obtain ⟨L, hL⟩ := a.inverse ((univ.filter fun p : C₁ × C₂ => u p.1 p.2 ≠ 0).image Prod.fst) (card_image_le.trans_lt su)
  have left : L * (h₁ * u) = u := by
    ext i j
    have := congrFun (hL (fun c => u c j) fun c m => by
      by_contra n; exact m (mem_image.2 ⟨(c, j), by simpa using n, rfl⟩)) i
    simpa only [mul_apply, mulVec, dotProduct] using this
  refine ⟨L * v, by rw [Matrix.mul_assoc, ← e, left], ?_⟩
  have zero : (v - h₁ * (L * v)) * h₂ = 0 := by
    rw [Matrix.sub_mul, Matrix.mul_assoc, Matrix.mul_assoc, ← e, left, sub_self]
  rw [← sub_eq_zero]; ext r c
  refine congrFun (b (fun c => (v - h₁ * (L * v)) r c) ?_ ?_) c
  · ext j
    have := congrFun (congrFun zero r) j
    simpa only [mul_apply, mulVec, dotProduct, transpose_apply, mul_comm (h₂ _ _)] using this
  · refine lt_of_le_of_lt (card_le_card (t := (univ.filter fun p : R₁ × R₂ => v p.1 p.2 ≠ 0).image Prod.snd) fun c m => ?_)
      (card_image_le.trans_lt sv)
    by_contra n
    have none : ∀ r, v r c = 0 := fun r => by by_contra k; exact n (mem_image.2 ⟨(r, c), by simpa using k, rfl⟩)
    refine (mem_filter.1 m).2 ?_
    simp [sub_apply, mul_apply, none]

/-! ## The code -/

/-- The qubits: pairs of bits, and pairs of checks. -/
abbrev Places (R₁ C₁ R₂ C₂ : Type) := (C₁ × C₂) ⊕ (R₁ × R₂)

/-- The qubits of the X check for a check of code 1 and a bit of code 2: a row of `[h₁ ⊗ 1 | 1 ⊗ h₂ᵀ]`. -/
def checkX (h₁ : Matrix R₁ C₁ (ZMod 2)) (h₂ : Matrix R₂ C₂ (ZMod 2)) (r : R₁) (c : C₂) : Places R₁ C₁ R₂ C₂ → ZMod 2
  | .inl (i, j) => if j = c then h₁ r i else 0
  | .inr (r', s) => if r' = r then h₂ s c else 0
/-- The qubits of the Z check for a bit of code 1 and a check of code 2: a row of `[1 ⊗ h₂ | h₁ᵀ ⊗ 1]`. -/
def checkZ (h₁ : Matrix R₁ C₁ (ZMod 2)) (h₂ : Matrix R₂ C₂ (ZMod 2)) (i : C₁) (s : R₂) : Places R₁ C₁ R₂ C₂ → ZMod 2
  | .inl (i', j) => if i' = i then h₂ s j else 0
  | .inr (r, s') => if s' = s then h₁ r i else 0

variable {h₁ : Matrix R₁ C₁ (ZMod 2)} {h₂ : Matrix R₂ C₂ (ZMod 2)}

theorem checkX_dot (f : Places R₁ C₁ R₂ C₂ → ZMod 2) (r : R₁) (c : C₂) :
    checkX h₁ h₂ r c ⬝ᵥ f = (h₁ * of fun i j => f (.inl (i, j))) r c + ((of fun r s => f (.inr (r, s))) * h₂) r c := by
  simp only [dotProduct, Fintype.sum_sum_type, Fintype.sum_prod_type, checkX, mul_apply, of_apply, ite_mul, zero_mul]
  congr 1
  · exact sum_congr rfl fun i _ => by rw [sum_ite_eq' univ c]; simp
  · rw [sum_comm]; exact sum_congr rfl fun s _ => by rw [sum_ite_eq' univ r]; simp [mul_comm]

/-- The heart: an operator that commutes with all Z checks meets a small error that no X check sees on an even number of qubits. -/
theorem product_even (a : Detects h₁ d) (b : Detects h₂ᵀ d) {f g : Places R₁ C₁ R₂ C₂ → ZMod 2} (w : size f < d)
    (x : ∀ r c, checkX h₁ h₂ r c ⬝ᵥ f = 0) (z : ∀ i s, checkZ h₁ h₂ i s ⬝ᵥ g = 0) : g ⬝ᵥ f = 0 := by
  have small : ∀ {T : Type} [Fintype T] [DecidableEq T] (k : T → Places R₁ C₁ R₂ C₂), Function.Injective k →
      (univ.filter fun p => f (k p) ≠ 0).card < d := fun k inj => by
    refine lt_of_le_of_lt ?_ w
    rw [← card_image_of_injective _ inj]
    refine card_le_card fun q m => ?_
    obtain ⟨p, n, rfl⟩ := mem_image.1 m; simpa using n
  obtain ⟨m, hu, hv⟩ := product (u := of fun i j => f (.inl (i, j))) (v := of fun r s => f (.inr (r, s))) a b
    (by ext r c; have := x r c; rw [checkX_dot] at this; exact CharTwo.add_eq_zero.1 this)
    (small (fun p => .inl p) Sum.inl_injective) (small (fun p => .inr p) Sum.inr_injective)
  have u' : ∀ i j, f (.inl (i, j)) = ∑ s, m i s * h₂ s j := fun i j => by simpa [mul_apply] using congrFun (congrFun hu i) j
  have v' : ∀ r s, f (.inr (r, s)) = ∑ i, h₁ r i * m i s := fun r s => by simpa [mul_apply] using congrFun (congrFun hv r) s
  have all : g ⬝ᵥ f = ∑ i, ∑ s, m i s * (checkZ h₁ h₂ i s ⬝ᵥ g) := by
    simp only [dotProduct, Fintype.sum_sum_type, Fintype.sum_prod_type, checkZ, u', v', ite_mul, zero_mul, mul_add, sum_add_distrib]
    congr 1
    · refine sum_congr rfl fun i _ => ?_
      simp only [mul_sum]; rw [sum_comm]
      refine sum_congr rfl fun s _ => ?_
      rw [sum_comm]; simp only [mul_ite, mul_zero, sum_ite_eq', mem_univ, if_true]
      exact sum_congr rfl fun j _ => by ring
    · simp only [mul_sum]
      calc _ = ∑ s, ∑ r, ∑ i, g (.inr (r, s)) * (h₁ r i * m i s) := sum_comm
        _ = ∑ s, ∑ i, ∑ r, g (.inr (r, s)) * (h₁ r i * m i s) := sum_congr rfl fun s _ => sum_comm
        _ = ∑ i, ∑ s, ∑ r, g (.inr (r, s)) * (h₁ r i * m i s) := sum_comm
        _ = _ := sum_congr rfl fun i _ => sum_congr rfl fun s _ => sum_congr rfl fun r _ => by
          simp only [mul_ite, mul_zero, sum_ite_eq', mem_univ, if_true]; ring
  rw [all]; exact sum_eq_zero fun i _ => sum_eq_zero fun s _ => by rw [z, mul_zero]

/-- The two classical codes in the other order. -/
def crossed : Places R₂ C₂ R₁ C₁ ≃ Places R₁ C₁ R₂ C₂ := (Equiv.prodComm _ _).sumCongr (Equiv.prodComm _ _)
theorem crossed_dot (f g : Places R₁ C₁ R₂ C₂ → ZMod 2) : (f ∘ crossed) ⬝ᵥ (g ∘ crossed) = f ⬝ᵥ g :=
  (crossed (R₁ := R₁)).sum_comp fun q => f q * g q
theorem crossed_x (i : C₁) (s : R₂) : checkX h₂ h₁ s i = checkZ h₁ h₂ i s ∘ crossed := by
  funext q; rcases q with ⟨j, i'⟩ | ⟨s', r⟩ <;> rfl
theorem crossed_z (r : R₁) (c : C₂) : checkZ h₂ h₁ c r = checkX h₁ h₂ r c ∘ crossed := by
  funext q; rcases q with ⟨j, i'⟩ | ⟨s', r'⟩ <;> rfl
theorem crossed_size (f : Places R₁ C₁ R₂ C₂ → ZMod 2) : size (f ∘ crossed) = size f :=
  card_bij (fun q _ => crossed q) (by simp) (fun _ _ _ _ e => crossed.injective e) fun q m => ⟨crossed.symm q, by simpa using m, by simp⟩

/-- **The distance of a hypergraph product code is at least that of its classical codes**, for all matrices `h₁` and `h₂`.  `C` is any code
on these qubits whose checks see everything that the checks of the product see: some of these are products of others, and may be left out. -/
theorem product_distance {n k : ℕ} {C : Code n k} (at' : Fin n ≃ Places R₁ C₁ R₂ C₂)
    (x : ∀ e : Pauli n, (∀ i, (C.S i).comm e) → ∀ r c, (⟨0, checkX h₁ h₂ r c ∘ at', 0⟩ : Pauli n).comm e)
    (z : ∀ e : Pauli n, (∀ i, (C.S i).comm e) → ∀ i s, (⟨0, 0, checkZ h₁ h₂ i s ∘ at'⟩ : Pauli n).comm e)
    (a : Detects h₁ d) (b : Detects h₂ d) (a' : Detects h₁ᵀ d) (b' : Detects h₂ᵀ d)
    {e p : Pauli n} (w : e.weight < d) (s : ∀ i, (C.S i).comm e) (t : ∀ i, (C.S i).comm p) : p.comm e := by
  have move : ∀ f g : Fin n → ZMod 2, f ⬝ᵥ g = (f ∘ at'.symm) ⬝ᵥ (g ∘ at'.symm) := fun f g => (at'.symm.sum_comp fun q => f q * g q).symm
  have back : ∀ f : Places R₁ C₁ R₂ C₂ → ZMod 2, (f ∘ at') ∘ at'.symm = f := fun f => by funext q; simp
  have less : ∀ f : Fin n → ZMod 2, (∀ q, f q ≠ 0 → e.x q ≠ 0 ∨ e.z q ≠ 0) → size (f ∘ at'.symm) < d := fun f h => by
    refine lt_of_le_of_lt ?_ w
    rw [size, ← card_image_of_injective _ at'.symm.injective]
    refine card_le_card fun q m => ?_
    obtain ⟨q', m', rfl⟩ := mem_image.1 m; simpa using h _ (by simpa using m')
  have xs : ∀ q : Pauli n, (∀ i, (C.S i).comm q) → ∀ r c, checkX h₁ h₂ r c ⬝ᵥ (q.z ∘ at'.symm) = 0 := fun q h r c => by
    have := x q h r c
    simp only [Pauli.comm, zero_dotProduct, decide_eq_true_eq] at this
    rw [move, back] at this; exact (dotProduct_comm _ _).trans this.symm
  have zs : ∀ q : Pauli n, (∀ i, (C.S i).comm q) → ∀ i s, checkZ h₁ h₂ i s ⬝ᵥ (q.x ∘ at'.symm) = 0 := fun q h i s => by
    have := z q h i s
    simp only [Pauli.comm, dotProduct_zero, decide_eq_true_eq] at this
    rw [move, back] at this; exact this
  have one : p.x ⬝ᵥ e.z = 0 := by
    rw [move]; exact product_even a b' (less _ fun _ h => .inr h) (xs e s) (zs p t)
  have two : p.z ⬝ᵥ e.x = 0 := by
    rw [move, ← crossed_dot]
    refine product_even (h₁ := h₂) (h₂ := h₁) b a' (by rw [crossed_size]; exact less _ fun _ h => .inl h) (fun s' i => ?_) fun c r => ?_
    · rw [crossed_x, crossed_dot]; exact zs e s i s'
    · rw [crossed_z, crossed_dot]; exact xs p t r c
  simp only [Pauli.comm, decide_eq_true_eq]; rw [two, dotProduct_comm, one]

/-! ## All parameters

`Solved` is what Gauss elimination says about a matrix.  Every matrix has it, so the theorem below is for all hypergraph product codes. -/

/-- The words that `h` does not see, those that `hᵀ` does not see, and what comes next to an inverse. -/
structure Solved (h : Matrix R C (ZMod 2)) (K K' : Type) [DecidableEq K] [DecidableEq K'] where
  /-- the words of the code: one column for each -/
  G : Matrix C K (ZMod 2)
  /-- the products of checks that are 0: one column for each -/
  G' : Matrix R K' (ZMod 2)
  /-- word `a` is 1 at the bit `P a`, and there all others are 0 -/
  P : K → C
  P' : K' → R
  /-- the same for the logical operators, perhaps with other bits -/
  L : K → C
  L' : K' → R
  H : Matrix C R (ZMod 2)
  H' : Matrix R C (ZMod 2)
  word : h * G = 0
  word' : hᵀ * G' = 0
  at_P : ∀ a b, G (P a) b = if a = b then 1 else 0
  at_P' : ∀ a b, G' (P' a) b = if a = b then 1 else 0
  at_L : ∀ a b, G (L a) b = if a = b then 1 else 0
  at_L' : ∀ a b, G' (L' a) b = if a = b then 1 else 0
  inverse : ∀ s r, (∀ q, P' q ≠ s) → (h * H) s r = if s = r then 1 else 0
  inverse' : ∀ s r, (∀ q, P q ≠ s) → (hᵀ * H') s r = if s = r then 1 else 0

/-- An operator on the first kind of qubits: `u` on the bits of code 1, `v` on those of code 2. -/
def onBits (u : C₁ → ZMod 2) (v : C₂ → ZMod 2) : Places R₁ C₁ R₂ C₂ → ZMod 2
  | .inl (i, j) => u i * v j
  | .inr _ => 0
/-- An operator on the second kind of qubits. -/
def onChecks (u : R₁ → ZMod 2) (v : R₂ → ZMod 2) : Places R₁ C₁ R₂ C₂ → ZMod 2
  | .inl _ => 0
  | .inr (r, s) => u r * v s
/-- One place. -/
def unit {T : Type} [DecidableEq T] (a : T) : T → ZMod 2 := fun b => if b = a then 1 else 0

theorem x_bits (u : C₁ → ZMod 2) (v : C₂ → ZMod 2) (r : R₁) (c : C₂) :
    checkX h₁ h₂ r c ⬝ᵥ (onBits u v : Places R₁ C₁ R₂ C₂ → ZMod 2) = (h₁ *ᵥ u) r * v c := by
  rw [checkX_dot]; simp [mul_apply, onBits, mulVec, dotProduct, sum_mul, mul_assoc]
theorem x_checks (u : R₁ → ZMod 2) (v : R₂ → ZMod 2) (r : R₁) (c : C₂) :
    checkX h₁ h₂ r c ⬝ᵥ (onChecks u v : Places R₁ C₁ R₂ C₂ → ZMod 2) = u r * (h₂ᵀ *ᵥ v) c := by
  rw [checkX_dot]; simp [mul_apply, onChecks, mulVec, dotProduct, mul_sum, mul_assoc, mul_comm (v _)]
theorem z_bits (u : C₁ → ZMod 2) (v : C₂ → ZMod 2) (i : C₁) (s : R₂) :
    checkZ h₁ h₂ i s ⬝ᵥ (onBits u v : Places R₁ C₁ R₂ C₂ → ZMod 2) = u i * (h₂ *ᵥ v) s := by
  rw [← crossed_dot, ← crossed_x, show (onBits u v : Places R₁ C₁ R₂ C₂ → ZMod 2) ∘ crossed = onBits v u by
    funext q; rcases q with ⟨j, i⟩ | ⟨s, r⟩ <;> simp [crossed, onBits, mul_comm], x_bits, mul_comm]
theorem z_checks (u : R₁ → ZMod 2) (v : R₂ → ZMod 2) (i : C₁) (s : R₂) :
    checkZ h₁ h₂ i s ⬝ᵥ (onChecks u v : Places R₁ C₁ R₂ C₂ → ZMod 2) = (h₁ᵀ *ᵥ u) i * v s := by
  rw [← crossed_dot, ← crossed_x, show (onChecks u v : Places R₁ C₁ R₂ C₂ → ZMod 2) ∘ crossed = onChecks v u by
    funext q; rcases q with ⟨j, i⟩ | ⟨s, r⟩ <;> simp [crossed, onChecks, mul_comm], x_checks, mul_comm]
theorem checkZ_eq (i : C₁) (s : R₂) : checkZ h₁ h₂ i s = onBits (unit i) (h₂ s) + onChecks (fun r => h₁ r i) (unit s) := by
  funext q; rcases q with ⟨i', j⟩ | ⟨r, s'⟩ <;> simp [checkZ, onBits, onChecks, unit, ite_mul, mul_ite]

/-- X checks and Z checks commute. -/
theorem check_check (r : R₁) (c : C₂) (i : C₁) (s : R₂) : checkX h₁ h₂ r c ⬝ᵥ checkZ h₁ h₂ i s = 0 := by
  rw [checkZ_eq, dotProduct_add, x_bits, x_checks]
  have a : (h₁ *ᵥ unit i) r = h₁ r i := by simp [mulVec, dotProduct, unit]
  have b : (h₂ᵀ *ᵥ unit s) c = h₂ s c := by simp [mulVec, dotProduct, unit]
  rw [a, b]; exact CharTwo.add_self_eq_zero _

section
variable {K₁ K₁' K₂ K₂' : Type} [Fintype K₁] [Fintype K₁'] [Fintype K₂] [Fintype K₂'] [DecidableEq K₁] [DecidableEq K₁'] [DecidableEq K₂] [DecidableEq K₂']

/-- For words of the two codes, a sum of X checks that is 0. -/
theorem balance {G' : Matrix R₁ K₁' (ZMod 2)} {G : Matrix C₂ K₂ (ZMod 2)} (w' : h₁ᵀ * G' = 0) (w : h₂ * G = 0) (f : Places R₁ C₁ R₂ C₂ → ZMod 2) (a : K₁')
    (b : K₂) : ∑ c, (∑ r, G' r a * (checkX h₁ h₂ r c ⬝ᵥ f)) * G c b = 0 := by
  have all : G'ᵀ * (h₁ * of (fun i j => f (.inl (i, j))) + of (fun r s => f (.inr (r, s))) * h₂) * G = 0 := by
    have w'' : G'ᵀ * h₁ = 0 := by rw [← transpose_transpose h₁, ← transpose_mul, w', transpose_zero]
    rw [Matrix.mul_add, ← Matrix.mul_assoc, w'', Matrix.zero_mul, zero_add, Matrix.mul_assoc, Matrix.mul_assoc, w, Matrix.mul_zero, Matrix.mul_zero]
  have := congrFun (congrFun all a) b
  simp only [mul_apply (M := G'ᵀ * _), mul_apply (M := G'ᵀ), transpose_apply] at this
  simp only [checkX_dot]; exact this
theorem balance_at {G' : Matrix R₁ K₁' (ZMod 2)} {G : Matrix C₂ K₂ (ZMod 2)} (w' : h₁ᵀ * G' = 0) (w : h₂ * G = 0) (a : K₁') (b : K₂)
    (q : Places R₁ C₁ R₂ C₂) : ∑ r, ∑ c, G' r a * G c b * checkX h₁ h₂ r c q = 0 := by
  have := balance w' w (Pi.single q 1) a b
  simp only [dotProduct_single_one, sum_mul] at this
  rw [sum_comm] at this; rw [← this]
  exact sum_congr rfl fun r _ => sum_congr rfl fun c _ => by ring

/-- If the checks that are kept see nothing, then the others see nothing: they are products of these. -/
theorem dropped {G' : Matrix R₁ K₁' (ZMod 2)} {P' : K₁' → R₁} {G : Matrix C₂ K₂ (ZMod 2)} {P : K₂ → C₂} (w' : h₁ᵀ * G' = 0) (w : h₂ * G = 0)
    (p' : ∀ a b, G' (P' a) b = if a = b then 1 else 0) (p : ∀ a b, G (P a) b = if a = b then 1 else 0) {f : Places R₁ C₁ R₂ C₂ → ZMod 2}
    (z : ∀ r c, (∀ a b, ¬ (P' a = r ∧ P b = c)) → checkX h₁ h₂ r c ⬝ᵥ f = 0) (r : R₁) (c : C₂) : checkX h₁ h₂ r c ⬝ᵥ f = 0 := by
  by_contra no
  have : ∃ a b, P' a = r ∧ P b = c := by by_contra k; push Not at k; exact no (z r c fun a b h => k a b h.1 h.2)
  obtain ⟨a, b, rfl, rfl⟩ := this
  refine no ?_
  have one := balance w' w f a b
  rw [sum_eq_single (P b)] at one
  · rw [sum_eq_single (P' a)] at one
    · simpa [p, p'] using one
    · intro r _ n
      by_cases k : ∃ a', P' a' = r
      · obtain ⟨a', rfl⟩ := k; rw [p', if_neg fun h => n (by rw [h]), zero_mul]
      · push Not at k; rw [z r _ fun a' _ h => k a' h.1, mul_zero]
    · simp
  · intro c _ n
    by_cases k : ∃ b', P b' = c
    · obtain ⟨b', rfl⟩ := k; rw [p, if_neg fun h => n (by rw [h]), mul_zero]
    · push Not at k
      rw [sum_eq_zero fun r _ => ?_, zero_mul]
      rw [z r c fun _ b' h => k b' h.2, mul_zero]
  · simp

/-- For each check that is kept an error that only this one sees: `t`, `w` and the inverses say which. -/
theorem alone {R C A B : Type} [DecidableEq R] [DecidableEq C] {P' : A → R} {P : B → C} {D : R → R → ZMod 2} {E : C → C → ZMod 2}
    (hD : ∀ s r, (∀ q, P' q ≠ s) → D s r = if s = r then 1 else 0) (hE : ∀ s r, (∀ q, P q ≠ s) → E s r = if s = r then 1 else 0)
    (r : R) (c : C) (k : ∀ a b, ¬ (P' a = r ∧ P b = c)) : ∃ (t : ZMod 2) (w : R → ZMod 2), ∀ r' c', (∀ a b, ¬ (P' a = r' ∧ P b = c')) →
      t * D r' r * (if c' = c then 1 else 0) + w r' * E c' c = if r' = r ∧ c' = c then 1 else 0 := by
  classical
  by_cases q : ∃ a, P' a = r
  · obtain ⟨a, rfl⟩ := q
    refine ⟨0, unit (P' a), fun r' c' k' => ?_⟩
    rw [zero_mul, zero_mul, zero_add, unit]
    by_cases x : r' = P' a
    · rw [if_pos x, one_mul, hE c' c fun b h => k' a b ⟨x.symm, h⟩]; simp [x]
    · simp [x]
  · push Not at q
    refine ⟨1, fun r' => if ∃ a, P' a = r' then D r' r else 0, fun r' c' k' => ?_⟩
    beta_reduce
    by_cases x : ∃ a, P' a = r'
    · obtain ⟨a, rfl⟩ := x
      have y : ∃ a', P' a' = P' a := ⟨a, rfl⟩
      rw [if_pos y, hE c' c fun b h => k' a b ⟨rfl, h⟩, one_mul, CharTwo.add_self_eq_zero, if_neg fun h => q a h.1]
    · rw [if_neg x, hD r' r fun a h => x ⟨a, h⟩]; by_cases y : r' = r <;> by_cases z : c' = c <;> simp [y, z]

/-- A code whose rows are lists. -/
def Code.rows {n k : ℕ} (S X Z T : List (Pauli n)) : Code n k := ⟨fun i => S.getD i .one, fun j => X.getD j .one, fun j => Z.getD j .one, T⟩

section
variable {n : ℕ} {Q ι : Type} [Fintype Q] [DecidableEq Q]
theorem x_good (v : Fin n → ZMod 2) : (⟨0, v, 0⟩ : Pauli n).good = true := by
  simp only [Pauli.good, Pauli.mul, Pauli.one, decide_eq_true_eq, Pauli.mk.injEq]
  refine ⟨by simp [twice], funext fun _ => CharTwo.add_self_eq_zero _, by simp⟩
theorem z_good (v : Fin n → ZMod 2) : (⟨0, 0, v⟩ : Pauli n).good = true := by
  simp only [Pauli.good, Pauli.mul, Pauli.one, decide_eq_true_eq, Pauli.mk.injEq]
  refine ⟨by simp [twice], by simp, funext fun _ => CharTwo.add_self_eq_zero _⟩
theorem x_weight (e : Fin n ≃ Q) (f : Q → ZMod 2) : (⟨0, f ∘ e, 0⟩ : Pauli n).weight = size f :=
  card_bij (fun q _ => e q) (by simp) (fun _ _ _ _ h => e.injective h) fun q m => ⟨e.symm q, by simpa using m, by simp⟩
theorem z_weight (e : Fin n ≃ Q) (f : Q → ZMod 2) : (⟨0, 0, f ∘ e⟩ : Pauli n).weight = size f :=
  card_bij (fun q _ => e q) (by simp) (fun _ _ _ _ h => e.injective h) fun q m => ⟨e.symm q, by simpa using m, by simp⟩
theorem x_product (v : ι → Fin n → ZMod 2) (l : List ι) : (l.map fun i => (⟨0, v i, 0⟩ : Pauli n)).foldr Pauli.mul .one = ⟨0, (l.map v).sum, 0⟩ := by
  induction l with
  | nil => rfl
  | cons i l ih => rw [List.map_cons, List.foldr_cons, ih, List.map_cons, List.sum_cons]; simp [Pauli.mul, twice]
theorem z_product (v : ι → Fin n → ZMod 2) (l : List ι) : (l.map fun i => (⟨0, 0, v i⟩ : Pauli n)).foldr Pauli.mul .one = ⟨0, 0, (l.map v).sum⟩ := by
  induction l with
  | nil => rfl
  | cons i l ih => rw [List.map_cons, List.foldr_cons, ih, List.map_cons, List.sum_cons]; simp [Pauli.mul, twice]

/-- If the sum of all rows with `t p = 1` is 0, then one of them is the sum of the others. -/
theorem rest {A M : Type} [Fintype A] [DecidableEq A] [AddCommGroup M] [Module (ZMod 2) M] {P : List A} (one : P.Nodup) (x : A → M) (t : A → ZMod 2)
    {own : A} (out : own ∉ P) (t1 : t own = 1) (t0 : ∀ p, p ∉ P → p ≠ own → t p = 0) (all : ∑ p, t p • x p = 0) :
    ((P.filter (t · = 1)).map x).sum = x own := by
  have two : ∀ a : ZMod 2, a = 0 ∨ a = 1 := by decide
  have e : ∀ l : List A, ((l.filter (t · = 1)).map x).sum = (l.map fun p => t p • x p).sum := fun l => by
    induction l with
    | nil => rfl
    | cons p l ih => rcases two (t p) with h | h <;> simp [h, ih]
  have s : ∑ p ∈ insert own P.toFinset, t p • x p = 0 := by
    rw [← all]; refine sum_subset (subset_univ _) fun p _ h => ?_
    simp only [mem_insert, List.mem_toFinset, not_or] at h; rw [t0 p h.2 h.1, zero_smul]
  rw [sum_insert (by simpa using out), t1, one_smul, List.sum_toFinset _ one] at s
  rw [e, ← sub_eq_zero, sub_eq_add_neg, show -x own = x own by rw [← one_smul (ZMod 2) (x own), ← neg_smul]; rfl, add_comm]; exact s
end

theorem size_unit_left {a : C₁} (v : C₂ → ZMod 2) : size (onBits (unit a) v : Places R₁ C₁ R₂ C₂ → ZMod 2) = size v :=
  (card_bij (fun j _ => .inl (a, j)) (fun j m => by simpa [onBits, unit] using m) (fun _ _ _ _ h => (Prod.mk.inj (Sum.inl_injective h)).2) fun q m => by
    rcases q with ⟨i, j⟩ | q
    · simp only [onBits, unit, mem_filter, mem_univ, true_and, ite_mul, one_mul, zero_mul, ne_eq, ite_eq_right_iff, Classical.not_imp] at m
      obtain ⟨rfl, m⟩ := m; exact ⟨j, by simpa using m, rfl⟩
    · simp [onBits] at m).symm
theorem size_unit_right {b : C₂} (u : C₁ → ZMod 2) : size (onBits u (unit b) : Places R₁ C₁ R₂ C₂ → ZMod 2) = size u :=
  (card_bij (fun i _ => .inl (i, b)) (fun j m => by simpa [onBits, unit] using m) (fun _ _ _ _ h => (Prod.mk.inj (Sum.inl_injective h)).1) fun q m => by
    rcases q with ⟨i, j⟩ | q
    · simp only [onBits, unit, mem_filter, mem_univ, true_and, mul_ite, mul_one, mul_zero, ne_eq, ite_eq_right_iff, Classical.not_imp] at m
      obtain ⟨rfl, m⟩ := m; exact ⟨i, by simpa using m, rfl⟩
    · simp [onBits] at m).symm

namespace Solved
variable {n k : ℕ} (s₁ : Solved h₁ K₁ K₁') (s₂ : Solved h₂ K₂ K₂') (at' : Fin n ≃ Places R₁ C₁ R₂ C₂)

/-- A check: X checks belong to a check of code 1 and a bit of code 2, Z checks to a bit of code 1 and a check of code 2. -/
def check (h₁ : Matrix R₁ C₁ (ZMod 2)) (h₂ : Matrix R₂ C₂ (ZMod 2)) (at' : Fin n ≃ Places R₁ C₁ R₂ C₂) : (R₁ × C₂) ⊕ (C₁ × R₂) → Pauli n
  | .inl (r, c) => ⟨0, checkX h₁ h₂ r c ∘ at', 0⟩
  | .inr (i, s) => ⟨0, 0, checkZ h₁ h₂ i s ∘ at'⟩
/-- What X̄ does: one word of code 2 at a bit of code 1, or a product of checks that is 0. -/
def wordX : (K₁ × K₂) ⊕ (K₁' × K₂') → Places R₁ C₁ R₂ C₂ → ZMod 2
  | .inl (a, b) => onBits (unit (s₁.L a)) (fun j => s₂.G j b)
  | .inr (a, b) => onChecks (fun r => s₁.G' r a) (unit (s₂.L' b))
def wordZ : (K₁ × K₂) ⊕ (K₁' × K₂') → Places R₁ C₁ R₂ C₂ → ZMod 2
  | .inl (a, b) => onBits (fun i => s₁.G i a) (unit (s₂.L b))
  | .inr (a, b) => onChecks (unit (s₁.L' a)) (fun s => s₂.G' s b)
def logicalX (at' : Fin n ≃ Places R₁ C₁ R₂ C₂) (a : (K₁ × K₂) ⊕ (K₁' × K₂')) : Pauli n := ⟨0, s₁.wordX s₂ a ∘ at', 0⟩
def logicalZ (at' : Fin n ≃ Places R₁ C₁ R₂ C₂) (a : (K₁ × K₂) ⊕ (K₁' × K₂')) : Pauli n := ⟨0, 0, s₁.wordZ s₂ a ∘ at'⟩

/-- Is this one of the independent checks?  The others are products of those. -/
def Kept : (R₁ × C₂) ⊕ (C₁ × R₂) → Prop
  | .inl (r, c) => ∀ a b, ¬ (s₁.P' a = r ∧ s₂.P b = c)
  | .inr (i, s) => ∀ b a, ¬ (s₂.P' b = s ∧ s₁.P a = i)

/-- The product code: `P` lists the independent checks, `L` the logical qubits, and `T` the other checks. -/
def code (at' : Fin n ≃ Places R₁ C₁ R₂ C₂) (P : List ((R₁ × C₂) ⊕ (C₁ × R₂))) (L : List ((K₁ × K₂) ⊕ (K₁' × K₂'))) (T : List ((R₁ × C₂) ⊕ (C₁ × R₂))) :
    Code n k := Code.rows (P.map (check h₁ h₂ at')) (L.map (s₁.logicalX s₂ at')) (L.map (s₁.logicalZ s₂ at')) (T.map (check h₁ h₂ at'))

/-- Are the lists complete? -/
structure Lists (n k : ℕ) (P : List ((R₁ × C₂) ⊕ (C₁ × R₂))) (L : List ((K₁ × K₂) ⊕ (K₁' × K₂'))) : Prop where
  fits : k ≤ n
  checks : P.length = n - k
  qubits : L.length = k
  one : P.Nodup
  all : ∀ p, p ∈ P ↔ s₁.Kept s₂ p
  one' : L.Nodup

variable {s₁ s₂}

theorem x_logical (r : R₁) (c : C₂) (a) : checkX h₁ h₂ r c ⬝ᵥ s₁.wordZ s₂ a = 0 := by
  rcases a with ⟨a, b⟩ | ⟨a, b⟩
  · rw [wordZ, x_bits, show (h₁ *ᵥ fun i => s₁.G i a) r = (h₁ * s₁.G) r a from rfl, s₁.word]; exact zero_mul _
  · rw [wordZ, x_checks, show (h₂ᵀ *ᵥ fun s => s₂.G' s b) c = (h₂ᵀ * s₂.G') c b from rfl, s₂.word']; exact mul_zero _
theorem z_logical (i : C₁) (s : R₂) (a) : checkZ h₁ h₂ i s ⬝ᵥ s₁.wordX s₂ a = 0 := by
  rcases a with ⟨a, b⟩ | ⟨a, b⟩
  · rw [wordX, z_bits, show (h₂ *ᵥ fun j => s₂.G j b) s = (h₂ * s₂.G) s b from rfl, s₂.word]; exact mul_zero _
  · rw [wordX, z_checks, show (h₁ᵀ *ᵥ fun r => s₁.G' r a) i = (h₁ᵀ * s₁.G') i a from rfl, s₁.word']; exact zero_mul _

theorem pair (a b) : s₁.wordZ s₂ b ⬝ᵥ s₁.wordX s₂ a = if a = b then 1 else 0 := by
  have mul : ∀ (p q : Prop) [Decidable p] [Decidable q], ((if p then 1 else 0) * (if q then 1 else 0) : ZMod 2) = if p ∧ q then 1 else 0 := fun p q _ _ => by
    by_cases p <;> by_cases q <;> simp [*]
  rcases a with ⟨a, b'⟩ | ⟨a, b'⟩ <;> rcases b with ⟨c, d⟩ | ⟨c, d⟩ <;>
    simp only [dotProduct, Fintype.sum_sum_type, Fintype.sum_prod_type, wordX, wordZ, onBits, onChecks, unit, mul_zero, zero_mul, sum_const_zero,
      add_zero, zero_add, reduceCtorEq, if_false, Sum.inl.injEq, Sum.inr.injEq, Prod.mk.injEq]
  · rw [sum_eq_single (s₁.L a) (fun i _ n => by simp [n]) (by simp), sum_eq_single (s₂.L d) (fun j _ n => by simp [n]) (by simp)]
    simp only [if_true, mul_one, one_mul, s₁.at_L, s₂.at_L, eq_comm (a := d), mul]
  · rw [sum_eq_single (s₁.L' c) (fun i _ n => by simp [n]) (by simp), sum_eq_single (s₂.L' b') (fun j _ n => by simp [n]) (by simp)]
    simp only [if_true, mul_one, one_mul, s₁.at_L', s₂.at_L', eq_comm (a := c), mul]
    exact if_congr and_comm rfl rfl

theorem dots (f g : Places R₁ C₁ R₂ C₂ → ZMod 2) : (f ∘ at') ⬝ᵥ (g ∘ at') = f ⬝ᵥ g := at'.sum_comp fun q => f q * g q
theorem check_comm (p q) : (check h₁ h₂ at' p).comm (check h₁ h₂ at' q) = true := by
  rcases p with ⟨r, c⟩ | ⟨i, s⟩ <;> rcases q with ⟨r', c'⟩ | ⟨i', s'⟩ <;>
    simp only [check, Pauli.comm, decide_eq_true_eq, zero_dotProduct, dotProduct_zero, dots]
  · rw [dotProduct_comm, check_check]
  · rw [dotProduct_comm, check_check]
theorem check_good (p) : (check h₁ h₂ at' p).good = true := by
  rcases p with ⟨r, c⟩ | ⟨i, s⟩
  · exact x_good _
  · exact z_good _
theorem check_logical (p a) : (check h₁ h₂ at' p).comm (s₁.logicalX s₂ at' a) = true ∧ (check h₁ h₂ at' p).comm (s₁.logicalZ s₂ at' a) = true := by
  rcases p with ⟨r, c⟩ | ⟨i, s⟩ <;>
    simp only [check, logicalX, logicalZ, Pauli.comm, decide_eq_true_eq, zero_dotProduct, dotProduct_zero, dots, z_logical, true_and, and_true]
  rw [dotProduct_comm, x_logical]
theorem x_inv (e : Pauli n) (r c) : (⟨0, checkX h₁ h₂ r c ∘ at', 0⟩ : Pauli n).comm e = true ↔ checkX h₁ h₂ r c ⬝ᵥ (e.z ∘ at'.symm) = 0 := by
  simp only [Pauli.comm, zero_dotProduct, decide_eq_true_eq]
  rw [← dots at', Function.comp_assoc, at'.symm_comp_self, Function.comp_id, dotProduct_comm, eq_comm]
theorem z_inv (e : Pauli n) (i s) : (⟨0, 0, checkZ h₁ h₂ i s ∘ at'⟩ : Pauli n).comm e = true ↔
    checkX h₂ h₁ s i ⬝ᵥ ((e.x ∘ at'.symm) ∘ crossed) = 0 := by
  simp only [Pauli.comm, dotProduct_zero, decide_eq_true_eq]
  rw [crossed_x, crossed_dot, ← dots at', Function.comp_assoc, at'.symm_comp_self, Function.comp_id]

variable {at'} {P : List ((R₁ × C₂) ⊕ (C₁ × R₂))} {L : List ((K₁ × K₂) ⊕ (K₁' × K₂'))} {T : List ((R₁ × C₂) ⊕ (C₁ × R₂))}

namespace Lists
variable (g : Lists s₁ s₂ n k P L)
include g

theorem inP (i : Fin (n - k)) : i.val < P.length := by rw [g.checks]; exact i.isLt
theorem inL (j : Fin k) : j.val < L.length := by rw [g.qubits]; exact j.isLt
theorem S (i : Fin (n - k)) : (code s₁ s₂ at' P L T : Code n k).S i = check h₁ h₂ at' (P[i.val]'(g.inP i)) := by
  simp only [code, Code.rows]; rw [List.getD_eq_getElem _ _ (by rw [List.length_map]; exact g.inP i), List.getElem_map]
theorem X (j : Fin k) : (code s₁ s₂ at' P L T : Code n k).X j = s₁.logicalX s₂ at' (L[j.val]'(g.inL j)) := by
  simp only [code, Code.rows]; rw [List.getD_eq_getElem _ _ (by rw [List.length_map]; exact g.inL j), List.getElem_map]
theorem Z (j : Fin k) : (code s₁ s₂ at' P L T : Code n k).Z j = s₁.logicalZ s₂ at' (L[j.val]'(g.inL j)) := by
  simp only [code, Code.rows]; rw [List.getD_eq_getElem _ _ (by rw [List.length_map]; exact g.inL j), List.getElem_map]
theorem mem {p} (h : s₁.Kept s₂ p) : ∃ i : Fin (n - k), (code s₁ s₂ at' P L T : Code n k).S i = check h₁ h₂ at' p := by
  obtain ⟨i, l, e⟩ := List.getElem_of_mem ((g.all p).2 h)
  exact ⟨⟨i, by rw [← g.checks]; exact l⟩, by rw [g.S]; exact congrArg _ e⟩

/-- **The checks commute.** -/
theorem commute : (code s₁ s₂ at' P L T : Code n k).Commute :=
  ⟨fun i => by rw [g.S]; exact check_good at' _, fun i i' => by rw [g.S, g.S]; exact check_comm at' _ _⟩

/-- **X̄ and Z̄ are the operators of `k` qubits.** -/
theorem logical : (code s₁ s₂ at' P L T : Code n k).Logical := by
  refine ⟨fun j => ?_, fun i j => ?_, fun j j' => ?_⟩
  · rw [g.X, g.Z]; exact ⟨x_good _, z_good _⟩
  · rw [g.S, g.X, g.Z]; exact check_logical at' _ _
  · rw [g.X, g.X, g.Z, g.Z]
    simp only [logicalX, logicalZ, Pauli.comm, decide_eq_true_eq, zero_dotProduct, dotProduct_zero, dots, true_and, pair]
    have i : L[j.val]'(g.inL j) = L[j'.val]'(g.inL j') ↔ j = j' := by rw [List.Nodup.getElem_inj_iff g.one', Fin.ext_iff]
    simp only [i]; by_cases e : j = j' <;> simp [e]

/-- **There are `n - k` independent checks, and all others are products of these.** -/
theorem count : (code s₁ s₂ at' P L T : Code n k).Count := by
  refine ⟨g.fits, fun i => ?_, fun t m => ?_⟩
  · have key : ∃ e : Pauli n, ∀ q, s₁.Kept s₂ q → ((check h₁ h₂ at' q).comm e = true ↔ q ≠ P[i.val]'(g.inP i)) := by
      have k := (g.all _).1 (List.getElem_mem (g.inP i))
      generalize P[i.val]'(g.inP i) = p at k ⊢
      rcases p with ⟨r, c⟩ | ⟨i, s⟩
      · obtain ⟨t, w, g⟩ := alone (P' := s₁.P') (P := s₂.P) (D := h₁ * s₁.H) (E := h₂ᵀ * s₂.H') s₁.inverse s₂.inverse' r c k
        refine ⟨⟨0, 0, (onBits (fun i => t * s₁.H i r) (unit c) + onChecks w (fun s => s₂.H' s c)) ∘ at'⟩, ?_⟩
        rintro (⟨r', c'⟩ | ⟨i', s'⟩) k'
        · simp only [check, Pauli.comm, decide_eq_true_eq, zero_dotProduct, dots]
          have := g r' c' k'
          rw [dotProduct_comm, dotProduct_add, x_bits, x_checks, show (h₁ *ᵥ fun i => t * s₁.H i r) r' = t * (h₁ * s₁.H) r' r by
            simp only [mulVec, dotProduct, mul_apply, mul_sum]; exact sum_congr rfl fun _ _ => by ring,
            show (h₂ᵀ *ᵥ fun s => s₂.H' s c) c' = (h₂ᵀ * s₂.H') c' c from rfl, unit, this]
          by_cases e : r' = r ∧ c' = c <;> simp [e]
        · simp [check, Pauli.comm]
      · obtain ⟨t, w, g⟩ := alone (P' := s₂.P') (P := s₁.P) (D := h₂ * s₂.H) (E := h₁ᵀ * s₁.H') s₂.inverse s₁.inverse' s i k
        refine ⟨⟨0, (onBits (unit i) (fun j => t * s₂.H j s) + onChecks (fun r => s₁.H' r i) w) ∘ at', 0⟩, ?_⟩
        rintro (⟨r', c'⟩ | ⟨i', s'⟩) k'
        · simp [check, Pauli.comm]
        · simp only [check, Pauli.comm, decide_eq_true_eq, dotProduct_zero, dots]
          have := g s' i' k'
          rw [dotProduct_add, z_bits, z_checks, show (h₂ *ᵥ fun j => t * s₂.H j s) s' = t * (h₂ * s₂.H) s' s by
            simp only [mulVec, dotProduct, mul_apply, mul_sum]; exact sum_congr rfl fun _ _ => by ring,
            show (h₁ᵀ *ᵥ fun r => s₁.H' r i) i' = (h₁ᵀ * s₁.H') i' i from rfl, unit, mul_comm (if i' = i then _ else _), mul_comm ((h₁ᵀ * s₁.H') i' i), this]
          by_cases e : s' = s ∧ i' = i
          · simp [e]
          · rw [if_neg e]; simp only [true_iff, ne_eq, Sum.inr.injEq, Prod.mk.injEq]; tauto
    obtain ⟨e, h⟩ := key
    refine ⟨e, fun i' => ?_⟩
    rw [g.S, h _ ((g.all _).1 (List.getElem_mem _)), ne_eq, ne_eq, List.Nodup.getElem_inj_iff g.one, Fin.ext_iff]
  · obtain ⟨p, _, rfl⟩ := List.mem_map.1 m
    have some : ∀ M : List ((R₁ × C₂) ⊕ (C₁ × R₂)), (∀ p ∈ M, p ∈ P) → ∃ l : List (Fin (n - k)),
        l.map (code s₁ s₂ at' P L T : Code n k).S = M.map (check h₁ h₂ at') := fun M => by
      induction M with
      | nil => exact fun _ => ⟨[], rfl⟩
      | cons p M ih =>
        intro h
        obtain ⟨l, e⟩ := ih fun q m => h q (List.mem_cons_of_mem p m)
        obtain ⟨i, e'⟩ := g.mem (at' := at') (T := T) ((g.all p).1 (h p List.mem_cons_self))
        exact ⟨i :: l, by rw [List.map_cons, List.map_cons, e, e']⟩
    by_cases kp : p ∈ P
    · obtain ⟨l, e⟩ := some [p] (by simpa using kp)
      refine ⟨l, ?_⟩; rw [e]; rcases p with ⟨r, c⟩ | ⟨i, s⟩ <;> simp [check, Pauli.mul, Pauli.one, twice]
    have no := mt (g.all p).2 kp
    rcases p with ⟨r, c⟩ | ⟨i, s⟩
    · simp only [Kept] at no; push Not at no
      obtain ⟨a, b, rfl, rfl⟩ := no
      let t : (R₁ × C₂) ⊕ (C₁ × R₂) → ZMod 2 := fun | .inl (r, c) => s₁.G' r a * s₂.G c b | .inr _ => 0
      let x : (R₁ × C₂) ⊕ (C₁ × R₂) → Fin n → ZMod 2 := fun | .inl (r, c) => checkX h₁ h₂ r c ∘ at' | .inr _ => 0
      obtain ⟨l, e⟩ := some (P.filter (t · = 1)) fun p m => (List.mem_filter.1 m).1
      refine ⟨l, ?_⟩
      have same : (P.filter (t · = 1)).map (check h₁ h₂ at') = (P.filter (t · = 1)).map fun p => ⟨0, x p, 0⟩ := List.map_congr_left fun p m => by
        rcases p with ⟨r, c⟩ | q
        · rfl
        · exact absurd (List.mem_filter.1 m).2 (by simp [t])
      have others : ∀ p, p ∉ P → p ≠ _ → t p = 0 := fun p out ne => by
        rcases p with ⟨r, c⟩ | q
        · have no := mt (g.all (.inl (r, c))).2 out
          simp only [Kept] at no; push Not at no
          obtain ⟨a', b', rfl, rfl⟩ := no
          simp only [t, s₁.at_P', s₂.at_P]
          by_cases h : a' = a <;> by_cases h' : b' = b <;> simp [h, h']; exact ne (by rw [h, h'])
        · rfl
      have all : ∑ p, t p • x p = 0 := by
        funext q
        rw [Fintype.sum_sum_type, Fintype.sum_prod_type]
        simpa [t, x, Finset.sum_apply] using balance_at s₁.word' s₂.word a b (at' q)
      rw [e, same, x_product, rest g.one x t kp (by simp [t, s₁.at_P', s₂.at_P]) others all]; rfl
    · simp only [Kept] at no; push Not at no
      obtain ⟨b, a, rfl, rfl⟩ := no
      let t : (R₁ × C₂) ⊕ (C₁ × R₂) → ZMod 2 := fun | .inl _ => 0 | .inr (i, s) => s₂.G' s b * s₁.G i a
      let x : (R₁ × C₂) ⊕ (C₁ × R₂) → Fin n → ZMod 2 := fun | .inl _ => 0 | .inr (i, s) => checkZ h₁ h₂ i s ∘ at'
      obtain ⟨l, e⟩ := some (P.filter (t · = 1)) fun p m => (List.mem_filter.1 m).1
      refine ⟨l, ?_⟩
      have same : (P.filter (t · = 1)).map (check h₁ h₂ at') = (P.filter (t · = 1)).map fun p => ⟨0, 0, x p⟩ := List.map_congr_left fun p m => by
        rcases p with q | ⟨i, s⟩
        · exact absurd (List.mem_filter.1 m).2 (by simp [t])
        · rfl
      have others : ∀ p, p ∉ P → p ≠ _ → t p = 0 := fun p out ne => by
        rcases p with q | ⟨i, s⟩
        · rfl
        · have no := mt (g.all (.inr (i, s))).2 out
          simp only [Kept] at no; push Not at no
          obtain ⟨b', a', rfl, rfl⟩ := no
          simp only [t, s₂.at_P', s₁.at_P]
          by_cases h : a' = a <;> by_cases h' : b' = b <;> simp [h, h']; exact ne (by rw [h, h'])
      have all : ∑ p, t p • x p = 0 := by
        funext q
        have := balance_at s₂.word' s₁.word b a (crossed.symm (at' q))
        simp only [crossed_x, Function.comp, Equiv.apply_symm_apply] at this
        rw [Fintype.sum_sum_type, Fintype.sum_prod_type_right, Fintype.sum_prod_type_right]
        simpa [t, x, Finset.sum_apply] using this
      rw [e, same, z_product, rest g.one x t kp (by simp [t, s₂.at_P', s₁.at_P]) others all]; rfl

/-- If the independent checks see nothing, then all X checks and all Z checks see nothing. -/
theorem allX (e : Pauli n) (h : ∀ i, ((code s₁ s₂ at' P L T : Code n k).S i).comm e) (r c) : (⟨0, checkX h₁ h₂ r c ∘ at', 0⟩ : Pauli n).comm e := by
  rw [x_inv]
  refine dropped s₁.word' s₂.word s₁.at_P' s₂.at_P (fun r c k => ?_) r c
  rw [← x_inv at']; obtain ⟨i, e'⟩ := g.mem (at' := at') (T := T) (p := .inl (r, c)) k; have := h i; rwa [e'] at this
theorem allZ (e : Pauli n) (h : ∀ i, ((code s₁ s₂ at' P L T : Code n k).S i).comm e) (i s) : (⟨0, 0, checkZ h₁ h₂ i s ∘ at'⟩ : Pauli n).comm e := by
  rw [z_inv]
  refine dropped s₂.word' s₁.word s₂.at_P' s₁.at_P (fun s i k => ?_) s i
  rw [← z_inv at']; obtain ⟨j, e'⟩ := g.mem (at' := at') (T := T) (p := .inr (i, s)) k; have := h j; rwa [e'] at this

/-- **The distance is at least that of the four classical codes.** -/
theorem lower (a : Detects h₁ d) (b : Detects h₂ d) (a' : Detects h₁ᵀ d) (b' : Detects h₂ᵀ d) : (code s₁ s₂ at' P L T : Code n k).AtLeast d := by
  intro e w h j
  have l := fun i => (g.logical (at' := at') (T := T)).2.1 i j
  exact ⟨product_distance at' g.allX g.allZ a b a' b' w h fun i => (l i).1, product_distance at' g.allX g.allZ a b a' b' w h fun i => (l i).2⟩

/-- X̄ shows that the distance is at most its weight. -/
theorem upperX (j : Fin k) (w : size (s₁.wordX s₂ (L[j.val]'(g.inL j))) ≤ d) : (code s₁ s₂ at' P L T : Code n k).AtMost d := by
  have o := g.logical (at' := at') (T := T)
  exact ⟨_, by rw [g.X, logicalX, x_weight]; exact w, fun i => (o.2.1 i j).1, j, fun q => (o.2.2 j j).2.2.1 ((by simp only [Pauli.comm, eq_comm] : _ = _).trans q.2) rfl⟩
theorem upperZ (j : Fin k) (w : size (s₁.wordZ s₂ (L[j.val]'(g.inL j))) ≤ d) : (code s₁ s₂ at' P L T : Code n k).AtMost d := by
  have o := g.logical (at' := at') (T := T)
  exact ⟨_, by rw [g.Z, logicalZ, z_weight]; exact w, fun i => (o.2.1 i j).2, j, fun q => (o.2.2 j j).2.2.1 q.1 rfl⟩
end Lists

/-- What holds for all checks that belong to a row and a column holds for all checks of the code. -/
theorem every {f : Pauli n → Prop} (h : ∀ p, f (check h₁ h₂ at' p)) (o : f .one) : ∀ s ∈ (code s₁ s₂ at' P L T : Code n k).every, f s := by
  intro s m
  rcases List.mem_append.1 m with m | m
  · obtain ⟨i, rfl⟩ := (List.mem_ofFn ..).1 m
    change f ((P.map _).getD i .one)
    by_cases k : i.val < (P.map (check h₁ h₂ at')).length
    · rw [List.getD_eq_getElem _ _ k, List.getElem_map]; exact h _
    · rwa [List.getD_eq_default _ _ (Nat.le_of_not_lt k)]
  · obtain ⟨p, _, rfl⟩ := List.mem_map.1 m; exact h p

theorem css : (code s₁ s₂ at' P L T : Code n k).CSS := every (fun p => by rcases p with p | p; exacts [.inl rfl, .inr rfl]) (.inl rfl)

/-- The qubits of a check: a row of one matrix, and a column of the other. -/
theorem weight {a b w : ℕ} (r₁ : ∀ r, size (h₁ r) ≤ a) (c₂ : ∀ c, size (fun s => h₂ s c) ≤ b) (r₂ : ∀ r, size (h₂ r) ≤ a)
    (c₁ : ∀ c, size (fun s => h₁ s c) ≤ b) (l : a + b ≤ w) : (code s₁ s₂ at' P L T : Code n k).Weight w := by
  have x : ∀ {R₁ C₁ R₂ C₂ : Type} [Fintype R₁] [Fintype C₁] [Fintype R₂] [Fintype C₂] [DecidableEq R₁] [DecidableEq C₁] [DecidableEq R₂] [DecidableEq C₂]
      {h₁ : Matrix R₁ C₁ (ZMod 2)} {h₂ : Matrix R₂ C₂ (ZMod 2)} (r : R₁) (c : C₂), size (h₁ r) ≤ a → size (fun s => h₂ s c) ≤ b → size (checkX h₁ h₂ r c) ≤ w := by
    intro _ _ _ _ _ _ _ _ _ _ _ _ h₁ h₂ r c p q
    have sub : (univ.filter fun q => checkX h₁ h₂ r c q ≠ 0) ⊆ ((univ.filter fun i => h₁ r i ≠ 0).image fun i => .inl (i, c)) ∪
        ((univ.filter fun s => h₂ s c ≠ 0).image fun s => .inr (r, s)) := fun q m => by
      rcases q with ⟨i, j⟩ | ⟨r', s⟩
      · simp only [checkX, mem_filter, mem_univ, true_and, ne_eq, ite_eq_right_iff, Classical.not_imp] at m
        exact mem_union_left _ (mem_image.2 ⟨i, by simpa using m.2, by rw [m.1]⟩)
      · simp only [checkX, mem_filter, mem_univ, true_and, ne_eq, ite_eq_right_iff, Classical.not_imp] at m
        exact mem_union_right _ (mem_image.2 ⟨s, by simpa using m.2, by rw [m.1]⟩)
    exact (card_le_card sub).trans ((card_union_le _ _).trans ((Nat.add_le_add (card_image_le.trans p) (card_image_le.trans q)).trans l))
  refine every (fun p => ?_) (by simp [Pauli.weight, Pauli.one])
  rcases p with ⟨r, c⟩ | ⟨i, s⟩
  · rw [check, x_weight]; exact x r c (r₁ r) (c₂ c)
  · rw [check, z_weight, ← crossed_size, ← crossed_x]; exact x s i (r₂ s) (c₁ i)
end Solved
end
end
/-! ## Numbers for qubits and checks -/

section
variable {n₁ n₂ r₁ r₂ : ℕ}

/-- The qubits of a product code in a row: first the pairs of bits, then the pairs of checks. -/
def inRow (n₁ n₂ r₁ r₂ : ℕ) : Fin (n₁ * n₂ + r₁ * r₂) ≃ Places (Fin r₁) (Fin n₁) (Fin r₂) (Fin n₂) where
  toFun q := if h : q.val < n₁ * n₂ then .inl (⟨q / n₂, Nat.div_lt_of_lt_mul (h.trans_eq (mul_comm ..))⟩, ⟨q % n₂, Nat.mod_lt _ (Nat.pos_of_ne_zero fun z => by simp [z] at h)⟩)
    else .inr (⟨(q - n₁ * n₂) / r₂, Nat.div_lt_of_lt_mul (by have := q.isLt; rw [mul_comm r₂]; omega)⟩,
      ⟨(q - n₁ * n₂) % r₂, Nat.mod_lt _ (Nat.pos_of_ne_zero fun z => by have := q.isLt; simp [z] at this h; omega)⟩)
  invFun
    | .inl (i, j) => ⟨n₂ * i + j, by
        have : n₂ * i + n₂ ≤ n₁ * n₂ := by rw [← Nat.mul_succ, mul_comm]; exact Nat.mul_le_mul_right _ i.isLt
        have := j.isLt; omega⟩
    | .inr (i, j) => ⟨n₁ * n₂ + (r₂ * i + j), by
        have : r₂ * i + r₂ ≤ r₁ * r₂ := by rw [← Nat.mul_succ, mul_comm]; exact Nat.mul_le_mul_right _ i.isLt
        have := j.isLt; omega⟩
  left_inv q := by
    by_cases h : q.val < n₁ * n₂
    · simp only [h, dif_pos]; exact Fin.ext (Nat.div_add_mod _ _)
    · simp only [h, dif_neg, not_false_eq_true]; refine Fin.ext ?_; dsimp only; rw [Nat.div_add_mod]; omega
  right_inv p := by
    rcases p with ⟨i, j⟩ | ⟨i, j⟩
    · have : n₂ * i + n₂ ≤ n₁ * n₂ := by rw [← Nat.mul_succ, mul_comm]; exact Nat.mul_le_mul_right _ i.isLt
      have l := j.isLt
      have pos : 0 < n₂ := by omega
      simp only [show n₂ * i.val + j.val < n₁ * n₂ by omega, dif_pos]
      congr 2 <;> refine Fin.ext ?_ <;> dsimp only
      · rw [Nat.mul_add_div pos, Nat.div_eq_of_lt l, add_zero]
      · rw [Nat.mul_add_mod, Nat.mod_eq_of_lt l]
    · have l := j.isLt
      have pos : 0 < r₂ := by omega
      simp only [show ¬ n₁ * n₂ + (r₂ * i.val + j.val) < n₁ * n₂ by omega, dif_neg, not_false_eq_true]
      congr 2 <;> refine Fin.ext ?_ <;> dsimp only <;> rw [Nat.add_sub_cancel_left]
      · rw [Nat.mul_add_div pos, Nat.div_eq_of_lt l, add_zero]
      · rw [Nat.mul_add_mod, Nat.mod_eq_of_lt l]

/-- All pairs, one row after the other. -/
def pairs (a b : ℕ) : List (Fin a × Fin b) := (List.finRange a).flatMap fun i => (List.finRange b).map fun j => (i, j)
theorem mem_pairs {a b : ℕ} (p : Fin a × Fin b) : p ∈ pairs a b := by
  simp only [pairs, List.mem_flatMap, List.mem_map, List.mem_finRange, true_and]; exact ⟨p.1, p.2, rfl⟩
theorem one_pairs {a b : ℕ} : (pairs a b).Nodup := by
  refine List.nodup_flatMap.2 ⟨fun i _ => (List.nodup_finRange b).map fun j j' e => (Prod.mk.inj e).2, ?_⟩
  refine (List.nodup_finRange a).pairwise_of_forall_ne fun i _ i' _ n => ?_
  simp only [Function.onFun, List.disjoint_left, List.mem_map]
  rintro _ ⟨j, _, rfl⟩ ⟨j', _, e⟩; exact n (Prod.mk.inj e).1.symm
/-- First the X checks, then the Z checks. -/
def both {A B : Type} (x : List A) (z : List B) : List (A ⊕ B) := x.map .inl ++ z.map .inr
theorem one_both {A B : Type} {x : List A} {z : List B} (hx : x.Nodup) (hz : z.Nodup) : (both x z).Nodup :=
  List.Nodup.append (hx.map Sum.inl_injective) (hz.map Sum.inr_injective) fun p a b => by
    obtain ⟨_, _, rfl⟩ := List.mem_map.1 a; obtain ⟨_, _, e⟩ := List.mem_map.1 b; cases e
theorem Detects.less {R C : Type} [Fintype C] {h : Matrix R C (ZMod 2)} {d e : ℕ} (a : Detects h d) (l : e ≤ d) : Detects h e :=
  fun v z w => a v z (w.trans_le l)
end

end LogicalQ
