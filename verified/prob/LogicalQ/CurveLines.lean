import LogicalQ.CurveSums
import LogicalQ.NoiseRules
/-!
# A rate as a sum `N₂·(p/S)²·(1 − p)ⁿ⁻² + N₃·(p/S)³·(1 − p)ⁿ⁻³ + …`

At each of `n` places something happens with the probability `p`, and the errors there have the shares `1/S, 2/S, …` of it.  `N_k` is the number of ways in which errors at `k` places make the event happen, each
counted with its shares.  `Coefficients` says that these numbers are right up to `M` places.  More errors have together at most the probability `(n choose M + 1)·p^(M + 1)`.
So one line of a derivation is about all `p`.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Signs
open Finset
open LerProof (Factors.Test Factors.read Factors.testBit_read)

/-- The parities `Y` in the place of the bits of a condition -/
def through (Y : List (List ℕ)) : Factors.Test → Factors.Test
  | .bit φ => .bit (φ.flatMap (Y.getD · []))
  | .not a => .not (through Y a)
  | .and a b => .and (through Y a) (through Y b)
  | .xor a b => .xor (through Y a) (through Y b)
/-- All these parities are 0, and `g` holds for the parities `Y`. -/
def asked (Z Y : List (List ℕ)) (g : Factors.Test) : List Factors.Test := (Z.map fun φ => .not (.bit φ)) ++ [through Y g]

theorem odd_flatMap (Y : List (List ℕ)) (v : ℕ) (φ : List ℕ) : LerProof.Kept.odd (φ.flatMap (Y.getD · [])) v = LerProof.Kept.odd φ (Factors.read Y v) := by
  have app : ∀ a b : List ℕ, LerProof.Kept.odd (a ++ b) v = (LerProof.Kept.odd a v ^^ LerProof.Kept.odd b v) := fun a b => by
    induction a with
    | nil => simp [LerProof.Kept.odd]
    | cons j a ih => simp only [LerProof.Kept.odd, List.cons_append, List.foldr_cons] at ih ⊢; rw [ih, Bool.xor_assoc]
  induction φ with
  | nil => rfl
  | cons j φ ih => rw [List.flatMap_cons, app, ih, ← Factors.testBit_read]; rfl
theorem through_at (Y : List (List ℕ)) (v : ℕ) (g : Factors.Test) : (through Y g).at_ v = g.at_ (Factors.read Y v) := by
  induction g with
  | bit φ => exact odd_flatMap Y v φ
  | not a ih => simp only [through, Factors.Test.at_, ih]
  | and a b iha ihb => simp only [through, Factors.Test.at_, iha, ihb]
  | xor a b iha ihb => simp only [through, Factors.Test.at_, iha, ihb]
theorem read_none (v : ℕ) : ∀ Z : List (List ℕ), Factors.read Z v = 0 ↔ ∀ φ ∈ Z, LerProof.Kept.odd φ v = false
  | [] => by simp [Factors.read]
  | φ :: Z => by
    rw [Factors.read, List.forall_mem_cons, ← read_none v Z]
    cases LerProof.Kept.odd φ v <;> simp

/-- **The numbers `N₀, N₁, …, N_M` of an event**: all `tests` hold.  The table `U` has the errors of each place with the share `S` together, and they flip the first `N` outputs. -/
structure Coefficients (U : Shares) (N S M : ℕ) (tests : List Factors.Test) (Ns : List ℕ) : Prop where
  full : ∀ l ∈ U, (l.map (·.2)).sum = S
  small : ∀ l ∈ U, ∀ a ∈ l, a.1 < 2 ^ N
  is : ∀ k ≤ M, (Digits.polyOf (whole U) ((range (2 ^ N)).filter fun v => tests.all (·.at_ v) = true)).coeff k = Ns.getD k 0

namespace Coefficients
variable {U : Shares} {N S M : ℕ} {T B : List Factors.Test} {Ns Ks Ls : List ℕ}

/-- **H-sum**: the numbers that the kernel has found -/
theorem of_counts {Z Y : List (List ℕ)} {g : Factors.Test} {C : ℕ × ℕ × ℕ} {cls : List (ℕ × ℕ) → ℕ} {b : ℕ} (small : (U.all fun l => l.all fun a => a.1 < 2 ^ N) = true) (h : counts U Z Y g S C cls b M Ns = true)
    (is : T = asked Z Y g := by rfl) : Coefficients U N S M T Ns := by
  have small : ∀ l ∈ U, ∀ a ∈ l, a.1 < 2 ^ N := by simpa only [List.all_eq_true, decide_eq_true_eq] using small
  refine ⟨?_, small, fun k hk => ?_⟩
  · unfold counts at h
    simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true (l := U)] at h
    exact h.1.1
  · rw [← counts_right h small k hk]
    congr 2
    subst is
    refine Finset.filter_congr fun v _ => ?_
    rw [asked, List.all_append, Bool.and_eq_true, read_none]
    simp [through_at, Factors.Test.at_]

theorem poly_split (U : Shares) (N : ℕ) (T B : List Factors.Test) :
    Digits.polyOf (whole U) ((range (2 ^ N)).filter fun v => (.not (.every B) :: T).all (·.at_ v) = true) + Digits.polyOf (whole U) ((range (2 ^ N)).filter fun v => (B ++ T).all (·.at_ v) = true) =
      Digits.polyOf (whole U) ((range (2 ^ N)).filter fun v => T.all (·.at_ v) = true) := by
  rw [Digits.polyOf, Digits.polyOf, Digits.polyOf, ← sum_union]
  · refine Finset.sum_congr ?_ fun _ _ => rfl
    ext v
    simp only [mem_union, mem_filter, List.all_cons, List.all_append, Factors.Test.at_, LerProof.Factors.Test.every_at, Bool.and_eq_true, Bool.not_eq_true']
    cases B.all (·.at_ v) <;> simp
  · rw [disjoint_filter]
    intro v _ h h'
    simp only [List.all_cons, List.all_append, Factors.Test.at_, LerProof.Factors.Test.every_at, Bool.and_eq_true, Bool.not_eq_true'] at h h'
    simp [h.1] at h'

/-- **H-minus**: not all of the conditions `B` hold. -/
theorem minus (all : Coefficients U N S M T Ns) (some : Coefficients U N S M (B ++ T) Ks) (h : ((List.range (M + 1)).all fun k => Ls.getD k 0 + Ks.getD k 0 = Ns.getD k 0) = true) :
    Coefficients U N S M (.not (.every B) :: T) Ls := ⟨all.full, all.small, fun k hk => by
  have := congrArg (·.coeff k) (poly_split U N T B)
  simp only [Polynomial.coeff_add, all.is k hk, some.is k hk] at this
  simp only [List.all_eq_true, List.mem_range, decide_eq_true_eq] at h
  have := h k (by omega)
  omega⟩

/-- Conditions in another order -/
theorem perm (h : Coefficients U N S M T Ns) (is : T.isPerm B = true) : Coefficients U N S M B Ns := ⟨h.full, h.small, fun k hk => by
  rw [← h.is k hk]; congr 2
  exact Finset.filter_congr fun v _ => by rw [(List.isPerm_iff.1 is).all_eq]⟩

/-- The mean over all errors, as a sum of weights -/
theorem mean_is (h : Coefficients U N S M T Ns) {x : ℝ} : meanOf U x (fun v => if T.all (·.at_ v) then (1 : ℝ) else 0) 0 =
    ∑ v ∈ (range (2 ^ N)).filter fun v => T.all (·.at_ v) = true, weight ((whole U).map fun r => (1 - S * x + r.1 * x, r.2.map fun a => (a.1, a.2 * x))) v := by
  rw [← sum_weight x _ h.small (Nat.two_pow_pos N), Finset.sum_filter]
  refine Finset.sum_congr rfl fun v _ => ?_
  have : (U.map fun r => (1 - (r.map fun a => (a.2 : ℝ) * x).sum, r.map fun a => (a.1, (a.2 : ℝ) * x))) = (whole U).map fun r => (1 - S * x + r.1 * x, r.2.map fun a => (a.1, a.2 * x)) := by
    rw [List.map_map]
    refine List.map_congr_left fun r hr => Prod.ext ?_ rfl
    have := h.full r hr
    simp only [Function.comp_apply, Nat.cast_zero, zero_mul, add_zero, List.sum_map_mul_right, ← this]
    rw [Nat.cast_list_sum, List.map_map]; rfl
  rw [Nat.xor_zero, this]
  split_ifs <;> simp

/-- **Both ends for all `x`** -/
theorem ends (h : Coefficients U N S M T Ns) {x : ℝ} (x0 : 0 ≤ x) (x1 : S * x < 1) :
    Digits.first U.length S M (Ns.getD · 0) x ≤ meanOf U x (fun v => if T.all (·.at_ v) then (1 : ℝ) else 0) 0 ∧
      meanOf U x (fun v => if T.all (·.at_ v) then (1 : ℝ) else 0) 0 ≤ Digits.first U.length S M (Ns.getD · 0) x + U.length.choose (M + 1) * (S * x) ^ (M + 1) := by
  have under := Digits.polyOf_under (W := whole U) (m := S) (by simpa [whole] using h.full) ((range (2 ^ N)).filter fun v => T.all (·.at_ v) = true)
  have len : (whole U).length = U.length := by simp
  have value := Digits.weight_curve (whole U) ((range (2 ^ N)).filter fun v => T.all (·.at_ v) = true) (x := x) (q := 1 - S * x) (sub_pos.2 x1).ne'
  rw [h.mean_is, value, len]
  rw [len] at under
  exact ⟨Digits.curve_lower under (fun k hk => (h.is k hk).symm) x0 x1, Digits.curve_upper under (fun k hk => (h.is k hk).symm) x0 x1⟩
end Coefficients

/-- Places where the errors flip nothing -/
theorem meanOf_idle {R : Type*} [CommRing R] (U : Shares) (S : ℕ) (x : R) (f : ℕ → R) (m v : ℕ) : meanOf (List.replicate m [(0, S)] ++ U) x f v = meanOf U x f v := by
  induction m with
  | zero => rfl
  | succ m ih => rw [List.replicate_succ, List.cons_append, meanOf]; simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.xor_zero, ih]; ring

/-! ## The text of the ends -/

/-- `N·(p/S)ᵏ·(1 − p)ⁿ⁻ᵏ` for each `N` that is not 0 -/
def terms (n S : ℕ) (p : Rate) : ℕ → List ℕ → List Rate
  | _, [] => []
  | k, N :: Ns => (if N = 0 then [] else [.mul (.mul (.num N 0) (.pow (.div p (.num S 0)) (.num k 0))) (.pow (.sub (.num 1 0) p) (.num (n - k) 0))]) ++ terms n S p (k + 1) Ns
/-- **The lower end**: the first terms -/
def least (n S : ℕ) (p : Rate) (Ns : List ℕ) : Rate := .total (terms n S p 0 Ns)
/-- **The upper end**: with `C·pᵐ` for all other terms together -/
def most (n S : ℕ) (p : Rate) (Ns : List ℕ) (C m : ℕ) : Rate := .add (least n S p Ns) (.mul (.num C 0) (.pow p (.num m 0)))

theorem terms_at (V : Values) {n S : ℕ} (hS : S ≠ 0) (p : Rate) : ∀ (Ns : List ℕ) (k : ℕ), ((terms n S p k Ns).map (·.at V)).sum =
    ∑ i ∈ range Ns.length, (Ns.getD i 0 : ℝ) * (p.at V / S) ^ (k + i) * (1 - S * (p.at V / S)) ^ (n - (k + i))
  | [], k => by simp [terms]
  | N :: Ns, k => by
    rw [terms, List.map_append, List.sum_append, terms_at V hS p Ns (k + 1), List.length_cons, sum_range_succ', add_comm]
    have S0 : (S : ℝ) ≠ 0 := by exact_mod_cast hS
    congr 1
    · exact Finset.sum_congr rfl fun i _ => by rw [show k + 1 + i = k + (i + 1) by omega]; simp
    · split_ifs with h
      · simp [h]
      · simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Rate.at, pow_zero, div_one, Real.rpow_natCast, List.getD_cons_zero, add_zero, Nat.cast_one]
        rw [mul_div_cancel₀ _ S0]
theorem least_at (V : Values) {n S M : ℕ} (hS : S ≠ 0) (p : Rate) {Ns : List ℕ} (len : Ns.length = M + 1) : (least n S p Ns).at V = Digits.first n S M (Ns.getD · 0) (p.at V / S) := by
  rw [least, Rate.total_at, terms_at V hS, len, Digits.first]
  simp only [Nat.zero_add]
theorem most_at (V : Values) {n S M : ℕ} (hS : S ≠ 0) (p : Rate) {Ns : List ℕ} (len : Ns.length = M + 1) (C : ℕ) :
    (most n S p Ns C (M + 1)).at V = Digits.first n S M (Ns.getD · 0) (p.at V / S) + C * (p.at V) ^ (M + 1) := by
  rw [most, Rate.at, least_at V hS p len]
  simp only [Rate.at, pow_zero, div_one, Real.rpow_natCast]

/-- The sum of two curves with the same number of places -/
theorem first_add {n S M : ℕ} {x : ℝ} {Ns Ks Ls : List ℕ} (h : ((List.range (M + 1)).all fun k => Ls.getD k 0 = Ns.getD k 0 + Ks.getD k 0) = true) :
    Digits.first n S M (Ls.getD · 0) x = Digits.first n S M (Ns.getD · 0) x + Digits.first n S M (Ks.getD · 0) x := by
  simp only [Digits.first, ← sum_add_distrib]
  refine Finset.sum_congr rfl fun k hk => ?_
  simp only [List.all_eq_true, List.mem_range, decide_eq_true_eq] at h
  rw [h k (mem_range.1 hk)]; push_cast; ring

#guard (most 216 15 (.name "p") [0, 0, 7, 0, 12] 5 5).text = "7·(p/15)²·(1 − p)²¹⁴ + 12·(p/15)⁴·(1 − p)²¹² + 5·p⁵"
end LogicalQ.Noise.Signs
