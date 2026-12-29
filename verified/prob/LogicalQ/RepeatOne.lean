import LogicalQ.RepeatRules
/-!
# The largest probability of an error, p = 1

For p near 1 an error is so likely that a factor `1 − 2·ℙ[ the error of this place flips an odd number of the outputs in χ ]` is negative.  With `p = 1` the 15 errors behind a gate on two qubits have
the factor −1/15, and the kernel's sum has only factors that are at least 0.  But the probability is a mean of products of such factors, so it is at most the one with less noise, where each factor is as large
without its sign: here `+1/15`, for 15 errors with the probability 7/120 each.

* `likely_under`: a table where each factor is at least as large as that of the first table without its sign has a larger probability that nothing is flipped.
* `OnePlace.fits`: the kernel compares both factors for all `χ`, because the errors of a place are the products of a few generators.
* `H_run_one`: so an end for the second table is one for a run at `p = 1`.
-/
namespace LogicalQ
open Noise Noise.Spectrum Noise.Curves Noise.RoundMeans Noise.Characters LerProof LerProof.Syndromes
open Finset (range sum_le_sum)

/-! ## Factors without their signs -/

theorem likely_value (D : ℕ) (W : Shares) (y : ℚ) : 2 ^ D * likely (quiet D) y W 0 = ∑ χ ∈ range (2 ^ D), ((swapped W).map fun c => 1 - 2 * hits (oddIn D χ) c * y).prod := by
  have h := congrArg (Polynomial.eval y) (likely_mean D W 0)
  have e := likely_map (Polynomial.evalRingHom y) (quiet D) Polynomial.X W 0
  simp only [Polynomial.coe_evalRingHom, Polynomial.eval_X] at e
  rw [Polynomial.eval_mul, Polynomial.eval_pow, Polynomial.eval_ofNat, e, Polynomial.eval_finset_sum] at h
  rw [h]
  refine Finset.sum_congr rfl fun χ _ => ?_
  rw [Polynomial.eval_mul, Polynomial.eval_C, sgn_zero, one_mul, productP, Polynomial.eval_list_prod, List.map_map]
  exact congrArg _ (List.map_congr_left fun c _ => by simp)

/-- The factor of the second place is at least that of the first one without its sign, for every set `χ` of outputs. -/
def Under (D : ℕ) (y y' : ℚ) (c c' : List (ℕ × ℕ)) : Prop := ∀ χ, |1 - 2 * hits (oddIn D χ) (c.map Prod.swap) * y| ≤ 1 - 2 * hits (oddIn D χ) (c'.map Prod.swap) * y'

/-- **Less noise**: the probability that nothing is flipped is at most that of the second table. -/
theorem likely_under {D : ℕ} {y y' : ℚ} {W W' : Shares} (h : List.Forall₂ (Under D y y') W W') : likely (quiet D) y W 0 ≤ likely (quiet D) y' W' 0 := by
  refine le_of_mul_le_mul_left ?_ (show (0 : ℚ) < 2 ^ D by positivity)
  rw [likely_value, likely_value]
  refine sum_le_sum fun χ _ => ?_
  have both : |((swapped W).map fun c => 1 - 2 * hits (oddIn D χ) c * y).prod| ≤ ((swapped W').map fun c => 1 - 2 * hits (oddIn D χ) c * y').prod := by
    induction h with
    | nil => simp [swapped]
    | cons one _ ih =>
      simp only [swapped, List.map_cons, List.prod_cons, abs_mul] at ih ⊢
      exact mul_le_mul (one χ) ih (abs_nonneg _) ((abs_nonneg _).trans (one χ))
  exact (le_abs_self _).trans both

/-! ## The errors of a place as products of generators -/

/-- A kind of places: its errors are products of generators and have the same share.  `gens` says at which errors of the place the generators stand, and `other` is the share in the table with less noise. -/
structure OnePlace where
  gens : List ℕ
  errors : List (List ℕ)
  share : ℕ
  other : ℕ
namespace OnePlace
/-- What the generators flip -/
def of (a : OnePlace) (c : List (ℕ × ℕ)) : List ℕ := a.gens.map fun i => (c.getD i (0, 0)).1
/-- The place is of this kind. -/
def is (a : OnePlace) (c : List (ℕ × ℕ)) : Bool := decide (c = a.errors.map fun g => (Spectrum.joined (a.of c) g, a.share))
/-- So many of the errors have an odd number of these generators. -/
def odd (a : OnePlace) (x : ℕ) : ℕ := a.errors.countP fun g => Kept.odd g x
/-- **The two factors**, for each set of generators: `s/L` is not less than `s'/L'`, and both together are at most `1/h`. -/
def fits (L L' : ℕ) (a : OnePlace) : Bool := Nat.blt 0 L && Nat.blt 0 L' && (List.range (2 ^ a.gens.length)).all fun x =>
  Nat.ble (a.odd x * a.other * L) (a.odd x * a.share * L') && Nat.ble (a.odd x * a.share * L' + a.odd x * a.other * L) (L * L')

theorem hits_is (a : OnePlace) (G : List ℕ) (s D χ : ℕ) : hits (oddIn D χ) ((a.errors.map fun g => (Spectrum.joined G g, s)).map Prod.swap) = a.odd (look D χ G) * s := by
  unfold odd
  induction a.errors with
  | nil => simp [hits]
  | cons g l ih =>
    simp only [hits, List.map_cons, List.sum_cons, List.countP_cons, Prod.swap, oddIn_joined] at ih ⊢
    rw [ih]; split_ifs <;> ring

/-- The place with less noise.  Without any it is no place. -/
def less (a : OnePlace) (c : List (ℕ × ℕ)) : List (ℕ × ℕ) := if a.other = 0 then [] else c.map fun e => (e.1, a.other)
theorem hits_less (a : OnePlace) (c : List (ℕ × ℕ)) (χ : ℕ → Bool) : hits χ ((a.less c).map Prod.swap) = hits χ ((c.map fun e => (e.1, a.other)).map Prod.swap) := by
  unfold less
  split_ifs with h
  · rw [h]
    induction c with
    | nil => rfl
    | cons e c ih => simp only [hits, List.map_nil, List.map_cons, List.sum_nil, List.sum_cons, Prod.swap] at ih ⊢; rw [← ih]; simp
  · rfl

theorem under {L L' : ℕ} {a : OnePlace} (h : a.fits L L' = true) {c : List (ℕ × ℕ)} (is : a.is c = true) (D : ℕ) :
    Under D ((L : ℚ)⁻¹) ((L' : ℚ)⁻¹) c (a.less c) := by
  intro χ
  simp only [fits, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true, Nat.ble_eq] at h
  obtain ⟨⟨L₀, L₀'⟩, h⟩ := h
  have L₀ : (0 : ℚ) < L := Nat.cast_pos.2 L₀
  have L₀' : (0 : ℚ) < L' := Nat.cast_pos.2 L₀'
  have e := of_decide_eq_true is
  have e' : (c.map fun e => (e.1, a.other)) = a.errors.map fun g => (Spectrum.joined (a.of c) g, a.other) := by
    conv_lhs => rw [e]
    rw [List.map_map]; rfl
  have size : (a.of c).length = a.gens.length := List.length_map ..
  have h := h (look D χ (a.of c)) (List.mem_range.2 (size ▸ look_lt (D := D) χ (a.of c)))
  have here : hits (oddIn D χ) (c.map Prod.swap) = a.odd (look D χ (a.of c)) * a.share := by
    conv_lhs => rw [e]
    exact hits_is ..
  rw [hits_less, e', hits_is, here]
  generalize a.odd (look D χ (a.of c)) = n at h
  have one : (n * a.other * L : ℚ) ≤ n * a.share * L' := by exact_mod_cast h.1
  have two : (n * a.share * L' + n * a.other * L : ℚ) ≤ L * L' := by exact_mod_cast h.2
  have one : (n * a.other : ℚ) * (L' : ℚ)⁻¹ ≤ n * a.share * (L : ℚ)⁻¹ := by
    rw [← div_eq_mul_inv, ← div_eq_mul_inv, div_le_div_iff₀ L₀' L₀]; exact one
  have two : (n * a.share : ℚ) * (L : ℚ)⁻¹ + n * a.other * (L' : ℚ)⁻¹ ≤ 1 := by
    rw [← div_eq_mul_inv, ← div_eq_mul_inv, div_add_div _ _ L₀.ne' L₀'.ne', div_le_one (by positivity)]; linarith
  rw [abs_le]
  push_cast
  constructor <;> linarith
end OnePlace

/-- The same places with less noise, if each of them is of one of these kinds -/
def lessNoise (kinds : List OnePlace) (W : Shares) : Option Shares := W.mapM fun c => (kinds.find? (·.is c)).map (·.less c)

theorem lessNoise_under {L L' : ℕ} {kinds : List OnePlace} (fits : kinds.all (·.fits L L') = true) (D : ℕ) : ∀ {W W' : Shares}, lessNoise kinds W = some W' → List.Forall₂ (Under D ((L : ℚ)⁻¹) ((L' : ℚ)⁻¹)) W W'
  | [], W', h => by obtain rfl : [] = W' := by simpa [lessNoise] using h
                    exact .nil
  | c :: W, W', h => by
    simp only [lessNoise, List.mapM_cons, Option.bind_eq_bind, Option.pure_def, Option.bind_eq_some_iff, Option.map_eq_some_iff, Option.some.injEq] at h
    obtain ⟨_, ⟨a, found, rfl⟩, r, rest, rfl⟩ := h
    exact .cons (OnePlace.under (List.all_eq_true.1 fits a (List.mem_of_find?_eq_some found)) (List.find?_some (p := fun a : OnePlace => a.is c) found) D) (lessNoise_under fits D rest)

/-- The places of the noise at `p = 1` and those with less noise, in units of 1/15 and 1/120: 15 errors on two qubits, 3 on one, and a result that is flipped -/
def atOne : List OnePlace := [
  ⟨[3, 11, 0, 2], [[2], [2, 3], [3], [0], [0, 2], [0, 2, 3], [0, 3], [0, 1], [0, 1, 2], [0, 1, 2, 3], [0, 1, 3], [1], [1, 2], [1, 2, 3], [1, 3]], 1, 7⟩,
  ⟨[0, 2], [[0], [0, 1], [1]], 5, 20⟩, ⟨[0], [[0]], 15, 0⟩]
#guard atOne.all (·.fits 15 120)

/-- **H-one**: an upper end for a run at `p = 1`, by the kernel -/
theorem H_run_one {D L L' s t w y : ℕ} {R W' : Shares} {k : Bool × ℕ} {kinds : List OnePlace} {steps : List Spectrum.Step} {ms : List ℕ} (fits : kinds.all (·.fits L L') = true) (less : lessNoise kinds (runTable D R k) = some W')
    (places : matched W' steps ms = true) (numbers : (Nat.blt (Nat.add s t) w && Nat.ble s t && Nat.blt 0 t && Nat.blt 0 L' && fitsAll (D * k.2) L' t steps 0) = true)
    (value : Leads w t steps 0 (2 ^ s) 0 y) {q : ℕ × ℕ} (le : Nat.ble (Nat.mul (Nat.add y (Nat.mul 2 steps.length)) (Nat.pow 10 q.2)) (Nat.mul q.1 (Nat.pow 2 s)) = true) :
    RoundMeans.P D R (1 / L) k ≤ (q.1 / 10 ^ q.2 : ℚ) := by
  have cast (L : ℕ) (W : Shares) : likely (quiet (D * k.2)) (1 / L : ℝ) W 0 = ((likely (quiet (D * k.2)) ((L : ℚ)⁻¹) W 0 : ℚ) : ℝ) := by
    have := likely_map (Rat.castHom ℝ) (quiet (D * k.2)) ((L : ℚ)⁻¹) W 0
    simp only [map_inv₀, map_natCast, eq_ratCast] at this
    rw [one_div, ← this]
  have under := likely_under (lessNoise_under fits (D * k.2) less)
  rw [P_table, cast]
  refine ((Rat.cast_le (K := ℝ)).2 under).trans ?_
  rw [← cast]
  refine (zeros_at places numbers value).trans ?_
  push_cast
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  exact_mod_cast Nat.le_of_ble_eq_true le
end LogicalQ
