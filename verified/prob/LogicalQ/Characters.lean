import LogicalQ.Places
/-!
# How likely it is that the errors flip nothing: a sum over all products of the outputs

Each error flips some of `N` outputs, and no two places know of each other.  For a set `χ` of outputs, the mean of `(−1)^(the outputs in χ that are flipped)` is a product
over the places:

    𝔼[ (−1)^(χ·T) ] = ∏ (1 − 2·ℙ[ the error at this place flips an odd number of the outputs in χ ])

Nothing is flipped if all these signs are +1, and in every other case half of them are −1.  So the probability that nothing is flipped is the mean over all `2^N` sets `χ`.
If each place has errors of the same rate, this is a polynomial with few terms, `Σ (how many χ are flipped by k of the errors)·(1 − 2p)ᵏ / 2^N`.  These numbers are those of the
words of a code, and this is the identity of MacWilliams.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Characters

/-- Do `χ` and `v` have an odd number of common bits among the first `N`? -/
def oddIn : ℕ → ℕ → ℕ → Bool
  | 0, _, _ => false
  | N + 1, χ, v => (χ.testBit N && v.testBit N) ^^ oddIn N χ v

theorem oddIn_xor (χ a b : ℕ) : ∀ N, oddIn N χ (a ^^^ b) = (oddIn N χ a ^^ oddIn N χ b)
  | 0 => rfl
  | N + 1 => by
    simp only [oddIn, oddIn_xor χ a b N, Nat.testBit_xor]
    cases χ.testBit N <;> cases a.testBit N <;> cases b.testBit N <;> cases oddIn N χ a <;> cases oddIn N χ b <;> rfl
theorem oddIn_zero (χ : ℕ) : ∀ N, oddIn N χ 0 = false
  | 0 => rfl
  | N + 1 => by simp [oddIn, oddIn_zero χ N]
theorem oddIn_congr {χ χ' v : ℕ} : ∀ {N : ℕ}, (∀ i < N, χ.testBit i = χ'.testBit i) → oddIn N χ v = oddIn N χ' v
  | 0, _ => rfl
  | N + 1, h => by rw [oddIn, oddIn, h N (Nat.lt_succ_self N), oddIn_congr fun i hi => h i (Nat.lt_succ_of_lt hi)]

/-- `(−1)^(χ·v)` -/
def sign (N χ v : ℕ) : ℝ := if oddIn N χ v then -1 else 1

theorem sign_xor (N χ a b : ℕ) : sign N χ (a ^^^ b) = sign N χ a * sign N χ b := by
  unfold sign; rw [oddIn_xor]; cases oddIn N χ a <;> cases oddIn N χ b <;> simp

/-- **All signs together**: their sum is `2^N` if `v` is 0, and otherwise 0. -/
theorem sum_sign (v : ℕ) : ∀ N, ∑ χ ∈ Finset.range (2 ^ N), sign N χ v = if v % 2 ^ N = 0 then 2 ^ N else 0
  | 0 => by simp [sign, oddIn, Nat.mod_one]
  | N + 1 => by
    have low : ∀ χ ∈ Finset.range (2 ^ N), sign (N + 1) χ v = sign N χ v := fun χ h => by
      unfold sign; rw [oddIn, Nat.testBit_lt_two_pow (Finset.mem_range.1 h)]; simp
    have high : ∀ χ ∈ Finset.range (2 ^ N), sign (N + 1) (2 ^ N + χ) v = (if v.testBit N then -1 else 1) * sign N χ v := fun χ h => by
      have h := Finset.mem_range.1 h
      unfold sign
      rw [oddIn, Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow h,
        oddIn_congr (χ' := χ) fun i hi => Nat.testBit_two_pow_add_gt hi χ]
      cases v.testBit N <;> cases oddIn N χ v <;> simp
    rw [pow_succ, mul_two, Finset.sum_range_add, Finset.sum_congr rfl low, Finset.sum_congr rfl high, ← Finset.mul_sum, sum_sign v N]
    have split : v % (2 ^ N + 2 ^ N) = v % 2 ^ N + 2 ^ N * (v.testBit N).toNat := by
      rw [← mul_two, ← pow_succ, Nat.mod_pow_succ, Nat.toNat_testBit]
    have pos := Nat.two_pow_pos N
    rw [split]
    cases v.testBit N <;> by_cases h : v % 2 ^ N = 0 <;> simp [h] <;> ring

/-- The mean of the sign over all errors is a product over the places. -/
theorem mean_sign (N χ : ℕ) : ∀ (W : Sources) (i : ℕ), ((everyError i W).map fun c => c.2 * sign N χ c.1.flips).sum =
    (W.map fun l => 1 - 2 * (l.map fun x => if oddIn N χ x.1 then x.2 else 0).sum).prod
  | [], i => by simp [everyError, sign, oddIn_zero]
  | l :: W, i => by
    have ih := mean_sign N χ W (i + 1)
    have one (x : (ℕ × ℝ) × ℕ) : ((everyError (i + 1) W).map fun c => x.1.2 * c.2 * sign N χ (c.1.add i x.2 x.1.1).flips).sum =
        x.1.2 * sign N χ x.1.1 * ((everyError (i + 1) W).map fun c => c.2 * sign N χ c.1.flips).sum := by
      rw [← List.sum_map_mul_left]
      refine congrArg _ (List.map_congr_left fun c _ => ?_)
      rw [Happened.add, sign_xor]; ring
    have parts : (l.map fun x => x.2 * sign N χ x.1).sum = (l.map (·.2)).sum - 2 * (l.map fun x => if oddIn N χ x.1 then x.2 else 0).sum := by
      induction l with
      | nil => simp
      | cons x l ih =>
        have one : x.2 * sign N χ x.1 = x.2 - 2 * if oddIn N χ x.1 then x.2 else 0 := by unfold sign; split_ifs <;> ring
        simp only [List.map_cons, List.sum_cons, ih, one]; ring
    rw [everyError, List.map_append, List.sum_append, List.map_map, List.map_flatMap, List.flatMap_def, List.sum_flatten, List.map_map, List.map_cons, List.prod_cons, ← ih]
    simp only [Function.comp_def, List.map_map, one]
    have rest : ((everyError (i + 1) W).map fun c => (1 - (l.map (·.2)).sum) * c.2 * sign N χ c.1.flips).sum =
        (1 - (l.map (·.2)).sum) * ((everyError (i + 1) W).map fun c => c.2 * sign N χ c.1.flips).sum := by
      rw [← List.sum_map_mul_left]; exact congrArg _ (List.map_congr_left fun c _ => by ring)
    have moved : (l.zipIdx.map fun x => x.1.2 * sign N χ x.1.1 * ((everyError (i + 1) W).map fun c => c.2 * sign N χ c.1.flips).sum).sum =
        (l.map fun x => x.2 * sign N χ x.1).sum * ((everyError (i + 1) W).map fun c => c.2 * sign N χ c.1.flips).sum := by
      rw [← List.sum_map_mul_right]
      conv_rhs => rw [← List.zipIdx_map_fst 0 l, List.map_map]
      rfl
    rw [rest, moved, parts]; ring

/-- **The probability that the errors flip none of the first `N` outputs** -/
theorem prob_zero (W : Sources) (N : ℕ) : ℙ W (fun T => T.flips % 2 ^ N = 0) =
    (∑ χ ∈ Finset.range (2 ^ N), (W.map fun l => 1 - 2 * (l.map fun x => if oddIn N χ x.1 then x.2 else 0).sum).prod) / 2 ^ N := by
  classical
  have pos : (2 : ℝ) ^ N ≠ 0 := by positivity
  rw [eq_div_iff pos]
  simp only [← mean_sign N _ W 0, ℙ]
  generalize everyError 0 W = C
  induction C with
  | nil => simp
  | cons c C ih =>
    simp only [List.map_cons, List.sum_cons, Finset.sum_add_distrib, ← ih, ← Finset.mul_sum, sum_sign]
    split_ifs <;> ring

/-! ## Errors with one rate -/

/-- How many of the errors `l` of a place flip an odd number of the outputs in `χ` -/
def oddOf (N χ : ℕ) (l : List ℕ) : ℕ := l.countP (oddIn N χ)
/-- **At how many places** an error flips an odd number of the outputs in `χ` -/
def flippedBy' (N χ : ℕ) (U : List (List ℕ)) : ℕ := U.countP fun l => oddOf N χ l ≠ 0
/-- **The kernel counts**: for `g.1` of the sets `χ` there are `g.2` such places, and at each of them these are `k` errors. -/
def tallied (N k : ℕ) (U : List (List ℕ)) (groups : List (ℕ × ℕ)) : Bool :=
  ((List.range (2 ^ N)).all fun χ => U.all fun l => let m := oddOf N χ l; m = 0 || m = k) &&
    ((List.range (2 ^ N)).map fun χ => flippedBy' N χ U).isPerm (groups.flatMap fun g => List.replicate g.1 g.2)

theorem prob_tallied {N k : ℕ} {U : List (List ℕ)} {groups : List (ℕ × ℕ)} (h : tallied N k U groups = true) (u : ℝ) :
    ℙ (same u U) (fun T => T.flips % 2 ^ N = 0) = (groups.map fun g => (g.1 : ℝ) * (1 - 2 * (k * u)) ^ g.2).sum / 2 ^ N := by
  rw [tallied, Bool.and_eq_true] at h
  obtain ⟨all, perm⟩ := h
  simp only [List.all_eq_true, Bool.or_eq_true, decide_eq_true_eq, List.mem_range] at all
  rw [prob_zero]
  congr 1
  have term : ∀ χ ∈ Finset.range (2 ^ N), ((same u U).map fun l => 1 - 2 * (l.map fun x => if oddIn N χ x.1 then x.2 else 0).sum).prod =
      (1 - 2 * (k * u)) ^ flippedBy' N χ U := fun χ hχ => by
    replace all := all χ (Finset.mem_range.1 hχ)
    clear perm hχ
    induction U with
    | nil => simp [same, flippedBy']
    | cons l U ih =>
      have ih := ih fun l hl => all l (List.mem_cons_of_mem _ hl)
      have first := all l List.mem_cons_self
      have sum : ((l.map fun v => (v, u)).map fun x => if oddIn N χ x.1 then x.2 else 0).sum = oddOf N χ l * u := by
        clear ih all first
        induction l with
        | nil => simp [oddOf]
        | cons v l ih =>
          simp only [List.map_cons, List.sum_cons, ih, oddOf, List.countP_cons]
          split_ifs <;> push_cast <;> ring
      show (1 - 2 * ((l.map fun v => (v, u)).map fun x => if oddIn N χ x.1 then x.2 else 0).sum) * _ = _
      rw [sum]
      refine (congrArg _ ih).trans ?_
      rw [flippedBy', flippedBy', List.countP_cons]
      rcases first with h | h
      · simp [h]
      · by_cases k₀ : k = 0
        · subst k₀; simp [h]
        · simp only [h, ne_eq, k₀, not_false_eq_true, decide_true, if_true, pow_succ]; ring
  rw [Finset.sum_congr rfl term]
  have move : ∑ χ ∈ Finset.range (2 ^ N), (1 - 2 * (k * u)) ^ flippedBy' N χ U =
      (((List.range (2 ^ N)).map fun χ => flippedBy' N χ U).map fun w => (1 - 2 * (k * u)) ^ w).sum := by
    rw [List.map_map]; rfl
  rw [move, ((List.isPerm_iff.1 perm).map _).sum_eq]
  clear perm all term move
  induction groups with
  | nil => simp
  | cons g l ih => rw [List.flatMap_cons, List.map_append, List.sum_append, ih, List.map_cons, List.sum_cons]; simp

end LogicalQ.Noise.Characters
