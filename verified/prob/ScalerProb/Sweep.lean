import ScalerProb.Estimators

/-!
# T7 for whole sweeps

`_sweep` in `src/scalerqec/rare/ladder.py` carries "islands" of failing lists of fault events from long to short lengths. At
every length it changes the lists at random, gives each of them some children by deleting entries, gives the children random
weights, multiplies the number `ratio` of the island by their mean weight, and picks the new lists among the children, in
proportion to the weights. The lists of an island have common ancestors, so they depend on each other. Nevertheless the mean of
`ratio` at length `n` is exactly `f n / f top`, for any number of lists, and however little the random changes do. The one
assumption is that every failing list has an insertion that leads to a failing list.

The proof is an invariant of the loop, `Fair`. It holds at the start (`Fair.start`), one pass of the loop preserves it
(`sweep_pass`), and it contains the claim (`Fair.mean_ratio`). The program also estimates `f` for lengths between two steps;
`Fair.between` says under which condition this is right. Not part of this file: the program multiplies the mean of `ratio` by an
estimate of `f top`, from the number of lists that it had to try until enough of them failed.
-/

namespace ScalerProb

open Finset
open scoped ENNReal

variable {α β γ ζ Ω Ω' Ω₀ Ω₁ Ω₂ Ω₃ : Type*}

/-! ### Means -/

/-- The mean of a function `f ≥ 0`. -/
noncomputable def expect (P : PMF α) (f : α → ℝ≥0∞) : ℝ≥0∞ := ∑' a, P a * f a

theorem expect_bind (P : PMF α) (K : α → PMF β) (f : β → ℝ≥0∞) :
    expect (P.bind K) f = expect P fun a => expect (K a) f := by
  simp only [expect, PMF.bind_apply, ← ENNReal.tsum_mul_right, ← ENNReal.tsum_mul_left, mul_assoc]
  exact ENNReal.tsum_comm

theorem expect_map (P : PMF α) (h : α → β) (f : β → ℝ≥0∞) : expect (P.map h) f = expect P fun a => f (h a) := by
  classical
  have h1 : ∀ a, expect (PMF.pure (h a)) f = f (h a) := fun a => by
    rw [expect, tsum_eq_single (h a) fun b hb => by simp [hb]]
    simp
  simp only [PMF.map, expect_bind, Function.comp_apply, h1]

theorem expect_const (P : PMF α) (c : ℝ≥0∞) : expect P (fun _ => c) = c := by
  rw [expect, ENNReal.tsum_mul_right, P.tsum_coe, one_mul]

theorem expect_mul_left (P : PMF α) (c : ℝ≥0∞) (f : α → ℝ≥0∞) : expect P (fun a => c * f a) = c * expect P f := by
  simp only [expect, mul_left_comm _ c, ENNReal.tsum_mul_left]

theorem expect_sum {ι : Type*} (s : Finset ι) (P : PMF α) (f : ι → α → ℝ≥0∞) :
    expect P (fun a => ∑ i ∈ s, f i a) = ∑ i ∈ s, expect P (f i) := by
  simp only [expect, mul_sum]
  exact Summable.tsum_finsetSum fun _ _ => ENNReal.summable

theorem expect_congr (P : PMF α) {f g : α → ℝ≥0∞} (h : ∀ a ∈ P.support, f a = g a) : expect P f = expect P g :=
  tsum_congr fun a => by
    by_cases h0 : P a = 0
    · rw [h0, zero_mul, zero_mul]
    · rw [h a ((P.mem_support_iff a).2 h0)]

/-- The law of one member of an independent family. -/
theorem indep_marginal {ι : Type*} [Fintype ι] (p : ι → PMF α) (i : ι) : (indep p).map (fun x => x i) = p i := by
  classical
  ext a
  have h : ∀ x : ι → α, (if a = x i then indep p x else 0) =
      ∏ j, if j = i then (if a = x j then p j (x j) else 0) else p j (x j) := fun x => by
    split_ifs with ha
    · refine prod_congr rfl fun j _ => ?_
      by_cases hj : j = i
      · subst hj; rw [if_pos rfl, if_pos ha]
      · rw [if_neg hj]
    · exact (prod_eq_zero (mem_univ i) (by rw [if_pos rfl, if_neg ha])).symm
  rw [PMF.map_apply]
  simp only [h]
  rw [tsum_prod fun j b => if j = i then (if a = b then p j b else 0) else p j b, prod_eq_single i]
  · simp only [if_pos]
    rw [tsum_eq_single a fun b hb => if_neg hb.symm, if_pos rfl]
  · intro j _ hj
    simp only [if_neg hj, PMF.tsum_coe]
  · exact fun h => absurd (mem_univ i) h

/-! ### The invariant -/

/-- An island: `N` lists (`size` in the program), and the estimate `ratio` of `f n / f top` that it has collected. -/
structure Island (N : ℕ) (β : Type*) where
  ratio : ℝ≥0∞
  list : Fin N → β

variable {N : ℕ} {I : PMF Ω} {next : Ω → PMF Ω'}

/-- The invariant of the loop. `ω` with the law `I` is the state of the program: all islands, and all random choices up to now.
We look at one island, `mine ω`. `P` is the law of a random list, `F` the set of the failing lists, and `f0` is `f top`. The island
is *fair* if for every function `g ≥ 0` of a list, `ratio` times the mean of `g` over the `N` lists has the mean
`∑ P s * g s / f0`, a sum over all failing lists `s`. -/
def Fair (I : PMF Ω) (mine : Ω → Island N β) (P : PMF β) (F : Set β) (f0 : ℝ≥0∞) : Prop :=
  ∀ g : β → ℝ≥0∞, expect I (fun ω => (mine ω).ratio * ∑ i, g ((mine ω).list i)) = N * ((∑' s, F.indicator P s * g s) / f0)

/-- What the invariant is good for: the mean of `ratio` is `f n / f top`. -/
theorem Fair.mean_ratio {mine : Ω → Island N β} {P : PMF β} {F : Set β} {f0 : ℝ≥0∞} (h : Fair I mine P F f0) (hN : N ≠ 0) :
    expect I (fun ω => (mine ω).ratio) = P.toOuterMeasure F / f0 := by
  have h1 := h fun _ => 1
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one, ← PMF.toOuterMeasure_apply] at h1
  rw [show (fun ω => (mine ω).ratio * (N : ℝ≥0∞)) = fun ω => N * (mine ω).ratio from funext fun ω => mul_comm _ _,
    expect_mul_left] at h1
  exact (ENNReal.mul_right_inj (by exact_mod_cast hN) (ENNReal.natCast_ne_top N)).1 h1

/-- The start, `_start`: every list is a random failing list of length `top` (for example, they are independent:
`indep_marginal`), and `ratio` is 1. -/
theorem Fair.start {mine : Ω → Island N β} {P : PMF β} {F : Set β} (hF : ∃ s ∈ F, s ∈ P.support)
    (ratio : ∀ ω, (mine ω).ratio = 1) (list : ∀ i, I.map (fun ω => (mine ω).list i) = P.filter F hF) :
    Fair I mine P F (P.toOuterMeasure F) := by
  intro g
  have h : ∀ i, expect I (fun ω => g ((mine ω).list i)) = (∑' s, F.indicator P s * g s) / P.toOuterMeasure F := fun i => by
    rw [← expect_map I (fun ω => (mine ω).list i), list i, expect, ENNReal.div_eq_inv_mul, ← ENNReal.tsum_mul_left]
    refine tsum_congr fun s => ?_
    rw [PMF.filter_apply, ← PMF.toOuterMeasure_apply]; ring
  simp only [ratio, one_mul, expect_sum, h, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]

/-! ### Changes at one length -/

/-- A step of the program, from the state `ω` to a random state with the law `next ω`, in which every list of our island makes the
random move `K`, and goes back if the result does not fail: `x = np.where(fails(y, s)[:, None], y, x)`. The moves of the lists
may depend on each other. (An island with `ratio = 0` is dead: it has no lists any more, and nothing is asked of them.) -/
structure Changes (next : Ω → PMF Ω') (mine : Ω → Island N β) (mine' : Ω' → Island N β) (K : β → PMF β) (F : Set β)
    [DecidablePred (· ∈ F)] : Prop where
  ratio : ∀ ω, ∀ ω' ∈ (next ω).support, (mine' ω').ratio = (mine ω).ratio
  list : ∀ ω, (mine ω).ratio ≠ 0 → ∀ i, (next ω).map (fun ω' => (mine' ω').list i) =
    (K ((mine ω).list i)).map fun t => if t ∈ F then t else (mine ω).list i

/-- A move that is the reverse of itself, and that is undone if its result does not fail, keeps the law of a random failing
list. -/
theorem Reversed.undo {P : PMF β} {K : β → PMF β} (h : Reversed P K P K) {F : Set β} [DecidablePred (· ∈ F)] (g : β → ℝ≥0∞) :
    ∑' s, F.indicator P s * expect ((K s).map fun t => if t ∈ F then t else s) g = ∑' s, F.indicator P s * g s := by
  classical
  have key : ∀ s t, t ≠ s → ((K s).map fun t => if t ∈ F then t else s) t = if t ∈ F then K s t else 0 := fun s t hts => by
    rw [PMF.map_apply]
    split_ifs with ht
    · rw [tsum_eq_single t, if_pos ht, if_pos rfl]
      intro t' ht'
      refine if_neg fun h => ?_
      split_ifs at h
      exacts [ht' h.symm, hts h]
    · refine ENNReal.tsum_eq_zero.2 fun t' => if_neg fun h => ?_
      split_ifs at h with h1
      exacts [ht (h ▸ h1), hts h]
  have sym : ∀ s t, F.indicator P s * ((K s).map fun t => if t ∈ F then t else s) t =
      F.indicator P t * ((K t).map fun s => if s ∈ F then s else t) s := fun s t => by
    by_cases hst : t = s
    · rw [hst]
    · rw [key s t hst, key t s (Ne.symm hst)]
      by_cases hs : s ∈ F <;> by_cases ht : t ∈ F <;> simp [hs, ht, h s t]
  simp only [expect, ← ENNReal.tsum_mul_left]
  rw [ENNReal.tsum_comm]
  refine tsum_congr fun t => ?_
  simp only [← mul_assoc, sym _ t, ENNReal.tsum_mul_right, ENNReal.tsum_mul_left, PMF.tsum_coe, mul_one]

theorem Fair.change {mine : Ω → Island N β} {mine' : Ω' → Island N β} {P : PMF β} {F : Set β} [DecidablePred (· ∈ F)]
    {f0 : ℝ≥0∞} (h : Fair I mine P F f0) {K : β → PMF β} (hK : Reversed P K P K) (hnext : Changes next mine mine' K F) :
    Fair (I.bind next) mine' P F f0 := by
  intro g
  have h1 : ∀ ω, expect (next ω) (fun ω' => (mine' ω').ratio * ∑ i, g ((mine' ω').list i)) =
      (mine ω).ratio * ∑ i, expect ((K ((mine ω).list i)).map fun t => if t ∈ F then t else (mine ω).list i) g := fun ω => by
    rw [expect_congr (g := fun ω' => (mine ω).ratio * ∑ i, g ((mine' ω').list i)) _
      fun ω' hω' => by rw [hnext.ratio ω ω' hω'], expect_mul_left, expect_sum]
    by_cases h0 : (mine ω).ratio = 0
    · rw [h0, zero_mul, zero_mul]
    · simp only [← hnext.list ω h0, expect_map]
  rw [expect_bind]
  simp only [h1]
  rw [h fun s => expect ((K s).map fun t => if t ∈ F then t else s) g, hK.undo]

/-! ### The step to a shorter length -/

/-- The random choices in the step of an island with the lists `x` to a shorter length, with `C` children for every list. `D x` is
the law of a child of `x`, and `w` the mean weight of a child. Different children and their weights may depend on each other. -/
structure Step (x : Fin N → γ) (C : ℕ) (D : γ → PMF β) (w : β → ℝ≥0∞) where
  /-- all children: `_delete` -/
  children : PMF (Fin N × Fin C → β)
  /-- their weights: `weigh` -/
  weigh : (Fin N × Fin C → β) → PMF (Fin N × Fin C → ℕ)
  /-- the children that become the new lists: `resample` -/
  pick : (Fin N × Fin C → ℕ) → PMF (Fin N → Fin N × Fin C)
  children_law : ∀ i c, children.map (fun y => y (i, c)) = D (x i)
  weigh_mean : ∀ y j, expect (weigh y) (fun v => (v j : ℝ≥0∞)) = w (y j)
  /-- The mean number of times that child `j` is picked is `N · v j / Σ v`. (If all weights are 0, nothing is asked.) Systematic
  resampling has this property if its random offset is uniform; that of the program is a multiple of `2⁻⁵³`. -/
  pick_mean : ∀ v j, (∑ i, (pick v).map (fun p => p i) j) * ((∑ k, v k : ℕ) : ℝ≥0∞) = N * v j

variable {C : ℕ} {D : γ → PMF β} {w : β → ℝ≥0∞} {x : Fin N → γ}

/-- The new island: `ratio` is multiplied by the mean weight of the `N · C` children. -/
noncomputable def Step.law (T : Step x C D w) (ratio : ℝ≥0∞) : PMF (Island N β) :=
  T.children.bind fun y => (T.weigh y).bind fun v => (T.pick v).map fun p =>
    ⟨ratio * (((∑ j, v j : ℕ) : ℝ≥0∞) / (N * C)), fun i => y (p i)⟩

theorem Step.mean (T : Step x C D w) (hN : N ≠ 0) (hC : C ≠ 0) (ratio : ℝ≥0∞) (g : β → ℝ≥0∞) :
    expect (T.law ratio) (fun s => s.ratio * ∑ i, g (s.list i)) = ratio * ∑ i, expect (D (x i)) fun y => w y * g y := by
  have h0 : (N : ℝ≥0∞) * C ≠ 0 := by exact_mod_cast mul_ne_zero hN hC
  have h1 : (N : ℝ≥0∞) * C ≠ ∞ := ENNReal.mul_ne_top (ENNReal.natCast_ne_top N) (ENNReal.natCast_ne_top C)
  have hpick : ∀ (y : Fin N × Fin C → β) (v : Fin N × Fin C → ℕ),
      ((∑ j, v j : ℕ) : ℝ≥0∞) * expect (T.pick v) (fun p => ∑ i, g (y (p i))) = N * ∑ j, v j * g (y j) := fun y v => by
    have h : ∀ i, expect (T.pick v) (fun p => g (y (p i))) = ∑ j, (T.pick v).map (fun p => p i) j * g (y j) := fun i => by
      rw [← expect_map (T.pick v) (fun p => p i) fun j => g (y j), expect, tsum_fintype]
    simp only [expect_sum, h]
    rw [sum_comm, mul_sum, mul_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [← sum_mul, ← mul_assoc, mul_comm _ (∑ i, _), T.pick_mean, mul_assoc]
  have h2 : ∀ (y : Fin N × Fin C → β) (v : Fin N × Fin C → ℕ), expect (T.pick v)
      (fun p => ratio * (((∑ j, v j : ℕ) : ℝ≥0∞) / (N * C)) * ∑ i, g (y (p i))) =
        ratio * (N * C : ℝ≥0∞)⁻¹ * N * ∑ j, g (y j) * v j := fun y v => by
    rw [expect_mul_left, div_eq_mul_inv]
    calc _ = ratio * (N * C : ℝ≥0∞)⁻¹ * (((∑ j, v j : ℕ) : ℝ≥0∞) * expect (T.pick v) fun p => ∑ i, g (y (p i))) := by ring
      _ = _ := by rw [hpick]; simp only [mul_comm (g _)]; ring
  have h3 : ∀ (i : Fin N) (c : Fin C), expect T.children (fun y => g (y (i, c)) * w (y (i, c))) =
      expect (D (x i)) fun y => w y * g y := fun i c => by
    rw [← T.children_law i c, expect_map]
    simp only [mul_comm]
  simp only [Step.law, expect_bind, expect_map, h2]
  simp only [expect_mul_left, expect_sum, T.weigh_mean, Fintype.sum_prod_type, h3, sum_const, card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  rw [← mul_sum]
  calc _ = ratio * ((N * C : ℝ≥0∞)⁻¹ * (N * C)) * ∑ i, expect (D (x i)) fun y => w y * g y := by ring
    _ = _ := by rw [ENNReal.inv_mul_cancel h0 h1, mul_one]

/-- A step of the program in which our island goes to a shorter length. The number `C` of children may depend on everything that
happened before. (In the program it depends on how many children survived at the last length, in all islands.) -/
structure Descends (next : Ω → PMF Ω') (mine : Ω → Island N γ) (mine' : Ω' → Island N β) (D : γ → PMF β) (w : β → ℝ≥0∞) :
    Prop where
  alive : ∀ ω, (mine ω).ratio ≠ 0 → ∃ C ≠ 0, ∃ T : Step (mine ω).list C D w, (next ω).map mine' = T.law (mine ω).ratio
  dead : ∀ ω, (mine ω).ratio = 0 → ∀ ω' ∈ (next ω).support, (mine' ω').ratio = 0

/-- The mean weight of a child `s`: 0 if it does not fail. If it fails, the weight is the number of times that the move `K` is
tried until the result fails, and its mean is `1 / a s`, where `a s` is the probability that the result fails. -/
noncomputable def meanWeight (K : β → PMF γ) (F : Set β) (G : Set γ) : β → ℝ≥0∞ :=
  F.indicator fun s => ((K s).toOuterMeasure G)⁻¹

variable {K : β → PMF γ} {P : PMF β} {Q : PMF γ} {F : Set β} {G : Set γ} {f0 : ℝ≥0∞} {mine : Ω → Island N γ}

/-- `Reversed.weights` without the normalisation: true also if no list of the shorter length fails. -/
theorem Reversed.mean_weight (h : Reversed P K Q D) (ha : ∀ s ∈ F, s ∈ P.support → (K s).toOuterMeasure G ≠ 0)
    (g : β → ℝ≥0∞) :
    ∑' t, G.indicator Q t * expect (D t) (fun s => meanWeight K F G s * g s) = ∑' s, F.indicator P s * g s := by
  classical
  simp only [expect, ← ENNReal.tsum_mul_left]
  rw [ENNReal.tsum_comm]
  refine tsum_congr fun s => ?_
  by_cases hs : s ∈ F
  · have h1 : ∀ t, G.indicator Q t * (D t s * (meanWeight K F G s * g s)) =
        meanWeight K F G s * g s * P s * G.indicator (K s) t := fun t => by
      by_cases ht : t ∈ G
      · rw [Set.indicator_of_mem ht, Set.indicator_of_mem ht, mul_assoc _ (P s), h]; ring
      · simp [ht]
    simp only [h1, ENNReal.tsum_mul_left, ← PMF.toOuterMeasure_apply]
    rw [meanWeight, Set.indicator_of_mem hs, Set.indicator_of_mem hs]
    by_cases h0 : P s = 0
    · simp [h0]
    · calc _ = ((K s).toOuterMeasure G)⁻¹ * (K s).toOuterMeasure G * (P s * g s) := by ring
        _ = _ := by rw [ENNReal.inv_mul_cancel (ha s hs ((P.mem_support_iff s).2 h0)) (toOuterMeasure_ne_top _ _), one_mul]
  · simp [meanWeight, hs]

/-- **The step to a shorter length** preserves the invariant, if insertions `K` and deletions `D` are the reverse of each other, and
if every failing list of the shorter length has an insertion that leads to a failing one. -/
theorem Fair.down {mine' : Ω' → Island N β} (h : Fair I mine Q G f0) (hN : N ≠ 0) (move : Reversed P K Q D)
    (ha : ∀ s ∈ F, s ∈ P.support → (K s).toOuterMeasure G ≠ 0) (step : Descends next mine mine' D (meanWeight K F G)) :
    Fair (I.bind next) mine' P F f0 := by
  intro g
  have h1 : ∀ ω, expect (next ω) (fun ω' => (mine' ω').ratio * ∑ i, g ((mine' ω').list i)) =
      (mine ω).ratio * ∑ i, expect (D ((mine ω).list i)) fun s => meanWeight K F G s * g s := fun ω => by
    by_cases h0 : (mine ω).ratio = 0
    · rw [expect_congr (g := fun _ => 0) _ fun ω' hω' => by rw [step.dead ω h0 ω' hω', zero_mul], expect_const, h0, zero_mul]
    · obtain ⟨C, hC, T, hT⟩ := step.alive ω h0
      rw [← T.mean hN hC, ← hT, expect_map]
  rw [expect_bind]
  simp only [h1]
  rw [h fun t => expect (D t) fun s => meanWeight K F G s * g s, move.mean_weight ha]

/-- **The lengths between two steps.** To estimate `f` for a length that the sweep jumps over, the program weighs children of
some of the lists only. Let `u i` be what list `i` adds to the mean weight: 0 if it is not looked at, and otherwise the weight
of its child divided by the number of lists that are looked at. If `u i` has the mean `w / N`, where `w` is the mean weight of a
child of list `i`, then `ratio` times the sum of the `u i` has the mean `f n / f top`. For a fixed number of lists this means
that all of them have the same chance to be looked at. No island may be left out: it would count as an estimate of 0. -/
theorem Fair.between (h : Fair I mine Q G f0) (hN : N ≠ 0) (move : Reversed P K Q D)
    (ha : ∀ s ∈ F, s ∈ P.support → (K s).toOuterMeasure G ≠ 0) {look : Ω → PMF (Fin N → ℝ≥0∞)}
    (hlook : ∀ ω, (mine ω).ratio ≠ 0 → ∀ i,
      expect (look ω) (fun u => u i) = (N : ℝ≥0∞)⁻¹ * expect (D ((mine ω).list i)) (meanWeight K F G)) :
    expect I (fun ω => expect (look ω) fun u => (mine ω).ratio * ∑ i, u i) = P.toOuterMeasure F / f0 := by
  have h1 : ∀ ω, expect (look ω) (fun u => (mine ω).ratio * ∑ i, u i) =
      (N : ℝ≥0∞)⁻¹ * ((mine ω).ratio * ∑ i, expect (D ((mine ω).list i)) fun s => meanWeight K F G s * 1) := fun ω => by
    rw [expect_mul_left, expect_sum]
    by_cases h0 : (mine ω).ratio = 0
    · rw [h0, zero_mul, zero_mul, mul_zero]
    · simp only [hlook ω h0, ← mul_sum, mul_one]
      exact mul_left_comm _ _ _
  simp only [h1]
  rw [expect_mul_left, h fun t => expect (D t) fun s => meanWeight K F G s * 1, move.mean_weight ha fun _ => 1, ← mul_assoc,
    ENNReal.inv_mul_cancel (by exact_mod_cast hN) (ENNReal.natCast_ne_top N), one_mul]
  simp only [mul_one, PMF.toOuterMeasure_apply]

/-! ### The moves of `ladder.py` -/

/-- `_replace` in `ladder.py`: a fresh event at a random place. -/
noncomputable def replaceRandom (q : PMF α) {n : ℕ} [NeZero n] (s : Fin n → α) : PMF (Fin n → α) :=
  (PMF.uniformOfFintype (Fin n)).bind fun i => q.map fun e => Function.update s i e

theorem reversed_replace (q : PMF α) (n : ℕ) [NeZero n] :
    Reversed (sequence q n) (replaceRandom q) (sequence q n) (replaceRandom q) := by
  classical
  have h1 : ∀ (s t : Fin n → α) (i : Fin n), (q.map fun e => Function.update s i e) t =
      if Function.update s i (t i) = t then q (t i) else 0 := fun s t i => by
    have h : ∀ e, t = Function.update s i e → t i = e := fun e h => by rw [h, Function.update_self]
    rw [PMF.map_apply]
    split_ifs with ht
    · rw [tsum_eq_single (t i), if_pos ht.symm]
      exact fun e he => if_neg fun h' => he (h e h').symm
    · exact ENNReal.tsum_eq_zero.2 fun e => if_neg fun h' => ht (by rw [h e h']; exact h'.symm)
  have h2 : ∀ (s : Fin n → α) (i : Fin n) (e : α),
      sequence q n (Function.update s i e) * q (s i) = sequence q n s * q e := fun s i e => by
    have h : ∀ j, q (Function.update s i e j) = Function.update (fun j => q (s j)) i (q e) j := fun j =>
      congrFun (Function.comp_update q s i e) j
    simp only [sequence, indep_apply, h]
    rw [prod_update_of_mem (mem_univ i), ← mul_prod_erase univ (fun j => q (s j)) (mem_univ i), sdiff_singleton_eq_erase]
    ring
  intro s t
  simp only [replaceRandom, PMF.bind_apply, h1, ← ENNReal.tsum_mul_left]
  refine tsum_congr fun i => ?_
  by_cases h : Function.update s i (t i) = t
  · have h' : Function.update t i (s i) = s := by rw [← h]; simp
    have h3 := h2 s i (t i)
    rw [h] at h3
    rw [if_pos h, if_pos h', mul_left_comm, ← h3, mul_left_comm]
  · have h' : ¬ Function.update t i (s i) = s := fun h' => h (by rw [← h']; simp)
    rw [if_neg h, if_neg h', mul_zero, mul_zero, mul_zero]

/-- `n` random events, and a random seed for what a decoder or a leakage model draws at random while it judges them. (If there is
no such thing, take `ζ = Unit`.) -/
noncomputable abbrev seeded (q : PMF α) (seed : PMF ζ) (n : ℕ) : PMF ((Fin n → α) × ζ) :=
  (sequence q n).bind fun s => seed.map fun z => (s, z)

/-- A new seed for the same events: `_seeds`. -/
theorem reversed_reseed (P : PMF β) (seed : PMF ζ) :
    Reversed (P.bind fun s => seed.map fun z => (s, z)) (fun x => seed.map fun z => (x.1, z))
      (P.bind fun s => seed.map fun z => (s, z)) (fun x => seed.map fun z => (x.1, z)) := by
  classical
  have h : ∀ (s t : β) (z : ζ), (seed.map fun z => (s, z)) (t, z) = if s = t then seed z else 0 := fun s t z => by
    rw [PMF.map_apply]
    split_ifs with hs
    · rw [tsum_eq_single z fun z' hz => by simp [hz.symm]]; simp [hs]
    · exact ENNReal.tsum_eq_zero.2 fun z' => if_neg fun h' => hs (Prod.mk.inj h').1.symm
  rintro ⟨s, z⟩ ⟨t, z'⟩
  rw [pair_apply, pair_apply, h, h]
  by_cases hst : s = t
  · rw [if_pos hst, if_pos hst.symm, hst]; ring
  · rw [if_neg hst, if_neg (Ne.symm hst), mul_zero, mul_zero]

variable (move : ∀ n, Fin (n + 1) → Equiv.Perm (Fin (n + 1)))

/-- **T7, one pass of the loop in `_sweep`**, from lists of length `n + k` to lists of length `n`: every list replaces a random
entry, and goes back if the result does not fail; it tries a new seed, and goes back if it does not fail with it; then `k`
entries are deleted, the children are weighed by `k` insertions, and the new lists are picked. `F` and `G` are the failing lists
of the two lengths, with their seeds. If the island was fair at length `n + k`, it is fair at length `n`. By induction from
`Fair.start`, the mean of `ratio` is `f n / f top` at every length that the sweep reaches (`Fair.mean_ratio`). -/
theorem sweep_pass (q : PMF α) (seed : PMF ζ) {n k : ℕ} [NeZero (n + k)] {F : Set ((Fin n → α) × ζ)}
    {G : Set ((Fin (n + k) → α) × ζ)} [DecidablePred (· ∈ G)] (hN : N ≠ 0) {I : PMF Ω₀}
    {mine₀ : Ω₀ → Island N ((Fin (n + k) → α) × ζ)} {mine₁ : Ω₁ → Island N ((Fin (n + k) → α) × ζ)}
    {mine₂ : Ω₂ → Island N ((Fin (n + k) → α) × ζ)} {mine₃ : Ω₃ → Island N ((Fin n → α) × ζ)}
    {next₀ : Ω₀ → PMF Ω₁} {next₁ : Ω₁ → PMF Ω₂} {next₂ : Ω₂ → PMF Ω₃}
    (fair : Fair I mine₀ (seeded q seed (n + k)) G f0)
    (replace : Changes next₀ mine₀ mine₁ (fun x => (replaceRandom q x.1).map fun t => (t, x.2)) G)
    (reseed : Changes next₁ mine₁ mine₂ (fun x => seed.map fun z => (x.1, z)) G)
    (down : Descends next₂ mine₂ mine₃ (fun y => (deleteMany move k y.1).map fun s => (s, y.2))
      (meanWeight (fun x => (insertMany move q k x.1).map fun t => (t, x.2)) F G))
    (ha : ∀ x ∈ F, x ∈ (seeded q seed n).support →
      ((insertMany move q k x.1).map fun t => (t, x.2)).toOuterMeasure G ≠ 0) :
    Fair (((I.bind next₀).bind next₁).bind next₂) mine₃ (seeded q seed n) F f0 :=
  ((fair.change ((reversed_replace q (n + k)).seed seed) replace).change (reversed_reseed _ seed) reseed).down hN
    ((reversed_many move q n k).seed seed) ha down

end ScalerProb
