import LogicalQ.Curve
import LogicalQ.StepsNear
/-!
# The rate of a program is a curve

A table says for every source of errors which bits its errors flip, and each of its rates is a whole number times `u`.  Here `u` is `p/L` for a real number `p`.  The table is found
once, and `p` is only a name in it.  So a check of the table is about all values of `p`.

* `Model.told_at`: every event of a program with noise has the probability `W.mean u`, for each value of the parameters.  `Shares.mean_likely`: this is `likely`, so all rules of
  `Curve.lean` are about programs, too (`Shares.curve`).
* `Shares.most`, `Shares.least`: `count j` is the sum over the cases with exactly `j` errors, without `u`.  The probability is at most `∑ count j · u^j` for `j < m`, and all cases with `m` errors or
  more.  And it is at least the same sum times the probability of no error.
* `Shares.dense`: a bound for all fractions `a/b`, as the theorems of LerProof have it, is one for all real numbers.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerCore.Clifford (Op Product)
open Finset (range)
open Curves (rate likely noError counts later)

/-! ## The probability for every `u` -/

/-- The rows as `weight` reads them, if each error has its number times `u` as its probability. -/
noncomputable def Shares.at (W : Shares) (u : ℝ) : List (ℝ × List (ℕ × ℝ)) := W.map fun r => (1 - rate r * u, r.map fun x => (x.1, x.2 * u))

/-- **The mean of `g`** at what is flipped, if `v` is flipped already. -/
noncomputable def Shares.mean (u : ℝ) : Shares → (ℕ → ℝ) → ℕ → ℝ
  | [], g, v => g v
  | r :: W, g, v => (1 - rate r * u) * mean u W g v + (r.map fun x => x.2 * u * mean u W g (v ^^^ x.1)).sum

theorem list_swap {A : Type*} (l : List A) (s : Finset ℕ) (f : A → ℕ → ℝ) : ∑ v ∈ s, (l.map fun a => f a v).sum = (l.map fun a => ∑ v ∈ s, f a v).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp only [List.map_cons, List.sum_cons, Finset.sum_add_distrib, ih]

theorem Shares.mean_weight {N : ℕ} (u : ℝ) (g : ℕ → ℝ) {W : Shares} (small : ∀ r ∈ W, ∀ x ∈ r, x.1 < 2 ^ N) {w : ℕ} (hw : w < 2 ^ N) :
    ∑ v ∈ range (2 ^ N), g v * weight (W.at u) (v ^^^ w) = W.mean u g w := by
  induction W generalizing w with
  | nil =>
    have zero : ∀ v : ℕ, v ^^^ w = 0 ↔ v = w := fun v =>
      ⟨fun h => by rw [← Nat.xor_zero v, ← Nat.xor_self w, ← Nat.xor_assoc, h, Nat.zero_xor], fun h => by rw [h, Nat.xor_self]⟩
    simp only [Shares.at, List.map_nil, weight, zero, mul_ite, mul_one, mul_zero, Shares.mean]
    rw [Finset.sum_ite_eq' _ _ g, if_pos (Finset.mem_range.2 hw)]
  | cons r W ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at small
    have ih := fun {w} => @ih small.2 w
    simp only [Shares.at] at ih
    simp only [Shares.at, List.map_cons, weight, Shares.mean, List.map_map, Function.comp_def, mul_add, Finset.sum_add_distrib, ← List.sum_map_mul_left]
    rw [list_swap]
    congr 1
    · rw [← ih hw, Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
    · refine congrArg List.sum (List.map_congr_left fun x hx => ?_)
      rw [← ih (Nat.xor_lt_two_pow hw (small.1 x hx)), Finset.mul_sum]
      exact Finset.sum_congr rfl fun v _ => by rw [Nat.xor_assoc]; ring

/-- The rates of a table are these numbers, for every real `t` up to `α/β`. -/
theorem sharesOf_at {T : List Fault} {N : ℕ} {names : Terms} {L m α β : ℕ} {W : Shares} (is : sharesOf T N names L m α β = some W) {V : Values} {t : ℝ}
    (hn : names.Right V t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) :
    (∀ r ∈ T, ∀ x ∈ r.sets, x.1 < 2 ^ N) ∧ (∀ r ∈ W, ∀ x ∈ r, x.1 < 2 ^ N) ∧ (∀ r ∈ T, r.Fine V) ∧ T.map (Fault.row V) = W.at (t / L) := by
  unfold sharesOf at is
  split_ifs at is with h
  obtain ⟨small, hL, hβ, i4⟩ := h
  obtain ⟨W', h2, rfl⟩ := Option.map_eq_some_iff.1 is
  obtain ⟨fine, rows⟩ := weights_right hn hL hβ i4 h0 h1 h2
  -- the first number of a row is the rest
  have rows' := congrArg (List.map fun r : ℝ × List (ℕ × ℝ) => (1 - (r.2.map (·.2)).sum, r.2)) rows
  simp only [List.map_map, Function.comp_def, Fault.row] at rows'
  refine ⟨small, ?_, fine, ?_⟩
  · have sets := congrArg (List.map fun r : ℝ × List (ℕ × ℝ) => r.2.map (·.1)) rows
    simp only [List.map_map, Function.comp_def, Fault.row] at sets
    intro r hr x hx
    obtain ⟨r', hr', rfl⟩ := List.mem_map.1 hr
    have : r'.2.map (·.1) ∈ T.map fun r => r.sets.map (·.1) := by rw [sets]; exact List.mem_map.2 ⟨r', hr', rfl⟩
    obtain ⟨u, hu, e⟩ := List.mem_map.1 this
    have : x.1 ∈ u.sets.map (·.1) := by rw [e]; exact List.mem_map_of_mem hx
    obtain ⟨y, hy, e⟩ := List.mem_map.1 this
    exact e ▸ small u hu y hy
  · refine Eq.trans ?_ (rows'.trans ?_)
    · rfl
    · simp only [Shares.at, List.map_map, Function.comp_def]
      refine List.map_congr_left fun r _ => Prod.ext ?_ rfl
      dsimp only
      rw [rate, Nat.cast_list_sum, List.map_map, List.sum_map_mul_right]; rfl

/-- **An event of a program with noise**, for one value of the parameters. -/
theorem Model.told_at {M : Model} {data : Data} {resting : List ℕ} {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy}
    {Ps : List Product} {A : Asked} {T : List Fault} {names : Terms} {L m α β : ℕ} {W : Shares} {t : ℝ} (φ : ℕ → ℕ → Bool)
    (hM : M.IsNoiseOf data resting circuit) (table : A.table n start given circuit Ps = some T)
    (quiet : ∀ c, steps given (clean circuit) = some c → A.Quiet n start c Ps)
    (is : sharesOf T (A.bits.length + A.parts.length) names L m α β = some W) {V : Values} (hV : data.Fits V)
    (hn : names.Right (M.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) :
    M.Ends resting n start given circuit V Ps (A.tells φ) .eq (W.mean (t / L) (fun v => if A.reads φ v then 1 else 0) 0) := by
  obtain ⟨small, small', fine, rows⟩ := sharesOf_at is hn h0 h1
  refine Model.ends_told hM table quiet small φ hV fine ?_
  rw [rows, ← Shares.mean_weight _ _ small' (Nat.two_pow_pos _)]
  exact Finset.sum_congr rfl fun v _ => by rw [Nat.xor_zero, ite_mul, one_mul, zero_mul]

/-! ## The cases with `j` errors -/

variable {u : ℝ} {g : ℕ → ℝ}

/-- **The cases with exactly `j` errors**: the sum of `g` at what they flip, each case with the product of its numbers.  There is no `u` in it. -/
def Shares.count {R : Type*} [Semiring R] : ℕ → Shares → (ℕ → R) → ℕ → R
  | 0, _, g, v => g v
  | _ + 1, [], _, _ => 0
  | j + 1, r :: W, g, v => count (j + 1) W g v + (r.map fun x => (x.2 : R) * count j W g (v ^^^ x.1)).sum

/-- With this probability nothing happens. -/
noncomputable def Shares.idle (W : Shares) (u : ℝ) : ℝ := (W.map fun r => 1 - rate r * u).prod

/-- For this `u` all numbers are probabilities. -/
def Shares.Fair (W : Shares) (u : ℝ) : Prop := 0 ≤ u ∧ ∀ r ∈ W, rate r * u ≤ 1

theorem Shares.Fair.tail {r : List (ℕ × ℕ)} {W : Shares} (h : Shares.Fair (r :: W) u) : Shares.Fair W u := ⟨h.1, fun r hr => h.2 r (.tail _ hr)⟩
theorem Shares.Fair.less {W : Shares} {u₀ : ℝ} (h : W.Fair u₀) (h0 : 0 ≤ u) (h1 : u ≤ u₀) : W.Fair u :=
  ⟨h0, fun r hr => (mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg _)).trans (h.2 r hr)⟩

theorem rate_sum (r : List (ℕ × ℕ)) (u : ℝ) : (r.map fun x => (x.2 : ℝ) * u).sum = rate r * u := by
  rw [List.sum_map_mul_right, rate, Nat.cast_list_sum, List.map_map]; rfl

theorem Shares.mean_mono {W : Shares} (fair : W.Fair u) {g h : ℕ → ℝ} (le : ∀ v, g v ≤ h v) (v : ℕ) : W.mean u g v ≤ W.mean u h v := by
  induction W generalizing v with
  | nil => exact le v
  | cons r W ih =>
    have ih := ih fair.tail
    refine add_le_add (mul_le_mul_of_nonneg_left (ih v) (by linarith [fair.2 r (.head _)])) (List.sum_le_sum fun x _ => ?_)
    exact mul_le_mul_of_nonneg_left (ih _) (mul_nonneg (Nat.cast_nonneg _) fair.1)

theorem Shares.mean_const {W : Shares} (c : ℝ) (v : ℕ) : W.mean u (fun _ => c) v = c := by
  induction W generalizing v with
  | nil => rfl
  | cons r W ih => simp only [mean, ih]; rw [List.sum_map_mul_right, rate_sum]; ring

theorem Shares.mean_nonneg {W : Shares} (fair : W.Fair u) (g₀ : ∀ v, 0 ≤ g v) (v : ℕ) : 0 ≤ W.mean u g v := by
  have := mean_mono fair (g := fun _ => 0) g₀ v; rwa [mean_const] at this

theorem Shares.mean_add {W : Shares} (g h : ℕ → ℝ) (v : ℕ) : W.mean u (fun v => g v + h v) v = W.mean u g v + W.mean u h v := by
  induction W generalizing v with
  | nil => rfl
  | cons r W ih =>
    simp only [mean, ih, mul_add, List.sum_map_add]; ring

/-- The other event has the rest. -/
theorem Shares.mean_not {W : Shares} (φ : ℕ → Prop) [DecidablePred φ] (v : ℕ) :
    W.mean u (fun v => if φ v then 1 else 0) v = 1 - W.mean u (fun v => if φ v then 0 else 1) v := by
  rw [eq_sub_iff_add_eq, ← mean_add]
  exact (congrFun (congrArg (mean u W) (funext fun v => by split_ifs <;> norm_num)) v).trans (mean_const 1 v)

theorem Shares.count_nonneg (g₀ : ∀ v, 0 ≤ g v) : ∀ (j : ℕ) (W : Shares) (v : ℕ), 0 ≤ W.count j g v
  | 0, _, v => by rw [count]; exact g₀ v
  | _ + 1, [], _ => by rw [count]
  | j + 1, r :: W, v => by
    rw [count]
    refine add_nonneg (count_nonneg g₀ (j + 1) W v) (List.sum_nonneg fun y hy => ?_)
    obtain ⟨x, _, rfl⟩ := List.mem_map.1 hy
    exact mul_nonneg (Nat.cast_nonneg _) (count_nonneg g₀ j W _)

/-- How often there are `j` errors does not depend on what is flipped already. -/
theorem Shares.count_one (j : ℕ) (W : Shares) (v : ℕ) : W.count j (fun _ => (1 : ℝ)) v = W.count j (fun _ => (1 : ℝ)) 0 := by
  induction W generalizing j v with
  | nil => cases j <;> rfl
  | cons r W ih =>
    cases j with
    | zero => rfl
    | succ j =>
      simp only [count, ih (j + 1) v]
      exact congrArg _ (congrArg List.sum (List.map_congr_left fun x _ => by rw [ih j (v ^^^ x.1), ih j (0 ^^^ x.1)]))

/-- **From above**: the cases with fewer than `m` errors, and all cases with `m` errors or more. -/
theorem Shares.most {W : Shares} (fair : W.Fair u) (g₀ : ∀ v, 0 ≤ g v) (g₁ : ∀ v, g v ≤ 1) (m v : ℕ) :
    W.mean u g v ≤ ∑ j ∈ range m, W.count j g v * u ^ j + W.count m (fun _ => (1 : ℝ)) 0 * u ^ m := by
  induction W generalizing m v with
  | nil =>
    cases m with
    | zero => simpa [mean, count] using g₁ v
    | succ m => rw [Finset.sum_range_succ']; simp [mean, count]
  | cons r W ih =>
    have ih := ih fair.tail
    cases m with
    | zero =>
      have := mean_mono fair (h := fun _ => 1) g₁ v
      rw [mean_const] at this
      simpa [count] using this
    | succ m =>
      have first : (1 - rate r * u) * mean u W g v ≤ mean u W g v :=
        mul_le_of_le_one_left (mean_nonneg fair.tail g₀ v) (by have := mul_nonneg (Nat.cast_nonneg (α := ℝ) (rate r)) fair.1; linarith)
      have each : (r.map fun x => x.2 * u * mean u W g (v ^^^ x.1)).sum ≤
          (r.map fun x => (x.2 : ℝ) * u * (∑ j ∈ range m, count j W g (v ^^^ x.1) * u ^ j + count m W (fun _ => (1 : ℝ)) 0 * u ^ m)).sum :=
        List.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (ih m _) (mul_nonneg (Nat.cast_nonneg _) fair.1)
      rw [mean]
      refine (add_le_add (first.trans (ih (m + 1) v)) each).trans (le_of_eq ?_)
      have split : (r.map fun x => (x.2 : ℝ) * u * (∑ j ∈ range m, count j W g (v ^^^ x.1) * u ^ j + count m W (fun _ => (1 : ℝ)) 0 * u ^ m)).sum =
          ∑ j ∈ range m, (r.map fun x => (x.2 : ℝ) * count j W g (v ^^^ x.1)).sum * u ^ (j + 1) +
            (r.map fun x => (x.2 : ℝ) * count m W (fun _ => (1 : ℝ)) (0 ^^^ x.1)).sum * u ^ (m + 1) := by
        simp only [← List.sum_map_mul_right]
        rw [list_swap, ← List.sum_map_add]
        refine congrArg List.sum (List.map_congr_left fun x _ => ?_)
        rw [count_one m W (0 ^^^ x.1), mul_add, Finset.mul_sum]
        congr 1
        · exact Finset.sum_congr rfl fun j _ => by ring
        · ring
      rw [split, Finset.sum_range_succ', Finset.sum_range_succ' (fun j => count j (r :: W) g v * u ^ j)]
      simp only [count, add_mul, Finset.sum_add_distrib]
      ring

theorem Shares.idle_nonneg {W : Shares} (fair : W.Fair u) : 0 ≤ W.idle u := List.prod_nonneg fun y hy => by
  obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hy; linarith [fair.2 r hr]

/-- Nothing happens at least this often. -/
theorem Shares.idle_le {W : Shares} (fair : W.Fair u) : 1 - (W.map rate).sum * u ≤ W.idle u := by
  induction W with
  | nil => simp [idle]
  | cons r W ih =>
    have ih := ih fair.tail
    have h1 := fair.2 r (.head _)
    have h0 : 0 ≤ rate r * u := mul_nonneg (Nat.cast_nonneg _) fair.1
    have hW : 0 ≤ ((W.map rate).sum : ℝ) * u := mul_nonneg (Nat.cast_nonneg _) fair.1
    have h2 := idle_nonneg fair.tail
    rw [show idle (r :: W) u = (1 - rate r * u) * idle W u from List.prod_cons, List.map_cons, List.sum_cons, Nat.cast_add, add_mul]
    nlinarith

theorem Shares.idle_one {W : Shares} (fair : W.Fair u) : W.idle u ≤ 1 := by
  induction W with
  | nil => simp [idle]
  | cons r W ih =>
    rw [idle, List.map_cons, List.prod_cons, ← idle]
    exact mul_le_one₀ (by linarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) (rate r)) fair.1]) (idle_nonneg fair.tail) (ih fair.tail)

/-! ## A program has a curve -/

/-- **The mean of an event is `likely`.** -/
theorem Shares.mean_likely (W : Shares) (u : ℝ) (E : ℕ → Bool) (v : ℕ) : W.mean u (fun v => if E v then 1 else 0) v = likely E u W v := by
  induction W generalizing v with
  | nil => rfl
  | cons r W ih =>
    simp only [mean, likely, ih]
    have : (r.map fun a => (a.2 : ℝ) * (likely E u W (v ^^^ a.1) - likely E u W v)).sum = (r.map fun a => (a.2 : ℝ) * likely E u W (v ^^^ a.1)).sum - rate r * likely E u W v := by
      clear ih
      induction r with
      | nil => simp [rate]
      | cons a r ih => rw [List.map_cons, List.sum_cons, ih, List.map_cons, List.sum_cons, show rate (a :: r) = a.2 + rate r from rfl]; push_cast; ring
    rw [this, mul_sub, ← List.sum_map_mul_left]
    have : (r.map fun x => (x.2 : ℝ) * u * likely E u W (v ^^^ x.1)) = r.map fun x => u * ((x.2 : ℝ) * likely E u W (v ^^^ x.1)) := List.map_congr_left fun _ _ => by ring
    rw [this]; ring

/-- **So every event of a program is a curve**, and `Curve.lower` and `Curve.upper` are about it. -/
theorem Shares.curve {W : Shares} {u₀ : ℝ} (E : ℕ → Bool) (h : ∀ r ∈ W, rate r * u₀ < 1) :
    Curves.Curve (fun u => W.mean u (fun v => if E v then 1 else 0) 0) (fun u => noError rate u W) id (fun k => counts E rate W 0 k) u₀ := by
  simp only [mean_likely]; exact Curves.Curve.of_places E fun r hr => ⟨le_rfl, h r hr⟩

/-- The cases with exactly `k` errors are a part of the number `N_k` of `Curve.lean`, which is about odds. -/
theorem Shares.count_le_counts (E : ℕ → Bool) : ∀ (k : ℕ) (W : Shares) (v : ℕ), W.count k (fun v => if E v then 1 else 0) v ≤ (counts E rate W v k : ℝ)
  | 0, [], v => by simp [count, counts]
  | 0, r :: W, v => by have := count_le_counts E 0 W v; simpa [count, counts, later] using this
  | _ + 1, [], _ => by simp [count, counts]
  | k + 1, r :: W, v => by
    rw [count, counts, later, Nat.cast_add]
    refine add_le_add (count_le_counts E (k + 1) W v) ?_
    push_cast
    refine le_trans ?_ (le_add_of_nonneg_left (by positivity))
    refine le_trans ?_ (le_add_of_nonneg_left (by positivity))
    rw [List.map_map]
    refine List.sum_le_sum fun x _ => ?_
    simp only [Function.comp_apply, Nat.cast_mul]
    exact mul_le_mul_of_nonneg_left (count_le_counts E k W _) (Nat.cast_nonneg _)

theorem Shares.idle_eq (W : Shares) (u : ℝ) : W.idle u = noError rate u W := rfl

/-- **From below**: the cases with fewer than `m` errors, while nothing happens at all other places. -/
theorem Shares.least {W : Shares} {u₀ : ℝ} (E : ℕ → Bool) (h : ∀ r ∈ W, rate r * u₀ < 1) (h0 : 0 ≤ u) (h1 : u ≤ u₀) (m : ℕ) :
    W.idle u * ∑ j ∈ range m, W.count j (fun v => if E v then 1 else 0) 0 * u ^ j ≤ W.mean u (fun v => if E v then 1 else 0) 0 :=
  (Shares.curve E h).lower (fun k _ => count_le_counts E k W 0) h0 h1

/-! ## From all fractions to all real numbers -/

/-- Each number of the table times `a`. -/
def Shares.times (a : ℕ) (W : Shares) : Shares := W.map (·.map fun x => (x.1, a * x.2))

theorem Shares.mean_continuous (W : Shares) (g : ℕ → ℝ) (v : ℕ) : Continuous fun u => W.mean u g v := by
  induction W generalizing v with
  | nil => exact continuous_const
  | cons r W ih =>
    refine ((continuous_const.sub (continuous_const.mul continuous_id)).mul (ih v)).add ?_
    exact continuous_list_sum _ fun x _ => (continuous_const.mul continuous_id).mul (ih _)

/-- For a fraction this is the mean of a circuit, as the theorems about circuits have it. -/
theorem Shares.mean_circuit {W : Shares} {D K a b : ℕ} (small : ∀ r ∈ W, ∀ x ∈ r, x.1 < 2 ^ (D + K)) (g : ℕ → ℕ → ℚ) :
    (((asCircuit b D K (W.times a)).expect g : ℚ) : ℝ) = W.mean ((a : ℝ) / b) (fun v => (g (v % 2 ^ D) (v / 2 ^ D) : ℝ)) 0 := by
  have small' : ∀ r ∈ W.times a, ∀ x ∈ r, x.1 < 2 ^ (D + K) := fun r hr x hx => by
    obtain ⟨r', hr', rfl⟩ := List.mem_map.1 hr
    obtain ⟨x', hx', rfl⟩ := List.mem_map.1 hx
    exact small r' hr' x' hx'
  rw [asCircuit_expect small', ← mean_weight _ _ small (Nat.two_pow_pos _), Rat.cast_sum]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [Rat.cast_mul, weight_cast, Nat.xor_zero]
  congr 2
  simp only [Shares.rows, Shares.times, Shares.at, List.map_map, Function.comp_def]
  refine List.map_congr_left fun r _ => Prod.ext ?_ ?_
  · have : (r.map fun x : ℕ × ℕ => ((a * x.2 : ℕ) : ℚ) / b).sum = rate r * (a / b) := by
      simp only [Nat.cast_mul, mul_comm (a : ℚ), mul_div_assoc]
      rw [List.sum_map_mul_right, rate, Nat.cast_list_sum, List.map_map]; rfl
    dsimp only
    rw [this]; push_cast; ring
  · exact List.map_congr_left fun x _ => Prod.ext rfl (by push_cast; ring)

/-- **From all fractions `a/b` up to `u₀` to all real numbers up to `u₀`.** -/
theorem Shares.dense {W : Shares} {u₀ : ℝ} (pos : 0 < u₀) {G : ℝ → ℝ} (hG : Continuous G) {v : ℕ}
    (every : ∀ a b : ℕ, 0 < b → (a : ℝ) / b ≤ u₀ → W.mean ((a : ℝ) / b) g v ≤ G (a / b)) (h0 : 0 ≤ u) (h1 : u ≤ u₀) : W.mean u g v ≤ G u := by
  have closed : IsClosed {x : ℝ | W.mean x g v ≤ G x} := isClosed_le (mean_continuous W g v) hG
  have part : Set.Ioo 0 u₀ ∩ Set.range ((↑) : ℚ → ℝ) ⊆ {x : ℝ | W.mean x g v ≤ G x} := by
    rintro _ ⟨⟨h2, h3⟩, q, rfl⟩
    have q₀ : 0 < q := by exact_mod_cast h2
    have e : ((q.num.toNat : ℕ) : ℝ) / (q.den : ℕ) = q := by
      have : ((q.num.toNat : ℕ) : ℤ) = q.num := Int.toNat_of_nonneg (Rat.num_nonneg.2 q₀.le)
      have : ((q.num.toNat : ℕ) : ℝ) = q.num := by exact_mod_cast this
      rw [this]; exact_mod_cast q.num_div_den
    have := every q.num.toNat q.den q.den_pos (e.le.trans h3.le)
    rwa [e] at this
  have all := closed.closure_subset_iff.2 part
  have dense : Set.Ioo 0 u₀ ⊆ closure (Set.Ioo 0 u₀ ∩ Set.range ((↑) : ℚ → ℝ)) := Rat.denseRange_cast.open_subset_closure_inter isOpen_Ioo
  have := closure_mono dense
  rw [closure_closure, closure_Ioo pos.ne] at this
  exact all (this ⟨h0, h1⟩)

end LogicalQ.Noise
