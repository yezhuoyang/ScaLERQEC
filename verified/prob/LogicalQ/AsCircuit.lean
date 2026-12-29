import LogicalQ.FinalState
import LerProof.Program
/-!
# The errors of a program, for the certificates of `certify`

`FinalState.lean` finds the probability of an event from a table: each row is one source of errors, at most one of its sets of outputs is flipped, and the
rows are independent.  The certificates of `certify` are about circuits.  `asCircuit` is a circuit with the same law: it has no gates, and every
source flips its outputs directly.  So a bound that is derived for it is one for the program (`Model.ends_certified`).

This page does not have to be read: Lean checks it, and nothing of it is in the theorem about the program.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerCore.Clifford (Op Product)
open LerProof (Circuit PauliFrame outcome oneOf parities invert)

/-- For every source of errors its sets of outputs, each with its probability as a multiple of `1 / den`.  At most one of them happens. -/
abbrev Shares := List (List (ℕ × ℕ))

/-- The numbers of the outputs in the set `v`. -/
def members (N v : ℕ) : List ℕ := (List.range N).filter v.testBit

/-- **The table as a circuit**: `D` outputs are the detectors, and then `K` are the observables.  Every output is a result, and errors flip results. -/
def asCircuit (den D K : ℕ) (T : Shares) : Circuit where
  den := den
  ops := T.map fun r => .noise (r.map fun x => ⟨x.2, [], [], members (D + K) x.1⟩)
  detectors := (List.range D).map ([·])
  observables := (List.range K).map fun k => [D + k]

/-- The rows as `weight` reads them: the probability that nothing happens, and then each set. -/
def Shares.rows (den : ℕ) (T : Shares) : List (ℚ × List (ℕ × ℚ)) :=
  T.map fun r => (1 - (r.map fun x => (x.2 : ℚ) / den).sum, r.map fun x => (x.1, (x.2 : ℚ) / den))

/-! ## What is flipped, as a number -/

theorem invert_eq (f : ℕ → Bool) {l : List ℕ} (h : l.Nodup) (i : ℕ) : invert f l i = (f i ^^ decide (i ∈ l)) := by
  induction l with
  | nil => simp [invert]
  | cons q l ih =>
    rw [List.nodup_cons] at h
    by_cases e : i = q
    · subst e; simp [invert, ih h.2, h.1]
    · simp [invert, ih h.2, e]

/-- The first `N` results as a number. -/
def word (N : ℕ) (m : ℕ → Bool) : ℕ := Nat.ofBits fun i : Fin N => m i

theorem word_lt (N : ℕ) (m : ℕ → Bool) : word N m < 2 ^ N := Nat.ofBits_lt_two_pow _

theorem word_hit {N v : ℕ} (hv : v < 2 ^ N) (m : ℕ → Bool) : word N (invert m (members N v)) = word N m ^^^ v := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [Nat.testBit_xor, word, word, Nat.testBit_ofBits, Nat.testBit_ofBits]
  by_cases h : i < N
  · simp [h, invert_eq m (List.nodup_range.filter _), members]
  · simp [h, Nat.testBit_lt_two_pow (hv.trans_le (Nat.pow_le_pow_right two_pos (not_lt.1 h)))]

theorem parities_bit (m : ℕ → Bool) (L : List (List ℕ)) (i : ℕ) :
    (parities m L).testBit i = (L[i]?.elim false fun l => l.foldr (fun i b => m i ^^ b) false) := by
  induction L generalizing i with
  | nil => simp [parities]
  | cons l L ih =>
    cases i with
    | zero => cases h : l.foldr (fun i b => m i ^^ b) false <;> simp [parities, h, Nat.testBit_zero, Nat.add_mod]
    | succ i =>
      rw [parities, Nat.testBit_succ, List.getElem?_cons_succ, ← ih]
      congr 1; split <;> omega

theorem parities_singles (m : ℕ → Bool) (a n : ℕ) : parities m ((List.range n).map fun k => [a + k]) = Nat.ofBits fun i : Fin n => m (a + i) := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [parities_bit, Nat.testBit_ofBits]
  by_cases h : i < n <;> simp [h]

/-! ## The law -/

theorem oneOf_eq (den : ℕ) (f : PauliFrame → ℚ) (s : PauliFrame) (l : List LerProof.Fault) (rest : ℚ) :
    oneOf den f s l rest = (rest - (l.map fun a => (a.p : ℚ) / den).sum) * f s + (l.map fun a => (a.p : ℚ) / den * f (s.hit a)).sum := by
  induction l generalizing rest with
  | nil => simp [oneOf]
  | cons a l ih => rw [oneOf, ih]; simp only [List.map_cons, List.sum_cons]; ring

private theorem swapped {A : Type*} (l : List A) (s : Finset ℕ) (f : A → ℕ → ℚ) :
    (l.map fun x => ∑ v ∈ s, f x v).sum = ∑ v ∈ s, (l.map fun x => f x v).sum := by
  induction l with
  | nil => simp
  | cons x l ih => simp only [List.map_cons, List.sum_cons, ih, Finset.sum_add_distrib]

/-- The mean of any function of the results is a sum over all sets of outputs. -/
theorem outcome_weight {den N : ℕ} (g : ℕ → ℚ) {T : Shares} (small : ∀ r ∈ T, ∀ x ∈ r, x.1 < 2 ^ N) (s : PauliFrame) :
    outcome den (fun s => g (word N s.m)) (T.map fun r => .noise (r.map fun x => ⟨x.2, [], [], members N x.1⟩)) s =
      ∑ v ∈ Finset.range (2 ^ N), g v * weight (T.rows den) (v ^^^ word N s.m) := by
  induction T generalizing s with
  | nil =>
    have zero : ∀ v w : ℕ, v ^^^ w = 0 ↔ v = w := fun v w =>
      ⟨fun h => by rw [← Nat.xor_zero v, ← Nat.xor_self w, ← Nat.xor_assoc, h, Nat.zero_xor], fun h => by rw [h, Nat.xor_self]⟩
    simp only [List.map_nil, outcome, Shares.rows, weight, zero, mul_ite, mul_one, mul_zero]
    rw [Finset.sum_ite_eq' _ _ g, if_pos (Finset.mem_range.2 (word_lt N _))]
  | cons r T ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at small
    have ih := ih small.2
    rw [List.map_cons, outcome, oneOf_eq]
    simp only [List.map_map, Function.comp_def, ih]
    have each : ∀ x ∈ r, (x.2 : ℚ) / den * ∑ v ∈ Finset.range (2 ^ N), g v * weight (Shares.rows den T) (v ^^^ word N (s.hit ⟨x.2, [], [], members N x.1⟩).m) =
        ∑ v ∈ Finset.range (2 ^ N), g v * ((x.2 : ℚ) / den * weight (Shares.rows den T) (v ^^^ word N s.m ^^^ x.1)) := fun x hx => by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun v _ => ?_
      rw [PauliFrame.hit, word_hit (small.1 x hx), ← Nat.xor_assoc]; ring
    rw [List.map_congr_left each, swapped, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [List.sum_map_mul_left]
    simp only [Shares.rows, List.map_cons, weight, List.map_map, Function.comp_def]
    ring

/-- **The circuit has the law of the table**: the mean of any function of the detectors and the observables. -/
theorem asCircuit_expect {den D K : ℕ} {T : Shares} (small : ∀ r ∈ T, ∀ x ∈ r, x.1 < 2 ^ (D + K)) (g : ℕ → ℕ → ℚ) :
    (asCircuit den D K T).expect g = ∑ v ∈ Finset.range (2 ^ (D + K)), g (v % 2 ^ D) (v / 2 ^ D) * weight (T.rows den) v := by
  have e : ∀ m : ℕ → Bool, parities m (asCircuit den D K T).detectors = word (D + K) m % 2 ^ D ∧ parities m (asCircuit den D K T).observables = word (D + K) m / 2 ^ D :=
    fun m => by
      obtain ⟨h1, h2⟩ := ofBits_split (D := D) (K := K) m
      have := parities_singles m 0 D
      simp only [Nat.zero_add] at this
      exact ⟨this.trans h1.symm, (parities_singles m D K).trans h2.symm⟩
  rw [Circuit.expect]
  simp only [e]
  have := outcome_weight (den := den) (fun v => g (v % 2 ^ D) (v / 2 ^ D)) small .none
  refine this.trans (Finset.sum_congr rfl fun v _ => ?_)
  rw [show word (D + K) PauliFrame.none.m = 0 from Nat.eq_of_testBit_eq fun i => by rw [word, Nat.testBit_ofBits]; simp [PauliFrame.none], Nat.xor_zero]

/-! ## From the program to the circuit -/

theorem weight_cast (T : List (ℚ × List (ℕ × ℚ))) (v : ℕ) :
    ((weight T v : ℚ) : ℝ) = weight (T.map fun r => ((r.1 : ℝ), r.2.map fun x => (x.1, (x.2 : ℝ)))) v := by
  induction T generalizing v with
  | nil => simp only [weight, List.map_nil]; split_ifs <;> simp
  | cons r T ih => simp only [weight, List.map_cons, List.map_map, Function.comp_def, Rat.cast_add, Rat.cast_mul, Rat.cast_list_sum, ih]

/-- The shares of a table: each rate is a multiple of `t / L`.  `none` if one is not, or if the numbers are no probabilities for `t ≤ α / β`. -/
def sharesOf (T : List Fault) (outputs : ℕ) (names : Terms) (L m α β : ℕ) : Option Shares :=
  if (∀ r ∈ T, ∀ x ∈ r.sets, x.1 < 2 ^ outputs) ∧ 0 < L ∧ 0 < β ∧ m * α ≤ β * L then (weights names L m α β T).map (·.map (·.2)) else none

theorem sharesOf_right {T : List Fault} {N : ℕ} {names : Terms} {L m α β den : ℕ} {W : Shares} (is : sharesOf T N names L m α β = some W) {V : Values} {t : ℝ}
    (hn : names.Right V t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) :
    (∀ r ∈ T, ∀ x ∈ r.sets, x.1 < 2 ^ N) ∧ (∀ r ∈ W, ∀ x ∈ r, x.1 < 2 ^ N) ∧ (∀ r ∈ T, r.Fine V) ∧
      T.map (Fault.row V) = (W.rows den).map fun r => ((r.1 : ℝ), r.2.map fun x => (x.1, (x.2 : ℝ))) := by
  unfold sharesOf at is
  split_ifs at is with h
  obtain ⟨small, hL, hβ, i4⟩ := h
  obtain ⟨W', h2, rfl⟩ := Option.map_eq_some_iff.1 is
  obtain ⟨fine, rows⟩ := weights_right hn hL hβ i4 h0 h1 h2
  have hL' : (L : ℝ) ≠ 0 := by exact_mod_cast hL.ne'
  have ht : t ≠ 0 := fun h => hL' (by rw [← unit, h, mul_zero])
  have share : t / L = 1 / den := by
    have : (den : ℝ) ≠ 0 := fun h => hL' (by rw [← unit, h, zero_mul])
    rw [← unit]; field_simp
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
    · simp only [Shares.rows, List.map_map, Function.comp_def, share]
      refine List.map_congr_left fun r _ => ?_
      refine Prod.ext ?_ ?_
      · push_cast; simp [List.map_map, Function.comp_def, div_eq_mul_inv]
      · refine List.map_congr_left fun x _ => ?_
        push_cast; rw [mul_one_div]

/-- **From the program to the circuit without gates.**  A probability of `asCircuit`, for the errors that the kernel finds in the program with its noise, is one
of the final state by Born's rule. -/
theorem Model.told_certified {M : Model} {data : Data} {resting : List ℕ} {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy}
    {Ps : List Product} {A : Asked} {T : List Fault} {φ : ℕ → ℕ → Bool} {names : Terms} {L m α β den : ℕ} {W : Shares} {t : ℝ} {s : Sign} {q : ℝ}
    (hM : M.IsNoiseOf data resting circuit) (table : A.table n start given circuit Ps = some T)
    (quiet : ∀ c, steps given (clean circuit) = some c → A.Quiet n start c Ps)
    (is : sharesOf T (A.bits.length + A.parts.length) names L m α β = some W) {V : Values} (hV : data.Fits V)
    (hn : names.Right (M.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L)
    (rate : s.Holds (((asCircuit den A.bits.length A.parts.length W).expect fun d x => if φ d x then 1 else 0 : ℚ) : ℝ) q) :
    M.Ends resting n start given circuit V Ps (A.tells φ) s q := by
  obtain ⟨small, small', fine, rows⟩ := sharesOf_right is hn h0 h1 unit
  refine Model.ends_told hM table quiet small φ hV fine ((congrArg (s.Holds · q) ?_).mp rate)
  rw [asCircuit_expect small', Rat.cast_sum, rows]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [Rat.cast_mul, weight_cast, Asked.reads]
  split_ifs <;> simp

/-- The same for the event of the assertion and the answer of a decoder. -/
theorem Model.ends_certified {M : Model} {data : Data} {resting : List ℕ} {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy}
    {Ps : List Product} {A : Asked} {T : List Fault} {decoder : ℕ → Option ℕ} {names : Terms} {L m α β den : ℕ} {W : Shares} {t : ℝ} {s : Sign} {q : ℝ}
    (hM : M.IsNoiseOf data resting circuit) (table : A.table n start given circuit Ps = some T)
    (quiet : ∀ c, steps given (clean circuit) = some c → A.Quiet n start c Ps)
    (is : sharesOf T (A.bits.length + A.parts.length) names L m α β = some W) {V : Values} (hV : data.Fits V)
    (hn : names.Right (M.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L)
    (rate : s.Holds (((asCircuit den A.bits.length A.parts.length W).expect fun d x => if A.at x (decoder d) then 1 else 0 : ℚ) : ℝ) q) :
    M.Ends resting n start given circuit V Ps (A.holds decoder) s q :=
  Model.told_certified (φ := fun d x => A.at x (decoder d)) hM table quiet is hV hn h0 h1 unit rate

/-! ## An example: the errors at one place exclude each other -/
section
/-- `R 0 1`, `DEPOLARIZE1(p) 0`, `DEPOLARIZE2(p) 0 1`, `M 0 1`, for `p = 1/2` -/
private def two : List Noisy := [.line (.op .R [[0], [1]]), .noise (.DEPOLARIZE1 (.name "p")) [[0]], .noise (.DEPOLARIZE2 (.name "p")) [[0, 1]], .line (.op .M [[0], [1]])]
/-- The decoder gets the result of qubit 0. -/
private def first : Asked := { bits := [[1]], parts := [⟨[], [2], [0]⟩], event := .unequal 0 }
/-- One group for each place, with 3 and with 15 errors. -/
private def groups : Shares := [[(1, 5), (1, 5), (0, 5)],
  [(2, 1), (2, 1), (0, 1), (1, 1), (3, 1), (3, 1), (1, 1), (1, 1), (3, 1), (3, 1), (1, 1), (0, 1), (2, 1), (2, 1), (0, 1)]]
example : (first.table 2 [([], false)] [[], []] two []).bind (sharesOf · 2 [("p", 1, 1, 1)] 15 15 1 2) = some groups := by decide +kernel
/-- Qubit 0 is flipped with the probability `1/3 + 4/15 − 2·(1/3)·(4/15) = 19/45`. -/
example : (asCircuit 30 1 1 groups).expect (fun d _ => d) = 19 / 45 := by decide +kernel
/-- If each error had a place of its own, it would be another number.  The errors that do not flip qubit 0 are left out. -/
example : (asCircuit 30 1 1 (groups.flatMap fun r => (r.filter (·.1 % 2 = 1)).map ([·]))).expect (fun d _ => d) = 17162859401 / 46132031250 := by decide +kernel
end

end LogicalQ.Noise
