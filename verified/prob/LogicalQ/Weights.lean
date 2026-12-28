import LogicalQ.NoiseFast
/-!
# How likely it is that certain bits are flipped

A circuit with noise has a table: for every source of errors the sets of bits that its errors flip, each with its probability (`Fault`).  Here the law of
the flipped bits becomes a finite sum.

* `chances_weight`: the probability that together just the bits `v` are flipped is `weight`, a sum over all errors.
* `weights_right`: the weights are numbers times `t/L`, if every rate in the table is a multiple of the parameter `t`.
* `sum_event`, `sum_at`: if at each of `n` places one of `m` errors happens, each with the same probability, then such a sum is a sum over all cases.  A case is the
  number of places with an error, and what these errors flip.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb ScalerCore ScalerCore.Clifford

/-! ## The sum over all errors -/

/-- How likely it is that together just the outputs `v` are flipped, times a common denominator.  A row is one source of errors: the weight of
"nothing happens", and sets of outputs with their weights. -/
def weight {R : Type*} [CommSemiring R] : List (R × List (ℕ × R)) → ℕ → R
  | [], v => if v = 0 then 1 else 0
  | (q, l) :: T, v => q * weight T v + (l.map fun x => x.2 * weight T (v ^^^ x.1)).sum

/-- A row of a table with the numbers that its rates are. -/
noncomputable def Fault.row (V : Values) (r : Fault) : ℝ × List (ℕ × ℝ) :=
  (1 - (r.sets.map fun x => x.2.at V).sum, r.sets.map fun x => (x.1, x.2.at V))

/-- The numbers of a row are probabilities. -/
def Fault.Fine (V : Values) (r : Fault) : Prop :=
  (∀ x ∈ r.sets, 0 ≤ x.2.at V) ∧ (r.sets.map fun x => x.2.at V).sum ≤ 1 ∧ (r.sets.map fun x => x.2.at V).sum ≤ r.most.1 / r.most.2

theorem Fault.law_bind {A : Type*} (V : Values) {r : Fault} (h : r.Fine V) (g : ℕ → PMF A) (a : A) :
    ((r.law V).bind g a).toReal = (1 - (r.sets.map fun x => x.2.at V).sum) * (g 0 a).toReal + (r.sets.map fun x => x.2.at V * (g x.1 a).toReal).sum := by
  obtain ⟨h1, h2, h3⟩ := h
  have e : (r.sets.map fun x => (x.1, x.2.at V)).map (·.2) = r.sets.map fun x => x.2.at V := by simp
  have ok : (∀ o ∈ r.sets.map fun x => (x.1, x.2.at V), 0 ≤ o.2) ∧ ((r.sets.map fun x => (x.1, x.2.at V)).map (·.2)).sum ≤ 1 ∧
      ((r.sets.map fun x => (x.1, x.2.at V)).map (·.2)).sum ≤ (r.most.1 / r.most.2 : ℝ) := by
    rw [e]; exact ⟨List.forall_mem_map.2 h1, h2, h3⟩
  rw [Fault.law, atMostOne, dif_pos ok, PMF.bind_map, PMF.bind_apply, tsum_fintype,
    ENNReal.toReal_sum (by intro i _; exact ENNReal.mul_ne_top (PMF.apply_ne_top _ _) (PMF.apply_ne_top _ _)), Fintype.sum_option]
  simp only [ENNReal.toReal_mul, PMF.ofFintype_apply, Option.elim, Function.comp_apply, e]
  rw [ENNReal.toReal_ofReal (by linarith)]
  congr 1
  have := Fin.sum_univ_fun_getElem r.sets fun x => x.2.at V * (g x.1 a).toReal
  rw [← this]
  refine Fintype.sum_equiv (finCongr (by simp)) _ _ fun i => ?_
  rw [ENNReal.toReal_ofReal]
  · simp
  · exact ok.1 _ (List.getElem_mem _)

theorem odd_bits {N v : ℕ} : odd (bits N v) = fun i : Fin N => v.testBit i := by
  funext i; rw [odd, bits, bit_one]

theorem bits_inj {N v w : ℕ} (hv : v < 2 ^ N) (hw : w < 2 ^ N) (h : bits N v = bits N w) : v = w := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  by_cases hi : i < N
  · have := congrFun (congrArg odd h) ⟨i, hi⟩
    simpa [odd_bits] using this
  · have big : ∀ x < 2 ^ N, x.testBit i = false := fun x hx => Nat.testBit_lt_two_pow (hx.trans_le (Nat.pow_le_pow_right (by decide) (not_lt.1 hi)))
    rw [big v hv, big w hw]

/-- The law of a table is a sum over all errors. -/
theorem total_weight (V : Values) (N : ℕ) {T : List Fault} (fine : ∀ r ∈ T, r.Fine V) (small : ∀ r ∈ T, ∀ x ∈ r.sets, x.1 < 2 ^ N) {v : ℕ}
    (hv : v < 2 ^ N) : (total (T.map fun r => (r.law V).map (bits N)) (bits N v)).toReal = weight (T.map (Fault.row V)) v := by
  induction T generalizing v with
  | nil =>
    simp only [List.map_nil, total_nil, PMF.pure_apply, weight]
    by_cases h : v = 0
    · simp [h]
    · rw [if_neg h, if_neg fun e => h (bits_inj hv (by positivity) (by rw [e, bits_zero]))]; rfl
  | cons r T ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at fine small
    have ih := @ih fine.2 small.2
    have shift : ∀ (Q : PMF (Fin N → ZMod 2)) (a b : Fin N → ZMod 2), (Q.map (a + ·)) b = Q (a + b) := fun Q a b => by
      have twice : ∀ x : Fin N → ZMod 2, a + (a + x) = x := fun x => funext fun i => by
        simp only [Pi.add_apply]; generalize a i = u; generalize x i = w; revert u w; decide
      rw [PMF.map_apply, tsum_eq_single (a + b)]
      · simp [twice]
      · intro x hx; rw [if_neg]; rintro rfl; exact hx (twice x).symm
    rw [List.map_cons, total_cons, plus, PMF.bind_map, Fault.law_bind V fine.1]
    simp only [Function.comp_apply, shift]
    simp only [bits_zero, zero_add, List.map_cons, Fault.row, weight, List.map_map, Function.comp_def]
    rw [ih hv]
    congr 2
    refine List.map_congr_left fun x hx => ?_
    rw [← bits_xor, ih (Nat.xor_lt_two_pow (small.1 x hx) hv), Nat.xor_comm]

theorem chances_weight (V : Values) (N : ℕ) {T : List Fault} (fine : ∀ r ∈ T, r.Fine V) (small : ∀ r ∈ T, ∀ x ∈ r.sets, x.1 < 2 ^ N) {v : ℕ}
    (hv : v < 2 ^ N) : (chances V N T fun i => v.testBit i).toReal = weight (T.map (Fault.row V)) v := by
  rw [← total_weight V N fine small hv, chances_eq, ← odd_bits, PMF.map_apply]
  congr 1
  have inj : ∀ a b : Fin N → ZMod 2, odd a = odd b → a = b := fun a b h => funext fun i => by
    have := congrFun h i
    simp only [odd] at this
    generalize a i = x at this ⊢; generalize b i = y at this ⊢; revert x y; decide
  rw [tsum_eq_single (bits N v)]
  · simp
  · intro a ha; rw [if_neg fun h => ha (inj _ _ h).symm]

/-- All outcomes as numbers. -/
theorem sum_outputs (N : ℕ) (o : ℕ → Bool) (f : ℕ → ℝ) (g : (Fin N → Bool) → ℝ) (h : ∀ v < 2 ^ N, g (fun i => v.testBit i) = f v) :
    ∑ y : Fin N → Bool, (g fun i => y i ^^ o i) = ∑ v ∈ Finset.range (2 ^ N), f v := by
  refine Finset.sum_bij' (fun y _ => Nat.ofBits fun i => y i ^^ o i) (fun v _ i => v.testBit i ^^ o i) (fun y _ => Finset.mem_range.2 (Nat.ofBits_lt_two_pow _))
    (fun _ _ => Finset.mem_univ _) (fun y _ => ?_) (fun v hv => ?_) fun y _ => ?_
  · funext i; simp
  · simp only [Bool.xor_assoc, Bool.xor_self, Bool.xor_false]
    rw [Nat.ofBits_testBit, Nat.mod_eq_of_lt (Finset.mem_range.1 hv)]
  · rw [← h _ (Nat.ofBits_lt_two_pow _)]
    congr 1; funext i; simp

/-! ## For all values of a parameter

If every rate is a multiple of `t`, then a source of errors with the weights `a₁, a₂, …` picks its set number `j` with the probability `aⱼ·u`, where
`u = t / L`. -/

/-- What names are: `(x, a, b, e)` says that `x = a/b·t^e`. -/
abbrev Terms := List (String × ℕ × ℕ × ℕ)

def Terms.Right (names : Terms) (V : Values) (t : ℝ) : Prop := ∀ x ∈ names, 0 < x.2.2.1 ∧ V.number x.1 = x.2.1 / x.2.2.1 * t ^ x.2.2.2

/-- This rate is `a/b·t^e`. -/
def Rate.term (names : Terms) : Rate → Option (ℕ × ℕ × ℕ)
  | .num n d => some (n, 10 ^ d, 0)
  | .name y => names.lookup y
  | .same a => a.term names
  | .mul r s => (r.term names).bind fun x => (s.term names).map fun y => (x.1 * y.1, x.2.1 * y.2.1, x.2.2 + y.2.2)
  | .div r s => (r.term names).bind fun x => (s.term names).bind fun y =>
      if y.1 ≠ 0 ∧ y.2.2 = 0 then some (x.1 * y.2.1, x.2.1 * y.1, x.2.2) else none
  | _ => none

theorem mem_of_lookup {B A : Type*} [BEq B] [LawfulBEq B] {l : List (B × A)} {x : B} {a : A} (h : l.lookup x = some a) : (x, a) ∈ l := by
  induction l with
  | nil => simp at h
  | cons y l ih =>
    rw [List.lookup_cons] at h
    split at h
    · rename_i e; simp only [Option.some.injEq] at h; subst h; rw [beq_iff_eq] at e; subst e; exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (ih h)

theorem Rate.term_right {names : Terms} {V : Values} {t : ℝ} (hn : names.Right V t) {r : Rate} {a b e : ℕ} (h : r.term names = some (a, b, e)) :
    0 < b ∧ r.at V = a / b * t ^ e := by
  induction r generalizing a b e with
  | num n d => simp only [Rate.term, Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl, rfl⟩ := h; simp [Rate.at]
  | name y => exact hn _ (mem_of_lookup h)
  | same r ih => exact ih h
  | mul r s ihr ihs =>
    simp only [Rate.term, Option.bind_eq_some_iff, Option.map_eq_some_iff, Prod.exists, Prod.mk.injEq] at h
    obtain ⟨a1, b1, e1, h1, a2, b2, e2, h2, rfl, rfl, rfl⟩ := h
    obtain ⟨p1, q1⟩ := ihr h1; obtain ⟨p2, q2⟩ := ihs h2
    refine ⟨Nat.mul_pos p1 p2, ?_⟩
    rw [Rate.at, q1, q2, pow_add]; push_cast; ring
  | div r s ihr ihs =>
    simp only [Rate.term, Option.bind_eq_some_iff, Prod.exists] at h
    obtain ⟨a1, b1, e1, h1, a2, b2, e2, h2, h⟩ := h
    split_ifs at h with h0
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl, rfl⟩ := h; obtain ⟨h0, rfl⟩ := h0
    obtain ⟨p1, q1⟩ := ihr h1; obtain ⟨p2, q2⟩ := ihs h2
    refine ⟨Nat.mul_pos p1 (Nat.pos_of_ne_zero h0), ?_⟩
    have : (a2 : ℝ) ≠ 0 := by exact_mod_cast h0
    have : (b2 : ℝ) ≠ 0 := by exact_mod_cast p2.ne'
    have : (b1 : ℝ) ≠ 0 := by exact_mod_cast p1.ne'
    rw [Rate.at, q1, q2]; push_cast; field_simp
  | _ => simp [Rate.term] at h

/-- The weights of the sets of a source of errors, for `u = t / L`. -/
def setWeights (names : Terms) (L : ℕ) : List (ℕ × Rate) → Option (List (ℕ × ℕ))
  | [] => some []
  | s :: l => (s.2.term names).bind fun x => (setWeights names L l).bind fun l =>
      if x.2.2 = 1 ∧ L % x.2.1 = 0 then some ((s.1, x.1 * (L / x.2.1)) :: l) else none

/-- The table with weights: for every source `b` and the weights of its sets.  Together they are `m`.  For `t ≤ α/β` they are probabilities. -/
def weights (names : Terms) (L m α β : ℕ) : List Fault → Option (List (ℕ × List (ℕ × ℕ)))
  | [] => some []
  | r :: T => (setWeights names L r.sets).bind fun l => (weights names L m α β T).bind fun T =>
      let all := (l.map (·.2)).sum
      if all ≤ m ∧ 0 < r.most.2 ∧ all * α * r.most.2 ≤ r.most.1 * (β * L) then some ((m - all, l) :: T) else none

theorem setWeights_right {names : Terms} {V : Values} {t : ℝ} (hn : names.Right V t) {L : ℕ} (hL : 0 < L) {sets : List (ℕ × Rate)} {l : List (ℕ × ℕ)}
    (h : setWeights names L sets = some l) : (sets.map fun x => (x.1, x.2.at V)) = l.map fun x => (x.1, x.2 * (t / L)) := by
  induction sets generalizing l with
  | nil => simp only [setWeights, Option.some.injEq] at h; subst h; rfl
  | cons s sets ih =>
    simp only [setWeights, Option.bind_eq_some_iff] at h
    obtain ⟨⟨a, b, e⟩, h1, l', h2, h⟩ := h
    split_ifs at h with h0
    simp only [Option.some.injEq] at h; subst h
    obtain ⟨rfl, h0⟩ := h0
    obtain ⟨hb, h3⟩ := Rate.term_right hn h1
    obtain ⟨k, rfl⟩ := Nat.dvd_of_mod_eq_zero h0
    rw [List.map_cons, List.map_cons, ih h2, h3]
    have : (b : ℝ) ≠ 0 := by exact_mod_cast hb.ne'
    have : (k : ℝ) ≠ 0 := by rintro h; simp only [Nat.cast_eq_zero] at h; subst h; simp at hL
    congr 2
    rw [Nat.mul_div_cancel_left _ hb]; push_cast; field_simp

/-- With these weights, all numbers are probabilities, and the rows are those of `weight`. -/
theorem weights_right {names : Terms} {V : Values} {t : ℝ} (hn : names.Right V t) {L m α β : ℕ} (hL : 0 < L) (hβ : 0 < β) (small : m * α ≤ β * L)
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) {T : List Fault} {W : List (ℕ × List (ℕ × ℕ))} (h : weights names L m α β T = some W) :
    (∀ r ∈ T, r.Fine V) ∧ T.map (Fault.row V) = W.map fun r => (1 - m * (t / L) + r.1 * (t / L), r.2.map fun x => (x.1, x.2 * (t / L))) := by
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have hβ' : (0 : ℝ) < β := by exact_mod_cast hβ
  have u0 : 0 ≤ t / L := by positivity
  have u1 : ∀ k : ℕ, k * (t / L) ≤ k * α / (β * L) := fun k => by
    rw [mul_div_assoc]; refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    rw [div_le_div_iff₀ hL' (by positivity)]
    calc t * (β * L) ≤ α / β * (β * L) := by gcongr
      _ = α * L := by field_simp
  induction T generalizing W with
  | nil => simp only [weights, Option.some.injEq] at h; subst h; simp
  | cons r T ih =>
    simp only [weights, Option.bind_eq_some_iff] at h
    obtain ⟨l, h2, W', h3, h⟩ := h
    split_ifs at h with h4
    simp only [Option.some.injEq] at h; subst h
    obtain ⟨h4, h5, h6⟩ := h4
    obtain ⟨i1, i2⟩ := ih h3
    have e := setWeights_right hn hL h2
    have e' : (r.sets.map fun x => x.2.at V) = l.map fun x => (x.2 : ℝ) * (t / L) := by
      have := congrArg (List.map (·.2)) e; simpa [List.map_map, Function.comp_def] using this
    have s : (r.sets.map fun x => x.2.at V).sum = ((l.map (·.2)).sum : ℕ) * (t / L) := by
      rw [e', List.sum_map_mul_right, Nat.cast_list_sum, List.map_map]; rfl
    refine ⟨List.forall_mem_cons.2 ⟨⟨fun x hx => ?_, ?_, ?_⟩, i1⟩, ?_⟩
    · have : x.2.at V ∈ r.sets.map fun x => x.2.at V := List.mem_map.2 ⟨x, hx, rfl⟩
      rw [e'] at this; obtain ⟨y, -, hy⟩ := List.mem_map.1 this
      rw [← hy]; positivity
    · rw [s]; refine (u1 _).trans ((div_le_one (by positivity)).2 ?_)
      exact_mod_cast (Nat.mul_le_mul_right α h4).trans small
    · rw [s]; refine (u1 _).trans ((div_le_div_iff₀ (by positivity) (by exact_mod_cast h5)).2 ?_)
      exact_mod_cast h6
    · rw [List.map_cons, List.map_cons, i2, Fault.row, e, s, Nat.cast_sub h4]
      congr 2; ring

/-! ## The same noise at every place -/

/-- All cases.  `U` has for every place the outputs that its errors flip.  A case is the number of places with an error, and the outputs that are flipped
together. -/
def everyCase : List (List ℕ) → List (ℕ × ℕ)
  | [] => [(0, 0)]
  | l :: U => everyCase U ++ l.flatMap fun v => (everyCase U).map fun c => (c.1 + 1, c.2 ^^^ v)

/-- The probability of a case with errors at `k` of `n` places. -/
def chance (u q : ℝ) (n k : ℕ) : ℝ := u ^ k * q ^ (n - k)

theorem everyCase_le {U : List (List ℕ)} : ∀ c ∈ everyCase U, c.1 ≤ U.length := by
  induction U with
  | nil => simp [everyCase]
  | cons l U ih =>
    intro c hc
    simp only [everyCase, List.mem_append, List.mem_flatMap, List.mem_map] at hc
    rw [List.length_cons]
    rcases hc with hc | ⟨v, -, d, hd, rfl⟩
    · exact (ih c hc).trans (Nat.le_succ _)
    · exact Nat.succ_le_succ (ih d hd)

/-- A sum over all cases, place by place. -/
theorem sum_everyCase (u q : ℝ) (l : List ℕ) (U : List (List ℕ)) (f : ℕ × ℕ → ℝ) :
    ((everyCase (l :: U)).map fun c => chance u q (U.length + 1) c.1 * f c).sum =
      q * ((everyCase U).map fun c => chance u q U.length c.1 * f c).sum +
        (l.map fun v => u * ((everyCase U).map fun c => chance u q U.length c.1 * f (c.1 + 1, c.2 ^^^ v)).sum).sum := by
  rw [everyCase, List.map_append, List.sum_append, ← List.sum_map_mul_left]
  congr 1
  · congr 1
    refine List.map_congr_left fun c hc => ?_
    rw [chance, chance, Nat.succ_sub (everyCase_le c hc), pow_succ]; ring
  · rw [List.map_flatMap, List.flatMap_def, List.sum_flatten, List.map_map]
    congr 1
    refine List.map_congr_left fun v _ => ?_
    rw [Function.comp_apply, List.map_map, ← List.sum_map_mul_left]
    congr 1
    refine List.map_congr_left fun c _ => ?_
    simp only [Function.comp_apply, chance, Nat.add_sub_add_right, pow_succ]; ring

/-- `weight` for such noise. -/
theorem weight_eq (u q : ℝ) (U : List (List ℕ)) (v : ℕ) : weight (U.map fun l => (q, l.map fun w => (w, u))) v =
    ((everyCase U).map fun c => chance u q U.length c.1 * if c.2 = v then 1 else 0).sum := by
  induction U generalizing v with
  | nil => simp [weight, everyCase, chance, eq_comm]
  | cons l U ih =>
    rw [List.length_cons, sum_everyCase, List.map_cons, weight, ih, List.map_map]
    congr 2
    refine List.map_congr_left fun w _ => ?_
    rw [Function.comp_apply, ih]
    have : ∀ c : ℕ × ℕ, c.2 = v ^^^ w ↔ c.2 ^^^ w = v := fun c =>
      ⟨fun h => by rw [h, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero], fun h => by rw [← h, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]⟩
    simp only [this]

theorem everyCase_lt {U : List (List ℕ)} {N : ℕ} (h : ∀ l ∈ U, ∀ v ∈ l, v < 2 ^ N) : ∀ c ∈ everyCase U, c.2 < 2 ^ N := by
  induction U with
  | nil => simp [everyCase]
  | cons l U ih =>
    intro c hc
    simp only [List.mem_cons, forall_eq_or_imp] at h
    simp only [everyCase, List.mem_append, List.mem_flatMap, List.mem_map] at hc
    rcases hc with hc | ⟨v, hv, d, hd, rfl⟩
    · exact ih h.2 c hc
    · exact Nat.xor_lt_two_pow (ih h.2 d hd) (h.1 v hv)

/-- The sum over all outputs is a sum over all cases. -/
theorem sum_event (u q : ℝ) {U : List (List ℕ)} {N : ℕ} (h : ∀ l ∈ U, ∀ v ∈ l, v < 2 ^ N) (event : ℕ → Bool) :
    ∑ v ∈ Finset.range (2 ^ N), (if event v then weight (U.map fun l => (q, l.map fun w => (w, u))) v else 0) =
      ((everyCase U).map fun c => chance u q U.length c.1 * if event c.2 then 1 else 0).sum := by
  have small := everyCase_lt h
  simp only [weight_eq]
  generalize everyCase U = C at small
  induction C with
  | nil => simp
  | cons c C ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at small
    simp only [List.map_cons, List.sum_cons]
    rw [← ih small.2, ← Finset.sum_erase_add _ _ (Finset.mem_range.2 small.1), ← Finset.sum_erase_add _ _ (Finset.mem_range.2 small.1)]
    have : ∀ v ∈ (Finset.range (2 ^ N)).erase c.2, (if event v then chance u q U.length c.1 * (if c.2 = v then 1 else 0) +
        (C.map fun c => chance u q U.length c.1 * if c.2 = v then 1 else 0).sum else 0) =
        if event v then (C.map fun c => chance u q U.length c.1 * if c.2 = v then 1 else 0).sum else 0 := fun v hv => by
      rw [if_neg (Finset.ne_of_mem_erase hv).symm, mul_zero, zero_add]
    rw [Finset.sum_congr rfl this]
    cases event c.2
    · simp
    · simp [add_left_comm]

/-- What some errors flip together: detectors and observables. -/
def flippedBy : List (ℕ × ℕ) → ℕ × ℕ
  | [] => (0, 0)
  | e :: l => (e.1 ^^^ (flippedBy l).1, e.2 ^^^ (flippedBy l).2)

theorem flippedBy_perm {l l' : List (ℕ × ℕ)} (h : l.Perm l') : flippedBy l = flippedBy l' := by
  induction h with
  | nil => rfl
  | cons x _ ih => rw [flippedBy, flippedBy, ih]
  | swap x y l => simp only [flippedBy]; ext <;> (dsimp only; rw [← Nat.xor_assoc, ← Nat.xor_assoc]; congr 1; exact Nat.xor_comm _ _)
  | trans _ _ h h' => exact h.trans h'

theorem everyCase_from (D : ℕ) {U : List (List ℕ)} : ∀ c ∈ everyCase U, ∃ S : List ℕ, S.length = c.1 ∧ (∀ v ∈ S, ∃ l ∈ U, v ∈ l) ∧
    flippedBy (S.map fun v => (v % 2 ^ D, v / 2 ^ D)) = (c.2 % 2 ^ D, c.2 / 2 ^ D) := by
  induction U with
  | nil => intro c hc; simp only [everyCase, List.mem_singleton] at hc; subst hc; exact ⟨[], rfl, by simp, by simp [flippedBy]⟩
  | cons l U ih =>
    intro c hc
    simp only [everyCase, List.mem_append, List.mem_flatMap, List.mem_map] at hc
    rcases hc with hc | ⟨v, hv, d, hd, rfl⟩
    · obtain ⟨S, h1, h2, h3⟩ := ih c hc
      exact ⟨S, h1, fun v hv => (h2 v hv).imp fun l h => ⟨List.mem_cons_of_mem _ h.1, h.2⟩, h3⟩
    · obtain ⟨S, h1, h2, h3⟩ := ih d hd
      refine ⟨v :: S, by simp [h1], fun w hw => ?_, ?_⟩
      · rcases List.mem_cons.1 hw with rfl | hw
        · exact ⟨l, List.mem_cons_self, hv⟩
        · exact (h2 w hw).imp fun l h => ⟨List.mem_cons_of_mem _ h.1, h.2⟩
      · rw [List.map_cons, flippedBy, h3, Nat.xor_mod_two_pow, Nat.xor_div_two_pow, Nat.xor_comm, Nat.xor_comm (v / _)]

/-- How many cases have errors at `k` places. -/
theorem sum_at (u q : ℝ) {m : ℕ} {U : List (List ℕ)} (h : ∀ l ∈ U, l.length = m) (k : ℕ) :
    ((everyCase U).map fun c => chance u q U.length c.1 * if c.1 = k then 1 else 0).sum = U.length.choose k * (m * u) ^ k * q ^ (U.length - k) := by
  induction U generalizing k with
  | nil => cases k <;> simp [everyCase, chance]
  | cons l U ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    have ih := ih h.2
    rw [List.length_cons, sum_everyCase, ih]
    cases k with
    | zero => simp [pow_succ]; ring
    | succ k =>
      simp only [Nat.add_right_cancel_iff, ih, Nat.add_sub_add_right, Nat.choose_succ_succ', List.map_const', List.sum_replicate, h.1, nsmul_eq_mul]
      by_cases hk : k + 1 ≤ U.length
      · rw [show U.length - k = U.length - (k + 1) + 1 by omega]; push_cast; ring
      · rw [Nat.choose_eq_zero_of_lt (not_le.1 hk)]; push_cast; ring

/-- What the numbers `t/L` and `1 - m·t/L` are. -/
theorem alike_pos {L m α β : ℕ} {t : ℝ} (hL : 0 < L) (hβ : 0 < β) (small : m * α ≤ β * L) (h0 : 0 ≤ t) (h1 : t ≤ α / β) :
    0 ≤ t / L ∧ 0 ≤ 1 - m * (t / L) := by
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have hβ' : (0 : ℝ) < β := by exact_mod_cast hβ
  refine ⟨by positivity, sub_nonneg.2 ?_⟩
  calc m * (t / L) ≤ m * (α / β / L) := by gcongr
    _ = m * α / (β * L) := by field_simp
    _ ≤ 1 := (div_le_one (by positivity)).2 (by exact_mod_cast small)

/-- One error for each place, `V` says what it flips. -/
def single (V : List ℕ) : List (List ℕ) := V.map fun v => [v]

/-- What all of them flip together. -/
def all (V : List ℕ) : ℕ := V.foldr (· ^^^ ·) 0

end LogicalQ.Noise
