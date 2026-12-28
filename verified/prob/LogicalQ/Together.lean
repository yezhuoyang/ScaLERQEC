import LogicalQ.Places
/-!
# Outcomes with the same effect are one error

At one place one of several errors can happen, for example X, Y or Z on a qubit.  If two of them flip the same bits, no event about the flipped bits and the answer can tell
them apart.  So they are **one error with the sum of their probabilities**, and an outcome that flips nothing is no error (`merge`).

* `law_flips`: for any noise, the law of the flipped bits is `weight`.
* `weight_merge`: putting outcomes together does not change it.
* `shared`: noise where the place `i` has the probability `kᵢ·u` for each of its errors.  `prob_shared`: every event about the flipped bits is as likely as in the table of the circuit.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise

/-! ## The law of the flipped bits, for any noise -/

/-- The rows of a table: for each source, how likely it is that nothing happens, and its errors. -/
noncomputable def rowsFor (W : Sources) : List (ℝ × List (ℕ × ℝ)) := W.map fun l => (1 - (l.map (·.2)).sum, l)

theorem sum_xor {N : ℕ} {x : ℕ} (h : x < 2 ^ N) (g f : ℕ → ℝ) :
    ∑ v ∈ Finset.range (2 ^ N), g v * f (v ^^^ x) = ∑ v ∈ Finset.range (2 ^ N), g (x ^^^ v) * f v := by
  have back : ∀ v, (v ^^^ x) ^^^ x = v := fun v => by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
  have low : ∀ v ∈ Finset.range (2 ^ N), v ^^^ x ∈ Finset.range (2 ^ N) := fun v hv => Finset.mem_range.2 (Nat.xor_lt_two_pow (Finset.mem_range.1 hv) h)
  exact Finset.sum_bij' (fun v _ => v ^^^ x) (fun v _ => v ^^^ x) low low (fun v _ => back v) (fun v _ => back v) fun v _ => by rw [Nat.xor_comm x, back]

theorem sum_lists {α : Type*} (S : Finset ℕ) (f : α → ℕ → ℝ) : ∀ l : List α, ∑ v ∈ S, (l.map fun x => f x v).sum = (l.map fun x => ∑ v ∈ S, f x v).sum
  | [] => by simp
  | x :: l => by simp only [List.map_cons, List.sum_cons, Finset.sum_add_distrib, sum_lists S f l]

/-- **The law of the flipped bits.** -/
theorem law_flips {N : ℕ} {W : Sources} (low : ∀ l ∈ W, ∀ x ∈ l, x.1 < 2 ^ N) : ∀ (i : ℕ) (g : ℕ → ℝ),
    ((everyError i W).map fun c => g c.1.flips * c.2).sum = ∑ v ∈ Finset.range (2 ^ N), g v * weight (rowsFor W) v := by
  induction W with
  | nil =>
    intro i g
    simp only [everyError, rowsFor, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, weight, mul_ite, mul_one, mul_zero, add_zero]
    rw [Finset.sum_ite_eq' _ 0, if_pos (Finset.mem_range.2 (by positivity))]
  | cons l W ih =>
    intro i g
    simp only [List.mem_cons, forall_eq_or_imp] at low
    have ih := ih low.2 (i + 1)
    have right : ∑ v ∈ Finset.range (2 ^ N), g v * weight (rowsFor (l :: W)) v = (1 - (l.map (·.2)).sum) * (∑ v ∈ Finset.range (2 ^ N), g v * weight (rowsFor W) v) +
        (l.map fun x => x.2 * ∑ v ∈ Finset.range (2 ^ N), g (x.1 ^^^ v) * weight (rowsFor W) v).sum := by
      have each : (l.map fun x => x.2 * ∑ v ∈ Finset.range (2 ^ N), g (x.1 ^^^ v) * weight (rowsFor W) v) =
          l.map fun x => ∑ v ∈ Finset.range (2 ^ N), g v * (x.2 * weight (rowsFor W) (v ^^^ x.1)) := List.map_congr_left fun x hx => by
        rw [← sum_xor (low.1 x hx), Finset.mul_sum]
        exact Finset.sum_congr rfl fun v _ => by ring
      rw [each, ← sum_lists, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun v _ => ?_
      show g v * ((1 - (l.map (·.2)).sum) * weight (rowsFor W) v + (l.map fun x => x.2 * weight (rowsFor W) (v ^^^ x.1)).sum) = _
      rw [mul_add, ← List.sum_map_mul_left]; ring
    rw [right, everyError, List.map_append, List.sum_append, List.map_map]
    congr 1
    · rw [← ih, ← List.sum_map_mul_left]
      congr 1
      exact List.map_congr_left fun c _ => by simp only [Function.comp_apply]; ring
    · rw [List.map_flatMap, List.flatMap_def, List.sum_flatten, List.map_map]
      conv_rhs => rw [← List.zipIdx_map_fst 0 l, List.map_map]
      congr 1
      refine List.map_congr_left fun x _ => ?_
      simp only [Function.comp_apply, List.map_map]
      rw [← ih fun v => g (x.1.1 ^^^ v), ← List.sum_map_mul_left]
      congr 1
      exact List.map_congr_left fun c _ => by simp only [Function.comp_apply, Happened.add]; ring

open Classical in
theorem prob_flips {N : ℕ} {W : Sources} (low : ∀ l ∈ W, ∀ x ∈ l, x.1 < 2 ^ N) (event : ℕ → Bool) :
    ℙ W (fun T => event T.flips = true) = ∑ v ∈ Finset.range (2 ^ N), if event v then weight (rowsFor W) v else 0 := by
  have := law_flips low 0 fun v => if event v then 1 else 0
  simp only [ite_mul, one_mul, zero_mul] at this
  rw [← this, ℙ]
  congr 1
  exact List.map_congr_left fun c _ => by congr

/-! ## Outcomes put together -/

/-- One more error, together with those that flip the same. -/
def withOne (x : ℕ × ℕ) : List (ℕ × ℕ) → List (ℕ × ℕ)
  | [] => [x]
  | y :: l => if y.1 = x.1 then (y.1, x.2 + y.2) :: l else y :: withOne x l

/-- The errors of one place, with those together that flip the same, and without those that flip nothing. -/
def merge : List (ℕ × ℕ) → List (ℕ × ℕ)
  | [] => []
  | x :: l => if x.1 = 0 then merge l else withOne x (merge l)

theorem sum_withOne (h : ℕ → ℝ) (x : ℕ × ℕ) : ∀ l : List (ℕ × ℕ), ((withOne x l).map fun y => (y.2 : ℝ) * h y.1).sum = x.2 * h x.1 + (l.map fun y => (y.2 : ℝ) * h y.1).sum
  | [] => by simp [withOne]
  | y :: l => by
    rw [withOne]; split
    · rename_i e
      simp only [List.map_cons, List.sum_cons, Nat.cast_add, e]; ring
    · simp only [List.map_cons, List.sum_cons, sum_withOne h x l]; ring

theorem sum_merge {h : ℕ → ℝ} (zero : h 0 = 0) : ∀ l : List (ℕ × ℕ), ((merge l).map fun y => (y.2 : ℝ) * h y.1).sum = (l.map fun y => (y.2 : ℝ) * h y.1).sum
  | [] => rfl
  | x :: l => by
    rw [merge]; split
    · rename_i e; rw [sum_merge zero l, List.map_cons, List.sum_cons, e, zero, mul_zero, zero_add]
    · rw [sum_withOne, sum_merge zero l, List.map_cons, List.sum_cons]

/-- The errors with numbers instead of weights: `u` is the unit. -/
noncomputable def times (u : ℝ) (l : List (ℕ × ℕ)) : List (ℕ × ℝ) := l.map fun x => (x.1, x.2 * u)

/-- **Outcomes put together** have the same law, together with all other places. -/
theorem weight_merge (u : ℝ) : ∀ (W : List (List (ℕ × ℕ))) (v : ℕ), weight (rowsFor (((W.map merge).filter (· ≠ [])).map (times u))) v = weight (rowsFor (W.map (times u))) v
  | [], v => rfl
  | l :: W, v => by
    have ih := weight_merge u W
    set R := weight (rowsFor (W.map (times u))) with hR
    have step : ∀ k : List (ℕ × ℕ), (1 - ((times u k).map (·.2)).sum) * R v + ((times u k).map fun x => x.2 * R (v ^^^ x.1)).sum =
        R v + u * (k.map fun y => (y.2 : ℝ) * (R (v ^^^ y.1) - R v)).sum := fun k => by
      induction k with
      | nil => simp [times]
      | cons x k ih =>
        simp only [times, List.map_cons, List.sum_cons, List.map_map, Function.comp_def] at ih ⊢
        linear_combination ih
    have right : weight (rowsFor ((l :: W).map (times u))) v = R v + u * (l.map fun y => (y.2 : ℝ) * (R (v ^^^ y.1) - R v)).sum := step l
    have left : weight (rowsFor (((List.map merge (l :: W)).filter (· ≠ [])).map (times u))) v = R v + u * ((merge l).map fun y => (y.2 : ℝ) * (R (v ^^^ y.1) - R v)).sum := by
      rw [List.map_cons, List.filter_cons]
      split
      · refine Eq.trans ?_ (step (merge l))
        show (1 - ((times u (merge l)).map (·.2)).sum) * weight (rowsFor (((W.map merge).filter (· ≠ [])).map (times u))) v +
          ((times u (merge l)).map fun x => x.2 * weight (rowsFor (((W.map merge).filter (· ≠ [])).map (times u))) (v ^^^ x.1)).sum = _
        simp only [ih]
      · rename_i no
        have none : merge l = [] := by simpa using no
        rw [ih, none]; simp
    rw [left, right, sum_merge (h := fun x => R (v ^^^ x) - R v) (by simp) l]

/-! ## Places with their own probabilities -/

/-- At the place `i` one of the errors of `U`, each with the probability `kᵢ·u`, or nothing. -/
noncomputable def shared (u : ℝ) (U : List (List ℕ)) (k : List ℕ) : Sources := List.zipWith (fun l k => l.map fun v => (v, k * u)) U k

/-- `U` are the errors of the rows, put together, and `k` how many units each of them has. -/
def gathered (W : List (ℕ × List (ℕ × ℕ))) (U : List (List ℕ)) (k : List ℕ) : Bool :=
  decide ((W.map fun r => merge r.2).filter (· ≠ []) = List.zipWith (fun l k => l.map fun v => (v, k)) U k)

theorem shared_eq {W : List (ℕ × List (ℕ × ℕ))} {U : List (List ℕ)} {k : List ℕ} (h : gathered W U k = true) (u : ℝ) :
    shared u U k = (((W.map (·.2)).map merge).filter (· ≠ [])).map (times u) := by
  have h := of_decide_eq_true h
  rw [List.map_map]
  show _ = List.map _ (List.filter _ (W.map fun r => merge r.2))
  rw [h, List.map_zipWith]
  simp only [times, List.map_map, Function.comp_def]
  rfl

/-- **Every event about the flipped bits** is as likely as in the table of the circuit. -/
theorem prob_shared {N : ℕ} {V : Values} {T : List Fault} {W : List (ℕ × List (ℕ × ℕ))} {u : ℝ} {m : ℕ} {U : List (List ℕ)} {k : List ℕ}
    (rows : T.map (Fault.row V) = W.map fun r => (1 - m * u + r.1 * u, r.2.map fun x => (x.1, x.2 * u))) (together : gathered W U k = true)
    (low : ∀ l ∈ U, ∀ v ∈ l, v < 2 ^ N) (event : ℕ → Bool) :
    ℙ (shared u U k) (fun T => event T.flips = true) = ∑ v ∈ Finset.range (2 ^ N), if event v then weight (T.map (Fault.row V)) v else 0 := by
  have low' : ∀ l ∈ shared u U k, ∀ x ∈ l, x.1 < 2 ^ N := fun l hl x hx => by
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hl
    simp only [shared, List.getElem_zipWith, List.mem_map] at hx
    obtain ⟨v, hv, rfl⟩ := hx
    exact low _ (List.getElem_mem _) v hv
  have same : T.map (Fault.row V) = rowsFor ((W.map (·.2)).map (times u)) := by
    have second : T.map (fun r => r.sets.map fun x => (x.1, x.2.at V)) = (W.map (·.2)).map (times u) := by
      have := congrArg (List.map Prod.snd) rows
      simpa [List.map_map, Function.comp_def, Fault.row, times] using this
    rw [← second, rowsFor, List.map_map]
    refine List.map_congr_left fun r _ => ?_
    simp [Fault.row, List.map_map, Function.comp_def]
  rw [prob_flips low', same]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [shared_eq together, weight_merge]

/-- The numbers are probabilities if `k·u ≤ 1`, with all errors of a place together. -/
theorem shared_fair {u : ℝ} {m : ℕ} {U : List (List ℕ)} {k : List ℕ} (few : ∀ x ∈ U.zip k, x.1.length * x.2 ≤ m) (h0 : 0 ≤ u) (h1 : 0 ≤ 1 - m * u) : Fair (shared u U k) := by
  intro l hl
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hl
  have hi' : i < (U.zip k).length := by simpa [shared] using hi
  have le := few _ (List.getElem_mem hi')
  simp only [List.getElem_zip] at le
  simp only [shared, List.getElem_zipWith]
  refine ⟨fun x hx => ?_, ?_⟩
  · obtain ⟨v, -, rfl⟩ := List.mem_map.1 hx; positivity
  · simp only [List.map_map, Function.comp_def, List.map_const', List.sum_replicate, nsmul_eq_mul]
    have : ((U[i]'(by simp at hi'; omega)).length * (k[i]'(by simp at hi'; omega)) : ℝ) ≤ m := by exact_mod_cast le
    nlinarith
end LogicalQ.Noise
