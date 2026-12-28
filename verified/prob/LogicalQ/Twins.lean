import LogicalQ.ErrorRate
/-!
# Bounds for the logical error rate from promises

`ErrorRate.lean` finds the logical error rate of one decoder.  Here it is not asked what the decoder answers.

* **H-promise**, an upper end: a decoder with the promise `corrects(t)` fails only if there are errors at more than `t` places (`Corrects.rate_le`).
* **H-twins**, a lower end for every decoder: two errors with the same syndrome that differ in a logical operator.  Whatever the decoder answers, it is wrong for
  one of them (`le_rate`).

Both are about noise that is the same at `n` places: one of `m` errors happens there, each with the probability `u`.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb ScalerCore.Clifford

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
theorem sum_fails (u q : ℝ) {U : List (List ℕ)} {N : ℕ} (h : ∀ l ∈ U, ∀ v ∈ l, v < 2 ^ N) (fail : ℕ → Bool) :
    ∑ v ∈ Finset.range (2 ^ N), (if fail v then weight (U.map fun l => (q, l.map fun w => (w, u))) v else 0) =
      ((everyCase U).map fun c => chance u q U.length c.1 * if fail c.2 then 1 else 0).sum := by
  have small := everyCase_lt h
  simp only [weight_eq]
  generalize everyCase U = C at small
  induction C with
  | nil => simp
  | cons c C ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at small
    simp only [List.map_cons, List.sum_cons]
    rw [← ih small.2, ← Finset.sum_erase_add _ _ (Finset.mem_range.2 small.1), ← Finset.sum_erase_add _ _ (Finset.mem_range.2 small.1)]
    have : ∀ v ∈ (Finset.range (2 ^ N)).erase c.2, (if fail v then chance u q U.length c.1 * (if c.2 = v then 1 else 0) +
        (C.map fun c => chance u q U.length c.1 * if c.2 = v then 1 else 0).sum else 0) =
        if fail v then (C.map fun c => chance u q U.length c.1 * if c.2 = v then 1 else 0).sum else 0 := fun v hv => by
      rw [if_neg (Finset.ne_of_mem_erase hv).symm, mul_zero, zero_add]
    rw [Finset.sum_congr rfl this]
    cases fail c.2
    · simp
    · simp [add_left_comm]

/-! ## The promise of a decoder -/

/-- What some errors flip together: detectors and observables. -/
def flippedBy : List (ℕ × ℕ) → ℕ × ℕ
  | [] => (0, 0)
  | e :: l => (e.1 ^^^ (flippedBy l).1, e.2 ^^^ (flippedBy l).2)

/-- **`corrects(t)`**: the decoder finds the observables that are flipped, for every set of at most `t` of these errors. -/
def Corrects (decoder : ℕ → Option ℕ) (errors : List (ℕ × ℕ)) (t : ℕ) : Prop :=
  ∀ S : List (ℕ × ℕ), S.Sublist errors → S.length ≤ t → decoder (flippedBy S).1 = some (flippedBy S).2

theorem flippedBy_perm {l l' : List (ℕ × ℕ)} (h : l.Perm l') : flippedBy l = flippedBy l' := by
  induction h with
  | nil => rfl
  | cons x _ ih => rw [flippedBy, flippedBy, ih]
  | swap x y l => simp only [flippedBy]; ext <;> (dsimp only; rw [← Nat.xor_assoc, ← Nat.xor_assoc]; congr 1; exact Nat.xor_comm _ _)
  | trans _ _ h h' => exact h.trans h'

/-- An error that is there twice does nothing. -/
theorem Corrects.lists {decoder : ℕ → Option ℕ} {errors : List (ℕ × ℕ)} {t : ℕ} (h : Corrects decoder errors t) :
    ∀ (k : ℕ) (S : List (ℕ × ℕ)), S.length = k → k ≤ t → (∀ e ∈ S, e = (0, 0) ∨ e ∈ errors) → decoder (flippedBy S).1 = some (flippedBy S).2 := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro S hk ht hS
    by_cases h0 : (0, 0) ∈ S
    · have p := List.perm_cons_erase h0
      have e : flippedBy S = flippedBy (S.erase (0, 0)) := by rw [flippedBy_perm p, flippedBy]; simp
      have len : (S.erase (0, 0)).length + 1 = k := by rw [← hk, p.length_eq, List.length_cons]
      rw [e]
      exact ih _ (by omega) _ rfl (by omega) fun x hx => hS x (List.mem_of_mem_erase hx)
    · by_cases hd : S.Nodup
      · obtain ⟨S', p, s⟩ := (List.subperm_of_subset hd fun e he => (hS e he).resolve_left fun e0 => h0 (e0 ▸ he) : S.Subperm errors)
        rw [← flippedBy_perm p]
        exact h S' s (by rw [p.length_eq, hk]; exact ht)
      · obtain ⟨a, ha⟩ := List.exists_duplicate_iff_not_nodup.2 hd
        obtain ⟨l, p⟩ := (List.duplicate_iff_sublist.1 ha).exists_perm_append
        have e : flippedBy S = flippedBy l := by
          rw [flippedBy_perm p]; simp only [List.cons_append, List.nil_append, flippedBy]
          ext <;> simp only [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
        have len : l.length + 2 = k := by rw [← hk, p.length_eq]; simp
        rw [e]
        exact ih _ (by omega) _ rfl (by omega) fun x hx => hS x (p.mem_iff.2 (by simp [hx]))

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

/-- With this promise, the decoder is right if at most `t` places have an error. -/
theorem Corrects.right {decoder : ℕ → Option ℕ} {errors : List (ℕ × ℕ)} {t D : ℕ} (h : Corrects decoder errors t) {U : List (List ℕ)}
    (known : ∀ l ∈ U, ∀ v ∈ l, v = 0 ∨ (v % 2 ^ D, v / 2 ^ D) ∈ errors) : ∀ c ∈ everyCase U, c.1 ≤ t → fails decoder D c.2 = false := by
  intro c hc ht
  obtain ⟨S, h1, h2, h3⟩ := everyCase_from D c hc
  have := h.lists _ (S.map fun v => (v % 2 ^ D, v / 2 ^ D)) rfl (by rw [List.length_map, h1]; exact ht) fun e he => by
    obtain ⟨v, hv, rfl⟩ := List.mem_map.1 he
    obtain ⟨l, hl, hv⟩ := h2 v hv
    exact (known l hl v hv).imp (by rintro rfl; simp) id
  rw [h3] at this
  simp [fails, this]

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

/-- **H-promise.**  A decoder with the promise `corrects(t)` fails only if there are errors at more than `t` of the `n` places. -/
theorem Corrects.rate_le {decoder : ℕ → Option ℕ} {errors : List (ℕ × ℕ)} {t D m : ℕ} (h : Corrects decoder errors t) {U : List (List ℕ)}
    (known : ∀ l ∈ U, ∀ v ∈ l, v = 0 ∨ (v % 2 ^ D, v / 2 ^ D) ∈ errors) (size : ∀ l ∈ U, l.length = m) {u q : ℝ} (hu : 0 ≤ u) (hq : 0 ≤ q) :
    ((everyCase U).map fun c => chance u q U.length c.1 * if fails decoder D c.2 then 1 else 0).sum ≤
      ∑ k ∈ Finset.Icc (t + 1) U.length, U.length.choose k * (m * u) ^ k * q ^ (U.length - k) := by
  simp only [← sum_at u q size]
  have right := h.right known
  have le := everyCase_le (U := U)
  generalize everyCase U = C at right le
  induction C with
  | nil => simp
  | cons c C ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at right le
    simp only [List.map_cons, List.sum_cons, Finset.sum_add_distrib]
    refine add_le_add ?_ (ih right.2 le.2)
    have pos : 0 ≤ chance u q U.length c.1 := mul_nonneg (pow_nonneg hu _) (pow_nonneg hq _)
    by_cases hc : c.1 ≤ t
    · rw [right.1 hc]
      simp only [Bool.false_eq_true, if_false, mul_zero]
      exact Finset.sum_nonneg fun k _ => mul_nonneg pos (by split_ifs <;> norm_num)
    · rw [Finset.sum_eq_single c.1]
      · rw [if_pos rfl]; exact mul_le_mul_of_nonneg_left (by split_ifs <;> norm_num) pos
      · intro k _ hk; rw [if_neg hk.symm, mul_zero]
      · intro hk; exact absurd (Finset.mem_Icc.2 ⟨by omega, le.1⟩) hk

/-! ## Twins -/

/-- Errors with the same syndrome.  One case with errors at `few` places flips the observables `logical`, and `number` cases with errors at `more` places
flip others. -/
structure Twins where
  syndrome : ℕ
  logical : ℕ
  few : ℕ
  more : ℕ
  number : ℕ := 1

/-- These cases are there. -/
def Twins.found (D : ℕ) (C : List (ℕ × ℕ)) (g : Twins) : Bool :=
  (C.any fun c => c.1 = g.few && c.2 = g.syndrome + 2 ^ D * g.logical) && g.syndrome < 2 ^ D &&
    g.number ≤ C.countP fun c => c.1 = g.more && c.2 % 2 ^ D = g.syndrome && c.2 / 2 ^ D ≠ g.logical

theorem sum_count {A : Type*} (C : List A) (f : A → ℝ) (P : A → Bool) (a : ℝ) (pos : ∀ c ∈ C, 0 ≤ f c) (h : ∀ c ∈ C, P c = true → a ≤ f c) :
    C.countP P * a ≤ (C.map f).sum := by
  induction C with
  | nil => simp
  | cons c C ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at pos h
    rw [List.countP_cons, List.map_cons, List.sum_cons]
    have := ih pos.2 h.2
    split_ifs with hc
    · push_cast; linarith [h.1 hc]
    · push_cast; linarith [pos.1]

/-- **H-twins.**  Every decoder is wrong for one of two errors with the same syndrome that differ in a logical operator.  So its logical error rate is at
least the probability of the less likely ones. -/
theorem le_rate (decoder : ℕ → Option ℕ) {D : ℕ} {U : List (List ℕ)} {G : List Twins} (found : G.all (·.found D (everyCase U)) = true)
    (apart : (G.map (·.syndrome)).Nodup) {u q : ℝ} (hu : 0 ≤ u) (hq : 0 ≤ q)
    (less : ∀ g ∈ G, g.number * chance u q U.length g.more ≤ chance u q U.length g.few) :
    (G.map fun g => g.number * chance u q U.length g.more).sum ≤
      ((everyCase U).map fun c => chance u q U.length c.1 * if fails decoder D c.2 then 1 else 0).sum := by
  have pos : ∀ c : ℕ × ℕ, 0 ≤ chance u q U.length c.1 * if fails decoder D c.2 then (1 : ℝ) else 0 := fun c =>
    mul_nonneg (mul_nonneg (pow_nonneg hu _) (pow_nonneg hq _)) (by split_ifs <;> norm_num)
  generalize everyCase U = C at found
  -- one syndrome
  have one : ∀ g ∈ G, g.number * chance u q U.length g.more ≤
      ((C.filter fun c => c.2 % 2 ^ D = g.syndrome).map fun c => chance u q U.length c.1 * if fails decoder D c.2 then 1 else 0).sum := by
    intro g hg
    have f := List.all_eq_true.1 found g hg
    simp only [Twins.found, Bool.and_eq_true, List.any_eq_true, decide_eq_true_eq] at f
    obtain ⟨⟨⟨c, hc, h1, h2⟩, hs⟩, hn⟩ := f
    by_cases hd : decoder g.syndrome = some g.logical
    · refine le_trans ?_ (sum_count (C.filter fun c => c.2 % 2 ^ D = g.syndrome) _ (fun c => c.1 = g.more && c.2 / 2 ^ D ≠ g.logical)
        (chance u q U.length g.more) (fun c _ => pos c) fun c hc h => ?_)
      · refine mul_le_mul_of_nonneg_right ?_ (mul_nonneg (pow_nonneg hu _) (pow_nonneg hq _))
        rw [List.countP_filter]
        refine Nat.cast_le.2 (hn.trans (le_of_eq (List.countP_congr fun c _ => ?_)))
        simp only [Bool.and_eq_true, decide_eq_true_eq]; tauto
      · simp only [List.mem_filter, decide_eq_true_eq] at hc
        simp only [Bool.and_eq_true, decide_eq_true_eq] at h
        have : fails decoder D c.2 = true := by
          simp only [fails, hc.2, hd, bne_iff_ne, ne_eq, Option.some.injEq]; exact fun e => h.2 e.symm
        rw [this, if_pos rfl, mul_one, h.1]
    · refine (less g hg).trans ?_
      have m1 : c.2 % 2 ^ D = g.syndrome := by rw [h2, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hs]
      have m2 : c.2 / 2 ^ D = g.logical := by rw [h2, Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt hs, Nat.zero_add]
      have : fails decoder D c.2 = true := by simpa [fails, m1, m2] using hd
      refine le_trans (le_of_eq ?_) (List.single_le_sum (fun x hx => ?_) _ (List.mem_map.2 ⟨c, List.mem_filter.2 ⟨hc, by simp [m1]⟩, rfl⟩))
      · rw [this, if_pos rfl, mul_one, h1]
      · obtain ⟨c, -, rfl⟩ := List.mem_map.1 hx; exact pos c
  -- all of them
  clear found less
  induction G generalizing C with
  | nil => exact List.sum_nonneg fun x hx => by obtain ⟨c, -, rfl⟩ := List.mem_map.1 hx; exact pos c
  | cons g G ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at one
    rw [List.map_cons, List.nodup_cons] at apart
    have split := List.sum_map_filter_add_sum_map_filter_not (fun c : ℕ × ℕ => c.2 % 2 ^ D = g.syndrome)
      (fun c => chance u q U.length c.1 * if fails decoder D c.2 then (1 : ℝ) else 0) C
    rw [List.map_cons, List.sum_cons, ← split]
    refine add_le_add one.1 (ih apart.2 _ fun g' hg' => (one.2 g' hg').trans (le_of_eq ?_))
    rw [List.filter_filter]
    congr 2
    refine List.filter_congr fun c _ => ?_
    have : g'.syndrome ≠ g.syndrome := fun e => apart.1 (e ▸ List.mem_map.2 ⟨g', hg', rfl⟩)
    by_cases h : c.2 % 2 ^ D = g'.syndrome <;> simp [h, this]

/-! ## Twins from a logical operator

If errors at all `n` places flip a logical operator and no detector, then an error and the error at all other places are twins. -/

/-- One error for each place, `V` says what it flips. -/
def single (V : List ℕ) : List (List ℕ) := V.map fun v => [v]

/-- What all of them flip together. -/
def all (V : List ℕ) : ℕ := V.foldr (· ^^^ ·) 0

/-- Errors at the other places instead: the same sum, in another order. -/
theorem sum_others (V : List ℕ) (f : ℕ × ℕ → ℝ) :
    ((everyCase (single V)).map f).sum = ((everyCase (single V)).map fun c => f (V.length - c.1, c.2 ^^^ all V)).sum := by
  induction V generalizing f with
  | nil => simp [single, everyCase, all]
  | cons v V ih =>
    have ih1 := ih f
    have ih2 := ih fun c => f (c.1 + 1, c.2 ^^^ v)
    have le := everyCase_le (U := single V)
    rw [show (single V).length = V.length by simp [single]] at le
    have e : single (v :: V) = [v] :: single V := rfl
    have e' : all (v :: V) = v ^^^ all V := rfl
    rw [e, e', everyCase]
    simp only [List.map_append, List.sum_append, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.map_map, Function.comp_def, List.length_cons,
      Nat.add_sub_add_right]
    rw [add_comm]
    congr 1
    · rw [ih2]
      congr 1
      refine List.map_congr_left fun c hc => ?_
      rw [Nat.sub_add_comm (le c hc), Nat.xor_assoc, Nat.xor_comm (all V)]
    · rw [ih1]
      congr 1
      refine List.map_congr_left fun c _ => ?_
      rw [Nat.xor_assoc, ← Nat.xor_assoc v, Nat.xor_self, Nat.zero_xor]

/-- **H-twins, for a logical operator.**  Errors at all `n` places flip a logical operator and no detector.  Then every decoder is wrong for an error, or for the
error at the other places.  So it fails at least as often as there are errors at more than half of the places. -/
theorem half_le_rate (decoder : ℕ → Option ℕ) {D o : ℕ} {V : List ℕ} (logical : all V = 2 ^ D * o) (other : o ≠ 0) {u q : ℝ} (hu : 0 ≤ u) (less : u ≤ q) :
    ∑ k ∈ Finset.Icc (V.length / 2 + 1) V.length, V.length.choose k * u ^ k * q ^ (V.length - k) ≤
      ((everyCase (single V)).map fun c => chance u q V.length c.1 * if fails decoder D c.2 then 1 else 0).sum := by
  have len : (single V).length = V.length := by simp [single]
  have hq := hu.trans less
  have pos (k : ℕ) : 0 ≤ chance u q V.length k := mul_nonneg (pow_nonneg hu _) (pow_nonneg hq _)
  -- both have the same syndrome, and another logical effect
  have wrong (v : ℕ) : fails decoder D v = true ∨ fails decoder D (v ^^^ all V) = true := by
    rw [logical, fails, fails, Nat.xor_mod_two_pow, Nat.mul_mod_right, Nat.xor_zero, Nat.xor_div_two_pow, Nat.mul_div_cancel_left _ (by positivity)]
    by_cases h : decoder (v % 2 ^ D) = some (v / 2 ^ D)
    · right
      rw [h, bne_iff_ne, ne_eq, Option.some.injEq]
      intro e
      exact other (by simpa [← Nat.xor_assoc] using (congrArg (v / 2 ^ D ^^^ ·) e).symm)
    · left; simpa using h
  -- more errors are less likely
  have fewer {j k : ℕ} (h : j ≤ k) (hk : j + k = V.length) : chance u q V.length k ≤ chance u q V.length j := by
    rw [chance, chance, ← hk, Nat.add_sub_cancel, Nat.add_sub_cancel_left]
    obtain ⟨i, rfl⟩ := Nat.exists_eq_add_of_le h
    have := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hu less i) (mul_nonneg (pow_nonneg hu j) (pow_nonneg hq j))
    calc _ = u ^ j * q ^ j * u ^ i := by ring
      _ ≤ _ := this
      _ = _ := by ring
  have two : ((everyCase (single V)).map fun c => if V.length / 2 + 1 ≤ c.1 then chance u q V.length c.1 else 0).sum ≤
      ((everyCase (single V)).map fun c => chance u q V.length c.1 * if fails decoder D c.2 then (1 : ℝ) else 0).sum := by
    have a := sum_others V fun c => if V.length / 2 + 1 ≤ c.1 then chance u q V.length c.1 else 0
    have b := sum_others V fun c => chance u q V.length c.1 * if fails decoder D c.2 then (1 : ℝ) else 0
    have : ((everyCase (single V)).map fun c => (if V.length / 2 + 1 ≤ c.1 then chance u q V.length c.1 else 0) +
        if V.length / 2 + 1 ≤ V.length - c.1 then chance u q V.length (V.length - c.1) else 0).sum ≤
        ((everyCase (single V)).map fun c => (chance u q V.length c.1 * if fails decoder D c.2 then (1 : ℝ) else 0) +
          chance u q V.length (V.length - c.1) * if fails decoder D (c.2 ^^^ all V) then (1 : ℝ) else 0).sum := by
      refine List.sum_le_sum fun c hc => ?_
      have hk := everyCase_le c hc
      rw [len] at hk
      have p1 := pos c.1
      have p2 := pos (V.length - c.1)
      have s1 : 0 ≤ chance u q V.length c.1 * if fails decoder D c.2 then (1 : ℝ) else 0 := mul_nonneg p1 (by split_ifs <;> norm_num)
      have s2 : 0 ≤ chance u q V.length (V.length - c.1) * if fails decoder D (c.2 ^^^ all V) then (1 : ℝ) else 0 := mul_nonneg p2 (by split_ifs <;> norm_num)
      have one := wrong c.2
      by_cases h : V.length / 2 + 1 ≤ c.1
      · have less := fewer (j := V.length - c.1) (k := c.1) (by omega) (by omega)
        rw [if_pos h, if_neg (by omega), add_zero]
        rcases one with f | f
        · rw [f, if_pos rfl, mul_one]; linarith
        · rw [f, if_pos rfl, mul_one]; linarith
      · rw [if_neg h, zero_add]
        by_cases h' : V.length / 2 + 1 ≤ V.length - c.1
        · have less := fewer (j := c.1) (k := V.length - c.1) (by omega) (by omega)
          rw [if_pos h']
          rcases one with f | f
          · rw [f, if_pos rfl, mul_one]; linarith
          · rw [f, if_pos rfl, mul_one]; linarith
        · rw [if_neg h']; linarith
    rw [List.sum_map_add, List.sum_map_add, ← a, ← b] at this
    linarith
  refine le_trans (le_of_eq ?_) two
  have at_ := fun k => sum_at u q (m := 1) (U := single V) (by simp [single]) k
  simp only [len, Nat.cast_one, one_mul] at at_
  simp only [← at_]
  generalize hC : everyCase (single V) = C
  have le : ∀ c ∈ C, c.1 ≤ V.length := fun c hc => len ▸ everyCase_le c (hC ▸ hc)
  clear hC two at_
  induction C with
  | nil => simp
  | cons c C ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at le
    simp only [List.map_cons, List.sum_cons, Finset.sum_add_distrib, ih le.2]
    congr 1
    split_ifs with h
    · rw [Finset.sum_eq_single c.1 (fun k _ hk => by rw [if_neg hk.symm, mul_zero]) fun hk => absurd (Finset.mem_Icc.2 ⟨h, le.1⟩) hk, if_pos rfl, mul_one]
    · exact Finset.sum_eq_zero fun k hk => by rw [if_neg (by rintro rfl; exact h (Finset.mem_Icc.1 hk).1), mul_zero]

/-! ## For a circuit with noise -/

/-- The noise is the same at every place: exactly one of `m` errors, each with the probability `t/L`, or nothing.  `U` has for every place the outputs that
its errors flip. -/
def alike (given : List (List Op)) (circuit : List Noisy) (set : List (ℕ × List Op)) (T : List Fault) (D K : ℕ) (names : Terms) (L m α β : ℕ)
    (U : List (List ℕ)) : Bool :=
  decide (((steps given (clean circuit)).map (withSet set)).map (fun c => (after (allOps c)).dets) = some D) && (reports circuit).isEmpty &&
  T.all (fun r => r.sets.all fun x => decide (x.1 < 2 ^ (D + K))) && decide (0 < L ∧ 0 < β ∧ m * α ≤ β * L) &&
  decide (weights names L m α β T = some (U.map fun l => (0, l.map fun v => (v, 1)))) &&
  U.all fun l => decide (l.length = m) && l.all fun v => decide (v < 2 ^ (D + K))

/-- The logical error rate is a sum over all cases. -/
theorem Model.SeesWith.rate_cases {M : Model} {data : Data} {resting : List ℕ} {n : ℕ} {given : List (List Op)} {circuit : List Noisy}
    {set : List (ℕ × List Op)} {T : List Fault} (sees : M.SeesWith data resting n given circuit set T) {D K : ℕ} (decoder : ℕ → Option ℕ) {names : Terms}
    {L m α β : ℕ} {U : List (List ℕ)} (is : alike given circuit set T D K names L m α β U = true) {V : Values} (hV : data.Fits V) {t : ℝ}
    (hn : names.Right (M.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) :
    M.ErrorRate resting n given circuit set D K decoder V
      ((everyCase U).map fun c => chance (t / L) (1 - m * (t / L)) U.length c.1 * if fails decoder D c.2 then 1 else 0).sum := by
  simp only [alike, Bool.and_eq_true, decide_eq_true_eq, List.isEmpty_iff, List.all_eq_true] at is
  obtain ⟨⟨⟨⟨⟨i1, i2⟩, i3⟩, hL, hβ, i4⟩, i5⟩, i6⟩ := is
  obtain ⟨c, hc, hD⟩ := Option.map_eq_some_iff.1 i1
  obtain ⟨fine, rows⟩ := weights_right hn hL hβ i4 h0 h1 i5
  have := sees.errorRate hc hD i2 i3 decoder hV fine
  rw [rows, List.map_map] at this
  rw [← sum_fails _ _ fun l hl v hv => (i6 l hl).2 v hv]
  convert this using 6
  simp [Function.comp_def]

/-- What the numbers `t/L` and `1 - m·t/L` are. -/
theorem alike_pos {L m α β : ℕ} {t : ℝ} (hL : 0 < L) (hβ : 0 < β) (small : m * α ≤ β * L) (h0 : 0 ≤ t) (h1 : t ≤ α / β) :
    0 ≤ t / L ∧ 0 ≤ 1 - m * (t / L) := by
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have hβ' : (0 : ℝ) < β := by exact_mod_cast hβ
  refine ⟨by positivity, sub_nonneg.2 ?_⟩
  calc m * (t / L) ≤ m * (α / β / L) := by gcongr
    _ = m * α / (β * L) := by field_simp
    _ ≤ 1 := (div_le_one (by positivity)).2 (by exact_mod_cast small)

/-- There is one logical error rate. -/
theorem Model.ErrorRate.unique {M : Model} {resting : List ℕ} {n : ℕ} {given : List (List Op)} {circuit : List Noisy} {set : List (ℕ × List Op)} {D K : ℕ}
    {decoder : ℕ → Option ℕ} {V : Values} {r r' : ℝ} (h : M.ErrorRate resting n given circuit set D K decoder V r)
    (h' : M.ErrorRate resting n given circuit set D K decoder V r') : r = r' := by
  obtain ⟨c, hc, -, -, o, ho, hr⟩ := h
  obtain ⟨c', hc', -, -, o', ho', hr'⟩ := h'
  obtain rfl : c = c' := Option.some.inj (hc.symm.trans hc')
  have same : ∀ i : Fin (D + K), o i = o' i := by
    have := (ho fun i => o i).symm.trans (ho' fun i => o i)
    by_contra no
    simp [no] at this
  rw [← hr [], ← hr' []]
  simp only [same]

section Ends
variable {M : Model} {data : Data} {resting : List ℕ} {n : ℕ} {given : List (List Op)} {circuit : List Noisy} {set : List (ℕ × List Op)} {T : List Fault}
  (sees : M.SeesWith data resting n given circuit set T) {D K : ℕ} {names : Terms} {L m α β : ℕ} {U : List (List ℕ)} {decoder : ℕ → Option ℕ} {V : Values}
  (hV : data.Fits V) {t : ℝ} (hn : names.Right (M.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) {r : ℝ}
include sees hV hn h0 h1

/-- **H-promise.**  The logical error rate of a decoder with the promise `corrects(k)` is at most the probability of errors at more than `k` of the `n`
places. -/
theorem Model.SeesWith.promise (is : alike given circuit set T D K names L m α β U = true) {errors : List (ℕ × ℕ)}
    (known : ∀ l ∈ U, ∀ v ∈ l, v = 0 ∨ (v % 2 ^ D, v / 2 ^ D) ∈ errors) {k : ℕ} (corrects : Corrects decoder errors k)
    (rate : M.ErrorRate resting n given circuit set D K decoder V r) :
    r ≤ ∑ i ∈ Finset.Icc (k + 1) U.length, U.length.choose i * (m * (t / L)) ^ i * (1 - m * (t / L)) ^ (U.length - i) := by
  rw [rate.unique (sees.rate_cases decoder is hV hn h0 h1)]
  simp only [alike, Bool.and_eq_true, decide_eq_true_eq, List.isEmpty_iff, List.all_eq_true] at is
  obtain ⟨⟨⟨-, hL, hβ, i4⟩, -⟩, i6⟩ := is
  obtain ⟨hu, hq⟩ := alike_pos hL hβ i4 h0 h1
  exact corrects.rate_le known (fun l hl => (i6 l hl).1) hu hq

/-- **H-twins.**  The logical error rate of every decoder is at least the probability of the less likely ones among errors with the same syndrome. -/
theorem Model.SeesWith.twins (is : alike given circuit set T D K names L m α β U = true) {G : List Twins}
    (found : G.all (·.found D (everyCase U)) = true) (apart : (G.map (·.syndrome)).Nodup)
    (less : ∀ g ∈ G, g.number * chance (t / L) (1 - m * (t / L)) U.length g.more ≤ chance (t / L) (1 - m * (t / L)) U.length g.few)
    (rate : M.ErrorRate resting n given circuit set D K decoder V r) :
    (G.map fun g => g.number * chance (t / L) (1 - m * (t / L)) U.length g.more).sum ≤ r := by
  rw [rate.unique (sees.rate_cases decoder is hV hn h0 h1)]
  simp only [alike, Bool.and_eq_true, decide_eq_true_eq, List.isEmpty_iff, List.all_eq_true] at is
  obtain ⟨⟨⟨-, hL, hβ, i4⟩, -⟩, i6⟩ := is
  obtain ⟨hu, hq⟩ := alike_pos hL hβ i4 h0 h1
  exact le_rate decoder found apart hu hq less

/-- **H-twins, for a logical operator.**  Errors at all places flip it and no detector.  Then the logical error rate of every decoder is at least the
probability of errors at more than half of the places. -/
theorem Model.SeesWith.half {W : List ℕ} (is : alike given circuit set T D K names L 1 α β (single W) = true) {o : ℕ} (logical : all W = 2 ^ D * o)
    (other : o ≠ 0) (less : t / L ≤ 1 / 2) (rate : M.ErrorRate resting n given circuit set D K decoder V r) :
    ∑ i ∈ Finset.Icc (W.length / 2 + 1) W.length, W.length.choose i * (t / L) ^ i * (1 - t / L) ^ (W.length - i) ≤ r := by
  rw [rate.unique (sees.rate_cases decoder is hV hn h0 h1)]
  simp only [alike, Bool.and_eq_true, decide_eq_true_eq, List.isEmpty_iff, List.all_eq_true] at is
  obtain ⟨⟨⟨-, hL, hβ, i4⟩, -⟩, -⟩ := is
  have := half_le_rate decoder logical other (alike_pos hL hβ i4 h0 h1).1 (by linarith : t / L ≤ 1 - t / L)
  simpa only [single, List.length_map, Nat.cast_one, one_mul] using this
end Ends

/-- Errors at `j` or more of `n` places are at most as likely as errors at `j` of them, for each choice of `j` places. -/
theorem more_le {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (h : a + b = 1) (n j : ℕ) :
    ∑ i ∈ Finset.Icc j n, n.choose i * a ^ i * b ^ (n - i) ≤ n.choose j * a ^ j := by
  by_cases hj : j ≤ n
  · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hj
    have : ∑ i ∈ Finset.Icc j (j + k), ((j + k).choose i : ℝ) * a ^ i * b ^ (j + k - i) ≤
        ∑ i ∈ Finset.range (k + 1), ((j + k).choose j : ℝ) * a ^ j * (a ^ i * b ^ (k - i) * k.choose i) := by
      rw [← Finset.Ico_succ_right_eq_Icc, Order.succ_eq_add_one, Finset.sum_Ico_eq_sum_range, show j + k + 1 - j = k + 1 by omega]
      refine Finset.sum_le_sum fun i hi => ?_
      have hi : i ≤ k := Nat.lt_succ_iff.1 (Finset.mem_range.1 hi)
      have c := Nat.choose_mul (n := j + k) (k := j + i) (s := j) (Nat.le_add_right j i)
      rw [Nat.add_sub_cancel_left, Nat.add_sub_cancel_left] at c
      have c' : (j + k).choose (j + i) ≤ (j + k).choose j * k.choose i := by
        rw [← c]; exact Nat.le_mul_of_pos_right _ (Nat.choose_pos (Nat.le_add_right j i))
      rw [show j + k - (j + i) = k - i by omega, pow_add]
      have c'' : ((j + k).choose (j + i) : ℝ) ≤ (j + k).choose j * k.choose i := by exact_mod_cast c'
      calc _ = ((j + k).choose (j + i) : ℝ) * (a ^ j * a ^ i * b ^ (k - i)) := by ring
        _ ≤ (j + k).choose j * k.choose i * (a ^ j * a ^ i * b ^ (k - i)) := mul_le_mul_of_nonneg_right c'' (by positivity)
        _ = _ := by ring
    rwa [← Finset.mul_sum, ← add_pow, h, one_pow, mul_one] at this
  · rw [Finset.Icc_eq_empty hj, Finset.sum_empty]; positivity

end LogicalQ.Noise
