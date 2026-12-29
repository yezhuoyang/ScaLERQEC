import LogicalQ.RangeTables
import LogicalQ.Curve
/-!
# From the tables to the rate, for every `x`

A place has errors with the probabilities `share·x`, and all shares of a place are at most `m`.  An event that looks only at some bits of what the errors flip has the probability

    (1 − m·x)^n · P(x/(1 − m·x)),

where `n` is the number of places that flip one of these bits, and the coefficients of `P` are what the tables of `RangeTables.lean` add up.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Digits
open Finset Noise
open LerProof hiding Fault Circuit
open DecoderProof (Graph Edge)
open Syndromes hiding Kind

/-- The places, with the share of "no error": all shares of a place are `m` together -/
def placed (m : ℕ) (W : Shares) : List Row := W.map fun r => (m - (r.map (·.2)).sum, r)
/-- The places that flip something of what is looked at -/
def seenRows (π : ℕ → ℕ) (T : List Row) : List Row := (T.map (seenRow π)).filter fun r => !r.2.isEmpty
/-- The bits that a place flips, all together -/
def reach (r : Row) : ℕ := r.2.foldr (fun a s => Nat.lor a.1 s) 0
/-- The same places, and those with the highest bits come first: then the tables of the kernel are short for a long time. -/
def sorted (T : List Row) : List Row := T.insertionSort fun a b => Nat.ble (reach b) (reach a) = true
def keptRows (π : ℕ → ℕ) (T : List Row) : List Row := sorted (seenRows π T)
theorem kept_perm (π : ℕ → ℕ) (T : List Row) : (keptRows π T).Perm (seenRows π T) := List.perm_insertionSort ..
theorem kept_mem {π : ℕ → ℕ} {T : List Row} {r : Row} (h : r ∈ keptRows π T) : r ∈ T.map (seenRow π) := (List.mem_filter.1 ((kept_perm π T).mem_iff.1 h)).1
/-- The probabilities at each place for this `x` -/
def rates (m : ℕ) (x : ℝ) (T : List Row) : List (ℝ × List (ℕ × ℝ)) := T.map fun r => (1 - m * x + r.1 * x, r.2.map fun a => (a.1, a.2 * x))

theorem glimpse_xor (sel : List ℕ) (D a b : ℕ) : glimpse sel D (a ^^^ b) = glimpse sel D a ^^^ glimpse sel D b := by
  show look sel ((a ^^^ b) % 2 ^ D) ((a ^^^ b) >>> D) = look sel (a % 2 ^ D) (a >>> D) ^^^ look sel (b % 2 ^ D) (b >>> D)
  rw [← look_xor, Nat.xor_mod_two_pow, Nat.shiftRight_xor_distrib]
theorem glimpse_zero (sel : List ℕ) (D : ℕ) : glimpse sel D 0 = 0 := by
  show look sel (0 % 2 ^ D) (0 >>> D) = 0
  rw [Nat.zero_mod, Nat.zero_shiftRight, look_zero]
theorem glimpse_lt (sel : List ℕ) (D v : ℕ) : glimpse sel D v < 2 ^ (sel.length + 1) := look_lt ..
theorem glimpse_eq (sel : List ℕ) (D v : ℕ) : glimpse sel D v = look sel (v % 2 ^ D) (v / 2 ^ D) := by
  show look sel (v % 2 ^ D) (v >>> D) = _
  rw [Nat.shiftRight_eq_div_pow]

/-! ## One place -/
theorem putFlip_sum (e k : ℕ) (f : ℕ → ℝ) (c : List (ℕ × ℕ)) : ((putFlip e k c).map fun a => (a.2 : ℝ) * f a.1).sum = k * f e + (c.map fun a => (a.2 : ℝ) * f a.1).sum := by
  induction c with
  | nil => simp [putFlip]
  | cons a c ih =>
    unfold putFlip
    split_ifs with h
    · simp only [List.map_cons, List.sum_cons, h]; push_cast; ring
    · simp only [List.map_cons, List.sum_cons, ih]; ring
theorem merged_sum (f : ℕ → ℝ) (l : List (ℕ × ℕ)) : (idle l : ℝ) * f 0 + ((merged l).map fun a => (a.2 : ℝ) * f a.1).sum = (l.map fun a => (a.2 : ℝ) * f a.1).sum := by
  induction l with
  | nil => simp [idle, merged]
  | cons a l ih =>
    rw [idle, merged, List.foldr_cons, List.map_cons, List.sum_cons, List.map_cons, List.sum_cons, ← ih]
    show ((if a.1 = 0 then a.2 else 0) + idle l : ℕ) * f 0 + ((if a.1 = 0 then merged l else putFlip a.1 a.2 (merged l)).map _).sum = _
    split_ifs with h
    · rw [h]; push_cast; ring
    · rw [putFlip_sum]; push_cast; ring
theorem putFlip_mem {e k : ℕ} : ∀ {c : List (ℕ × ℕ)}, ∀ a ∈ putFlip e k c, a.1 = e ∨ ∃ b ∈ c, a.1 = b.1
  | [], a, h => .inl (by rw [putFlip, List.mem_singleton] at h; rw [h])
  | b :: c, a, h => by
    unfold putFlip at h
    split_ifs at h with same
    · rcases List.mem_cons.1 h with rfl | h
      · exact .inl rfl
      · exact .inr ⟨a, .tail _ h, rfl⟩
    · rcases List.mem_cons.1 h with rfl | h
      · exact .inr ⟨_, .head _, rfl⟩
      · rcases putFlip_mem a h with h | ⟨d, hd, h⟩
        · exact .inl h
        · exact .inr ⟨d, .tail _ hd, h⟩
theorem merged_mem : ∀ {l : List (ℕ × ℕ)}, ∀ a ∈ merged l, ∃ b ∈ l, a.1 = b.1
  | [], _, h => absurd h List.not_mem_nil
  | b :: l, a, h => by
    have h : a ∈ if b.1 = 0 then merged l else putFlip b.1 b.2 (merged l) := h
    split_ifs at h
    · obtain ⟨c, hc, h⟩ := merged_mem a h; exact ⟨c, .tail _ hc, h⟩
    · rcases putFlip_mem a h with h | ⟨c, hc, h⟩
      · exact ⟨b, .head _, h⟩
      · obtain ⟨d, hd, h'⟩ := merged_mem c hc; exact ⟨d, .tail _ hd, h.trans h'⟩
theorem merged_mass (l : List (ℕ × ℕ)) : idle l + ((merged l).map (·.2)).sum = (l.map (·.2)).sum := by
  have := merged_sum (fun _ => 1) l
  simp only [mul_one] at this
  have cast (l : List (ℕ × ℕ)) : (((l.map (·.2)).sum : ℕ) : ℝ) = (l.map fun a => (a.2 : ℝ)).sum := by rw [Nat.cast_list_sum, List.map_map]; rfl
  refine Nat.cast_injective (R := ℝ) ?_
  rw [Nat.cast_add, cast, cast]; exact this

section
variable {m : ℕ} {T : List Row}
theorem placed_full {W : Shares} (h : ∀ r ∈ W, (r.map (·.2)).sum ≤ m) : ∀ r ∈ placed m W, r.1 + (r.2.map (·.2)).sum = m := fun r hr => by
  obtain ⟨s, hs, rfl⟩ := List.mem_map.1 hr
  exact Nat.sub_add_cancel (h s hs)
theorem seen_full (π : ℕ → ℕ) (full : ∀ r ∈ T, r.1 + (r.2.map (·.2)).sum = m) : ∀ r ∈ T.map (seenRow π), r.1 + (r.2.map (·.2)).sum = m := fun r hr => by
  obtain ⟨s, hs, rfl⟩ := List.mem_map.1 hr
  show s.1 + idle _ + ((merged _).map _).sum = m
  rw [Nat.add_assoc, merged_mass, List.map_map]; exact full s hs
theorem kept_full (π : ℕ → ℕ) (full : ∀ r ∈ T, r.1 + (r.2.map (·.2)).sum = m) : ∀ r ∈ keptRows π T, r.1 + (r.2.map (·.2)).sum = m := fun r hr =>
  seen_full π full r (kept_mem hr)

theorem alike_map {A R : Type*} [CommSemiring R] {f g : A → List (R × ℕ)} (h : ℕ → R) : ∀ {l : List A} (_ : ∀ a ∈ l, Alike (f a) (g a)) (v : ℕ), means (l.map f) h v = means (l.map g) h v
  | [], _, _ => rfl
  | a :: l, same, v => by
    rw [List.map_cons, List.map_cons, means_alike (same a (.head _))]
    simp only [means]
    exact congrArg _ (List.map_congr_left fun b _ => congrArg _ (alike_map h (fun c hc => same c (.tail _ hc)) _))

/-- The cases of a place for this `x` -/
def casesAt (m : ℕ) (x : ℝ) (r : Row) : List (ℝ × ℕ) := casesOf (1 - m * x + r.1 * x, r.2.map fun a => (a.1, a.2 * x))
theorem casesAt_map (x : ℝ) : (rates m x T).map casesOf = T.map (casesAt m x) := by rw [rates, List.map_map]; rfl

theorem seen_alike {π : ℕ → ℕ} (zero : π 0 = 0) (x : ℝ) (r : Row) : Alike ((casesAt m x r).map fun a => (a.1, π a.2)) (casesAt m x (seenRow π r)) := fun f => by
  have sum := merged_sum f (r.2.map fun a => (π a.1, a.2))
  have pull (l : List (ℕ × ℕ)) (g : ℕ → ℝ) : (l.map fun a => (a.2 : ℝ) * x * g a.1).sum = x * (l.map fun a => (a.2 : ℝ) * g a.1).sum := by
    rw [← List.sum_map_mul_left]; exact congrArg _ (List.map_congr_left fun a _ => by ring)
  simp only [casesAt, casesOf, seenRow, List.map_cons, List.map_map, Function.comp_def, List.sum_cons, zero] at sum ⊢
  rw [pull _ f, pull _ fun e => f (π e), ← sum]; push_cast; ring

theorem means_filter {x : ℝ} (full : ∀ r ∈ T, r.1 + (r.2.map (·.2)).sum = m) (h : ℕ → ℝ) (v : ℕ) :
    means (T.map (casesAt m x)) h v = means ((T.filter fun r => !r.2.isEmpty).map (casesAt m x)) h v := by
  induction T generalizing v with
  | nil => rfl
  | cons r T ih =>
    obtain ⟨one, full⟩ := List.forall_mem_cons.1 full
    have ih := ih full
    obtain ⟨b, l⟩ := r
    cases l with
    | nil =>
      rw [List.filter_cons_of_neg (by simp), ← ih, List.map_cons]
      refine means_nothing _ _ _ (fun a ha => ?_) ?_
      · simp only [casesAt, casesOf, List.map_nil, List.mem_singleton] at ha; rw [ha]
      · have one : b = m := by simpa using one
        simp [casesAt, casesOf, one]
    | cons a l =>
      rw [List.filter_cons_of_pos (by simp), List.map_cons, List.map_cons]
      simp only [means, ih]

/-- **An event about the bits that are looked at**: only the places that flip some of them count. -/
theorem seen_curve {π : ℕ → ℕ} {n N : ℕ} (hom : ∀ a b, π (a ^^^ b) = π a ^^^ π b) (zero : π 0 = 0) (lt : ∀ a, π a < 2 ^ N) (small : ∀ r ∈ T, ∀ a ∈ r.2, a.1 < 2 ^ n)
    (full : ∀ r ∈ T, r.1 + (r.2.map (·.2)).sum = m) (S : ℕ → Prop) [DecidablePred S] {x : ℝ} (x1 : m * x < 1) :
    ∑ v ∈ range (2 ^ n), (if S (π v) then Noise.weight (rates m x T) v else 0) =
      (1 - m * x) ^ (keptRows π T).length * Polynomial.aeval (x / (1 - m * x)) (polyOf (keptRows π T) ((range (2 ^ N)).filter S)) := by
  rw [← weight_curve _ _ (sub_pos.2 x1).ne', Finset.sum_filter]
  set h : ℕ → ℝ := fun v => if S v then 1 else 0 with hh
  have cases_lt {n : ℕ} {T : List Row} (small : ∀ r ∈ T, ∀ a ∈ r.2, a.1 < 2 ^ n) : ∀ c ∈ T.map (casesAt m x), ∀ a ∈ c, a.2 < 2 ^ n := fun c hc a ha => by
    obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hc
    rcases List.mem_cons.1 ha with rfl | ha
    · exact Nat.two_pow_pos n
    · simp only [List.map_map, List.mem_map, Function.comp_def] at ha
      obtain ⟨b, hb, rfl⟩ := ha
      exact small r hr b hb
  have small' : ∀ r ∈ keptRows π T, ∀ a ∈ r.2, a.1 < 2 ^ N := fun r hr a ha => by
    obtain ⟨s, -, rfl⟩ := List.mem_map.1 (kept_mem hr)
    obtain ⟨b, hb, same⟩ := merged_mem a ha
    obtain ⟨c, -, rfl⟩ := List.mem_map.1 hb
    rw [same]; exact lt _
  have as_mean {n : ℕ} {T : List Row} (small : ∀ r ∈ T, ∀ a ∈ r.2, a.1 < 2 ^ n) (g : ℕ → ℝ) : ∑ v ∈ range (2 ^ n), g v * Noise.weight (rates m x T) v = means (T.map (casesAt m x)) g 0 := by
    rw [← means_weight g (cases_lt small)]
    exact sum_congr rfl fun v _ => by rw [← weightOf_rows, casesAt_map]
  have left : ∑ v ∈ range (2 ^ n), (if S (π v) then Noise.weight (rates m x T) v else 0) = means (T.map (casesAt m x)) (fun v => h (π v)) 0 := by
    rw [← as_mean small]; exact sum_congr rfl fun v _ => by by_cases hS : S (π v) <;> simp [hh, hS]
  have right : (∑ v ∈ range (2 ^ N), if S v then Noise.weight (rates m x (keptRows π T)) v else 0) = means ((keptRows π T).map (casesAt m x)) h 0 := by
    rw [← as_mean small']; exact sum_congr rfl fun v _ => by by_cases hS : S v <;> simp [hh, hS]
  refine left.trans (Eq.trans ?_ right.symm)
  rw [means_seen hom, zero, List.map_map]
  refine (alike_map (g := casesAt m x ∘ seenRow π) h (fun r _ => seen_alike zero x r) 0).trans ?_
  rw [← List.map_map, means_filter (seen_full π full)]
  exact (means_perm ((kept_perm π T).map (casesAt m x)) h 0).symm

/-- The same curve for a function that has these values -/
theorem _root_.LogicalQ.Noise.Curves.Curve.congr {f g Q o : ℝ → ℝ} {N : ℕ → ℝ} {x₀ : ℝ} (h : Curves.Curve f Q o N x₀) (same : ∀ x, 0 ≤ x → x ≤ x₀ → g x = f x) : Curves.Curve g Q o N x₀ :=
  { h with series := fun x x0 x1 => by obtain ⟨y, sum, is⟩ := h.series x x0 x1; exact ⟨y, sum, (same x x0 x1).trans is⟩ }

theorem seen_curves {π : ℕ → ℕ} {n N : ℕ} (hom : ∀ a b, π (a ^^^ b) = π a ^^^ π b) (zero : π 0 = 0) (lt : ∀ a, π a < 2 ^ N) (small : ∀ r ∈ T, ∀ a ∈ r.2, a.1 < 2 ^ n)
    (full : ∀ r ∈ T, r.1 + (r.2.map (·.2)).sum = m) (S : ℕ → Prop) [DecidablePred S] {x₀ : ℝ} (x1 : m * x₀ < 1) :
    Curves.Curve (fun x => ∑ v ∈ range (2 ^ n), if S (π v) then Noise.weight (rates m x T) v else 0) (fun x => (1 - m * x) ^ (keptRows π T).length) (fun x => x / (1 - m * x))
      (fun k => (polyOf (keptRows π T) ((range (2 ^ N)).filter S)).coeff k) x₀ :=
  (Curves.Curve.of_poly (polyOf_under (kept_full π full) _).degree x1).congr fun _ _ h => seen_curve hom zero lt small full S ((mul_le_mul_of_nonneg_left h (Nat.cast_nonneg m)).trans_lt x1)
end

/-! ## The check for all `x` together -/

/-- No entry of a table is too large: `n·m^k/k!` and so on -/
def roomy (n m w M : ℕ) : Bool := (List.range (M + 1)).all fun k => Nat.blt (n.descFactorial k * m ^ k) (k.factorial * (2 ^ w - 1))
theorem roomy_right {n m w M : ℕ} (h : roomy n m w M = true) : ∀ k ≤ M, n.choose k * m ^ k < 2 ^ w - 1 := fun k hk => by
  have : n.descFactorial k * m ^ k < k.factorial * (2 ^ w - 1) := Nat.blt_eq ▸ List.all_eq_true.1 h k (List.mem_range.2 (Nat.lt_succ_of_le hk))
  rw [Nat.descFactorial_eq_factorial_mul_choose, Nat.mul_assoc] at this
  exact Nat.lt_of_mul_lt_mul_left this

/-- **The check of the kernel**, for `n` places that flip something of the bits `sel` and the value -/
noncomputable def curves (w b κ M m D n : ℕ) (sel : List ℕ) (G : Graph) (l : List (ℕ × ℕ)) (W : Shares) (lo hi : List ℕ) : Bool :=
  (decide (G.length = l.length) && decide ((l.map (·.2)).sum < 2 ^ b) && decide (l.length * 2 ^ b + 2 ^ b ≤ far) && (W.all fun r => Nat.ble (r.map (·.2)).sum m)) &&!
    settleRows (seenRows (glimpse sel D) (placed m W)) fun T => settleRows (sorted T) fun T => Nat.beq T.length n &&! roomy n m w M &&!
      sums w b κ M sel (refined G (l.map fun a => 2 ^ b + a.2)) (refined G (l.map (·.1))) T lo hi

/-- How likely the event is for this `x`: it looks at the bits `glimpse v` of what the errors flip. -/
noncomputable def chanceOf (sel : List ℕ) (m D : ℕ) (W : Shares) (S : ℕ → Prop) [DecidablePred S] (x : ℝ) : ℝ :=
  ∑ v ∈ range (2 ^ (D + 1)), if S (glimpse sel D v) then Noise.weight (rates m x (placed m W)) v else 0

theorem shift {n k : ℕ} (le : k ≤ n) (x : ℝ) {q : ℝ} (hq : q ≠ 0) : q ^ n * (x / q) ^ k = x ^ k * q ^ (n - k) := by
  have : q ^ n = q ^ k * q ^ (n - k) := by rw [← pow_add, Nat.add_sub_cancel' le]
  rw [this, div_pow]; field_simp
theorem first_lift {P : Polynomial ℕ} {n m M : ℕ} {x : ℝ} (h : Under P n m) (x1 : m * x < 1) : first n m M (fun k => P.coeff k) x + n.choose (M + 1) * (m * x) ^ (M + 1) =
    (1 - m * x) ^ n * (∑ k ∈ range (M + 1), (P.coeff k : ℝ) * (x / (1 - m * x)) ^ k + n.choose (M + 1) * m ^ (M + 1) / (1 - m * x) ^ (n - (M + 1)) * (x / (1 - m * x)) ^ (M + 1)) := by
  have q0 : 1 - m * x ≠ 0 := (sub_pos.2 x1).ne'
  rw [first, mul_add, mul_sum]
  refine congrArg₂ _ (sum_congr rfl fun k _ => ?_) ?_
  · by_cases le : k ≤ n
    · rw [mul_left_comm, shift le x q0, ← mul_assoc]
    · have none := h.coeff_le k
      rw [Nat.choose_eq_zero_of_lt (Nat.lt_of_not_le le), Nat.zero_mul, Nat.le_zero] at none
      simp [none]
  · by_cases le : M + 1 ≤ n
    · rw [mul_left_comm, shift le x q0, mul_pow]; field_simp
    · rw [Nat.choose_eq_zero_of_lt (Nat.lt_of_not_le le)]; simp

/-- **One check, and both ends for every `x ≤ x₀`**: `S` are the patterns with a sure answer. -/
theorem curves_sound {w b κ K M m D n : ℕ} {sel : List ℕ} {G : Graph} {l : List (ℕ × ℕ)} {W : Shares} {lo hi : List ℕ} (small : ∀ r ∈ W, ∀ a ∈ r, a.1 < 2 ^ (D + 1))
    (ok : curves w b κ M m D n sel G l W lo hi = true) {x₀ : ℝ} (pos : 0 < x₀) (x1 : m * x₀ < 1) :
    ∃ S : ℕ → Prop, ∃ _ : DecidablePred S, Means G sel l K κ S ∧ ∀ x, 0 ≤ x → x ≤ x₀ →
      (1 - m * x) ^ n * ∑ k ∈ range (M + 1), (lo.getD k 0 : ℝ) * (x / (1 - m * x)) ^ k ≤ chanceOf sel m D W (fun v => S (v ^^^ 1)) x ∧
      chanceOf sel m D W (fun v => ¬ S v) x ≤ (1 - m * x) ^ n * (∑ k ∈ range (M + 1), (hi.getD k 0 : ℝ) * (x / (1 - m * x)) ^ k +
        n.choose (M + 1) * m ^ (M + 1) / (1 - m * x₀) ^ (n - (M + 1)) * (x / (1 - m * x)) ^ (M + 1)) := by
  obtain ⟨fine, ok⟩ := if_true'.1 ok
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, Nat.ble_eq] at fine
  obtain ⟨⟨⟨length, few⟩, light⟩, mass⟩ := fine
  rw [settleRows_eq, settleRows_eq, ← keptRows] at ok
  obtain ⟨is, ok₁⟩ := if_true'.1 ok
  obtain ⟨room, ok₂⟩ := if_true'.1 ok₁
  clear ok ok₁
  obtain rfl := Nat.eq_of_beq_eq_true is
  have full := placed_full mass
  have small' : ∀ r ∈ placed m W, ∀ a ∈ r.2, a.1 < 2 ^ (D + 1) := fun r hr a ha => by obtain ⟨s, hs, rfl⟩ := List.mem_map.1 hr; exact small s hs a ha
  obtain ⟨S, dec, means, low, high⟩ := sums_sound (K := K) length few light (kept_full _ full) (roomy_right room) ok₂
  have get {f : ℕ → ℕ} {k : ℕ} (hk : k < M + 1) : ((List.range (M + 1)).map f).getD k 0 = f k := by simp [List.getD, hk]
  have curve (S : ℕ → Prop) [DecidablePred S] := seen_curves (glimpse_xor sel D) (glimpse_zero sel D) (glimpse_lt sel D) small' full S x1
  refine ⟨S, dec, means, fun x x0 x2 => ⟨(curve fun v => S (v ^^^ 1)).lower (fun k hk => ?_) x0 x2, (curve fun v => ¬ S v).upper (c := fun k => (hi.getD k 0 : ℝ)) (fun k hk => ?_) (fun k hk => ?_) ?_ ?_ ?_ x0 x2⟩⟩
  · rw [low, get hk]
  · dsimp only; rw [high, get hk]
  · dsimp only; rw [high, get hk]
  · exact pow_pos (sub_pos.2 x1) _
  · exact div_pos pos (sub_pos.2 x1)
  · have under := polyOf_under (kept_full (glimpse sel D) full) ((range (2 ^ (sel.length + 1))).filter fun v => ¬ S v)
    have := curve_upper (M := M) (c := fun k => (polyOf (keptRows (glimpse sel D) (placed m W)) ((range (2 ^ (sel.length + 1))).filter fun v => ¬ S v)).coeff k) under (fun _ _ => rfl) pos.le x1
    refine ((seen_curve (glimpse_xor sel D) (glimpse_zero sel D) (glimpse_lt sel D) small' full (fun v => ¬ S v) x1).trans_le this).trans ?_
    refine le_of_eq ((first_lift under x1).trans ?_)
    refine congrArg _ (congrArg₂ _ (sum_congr rfl fun k hk => ?_) rfl)
    dsimp only; rw [high, get (List.mem_range.1 (by simpa using hk))]
end LogicalQ.Digits
