import LerProof.EveryCount
/-!
# Many errors

`net_ways` is a sum over the number `n` of errors.  The kernel can count the ways only for a few `n`.  Here is a limit for all others.  A load of at
most `m` counts at most `x ^ m · y ^ load`, if `x y = 1`.  For such powers one more error multiplies all ways on by at most `rate`, if there are
numbers `V` for the checks as in `Fades`.  So the terms behind `M` are a geometric sum.

`net_sum` puts both parts together, for every number of rounds and every smaller `p`.
-/
namespace LerProof
open DecoderProof

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-- A power of a smaller number, compared with one that has fewer factors. -/
theorem pow_split {t : Rat} (t₀ : 0 ≤ t) (t₁ : t ≤ 1) {k n : Nat} (h : k ≤ n) : t ^ n ≤ t ^ k := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le h
  induction m with
  | zero => exact Rat.le_refl
  | succ m ih =>
    rw [← Nat.add_assoc, Rat.pow_succ]
    exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_left t₁ (Rat.pow_nonneg t₀)) (by rw [Rat.mul_one]; exact ih (by omega))

theorem pow_times (x : Rat) (b n : Nat) : x ^ (n * b) = (x ^ b) ^ n := by
  induction n with
  | zero => rw [Nat.zero_mul, Rat.pow_zero, Rat.pow_zero]
  | succ n ih => rw [Nat.add_mul, Nat.one_mul, pow_add, ih, Rat.pow_succ]

/-- The terms of a geometric sum from `q ^ M` on. -/
theorem geometric {q : Rat} (q₀ : 0 ≤ q) (q₁ : q < 1) (M n : Nat) : rsum (List.range n) (fun i => q ^ (M + i)) ≤ q ^ M * (1 - q)⁻¹ := by
  have pos : 0 < 1 - q := by grind
  have all : rsum (List.range n) (fun i => q ^ (M + i)) * (1 - q) = q ^ M - q ^ (M + n) := by
    induction n with
    | zero => rw [List.range_zero, rsum_nil, Nat.add_zero]; grind
    | succ n ih =>
      rw [List.range_succ, rsum_append, rsum_cons, rsum_nil, Rat.add_mul, ih, ← Nat.add_assoc, Rat.pow_succ]; grind
  have := Rat.pow_nonneg (n := M + n) q₀
  have inv := Rat.mul_inv_cancel (1 - q) (Rat.ne_of_gt pos)
  have := Rat.mul_le_mul_of_nonneg_right (show rsum (List.range n) (fun i => q ^ (M + i)) * (1 - q) ≤ q ^ M by rw [all]; grind)
    (Rat.le_of_lt (Rat.inv_pos.2 pos))
  rwa [Rat.mul_assoc, inv, Rat.mul_one] at this

namespace Memory
variable {W : Weights} {d r : Nat}

/-- Where an error can lead to. -/
def Seen (d : Nat) (o : Option Check) : Prop := ∀ P, o = some P → P ∈ checks d

theorem errors_seen {Q : Check} (hQ : Q ∈ checks d) {e : Nat × Nat × Option Check} (he : e ∈ errors W d Q) : Seen d e.2.2 := by
  intro P hP
  have h := mem_checks.1 hQ
  obtain ⟨δ, -, he⟩ := List.mem_flatMap.1 he
  rcases List.mem_append.1 he with he | he
  · split at he
    · next c =>
      cases List.mem_singleton.1 he
      simp only at hP
      split at hP
      · cases hP
      · cases hP
        have := c.1
        exact mem_checks.2 ⟨by simp only; omega, by simp only; omega, c⟩
    · cases he
  · split at he
    · next c =>
      cases List.mem_singleton.1 he
      cases hP
      exact mem_checks.2 ⟨by simp only; omega, by simp only; omega, c.2.2⟩
    · cases he

theorem near_seen (odd : d % 2 = 1) (hd : 2 ≤ d) {e : Nat × Nat × Check} (he : e ∈ nearErrors W d) : e.2.2 ∈ checks d := by
  obtain ⟨j, hj, he⟩ := List.mem_flatMap.1 he
  obtain ⟨δ, -, he⟩ := List.mem_flatMap.1 he
  split at he
  · cases List.mem_singleton.1 he
    have := List.mem_range.1 hj
    exact mem_checks.2 ⟨Nat.le_refl _, by simp only; omega, by unfold Column; simp only; omega⟩
  · cases he

/-- What a check counts, and one for the far side. -/
def reach (V : Check → Rat) (o : Option Check) : Rat := o.elim 1 V

variable (W) in
/-- What the gaps from one check to another one count together, over the layers up to `J`. -/
def gaps (y : Rat) (J : Nat) (P Q : Check) : Rat :=
  rsum (List.range (2 * J + 1)) fun j : Nat => y ^ W.gap ((Q.1 : Int) - P.1) ((Q.2 : Int) - P.2) (j - J)

variable (W d) in
/-- What the errors at a check count, with what follows. -/
def leave (y : Rat) (V : Check → Rat) (Q : Check) : Rat := rsum (errors W d Q) fun e => e.1 * (y ^ e.2.1 * reach V e.2.2)

variable (W d) in
/-- **One more error multiplies the ways by at most `rate`**, if each load `g` counts `y ^ g` and the ways on from a check `P` count `V P`. -/
structure Fades (y rate start : Rat) (V : Check → Rat) : Prop where
  y₀ : 0 ≤ y
  rate₀ : 0 ≤ rate
  far : ∀ P ∈ checks d, y ^ W.far d P.1 ≤ V P
  turn : ∀ J, ∀ P ∈ checks d, rsum (checks d) (fun Q => gaps W y J P Q * leave W d y V Q) ≤ rate * V P
  near : rsum (nearErrors W d) (fun e => e.1 * (y ^ e.2.1 * V e.2.2)) + rsum (checks d) (fun Q => y ^ W.near Q.1 * leave W d y V Q) ≤ start

section
variable {y rate start : Rat} {V : Check → Rat} (H : Fades W d y rate start V)
include H

theorem ride_fades (J n : Nat) : ∀ g o, Seen d o → ride W d J (y ^ ·) n g o ≤ rate ^ n * (y ^ g * reach V o) := by
  have y₀ := H.y₀
  induction n with
  | zero =>
    intro g o seen
    rw [Rat.pow_zero, Rat.one_mul]
    cases o with
    | none => rw [ride, reach, Option.elim_none, Rat.mul_one]; exact Rat.le_refl
    | some P => rw [ride, pow_add]; exact Rat.mul_le_mul_of_nonneg_left (H.far P (seen P rfl)) (Rat.pow_nonneg y₀)
  | succ n ih =>
    intro g o seen
    cases o with
    | none => exact Rat.mul_nonneg (Rat.pow_nonneg H.rate₀) (Rat.mul_nonneg (Rat.pow_nonneg y₀) (by show (0 : Rat) ≤ 1; decide))
    | some P =>
      have c₀ : 0 ≤ rate ^ n * y ^ g := Rat.mul_nonneg (Rat.pow_nonneg H.rate₀) (Rat.pow_nonneg y₀)
      refine Rat.le_trans (b := rate ^ n * y ^ g * rsum (checks d) fun Q => gaps W y J P Q * leave W d y V Q) ?_ ?_
      · rw [ride, ← rsum_mul]
        refine rsum_le fun Q hQ => ?_
        rw [leave, ← rsum_mul, ← rsum_mul]
        refine rsum_le fun e he => ?_
        refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (rsum_le fun j _ => ih _ _ (errors_seen hQ he)) Rat.natCast_nonneg) (le_of_same ?_)
        rw [rsum_congr (g := fun j : Nat => rate ^ n * y ^ g * (y ^ e.2.1 * reach V e.2.2) *
          y ^ W.gap ((Q.1 : Int) - P.1) ((Q.2 : Int) - P.2) (j - J)) fun j _ => by rw [pow_add, pow_add]; grind, rsum_mul, gaps]
        grind
      · refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (H.turn J P (seen P rfl)) c₀) (le_of_same ?_)
        rw [Rat.pow_succ]; show _ = _ * (_ * V P); grind

theorem crossing_fades (odd : d % 2 = 1) (hd : 2 ≤ d) (J n : Nat) : crossing W d J (y ^ ·) n ≤ rate ^ n * start := by
  refine Rat.le_trans ?_ (Rat.mul_le_mul_of_nonneg_left H.near (Rat.pow_nonneg H.rate₀))
  rw [crossing, Rat.mul_add]
  refine add_le ?_ ?_
  · rw [← rsum_mul]
    refine rsum_le fun e he => Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (ride_fades H J n _ _ fun P hP => by
      cases hP; exact near_seen odd hd he) Rat.natCast_nonneg) (le_of_same ?_)
    show _ * (_ * (_ * V e.2.2)) = _; grind
  · rw [← rsum_mul]
    refine rsum_le fun Q hQ => ?_
    rw [leave, ← rsum_mul, ← rsum_mul]
    refine rsum_le fun e he => Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (ride_fades H J n _ _ (errors_seen hQ he)) Rat.natCast_nonneg) (le_of_same ?_)
    rw [pow_add]; grind

/-- What more errors can do, if a load of at most `m` counts. -/
theorem crossing_upto (odd : d % 2 = 1) (hd : 2 ≤ d) {x : Rat} (x₀ : 0 ≤ x) (y₁ : y ≤ 1) (xy : x * y = 1) (J n m : Nat) :
    crossing W d J (upto m) n ≤ x ^ m * (rate ^ n * start) := by
  have scaled : ∀ n g o, ride W d J (fun g => x ^ m * y ^ g) n g o = x ^ m * ride W d J (y ^ ·) n g o := by
    intro n
    induction n with
    | zero => intro g o; cases o <;> rfl
    | succ n ih =>
      intro g o
      cases o with
      | none => exact (Rat.mul_zero _).symm
      | some P =>
        simp only [ride, ih, rsum_mul]
        rw [← rsum_mul]; refine rsum_congr fun Q _ => ?_
        rw [← rsum_mul]; exact rsum_congr fun e _ => by grind
  refine Rat.le_trans (crossing_mono (f' := fun g => x ^ m * y ^ g) (fun g => ?_) n)
    (Rat.le_trans (le_of_same ?_) (Rat.mul_le_mul_of_nonneg_left (crossing_fades H odd hd J n) (Rat.pow_nonneg x₀)))
  · unfold upto; split
    · next h =>
      have := Rat.mul_le_mul_of_nonneg_left (pow_split H.y₀ y₁ h) (Rat.pow_nonneg (n := m) x₀)
      rwa [← mul_pow, xy, one_pow'] at this
    · exact Rat.mul_nonneg (Rat.pow_nonneg x₀) (Rat.pow_nonneg H.y₀)
  · simp only [crossing, scaled]
    rw [Rat.mul_add, ← rsum_mul, ← rsum_mul]
    congr 1
    · exact rsum_congr fun e _ => by grind
    · refine rsum_congr fun Q _ => ?_
      rw [← rsum_mul]; exact rsum_congr fun e _ => by grind
end

/-- What layers further away than `T` can add, if a gap of `z` layers counts at most `Y ^ |z|`. -/
theorem layers_rest {h : Int → Rat} {Y : Rat} (h₀ : ∀ z, 0 ≤ h z) (Y₀ : 0 ≤ Y) (Y₁ : Y < 1) (le : ∀ z, h z ≤ Y ^ z.natAbs) (J T : Nat) :
    rsum (List.range (2 * J + 1)) (fun j : Nat => h (j - J)) ≤ rsum (List.range (2 * T + 1)) (fun j : Nat => h (j - T)) + 2 * (Y ^ (T + 1) * (1 - Y)⁻¹) := by
  let near (z : Int) : Rat := if z.natAbs ≤ T then h z else 0
  let far (z : Int) : Rat := if T < z.natAbs then Y ^ z.natAbs else 0
  have near₀ : ∀ z, 0 ≤ near z := fun z => by
    simp only [near]; split
    · exact h₀ z
    · exact Rat.le_refl
  have both : ∀ z, h z ≤ near z + far z := fun z => by
    simp only [near, far]
    by_cases c : z.natAbs ≤ T
    · rw [if_pos c, if_neg (Nat.not_lt.2 c), Rat.add_zero]; exact Rat.le_refl
    · rw [if_neg c, if_pos (Nat.lt_of_not_le c), Rat.zero_add]; exact le z
  have a := layers_cut (J := J) (T := T) near₀ fun z hz => if_neg (Nat.not_le.2 hz)
  have b : rsum (List.range (2 * T + 1)) (fun j : Nat => near (j - T)) = rsum (List.range (2 * T + 1)) fun j : Nat => h (j - T) :=
    rsum_congr fun j hj => if_pos (by have := List.mem_range.1 hj; omega)
  let tail (i : Nat) : Rat := if T ≤ i then Y ^ (i + 1) else 0
  have c : rsum (List.range (2 * J + 1)) (fun j : Nat => far (j - J)) = 2 * rsum (List.range J) tail := by
    induction J with
    | zero =>
      rw [List.range_zero, rsum_nil, Rat.mul_zero, show List.range (2 * 0 + 1) = [0] from rfl, rsum_cons, rsum_nil, Rat.add_zero]
      exact if_neg (Nat.not_lt.2 (Nat.zero_le _))
    | succ J ih =>
      have one : ∀ z : Int, z.natAbs = J + 1 → far z = tail J := fun z hz => by
        simp only [far, tail, hz]
        by_cases c : T ≤ J
        · rw [if_pos (Nat.lt_succ_of_le c), if_pos c]
        · rw [if_neg (by omega), if_neg c]
      rw [show 2 * (J + 1) + 1 = 2 * J + 1 + 1 + 1 by omega, List.range_succ_eq_map, rsum_cons, rsum_map, List.range_succ (n := 2 * J + 1), rsum_append,
        rsum_cons, rsum_nil, one _ (by omega), one _ (by omega),
        rsum_congr (g := fun j : Nat => far (j - J)) fun j _ => congrArg far (by omega), ih (layers_cut near₀ fun z hz => if_neg (Nat.not_le.2 hz)),
        show rsum (List.range (J + 1)) tail = rsum (List.range J) tail + (tail J + 0) by rw [List.range_succ, rsum_append]; rfl]
      generalize tail J = x; grind
  have tail₀ : ∀ i, 0 ≤ tail i := fun i => by
    simp only [tail]; split
    · exact Rat.pow_nonneg Y₀
    · exact Rat.le_refl
  have d : rsum (List.range J) tail ≤ Y ^ (T + 1) * (1 - Y)⁻¹ := by
    have more : rsum (List.range J) tail ≤ rsum (List.range (T + J)) tail :=
      rsum_le_range List.nodup_range (fun a ha => by have := List.mem_range.1 ha; omega) fun i _ => tail₀ i
    rw [List.range_add, rsum_append, rsum_map, rsum_congr (l := List.range T) (g := fun _ => 0) fun i hi => if_neg (by have := List.mem_range.1 hi; omega),
      rsum_zero, Rat.zero_add, rsum_congr (l := List.range J) (f := fun i => tail (T + i)) (g := fun i => Y ^ (T + 1 + i)) fun i _ => by
        simp only [tail]; rw [if_pos (Nat.le_add_right T i), Nat.add_right_comm]] at more
    exact Rat.le_trans more (geometric Y₀ Y₁ (T + 1) J)
  have sum := rsum_le (l := List.range (2 * J + 1)) fun (j : Nat) _ => both (j - J)
  rw [rsum_add, c] at sum
  rw [b] at a
  grind

/-- The gaps from check to check, up to any layer. -/
theorem gaps_le {y : Rat} (y₀ : 0 ≤ y) (y₁ : y ≤ 1) (Y₁ : y ^ W.time < 1) (J T : Nat) (P Q : Check) :
    gaps W y J P Q ≤ gaps W y T P Q + 2 * ((y ^ W.time) ^ (T + 1) * (1 - y ^ W.time)⁻¹) :=
  layers_rest (h := fun z => y ^ W.gap ((Q.1 : Int) - P.1) ((Q.2 : Int) - P.2) z) (fun _ => Rat.pow_nonneg y₀) (Rat.pow_nonneg y₀) Y₁
    (fun z => by rw [← pow_times, Nat.mul_comm]; exact pow_split y₀ y₁ (Weights.time_gap ..)) J T

/-- **The upper end as a sum.**  `count n` is a limit for the ways with `n + 1` errors, for `n < M`, and zero for less than `k` errors.  The rest is
for all ways with more errors. -/
theorem net_sum (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {k M : Nat} (few : k ≤ M + 1) {count : Nat → Rat} {p₀ c x y rate start : Rat}
    {V : Check → Rat} (H : Fades W d y rate start V) (start₀ : 0 ≤ start) (x₀ : 0 ≤ x) (y₁ : y ≤ 1) (xy : x * y = 1)
    (limit : ∀ n < M, ∀ J, crossing W d J (upto ((n + 1) * W.top)) n ≤ count n) (none : ∀ n, n + 1 < k → count n = 0) (pos : 0 < p₀)
    (fade : p₀ / 15 * x ^ W.top * rate < 1)
    (sum : rsum (List.range M) (fun n => (p₀ / 15) ^ (n + 1) * count n) +
      p₀ / 15 * x ^ W.top * start * ((p₀ / 15 * x ^ W.top * rate) ^ M * (1 - p₀ / 15 * x ^ W.top * rate)⁻¹) ≤ c)
    {p : Rat} (p₁ : 0 ≤ p) (p₂ : p ≤ p₀) {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) :
    Pr ((heavy W d r).Bad 0) ≤ (r + 1) * c * (p / p₀) ^ k := by
  obtain ⟨K, all⟩ := net_ways (r := r) good odd hd p₁ cover
  let t := p / p₀
  have ne : p₀ ≠ 0 := Rat.ne_of_gt pos
  have inv₀ : 0 ≤ p₀⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 pos)
  have t₀ : 0 ≤ t := by show 0 ≤ p / p₀; rw [Rat.div_def]; exact Rat.mul_nonneg p₁ inv₀
  have t₁ : t ≤ 1 := by
    show p / p₀ ≤ 1
    rw [Rat.div_def, ← Rat.mul_inv_cancel _ ne]; exact Rat.mul_le_mul_of_nonneg_right p₂ inv₀
  have p_eq : p / 15 = p₀ / 15 * t := by show _ = p₀ / 15 * (p / p₀); grind
  have q₀ : 0 ≤ p₀ / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg (Rat.le_of_lt pos) (by decide +kernel)
  have r₀ : (0 : Rat) ≤ r + 1 := by have := Rat.natCast_nonneg (a := r); grind
  have T₀ : 0 ≤ t ^ k := Rat.pow_nonneg t₀
  let a := p₀ / 15 * x ^ W.top
  have a₀ : 0 ≤ a := Rat.mul_nonneg q₀ (Rat.pow_nonneg x₀)
  let term (n : Nat) : Rat := (p / 15) ^ (n + 1) * crossing W d (d + r) (upto ((n + 1) * W.top)) n
  have term₀ : ∀ n, 0 ≤ term n := fun n => Rat.mul_nonneg (Rat.pow_nonneg (by rw [p_eq]; exact Rat.mul_nonneg q₀ t₀))
    (Rat.add_nonneg (rsum_nonneg fun _ _ => Rat.mul_nonneg Rat.natCast_nonneg (ride_nonneg (upto_nonneg _) ..))
      (rsum_nonneg fun _ _ => rsum_nonneg fun _ _ => Rat.mul_nonneg Rat.natCast_nonneg (ride_nonneg (upto_nonneg _) ..)))
  have first : ∀ n ∈ List.range M, term n ≤ t ^ k * ((p₀ / 15) ^ (n + 1) * count n) := fun n hn => by
    have le := limit n (List.mem_range.1 hn) (d + r)
    have w₀ : 0 ≤ (p₀ / 15) ^ (n + 1) := Rat.pow_nonneg q₀
    simp only [term]
    rw [p_eq, mul_pow]
    by_cases h : n + 1 < k
    · rw [none n h] at le ⊢
      have := Rat.mul_le_mul_of_nonneg_left le (Rat.mul_nonneg w₀ (Rat.pow_nonneg (n := n + 1) t₀))
      grind
    · have c₀ : 0 ≤ count n := Rat.le_trans (Rat.add_nonneg (rsum_nonneg fun _ _ => Rat.mul_nonneg Rat.natCast_nonneg (ride_nonneg (upto_nonneg _) ..))
        (rsum_nonneg fun _ _ => rsum_nonneg fun _ _ => Rat.mul_nonneg Rat.natCast_nonneg (ride_nonneg (upto_nonneg _) ..))) le
      have h₁ := Rat.mul_le_mul_of_nonneg_left le (Rat.mul_nonneg w₀ (Rat.pow_nonneg (n := n + 1) t₀))
      have h₂ := Rat.mul_le_mul_of_nonneg_left (pow_split t₀ t₁ (show k ≤ n + 1 by omega)) (Rat.mul_nonneg w₀ c₀)
      grind
  have second : ∀ i, term (M + i) ≤ t ^ k * (a * start) * (a * rate) ^ (M + i) := fun i => by
    have h := crossing_upto H odd (by omega) x₀ y₁ xy (d + r) (M + i) ((M + i + 1) * W.top)
    have w₀ : 0 ≤ (p₀ / 15) ^ (M + i + 1) := Rat.pow_nonneg q₀
    simp only [term]
    rw [p_eq, mul_pow]
    have big₀ : 0 ≤ x ^ ((M + i + 1) * W.top) * (rate ^ (M + i) * start) :=
      Rat.mul_nonneg (Rat.pow_nonneg x₀) (Rat.mul_nonneg (Rat.pow_nonneg H.rate₀) start₀)
    have h₁ := Rat.mul_le_mul_of_nonneg_left h (Rat.mul_nonneg w₀ (Rat.pow_nonneg (n := M + i + 1) t₀))
    have h₂ := Rat.mul_le_mul_of_nonneg_left (pow_split t₀ t₁ (show k ≤ M + i + 1 by omega)) (Rat.mul_nonneg w₀ big₀)
    have e : (p₀ / 15) ^ (M + i + 1) * (x ^ ((M + i + 1) * W.top) * (rate ^ (M + i) * start)) = a * start * (a * rate) ^ (M + i) := by
      rw [pow_times, mul_pow a rate, Rat.pow_succ, Rat.pow_succ,
        show a ^ (M + i) = (p₀ / 15) ^ (M + i) * (x ^ W.top) ^ (M + i) from mul_pow ..]
      show _ = p₀ / 15 * x ^ W.top * start * _; grind
    refine Rat.le_trans h₁ (Rat.le_trans (le_of_same ?_) (Rat.le_trans h₂ (le_of_same ?_)))
    · grind
    · rw [e]; grind
  have cut : rsum (List.range K) term ≤ rsum (List.range M) term + rsum (List.range K) fun i => term (M + i) := by
    have : rsum (List.range K) term ≤ rsum (List.range (M + K)) term := rsum_le_range List.nodup_range
      (fun a ha => by have := List.mem_range.1 ha; omega) fun n _ => term₀ n
    rwa [List.range_add, rsum_append, rsum_map] at this
  have head := rsum_le first
  have tail := rsum_le fun i (_ : i ∈ List.range K) => second i
  rw [rsum_mul] at head tail
  have more := Rat.mul_le_mul_of_nonneg_left (geometric (Rat.mul_nonneg a₀ H.rate₀) fade M K) (Rat.mul_nonneg T₀ (Rat.mul_nonneg a₀ start₀))
  have whole := Rat.mul_le_mul_of_nonneg_left sum T₀
  have total : rsum (List.range K) term ≤ t ^ k * c := by
    refine Rat.le_trans cut (Rat.le_trans (add_le head (Rat.le_trans tail more)) (Rat.le_trans (le_of_same ?_) whole))
    show _ + _ * (a * start) * ((a * rate) ^ M * (1 - a * rate)⁻¹) = _ * (_ + a * start * ((a * rate) ^ M * (1 - a * rate)⁻¹))
    grind
  refine Rat.le_trans all (Rat.le_trans (Rat.mul_le_mul_of_nonneg_left total r₀) (le_of_same ?_))
  show _ = (r + 1) * c * t ^ k; grind

end Memory
end LerProof
