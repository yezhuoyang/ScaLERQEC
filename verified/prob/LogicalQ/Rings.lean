import LogicalQ.FarErrors
import Mathlib.Data.Finset.SymmDiff
import Mathlib.Data.Nat.Choose.Sum
import Mathlib.Algebra.BigOperators.Field
/-!
# No decoder knows which half of a ring happened

A ring `z` is a set of `n` places that no check sees and that flips a logical operator.  The errors `T` and `T ⊕ z` have the same checks, so a decoder has one answer for both, and this
is the right one for at most one of them.  Each place has an error with the probability `p ≤ 1/2`, independent.  A decoder that takes the smaller part of `z` is not right with the probability

    F = ℙ[ more than half of the n places have an error ] + ½·ℙ[ just half of them ]

and no decoder is better.  `most p n` is this number.

* `turns_le`: a sign `g` that changes with each of some rings without a common place has a mean of at most `(1 − 2F)·(1 − 2F)·…`, with one factor for each ring.
* `rings_least`: so for two logical operators, each with its own rings: `ℙ[not right] ≥ 1 − (1 + (1 − 2F)ᵃ + (1 − 2F)ᵇ + (1 − 2F)ᶜ)/4`, for every decoder, with `a` and `b` rings
  for the two operators and `c` rings that flip one of them.  If all `a + b` rings have no common place, this is `1 − (1 + (1 − 2F)ᵃ)/2·(1 + (1 − 2F)ᵇ)/2`.
-/
set_option linter.unnecessarySeqFocus false
namespace LogicalQ.Layers.Far
open Finset

/-- `1` for more than half of `n`, and `½` for just half -/
noncomputable def overHalf (n k : ℕ) : ℝ := if n < 2 * k then 1 else if n = 2 * k then 1 / 2 else 0
/-- **F**: more than half of `n` places have an error, and just half of them counts ½: `Σ_{2k > n} C(n, k)·pᵏ·(1 − p)ⁿ⁻ᵏ + ½·C(n, n/2)·(p·(1 − p))^(n/2)`, the last term for even `n` -/
noncomputable def most (p : ℝ) (n : ℕ) : ℝ := ∑ k ∈ range (n + 1), overHalf n k * (n.choose k * (p ^ k * (1 - p) ^ (n - k)))

variable {ι : Type*} [DecidableEq ι] {p : ℝ} {z : Finset ι}

/-- The probability of just the errors `A` of `z` -/
noncomputable def part (p : ℝ) (z A : Finset ι) : ℝ := p ^ #A * (1 - p) ^ (#z - #A)

theorem overHalf_other {n k : ℕ} (h : k ≤ n) : 1 - 2 * overHalf n (n - k) = -(1 - 2 * overHalf n k) := by
  unfold overHalf
  split_ifs <;> first | omega | norm_num

omit [DecidableEq ι] in
theorem parts_all (p : ℝ) (z : Finset ι) : ∑ A ∈ z.powerset, part p z A = 1 := by
  have := sum_pow_mul_eq_add_pow p (1 - p) z
  simpa only [part, add_sub_cancel, one_pow] using this

omit [DecidableEq ι] in
/-- `1 − 2F`, as a sum over all parts of a ring -/
theorem lead_sum (p : ℝ) (z : Finset ι) : ∑ A ∈ z.powerset, (1 - 2 * overHalf #z #A) * part p z A = 1 - 2 * most p #z := by
  have e : ∑ A ∈ z.powerset, overHalf #z #A * part p z A = most p #z := by
    rw [most]
    refine (sum_powerset_apply_card (fun k => overHalf #z k * (p ^ k * (1 - p) ^ (#z - k))) (x := z)).trans ?_
    exact sum_congr rfl fun k _ => by rw [nsmul_eq_mul]; ring
  calc _ = ∑ A ∈ z.powerset, part p z A - 2 * ∑ A ∈ z.powerset, overHalf #z #A * part p z A := by
        rw [mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun A _ => by ring
    _ = _ := by rw [parts_all, e]

/-- The other part of the ring in the place of this one -/
theorem sum_other (z : Finset ι) (f : Finset ι → ℝ) : ∑ A ∈ z.powerset, f (z \ A) = ∑ A ∈ z.powerset, f A :=
  sum_nbij' (z \ ·) (z \ ·) (fun A _ => mem_powerset.2 sdiff_subset) (fun A _ => mem_powerset.2 sdiff_subset) (fun A hA => by simpa using Finset.sdiff_sdiff_eq_self (mem_powerset.1 hA))
    (fun A hA => by simpa using Finset.sdiff_sdiff_eq_self (mem_powerset.1 hA)) fun A _ => rfl

theorem part_other {A : Finset ι} (h : A ⊆ z) : part p z (z \ A) = p ^ (#z - #A) * (1 - p) ^ #A := by
  have := card_le_card h
  rw [part, card_sdiff_of_subset h, Nat.sub_sub_self this]

/-- The smaller part is more likely. -/
theorem part_sign (h0 : 0 ≤ p) (h1 : p ≤ 1 / 2) {A : Finset ι} (h : A ⊆ z) : |part p z A - part p z (z \ A)| = (1 - 2 * overHalf #z #A) * (part p z A - part p z (z \ A)) := by
  have q : p ≤ 1 - p := by linarith
  have q0 : 0 ≤ 1 - p := by linarith
  have le := card_le_card h
  rw [part_other h, part]
  -- the larger power of `1 − p` wins
  have better : ∀ a b : ℕ, a ≤ b → p ^ b * (1 - p) ^ a ≤ p ^ a * (1 - p) ^ b := fun a b ab => by
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le ab
    rw [pow_add, pow_add]
    have := pow_le_pow_left₀ h0 q k
    have : 0 ≤ p ^ a * (1 - p) ^ a := by positivity
    nlinarith
  unfold overHalf
  split_ifs with h2 h3
  · rw [abs_of_nonpos (by have := better (#z - #A) #A (by omega); linarith)]; ring
  · rw [show #z - #A = #A by omega]; simp
  · rw [abs_of_nonneg (by have := better #A (#z - #A) (by omega); linarith)]; ring

/-- **One ring**: if `G` changes its sign from a part of the ring to the other part, and is at most `M`, its mean is at most `(1 − 2F)·M`. -/
theorem ring_le (h0 : 0 ≤ p) (h1 : p ≤ 1 / 2) {G : Finset ι → ℝ} {M : ℝ} (turn : ∀ A ⊆ z, G (z \ A) = -G A) (small : ∀ A ⊆ z, |G A| ≤ M) :
    ∑ A ∈ z.powerset, part p z A * G A ≤ (1 - 2 * most p #z) * M := by
  have two : 2 * ∑ A ∈ z.powerset, part p z A * G A = ∑ A ∈ z.powerset, (part p z A - part p z (z \ A)) * G A := by
    have := sum_other z fun A => part p z A * G A
    rw [two_mul]
    nth_rw 2 [← this]
    rw [← sum_add_distrib]
    exact sum_congr rfl fun A hA => by rw [turn A (mem_powerset.1 hA)]; ring
  have each : ∑ A ∈ z.powerset, (part p z A - part p z (z \ A)) * G A ≤ ∑ A ∈ z.powerset, (1 - 2 * overHalf #z #A) * (part p z A - part p z (z \ A)) * M := sum_le_sum fun A hA => by
    have hA := mem_powerset.1 hA
    rw [← part_sign h0 h1 hA]
    calc _ ≤ |(part p z A - part p z (z \ A)) * G A| := le_abs_self _
      _ = |part p z A - part p z (z \ A)| * |G A| := abs_mul _ _
      _ ≤ _ := mul_le_mul_of_nonneg_left (small A hA) (abs_nonneg _)
  have value : ∑ A ∈ z.powerset, (1 - 2 * overHalf #z #A) * (part p z A - part p z (z \ A)) * M = 2 * ((1 - 2 * most p #z) * M) := by
    have back : ∑ A ∈ z.powerset, (1 - 2 * overHalf #z #A) * part p z (z \ A) = -∑ A ∈ z.powerset, (1 - 2 * overHalf #z #A) * part p z A := by
      rw [← sum_other z fun A => (1 - 2 * overHalf #z #A) * part p z A, ← sum_neg_distrib]
      exact sum_congr rfl fun A hA => by
        have hA := mem_powerset.1 hA
        rw [card_sdiff_of_subset hA, overHalf_other (card_le_card hA)]; ring
    rw [← sum_mul]
    have : ∑ A ∈ z.powerset, (1 - 2 * overHalf #z #A) * (part p z A - part p z (z \ A)) = 2 * (1 - 2 * most p #z) := by
      calc _ = ∑ A ∈ z.powerset, (1 - 2 * overHalf #z #A) * part p z A - ∑ A ∈ z.powerset, (1 - 2 * overHalf #z #A) * part p z (z \ A) := by
            rw [← sum_sub_distrib]; exact sum_congr rfl fun A _ => by ring
        _ = _ := by rw [back, lead_sum]; ring
    rw [this]; ring
  linarith

/-- `0 ≤ 1 − 2F` -/
theorem lead_nonneg (h0 : 0 ≤ p) (h1 : p ≤ 1 / 2) (z : Finset ι) : 0 ≤ 1 - 2 * most p #z := by
  have half : 2 * (1 - 2 * most p #z) = ∑ A ∈ z.powerset, |part p z A - part p z (z \ A)| := by
    have back : ∑ A ∈ z.powerset, (1 - 2 * overHalf #z #A) * part p z (z \ A) = -∑ A ∈ z.powerset, (1 - 2 * overHalf #z #A) * part p z A := by
      rw [← sum_other z fun A => (1 - 2 * overHalf #z #A) * part p z A, ← sum_neg_distrib]
      exact sum_congr rfl fun A hA => by
        have hA := mem_powerset.1 hA
        rw [card_sdiff_of_subset hA, overHalf_other (card_le_card hA)]; ring
    rw [sum_congr rfl fun A hA => part_sign h0 h1 (mem_powerset.1 hA), sum_congr rfl fun A _ => mul_sub _ _ _, sum_sub_distrib, back, lead_sum]; ring
  have : 0 ≤ ∑ A ∈ z.powerset, |part p z A - part p z (z \ A)| := sum_nonneg fun A _ => abs_nonneg _
  linarith

variable [Fintype ι] {r : ι → ℝ}

omit [Fintype ι] in
/-- The errors in `z` and the others are independent. -/
theorem chance_cut {S A B : Finset ι} (rate : ∀ i ∈ z, r i = p) (hz : z ⊆ S) (hA : A ⊆ z) (hB : B ⊆ S \ z) : chance r S (A ∪ B) = part p z A * chance r (S \ z) B := by
  have apart : Disjoint A B := disjoint_left.2 fun i a b => (mem_sdiff.1 (hB b)).2 (hA a)
  have rest : S \ (A ∪ B) = (z \ A) ∪ ((S \ z) \ B) := by
    ext i; simp only [mem_sdiff, mem_union]
    constructor
    · rintro ⟨s, no⟩
      by_cases i ∈ z
      · exact .inl ⟨‹_›, fun a => no (.inl a)⟩
      · exact .inr ⟨⟨s, ‹_›⟩, fun b => no (.inr b)⟩
    · rintro (⟨a, b⟩ | ⟨⟨a, b⟩, c⟩)
      · exact ⟨hz a, fun h => h.elim b fun x => (mem_sdiff.1 (hB x)).2 a⟩
      · exact ⟨a, fun h => h.elim (fun x => b (hA x)) c⟩
  have apart' : Disjoint (z \ A) ((S \ z) \ B) := disjoint_left.2 fun i a b => (mem_sdiff.1 (mem_sdiff.1 b).1).2 (mem_sdiff.1 a).1
  have a : ∏ i ∈ A, r i = p ^ #A := (prod_congr rfl fun i hi => rate i (hA hi)).trans (prod_const p)
  have b : ∏ i ∈ z \ A, (1 - r i) = (1 - p) ^ (#z - #A) := by
    rw [← card_sdiff_of_subset hA, ← prod_const]; exact prod_congr rfl fun i hi => by rw [rate i (mem_sdiff.1 hi).1]
  rw [chance, chance, part, rest, prod_union apart, prod_union apart', a, b]
  ring

omit [Fintype ι] in
/-- A sum over all errors: first over those in `z`, and then over the others -/
theorem sum_cut {S : Finset ι} (rate : ∀ i ∈ z, r i = p) (hz : z ⊆ S) (g : Finset ι → ℝ) :
    ∑ T ∈ S.powerset, chance r S T * g T = ∑ A ∈ z.powerset, part p z A * ∑ B ∈ (S \ z).powerset, chance r (S \ z) B * g (A ∪ B) := by
  simp only [mul_sum]
  rw [← sum_product']
  refine (sum_nbij' (fun x => x.1 ∪ x.2) (fun T => (T ∩ z, T \ z)) (fun x hx => ?_) (fun T hT => ?_) (fun x hx => ?_) (fun T hT => ?_) fun x hx => ?_).symm
  · obtain ⟨a, b⟩ := mem_product.1 hx
    exact mem_powerset.2 (union_subset ((mem_powerset.1 a).trans hz) ((mem_powerset.1 b).trans sdiff_subset))
  · have hT := mem_powerset.1 hT
    exact mem_product.2 ⟨mem_powerset.2 inter_subset_right, mem_powerset.2 (sdiff_subset_sdiff hT (Subset.refl _))⟩
  · obtain ⟨a, b⟩ := mem_product.1 hx
    have a := mem_powerset.1 a; have b := mem_powerset.1 b
    have out : ∀ i ∈ x.2, i ∉ z := fun i hi => (mem_sdiff.1 (b hi)).2
    refine Prod.ext ?_ ?_ <;> ext i <;> simp only [mem_inter, mem_union, mem_sdiff]
    · exact ⟨fun h => h.1.elim id fun k => absurd h.2 (out i k), fun h => ⟨.inl h, a h⟩⟩
    · exact ⟨fun h => h.1.elim (fun k => absurd (a k) h.2) id, fun h => ⟨.inr h, out i h⟩⟩
  · show T ∩ z ∪ T \ z = T
    ext i; simp only [mem_inter, mem_union, mem_sdiff]; tauto
  · obtain ⟨a, b⟩ := mem_product.1 hx
    show part p z x.1 * (chance r (S \ z) x.2 * g (x.1 ∪ x.2)) = chance r S (x.1 ∪ x.2) * g (x.1 ∪ x.2)
    rw [chance_cut rate hz (mem_powerset.1 a) (mem_powerset.1 b), mul_assoc]

/-- **Many rings without a common place**: a sign that changes with each of them has a mean of at most one factor `1 − 2F` for each ring. -/
theorem turns_le (h0 : 0 ≤ p) (h1 : p ≤ 1 / 2) (pos : ∀ i, 0 ≤ r i) (one : ∀ i, r i ≤ 1) : ∀ (Z : List (Finset ι)) (S : Finset ι) (g : Finset ι → ℝ), Z.Pairwise Disjoint → (∀ z ∈ Z, z ⊆ S) →
    (∀ z ∈ Z, ∀ i ∈ z, r i = p) → (∀ T ⊆ S, |g T| ≤ 1) → (∀ z ∈ Z, ∀ T ⊆ S, g (symmDiff T z) = -g T) → ∑ T ∈ S.powerset, chance r S T * g T ≤ (Z.map fun z => 1 - 2 * most p #z).prod
  | [], S, g, _, _, _, small, _ => by
    rw [List.map_nil, List.prod_nil, ← chance_all r S]
    exact sum_le_sum fun T hT => mul_le_of_le_one_right (chance_nonneg pos one _ _) ((le_abs_self _).trans (small T (mem_powerset.1 hT)))
  | z :: Z, S, g, apart, inside, rate, small, turn => by
    obtain ⟨apart, others⟩ := List.pairwise_cons.1 apart
    have hz : z ⊆ S := inside z List.mem_cons_self
    have rate_z := rate z List.mem_cons_self
    -- the mean over the errors outside of `z`
    let G : Finset ι → ℝ := fun A => ∑ B ∈ (S \ z).powerset, chance r (S \ z) B * g (A ∪ B)
    have cut : ∑ T ∈ S.powerset, chance r S T * g T = ∑ A ∈ z.powerset, part p z A * G A := sum_cut rate_z hz g
    -- the other rings
    have inside' : ∀ y ∈ Z, y ⊆ S \ z := fun y hy i hi => mem_sdiff.2 ⟨inside y (List.mem_cons_of_mem _ hy) hi, fun h => disjoint_left.1 (apart y hy) h hi⟩
    have below : ∀ A ⊆ z, ∀ B ⊆ S \ z, A ∪ B ⊆ S := fun A hA B hB => union_subset (hA.trans hz) (hB.trans sdiff_subset)
    have rest (s : ℝ) (hs : |s| = 1) (A : Finset ι) (hA : A ⊆ z) : s * G A ≤ (Z.map fun z => 1 - 2 * most p #z).prod := by
      have := turns_le h0 h1 pos one Z (S \ z) (fun B => s * g (A ∪ B)) others inside' (fun y hy => rate y (List.mem_cons_of_mem _ hy))
        (fun B hB => by rw [abs_mul, hs, one_mul]; exact small _ (below A hA B hB)) fun y hy B hB => by
          have e : A ∪ symmDiff B y = symmDiff (A ∪ B) y := by
            ext i
            have : i ∈ A → i ∉ y := fun a b => disjoint_left.1 (apart y hy) (hA a) b
            simp only [mem_union, mem_symmDiff]; tauto
          show s * g (A ∪ symmDiff B y) = -(s * g (A ∪ B))
          rw [e, turn y (List.mem_cons_of_mem _ hy) _ (below A hA B hB)]; ring
      refine le_trans (le_of_eq ?_) this
      simp only [G, mul_sum]; exact sum_congr rfl fun B _ => by ring
    rw [cut, List.map_cons, List.prod_cons]
    refine ring_le h0 h1 (fun A hA => ?_) fun A hA => ?_
    · simp only [G, ← sum_neg_distrib]
      refine sum_congr rfl fun B hB => ?_
      have hB := mem_powerset.1 hB
      have e : z \ A ∪ B = symmDiff (A ∪ B) z := by
        ext i
        have : i ∈ B → i ∉ z := fun b => (mem_sdiff.1 (hB b)).2
        have : i ∈ A → i ∈ z := fun a => hA a
        simp only [mem_union, mem_symmDiff, mem_sdiff]; tauto
      rw [e, turn z List.mem_cons_self _ (below A hA B hB)]; ring
    · rw [abs_le]
      have a := rest 1 (by norm_num) A hA; have b := rest (-1) (by norm_num) A hA
      constructor <;> linarith

/-- `−1` for a bit of the answer that is not right, and `1` for one that is -/
def sign (b : Bool) : ℝ := if b then -1 else 1

/-- **Two bits of an answer**: `x₀ T` and `x₁ T` say which of them is not right after the errors `T`.  Each ring of `Z₀` changes the first one, each ring of `Z₁` the second one, and each
ring of `Z₂` just one of them. -/
theorem rings_least (h0 : 0 ≤ p) (h1 : p ≤ 1 / 2) (rate : ∀ i, r i = p) {n : ℕ} {x₀ x₁ : Finset ι → Bool} {Z₀ Z₁ Z₂ : List (Finset ι)} (size : ∀ z ∈ Z₀ ++ Z₁ ++ Z₂, #z = n)
    (apart₀ : Z₀.Pairwise Disjoint) (apart₁ : Z₁.Pairwise Disjoint) (apart₂ : Z₂.Pairwise Disjoint) (turn₀ : ∀ z ∈ Z₀, ∀ T, x₀ (symmDiff T z) = !x₀ T)
    (turn₁ : ∀ z ∈ Z₁, ∀ T, x₁ (symmDiff T z) = !x₁ T) (turn₂ : ∀ z ∈ Z₂, ∀ T, (x₀ (symmDiff T z) ^^ x₁ (symmDiff T z)) = !(x₀ T ^^ x₁ T)) :
    1 - (1 + (1 - 2 * most p n) ^ Z₀.length + (1 - 2 * most p n) ^ Z₁.length + (1 - 2 * most p n) ^ Z₂.length) / 4 ≤
      ∑ T ∈ univ.filter (fun T => x₀ T || x₁ T), chance r univ T := by
  have pos : ∀ i, 0 ≤ r i := fun i => rate i ▸ h0
  have one : ∀ i, r i ≤ 1 := fun i => by rw [rate i]; linarith
  have mean (x : Finset ι → Bool) (Z : List (Finset ι)) (size : ∀ z ∈ Z, #z = n) (apart : Z.Pairwise Disjoint) (turn : ∀ z ∈ Z, ∀ T, x (symmDiff T z) = !x T) :
      ∑ T ∈ univ.powerset, chance r univ T * sign (x T) ≤ (1 - 2 * most p n) ^ Z.length := by
    refine (turns_le h0 h1 pos one Z univ (fun T => sign (x T)) apart (fun _ _ => subset_univ _) (fun _ _ i _ => rate i) (fun T _ => ?_) fun z hz T _ => ?_).trans (le_of_eq ?_)
    · show |sign (x T)| ≤ 1; unfold sign; split_ifs <;> simp
    · simp only [turn z hz T, sign]; cases x T <;> simp
    · rw [List.map_congr_left fun z hz => by rw [size z hz], List.map_const', List.prod_replicate]
  have a := mean x₀ Z₀ (fun z hz => size z (by simp [hz])) apart₀ turn₀
  have b := mean x₁ Z₁ (fun z hz => size z (by simp [hz])) apart₁ turn₁
  have c := mean (fun T => x₀ T ^^ x₁ T) Z₂ (fun z hz => size z (by simp [hz])) apart₂ turn₂
  have all := chance_all r (univ : Finset ι)
  rw [powerset_univ] at a b c all
  have right : ∑ T ∈ univ.filter (fun T => x₀ T || x₁ T), chance r univ T = ∑ T, chance r univ T - (∑ T, chance r univ T + ∑ T, chance r univ T * sign (x₀ T) +
      ∑ T, chance r univ T * sign (x₁ T) + ∑ T, chance r univ T * sign (x₀ T ^^ x₁ T)) / 4 := by
    rw [sum_filter, ← sum_add_distrib, ← sum_add_distrib, ← sum_add_distrib, Finset.sum_div, ← sum_sub_distrib]
    refine sum_congr rfl fun T _ => ?_
    unfold sign; cases x₀ T <;> cases x₁ T <;> simp <;> ring
  rw [right, all]
  linarith
end LogicalQ.Layers.Far
