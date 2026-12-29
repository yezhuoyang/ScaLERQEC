import Mathlib.Algebra.BigOperators.Field
import LogicalQ.Characters
import LogicalQ.StepsKept
/-!
# How likely it is that nothing is flipped, one place after the other

`Characters` has this probability as the mean over all sets `χ` of outputs of a product over the places.  A place has the factor

    1 − 2·ℙ[ its error flips an odd number of the outputs in χ ]

If each of its errors is a product of a few generators and all products are equally likely, this factor is 1 if `χ` has an even number of common bits with every generator, and
otherwise one number that does not depend on `χ`.

For the sum, a table has a slot for each bit `χ·a` that is open: `a` is the name of the slot, and the table has an entry for each value of all these bits.  A place multiplies the
entries, and a bit that no later place needs is averaged.  This file has the exact steps, without rounding.
-/
namespace LogicalQ.Noise.Spectrum
open Characters LerProof LerProof.Syndromes

variable {D : ℕ}
/-- The errors at one place: how likely each one is, as a numerator, and what it flips -/
abbrev Errors := LerProof.Syndromes.Kind

/-! ## The mean over all sets of outputs -/

/-- How likely it is that the error at this place flips an odd number of the outputs in `χ`, as a numerator -/
def hits (χ : ℕ → Bool) (c : List (ℕ × ℕ)) : ℕ := (c.map fun a => if χ a.2 then a.1 else 0).sum
/-- The factor of a place -/
def factor (den : ℕ) (D χ : ℕ) (c : Errors) : ℚ := 1 - 2 * hits (oddIn D χ) c / den
def product (den D χ : ℕ) (S : List Errors) : ℚ := (S.map (factor den D χ)).prod

/-- `(−1)^(χ·v)` -/
def sgn (D χ v : ℕ) : ℚ := if oddIn D χ v then -1 else 1
theorem sgn_xor (χ a b : ℕ) : sgn D χ (a ^^^ b) = sgn D χ a * sgn D χ b := by
  unfold sgn; rw [oddIn_xor]; cases oddIn D χ a <;> cases oddIn D χ b <;> simp
theorem sgn_zero (χ : ℕ) : sgn D χ 0 = 1 := by simp [sgn, oddIn_zero]

theorem sum_sgn (v : ℕ) : ∑ χ ∈ Finset.range (2 ^ D), sgn D χ v = if v % 2 ^ D = 0 then 2 ^ D else 0 := by
  have h := sum_sign v D
  have one (χ : ℕ) : Characters.sign D χ v = ((sgn D χ v : ℚ) : ℝ) := by unfold Characters.sign sgn; split <;> simp
  simp only [one] at h
  rw [← Rat.cast_sum] at h
  have : (((if v % 2 ^ D = 0 then 2 ^ D else 0 : ℚ)) : ℝ) = if v % 2 ^ D = 0 then 2 ^ D else 0 := by split <;> simp
  exact_mod_cast h.trans this.symm

theorem rsum_eq {α : Type} (l : List α) (f : α → ℚ) : rsum l f = (l.map f).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [rsum_cons, ih, List.map_cons, List.sum_cons]

/-- The mean of the sign over all errors is the product. -/
theorem mean_sgn (den χ : ℕ) : ∀ (S : List Errors) (v : ℕ), mean den S (sgn D χ) v = sgn D χ v * product den D χ S
  | [], v => by simp [mean, product]
  | c :: S, v => by
    have ih := mean_sgn den χ S
    have one : ∀ c : Errors, rsum c (fun a => (a.1 : ℚ) / den * (sgn D χ (v ^^^ a.2) * product den D χ S - sgn D χ v * product den D χ S)) =
        sgn D χ v * product den D χ S * (-(2 * hits (oddIn D χ) c / den)) := by
      intro c
      induction c with
      | nil => simp [hits, rsum]
      | cons a c ih =>
        rw [rsum_cons, ih, sgn_xor]
        simp only [hits, List.map_cons, List.sum_cons, Nat.cast_add]
        have : sgn D χ a.2 = 1 - 2 * if oddIn D χ a.2 then 1 else 0 := by unfold sgn; split <;> norm_num
        rw [this]
        split <;> push_cast <;> ring
    show after den c (mean den S (sgn D χ)) v = _
    rw [show mean den S (sgn D χ) = fun v => sgn D χ v * product den D χ S from funext ih, after, one]
    simp only [product, List.map_cons, List.prod_cons, factor]; ring

theorem mean_sum {ι : Type} (den : ℕ) (I : Finset ι) (k : ι → ℚ) (g : ι → ℕ → ℚ) : ∀ (S : List Errors) (v : ℕ),
    mean den S (fun v => ∑ i ∈ I, k i * g i v) v = ∑ i ∈ I, k i * mean den S (g i) v
  | [], v => rfl
  | c :: S, v => by
    show after den c (mean den S _) v = ∑ i ∈ I, k i * after den c (mean den S (g i)) v
    rw [show mean den S (fun v => ∑ i ∈ I, k i * g i v) = fun v => ∑ i ∈ I, k i * mean den S (g i) v from funext (mean_sum den I k g S)]
    unfold after
    simp only [mul_add, Finset.sum_add_distrib]
    congr 1
    induction c with
    | nil => simp [rsum]
    | cons a c ih =>
      simp only [rsum_cons, ih, mul_add, Finset.sum_add_distrib]
      congr 1
      rw [← Finset.sum_sub_distrib, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring

/-- **The probability that no output is flipped is the mean of the products.** -/
theorem mean_none (den : ℕ) (S : List Errors) : mean den S (fun v => ind (v % 2 ^ D = 0)) 0 = (∑ χ ∈ Finset.range (2 ^ D), product den D χ S) / 2 ^ D := by
  have two : (2 : ℚ) ^ D ≠ 0 := by positivity
  have : (fun v => ind (v % 2 ^ D = 0)) = fun v => ∑ χ ∈ Finset.range (2 ^ D), 1 / 2 ^ D * sgn D χ v := by
    funext v
    rw [← Finset.mul_sum, sum_sgn]
    unfold ind; split
    · field_simp
    · simp
  rw [this, mean_sum, ← Finset.mul_sum]
  simp only [mean_sgn, sgn_zero, one_mul]
  ring

/-! ## The names of the slots -/

/-- The entry of the table for `χ`: bit `j` is `χ·a`, where `a` is the name of the slot `j`. -/
def look (D χ : ℕ) : List ℕ → ℕ
  | [] => 0
  | a :: σ => (oddIn D χ a).toNat + 2 * look D χ σ

theorem look_testBit (χ : ℕ) : ∀ (σ : List ℕ) (j : ℕ), (look D χ σ).testBit j = oddIn D χ (σ.getD j 0)
  | [], j => by simp [look, oddIn_zero]
  | a :: σ, 0 => by simp [look]; cases oddIn D χ a <;> simp
  | a :: σ, j + 1 => by
    rw [look, Nat.testBit_succ, List.getD_cons_succ, ← look_testBit χ σ j]
    congr 1; cases oddIn D χ a
    · simp
    · simp; omega
theorem look_lt (χ : ℕ) : ∀ σ : List ℕ, look D χ σ < 2 ^ σ.length
  | [] => by simp [look]
  | a :: σ => by have := look_lt χ σ; rw [look, List.length_cons, pow_succ]; cases oddIn D χ a <;> simp <;> omega

/-- The XOR of the names of some slots -/
def joined (σ : List ℕ) (bs : List ℕ) : ℕ := bs.foldr (fun b v => σ.getD b 0 ^^^ v) 0
theorem oddIn_joined (χ : ℕ) (σ : List ℕ) : ∀ bs, oddIn D χ (joined σ bs) = Kept.odd bs (look D χ σ)
  | [] => by simp [joined, Kept.odd, oddIn_zero]
  | b :: bs => by
    show oddIn D χ (σ.getD b 0 ^^^ joined σ bs) = ((look D χ σ).testBit b ^^ Kept.odd bs _)
    rw [oddIn_xor, look_testBit, oddIn_joined χ σ bs]

/-! ## A place that is a product of a few generators -/

/-- The errors at a place: how likely each one is, and of which generators it is the product -/
abbrev Even := List (ℕ × List ℕ)
/-- The numerators of the errors that flip an odd number of the outputs, if `x` says this of the generators -/
def share (p : Even) (x : ℕ) : ℕ := (p.map fun a => if Kept.odd a.2 x then a.1 else 0).sum
/-- For `m` generators the share is 0 if `x = 0`, and otherwise it does not depend on `x`. -/
def even (m : ℕ) (p : Even) : Bool := (List.range (2 ^ m)).all fun x => Nat.beq (share p x) (if Nat.beq x 0 then 0 else share p 1)
/-- What the errors flip, if the generators flip `G` -/
def told (G : List ℕ) (p : Even) : Errors := p.map fun a => (a.1, joined G a.2)

theorem hits_told (χ : ℕ) (G : List ℕ) (p : Even) : hits (oddIn D χ) (told G p) = share p (look D χ G) := by
  simp [hits, told, share, List.map_map, Function.comp_def, oddIn_joined]

theorem factor_told {m : ℕ} {G : List ℕ} (len : G.length = m) {p : Even} (h : even m p = true) (den χ : ℕ) :
    factor den D χ (told G p) = if look D χ G = 0 then (1 : ℚ) else 1 - 2 * share p 1 / den := by
  subst len
  have h := Nat.eq_of_beq_eq_true (List.all_eq_true.1 h _ (List.mem_range.2 (look_lt (D := D) χ G)))
  rw [factor, hits_told, h]
  split_ifs with a b b
  · simp
  · exact absurd (Nat.eq_of_beq_eq_true a) b
  · rw [b] at a; exact absurd rfl a
  · rfl

/-- The generators are products of slots. -/
def some (gens : List (List ℕ)) (u : ℕ) : Bool := gens.any fun g => Kept.odd g u
theorem look_gens (χ : ℕ) (σ : List ℕ) : ∀ gens : List (List ℕ), (look D χ (gens.map (joined σ)) = 0) ↔ some gens (look D χ σ) = false
  | [] => by simp [look, some]
  | g :: gens => by
    have ih := look_gens χ σ gens
    rw [List.map_cons, look, oddIn_joined]
    simp only [some, List.any_cons, Bool.or_eq_false_iff] at ih ⊢
    rw [← ih]
    cases Kept.odd g (look D χ σ) <;> simp

/-! ## The steps -/

/-- One step of the sum -/
inductive Step
  /-- These places have the same generators.  `C / 2 ^ t` is their factor together, rounded down. -/
  | times (C : ℕ) (gens : List (List ℕ)) (places : List Even)
  /-- The mean over the slot `j`: the sets `χ` and `χ + φ` differ only in this slot, and in no later place.  Then the slot gets the name `a`. -/
  | next (j a : ℕ) (φ : List ℕ)
  /-- One more slot -/
  | grow (a : ℕ)
  /-- The mean over the last slot, which is free then -/
  | drop (φ : List ℕ)
  /-- The last slot has the name 0, so its bit is always 0. -/
  | cut

/-- The factor of some places together, for a set `χ` that has an odd number of common bits with a generator -/
def together (den : ℕ) (places : List Even) : ℚ := (places.map fun p => (1 : ℚ) - 2 * share p 1 / den).prod

/-- **The exact steps**: `n` slots, and the entries -/
def exact (den : ℕ) : Step → ℕ × (ℕ → ℚ) → ℕ × (ℕ → ℚ)
  | .times _ gens places, (n, f) => (n, fun u => if some gens u then f u * together den places else f u)
  | .next j _ _, (n, f) => (n, fun u => (f u + f (u ^^^ 2 ^ j)) / 2)
  | .grow _, (n, f) => (n + 1, fun u => f (u % 2 ^ n))
  | .drop _, (n, f) => (n - 1, fun u => (f u + f (u + 2 ^ (n - 1))) / 2)
  | .cut, (n, f) => (n - 1, f)

/-- `φ` has an even number of common bits with all of these. -/
def apart (φ : List ℕ) (l : List ℕ) : Bool := l.all fun a => !Kept.odd φ a

/-- **The places that the steps are about**, if the slots have the names `σ`, and the names that come later.  In the end there is no slot. -/
def about : List Step → List ℕ → Option (List Errors × List ℕ)
  | [], σ => if σ.isEmpty then .some ([], []) else none
  | .times _ gens places :: l, σ => if places.all (even gens.length) then (about l σ).map fun r => (places.map (told (gens.map (joined σ))) ++ r.1, r.2) else none
  | .next j a φ :: l, σ => (about l (σ.set j a)).bind fun r =>
      if Nat.blt j σ.length && Kept.odd φ (σ.getD j 0) && apart φ (σ.eraseIdx j) && apart φ (a :: r.2) then .some (r.1, a :: r.2) else none
  | .grow a :: l, σ => (about l (σ ++ [a])).map fun r => (r.1, a :: r.2)
  | .drop φ :: l, σ => (about l σ.dropLast).bind fun r =>
      if !σ.isEmpty && Kept.odd φ (σ.getLastD 0) && apart φ σ.dropLast && apart φ r.2 then .some r else none
  | .cut :: l, σ => if !σ.isEmpty && Nat.beq (σ.getLastD 0) 0 then about l σ.dropLast else none

/-! ### Another set `χ` -/

/-- `χ + φ` -/
def shift (φ : List ℕ) (χ : ℕ) : ℕ := φ.foldr (fun i χ => χ ^^^ 2 ^ i) χ

theorem oddIn_flip (χ v i : ℕ) : ∀ N, oddIn N (χ ^^^ 2 ^ i) v = (oddIn N χ v ^^ (decide (i < N) && v.testBit i))
  | 0 => by simp [oddIn]
  | N + 1 => by
    rw [oddIn, oddIn, oddIn_flip χ v i N, Nat.testBit_xor, Nat.testBit_two_pow]
    rcases Nat.lt_trichotomy i N with h | rfl | h
    · simp [h, Nat.lt_succ_of_lt h, Nat.ne_of_lt h]
    · simp; cases χ.testBit i <;> cases v.testBit i <;> cases oddIn i χ v <;> rfl
    · simp [Nat.not_lt.2 (Nat.le_of_lt h), Nat.ne_of_gt h, show ¬ i < N + 1 by omega]

/-- Only the outputs count. -/
def within (D : ℕ) (φ : List ℕ) : Prop := ∀ i ∈ φ, i < D
theorem oddIn_shift (χ v : ℕ) : ∀ {φ : List ℕ}, within D φ → oddIn D (shift φ χ) v = (oddIn D χ v ^^ Kept.odd φ v)
  | [], _ => by simp [shift, Kept.odd]
  | i :: φ, h => by
    show oddIn D (shift φ χ ^^^ 2 ^ i) v = (oddIn D χ v ^^ (v.testBit i ^^ Kept.odd φ v))
    rw [oddIn_flip, oddIn_shift χ v fun j hj => h j (List.mem_cons_of_mem _ hj), decide_eq_true (h i List.mem_cons_self)]
    cases oddIn D χ v <;> cases v.testBit i <;> cases Kept.odd φ v <;> rfl
theorem sum_shift (g : ℕ → ℚ) : ∀ {φ : List ℕ}, within D φ → ∑ χ ∈ Finset.range (2 ^ D), g (shift φ χ) = ∑ χ ∈ Finset.range (2 ^ D), g χ
  | [], _ => rfl
  | i :: φ, h => by
    have ih := sum_shift (fun χ => g (χ ^^^ 2 ^ i)) fun j hj => h j (List.mem_cons_of_mem _ hj)
    have small : 2 ^ i < 2 ^ D := Nat.pow_lt_pow_right (by decide) (h i List.mem_cons_self)
    have twice (χ : ℕ) : χ ^^^ 2 ^ i ^^^ 2 ^ i = χ := by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
    refine ih.trans ?_
    exact Finset.sum_nbij' (· ^^^ 2 ^ i) (· ^^^ 2 ^ i) (fun χ hχ => Finset.mem_range.2 (Nat.xor_lt_two_pow (Finset.mem_range.1 hχ) small))
      (fun χ hχ => Finset.mem_range.2 (Nat.xor_lt_two_pow (Finset.mem_range.1 hχ) small)) (fun χ _ => twice χ) (fun χ _ => twice χ) fun χ _ => rfl

theorem odd_joined {φ σ : List ℕ} (h : ∀ a ∈ σ, Kept.odd φ a = false) : ∀ bs, Kept.odd φ (joined σ bs) = false
  | [] => Kept.odd_zero φ
  | b :: bs => by
    show Kept.odd φ (σ.getD b 0 ^^^ joined σ bs) = false
    rw [Kept.odd_xor', odd_joined h bs, Bool.xor_false, List.getD_eq_getElem?_getD]
    cases e : σ[b]? with
    | none => exact Kept.odd_zero φ
    | some a => exact h a (List.mem_of_getElem? e)

theorem of_apart {φ l : List ℕ} (h : apart φ l = true) : ∀ a ∈ l, Kept.odd φ a = false := fun a ha => by
  have := List.all_eq_true.1 h a ha; simpa using this

/-- The later places flip nothing that the slots do not name. -/
theorem about_even {φ : List ℕ} : ∀ {l : List Step} {σ : List ℕ} {r : List Errors × List ℕ}, about l σ = .some r → (∀ a ∈ σ, Kept.odd φ a = false) →
    (∀ a ∈ r.2, Kept.odd φ a = false) → ∀ c ∈ r.1, ∀ a ∈ c, Kept.odd φ a.2 = false
  | [], σ, r, h, _, _ => by
    rw [about] at h; split at h
    · obtain rfl := Option.some.inj h; exact fun _ hc => nomatch hc
    · cases h
  | .times _ gens places :: l, σ, r, h, hσ, hr => by
    rw [about] at h; split at h
    · obtain ⟨r', h', rfl⟩ := Option.map_eq_some_iff.1 h
      intro c hc a ha
      rcases List.mem_append.1 hc with hc | hc
      · obtain ⟨p, -, rfl⟩ := List.mem_map.1 hc
        obtain ⟨x, -, rfl⟩ := List.mem_map.1 ha
        exact odd_joined (fun b hb => by obtain ⟨g, -, rfl⟩ := List.mem_map.1 hb; exact odd_joined hσ g) _
      · exact about_even h' hσ hr c hc a ha
    · cases h
  | .next j a φ' :: l, σ, r, h, hσ, hr => by
    rw [about] at h
    obtain ⟨r', h₁, h'⟩ := Option.bind_eq_some_iff.1 h
    split at h'
    · obtain rfl := Option.some.inj h'
      refine about_even (r := r') h₁ (fun b hb => ?_) fun b hb => hr b (List.mem_cons_of_mem _ hb)
      rcases List.mem_or_eq_of_mem_set hb with hb | rfl
      · exact hσ b hb
      · exact hr _ List.mem_cons_self
    · cases h'
  | .grow a :: l, σ, r, h, hσ, hr => by
    rw [about] at h
    obtain ⟨r', h', rfl⟩ := Option.map_eq_some_iff.1 h
    refine about_even (r := r') h' (fun b hb => ?_) fun b hb => hr b (List.mem_cons_of_mem _ hb)
    rcases List.mem_append.1 hb with hb | hb
    · exact hσ b hb
    · obtain rfl := List.mem_singleton.1 hb; exact hr _ List.mem_cons_self
  | .drop φ' :: l, σ, r, h, hσ, hr => by
    rw [about] at h
    obtain ⟨r', h₁, h'⟩ := Option.bind_eq_some_iff.1 h
    split at h'
    · obtain rfl := Option.some.inj h'
      exact about_even h₁ (fun b hb => hσ b (List.dropLast_subset _ hb)) hr
    · cases h'
  | .cut :: l, σ, r, h, hσ, hr => by
    rw [about] at h; split at h
    · exact about_even h (fun b hb => hσ b (List.dropLast_subset _ hb)) hr
    · cases h

/-- A later place has the same factor for `χ` and `χ + φ`. -/
theorem product_shift {φ : List ℕ} (hφ : within D φ) {S : List Errors} (h : ∀ c ∈ S, ∀ a ∈ c, Kept.odd φ a.2 = false) (den χ : ℕ) :
    product den D (shift φ χ) S = product den D χ S := by
  unfold product factor hits
  refine congrArg _ (List.map_congr_left fun c hc => ?_)
  congr 4
  refine congrArg List.sum (List.map_congr_left fun a ha => ?_)
  rw [oddIn_shift χ a.2 hφ, h c hc a ha, Bool.xor_false]

/-! ### The steps are right -/

/-- What the table stands for: the sum over all sets, with the entry of the table and the factors of the later places -/
def total (den D : ℕ) (S : List Errors) (σ : List ℕ) (f : ℕ → ℚ) : ℚ := ∑ χ ∈ Finset.range (2 ^ D), f (look D χ σ) * product den D χ S

/-- Two tables with the same entries for each set `χ` -/
theorem total_congr {den : ℕ} {S : List Errors} {σ σ' : List ℕ} {f f' : ℕ → ℚ} (h : ∀ χ, f (look D χ σ) = f' (look D χ σ')) : total den D S σ f = total den D S σ' f' :=
  Finset.sum_congr rfl fun χ _ => by rw [h]

theorem total_times (den : ℕ) {gens : List (List ℕ)} {places : List Even} (h : places.all (even gens.length) = true) (S : List Errors) (σ : List ℕ) (f : ℕ → ℚ) :
    total den D (places.map (told (gens.map (joined σ))) ++ S) σ f = total den D S σ fun u => if some gens u then f u * together den places else f u := by
  refine Finset.sum_congr rfl fun χ _ => ?_
  have one (l : List Even) (hl : ∀ p ∈ l, even gens.length p = true) : product den D χ (l.map (told (gens.map (joined σ)))) = if some gens (look D χ σ) then together den l else 1 := by
    induction l with
    | nil => simp [product, together]
    | cons p l ih =>
      have ih := ih fun q hq => hl q (List.mem_cons_of_mem _ hq)
      have first := factor_told (D := D) (G := gens.map (joined σ)) (m := gens.length) (by simp) (hl p List.mem_cons_self) den χ
      simp only [product, together, List.map_cons, List.prod_cons] at ih ⊢
      rw [ih, first]
      by_cases z : look D χ (gens.map (joined σ)) = 0
      · rw [if_pos z, (look_gens χ σ gens).1 z]; simp
      · have z' : some gens (look D χ σ) = true := by
          cases e : some gens (look D χ σ) with
          | false => exact absurd ((look_gens χ σ gens).2 e) z
          | true => rfl
        rw [if_neg z, z']; simp
  have split : product den D χ (places.map (told (gens.map (joined σ))) ++ S) = product den D χ (places.map (told (gens.map (joined σ)))) * product den D χ S := by
    simp [product, List.map_append, List.prod_append]
  rw [split, one places (List.all_eq_true.1 h)]
  dsimp only
  split_ifs <;> ring

/-- The bit of the slot `j` is the other one. -/
theorem look_shift {φ σ : List ℕ} (hφ : within D φ) {j : ℕ} (one : Kept.odd φ (σ.getD j 0) = true) (rest : apart φ (σ.eraseIdx j) = true) (χ : ℕ) :
    look D (shift φ χ) σ = look D χ σ ^^^ 2 ^ j := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [look_testBit, oddIn_shift χ _ hφ, Nat.testBit_xor, look_testBit, Nat.testBit_two_pow]
  congr 1
  by_cases e : j = i
  · subst e; rw [one]; simp
  · rw [decide_eq_false e, List.getD_eq_getElem?_getD]
    cases h : σ[i]? with
    | none => exact Kept.odd_zero φ
    | some a =>
      refine of_apart rest a (List.mem_eraseIdx_iff_getElem?.2 ⟨i, fun h => e h.symm, h⟩)

/-- **The mean over a slot**: it is free afterwards and can have another name. -/
theorem total_next (den : ℕ) {φ σ : List ℕ} (hφ : within D φ) {j : ℕ} (one : Kept.odd φ (σ.getD j 0) = true) (rest : apart φ (σ.eraseIdx j) = true)
    {S : List Errors} (h : ∀ c ∈ S, ∀ a ∈ c, Kept.odd φ a.2 = false) (a : ℕ) (f : ℕ → ℚ) :
    total den D S σ f = total den D S (σ.set j a) fun u => (f u + f (u ^^^ 2 ^ j)) / 2 := by
  have other : total den D S σ f = total den D S σ fun u => f (u ^^^ 2 ^ j) := by
    refine (sum_shift (fun χ => f (look D χ σ) * product den D χ S) hφ).symm.trans (Finset.sum_congr rfl fun χ _ => ?_)
    rw [look_shift hφ one rest, product_shift hφ h]
  have mean : total den D S σ f = total den D S σ fun u => (f u + f (u ^^^ 2 ^ j)) / 2 := by
    have : total den D S σ (fun u => (f u + f (u ^^^ 2 ^ j)) / 2) = (total den D S σ f + total den D S σ fun u => f (u ^^^ 2 ^ j)) / 2 := by
      unfold total; rw [← Finset.sum_add_distrib, Finset.sum_div]; exact Finset.sum_congr rfl fun χ _ => by ring
    rw [this, ← other]; ring
  rw [mean]
  refine total_congr fun χ => ?_
  -- both entries differ at most in this slot
  have twice (u : ℕ) : u ^^^ 2 ^ j ^^^ 2 ^ j = u := by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
  have near : look D χ (σ.set j a) = look D χ σ ∨ look D χ (σ.set j a) = look D χ σ ^^^ 2 ^ j := by
    have bit (i : ℕ) (e : j ≠ i) : (look D χ (σ.set j a)).testBit i = (look D χ σ).testBit i := by
      rw [look_testBit, look_testBit, List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_set_ne e]
    by_cases s : (look D χ (σ.set j a)).testBit j = (look D χ σ).testBit j
    · refine .inl (Nat.eq_of_testBit_eq fun i => ?_)
      by_cases e : j = i
      · exact e ▸ s
      · exact bit i e
    · refine .inr (Nat.eq_of_testBit_eq fun i => ?_)
      rw [Nat.testBit_xor, Nat.testBit_two_pow]
      by_cases e : j = i
      · subst e; revert s; cases (look D χ (σ.set j a)).testBit j <;> cases (look D χ σ).testBit j <;> simp
      · rw [bit i e]; simp [e]
  rcases near with e | e <;> rw [e]
  rw [twice]; ring

/-- A new slot, for a bit that is not in the table yet -/
theorem total_grow (den : ℕ) (S : List Errors) (σ : List ℕ) (a : ℕ) (f : ℕ → ℚ) :
    total den D S σ f = total den D S (σ ++ [a]) fun u => f (u % 2 ^ σ.length) := by
  refine total_congr (f' := fun u => f (u % 2 ^ σ.length)) fun χ => ?_
  have : ∀ σ : List ℕ, look D χ (σ ++ [a]) = look D χ σ + 2 ^ σ.length * (oddIn D χ a).toNat := fun σ => by
    induction σ with
    | nil => simp [look]
    | cons b σ ih => rw [List.cons_append, look, ih, look, List.length_cons, pow_succ]; ring
  rw [this]; show _ = f _; rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (look_lt χ σ)]

/-- A slot without a name, whose bit is always 0 -/
theorem total_cut (den : ℕ) (S : List Errors) (σ : List ℕ) (f : ℕ → ℚ) : total den D S (σ ++ [0]) f = total den D S σ f := by
  refine total_congr fun χ => congrArg f ?_
  induction σ with
  | nil => simp [look, oddIn_zero]
  | cons b σ ih => rw [List.cons_append, look, ih, look]

/-- **The steps have the sum over all sets.** -/
theorem total_exact (den : ℕ) : ∀ {l : List Step} {σ : List ℕ} {r : List Errors × List ℕ}, about l σ = .some r → (∀ s ∈ l, match s with
      | .next _ _ φ | .drop φ => within D φ
      | _ => True) → ∀ f : ℕ → ℚ, total den D r.1 σ f = 2 ^ D * (l.foldl (fun x s => exact den s x) (σ.length, f)).2 0
  | [], σ, r, h, _, f => by
    rw [about] at h; split at h
    · next e =>
      obtain rfl := Option.some.inj h
      obtain rfl : σ = [] := by simpa using e
      simp [total, product, look]
    · cases h
  | .times _ gens places :: l, σ, r, h, hl, f => by
    rw [about] at h; split at h
    · next e =>
      obtain ⟨r', h', rfl⟩ := Option.map_eq_some_iff.1 h
      exact (total_times den e r'.1 σ f).trans (total_exact den h' (fun s hs => hl s (List.mem_cons_of_mem _ hs)) _)
    · cases h
  | .next j a φ :: l, σ, r, h, hl, f => by
    rw [about] at h
    obtain ⟨r', h₁, h'⟩ := Option.bind_eq_some_iff.1 h
    split at h'
    · next e =>
      obtain rfl := Option.some.inj h'
      simp only [Bool.and_eq_true, Nat.blt_eq] at e
      obtain ⟨⟨⟨hj, one⟩, rest⟩, later⟩ := e
      have later := of_apart later
      have even := about_even (φ := φ) h₁ (fun b hb => by
        rcases List.mem_iff_getElem?.1 hb with ⟨i, hi⟩
        by_cases e : j = i
        · subst e; rw [List.getElem?_set_self hj] at hi; obtain rfl := Option.some.inj hi; exact later _ List.mem_cons_self
        · rw [List.getElem?_set_ne e] at hi
          exact of_apart rest b (List.mem_eraseIdx_iff_getElem?.2 ⟨i, fun h => e h.symm, hi⟩)) fun b hb => later b (List.mem_cons_of_mem _ hb)
      have go := total_exact den h₁ (fun s hs => hl s (List.mem_cons_of_mem _ hs)) fun u => (f u + f (u ^^^ 2 ^ j)) / 2
      rw [List.length_set] at go
      exact (total_next den (hl _ List.mem_cons_self) one rest even a f).trans go
    · cases h'
  | .grow a :: l, σ, r, h, hl, f => by
    rw [about] at h
    obtain ⟨r', h', rfl⟩ := Option.map_eq_some_iff.1 h
    have go := total_exact den h' (fun s hs => hl s (List.mem_cons_of_mem _ hs)) fun u => f (u % 2 ^ σ.length)
    rw [List.length_append, List.length_singleton] at go
    exact (total_grow den r'.1 σ a f).trans go
  | .drop φ :: l, σ, r, h, hl, f => by
    rw [about] at h
    obtain ⟨r', h₁, h'⟩ := Option.bind_eq_some_iff.1 h
    split at h'
    · next e =>
      obtain rfl := Option.some.inj h'
      simp only [Bool.and_eq_true] at e
      obtain ⟨⟨⟨some, one⟩, rest⟩, later⟩ := e
      obtain ⟨τ, a, rfl⟩ : ∃ τ a, σ = τ ++ [a] := by
        rcases List.eq_nil_or_concat σ with rfl | ⟨τ, a, e⟩
        · simp at some
        · exact ⟨τ, a, by rw [e, List.concat_eq_append]⟩
      simp only [List.dropLast_concat] at h₁ rest
      have one' : Kept.odd φ ((τ ++ [a]).getD τ.length 0) = true := by simpa using one
      have rest' : apart φ ((τ ++ [a]).eraseIdx τ.length) = true := by
        rw [List.eraseIdx_append_of_length_le (Nat.le_refl _)]; simpa using rest
      have even := about_even (φ := φ) h₁ (of_apart rest) (of_apart later)
      have mean := total_next den (S := r'.1) (hl _ List.mem_cons_self) one' rest' even a f
      rw [show (τ ++ [a]).set τ.length a = τ ++ [a] by simp] at mean
      have go := total_exact den h₁ (fun s hs => hl s (List.mem_cons_of_mem _ hs)) fun u => (f u + f (u + 2 ^ τ.length)) / 2
      rw [List.length_append, List.length_singleton]
      show _ = 2 ^ D * (l.foldl (fun x s => exact den s x) (τ.length + 1 - 1, fun u => (f u + f (u + 2 ^ (τ.length + 1 - 1))) / 2)).2 0
      rw [Nat.add_sub_cancel, ← go, mean, total_grow den r'.1 τ a]
      refine total_congr fun χ => ?_
      dsimp only
      -- the last slot does not matter for the mean
      have lt := look_lt (D := D) χ (τ ++ [a])
      rw [List.length_append, List.length_singleton, pow_succ] at lt
      generalize look D χ (τ ++ [a]) = u at lt
      have xor (v : ℕ) (hv : v < 2 ^ τ.length) : v ^^^ 2 ^ τ.length = v + 2 ^ τ.length := by
        have sum := Nat.two_pow_add_eq_or_of_lt hv 1
        rw [Nat.mul_one] at sum
        rw [Nat.xor_comm, Nat.add_comm, sum]
        refine Nat.eq_of_testBit_eq fun i => ?_
        rw [Nat.testBit_xor, Nat.testBit_or, Nat.testBit_two_pow]
        by_cases e : τ.length = i
        · subst e; rw [Nat.testBit_lt_two_pow hv]; simp
        · simp [e]
      by_cases small : u < 2 ^ τ.length
      · rw [Nat.mod_eq_of_lt small, xor u small]
      · obtain ⟨v, rfl⟩ := Nat.exists_eq_add_of_le (Nat.not_lt.1 small)
        have hv : v < 2 ^ τ.length := by omega
        have back : (2 ^ τ.length + v) ^^^ 2 ^ τ.length = v := by
          rw [Nat.add_comm, ← xor v hv, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
        rw [back, Nat.add_mod_left, Nat.mod_eq_of_lt hv, Nat.add_comm (2 ^ _) v]; ring
    · cases h'
  | .cut :: l, σ, r, h, hl, f => by
    rw [about] at h; split at h
    · next e =>
      simp only [Bool.and_eq_true] at e
      obtain ⟨τ, a, rfl⟩ : ∃ τ a, σ = τ ++ [a] := by
        rcases List.eq_nil_or_concat σ with rfl | ⟨τ, a, e⟩
        · simp at e
        · exact ⟨τ, a, by rw [e, List.concat_eq_append]⟩
      obtain rfl : a = 0 := by simpa using Nat.eq_of_beq_eq_true e.2
      simp only [List.dropLast_concat] at h
      have go := total_exact den h (fun s hs => hl s (List.mem_cons_of_mem _ hs)) f
      rw [total_cut, go, List.length_append, List.length_singleton]
      rfl
    · cases h

end LogicalQ.Noise.Spectrum
