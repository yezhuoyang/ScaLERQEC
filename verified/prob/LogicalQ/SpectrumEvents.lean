import LogicalQ.CurveRate
import LogicalQ.SpectrumCurve
/-!
# An event about the last bits, for every p: one sum

`SpectrumDigits` has the first numbers of the probability that no output is flipped.  Here the first `k` outputs are not flipped, and the next `r` are flipped as one of the patterns in a set `J` says:

    ℙ[ v₀ … v₍k₋₁₎ = 0, (v₍k₎ … v₍k₊ᵣ₋₁₎) ∈ J ]

A decoder that gets few bits after a selection is such an event: `J` are the bits together with the values that it does not answer.  The mean over all sets `χ` of outputs has one more factor,

    F(u) = Σ_{w ∈ J} (−1)^(u·w),

where `u` are the last `r` bits of `χ`.  So the steps are the same, and only the table at the start is another one: it has `r` slots, with the entries `F(u)`.

The slots can have other names than the last outputs, if each pattern of these outputs is one product of the names.  Then `J` has other numbers for the same patterns (`turned`), and the steps can close each
slot early.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Spectrum
open Finset LerProof LerProof.Syndromes Characters Polynomial Curves

/-- The first `k` outputs are not flipped, and the next `r` are a pattern in `J`: bit `w` of `J` says whether `w` is one. -/
def picked (k r J v : ℕ) : Bool := Nat.beq (v % 2 ^ k) 0 && J.testBit (v / 2 ^ k % 2 ^ r)
/-- The product of the names whose bit in `b` is 1 -/
def mix : List ℕ → ℕ → ℕ
  | [], _ => 0
  | a :: σ, b => (if Nat.beq (b % 2) 1 then a else 0) ^^^ mix σ (b / 2)
/-- `J'` has the patterns of `J` in the numbers of the names `σ`, and `τ` leads back. -/
def turned (k r : ℕ) (σ τ : List ℕ) (J J' : ℕ) : Bool := Nat.beq σ.length r && (List.range (2 ^ r)).all fun b =>
  let w := mix σ b / 2 ^ k
  Nat.beq (w * 2 ^ k) (mix σ b) && Nat.blt w (2 ^ r) && Nat.beq (mix τ w) b && (J.testBit w == J'.testBit b)
/-- `F(u)` -/
def signs (r J u : ℕ) : ℚ := ∑ w ∈ range (2 ^ r), if J.testBit w then sgn r u w else 0

/-! ## The mean over all sets of outputs -/

theorem oddIn_succ (x y b : ℕ) (hx : x < 2) : ∀ r, oddIn (r + 1) (x + 2 * y) b = ((Nat.beq x 1 && Nat.beq (b % 2) 1) ^^ oddIn r y (b / 2))
  | 0 => by
    rw [oddIn, oddIn, oddIn, Nat.testBit_zero, Nat.testBit_zero, Bool.xor_false, Bool.xor_false, Bool.eq_iff_iff]
    simp only [Bool.and_eq_true, decide_eq_true_eq, Nat.beq_eq]; omega
  | r + 1 => by
    have a : (x + 2 * y).testBit (r + 1) = y.testBit r := by rw [Nat.testBit_succ]; congr 1; omega
    have c : b.testBit (r + 1) = (b / 2).testBit r := Nat.testBit_succ ..
    rw [oddIn, oddIn_succ x y b hx r, oddIn, a, c]
    cases y.testBit r <;> cases (b / 2).testBit r <;> cases Nat.beq x 1 <;> cases Nat.beq (b % 2) 1 <;> cases oddIn r y (b / 2) <;> rfl
/-- What a set `χ` has in common with a product of names stands in its entry of the table. -/
theorem oddIn_mix {D : ℕ} (χ : ℕ) : ∀ (σ : List ℕ) (b : ℕ), oddIn D χ (mix σ b) = oddIn σ.length (look D χ σ) b
  | [], b => by simp [mix, oddIn, oddIn_zero]
  | a :: σ, b => by
    rw [mix, oddIn_xor, oddIn_mix χ σ, List.length_cons, look, oddIn_succ _ _ _ (by cases oddIn D χ a <;> decide)]
    congr 1
    rcases Nat.beq (b % 2) 1 with _ | _ <;> rcases h : oddIn D χ a with _ | _ <;> (simp [oddIn_zero, h]; try rfl)
theorem signs_turned {k r D J J' : ℕ} {σ τ : List ℕ} (h : turned k r σ τ J J' = true) (χ : ℕ) :
    (∑ w ∈ (range (2 ^ r)).filter (J.testBit ·), sgn D χ (w * 2 ^ k)) = signs r J' (look D χ σ) := by
  simp only [turned, Bool.and_eq_true, Nat.beq_eq, List.all_eq_true, List.mem_range, Nat.blt_eq, beq_iff_eq] at h
  obtain ⟨long, all⟩ := h
  have inj : Set.InjOn (fun b => mix σ b / 2 ^ k) (range (2 ^ r)) := fun a ha b hb e => by
    have a' := (all a (mem_range.1 ha)).1.2
    have b' := (all b (mem_range.1 hb)).1.2
    dsimp only at e; rw [← a', e, b']
  have image : (range (2 ^ r)).image (fun b => mix σ b / 2 ^ k) = range (2 ^ r) :=
    eq_of_subset_of_card_le (fun w hw => by obtain ⟨b, hb, rfl⟩ := mem_image.1 hw; exact mem_range.2 (all b (mem_range.1 hb)).1.1.2) (by rw [card_image_of_injOn inj])
  rw [Finset.sum_filter, ← image, sum_image inj, signs]
  refine sum_congr rfl fun b hb => ?_
  obtain ⟨⟨⟨whole, -⟩, -⟩, same⟩ := all b (mem_range.1 hb)
  rw [whole, same, sgn, oddIn_mix, long, sgn]

theorem both_same {a b : ℕ} : a ^^^ b = 0 ↔ a = b :=
  ⟨fun h => by rw [← Nat.xor_zero a, ← Nat.xor_self b, ← Nat.xor_assoc, h, Nat.zero_xor], fun h => by rw [h, Nat.xor_self]⟩
/-- A probability is a sum over the patterns. -/
theorem likely_patterns {R : Type*} [CommRing R] (x : R) (E' E : ℕ → Bool) (I : Finset ℕ) (g : ℕ → ℕ) (h : ∀ v, (if E' v then (1 : R) else 0) = ∑ i ∈ I, if E (v ^^^ g i) then 1 else 0) :
    ∀ (W : Shares) (v : ℕ), likely E' x W v = ∑ i ∈ I, likely E x W (v ^^^ g i)
  | [], v => h v
  | c :: W, v => by
    have ih := likely_patterns x E' E I g h W
    simp only [likely]
    rw [sum_add_distrib, ← mul_sum, ih]
    congr 2
    induction c with
    | nil => simp
    | cons a c hc =>
      simp only [List.map_cons, List.sum_cons, sum_add_distrib, ← hc, ih, ← mul_sum, sum_sub_distrib]
      congr 3
      exact sum_congr rfl fun i _ => by rw [Nat.xor_assoc, Nat.xor_comm a.1, ← Nat.xor_assoc]

theorem picked_patterns (k r J v : ℕ) : (if picked k r J v then (1 : ℚ[X]) else 0) = ∑ w ∈ (range (2 ^ r)).filter (J.testBit ·), if quiet (k + r) (v ^^^ w * 2 ^ k) then 1 else 0 := by
  have same (w : ℕ) (hw : w < 2 ^ r) : quiet (k + r) (v ^^^ w * 2 ^ k) = true ↔ v % 2 ^ k = 0 ∧ v / 2 ^ k % 2 ^ r = w := by
    have small : w * 2 ^ k < 2 ^ (k + r) := by rw [pow_add, Nat.mul_comm]; exact Nat.mul_lt_mul_of_pos_left hw (Nat.two_pow_pos k)
    rw [quiet_iff, Nat.xor_mod_two_pow, Nat.mod_eq_of_lt small, both_same, pow_add, Nat.mod_mul]
    have := Nat.mod_lt v (Nat.two_pow_pos k)
    constructor
    · intro h
      have a := congrArg (· % 2 ^ k) h
      simp only [Nat.add_mul_mod_self_left, Nat.mod_mod, Nat.mul_mod_left] at a
      refine ⟨a, ?_⟩
      rw [a, Nat.zero_add, Nat.mul_comm] at h
      exact Nat.eq_of_mul_eq_mul_right (Nat.two_pow_pos k) h
    · rintro ⟨a, rfl⟩; rw [a, Nat.zero_add, Nat.mul_comm]
  rw [Finset.sum_filter]
  have lt := Nat.mod_lt (v / 2 ^ k) (Nat.two_pow_pos r)
  rw [sum_eq_single (v / 2 ^ k % 2 ^ r) (fun w hw other => ?_) fun h => absurd (mem_range.2 lt) h]
  · have := same _ lt
    unfold picked
    by_cases zero : v % 2 ^ k = 0 <;> by_cases on : J.testBit (v / 2 ^ k % 2 ^ r) = true <;> simp_all
  · have := same w (mem_range.1 hw)
    split_ifs with h1 h2 <;> [exact absurd (this.1 h2).2.symm other; rfl; rfl]

theorem picked_mean {k r J J' : ℕ} {σ τ : List ℕ} (h : turned k r σ τ J J' = true) (W : Shares) :
    2 ^ (k + r) * likely (picked k r J) (Polynomial.X : ℚ[X]) W 0 = ∑ χ ∈ range (2 ^ (k + r)), C (signs r J' (look (k + r) χ σ)) * productP (k + r) χ (swapped W) := by
  rw [likely_patterns _ _ _ _ (· * 2 ^ k) (picked_patterns k r J), mul_sum]
  simp only [Nat.zero_xor, likely_mean]
  rw [sum_comm]
  refine sum_congr rfl fun χ _ => ?_
  rw [← sum_mul, ← map_sum, signs_turned h]

/-! ## The steps, with any table at the start -/

/-- `shareP` with another start -/
noncomputable def shareFrom (steps : List Step) (n : ℕ) (f : ℕ → ℚ[X]) : ℚ[X] := (steps.foldl (fun y p => exactP p y) (n, f)).2 0

/-- **The steps have the sum over all sets, for every `x`**, with the entry of the first table for each set. -/
theorem shareFrom_right {D : ℕ} {l : List Step} {σ : List ℕ} {r : List Errors × List ℕ} (h : about l σ = .some r) (hl : ∀ s ∈ l, match s with
      | .next _ _ φ | .drop φ => within D φ
      | _ => True) (f : ℕ → ℚ) : ∑ χ ∈ range (2 ^ D), C (f (look D χ σ)) * productP D χ r.1 = 2 ^ D * shareFrom l σ.length fun u => C (f u) := by
  refine eq_of_infinite_eval_eq _ _ (Set.Infinite.mono ?_ (Set.infinite_range_of_injective (f := fun n : ℕ => ((n + 1 : ℕ) : ℚ)⁻¹) fun a b h => by simpa using h))
  rintro _ ⟨n, rfl⟩
  have all := total_exact (n + 1) h hl f
  have same := congrArg (fun y : ℕ × (ℕ → ℚ) => y.2 0) (exactP_eval (n + 1) l σ.length fun u => C (f u))
  simp only [eval_C] at same
  show eval _ _ = eval _ _
  rw [eval_finset_sum, eval_mul, eval_pow, eval_ofNat, shareFrom, same]
  simp only [eval_mul, eval_C, productP_eval]
  exact all

/-- The places of `W`, dealt with `ms`, are those of the steps, if the slots have the names `σ` at the start. -/
noncomputable def matchedFrom (σ : List ℕ) (W : Shares) (steps : List Step) (ms : List ℕ) : Bool :=
  Option.rec (motive := fun _ => Bool) false (fun r => dealt ms (swapped (seen W)) fun S => same S r.1) (about steps σ)
theorem matchedFrom_right {σ : List ℕ} {W : Shares} {steps : List Step} {ms : List ℕ} (h : matchedFrom σ W steps ms = true) :
    ∃ r, about steps σ = .some r ∧ List.Perm (swapped (seen W)) r.1 := by
  unfold matchedFrom at h
  revert h
  cases about steps σ with
  | none => intro h; cases h
  | some r =>
    intro h
    obtain ⟨S, perm, is⟩ := dealt_perm ms _ h
    exact ⟨r, rfl, same_eq is ▸ perm.symm⟩

/-- **The steps have the probability of the event.** -/
theorem picked_steps {k r J J' : ℕ} {σ τ : List ℕ} {W : Shares} {l : List Step} {ms : List ℕ} (names : turned k r σ τ J J' = true) (places : matchedFrom σ W l ms = true) (hl : ∀ s ∈ l, match s with
      | .next _ _ φ | .drop φ => within (k + r) φ
      | _ => True) : likely (picked k r J) (Polynomial.X : ℚ[X]) W 0 = shareFrom l r fun u => C (signs r J' u) := by
  obtain ⟨S, h, perm⟩ := matchedFrom_right places
  have two : (2 : ℚ[X]) ^ (k + r) ≠ 0 := pow_ne_zero _ two_ne_zero
  refine mul_left_cancel₀ two ?_
  have all := shareFrom_right h hl (signs r J')
  have long : σ.length = r := by simp only [turned, Bool.and_eq_true, Nat.beq_eq] at names; exact names.1
  rw [long] at all
  rw [← likely_seen, picked_mean names, ← all]
  refine sum_congr rfl fun χ _ => ?_
  rw [productP, productP, (perm.map _).prod_eq]

/-! ## The table at the start

A natural number stands for each entry `F(u)`, which can be negative: they differ by a multiple of `2^N`. -/

theorem slots_exactP (p : Step) (n : ℕ) (f : ℕ → ℚ[X]) : (exactP p (n, f)).1 = slots p n := by cases p <;> rfl
/-- The steps respect sums. -/
theorem shareFrom_add (c : ℚ[X]) : ∀ (l : List Step) (n : ℕ) (f g : ℕ → ℚ[X]), shareFrom l n (fun u => f u + c * g u) = shareFrom l n f + c * shareFrom l n g
  | [], _, _, _ => rfl
  | p :: l, n, f, g => by
    have one : exactP p (n, fun u => f u + c * g u) = (slots p n, fun u => (exactP p (n, f)).2 u + c * (exactP p (n, g)).2 u) := by
      cases p with
      | times _ gens places =>
        refine Prod.ext rfl (funext fun u => ?_)
        simp only [exactP]
        split <;> ring
      | next j a φ => refine Prod.ext rfl (funext fun u => ?_); simp only [exactP]; ring
      | grow a => rfl
      | drop φ => refine Prod.ext rfl (funext fun u => ?_); simp only [exactP]; ring
      | cut => rfl
    have step (f : ℕ → ℚ[X]) : shareFrom (p :: l) n f = shareFrom l (slots p n) (exactP p (n, f)).2 := by
      unfold shareFrom; rw [List.foldl_cons, ← slots_exactP p n f]
    rw [step, step, step, one]
    exact shareFrom_add c l _ _ _
/-- Whole numbers at the start are whole numbers at the end, if the halves are counted. -/
theorem shareFrom_whole (B : ℕ) : ∀ (l : List Step) (n h : ℕ) (f : ℕ → ℚ[X]), (∀ u, ∃ g : ℤ, (g : ℚ) = 2 ^ h * (f u).eval (-B : ℚ)) → ∃ g : ℤ, (g : ℚ) = 2 ^ (h + halves l) * (shareFrom l n f).eval (-B : ℚ)
  | [], _, _, _, is => is 0
  | p :: l, n, h, f, is => by
    have step : shareFrom (p :: l) n f = shareFrom l (slots p n) (exactP p (n, f)).2 := by
      unfold shareFrom; rw [List.foldl_cons, ← slots_exactP p n f]
    rw [step, halves_cons, ← Nat.add_assoc]
    refine shareFrom_whole B l _ _ _ fun u => ?_
    have mean (a b : ℕ) : ∃ g : ℤ, (g : ℚ) = 2 ^ (h + 1) * (C (1 / 2) * (f a + f b)).eval (-B : ℚ) := by
      obtain ⟨g, hg⟩ := is a
      obtain ⟨g', hg'⟩ := is b
      exact ⟨g + g', by push_cast; rw [hg, hg']; simp only [eval_mul, eval_add, eval_C]; ring⟩
    cases p with
    | times _ gens places =>
      obtain ⟨g, hg⟩ := is u
      by_cases on : some gens u = true
      · refine ⟨g * big B places, ?_⟩
        simp only [exactP, on, if_true, halves, Nat.add_zero, eval_mul]
        push_cast; rw [hg, big_eval]; ring
      · exact ⟨g, by simpa only [exactP, on, if_false, halves, Nat.add_zero, Bool.false_eq_true] using hg⟩
    | next j a φ => exact mean _ _
    | grow a => exact is _
    | drop φ => exact mean _ _
    | cut => exact is _

/-- The entries of `A` are `F(u)`, up to a multiple of `2^N`: `F(u)` is the number of patterns with an even number of common bits with `u`, less that of the others. -/
def starts (w N r J A : ℕ) : Bool :=
  Nat.blt A (Nat.pow 2 (Nat.mul w (Nat.pow 2 r))) && (List.range (2 ^ r)).all fun u =>
    let on := (List.range (2 ^ r)).filter (J.testBit ·)
    Nat.blt (lane w A u) (Nat.pow 2 N) && Nat.beq (Nat.mod (Nat.add (lane w A u) (on.countP (oddIn r u))) (Nat.pow 2 N)) (Nat.mod (on.countP fun v => !oddIn r u v) (Nat.pow 2 N))

theorem signs_count (r J u : ℕ) : signs r J u = (((List.range (2 ^ r)).filter (J.testBit ·)).countP fun v => !oddIn r u v : ℕ) - (((List.range (2 ^ r)).filter (J.testBit ·)).countP (oddIn r u) : ℕ) := by
  unfold signs
  rw [Finset.sum, range_val, Multiset.range, Multiset.map_coe, Multiset.sum_coe]
  induction List.range (2 ^ r) with
  | nil => simp
  | cons w l ih =>
    rw [List.map_cons, List.sum_cons, ih, List.filter_cons]
    by_cases on : J.testBit w = true
    · rw [if_pos on, if_pos on, List.countP_cons, List.countP_cons, sgn]
      cases oddIn r u w <;> simp <;> ring
    · rw [if_neg on, if_neg on, zero_add]

section
variable {k r J J' w N B b Y A : ℕ} {σ τ : List ℕ} {W : Shares} {steps : List Step} {ms : List ℕ} {kinds : List (ℕ × ℕ)} {T : List ℕ}

/-- Every set of outputs in the steps is one of the first `D` outputs. -/
def bounded (D : ℕ) (steps : List Step) : Bool := steps.all fun
  | .next _ _ φ | .drop φ => φ.all (Nat.blt · D)
  | _ => true
theorem bounded_right {D : ℕ} (h : bounded D steps = true) : ∀ s ∈ steps, match s with
      | .next _ _ φ | .drop φ => within D φ
      | _ => True := fun s hs => by
  have := List.all_eq_true.1 h s hs
  cases s with
  | next j a φ => simp only [List.all_eq_true, Nat.blt_eq] at this; exact this
  | drop φ => simp only [List.all_eq_true, Nat.blt_eq] at this; exact this
  | times | grow | cut => trivial

/-- What the last entry of the run is: the probability of the event at `x = −B`, times a power of 2, up to a multiple of `2^N` -/
theorem picked_run (names : turned k r σ τ J J' = true) (places : matchedFrom σ W steps ms = true) (inside : bounded (k + r) steps = true) (hN : N < w) (room : roomyAll w N B steps r = true) (start : starts w N r J' A = true)
    (digits : LeadsB w N B steps r A 0 Y) : (2 ^ N : ℤ) ∣ Y - 2 ^ halves steps * likely (picked k r J) (-B : ℤ) W 0 := by
  simp only [starts, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true, Nat.beq_eq] at start
  obtain ⟨lt, entries⟩ := start
  -- the table with natural numbers is that of the signs, and a multiple of 2^N
  set on := (List.range (2 ^ r)).filter (J'.testBit ·) with hon
  have more (u : ℕ) (hu : u < 2 ^ r) : ∃ e : ℤ, (lane w A u : ℚ) = signs r J' u + 2 ^ N * e := by
    have := (entries u (List.mem_range.2 hu)).2
    have := (Int.natCast_modEq_iff.2 (show lane w A u + on.countP (oddIn r u) ≡ on.countP fun v => !oddIn r u v [MOD 2 ^ N] from this)).symm.dvd
    obtain ⟨e, he⟩ := this
    refine ⟨e, ?_⟩
    rw [signs_count, ← hon]
    have : ((lane w A u : ℤ) : ℚ) = (((on.countP fun v => !oddIn r u v : ℕ) : ℤ) - ((on.countP (oddIn r u) : ℕ) : ℤ) + 2 ^ N * e : ℤ) := by
      congr 1; push_cast at he ⊢; linarith
    push_cast at this; exact this
  choose! e he using more
  have has : Has w N B 0 (r, A) (r, fun u => C (lane w A (u % 2 ^ r) : ℚ)) := by
    refine ⟨rfl, lt, fun u => ?_, fun u hu => ⟨lane w A u, by simp [Nat.mod_eq_of_lt (show u < 2 ^ r from hu)], rfl⟩⟩
    by_cases hu : u < 2 ^ r
    · exact (entries u (List.mem_range.2 hu)).1
    · rw [lane_eq_zero lt (Nat.not_lt.1 hu)]; exact Nat.two_pow_pos N
  have has := Has.all hN has room
  rw [show steps.foldl (fun x p => goB w N B p x) (r, A) = (0, Y) from digits] at has
  obtain ⟨g, value, rest⟩ := has.is 0 (by simp)
  have ltY : Y < 2 ^ w := by simpa using has.lt
  rw [lane_zero, Nat.mod_eq_of_lt ltY] at rest
  rw [Nat.zero_add] at value
  have tables : (fun u => C (lane w A (u % 2 ^ r) : ℚ)) = fun u => C (signs r J' (u % 2 ^ r)) + C (2 ^ N) * C ((e (u % 2 ^ r) : ℤ) : ℚ) := by
    funext u; rw [← map_mul, ← map_add, he _ (Nat.mod_lt _ (Nat.two_pow_pos r))]
  have low (u : ℕ) : signs r J' (u % 2 ^ r) = signs r J' u := by
    unfold signs sgn
    exact sum_congr rfl fun v _ => by rw [oddIn_congr (χ := u % 2 ^ r) (χ' := u) fun i hi => by rw [Nat.testBit_mod_two_pow, decide_eq_true hi, Bool.true_and]]
  change (g : ℚ) = 2 ^ halves steps * (shareFrom steps r fun u => C (lane w A (u % 2 ^ r) : ℚ)).eval (-B : ℚ) at value
  rw [tables, shareFrom_add] at value
  simp only [low] at value
  rw [← picked_steps names places (bounded_right inside)] at value
  obtain ⟨z, hz⟩ := shareFrom_whole B steps r 0 (fun u => C ((e (u % 2 ^ r) : ℤ) : ℚ)) fun u => ⟨e (u % 2 ^ r), by simp⟩
  rw [Nat.zero_add] at hz
  have one := likely_map (Polynomial.evalRingHom (-B : ℚ)) (picked k r J) Polynomial.X W 0
  simp only [coe_evalRingHom, Polynomial.eval_X] at one
  have two := likely_map (Int.castRingHom ℚ) (picked k r J) (-B : ℤ) W 0
  simp only [map_neg, map_natCast, eq_intCast] at two
  rw [eval_add, eval_mul, eval_C, one, ← two, mul_add, mul_left_comm, ← hz] at value
  have value : (g : ℤ) = 2 ^ halves steps * likely (picked k r J) (-B : ℤ) W 0 + 2 ^ N * z := by exact_mod_cast value
  have near : (2 ^ N : ℤ) ∣ Y - g := by
    have := (Int.natCast_modEq_iff.2 (show Y ≡ g [MOD 2 ^ N] from rest)).symm.dvd
    push_cast at this; exact this
  rw [show (Y : ℤ) - 2 ^ halves steps * likely (picked k r J) (-B : ℤ) W 0 = Y - g + 2 ^ N * z by rw [value]; ring]
  exact dvd_add near (dvd_mul_right _ _)

/-- **The digits are the first numbers of the event.** -/
theorem picked_numbers (names : turned k r σ τ J J' = true) (places : matchedFrom σ W steps ms = true) (counted : tally kinds ((seen W).map (kindOf (kinds.map (·.1)))) = true) (inside : bounded (k + r) steps = true)
    (sizes : (Nat.beq N (Nat.add (halves steps) (Nat.mul b T.length)) && Nat.beq B (Nat.pow 2 b)) = true) (room : (Nat.blt N w && roomyAll w N B steps r) = true)
    (start : starts w N r J' A = true) (digits : LeadsB w N B steps r A 0 Y) (are : reads b (halves steps) kinds T Y = true) :
    ∀ i < T.length, counts (picked k r J) (kindOf (kinds.map (·.1))) (seen W) 0 i = T.getD i 0 := by
  simp only [Bool.and_eq_true, Nat.beq_eq] at sizes
  obtain rfl : N = halves steps + b * T.length := sizes.1
  obtain rfl : B = 2 ^ b := sizes.2
  simp only [Bool.and_eq_true, Nat.blt_eq] at room
  have near := picked_run names places inside room.1 room.2 start digits
  simp only [reads, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true] at are
  obtain ⟨⟨⟨b₀, small⟩, wide⟩, are⟩ := are
  set κ := kindOf (kinds.map (·.1)) with hκ
  rw [← likely_seen] at near
  refine counts_of_mod (y := noError κ (-(2 ^ b : ℕ) : ℤ) (seen W) * poly T (-(2 ^ b : ℕ) : ℤ)) (fun c _ => rate_le_kindOf _ c) (fun k hk => ?_) (fun k hk => ?_) ?_ (by rw [poly_eq, sub_self]; exact dvd_zero _)
  · have total : ((seen W).map κ).sum = (kinds.map fun k => k.2 * k.1).sum := tally_sum counted
    rw [total]
    calc _ ≤ (Nat.succ (kinds.map fun k => k.2 * k.1).sum) ^ k := Nat.pow_le_pow_left (Nat.le_succ _) _
      _ ≤ (Nat.succ (kinds.map fun k => k.2 * k.1).sum) ^ (T.length - 1) := Nat.pow_le_pow_right (Nat.succ_pos _) (Nat.le_sub_one_of_lt hk)
      _ < _ := wide
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk]; exact small _ (List.getElem_mem hk)
  · -- both sides times 2^h
    have two : (2 : ℤ) ^ halves steps ≠ 0 := by positivity
    refine Int.dvd_of_mul_dvd_mul_left two ?_
    have e₂ : Y + 2 ^ halves steps * ((kinds.map fun k => (k.1 * 2 ^ b + 1) ^ k.2).prod * (signed (2 ^ b) T).2) ≡
      2 ^ halves steps * ((kinds.map fun k => (k.1 * 2 ^ b + 1) ^ k.2).prod * (signed (2 ^ b) T).1) [MOD 2 ^ (halves steps + b * T.length)] := Nat.eq_of_beq_eq_true are
    have e₄ := (Int.natCast_modEq_iff.2 e₂).symm.dvd
    rw [noErrors_eq counted, noErrors_signed, signed_eq]
    refine (dvd_of_eq ?_).trans ((dvd_sub e₄ (by push_cast at near ⊢; exact near)).trans (dvd_of_eq ?_))
    · push_cast; rw [← pow_mul, ← pow_add]
    · push_cast; ring
end

/-! ## The tables of one sum

    event_tables digits 118 96 20 5 first steps1 steps2

is `digit_tables` for steps that begin with 5 slots and the table `first`. -/
section
open Lean Elab Command Meta
private def next (w N B : ℕ) (x : ℕ × ℕ) : Step → StateM Masks (ℕ × ℕ)
  | .times _ gens places => do
    let part := x.2 &&& (← linesOf w x.1 gens)
    return (x.1, (x.2 ^^^ part) + cutTo w N x.1 (part * big B places))
  | p => return goB w N B p x
private unsafe def valueUnsafe (α : Type) [Inhabited α] (n : Lean.Name) : CoreM α := evalConst α n
@[implemented_by valueUnsafe] private opaque value (α : Type) [Inhabited α] (n : Lean.Name) : CoreM α

/-- `event_tables name w N b r start steps1 steps2 …` -/
elab "event_tables " name:ident w:num N:num b:num r:num start:ident parts:ident+ : command => liftTermElabM do
  let (w, N, B, r) := (w.getNat, N.getNat, 2 ^ b.getNat, r.getNat)
  let whole := (← getCurrNamespace) ++ name.getId
  let nat := mkConst ``Nat
  let values := #[mkNatLit w, mkNatLit N, mkNatLit B]
  let leads (l n A n' A' : Expr) := mkAppN (mkConst ``LeadsB) (values ++ #[l, n, A, n', A'])
  let start ← realizeGlobalConstNoOverloadWithInfo start
  let mut (x, masks) := ((r, ← value ℕ start), ({} : Masks))
  let mut before := mkConst start
  let mut done : Array (Expr × Expr × Expr × Expr) := #[]  -- the steps, the slots and the table after them, and the theorem
  for part in parts, k in [1:parts.size + 1] do
    let steps ← realizeGlobalConstNoOverloadWithInfo part
    let n := x.1
    for p in ← value (List Step) steps do (x, masks) := (next w N B x p).run masks
    let last := k = parts.size
    let table := whole ++ .mkSimple s!"table{k}"
    unless last do
      addDecl (.defnDecl (mkDefinitionValEx table [] nat (mkRawNatLit x.2) ReducibilityHints.abbrev .safe [table]))
    let after := if last then mkNatLit x.2 else mkConst table
    let (slots, slots') := (mkNatLit n, mkNatLit x.1)
    -- `runB … = true`, by evaluation
    let ends ← withLocalDeclD `m nat fun m => withLocalDeclD `B nat fun B =>
      mkLambdaFVars #[m, B] (mkApp2 (mkConst ``Bool.and) (mkApp2 (mkConst ``Nat.beq) m slots') (mkApp2 (mkConst ``Nat.beq) B after))
    let is ← mkEq (mkAppN (mkConst ``runB) (values ++ #[mkConst steps, slots, before, ends])) (mkConst ``true)
    let eval := mkApp3 (mkConst ``of_decide_eq_true) is (← synthInstance (mkApp (mkConst ``Decidable) is)) (← mkEqRefl (mkConst ``true))
    let theorem_ := whole ++ .mkSimple s!"part{k}"
    let proof := mkAppN (mkConst ``LeadsB.of) (values ++ #[mkConst steps, slots, before, slots', after, eval])
    addDecl (.thmDecl { name := theorem_, levelParams := [], type := leads (mkConst steps) slots before slots' after, value := proof })
    done := done.push (mkConst steps, slots', after, mkConst theorem_)
    before := after
  let (l, n', A', proof) := done.back!
  let mut (l, proof) := (l, proof)
  for k in (List.range (done.size - 1)).reverse do
    let (l₁, _, _, h) := done[k]!
    proof ← mkAppM ``LeadsB.append #[h, proof]
    l ← mkAppM ``HAppend.hAppend #[l₁, l]
  addDecl (.thmDecl { name := whole, levelParams := [], type := leads l (mkNatLit r) (mkConst start) n' A', value := proof })
end

/-! ## The smallest example

Three qubits with the checks `ZZI` and `IZZ`, and each qubit is flipped with the probability `p`.  A shot counts if the first check is quiet, and then the decoder leaves the first qubit as it is.  So the event is
that this qubit is flipped, and as the first check is quiet, so is the second qubit:

    p² = (1 − p)³·(p² + 3p³ + …)
-/
namespace EventExample
/-- What an error on each qubit flips: the two checks, and then the first qubit itself -/
def three : Shares := [[(5, 1)], [(3, 1)], [(2, 1)]]
/-- The first qubit is flipped, and the second check is quiet or not: these are the patterns 2 and 3. -/
def J : ℕ := 2 ^ 2 + 2 ^ 3
/-- `F(0) = 2`, `F(2) = −2`, and 0 for the others.  They stand there up to a multiple of `2^35`. -/
def start : ℕ := 2 + (2 ^ 35 - 2) * 2 ^ 92
def steps : List Step := [.grow 1, .times 8796093022208 [[1, 2]] [[(1, [0])]], .next 1 0 [2], .times 8796093022208 [[0, 2]] [[(1, [0])]], .drop [0], .cut, .times 8796093022208 [[0]] [[(1, [0])]], .drop [1]]
event_tables digits 46 35 8 2 start steps
/-- **The first four numbers**: 0, 0, 1 and 3 -/
theorem numbers : ∀ i < 4, counts (picked 1 2 J) (kindOf [1]) (seen three) 0 i = [0, 0, 1, 3].getD i 0 :=
  picked_numbers (k := 1) (r := 2) (J := J) (W := three) (T := [0, 0, 1, 3]) (J' := 12) (σ := [2, 4]) (τ := [1, 2]) (kinds := [(1, 3)]) (b := 8) (steps := steps) (ms := [2, 2]) (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) rfl (by decide +kernel)
    (by decide +kernel) digits (by decide +kernel)
/-- The patterns have to be the same in the numbers of the slots. -/
theorem not_others : turned 1 2 [2, 4] [1, 2] J 10 = false := by decide +kernel
/-- The table at the start has to be the one of these patterns. -/
theorem not_all : starts 46 35 2 12 1 = false := by decide +kernel
end EventExample
end LogicalQ.Noise.Spectrum
