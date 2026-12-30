import LogicalQ.RangeLines
import LogicalQ.CurveRate
/-!
# All small `p`, for noise with rates such as `5·p`, `2·p` and `p/10`

A model such as SI1000 flips a qubit with `5·p` before it is measured, and an idle qubit has an error with `p/10`.  Both ends then have the probability of no error as a factor, with each rate in
its place:

    (1 − p/10)⁸⁴·(1 − p)⁴⁸·(1 − 5·p)²¹·(c₂·p² + c₃·p³ + …)  ≤  ℙ[ c ≠ L ]

The kernel counts as in `RangeLines.lean`, with the largest rate `m·x` as the unit at all places.  It finds the numbers `C_k` of

    ℙ[ c ≠ L ] = Σ_k C_k·x^k·(1 − m·x)^(n − k),

and one equation with large numbers, at `x = −2^b`, says which series belongs to them.  No table is added up twice.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Digits
open Finset Noise Noise.Curves Noise.Spectrum
open LerProof hiding Fault Circuit
open DecoderProof (Graph Edge)
open Syndromes hiding Kind

/-! ## The same probability, with places of several rates -/

/-- What the errors flip of the bits that are looked at -/
noncomputable def looked (sel : List ℕ) (D : ℕ) (W : Shares) : Shares := W.map fun c => c.map fun a => (glimpse sel D a.1, a.2)

theorem likely_looked {R : Type*} [CommRing R] (E : ℕ → Bool) (x : R) (sel : List ℕ) (D : ℕ) : ∀ (W : Shares) (v : ℕ),
    likely (fun v => E (glimpse sel D v)) x W v = likely E x (looked sel D W) (glimpse sel D v)
  | [], _ => rfl
  | c :: W, v => by
    have ih := likely_looked E x sel D W
    unfold looked at ih ⊢
    simp only [likely, List.map_cons, List.map_map, Function.comp_def, ih, glimpse_xor]

theorem means_likely {m : ℕ} (x : ℝ) (E : ℕ → Bool) : ∀ {W : Shares}, (∀ c ∈ W, (c.map (·.2)).sum ≤ m) → ∀ v,
    means ((placed m W).map (casesAt m x)) (fun v => if E v = true then 1 else 0) v = likely E x W v
  | [], _, _ => rfl
  | c :: W, h, v => by
    obtain ⟨one, h⟩ := List.forall_mem_cons.1 h
    have ih := means_likely x E h
    have lists : ∀ c : List (ℕ × ℕ), (c.map fun a => (a.2 : ℝ) * x * likely E x W (v ^^^ a.1)).sum =
        x * (c.map fun a => (a.2 : ℝ) * (likely E x W (v ^^^ a.1) - likely E x W v)).sum + ((c.map (·.2)).sum : ℕ) * x * likely E x W v := by
      intro c
      induction c with
      | nil => simp
      | cons a c h => simp only [List.map_cons, List.sum_cons, h]; push_cast; ring
    show ((casesAt m x (m - (c.map (·.2)).sum, c)).map fun a => a.1 * means ((placed m W).map (casesAt m x)) (fun v => if E v = true then 1 else 0) (v ^^^ a.2)).sum = _
    simp only [ih, casesAt, casesOf, List.map_cons, List.map_map, Function.comp_def, List.sum_cons, Nat.xor_zero, likely, lists, Nat.cast_sub one]
    ring

section
variable {sel : List ℕ} {m D : ℕ} {W : Shares}

theorem chance_likely (mass : ∀ c ∈ W, (c.map (·.2)).sum ≤ m) (small : ∀ c ∈ W, ∀ a ∈ c, a.1 < 2 ^ (D + 1)) (S : ℕ → Prop) [DecidablePred S] (x : ℝ) :
    chanceOf sel m D W S x = likely (fun v => decide (S v)) x (looked sel D W) 0 := by
  have cases_lt : ∀ c ∈ (placed m W).map (casesAt m x), ∀ a ∈ c, a.2 < 2 ^ (D + 1) := fun c hc a ha => by
    obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hc
    obtain ⟨s, hs, rfl⟩ := List.mem_map.1 hr
    rcases List.mem_cons.1 ha with rfl | ha
    · exact Nat.two_pow_pos _
    · simp only [List.map_map, List.mem_map, Function.comp_def] at ha
      obtain ⟨b, hb, rfl⟩ := ha
      exact small s hs b hb
  have mean : chanceOf sel m D W S x = means ((placed m W).map (casesAt m x)) (fun v => if (fun v => decide (S (glimpse sel D v))) v = true then 1 else 0) 0 := by
    rw [chanceOf, ← means_weight _ cases_lt]
    refine sum_congr rfl fun v _ => ?_
    rw [← casesAt_map, weightOf_rows]
    by_cases h : S (glimpse sel D v) <;> simp [h]
  rw [mean, means_likely x _ mass, likely_looked (fun v => decide (S v)), glimpse_zero]

/-- **The probability at a whole number `−B`**, from what the tables count -/
theorem likely_tables (mass : ∀ c ∈ W, (c.map (·.2)).sum ≤ m) (small : ∀ c ∈ W, ∀ a ∈ c, a.1 < 2 ^ (D + 1)) (S : ℕ → Prop) [DecidablePred S] (B : ℕ) :
    likely (fun v => decide (S v)) (-B : ℤ) (looked sel D W) 0 = ∑ k ∈ range ((keptRows (glimpse sel D) (placed m W)).length + 1),
      ((polyOf (keptRows (glimpse sel D) (placed m W)) ((range (2 ^ (sel.length + 1))).filter S)).coeff k : ℤ) * (-B) ^ k * (m * B + 1 : ℤ) ^ ((keptRows (glimpse sel D) (placed m W)).length - k) := by
  have full := placed_full mass
  have small' : ∀ r ∈ placed m W, ∀ a ∈ r.2, a.1 < 2 ^ (D + 1) := fun r hr a ha => by obtain ⟨s, hs, rfl⟩ := List.mem_map.1 hr; exact small s hs a ha
  have pos : (0 : ℝ) ≤ m * B := by positivity
  have less : (m : ℝ) * (-B : ℝ) < 1 := by linarith
  have value := seen_curve (glimpse_xor sel D) (glimpse_zero sel D) (glimpse_lt sel D) small' full S less
  have value : chanceOf sel m D W S (-B : ℝ) = _ := value
  rw [chance_likely mass small, scaled (polyOf_under (kept_full _ full) _).degree (sub_pos.2 less).ne'] at value
  have map := likely_map (Int.castRingHom ℝ) (fun v => decide (S v)) (-B : ℤ) (looked sel D W) 0
  simp only [map_neg, map_natCast, eq_intCast] at map
  have : ((likely (fun v => decide (S v)) (-B : ℤ) (looked sel D W) 0 : ℤ) : ℝ) = ((∑ k ∈ range ((keptRows (glimpse sel D) (placed m W)).length + 1),
      ((polyOf (keptRows (glimpse sel D) (placed m W)) ((range (2 ^ (sel.length + 1))).filter S)).coeff k : ℤ) * (-B) ^ k * (m * B + 1 : ℤ) ^ ((keptRows (glimpse sel D) (placed m W)).length - k) : ℤ) : ℝ) := by
    rw [map, value]; push_cast
    exact sum_congr rfl fun k _ => by rw [show (1 - m * (-B : ℝ)) = m * B + 1 by ring]
  exact_mod_cast this
end

theorem likely_not {R : Type*} [CommRing R] (E : ℕ → Bool) (x : R) : ∀ (W : Shares) (v : ℕ), likely (fun v => !E v) x W v = 1 - likely E x W v
  | [], v => by cases h : E v <;> simp [likely, h]
  | c :: W, v => by
    have ih := likely_not E x W
    have lists : ∀ c : List (ℕ × ℕ), (c.map fun a => (a.2 : R) * (1 - likely E x W (v ^^^ a.1) - (1 - likely E x W v))).sum = -(c.map fun a => (a.2 : R) * (likely E x W (v ^^^ a.1) - likely E x W v)).sum := by
      intro c
      induction c with
      | nil => simp
      | cons a c h => simp only [List.map_cons, List.sum_cons, h]; ring
    simp only [likely, ih, lists]; ring

/-! ## From the counts to the series -/

/-- `Σ_k C_k·(−B)^k·(m·B + 1)^(n − k)` -/
def countsAt (m B : ℕ) : ℕ → List ℕ → ℤ
  | _, [] => 0
  | n, a :: C => ((a * (m * B + 1) ^ n : ℕ) : ℤ) - B * countsAt m B (n - 1) C
theorem countsAt_eq (m B : ℕ) : ∀ (n : ℕ) (C : List ℕ), countsAt m B n C = ∑ k ∈ range C.length, (C.getD k 0 : ℤ) * (-B) ^ k * (m * B + 1 : ℤ) ^ (n - k)
  | n, [] => by simp [countsAt]
  | n, a :: C => by
    rw [countsAt, countsAt_eq m B (n - 1) C, List.length_cons, sum_range_succ', mul_sum]
    simp only [List.getD_cons_succ, List.getD_cons_zero, pow_zero, Nat.sub_zero, mul_one]
    rw [sub_eq_add_neg, add_comm, ← sum_neg_distrib]
    push_cast
    refine congrArg₂ _ (sum_congr rfl fun k _ => ?_) rfl
    rw [show n - (k + 1) = n - 1 - k by omega]; ring

/-- **One equation with large numbers**: `T` are the first numbers of the series, if `C` are the first counts of the tables. -/
def seriesOf (b m n : ℕ) (kinds : List (ℕ × ℕ)) (C T : List ℕ) : Bool :=
  Nat.beq C.length T.length && Nat.ble T.length (n + 1) && Nat.blt ((Nat.succ (kinds.map fun k => k.2 * k.1).sum) ^ (T.length - 1)) (2 ^ b) && T.all (fun a => Nat.blt a (2 ^ b)) &&
    decide ((((2 ^ b) ^ T.length : ℕ) : ℤ) ∣ countsAt m (2 ^ b) n C - ((kinds.map fun k => (k.1 * 2 ^ b + 1) ^ k.2).prod : ℕ) * poly T (-(2 ^ b : ℕ) : ℤ))

section
variable {sel : List ℕ} {m D : ℕ} {W : Shares} {kinds : List (ℕ × ℕ)}

theorem seriesOf_right (mass : ∀ c ∈ W, (c.map (·.2)).sum ≤ m) (small : ∀ c ∈ W, ∀ a ∈ c, a.1 < 2 ^ (D + 1)) (S : ℕ → Prop) [DecidablePred S]
    (tallied : tally kinds ((seen (looked sel D W)).map (Spectrum.kindOf (kinds.map (·.1)))) = true) {b n : ℕ} {C T : List ℕ} (length : (keptRows (glimpse sel D) (placed m W)).length = n)
    (is : ∀ k < C.length, C.getD k 0 = (polyOf (keptRows (glimpse sel D) (placed m W)) ((range (2 ^ (sel.length + 1))).filter S)).coeff k) (ok : seriesOf b m n kinds C T = true) :
    ∀ k < T.length, counts (fun v => decide (S v)) (Spectrum.kindOf (kinds.map (·.1))) (seen (looked sel D W)) 0 k = T.getD k 0 := by
  simp only [seriesOf, Bool.and_eq_true, Nat.beq_eq, Nat.ble_eq, Nat.blt_eq, List.all_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨same, most⟩, wide⟩, below⟩, dvd⟩ := ok
  refine counts_of_mod (B := 2 ^ b) (y := noError (Spectrum.kindOf (kinds.map (·.1))) (-(2 ^ b : ℕ) : ℤ) (seen (looked sel D W)) * poly T (-(2 ^ b : ℕ) : ℤ)) (fun c _ => rate_le_kindOf _ c) (fun k hk => ?_)
    (fun k hk => ?_) ?_ (by rw [poly_eq, sub_self]; exact dvd_zero _)
  · rw [tally_sum tallied]
    calc _ ≤ (Nat.succ (kinds.map fun k => k.2 * k.1).sum) ^ k := Nat.pow_le_pow_left (Nat.le_succ _) _
      _ ≤ (Nat.succ (kinds.map fun k => k.2 * k.1).sum) ^ (T.length - 1) := Nat.pow_le_pow_right (Nat.succ_pos _) (Nat.le_sub_one_of_lt hk)
      _ < _ := wide
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk]; exact below _ (List.getElem_mem hk)
  · rw [likely_seen, likely_tables mass small S, length, noErrors_eq tallied, noErrors_signed]
    rw [countsAt_eq, same] at dvd
    rw [← sum_range_add_sum_Ico _ most, add_sub_right_comm]
    refine dvd_add ?_ (dvd_sum fun k hk => ?_)
    · refine (dvd_of_eq (by push_cast; ring)).trans (dvd.trans (dvd_of_eq ?_))
      refine congrArg (· - _) (sum_congr rfl fun k hk => ?_)
      rw [is k (same ▸ mem_range.1 hk)]
    · refine Dvd.dvd.mul_right (Dvd.dvd.mul_left ?_ _) _
      rw [neg_pow]
      exact Dvd.dvd.mul_left (pow_dvd_pow _ (mem_Ico.1 hk).1) _

/-- The probability of an event is a curve, with the probability of no error as a factor. -/
theorem chance_curve (mass : ∀ c ∈ W, (c.map (·.2)).sum ≤ m) (small : ∀ c ∈ W, ∀ a ∈ c, a.1 < 2 ^ (D + 1)) (S : ℕ → Prop) [DecidablePred S]
    (tallied : tally kinds ((seen (looked sel D W)).map (Spectrum.kindOf (kinds.map (·.1)))) = true) {X : ℕ} (less : smaller X kinds = true) :
    Curve (fun x => chanceOf sel m D W S x) (noErrors kinds) id (fun k => counts (fun v => decide (S v)) (Spectrum.kindOf (kinds.map (·.1))) (seen (looked sel D W)) 0 k) (1 / X) := by
  simpa only [chance_likely mass small S] using event_series (fun v => decide (S v)) tallied less

theorem chance_le_one (mass : ∀ c ∈ W, (c.map (·.2)).sum ≤ m) (small : ∀ c ∈ W, ∀ a ∈ c, a.1 < 2 ^ (D + 1)) (S : ℕ → Prop) [DecidablePred S]
    (tallied : tally kinds ((seen (looked sel D W)).map (Spectrum.kindOf (kinds.map (·.1)))) = true) {X : ℕ} (less : smaller X kinds = true) : chanceOf sel m D W S (1 / X) ≤ 1 := by
  have other := (event_series (fun v => !decide (S v)) tallied less).lower (m := 0) (c := fun _ => 0) (fun _ h => absurd h (Nat.not_lt_zero _)) (by positivity) le_rfl
  rw [chance_likely mass small S]
  simp only [range_zero, sum_empty, mul_zero, likely_not] at other
  linarith

/-- **One check of the tables**, and what they count: `S` are the patterns with a sure answer. -/
theorem curves_counts {w b κ K M n : ℕ} {G : Graph} {l : List (ℕ × ℕ)} {lo hi : List ℕ} (ok : curves w b κ M m D n sel G l W lo hi = true) :
    (∀ c ∈ W, (c.map (·.2)).sum ≤ m) ∧ (keptRows (glimpse sel D) (placed m W)).length = n ∧ ∃ S : ℕ → Prop, ∃ _ : DecidablePred S, Means G sel l K κ S ∧
      (∀ k < lo.length, lo.getD k 0 = (polyOf (keptRows (glimpse sel D) (placed m W)) ((range (2 ^ (sel.length + 1))).filter fun v => S (v ^^^ 1))).coeff k) ∧
      ∀ k < hi.length, hi.getD k 0 = (polyOf (keptRows (glimpse sel D) (placed m W)) ((range (2 ^ (sel.length + 1))).filter fun v => ¬ S v)).coeff k := by
  obtain ⟨fine, ok⟩ := if_true'.1 ok
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, Nat.ble_eq] at fine
  obtain ⟨⟨⟨length, few⟩, light⟩, mass⟩ := fine
  rw [settleRows_eq, settleRows_eq, ← keptRows] at ok
  obtain ⟨is, ok₁⟩ := if_true'.1 ok
  obtain ⟨room, ok₂⟩ := if_true'.1 ok₁
  clear ok ok₁
  obtain rfl := Nat.eq_of_beq_eq_true is
  obtain ⟨S, dec, means, low, high⟩ := sums_sound (K := K) length few light (kept_full _ (placed_full mass)) (roomy_right room) ok₂
  refine ⟨mass, rfl, S, dec, means, fun k hk => ?_, fun k hk => ?_⟩
  · rw [low, List.length_map, List.length_range] at hk; rw [low]; simp [List.getD, hk]
  · rw [high, List.length_map, List.length_range] at hk; rw [high]; simp [List.getD, hk]
end
end LogicalQ.Digits

namespace LogicalQ
open DecoderProof (Graph)
open Noise Noise.Spectrum
variable {n : ℕ}

/-- What both ends need: the rates of the places, the decimals of the two series, and a last number `K` that is large enough for all others together.  It comes from `ℙ ≤ 1` at `x = 1/(L·P)`. -/
def Digits.closes (L P α β : ℕ) (kinds : List (ℕ × ℕ × ℕ)) (units : List (ℕ × ℕ)) (N H : List ℕ) (K : ℕ) (low high : List (ℕ × ℕ)) : Bool :=
  Nat.ble (α * P) β && Nat.blt 0 P && kindsAre L kinds units && smaller (L * P) units && below L 0 low N && above L 0 high (H ++ [K]) && covers (L * P) 1 units H K 1

section
variable {e : Experiment n} {f : Found} {S : Priced} {like : List (List Rate)} {V : Values}

/-- **By the kernel**, for every `p ≤ α/β` at once, if the places have several rates: `N` and `H` are the first numbers of the two series. -/
theorem Priced.counted_kinds {w b b' κ K M D P C : ℕ} {sel : List ℕ} {l : List (ℕ × ℕ)} {Q : Shares} {lo hi N H : List ℕ} {x : String} {low high : List (ℕ × ℕ)} {kinds : List (ℕ × ℕ × ℕ)}
    {units : List (ℕ × ℕ)} (n : ℕ) (ok : Digits.curves w b κ M S.m D n sel S.weighs.graph l S.shares lo hi = true) (bits : f.asked.bits.length = D) (one : f.asked.parts.length = 1)
    (fitted : S.weighs.fits S.den D S.shares Q = true) (ranged : Weighs.ranged S.den Q K l = true) (unit : S.den * S.α = S.L * S.β) (small : (S.weighs.graph.all fun g => decide (g.obs < 2)) = true)
    (hL : 0 < S.L) (hα : 0 < S.α) (hβ : 0 < S.β) (room : ∀ V', e.MadeFor like V' → K * S.δ.at (e.noise.values V') ≤ κ)
    (made : ∀ V', e.MadeFor like V' → S.Value e V' (V'.number x) ∧ 0 < V'.number x) (here : S.Value e V (V.number x))
    (tallied : tally units ((seen (Digits.looked sel D S.shares)).map (kindOf (units.map (·.1)))) = true)
    (lows : Digits.seriesOf b' S.m n units lo N = true) (highs : Digits.seriesOf b' S.m n units hi H = true) (closes : Digits.closes S.L P S.α S.β kinds units N H C low high = true) :
    (RangeFact.every (.curve x kinds low)).Holds e f S like V ∧ (RangeFact.some (.curve x kinds high)).Holds e f S like V := by
  subst bits
  simp only [Digits.closes, Bool.and_eq_true, Nat.ble_eq, Nat.blt_eq] at closes
  obtain ⟨⟨⟨⟨⟨⟨range, hP⟩, kinds_are⟩, less⟩, low_le⟩, le_high⟩, last⟩ := closes
  have hL' : (0 : ℝ) < S.L := by exact_mod_cast hL
  have hP' : (0 : ℝ) < P := by exact_mod_cast hP
  have hβ' : (0 : ℝ) < S.β := by exact_mod_cast hβ
  have inside : V.number x / S.L ≤ 1 / (S.L * P : ℕ) := by
    have most : V.number x ≤ 1 / P := here.high.trans (by rw [div_le_div_iff₀ hβ' hP', one_mul]; exact_mod_cast range)
    calc _ ≤ 1 / P / (S.L : ℝ) := div_le_div_of_nonneg_right most hL'.le
      _ = _ := by push_cast; field_simp
  have pos : 0 ≤ V.number x / S.L := div_nonneg here.low hL'.le
  suffices main : ∀ T, S.Table f T → (Rate.curve x kinds low).at V ≤ (e.chance f V T fun s l => ∀ V', e.MadeFor like V' → ∀ C, S.Near e V' T s C → S.weighs.graph.observables C ≠ l) ∧
      (e.chance f V T fun s l => ∃ V', e.MadeFor like V' ∧ ∃ C, S.Near e V' T s C ∧ S.weighs.graph.observables C ≠ l) ≤ (Rate.curve x kinds high).at V from
    ⟨fun T is => (main T is).1, fun T is => (main T is).2⟩
  intro T is
  obtain ⟨fine, -, rows⟩ := is.rows here
  have small' : ∀ r ∈ S.shares, ∀ a ∈ r, a.1 < 2 ^ (f.asked.bits.length + 1) := one ▸ is.small here
  obtain ⟨mass, length, S', dec, means, is_low, is_high⟩ := Digits.curves_counts (K := K) ok
  have first := Digits.seriesOf_right mass small' (fun v => S' (v ^^^ 1)) tallied length is_low lows
  have second := Digits.seriesOf_right mass small' (fun v => ¬ S' v) tallied length is_high highs
  have curve := Digits.chance_curve mass small' (fun v => S' (v ^^^ 1)) tallied less
  have ge := curve.lower (m := N.length) (c := fun k => (N.getD k 0 : ℝ)) (fun k hk => by rw [first k hk]) pos inside
  have le := (zeros_ends_for (Digits.chance_curve mass small' (fun v => ¬ S' v) tallied less) second (most := 1) (den := 1)
    (by simpa using Digits.chance_le_one mass small' (fun v => ¬ S' v) tallied less) last pos inside).2
  simp only [id] at ge
  rw [← poly_eq] at ge
  rw [← poly_more] at le
  have none₀ := curve.none_nonneg _ pos inside
  have ge := (mul_le_mul_of_nonneg_left (by simpa using decimals_le hL here.low low_le) none₀).trans ge
  have le := le.trans (mul_le_mul_of_nonneg_left (by simpa using le_decimals hL here.low le_high) none₀)
  rw [← Rate.curve_at hL kinds_are] at ge le
  -- what a decoder of the class answers for `s`, if this is sure
  have sure : ∀ V', e.MadeFor like V' → ∀ s c C, c < 2 → S' (LerProof.Syndromes.look sel s c) → S.Near e V' T s C → S.weighs.graph.observables C = c := fun V' hV' s c C hc hS near => by
    obtain ⟨value, pos⟩ := made V' hV'
    obtain ⟨μ, μ0, between⟩ := Weighs.ranged_right fitted is unit hα ranged value.value pos value.high
    exact means _ μ _ μ0 between (room V' hV') s c hc hS C near.1 (observables_small small C) near.2
  have as_chance (P : ℕ → Prop) [DecidablePred P] : Digits.chanceOf sel S.m f.asked.bits.length S.shares P (V.number x / S.L) = e.chance f V T fun s l => P (LerProof.Syndromes.look sel s l) := by
    rw [Digits.chanceOf, Experiment.chance, rows, one]
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [Digits.glimpse_eq]; congr
  rw [as_chance] at ge le
  constructor
  · refine ge.trans (Experiment.chance_mono fine fun s _ l hl hS V' hV' C near same => ?_)
    rw [one, pow_one] at hl
    have other : l ^^^ 1 < 2 := Nat.xor_lt_two_pow (n := 1) hl (by norm_num)
    have flip : LerProof.Syndromes.look sel s (l ^^^ 1) = LerProof.Syndromes.look sel s l ^^^ 1 := LerProof.Syndromes.other hl other (by rcases (by omega : l = 0 ∨ l = 1) with rfl | rfl <;> decide) sel s
    have := sure V' hV' s (l ^^^ 1) C other (flip ▸ hS) near
    rw [same] at this
    rcases (by omega : l = 0 ∨ l = 1) with rfl | rfl <;> revert this <;> decide
  · refine le_trans (Experiment.chance_mono fine fun s _ l hl ⟨V', hV', C, near, no⟩ hS => ?_) le
    rw [one, pow_one] at hl
    exact no (sure V' hV' s l C hl hS near)
end

/-- **A published value of `p` from the curve**, if the ends have several rates -/
theorem Experiment.HoldsForRange.point_kinds {e : Experiment n} {like : List (List Rate)} (h : e.HoldsForRange like) {x : String} {L α β : ℕ} {kinds : List (ℕ × ℕ × ℕ)} (units : List (ℕ × ℕ))
    {lows highs : List (ℕ × ℕ)} (ends : e.ends = [(.ge, .curve x kinds lows), (.le, .curve x kinds highs)]) (range : e.range = [[.num 0 0, .name x, .div (.num α 0) (.num β 0)]]) {name : String}
    {p low high : ℕ × ℕ} (allowed : (e.point name x p low high).allowed = true) (kinds_are : (Nat.blt 0 L && kindsAre L kinds units) = true)
    (ok : ((p.1 / p.2 : ℚ) ≤ α / β ∧ (low.1 / 10 ^ low.2 : ℚ) ≤ curveAt L units lows (p.1 / p.2) ∧ curveAt L units highs (p.1 / p.2) ≤ (high.1 / 10 ^ high.2 : ℚ))) :
    (e.point name x p low high).HoldsForRange like := by
  simp only [Bool.and_eq_true, Nat.blt_eq] at kinds_are
  obtain ⟨L₀, kinds_are⟩ := kinds_are
  obtain ⟨most, ge, le⟩ := ok
  have value (V : Values) (inside : (e.point name x p low high).InRange V) : V.number x = ((p.1 / p.2 : ℚ) : ℝ) := by
    have := inside _ (List.mem_singleton.2 rfl)
    simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, Rate.at, pow_zero, div_one] at this
    push_cast; exact le_antisymm this.2.1 this.1.1
  refine h.at allowed (fun V inside r hr => ?_) fun V inside b hb => ?_
  · rw [range] at hr
    obtain rfl := List.mem_singleton.1 hr
    have pos : (0 : ℝ) ≤ V.number x := by rw [value V inside]; push_cast; positivity
    have less : V.number x ≤ (α : ℝ) / β := by rw [value V inside]; have := (Rat.cast_le (K := ℝ)).2 most; push_cast at this ⊢; exact this
    simpa [Rate.at] using ⟨⟨pos, pos.trans less⟩, less⟩
  · rw [ends]
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hb
    have ge := (Rat.cast_le (K := ℝ)).2 ge
    have le := (Rat.cast_le (K := ℝ)).2 le
    rw [curveAt_cast, ← value V inside, ← Rate.curve_at L₀ kinds_are] at ge le
    rcases hb with rfl | rfl
    · refine ⟨_, .head _, .inl ⟨rfl, rfl, ?_⟩⟩
      simp only [Rate.at]; push_cast at ge; exact ge
    · refine ⟨_, .tail _ (.head _), .inr ⟨rfl, rfl, ?_⟩⟩
      simp only [Rate.at]; push_cast at le; exact le
end LogicalQ
