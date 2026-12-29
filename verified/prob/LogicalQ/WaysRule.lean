import LogicalQ.WaysTable
import LogicalQ.RoundNumbers
/-!
# The rule: a lower end for every decoder, from the ways to lose

`Derives.ways`: noise at operations, a table of its effects, and groups of ways in this table.  Then `≥ q` can be derived for every decoder.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Ways
open Finset
open LogicalQ.Noise
open LogicalQ.Layers.Far (chance Shares)
open LogicalQ.Layers (poly addP scaleP mulP powP lineP poly_add poly_scale poly_mul poly_pow poly_line lowerOk lower_ok)

/-- Each place has one error, or three of which each flips what the others flip together.  No share is above `most`, and four shares of three errors are not above `w`. -/
noncomputable def sitesOk (most w : ℕ) (S : List (List Site)) : Bool :=
  allOf (allOf fun s => Bool.and (threes s.flips) (Bool.and (Nat.ble s.share most) (Bool.or (Nat.beq s.flips.length 1) (Nat.ble (Nat.mul 4 s.share) w)))) S

theorem sitesOk_right {most w : ℕ} {S : List (List Site)} (h : sitesOk most w S = true) : ∀ s ∈ S.flatten, threes s.flips = true ∧ s.share ≤ most ∧ (s.flips.length = 1 ∨ 4 * s.share ≤ w) := fun s hs => by
  obtain ⟨l, hl, hs⟩ := List.mem_flatten.1 hs
  have := allOf_right _ (allOf_right _ h l hl) s hs
  simp only [Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq] at this
  exact ⟨this.1, Nat.le_of_ble_eq_true this.2.1, this.2.2.imp id Nat.le_of_ble_eq_true⟩

/-- The bound. -/
noncomputable def endOf (A B N two most w : ℕ) (u : ℝ) : ℝ :=
  A * u ^ 3 - B * u ^ 3 * (u * (1 + w * u)) - 1 / 2 * (two * (u * (1 + w * u)) ^ 4 + ((3 * most * N : ℕ) : ℝ) * (u * (1 + w * u)) ^ 5 + (N : ℝ) ^ 2 * (u * (1 + w * u)) ^ 6)

/-- Twice the bound, as a polynomial. -/
def endP (A B N two most w : ℕ) : List ℤ :=
  addP (powP (2 * A) 3) (scaleP (-1) (addP (mulP (powP (2 * B) 4) (lineP 1 w 1)) (addP (mulP (powP two 4) (lineP 1 w 4)) (addP (mulP (powP (3 * most * N : ℕ) 5) (lineP 1 w 5)) (mulP (powP (N ^ 2) 6) (lineP 1 w 6))))))
theorem end_poly (A B N two most w : ℕ) (u : ℝ) : poly (endP A B N two most w) u = 2 * endOf A B N two most w u := by
  simp only [endP, poly_add, poly_scale, poly_mul, poly_pow, poly_line, endOf]
  push_cast; ring

/-- The kernel compares the polynomials: `L` is below the bound, or it is not positive. -/
theorem end_right {A B N two most w D : ℕ} {L : List ℤ} {cuts more : List ℕ} (ok : lowerOk (addP (scaleP 2 L) (powP 1 3)) (endP A B N two most w) D cuts more = true) {u : ℝ} (h0 : 0 ≤ u)
    (h1 : D * u ≤ (more.getLastD 0 : ℕ)) : poly L u ≤ 0 ∨ poly L u < endOf A B N two most w u := by
  have := lower_ok ok h0 h1
  rw [end_poly, poly_add, poly_scale, poly_pow] at this
  push_cast at this
  rcases h0.eq_or_lt with rfl | pos
  · have zero : endOf A B N two most w 0 = 0 := by simp [endOf]
    rw [zero] at this
    left; rcases this with h | h <;> linarith
  · have : 0 < u ^ 3 := by positivity
    rcases ‹_ ∨ _› with h | h
    · left; linarith
    · right; linarith

section
variable {t : Table} {n D m : ℕ} {top w : ℕ} {S : List (List Site)} {u : ℝ}

/-- **The errors at each place have the same law as independent errors**, one for each effect in the table.  The share `k` of an effect says how likely its error is: at least `k·u·(1 − k·u)`,
and at most `k·u·(1 + w·u)`. -/
def Alone (W : Sources) (t : Table) (n w : ℕ) (u : ℝ) (r : ℕ → ℝ) : Prop :=
  Shares (fun i : Fin n => r i) (fun i => shareAt t i) u (u * (1 + w * u)) ∧
  ∀ event : ℕ → Bool, ℙ W (fun T => event T.flips = true) = ℙ (own (values t n) r) fun T => event T.flips = true

theorem alone (table : tableOk t n (D + m) S = true) (sites : sitesOk top w S = true) (h0 : 0 ≤ u) (few : 4 * (top * u) ≤ 1) :
    ∃ r, Alone (shared u (S.flatten.map Site.flips) (S.flatten.map Site.share)) t n w u r := by
  obtain ⟨once, low, all, shares⟩ := table_right table
  have site := sitesOk_right sites
  set U := S.flatten.map Site.flips with hU
  set k := S.flatten.map Site.share with hk
  have less : ∀ x ∈ k, 4 * ((x : ℝ) * u) ≤ 1 := fun x hx => by
    obtain ⟨s, hs, rfl⟩ := List.mem_map.1 hx
    have : ((s.share : ℕ) : ℝ) ≤ top := by exact_mod_cast (site s hs).2.1
    nlinarith
  have zip : ∀ x ∈ U.zip k, 4 * ((x.2 : ℝ) * u) ≤ 1 ∧ (x.1.length = 1 ∨ 4 * x.2 ≤ w) := fun x hx => by
    rw [hU, hk, List.zip_map'] at hx
    obtain ⟨s, hs, rfl⟩ := List.mem_map.1 hx
    exact ⟨less _ (List.mem_map.2 ⟨s, hs, rfl⟩), (site s hs).2.2⟩
  have get : ∀ i : Fin n, (values t n).getD i 0 = valueAt t i := fun i => by rw [List.getD_eq_getElem?_getD, values_get i.2]; rfl
  refine ⟨fun j => rateOf u U k ((values t n).getD j 0), ?_, fun event => prob_own (N := D + m) (V := values t n)
    (fun l hl => by obtain ⟨s, hs, rfl⟩ := List.mem_map.1 hl; exact (site s hs).1) h0 less once all low event⟩
  have b := fun i : Fin n => rate_bounds h0 (w := w) (valueAt t i) zip
  have e : ∀ i : Fin n, shareOf U k (valueAt t i) = shareAt t i := fun i => shares i i.2
  refine ⟨h0, by nlinarith [mul_nonneg h0 (mul_nonneg (Nat.cast_nonneg w : (0 : ℝ) ≤ w) h0)], fun i => ?_, fun i => ?_, fun i => ?_, fun i => ?_⟩
  · simp only [get]; exact (b i).1
  · simp only [get]; linarith [(b i).2.1]
  · simp only [get]; rw [← e i]; exact (b i).2.2.1
  · simp only [get]; rw [← e i]; exact (b i).2.2.2

/-- What the errors at the places flip. -/
theorem places_small (table : tableOk t n (D + m) S = true) : ∀ l ∈ shared u (S.flatten.map Site.flips) (S.flatten.map Site.share), ∀ x ∈ l, x.1 < 2 ^ (D + m) := fun l hl x hx => by
  obtain ⟨-, low, all, -⟩ := table_right table
  rw [shared, List.zipWith_map] at hl
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hl
  rw [List.getElem_zipWith] at hx
  obtain ⟨v, hv, rfl⟩ := List.mem_map.1 hx
  exact low v (all _ (List.mem_map.2 ⟨_, List.getElem_mem _, rfl⟩) v hv)

/-- What errors flip together that can happen. -/
theorem flips_small {N : ℕ} {T : Happened} : ∀ {W : Sources} (_ : ∀ l ∈ W, ∀ x ∈ l, x.1 < 2 ^ N) {i : ℕ} {q : ℝ}, (T, q) ∈ everyError i W → T.flips < 2 ^ N := by
  intro W
  induction W generalizing T with
  | nil => intro _ i q h; simp only [everyError, List.mem_singleton, Prod.mk.injEq] at h; rw [h.1]; exact Nat.two_pow_pos N
  | cons l W ih =>
    intro low i q h
    have rest := fun l hl => low l (List.mem_cons_of_mem _ hl)
    rcases List.mem_append.1 h with h | h
    · obtain ⟨c, hc, e⟩ := List.mem_map.1 h
      cases e; exact ih rest hc
    · obtain ⟨x, hx, h⟩ := List.mem_flatMap.1 h
      obtain ⟨c, hc, e⟩ := List.mem_map.1 h
      cases e
      exact Nat.xor_lt_two_pow (low l List.mem_cons_self x.1 (by have := List.mem_zipIdx hx; rw [this.2.2]; exact List.getElem_mem _)) (ih rest hc)

variable {W : Sources} {r : ℕ → ℝ} {p : Pairs} {cap A B N most two : ℕ} {gs : List (List (List ℕ))}
  (law : Alone W t n w u r) (P : Part t n D p cap 0 (2 ^ D) gs A B N) (small : n ≤ 4096)
  (sum : (gs.flatten.flatten.map tallySum).sum < 2 ^ 40) (under : lanesUnder (gs.flatten.flatten.map tallyOf).sum most 256 = true) (pairs : p.sum ≤ two)
  (near : cap * (u * (1 + w * u)) ≤ 1)
include law P small sum under pairs near

/-- With every table of answers, `bad` is at least as likely. -/
theorem ways_sum {C : Type*} (answer : ℕ → C) {bad : ℕ → C → Prop} (twin : ∀ x y c, x / 2 ^ D ≠ y / 2 ^ D → bad x c ∨ bad y c) :
    endOf A B N two most w u ≤ ℙ W fun T => bad T.flips (answer (T.syndrome D)) := by
  classical
  obtain ⟨rates, law⟩ := law
  have main := lower_sum P small sum under pairs rates near answer twin
  refine main.trans (le_of_eq ?_)
  have sets := prob_sets (V := values t n) (r := r) values_length (fun T : Finset (Fin n) => bad (flipsIn t n T) (answer (flipsIn t n T % 2 ^ D))) (univ.filter fun T => bad (flipsIn t n T) (answer (flipsIn t n T % 2 ^ D))) fun T => by simp
  rw [Finset.sum_filter] at sets
  have own := law fun x => decide (bad x (answer (x % 2 ^ D)))
  simp only [decide_eq_true_eq] at own
  show _ = ℙ _ fun T => bad T.flips (answer (T.flips % 2 ^ D))
  rw [own]
  refine (Eq.trans ?_ sets.symm).trans (prob_congr fun T hT => ?_)
  · rfl
  · have e : flipsIn t n (placesIn n T) = T.flips := congrArg Happened.flips (happenedAt_placesIn (u := 0) values_length (possible_own.1 hT))
    show bad (flipsIn t n (placesIn n T)) (answer (flipsIn t n (placesIn n T) % 2 ^ D)) ↔ _
    rw [e]

/-- **A lower end for every decoder that reads the syndrome.** -/
theorem Derives.ways {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {B' : Run → Prop} (low : ∀ l ∈ W, ∀ x ∈ l, x.1 < 2 ^ (D + m))
    (twin : ∀ T T' : Happened, T.logical D % 2 ^ m ≠ T'.logical D % 2 ^ m → ∀ c, B' ⟨T, c⟩ ∨ B' ⟨T', c⟩)
    (only : ∀ T T' : Happened, T.flips = T'.flips → ∀ c, B' ⟨T, c⟩ → B' ⟨T', c⟩) {q : ℝ} (less : q < endOf A B N two most w u) :
    Derives W D C words B' .ge q := by
  have all : Derives W D C words (fun r => B' r ∨ 2 ^ (D + m) ≤ r.errors.flips) .ge q := by
    refine Derives.every less fun answer => ?_
    have := ways_sum law P small sum under pairs near answer (bad := fun x c => (∃ T : Happened, T.flips = x ∧ B' ⟨T, c⟩) ∨ 2 ^ (D + m) ≤ x) fun x y c ne => ?_
    · refine this.trans (le_of_eq (prob_congr fun T _ => ?_))
      exact ⟨fun h => h.imp (fun ⟨T', e, b⟩ => only T' T e _ b) id, fun h => h.imp (fun b => ⟨T, rfl, b⟩) id⟩
    · by_cases hx : 2 ^ (D + m) ≤ x
      · exact .inl (.inr hx)
      by_cases hy : 2 ^ (D + m) ≤ y
      · exact .inr (.inr hy)
      have less : ∀ {z}, ¬ 2 ^ (D + m) ≤ z → z / 2 ^ D < 2 ^ m := fun h => Nat.div_lt_of_lt_mul (by rw [← pow_add]; exact not_le.1 h)
      exact (twin ⟨[], x⟩ ⟨[], y⟩ (by show x / 2 ^ D % 2 ^ m ≠ y / 2 ^ D % 2 ^ m; rwa [Nat.mod_eq_of_lt (less hx), Nat.mod_eq_of_lt (less hy)]) c).imp (fun b => .inl ⟨_, rfl, b⟩) fun b => .inl ⟨_, rfl, b⟩
  exact Rules.smaller_possible all fun r can h => h.resolve_right (not_le.2 (by obtain ⟨q, hq⟩ := can; exact flips_small low hq))
end
end LogicalQ.Ways
