import LerProof.EveryNearby
import LerProof.EveryStock
/-!
# What can spoil the curve of a set of errors, from tables

`Store` has all numbers that the kernel checks for one distance and one probability `p₀`: the tables of the arcs (`spans`, `shores`) and the same tables in the units of `Kit.count`.  From
them `lonely_store` says how likely it is that nothing spoils the curve of a set of errors.

What a circuit has to meet is in the hypotheses about `q`, the likelihoods of the edges at `p₀`: `Fees` (one price for each kind of edge between two checks) and `Banks` (all errors from
one check to a side together).
-/
namespace LerProof
open DecoderProof
open Memory (add_le raise raise_nonneg raise_sum)

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

namespace Word

theorem lsum_mono {n m : Nat} {f : Nat → Int} (f₀ : ∀ l, 0 ≤ f l) (h : n ≤ m) : lsum n f ≤ lsum m f := by
  induction h with
  | refl => exact Int.le_refl _
  | step _ ih => rw [lsum]; have := f₀ ‹_›; omega

/-- What an arc may lose is less than its levels weigh. -/
theorem limit_width {w : Word} {d : Nat} {y : Nat → Nat} {c : Int} (c₀ : 0 < c) (wins : 0 < w.slack d y) (small : ∀ l < d, w.err l = true → (w.toll : Int) + c ≤ 2 * y l) {a b : Nat} (ab : a ≤ b) (hb : b ≤ d) :
    w.limit d y c a b + 1 ≤ total y b - total y a := by
  classical
  -- between two levels
  have part (f : Nat → Int) : lsum b f - lsum a f = lsum d fun l => if inside l (a, b) then f l else 0 := (lsum_inside f ab hb).symm
  have rise : w.rise y b - w.rise y a ≤ total y b - total y a := by
    unfold Word.rise total
    rw [part, part]
    exact lsum_le fun l _ => by split <;> (try split) <;> omega
  have first : w.rise y b - w.rise y a - w.slack d y + 1 ≤ total y b - total y a := by omega
  unfold limit
  split
  · next tied =>
    by_cases h : ∃ l < d, a ≤ l ∧ l < b ∧ w.err l = true
    · rw [if_pos h]
      obtain ⟨l, hl, al, lb, e⟩ := h
      have := small l hl e
      have down : w.rise y a - w.rise y b + 2 * y l ≤ total y b - total y a := by
        have one := lsum_one hl (2 * (y l : Int))
        have p₁ := part fun l => if w.err l then (y l : Int) else -(y l : Int)
        have p₂ := part fun l => (y l : Int)
        have sum : (lsum d fun k => if k = l then 2 * (y l : Int) else 0) ≤ (lsum d fun l => if inside l (a, b) then (if w.err l then (y l : Int) else -(y l : Int)) else 0) + lsum d fun l => if inside l (a, b) then (y l : Int) else 0 := by
          rw [← lsum_add]
          refine lsum_le fun k _ => ?_
          by_cases k' : k = l
          · subst k'
            have ins : inside k (a, b) = true := by simp only [inside, decide_eq_true_eq]; omega
            rw [if_pos rfl, if_pos ins, if_pos ins, if_pos e]; omega
          · rw [if_neg k']; split <;> (try split) <;> omega
        unfold Word.rise total
        omega
      split <;> omega
    · rw [if_neg h]; omega
  · exact first
end Word

namespace Memory.Ways
variable {W : Weights} {d r : Nat}

/-! ## The tables -/

/-- **What the kernel has for one distance and one probability `p₀`**: the plans and the tables for arcs between two places (`mid`, `mids`) and from a place to a side (`side`, `shores`), and the
same tables for the words. -/
structure Store where
  mid : Plan
  side : Plan
  mids : List (List Nat)
  shores : List (List Nat)
  /-- So many numbers has a row. -/
  n : Nat
  /-- All errors from one check to a side, in units of `1 / side.den`. -/
  bank : Nat
  c₀ : Rat
  b : Rat
  o : Nat
  bits : Nat
  wide : Nat
  Ut : Nat
  Uh : Nat
  R : Nat × Nat → Nat

namespace Store
variable (B : Store)

/-- The same tables, for the words. -/
def kit (W : Weights) (d : Nat) : Word.Kit := ⟨d, W.ledge d, B.o, B.bits, B.wide, B.Ut, B.Uh, B.R⟩

/-- The row of the tables for an arc between two levels. -/
def row (d : Nat) (e : Nat × Nat) : List Nat := if e.1 = 0 then B.shores.getD (e.2 - 1) [] else if e.2 = d then B.shores.getD (d - e.1 - 1) [] else B.mids.getD (e.2 - e.1) []
/-- Its units. -/
def unit (d : Nat) (e : Nat × Nat) : Nat := if e.1 = 0 ∨ e.2 = d then B.side.den * 2 ^ B.side.fine else B.mid.den * 2 ^ B.mid.fine
/-- The number of its last loss. -/
def last (W : Weights) (d : Nat) (e : Nat × Nat) : Nat := (Word.total (W.ledge d) e.2 - Word.total (W.ledge d) e.1 + 12).toNat

/-- All rows are in the tables for the words. -/
noncomputable def moved (W : Weights) (d : Nat) : Bool := Plan.allOf (Word.ends d) fun e => force (last W d e) fun J => (Nat.blt J B.n && Nat.blt J (B.row d e).length) && (B.kit W d).stocked (B.unit d e) (B.row d e) e J

/-- **What the numbers have to fulfil.** -/
structure Ready (W : Weights) (d : Nat) (fees : List Nat) (ρ : Nat) : Prop where
  low : 13 ≤ B.mid.frame.cut + B.mid.frame.low ∧ 13 ≤ B.side.frame.cut + B.side.frame.low
  dens : 0 < B.mid.den ∧ 0 < B.side.den
  spanning : B.mid.Spanning W (d - 2) fees ρ (B.mid.frame.cut + B.mid.frame.low - 13) B.n
  coasting : B.side.Coasting W d fees B.bank B.c₀ B.b ρ (B.side.frame.cut + B.side.frame.low - 13) B.n
  kit : (B.kit W d).Ready
  few : d - 1 ≤ B.mids.length

/-- **What the kernel checks.** -/
structure Checked (W : Weights) (d : Nat) (fees : List Nat) (ρ : Nat) : Prop where
  spans : B.mid.spans W (d - 2) fees ρ (B.mid.frame.cut + B.mid.frame.low - 13) B.n B.mids = true
  shores : B.side.shores W d fees B.bank ρ (B.side.frame.cut + B.side.frame.low - 13) B.n B.shores = true
  moved : B.moved W d = true

variable {B} {fees : List Nat} {ρ : Nat} {good : W.Good} {odd : d % 2 = 1} {hd : 3 ≤ d}

/-- **Each source of arcs has its row.** -/
theorem sources_row (ready : B.Ready W d fees ρ) (checked : B.Checked W d fees ρ) {q : Nat → Rat} (hq : Fees d r q fees (1 / B.mid.den)) (hq' : Fees d r q fees (1 / B.side.den))
    (banks : Banks d r q ((B.bank : Rat) / B.side.den)) {P : Point} {S : List Leg} {X : List Hop} (t : Trail d r 0 P S X) (few : X.length ≤ 1) {s : Origin}
    (hs : s ∈ (t.curve W few odd hd).sources (twoSides W d r good odd hd) ρ) : s.1 ∈ Word.ends d ∧ ∀ j < B.n, upTo q s.2 ((j : Int) - 13) * B.unit d s.1 ≤ ((B.row d s.1).getD j 0 : Nat) := by
  have loss {P : Plan} (h : 13 ≤ P.frame.cut + P.frame.low) (j : Nat) : P.lossAt (P.frame.cut + P.frame.low - 13 + j) = (j : Int) - 13 := by unfold Plan.lossAt; omega
  have at_level {a : Nat} (ha : a ∈ (t.curve W few odd hd).places) : 1 ≤ nodeLevel d r a ∧ nodeLevel d r a < d ∧ Inner d r (place d r a) ∧ (place d r a).1 = nodeLevel d r a := by
    obtain ⟨lt, low, high, -⟩ := Curve.places_inner ha
    exact ⟨low, high, (t.places_apart ha ha (Nat.le_refl _)).1, (level_inner lt).symm⟩
  have levels {l : Nat} (h₁ : 1 ≤ l) (h₂ : l < d) : l ∈ Word.levels d := (Word.mem_levels d).2 ⟨h₁, h₂⟩
  unfold Curve.sources at hs
  rcases List.mem_append.1 hs with hs | hs
  · -- from the near side
    obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hs
    obtain ⟨low, high, inner, level⟩ := at_level hb
    refine ⟨List.mem_append_left _ (List.mem_map.2 ⟨_, levels low high, rfl⟩), fun j hj => ?_⟩
    have := Plan.near_spec good odd hd hq' banks ready.coasting checked.shores inner (heavy W d r).m hj
    rw [loss ready.low.2, level] at this
    unfold unit row
    rw [if_pos (.inl rfl), if_pos rfl]
    rw [Rat.natCast_mul]; exact this
  rcases List.mem_append.1 hs with hs | hs
  · -- to the far side
    obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hs
    obtain ⟨low, high, inner, level⟩ := at_level ha
    refine ⟨List.mem_append_right _ (List.mem_append_left _ (List.mem_map.2 ⟨_, levels low high, rfl⟩)), fun j hj => ?_⟩
    have := Plan.far_spec good odd hd hq' banks ready.coasting checked.shores inner (heavy W d r).m hj
    rw [loss ready.low.2, level] at this
    unfold unit row
    rw [if_pos (.inr rfl), if_neg (by simp only; omega), if_pos rfl]
    rw [Rat.natCast_mul]; exact this
  · -- between two places
    obtain ⟨⟨a, b⟩, he, rfl⟩ := List.mem_map.1 hs
    have le := Curve.places_rise _ he
    obtain ⟨ha, hb⟩ := pairsOf_mem he
    simp only at le ha hb
    obtain ⟨low, high, inner, level⟩ := at_level ha
    obtain ⟨low', high', inner', level'⟩ := at_level hb
    obtain ⟨-, -, up, apart⟩ := t.places_apart ha hb le
    refine ⟨List.mem_append_right _ (List.mem_append_right _ (List.mem_flatMap.2 ⟨_, levels low high, List.mem_map.2 ⟨_, List.mem_filter.2 ⟨levels low' high', decide_eq_true le⟩, rfl⟩⟩)), fun j hj => ?_⟩
    have few := ready.few
    have := Plan.spans_spec good odd hd hq ready.spanning checked.spans (Curve.places_inner hb).1 inner inner' (show nodeLevel d r b - nodeLevel d r a < B.mids.length by omega) up (by omega) (by omega) apart (heavy W d r).m hj
    rw [loss ready.low.1] at this
    unfold unit row
    rw [if_neg (by simp only; omega), if_neg (by simp only; omega), if_neg (by simp only; omega)]
    rw [Rat.natCast_mul]; exact this
/-- **How likely it is that nothing spoils the curve of a set of errors**, if an error on an edge is at most as likely as `μ` times `q` says, with `μ ≤ 1`. -/
theorem lonely_store (ready : B.Ready W d fees ρ) (checked : B.Checked W d fees ρ) {q : Nat → Rat} (hq : Fees d r q fees (1 / B.mid.den)) (hq' : Fees d r q fees (1 / B.side.den))
    (banks : Banks d r q ((B.bank : Rat) / B.side.den)) {P : Point} {S : List Leg} {X : List Hop} (t : Trail d r 0 P S X) (few : X.length ≤ 1) {h : Nat} {T : List (Point × Point)}
    (traced : Traced W d r h 4 T (t.curve W few odd hd)) {ps : List Rat} (law : Law ps) {μ : Rat} (μ₀ : 0 ≤ μ) (μ₁ : μ ≤ 1) (hps : ∀ i, ps.getD i 0 ≤ μ * q i) {ω : Rat}
    (chains : rsum (Curve.wholes (sides W d r good odd hd)) (wgt q) ≤ ω) {k : Nat} {v : Nat}
    (is : v = (B.kit W d).count ((Word.ends d).map (B.kit W d).stat) ((List.range d).map (W.ledge d)) (Word.levels d) k (spell W (0, 0, 0) none T).1 (spell W (0, 0, 0) none T).2.1 (spell W (0, 0, 0) none T).2.2)
    (small : v ≤ 2 ^ k) :
    wgt (fun i => ps.getD i 0) (t.curve W few odd hd).errors * calmly (fun i => ps.getD i 0) ((t.curve W few odd hd).around (sides W d r good odd hd) ρ) * (1 - μ * (ω + (v : Rat) / ((2 ^ k : Nat) : Rat))) ≤
      Pr ps ((t.curve W few odd hd).Lonely (sides W d r good odd hd) ρ 4 (W.ledge d)) := by
  classical
  generalize hK : t.curve W few odd hd = K at *
  let w := Word.of (spell W (0, 0, 0) none T).1 (spell W (0, 0, 0) none T).2.1 (spell W (0, 0, 0) none T).2.2
  have word : K.word = w := traced.word
  let i (e : Nat × Nat) : Nat := (max (w.limit d (W.ledge d) 4 e.1 e.2) (-12 - 1) + 13).toNat
  have hi (e : Nat × Nat) : (i e : Int) = max (w.limit d (W.ledge d) 4 e.1 e.2) (-12 - 1) + 13 := by show ((Int.toNat _ : Nat) : Int) = _; omega
  let one (e : Nat × Nat) : Rat := ((B.kit W d).tee e (i e) : Rat) / (B.kit W d).Ut
  let more (e : Nat × Nat) : Rat := ((B.kit W d).aitch e (i e) : Rat) / (B.kit W d).Uh
  have one₀ (e : Nat × Nat) : 0 ≤ one e := ratio_nonneg _ _
  have more₀ (e : Nat × Nat) : 0 ≤ more e := ratio_nonneg _ _
  have wins : 0 < w.slack d (W.ledge d) := by rw [← word]; exact traced.wins
  have small' : ∀ l < d, w.err l = true → (w.toll : Int) + 4 ≤ 2 * (W.ledge d) l := fun l hl e => by rw [← word] at e ⊢; exact traced.small l hl e
  -- the tables for one source
  have rows : ∀ s ∈ K.sources (twoSides W d r good odd hd) ρ, K.most (W.ledge d) 4 (-12) s.1 = (i s.1 : Int) - 13 ∧ upTo q s.2 ((i s.1 : Int) - 13) ≤ one s.1 ∧ tilt d (W.ledge d) (K.most (W.ledge d) 4 (-12)) 2 (1 / 2) q s ≤ more s.1 := by
    intro s hs
    obtain ⟨he, row⟩ := sources_row ready checked hq hq' banks t few (hK ▸ hs)
    have checks := Plan.allOf_spec checked.moved _ he
    rw [force_eq, Bool.and_eq_true, Bool.and_eq_true] at checks
    obtain ⟨⟨h₁, h₂⟩, stocked⟩ := checks
    have h₁ : last W d s.1 < B.n := Nat.le_of_ble_eq_true h₁
    have h₂ : last W d s.1 < (B.row d s.1).length := Nat.le_of_ble_eq_true h₂
    obtain ⟨le₁, le₂⟩ := Word.ends_le he
    have ab : s.1.1 ≤ s.1.2 := by
      rcases List.mem_append.1 he with h | h
      · have := Word.mem_nears h; omega
      rcases List.mem_append.1 h with h | h
      · have := Word.mem_fars h; omega
      · exact (Word.mem_mids h).2.1
    have total₀ := Word.total_le (y := W.ledge d) ab
    have J : (last W d s.1 : Int) = Word.total (W.ledge d) s.1.2 - Word.total (W.ledge d) s.1.1 + 12 := by show ((Int.toNat _ : Nat) : Int) = _; omega
    have most : K.most (W.ledge d) 4 (-12) s.1 = (i s.1 : Int) - 13 := by
      have same : K.limit (W.ledge d) 4 s.1 = w.limit d (W.ledge d) 4 s.1.1 s.1.2 := by rw [← word]; exact K.limit_word ab le₂
      have := hi s.1
      show max (K.limit (W.ledge d) 4 s.1) (-12 - 1) = _
      rw [same]; omega
    have limit := Word.limit_width (c := 4) (by decide) wins small' ab le₂
    have unit₀ : 0 < B.unit d s.1 := by
      unfold unit; split
      · exact Nat.mul_pos ready.dens.2 (Nat.two_pow_pos _)
      · exact Nat.mul_pos ready.dens.1 (Nat.two_pow_pos _)
    obtain ⟨a, b⟩ := Word.stocked_spec (K := B.kit W d) (i := i s.1) h₂ stocked unit₀ ready.kit.units hq.nonneg (fun j hj => row j (by omega)) (by have := hi s.1; omega)
    refine ⟨most, a, Rat.le_trans (le_of_same (rsum_congr fun t _ => ?_)) b⟩
    have width : width d (W.ledge d) s.1 = Word.total (W.ledge d) s.1.2 - Word.total (W.ledge d) s.1.1 := lsum_inside _ ab le₂
    have fine : LerProof.Fine d (W.ledge d) (K.most (W.ledge d) 4 (-12)) (s.1, t) ↔ (i s.1 : Int) - 13 < t.1 ∧ t.1 < (last W d s.1 : Int) - 12 := by
      unfold LerProof.Fine
      simp only [most, width]; omega
    unfold tilted
    by_cases c : (i s.1 : Int) - 13 < t.1 ∧ t.1 < (last W d s.1 : Int) - 12
    · rw [if_pos (fine.2 c), if_pos c]
    · rw [if_neg fun h => c (fine.1 h), if_neg c]
  -- the sum over the words
  have good' : (B.kit W d).count ((Word.ends d).map (B.kit W d).stat) ((List.range d).map (W.ledge d)) (Word.levels d) k (spell W (0, 0, 0) none T).1 (spell W (0, 0, 0) none T).2.1
      (spell W (0, 0, 0) none T).2.2 ≤ 2 ^ k := by rw [← is]; exact small
  obtain ⟨harm, mids⟩ := Word.count_spec ready.kit (mask := (spell W (0, 0, 0) none T).1) (hop := (spell W (0, 0, 0) none T).2.1) (toll := (spell W (0, 0, 0) none T).2.2) traced.mask
    (Int.le_of_lt wins) (t := one) more₀ (fun e _ j hj => by rw [show j = i e by have := hi e; exact Int.ofNat.inj (hj.trans this.symm)]; exact Rat.le_refl)
    (fun e _ j hj => by rw [show j = i e by have := hi e; exact Int.ofNat.inj (hj.trans this.symm)]; exact Rat.le_refl) (k := k) good'
  have inv : (2 : Rat) * (1 / 2) = 1 := by grind
  have pairs := K.mids_sum (S := sides W d r good odd hd) (ρ := ρ) more₀
  rw [word] at pairs
  have pairs : 17 * rsum (K.mids (S := sides W d r good odd hd) ρ (heavy W d r).m) (fun s => more s.1) ≤ 1 := Rat.le_trans (Rat.mul_le_mul_of_nonneg_left pairs (by decide)) mids
  have main := K.lonely_le (S := sides W d r good odd hd) (G := twoSides W d r good odd hd) (ρ := ρ) (y := W.ledge d) (c := 4) (L := -12) law hq.nonneg μ₀ μ₁ hps (heavy_ok good odd (by omega)) level_far level_near chains
    (t := one) (h := more) (fun s hs => by obtain ⟨m, a, -⟩ := rows s hs; rw [m]; exact a) (σ := 2) (τ := 1 / 2) (κ := 17 / 16) (by grind) (by grind) inv (fun s hs => (rows s hs).2.2) (by grind) (by grind)
  have spoiled := K.spoiled_word (G := twoSides W d r good odd hd) (ρ := ρ) (y := W.ledge d) (ω := ω) one₀ more₀ (σ := 2) (τ := 1 / 2) (κ := 17 / 16) (by grind) (by grind) inv (by grind)
  rw [word] at spoiled
  refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_left ?_ (Rat.mul_nonneg (wgt_nonneg law.getD_nonneg _) (calmly_nonneg law.getD_le_one _))) main
  have all : K.spoiled (twoSides W d r good odd hd) ρ (W.ledge d) ω one 2 (1 / 2) (17 / 16) more ≤ ω + (v : Rat) / ((2 ^ k : Nat) : Rat) := by
    rw [is]; exact Rat.le_trans spoiled (add_le Rat.le_refl harm)
  have := Rat.mul_le_mul_of_nonneg_left all μ₀
  grind
end Store
end Memory.Ways
end LerProof
