import LogicalQ.EdgesForAll
import LogicalQ.NearLines
/-!
# The derivation of a whole curve: both ends for every `p ≤ p₀`

The lines are those of `NearLines.lean`, but each one holds for every `p` of the range, and the ends are functions of `p`:

    ∀ s: { s = d } D { c = L(C) for a C ∈ near(s) }
    ℙ[ L(C) ≠ L(T) for every C ∈ near(∂T) ] ≥ (1 − M·p)·a·p²        ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) ] ≤ b·p² + c·p³
    ────────────────────────────────────────────────────────────────────────────────────────────
    ℙ[E] ≥ (1 − M·p)·a·p²                                           ℙ[E] ≤ b·p² + c·p³

The kernel looks at all pairs of errors once, for the weights at the end `p₀` of the range (`TwoErrors.Checked`).  A set of edges that is the lightest one there, and has as few edges as the others,
stays the lightest one for every smaller `p` (`LightestForAll.lean`).
-/
namespace LogicalQ
open DecoderProof (Graph)
open Noise LerProof.Syndromes
open scoped LerProof
variable {n : ℕ}

namespace Noise
/-- Only what can be flipped counts. -/
theorem Shares.mean_mono_of {N : ℕ} {u : ℝ} {W : Shares} (fair : W.Fair u) (small : ∀ r ∈ W, ∀ x ∈ r, x.1 < 2 ^ N) {g h : ℕ → ℝ} (le : ∀ v < 2 ^ N, g v ≤ h v) {v : ℕ} (hv : v < 2 ^ N) :
    W.mean u g v ≤ W.mean u h v := by
  induction W generalizing v with
  | nil => exact le v hv
  | cons r W ih =>
    have ih := @ih fair.tail fun r' hr' => small r' (.tail _ hr')
    refine add_le_add (mul_le_mul_of_nonneg_left (ih hv) (by linarith [fair.2 r (.head _)])) (List.sum_le_sum fun x hx => ?_)
    exact mul_le_mul_of_nonneg_left (ih (Nat.xor_lt_two_pow hv (small r (.head _) x hx))) (mul_nonneg (Nat.cast_nonneg _) fair.1)
end Noise

/-- What a curve is about: the edges, how much heavier a set may be, and the errors at each place with their shares.  The parameter is `value`, at most `α/β`, and a share is a multiple of
`value/L`. -/
structure Ranged where
  weighs : Weighs
  δ : Rate
  names : Terms
  value : Rate
  L : ℕ
  m : ℕ
  α : ℕ
  β : ℕ
  shares : Shares

namespace Ranged
variable (S : Ranged) (e : Experiment n) (f : Found) (V : Values)
/-- The errors of the circuit, `T`, as the shares say. -/
def Table (T : List Fault) : Prop := sharesOf T (f.asked.bits.length + f.asked.parts.length) S.names S.L S.m S.α S.β = some S.shares
/-- `C ∈ near(s)` -/
def Near (T : List Fault) (s : ℕ) (C : DecoderProof.Choice) : Prop := S.weighs.Close (e.noise.values V) T (S.δ.at (e.noise.values V)) s C
/-- The decoders `D` of the assertion -/
def About (T : List Fault) (decoder : ℕ → Option ℕ) : Prop := S.weighs.Near (e.noise.values V) T f.asked.bits.length (S.δ.at (e.noise.values V)) decoder
/-- **ℙ[φ]**, for a statement about what is flipped: the bits of the decoder, and then the parts of the event. -/
noncomputable def chance (φ : ℕ → ℕ → Prop) : ℝ := S.shares.mean (S.value.at V / S.L) (fun v => Few.one (φ (v % 2 ^ f.asked.bits.length) (v / 2 ^ f.asked.bits.length))) 0
/-- The lines above the derivation: what `E`, `T`, `∂T`, `L(T)`, `C` and `near(s)` are. -/
def text : List String := ({ weighs := S.weighs, δ := S.δ, names := S.names, L := S.L, m := S.m, α := S.α, β := S.β, den := 1, shares := S.shares } : Priced).text e
end Ranged

/-- What a line of the derivation says. -/
inductive RangedFact
  /-- With the errors `T`, the decoder gets `∂T`, and the operators have the values that `L(T)` says. -/
  | flow
  /-- `∀ s: { s = d } D { c = L(C) for a C ∈ near(s) }`: these are the decoders `D`. -/
  | takes
  /-- `ℙ[ L(C) ≠ L(T) for every C ∈ near(∂T) ] ≥ q` -/
  | every (q : Rate)
  /-- `ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) ] ≤ q` -/
  | some (q : Rate)
  /-- `ℙ[E] ⋈ q` -/
  | bound (s : Sign) (q : Rate)
namespace RangedFact
def text (e : Experiment n) (f : Found) : RangedFact → String
  | flow => NearFact.flow.text e f
  | takes => NearFact.takes.text e f
  | every q => (NearFact.every q).text e f
  | some q => (NearFact.some q).text e f
  | bound s q => (NearFact.bound s q).text e f

/-- The meaning of a line, for one value of the parameter -/
def Holds (e : Experiment n) (f : Found) (S : Ranged) (V : Values) : RangedFact → Prop
  | flow => Fact.flow.Holds e f V
  | takes => ∀ T, S.Table f T → ∀ decoder, S.About e f V T decoder → ∀ s < 2 ^ f.asked.bits.length, ∃ C, S.Near e V T s C ∧ decoder s = Option.some (S.weighs.graph.observables C)
  | every q => ∀ T, S.Table f T → q.at V ≤ S.chance f V fun s l => ∀ C, S.Near e V T s C → S.weighs.graph.observables C ≠ l
  | some q => ∀ T, S.Table f T → (S.chance f V fun s l => ∃ C, S.Near e V T s C ∧ S.weighs.graph.observables C ≠ l) ≤ q.at V
  | bound s q => ∀ T, S.Table f T → ∀ decoder, S.About e f V T decoder → s.Holds (S.chance f V fun s l => f.asked.at l (decoder s) = true) (q.at V)
end RangedFact

/-- What the kernel needs to look at all pairs of errors. -/
structure TwoErrors where
  /-- the detectors on the side of the observable -/
  sel : List ℕ
  /-- a factor of two in the odds has so much weight, and `κ` stands for `δ` -/
  unit : ℕ
  κ : ℕ
  den : ℕ
  /-- which edges the errors are -/
  within : Shares
  /-- the edges, with both numbers for their weights -/
  rows : List Few.Row
  /-- the edges on this side: with the higher number, with the lower one, and 1 for each edge; and a table for the search in each of them -/
  lists : LerProof.Syndromes.Kind × LerProof.Syndromes.Kind × LerProof.Syndromes.Kind
  tables : List LerProof.Syndromes.Kind × List LerProof.Syndromes.Kind × List LerProof.Syndromes.Kind
  mp : ℕ
  mm : ℕ
  fuel : ℕ
  high : ℕ
  top : ℕ
  /-- what the errors of each place flip there -/
  seen : Shares
  /-- the errors that flip the same as one -/
  entries : List Few.Entry
  total : ℕ
  low : ℕ
  most : ℕ

namespace TwoErrors
open Few
variable (K : TwoErrors)
/-- One case, see `Few.judges`. -/
noncomputable def judge : ℕ → ℕ → Bool → Bool → Bool → Bool := judges K.tables.1 K.tables.2.1 K.tables.2.2 K.fuel K.κ K.high K.top
/-- What counts of the bits `v`: the detectors on this side, and the observable. -/
noncomputable def look (D v : ℕ) : ℕ := LerProof.Syndromes.look K.sel (v % 2 ^ D) (v / 2 ^ D)

/-- **What the kernel checks.** -/
structure Checked (S : Ranged) (D : ℕ) : Prop where
  fits : S.weighs.fits K.den D S.shares K.within = true
  range : S.α * K.den ≤ S.β * S.L
  unit : 0 < K.unit
  rows : K.rows.map (·.1) = S.weighs.graph
  short : K.rows.length < 256
  sided : Few.sided K.sel K.rows = true
  prices : Few.prices K.sel K.unit S.α (S.β * S.L) K.within 0 K.rows = true
  above : side K.sel counted K.rows = K.lists.1
  below : side K.sel (·.1) K.rows = K.lists.2.1
  ones : side K.sel (fun _ => 1) K.rows = K.lists.2.2
  table₁ : listed K.mp K.lists.1 K.tables.1 = true
  table₂ : listed K.mm K.lists.2.1 K.tables.2.1 = true
  table₃ : listed 1 K.lists.2.2 K.tables.2.2 = true
  high : K.high ≤ K.mp * K.fuel
  top : K.top ≤ K.mm * K.fuel
  seen : squeezed (K.look D) S.shares = K.seen
  fair : (S.shares.all fun r => Nat.ble (Curves.rate r * S.α) (S.β * S.L)) = true
  strict : (K.seen.all fun r => Nat.blt (Curves.rate r * S.α) (S.β * S.L)) = true
  tally : K.seen.flatten.foldr (fun x l => put x.1 x.2 l) [] = flat K.entries
  nothing : K.judge 0 1 true false false = true
  singles : allSame K.judge K.entries = true
  closed : Few.closed K.seen K.entries = true
  total : (K.seen.map Curves.rate).sum = K.total
  pairs : Summed K.judge K.entries 0 0 K.most K.low

/-- The value of the parameter is in the range. -/
structure _root_.LogicalQ.Ranged.Inside (S : Ranged) (e : Experiment n) (V : Values) : Prop where
  names : S.names.Right (e.noise.values V) (S.value.at V)
  pos : 0 < S.value.at V
  le : S.value.at V ≤ S.α / S.β
  pos' : 0 < S.L
  /-- `δ·unit ≤ κ·ln 2` -/
  δ₀ : 0 ≤ S.δ.at (e.noise.values V)

variable {K} {S : Ranged} {e : Experiment n} {f : Found} {V : Values}

theorem look_linear (D v w : ℕ) : K.look D (v ^^^ w) = K.look D v ^^^ K.look D w := by
  rw [look, look, look, ← look_xor]
  congr 1
  · exact Nat.eq_of_testBit_eq fun i => by simp only [Nat.testBit_mod_two_pow, Nat.testBit_xor]; cases decide (i < D) <;> simp
  · exact Nat.eq_of_testBit_eq fun i => by simp only [Nat.testBit_div_two_pow, Nat.testBit_xor]

/-- **Both ends**, for one value of the parameter: how often every set in `near(∂T)` gives another value, and how often one of them does. -/
theorem Checked.ends (h : K.Checked S f.asked.bits.length) (inside : S.Inside e V) (room : S.δ.at (e.noise.values V) * K.unit ≤ K.κ * (693147180559 / 1000000000000)) (one : f.asked.parts.length = 1)
    {T : List Fault} (is : S.Table f T) :
    (1 - K.total * (S.value.at V / S.L)) * (K.low * (S.value.at V / S.L) ^ 2) ≤ (S.chance f V fun s l => ∀ C, S.Near e V T s C → S.weighs.graph.observables C ≠ l) ∧
      (S.chance f V fun s l => ∃ C, S.Near e V T s C ∧ S.weighs.graph.observables C ≠ l) ≤ K.most * (S.value.at V / S.L) ^ 2 + (K.total : ℕ) ^ 3 / 6 * (S.value.at V / S.L) ^ 3 := by
  obtain ⟨-, between⟩ := Weighs.between h.fits is h.range inside.names inside.pos.le inside.le
  obtain ⟨-, small, -, -⟩ := sharesOf_at is inside.names inside.pos.le inside.le
  have hL : (0 : ℝ) < S.L := by exact_mod_cast inside.pos'
  have hβ : (0 : ℝ) < S.β := by
    rcases Nat.eq_zero_or_pos S.β with zero | pos
    · have := inside.pos.trans_le inside.le; rw [zero] at this; simp at this
    · exact_mod_cast pos
  have hu : 0 < S.value.at V / S.L := div_pos inside.pos hL
  have hu₀ : S.value.at V / S.L ≤ S.α / (S.β * S.L : ℕ) := by
    push_cast
    rw [← div_div]; exact div_le_div_of_nonneg_right inside.le hL.le
  unfold Ranged.chance
  generalize S.value.at V / S.L = u at *
  have hd : (0 : ℝ) < (S.β * S.L : ℕ) := by push_cast; positivity
  have ln := ln_two.1
  have ln' : 0 < Real.log 2 := by positivity
  have hS : (0 : ℝ) < K.unit := by exact_mod_cast h.unit
  -- the weights
  have bounds := prices_sound h.unit hu hu₀ between h.prices
  simp only [Nat.zero_add] at bounds
  have a0 : 0 ≤ Real.log (S.α / (S.β * S.L : ℕ) / u) := Real.log_nonneg ((one_le_div hu).2 hu₀)
  have room : S.δ.at (e.noise.values V) * (K.unit / Real.log 2) ≤ K.κ := by
    rw [← mul_div_assoc, div_le_iff₀ ln']
    exact room.trans (mul_le_mul_of_nonneg_left ln (Nat.cast_nonneg _))
  have answers {y z l : ℕ} {C : DecoderProof.Choice} (settled : Settled K.lists.1 K.lists.2.1 K.lists.2.2 K.κ y) (close : S.Near e V T z C) (half : LerProof.Syndromes.look K.sel z l / 2 = y / 2) :
      LerProof.Syndromes.look K.sel z (S.weighs.graph.observables C) = y := by
    rw [← h.above, ← h.below, ← h.ones] at settled
    exact settled.answers h.rows (div_pos hS ln') a0 h.sided bounds h.short room close half
  have small_graph : (S.weighs.graph.all fun g => decide (g.obs < 2)) = true := by
    rw [← h.rows, List.all_map]
    refine List.all_eq_true.2 fun r hr => ?_
    have := List.all_eq_true.1 h.sided r hr
    simp only [Bool.and_eq_true, Nat.blt_eq] at this
    exact decide_eq_true this.1
  -- the sum over all pairs
  have lists : Lists K.mp K.mm K.lists.1 K.lists.2.1 K.lists.2.2 K.tables.1 K.tables.2.1 K.tables.2.2 := ⟨listed_sound h.table₁, listed_sound h.table₂, listed_sound h.table₃⟩
  have judge : Judge K.judge (Settled K.lists.1 K.lists.2.1 K.lists.2.2 K.κ) fun v => Settled K.lists.1 K.lists.2.1 K.lists.2.2 K.κ (v ^^^ 1) := ⟨judges_sound lists h.high h.top⟩
  have nothing : Settled K.lists.1 K.lists.2.1 K.lists.2.2 K.κ 0 := by
    rcases judge.tells h.nothing with ⟨-, h⟩ | ⟨h, -⟩ | h
    · exact h
    · cases h
    · cases h
  have apart : ∀ v, Settled K.lists.1 K.lists.2.1 K.lists.2.2 K.κ (v ^^^ 1) → ¬ Settled K.lists.1 K.lists.2.1 K.lists.2.2 K.κ v := by
    rw [← h.above, ← h.below, ← h.ones]
    rintro v ⟨c, found, heavier, -⟩ ⟨c', found', heavier', -⟩
    obtain ⟨w, less, sub⟩ := prices_order h.prices found
    obtain ⟨w', less', sub'⟩ := prices_order h.prices found'
    have h₁ := heavier' w sub
    have h₂ := heavier w' (by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]; exact sub')
    omega
  have below {W : Shares} (all : (W.all fun r => Nat.blt (Curves.rate r * S.α) (S.β * S.L)) = true) : ∀ r ∈ W, (Curves.rate r : ℝ) * (S.α / (S.β * S.L : ℕ)) < 1 := fun r hr => by
    have := Nat.le_of_ble_eq_true (List.all_eq_true.1 all r hr)
    rw [← mul_div_assoc, div_lt_one hd]; exact_mod_cast this
  have two := two_errors judge (below h.strict) hu.le hu₀ h.tally nothing h.singles h.closed h.pairs apart
  rw [h.total, ← h.seen] at two
  have fair : S.shares.Fair u := by
    refine ⟨hu.le, fun r hr => (mul_le_mul_of_nonneg_left hu₀ (Nat.cast_nonneg _)).trans ?_⟩
    have := Nat.le_of_ble_eq_true (List.all_eq_true.1 h.fair r hr)
    rw [← mul_div_assoc, div_le_one hd]; exact_mod_cast this
  have start : K.look f.asked.bits.length 0 = 0 := by rw [look, Nat.zero_mod, Nat.zero_div, look_zero]
  have back (g : ℕ → ℝ) : (squeezed (K.look f.asked.bits.length) S.shares).mean u g 0 = S.shares.mean u (fun v => g (K.look f.asked.bits.length v)) 0 := by
    rw [mean_squeezed (look_linear _), start]
  rw [back, back] at two
  have two_pow : 2 ^ (f.asked.bits.length + f.asked.parts.length) = 2 ^ f.asked.bits.length * 2 := by rw [one, pow_succ]
  refine ⟨two.1.trans (Shares.mean_mono_of fair small (fun v hv => ?_) (Nat.two_pow_pos _)), le_trans (Shares.mean_mono_of fair small (fun v hv => ?_) (Nat.two_pow_pos _)) two.2⟩
  · by_cases bad : Settled K.lists.1 K.lists.2.1 K.lists.2.2 K.κ (K.look f.asked.bits.length v ^^^ 1)
    · refine (one_le _).trans (one_true fun C close equal => ?_).ge
      have := answers bad close (l := v / 2 ^ f.asked.bits.length) (half_flip _).symm
      rw [equal] at this
      change K.look f.asked.bits.length v = K.look f.asked.bits.length v ^^^ 1 at this
      have := congrArg (·.testBit 0) this
      simp at this
      omega
    · rw [one_false bad]; exact one_nonneg _
  · by_cases good : Settled K.lists.1 K.lists.2.1 K.lists.2.2 K.κ (K.look f.asked.bits.length v)
    · refine (one_false ?_).le.trans (one_nonneg _)
      rintro ⟨C, close, other⟩
      have := answers good close (l := v / 2 ^ f.asked.bits.length) rfl
      rw [look, look_eq, look_eq] at this
      have h₁ := observables_small small_graph C
      have h₂ : v / 2 ^ f.asked.bits.length < 2 := Nat.div_lt_of_lt_mul (two_pow ▸ hv)
      generalize v / 2 ^ f.asked.bits.length = l at this other h₂
      omega
    · rw [one_true good]; exact one_le _
end TwoErrors

/-! ## The rules -/
section
variable {e : Experiment n} {f : Found} {S : Ranged} {V : Values}

/-- **What `D` is**: the assertion says it. -/
theorem H_class_curve : RangedFact.takes.Holds e f S V := fun _ _ decoder h s hs => by
  obtain ⟨C, same, answer, least⟩ := h s hs
  exact ⟨C, ⟨same, least⟩, answer⟩

section
variable {K : TwoErrors} (h : K.Checked S f.asked.bits.length) (inside : S.Inside e V) (room : S.δ.at (e.noise.values V) * K.unit ≤ K.κ * (693147180559 / 1000000000000))
  (one : f.asked.parts.length = 1) {q : Rate}
include h inside room one

/-- **By the kernel**: the pairs of errors for which every set in `near(∂T)` gives another value, while nothing happens at all other places. -/
theorem H_pairs_every (le : q.at V ≤ (1 - K.total * (S.value.at V / S.L)) * (K.low * (S.value.at V / S.L) ^ 2)) : (RangedFact.every q).Holds e f S V := fun _ is =>
  le.trans (h.ends inside room one is).1

/-- **By the kernel**: the pairs of errors for which a set in `near(∂T)` gives another value, and all cases with three errors or more. -/
theorem H_pairs_some (le : K.most * (S.value.at V / S.L) ^ 2 + (K.total : ℕ) ^ 3 / 6 * (S.value.at V / S.L) ^ 3 ≤ q.at V) : (RangedFact.some q).Holds e f S V := fun _ is =>
  (h.ends inside room one is).2.trans le
end

section
variable (each : f.asked.each = true) (one : f.asked.parts.length = 1) (small : (S.weighs.graph.all fun g => decide (g.obs < 2)) = true) (inside : S.Inside e V)
  (fair : (S.shares.all fun r => Nat.ble (Curves.rate r * S.α) (S.β * S.L)) = true) {q : Rate}
include each one small inside fair

omit each small in
/-- If `φ` implies `ψ` for everything that can be flipped, then `ℙ[φ] ≤ ℙ[ψ]`. -/
theorem Ranged.chance_mono {T : List Fault} (is : S.Table f T) {φ ψ : ℕ → ℕ → Prop} (le : ∀ s < 2 ^ f.asked.bits.length, ∀ l < 2, φ s l → ψ s l) : S.chance f V φ ≤ S.chance f V ψ := by
  obtain ⟨-, bits, -, -⟩ := sharesOf_at is inside.names inside.pos.le inside.le
  have hL : (0 : ℝ) < S.L := by exact_mod_cast inside.pos'
  have hβ : (0 : ℝ) < S.β := by
    rcases Nat.eq_zero_or_pos S.β with zero | pos
    · have := inside.pos.trans_le inside.le; rw [zero] at this; simp at this
    · exact_mod_cast pos
  have hu : 0 < S.value.at V / S.L := div_pos inside.pos hL
  have hu₀ : S.value.at V / S.L ≤ S.α / (S.β * S.L : ℕ) := by push_cast; rw [← div_div]; exact div_le_div_of_nonneg_right inside.le hL.le
  have rates : S.shares.Fair (S.value.at V / S.L) := by
    refine ⟨hu.le, fun r hr => (mul_le_mul_of_nonneg_left hu₀ (Nat.cast_nonneg _)).trans ?_⟩
    have := Nat.le_of_ble_eq_true (List.all_eq_true.1 fair r hr)
    rw [← mul_div_assoc, div_le_one (by push_cast; positivity)]; exact_mod_cast this
  refine Shares.mean_mono_of rates bits (fun v hv => ?_) (Nat.two_pow_pos _)
  have two : v / 2 ^ f.asked.bits.length < 2 := Nat.div_lt_of_lt_mul (by rwa [one, pow_succ] at hv)
  by_cases yes : φ (v % 2 ^ f.asked.bits.length) (v / 2 ^ f.asked.bits.length)
  · rw [Few.one_true (le _ (Nat.mod_lt _ (Nat.two_pow_pos _)) _ two yes)]; exact Few.one_le _
  · rw [Few.one_false yes]; exact Few.one_nonneg _

/-- **H-weaken**: if every set in `near(∂T)` gives another value, then `E` happens. -/
theorem H_weaken_curve_every (takes : RangedFact.takes.Holds e f S V) (every : (RangedFact.every q).Holds e f S V) : (RangedFact.bound .ge q).Holds e f S V := fun T is decoder about =>
  (every T is).trans (Ranged.chance_mono one inside fair is fun s hs l hl other => by
    obtain ⟨C, near, answer⟩ := takes T is decoder about s hs
    rw [answer, Asked.one_at each one l hl _ (observables_small small C)]
    exact decide_eq_true (other C near))

/-- **H-weaken**: if `E` happens, then a set in `near(∂T)` gives another value. -/
theorem H_weaken_curve_some (takes : RangedFact.takes.Holds e f S V) (some : (RangedFact.some q).Holds e f S V) : (RangedFact.bound .le q).Holds e f S V := fun T is decoder about =>
  (Ranged.chance_mono one inside fair is fun s hs l hl happens => by
    obtain ⟨C, near, answer⟩ := takes T is decoder about s hs
    rw [answer, Asked.one_at each one l hl _ (observables_small small C)] at happens
    exact ⟨C, near, of_decide_eq_true happens⟩).trans (some T is)
end
end

/-! ## The numbers in both ends -/

theorem curve_low {p m a M A L : ℝ} (h0 : 0 ≤ p) (hL : 0 < L) (a0 : 0 ≤ a) (le : M ≤ m * L) (less : a * L ^ 2 ≤ A) (small : M * p ≤ L) :
    (1 - m * p) * a * p ^ 2 ≤ (1 - M * (p / L)) * (A * (p / L) ^ 2) := by
  have h1 : 1 - m * p ≤ 1 - M * (p / L) := by
    rw [sub_le_sub_iff_left, ← mul_div_assoc, div_le_iff₀ hL]; nlinarith
  have h2 : 0 ≤ 1 - M * (p / L) := by rw [sub_nonneg, ← mul_div_assoc, div_le_one hL]; exact small
  have h3 : a * p ^ 2 ≤ A * (p / L) ^ 2 := by
    rw [div_pow, ← mul_div_assoc, le_div_iff₀ (by positivity)]; nlinarith [mul_le_mul_of_nonneg_right less (sq_nonneg p)]
  rw [mul_assoc]
  exact (mul_le_mul_of_nonneg_right h1 (by positivity)).trans (mul_le_mul_of_nonneg_left h3 h2)

theorem curve_high {p b c M A L : ℝ} (h0 : 0 ≤ p) (hL : 0 < L) (two : A ≤ b * L ^ 2) (three : M ^ 3 / 6 ≤ c * L ^ 3) :
    A * (p / L) ^ 2 + M ^ 3 / 6 * (p / L) ^ 3 ≤ b * p ^ 2 + c * p ^ 3 := by
  refine add_le_add ?_ ?_
  · rw [div_pow, ← mul_div_assoc, div_le_iff₀ (by positivity)]; nlinarith [mul_le_mul_of_nonneg_right two (sq_nonneg p)]
  · rw [div_pow, ← mul_div_assoc, div_le_iff₀ (by positivity)]; nlinarith [mul_le_mul_of_nonneg_right three (pow_nonneg h0 3)]

/-- **Born's rule**: from the lines to the assertion about the final state, for every `p` of the range. -/
theorem Experiment.holds_ranged (e : Experiment n) (f : Found) (S : Ranged) {den : ℕ} {M : Shares} (same : f.same e = true) (known : f.known e = true)
    (shared : f.shared e S.names S.L S.m S.α S.β S.shares = true) (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (fitted : S.weighs.fits den f.asked.bits.length S.shares M = true) (range : S.α * den ≤ S.β * S.L) (reaches : ∀ s < 2 ^ f.asked.bits.length, ∃ C, S.weighs.graph.syndrome C = s)
    (inside : ∀ V, e.InRange V → S.Inside e V) (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, (RangedFact.bound b.1 b.2).Holds e f S V)
    (right : e.Right := by exact Experiment.right_none rfl) : e.HoldsForNear S.weighs S.δ := by
  simp only [Found.same, Bool.and_eq_true, decide_eq_true_eq] at same
  refine ⟨right, f.given, f.asked, f.operators, same.1, same.2, fun V fits_V is x hx => ?_⟩
  have inside := inside V is
  unfold Found.shared at shared
  split at shared <;> [rename_i W' found; cases shared]
  obtain rfl := of_decide_eq_true shared
  obtain ⟨start, h2, found⟩ := Option.bind_eq_some_iff.1 found
  obtain ⟨T, table, shares⟩ := Option.bind_eq_some_iff.1 found
  unfold Found.known at known
  split at known <;> [rename_i signs c h3 h4; cases known]
  rw [e.start_signs, h3, Option.map_some, Option.some.injEq] at h2
  subst h2
  have table := Asked.quick_right table
  rw [Asked.table_signs _ _ _ _ [] x] at table
  refine ⟨signs.at e.bits.length x, by rw [e.start_signs, h3, Option.map_some], T, table, (Weighs.between fitted shares range inside.names inside.pos.le inside.le).1,
    Weighs.some_near reaches _ _ inside.δ₀, fun decoder near b hb => ?_⟩
  have told := Model.told_at (fun s l => f.asked.at l (decoder s)) fits table (fun c' hc => by
    obtain rfl := Option.some.inj (h4.symm.trans hc)
    rcases Bool.or_eq_true_iff.1 known with h | h
    · exact Asked.quiet (Asked.settledAll_right h _ _) _
    · exact Asked.known_right table h4 h) shares fits_V inside.names inside.pos.le inside.le
  refine told.of_eq ?_
  have := ends V is b hb T shares decoder near
  unfold Ranged.chance Few.one at this
  convert this using 4
end LogicalQ
