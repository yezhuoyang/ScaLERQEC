import LogicalQ.ForSmallest
import LogicalQ.StepsColors
import LogicalQ.NearLines
/-!
# The derivation for every decoder for color codes that answers by smallest sets

The lines of `StepsColors.lean` as a derivation that people read.  `answers(s)` are the values that the text of the assertion allows for `d = s`.  There can be more than
one, because several sets can be equally small:

    ∀ s: { s = d } D { c ∈ answers(s) }
    ℙ[ c ≠ L(T) for every c ∈ answers(∂T) ] ≥ low         ℙ[ c ≠ L(T) for a c ∈ answers(∂T) ] ≤ high
    ─────────────────────────────────────────────────────────────────────────────────────────────────
    ℙ[E] ≥ low                                            ℙ[E] ≤ high
-/
namespace LogicalQ
open LerProof (ind scope)
open LerProof.Syndromes (Rated still)
open Noise
variable {n : ℕ}

/-- What the kernel has to know: the errors and their parts without a color, and the errors at each place with their shares.  A share is a multiple of `t/L`. -/
structure Drawn where
  rule : Colored
  names : Terms
  L : ℕ
  m : ℕ
  α : ℕ
  β : ℕ
  den : ℕ
  shares : Shares

/-- What a line of the derivation says. -/
inductive ColorFact
  /-- With the errors `T`, the decoder gets `∂T`, and the operators have the values that `L(T)` says. -/
  | flow
  /-- `∀ s: { s = d } D { c ∈ answers(s) }`: these are the decoders `D`. -/
  | takes
  /-- The decoder that the assertion names is one of them. -/
  | own
  /-- `ℙ[ c ≠ L(T) for every c ∈ answers(∂T) ] ≥ q` -/
  | every (q : Rate)
  /-- `ℙ[ c ≠ L(T) for a c ∈ answers(∂T) ] ≤ q` -/
  | some (q : Rate)
  /-- `ℙ[E] ⋈ q` -/
  | bound (s : Sign) (q : Rate)

section
variable (e : Experiment n) (f : Found) (S : Drawn)

abbrev Drawn.circuit : LerProof.Circuit := asCircuit S.den f.asked.bits.length f.asked.parts.length S.shares
/-- `c ∈ answers(s)` -/
def Drawn.Answer (s c : ℕ) : Prop := (S.rule.rule f.asked.bits.length).counted.Answer s c

def ColorFact.Holds (V : Values) : ColorFact → Prop
  | flow => Fact.flow.Holds e f V
  | takes => ∀ decoder, S.rule.Smallest f.asked.bits.length decoder → ∀ s < 2 ^ f.asked.bits.length, ∃ c, decoder s = Option.some c ∧ S.Answer f s c
  | own => ∀ s < 2 ^ f.asked.bits.length, ∃ c, e.decoder.decoder s = Option.some c ∧ S.Answer f s c
  | every q => q.at V ≤ ((S.circuit f).expect fun s l => ind (∀ c, S.Answer f s c → c ≠ l) : ℚ)
  | some q => ((S.circuit f).expect fun s l => ind (∃ c, S.Answer f s c ∧ c ≠ l) : ℚ) ≤ q.at V
  | bound s q => ∀ decoder, S.rule.Smallest f.asked.bits.length decoder → s.Holds (f.asked.rate (S.circuit f) decoder : ℚ) (q.at V)
end

/-! ## The rules -/
section
variable {e : Experiment n} {f : Found} {S : Drawn} {V : Values}

/-- **What `D` is**: the text says it. -/
theorem H_class_smallest : ColorFact.takes.Holds e f S V := fun _ keeps => keeps

/-- **H-decoder**: a decoder that answers by lightest sets, if all errors have one weight and so have all their parts. -/
theorem H_decoder_smallest {u v : ℕ} (even : S.rule.even u v = true) (keeps : S.rule.About f.asked.bits.length e.decoder.decoder) : ColorFact.own.Holds e f S V :=
  (Colored.smallest_iff even _ _).2 keeps

section
variable {sel : List ℕ} {T : ℕ → Bool} {low high : ℚ} {q : Rate} {u v : ℕ} (even : S.rule.even u v = true)
  (is : ∀ s < 2 ^ f.asked.bits.length, ∀ c, (S.rule.rule f.asked.bits.length).Answer s c → LerProof.Syndromes.allowed sel T s (some c)) (all : scope sel < 2 ^ f.asked.bits.length)
  (rated : Rated (S.circuit f) sel T low high)
  (rest : ((List.range (S.circuit f).detectors.length).filter fun d => !sel.contains d).all (fun d => still (S.circuit f) [d]) = true)
include even is

/-- What the text allows is in the table of the kernel. -/
theorem Drawn.Answer.listed {s c : ℕ} (hs : s < 2 ^ f.asked.bits.length) (h : S.Answer f s c) : c < 2 ∧ T (LerProof.Syndromes.look sel s c) = true := by
  simp only [Colored.even, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true, beq_iff_eq, List.mem_range] at even
  obtain ⟨⟨⟨hu, hv⟩, errors⟩, pairs⟩ := even
  obtain ⟨o, ho, yes, same⟩ := is s hs c (((S.rule.rule f.asked.bits.length).counted_answer hu hv errors pairs s c).1 h)
  obtain rfl : c = o := Option.some.inj same
  exact ⟨ho, yes⟩

include all rated rest
/-- **By the kernel**: the sum over all values `s` of `d`, of the errors `T` with `∂T = s` for which every `c ∈ answers(s)` differs from `L(T)`. -/
theorem H_sum_answers_every (le : q.at V ≤ low) : (ColorFact.every q).Holds e f S V := by
  refine le.trans (Rat.cast_le.2 ?_)
  rw [expect_seen rated.proper rest]
  exact (rated.lower (· &&& scope sel) (LerProof.Syndromes.select_mask (Nat.and_self _))).trans (expect_mono rated.proper fun s _ l _ =>
    LerProof.ind_mono fun h c answer => have ⟨low, yes⟩ := answer.listed even is (Nat.lt_of_le_of_lt Nat.and_le_right all); h c low yes)

/-- The same for one `c ∈ answers(s)` that differs from `L(T)`. -/
theorem H_sum_answers_some (le : high ≤ q.at V) : (ColorFact.some q).Holds e f S V := by
  refine le_trans (Rat.cast_le.2 ?_) le
  rw [expect_seen rated.proper rest]
  exact (expect_mono rated.proper fun s _ l _ => LerProof.ind_mono fun ⟨c, answer, other⟩ h =>
    have ⟨low, yes⟩ := answer.listed even is (Nat.lt_of_le_of_lt Nat.and_le_right all); other (h c low yes)).trans
    (rated.upper (· &&& scope sel) (LerProof.Syndromes.select_mask (Nat.and_self _)))
end

section
variable (each : f.asked.each = true) (one : f.asked.parts.length = 1) (proper : (S.circuit f).Proper) (small : ∀ s < 2 ^ f.asked.bits.length, ∀ c, S.Answer f s c → c < 2) {q r : Rate}
include each one proper small

/-- **H-weaken**: if every value in `answers(∂T)` differs from `L(T)`, then `E` happens. -/
theorem H_weaken_answers_every (le : r.at V ≤ q.at V) (takes : ColorFact.takes.Holds e f S V) (every : (ColorFact.every q).Holds e f S V) :
    (ColorFact.bound .ge r).Holds e f S V := fun decoder keeps => by
  refine (le.trans every).trans (Rat.cast_le.2 (expect_mono proper fun s hs l hl => ?_))
  rw [asCircuit_observables, one] at hl; rw [asCircuit_detectors] at hs
  obtain ⟨c, answer, is⟩ := takes decoder keeps s hs
  rw [answer, Asked.one_at each one l hl _ (small s hs c is)]
  by_cases h : ∀ c, S.Answer f s c → c ≠ l
  · rw [LerProof.ind_true h, if_pos (decide_eq_true (h c is))]
  · rw [LerProof.ind_false h]; split <;> norm_num

/-- **H-weaken**: if `E` happens, then a value in `answers(∂T)` differs from `L(T)`. -/
theorem H_weaken_answers_some (le : q.at V ≤ r.at V) (takes : ColorFact.takes.Holds e f S V) (some : (ColorFact.some q).Holds e f S V) :
    (ColorFact.bound .le r).Holds e f S V := fun decoder keeps => by
  refine (Rat.cast_le.2 (expect_mono proper fun s hs l hl => ?_)).trans (some.trans le)
  rw [asCircuit_observables, one] at hl; rw [asCircuit_detectors] at hs
  obtain ⟨c, answer, is⟩ := takes decoder keeps s hs
  rw [answer, Asked.one_at each one l hl _ (small s hs c is)]
  by_cases h : c = l
  · rw [if_neg (by simp [h])]; exact LerProof.ind_nonneg _
  · rw [LerProof.ind_true ⟨c, is, h⟩]; split <;> norm_num
end
end

/-- **Born's rule**: from the lines to the assertion about the final state, for every decoder that answers by smallest sets -/
theorem Experiment.holds_color_lines (e : Experiment n) (f : Found) (S : Drawn) {M : Shares} {Ms : ℕ → Shares} {t : ℝ}
    (same : f.same e = true) (known : f.known e = true) (shared : f.shared e S.names S.L S.m S.α S.β S.shares = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (errors : S.rule.partly S.rule.errors S.den f.asked.bits.length S.shares M = true)
    (pairs : ∀ a < 3, S.rule.partly (S.rule.pairs a) S.den f.asked.bits.length (S.shares.through ((S.rule.rule f.asked.bits.length).without a)) (Ms a) = true)
    (h0 : 0 ≤ t) (h1 : t ≤ S.α / S.β) (unit : S.den * t = S.L) (value : ∀ V, e.InRange V → S.names.Right (e.noise.values V) t)
    (own : ∀ V, e.InRange V → ColorFact.own.Holds e f S V) (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, (ColorFact.bound b.1 b.2).Holds e f S V)
    (right : e.Right := by exact Experiment.right_none rfl) : e.HoldsForSmallest S.rule := by
  simp only [Found.same, Bool.and_eq_true, decide_eq_true_eq] at same
  refine ⟨right, f.given, f.asked, f.operators, same.1, same.2, fun V fits_V inside x hx => ?_⟩
  obtain ⟨start, F, starts, table, shares, told⟩ := e.told f known shared fits h0 h1 unit value fits_V inside x
  have first := Colored.partly_right errors shares (value V inside) h0 h1 unit
  refine ⟨start, starts, F, table, ⟨⟨first.1, first.2.1⟩, fun a ha => ?_, own V inside⟩, fun decoder keeps b hb => ?_⟩
  · have := Colored.partly_right (pairs a ha) (sharesOf_through _ (fun v hv => Nat.lt_of_le_of_lt Nat.and_le_left hv) shares) (value V inside) h0 h1 unit
    exact ⟨this.1, this.2.1⟩
  · refine (told fun d a => f.asked.at a (decoder d)).of_eq ?_
    exact ends V inside b hb decoder keeps

/-! ## The text of the lines -/

namespace ColorFact
variable (e : Experiment n) (f : Found) (S : Drawn)
def text : ColorFact → String
  | flow => Fact.flow.text e f
  | takes => s!"∀ s: \{ s = {e.gets} } D \{ {e.answer.1} ∈ answers(s) }"
  | own => s!"∀ s: \{ s = {e.gets} } {e.decoded} \{ {e.answer.1} ∈ answers(s) }"
  | every q => s!"ℙ[ {e.answer.1} ≠ L(T) for every {e.answer.1} ∈ answers(∂T) ] ≥ {q.short}"
  | some q => s!"ℙ[ {e.answer.1} ≠ L(T) for a value {e.answer.1} ∈ answers(∂T) ] ≤ {q.short}"
  | bound s q => s!"ℙ[E] {Fact.sign s} {q.short}"
end ColorFact

/-- The lines above the derivation: what `E`, `T`, `∂T`, `L(T)` and `answers(s)` are. -/
def Drawn.text (e : Experiment n) : List String :=
  [s!"E ≔ {(e.event.text e.after).text}", "T ≔ the errors that happen", s!"∂T ≔ the bits of {e.gets} that T flips"] ++
  e.event.rows e.after (e.event.count = 1) 0 ++
  [s!"answers(s) ≔ the values {e.answer.1} = L(V[a]) for {e.gets} = s: one for each choice among equally small sets"]

end LogicalQ
