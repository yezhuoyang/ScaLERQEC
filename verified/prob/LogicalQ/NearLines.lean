import LogicalQ.StepsNear
/-!
# The derivation for every decoder that is close to a lightest set

The lines of `StepsNear.lean` as a derivation that people read.  `C` is a set of edges, `∂C` and `L(C)` are what its edges flip together, and `near(s)` are the sets with `∂C = s` that are at
most `δ` heavier than any other one:

    ∀ s: { s = d } D { c = L(C) for a C ∈ near(s) }
    ℙ[ L(C) ≠ L(T) for every C ∈ near(∂T) ] ≥ low         ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) ] ≤ high
    ──────────────────────────────────────────────────────────────────────────────
    ℙ[E] ≥ low                                            ℙ[E] ≤ high
-/
namespace LogicalQ
open DecoderProof (Graph)
open LerProof (ind)
open Noise
variable {n : ℕ}

/-- What the kernel has to know: the edges, how much heavier a set may be, and the errors at each place with their shares.  A share is a multiple of `t/L`. -/
structure Priced where
  weighs : Weighs
  δ : Rate
  names : Terms
  L : ℕ
  m : ℕ
  α : ℕ
  β : ℕ
  den : ℕ
  shares : Shares

/-- What a line of the derivation says. -/
inductive NearFact
  /-- With the errors `T`, the decoder gets `∂T`, and the operators have the values that `L(T)` says. -/
  | flow
  /-- `∀ s: { s = d } D { c = L(C) for a C ∈ near(s) }`: these are the decoders `D`. -/
  | takes
  /-- The decoder that the assertion names is one of them. -/
  | own
  /-- `ℙ[ L(C) ≠ L(T) for every C ∈ near(∂T) ] ≥ q` -/
  | every (q : Rate)
  /-- `ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) ] ≤ q` -/
  | some (q : Rate)
  /-- `for every decoder: ℙ[E] ≥ q` -/
  | any (q : Rate)
  /-- `ℙ[E] ⋈ q` -/
  | bound (s : Sign) (q : Rate)

section
variable (e : Experiment n) (f : Found) (S : Priced)

/-- The errors of the circuit, `T`, as the shares say. -/
def Priced.Table (T : List Fault) : Prop := sharesOf T (f.asked.bits.length + f.asked.parts.length) S.names S.L S.m S.α S.β = some S.shares
/-- `C ∈ near(s)` -/
def Priced.Near (V : Values) (T : List Fault) (s : ℕ) (C : DecoderProof.Choice) : Prop := S.weighs.Close (e.noise.values V) T (S.δ.at (e.noise.values V)) s C
abbrev Priced.circuit : LerProof.Circuit := asCircuit S.den f.asked.bits.length f.asked.parts.length S.shares
/-- The decoders `D` -/
def Priced.Takes (V : Values) (T : List Fault) (decoder : ℕ → Option ℕ) : Prop :=
  ∀ s < 2 ^ f.asked.bits.length, ∃ C, S.Near e V T s C ∧ decoder s = Option.some (S.weighs.graph.observables C)

/-- **The weights as whole numbers**: `l` are the numbers `k·ln((1 − P)/P)`, rounded, and `t` is the value of the parameter. -/
structure Priced.Rounded (V : Values) (k : ℕ) (l : List ℕ) (t : ℝ) : Prop where
  fitted : ∃ M, S.weighs.fits S.den f.asked.bits.length S.shares M = true ∧ Weighs.sharp S.den M k l = true
  length : S.weighs.graph.length = l.length
  pos : 0 < k
  dets : ∀ g ∈ S.weighs.graph, g.dets < 2 ^ f.asked.bits.length
  value : S.names.Right (e.noise.values V) t
  low : 0 ≤ t
  high : t ≤ S.α / S.β
  unit : S.den * t = S.L

def NearFact.Holds (V : Values) : NearFact → Prop
  | flow => Fact.flow.Holds e f V
  | takes => ∀ T, S.Table f T → ∀ decoder, e.About V T f.asked.bits.length decoder → S.Takes e f V T decoder
  | own => ∀ T, S.Table f T → S.Takes e f V T e.decoder.decoder
  | every q => ∀ T, S.Table f T → q.at V ≤ ((S.circuit f).expect fun s l => ind (∀ C, S.Near e V T s C → S.weighs.graph.observables C ≠ l) : ℚ)
  | some q => ∀ T, S.Table f T → ((S.circuit f).expect fun s l => ind (∃ C, S.Near e V T s C ∧ S.weighs.graph.observables C ≠ l) : ℚ) ≤ q.at V
  | any q => ∀ decoder, q.at V ≤ (f.asked.rate (S.circuit f) decoder : ℚ)
  | bound s q => ∀ T, S.Table f T → ∀ decoder, e.About V T f.asked.bits.length decoder → s.Holds (f.asked.rate (S.circuit f) decoder : ℚ) (q.at V)
end

/-! ## The rules -/
section
variable {e : Experiment n} {f : Found} {S : Priced} {V : Values}

/-- **What `D` is**: the text says it. -/
theorem H_class (weighs : e.whose = .sets S.weighs) (near : S.weighs.takes = .near S.δ) : NearFact.takes.Holds e f S V := fun T _ decoder h s hs => by
  rw [Experiment.About, weighs] at h
  simp only [Weighs.About, near] at h
  obtain ⟨C, same, answer, least⟩ := h s hs
  exact ⟨C, ⟨same, least⟩, answer⟩

/-- **H-decoder**: a decoder that finds a lightest set for its weights, `Best s C 0`, if these sets are close to a lightest one for the weights `l`. -/
theorem H_decoder_near {κ k : ℕ} {l : List ℕ} {t : ℝ} (lightest : e.Lightest f.graph f.asked.bits.length) (graph : S.weighs.graph = f.graph)
    (close : ∀ s x, f.graph.Best s x 0 → (refined S.weighs.graph l).Best s x κ)
    (whole : S.Rounded e f V k l t) (light : ∀ a ∈ l, κ < a) (room : κ + f.asked.bits.length ≤ k * S.δ.at (e.noise.values V)) : NearFact.own.Holds e f S V := fun T is => by
  obtain ⟨M, fitted, sharp⟩ := whole.fitted
  obtain ⟨-, round⟩ := Weighs.fitted fitted is whole.value whole.low whole.high whole.unit
  refine fun s hs => ?_
  obtain ⟨C, same, answer, least⟩ := Weighs.Near.of (d := e.decoder.decoder) whole.length whole.dets light (round sharp) whole.pos room (fun s hs => by
    obtain ⟨C, best, answer⟩ := lightest s hs
    exact ⟨C, close s C best, by rw [answer, graph]⟩) s hs
  exact ⟨C, ⟨same, least⟩, answer⟩

/-- What the kernel adds up is about the weights `l`, whole numbers. -/
theorem Priced.best {κ k : ℕ} {l : List ℕ} {t : ℝ} {T : List Fault} (is : S.Table f T)
    (whole : S.Rounded e f V k l t) (light : ∀ a ∈ l, κ < a) (room : k * S.δ.at (e.noise.values V) + f.asked.bits.length ≤ κ) {s : ℕ} {C : DecoderProof.Choice} (near : S.Near e V T s C) :
    (refined S.weighs.graph l).Best s C κ := by
  obtain ⟨M, fitted, sharp⟩ := whole.fitted
  exact near.whole whole.length whole.dets light ((Weighs.fitted fitted is whole.value whole.low whole.high whole.unit).2 sharp) whole.pos room

/-- **By the kernel**: the sum over all values `s` of `d`, of the errors `T` with `∂T = s` for which every set in `near(s)` gives another value. -/
theorem H_sum_every {κ k : ℕ} {l : List ℕ} {t : ℝ} {low : ℚ} {q : Rate}
    (sum : low ≤ (S.circuit f).expect fun s o => ind (∀ x, (refined S.weighs.graph l).Best s x κ → (refined S.weighs.graph l).observables x ≠ o)) (proper : (S.circuit f).Proper)
    (whole : S.Rounded e f V k l t) (light : ∀ a ∈ l, κ < a) (room : k * S.δ.at (e.noise.values V) + f.asked.bits.length ≤ κ) (le : q.at V ≤ low) :
    (NearFact.every q).Holds e f S V := fun T is => by
  refine le.trans (Rat.cast_le.2 (sum.trans (expect_mono proper fun s _ o _ => LerProof.ind_mono fun h C near => ?_)))
  rw [← refined_observables whole.length]
  exact h C (S.best is whole light room near)

/-- The same for one set in `near(s)` that gives another value. -/
theorem H_sum_some {κ k : ℕ} {l : List ℕ} {t : ℝ} {high : ℚ} {q : Rate}
    (sum : ((S.circuit f).expect fun s o => ind (¬ ∀ x, (refined S.weighs.graph l).Best s x κ → (refined S.weighs.graph l).observables x = o)) ≤ high) (proper : (S.circuit f).Proper)
    (whole : S.Rounded e f V k l t) (light : ∀ a ∈ l, κ < a) (room : k * S.δ.at (e.noise.values V) + f.asked.bits.length ≤ κ) (le : high ≤ q.at V) :
    (NearFact.some q).Holds e f S V := fun T is => by
  refine (Rat.cast_le.2 ((expect_mono proper fun s _ o _ => LerProof.ind_mono fun ⟨C, near, other⟩ all => ?_).trans sum)).trans le
  rw [← refined_observables whole.length] at other
  exact other (all C (S.best is whole light room near))

/-- **By the kernel**: how often every decoder that reads `d` gives another value than `L(T)` at least. -/
theorem H_sum_any {low : ℚ} {q : Rate} (each : f.asked.each = true) (some : 0 < f.asked.parts.length) (proper : (S.circuit f).Proper)
    (sum : ∀ D : ℕ → Option ℕ, low ≤ (S.circuit f).expect fun s l => ind (D s ≠ .some l)) (le : q.at V ≤ low) : (NearFact.any q).Holds e f S V := fun decoder =>
  le.trans (Rat.cast_le.2 (every_of each some proper (asCircuit_observables ..) sum decoder))

section
variable (each : f.asked.each = true) (one : f.asked.parts.length = 1) (proper : (S.circuit f).Proper) (small : (S.weighs.graph.all fun g => decide (g.obs < 2)) = true) {q r : Rate}
include each one proper small

/-- **H-weaken**: if every set in `near(∂T)` gives another value, then `E` happens. -/
theorem H_weaken_every (le : r.at V ≤ q.at V) (takes : NearFact.takes.Holds e f S V) (every : (NearFact.every q).Holds e f S V) : (NearFact.bound .ge r).Holds e f S V :=
    fun T is decoder about => by
  refine (le.trans (every T is)).trans (Rat.cast_le.2 (expect_mono proper fun s hs l hl => ?_))
  rw [asCircuit_observables, one] at hl; rw [asCircuit_detectors] at hs
  obtain ⟨C, near, answer⟩ := takes T is decoder about s hs
  rw [answer, Asked.one_at each one l hl _ (observables_small small C)]
  by_cases h : ∀ C, S.Near e V T s C → S.weighs.graph.observables C ≠ l
  · rw [LerProof.ind_true h, if_pos (decide_eq_true (h C near))]
  · rw [LerProof.ind_false h]; split <;> norm_num
/-- **H-weaken**: if `E` happens, then a set in `near(∂T)` gives another value. -/
theorem H_weaken_some (le : q.at V ≤ r.at V) (takes : NearFact.takes.Holds e f S V) (some : (NearFact.some q).Holds e f S V) : (NearFact.bound .le r).Holds e f S V :=
    fun T is decoder about => by
  refine (Rat.cast_le.2 (expect_mono proper fun s hs l hl => ?_)).trans ((some T is).trans le)
  rw [asCircuit_observables, one] at hl; rw [asCircuit_detectors] at hs
  obtain ⟨C, near, answer⟩ := takes T is decoder about s hs
  rw [answer, Asked.one_at each one l hl _ (observables_small small C)]
  by_cases h : S.weighs.graph.observables C = l
  · rw [if_neg (by simp [h])]; exact LerProof.ind_nonneg _
  · rw [LerProof.ind_true ⟨C, near, h⟩]; split <;> norm_num
end

/-- What holds for every decoder holds for these. -/
theorem H_weaken_any {q r : Rate} (le : r.at V ≤ q.at V) (any : (NearFact.any q).Holds e f S V) : (NearFact.bound .ge r).Holds e f S V := fun _ _ decoder _ => le.trans (any decoder)
end

/-- **Born's rule**: from the lines to the assertion about the final state -/
theorem Experiment.holds_lines (e : Experiment n) (f : Found) (S : Priced) {t : ℝ} (weighs : e.whose = .sets S.weighs) (near : S.weighs.takes = .near S.δ)
    (same : f.same e = true) (known : f.known e = true) (shared : f.shared e S.names S.L S.m S.α S.β S.shares = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) {M : Shares} (fitted : S.weighs.fits S.den f.asked.bits.length S.shares M = true)
    (h0 : 0 ≤ t) (h1 : t ≤ S.α / S.β) (unit : S.den * t = S.L) (value : ∀ V, e.InRange V → S.names.Right (e.noise.values V) t)
    (own : ∀ V, e.InRange V → NearFact.own.Holds e f S V) (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, (NearFact.bound b.1 b.2).Holds e f S V)
    (right : e.Right := by exact Experiment.right_none rfl) : e.Holds := by
  refine e.holds_shared f same known shared fits h0 h1 unit value (right := right) (fun V inside T is decoder about b hb => ends V inside b hb T is decoder about)
    (weighs := fun w hw V inside T is => ?_) (lower := fun h => by rw [weighs] at h; cases h) (some := fun l h => by rw [weighs] at h; cases h) (all := fun w k l h => by rw [weighs] at h; cases h)
  obtain rfl : S.weighs = w := Whose.sets.inj (weighs.symm.trans hw)
  rw [Weighs.Right, near]
  refine ⟨(Weighs.fitted fitted is (value V inside) h0 h1 unit).1, fun s hs => ?_⟩
  obtain ⟨C, close, answer⟩ := own V inside T is s hs
  exact ⟨C, close.1, answer, close.2⟩

/-! ## The text of the lines -/

namespace NearFact
variable (e : Experiment n) (f : Found) (S : Priced)
def text : NearFact → String
  | flow => Fact.flow.text e f
  | takes => s!"∀ s: \{ s = {e.gets} } D \{ {e.answer.1} = L(C) for a C ∈ near(s) }"
  | own => s!"∀ s: \{ s = {e.gets} } {e.decoded} \{ {e.answer.1} = L(C) for a C ∈ near(s) }"
  | every q => s!"ℙ[ L(C) ≠ L(T) for every C ∈ near(∂T) ] ≥ {q.short}"
  | some q => s!"ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) ] ≤ {q.short}"
  | any q => s!"for every decoder that reads {e.gets}: ℙ[E] ≥ {q.short}"
  | bound s q => s!"ℙ[E] {Fact.sign s} {q.short}"
end NearFact

/-- The lines above the derivation: what `E`, `T`, `∂T`, `L(T)`, `C` and `near(s)` are. -/
def Priced.text (e : Experiment n) (S : Priced) : List String :=
  [s!"E ≔ {(e.event.text e.after).text}", "T ≔ the errors that happen", s!"∂T ≔ the bits of {e.gets} that T flips"] ++
  e.event.rows e.after (e.event.count = 1) 0 ++
  ["C ≔ a set of edges; ∂C and L(C) are what its edges flip together",
    s!"near(s) ≔ the sets C with ∂C = s that are at most {S.δ.text} heavier than any other such set"]

end LogicalQ
