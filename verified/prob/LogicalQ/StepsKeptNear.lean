import LogicalQ.NearLines
import LogicalQ.StepsKept
import LerProof.SyndromesKept
/-!
# The shots that are kept, with a decoder for the rest

Some experiments throw a shot away if one of the first bits of `d` is 1, and decode the others.  Then there are two numbers: how often a shot is kept, and the rate of the event in the
shots that are kept.  With `d₀` for the first bits of `d`, and `near(s)` for the sets of edges with `∂C = s` that are close to a lightest one:

    ∀ s with s₀ = 0: { s = d } D { c = L(C) for a C ∈ near(s) }          few ≤ ℙ[ d₀ = 0 ] ≤ many        0 < few
    low · many ≤ ℙ[ d₀ = 0, and L(C) ≠ L(T) for every C ∈ near(∂T) ]        ℙ[ d₀ = 0, and L(C) ≠ L(T) for a C ∈ near(∂T) ] ≤ high · few
    ──────────────────────────────────────────────────────────────────────────────
    few ≤ ℙ[ d₀ = 0 ] ≤ many,  low ≤ ℙ[ E | d₀ = 0 ] ≤ high

What `D` answers in the other shots does not matter.  `near(s)` does not know about the choice of shots: the sets are light among all sets with `∂C = s`, with the weights of the noise
without a condition.
-/
namespace LogicalQ
open LerProof (ind)
open Noise
variable {n : ℕ}

/-- What a line of the derivation says. -/
inductive KeptNearFact
  /-- a line that says nothing about which shots count -/
  | near (φ : NearFact)
  /-- `∀ s with s[0..first−1] = 0: { s = d } D { c = L(C) for a C ∈ near(s) }` -/
  | takes
  /-- `ℙ[ ∂T[0..first−1] = 0 ] ⋈ q` -/
  | often (s : Sign) (q : Rate)
  /-- `ℙ[ L(C) ≠ L(T) for every C ∈ near(∂T) | ∂T[0..first−1] = 0 ] ≥ q` -/
  | every (q : Rate)
  /-- `ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) | ∂T[0..first−1] = 0 ] ≤ q` -/
  | some (q : Rate)
  /-- `ℙ[ E | ∂T[0..first−1] = 0 ] ⋈ q` -/
  | bound (s : Sign) (q : Rate)

section
variable (C : LerProof.Circuit) (first : ℕ)
/-- `ℙ[ ∂T[0..first−1] = 0 ]`, and the probability that `φ` holds, too -/
noncomputable def keptOften : ℚ := C.expect fun s _ => ind (s % 2 ^ first = 0)
noncomputable def keptAnd (φ : ℕ → ℕ → Prop) : ℚ := C.expect fun s l => ind (s % 2 ^ first = 0 ∧ φ s l)
end

section
variable (e : Experiment n) (f : Found) (S : Priced) (first : ℕ)
/-- Every, or some, set in `near(s)` gives another value than `l`. -/
def Priced.Every (V : Values) (T : List Fault) (s l : ℕ) : Prop := ∀ C, S.Near e V T s C → S.weighs.graph.observables C ≠ l
def Priced.Some (V : Values) (T : List Fault) (s l : ℕ) : Prop := ∃ C, S.Near e V T s C ∧ S.weighs.graph.observables C ≠ l

def KeptNearFact.Holds (V : Values) : KeptNearFact → Prop
  | near φ => φ.Holds e f S V
  | takes => ∀ T, S.Table f T → ∀ decoder, e.About V T f.asked.bits.length decoder → ∀ s < 2 ^ f.asked.bits.length, s % 2 ^ first = 0 →
      ∃ C, S.Near e V T s C ∧ decoder s = Option.some (S.weighs.graph.observables C)
  | often s q => s.Holds (keptOften (S.circuit f) first) (q.at V)
  | every q => ∀ T, S.Table f T → 0 < keptOften (S.circuit f) first ∧ q.at V ≤ (keptAnd (S.circuit f) first (S.Every e V T) / keptOften (S.circuit f) first : ℚ)
  | some q => ∀ T, S.Table f T → 0 < keptOften (S.circuit f) first ∧ (keptAnd (S.circuit f) first (S.Some e V T) / keptOften (S.circuit f) first : ℚ) ≤ q.at V
  | bound s q => ∀ T, S.Table f T → ∀ decoder, e.About V T f.asked.bits.length decoder → 0 < keptOften (S.circuit f) first ∧
      s.Holds (keptAnd (S.circuit f) first (fun s l => f.asked.at l (decoder s) = true) / keptOften (S.circuit f) first : ℚ) (q.at V)
end

/-! ## The rules -/
section
variable {e : Experiment n} {f : Found} {S : Priced} {first : ℕ} {V : Values} {κ k : ℕ} {l : List ℕ} {t : ℝ} {few many low high : ℚ} {q r : Rate}

/-- **An error that flips nothing of `d`**, such as one on a state that goes in, is an edge that no lightest set has.  So a program that does not know this edge has a lightest set, too. -/
theorem Experiment.Lightest.unseen {G : DecoderProof.Graph} {D : ℕ} {g : DecoderProof.Edge} (none : g.dets = 0) (h : e.Lightest G D) : e.Lightest (g :: G) D := fun s hs => by
  obtain ⟨C, ⟨same, least⟩, answer⟩ := h s hs
  have flips (y : DecoderProof.Choice) : DecoderProof.Graph.syndrome (g :: G) y = G.syndrome fun i => y (i + 1) := by
    rw [DecoderProof.Graph.syndrome, none, ite_self, Nat.zero_xor]
  refine ⟨fun | 0 => false | i + 1 => C i, ⟨(flips _).trans same, fun y hy => ?_⟩, answer.trans ?_⟩
  · have := least _ ((flips y).symm.trans hy)
    change 0 + G.weight C ≤ (if y 0 then g.w else 0) + G.weight (fun i => y (i + 1)) + 0
    omega
  · change _ = some (0 ^^^ G.observables C)
    rw [Nat.zero_xor]

/-- **What `D` is**: the text says it, for each `d` that counts. -/
theorem H_kept_class {often : List (Sign × Rate)} (weighs : e.whose = .keptSets S.weighs first often) (near : S.weighs.takes = .near S.δ) :
    KeptNearFact.takes.Holds e f S first V := fun T _ decoder h s hs zero => by
  rw [Experiment.About, weighs] at h
  obtain ⟨one, h, like⟩ := h
  simp only [Weighs.About, near] at h
  obtain ⟨C, same, answer, least⟩ := h s hs
  exact ⟨C, ⟨same, least⟩, (like s zero).trans answer⟩

/-- **By the kernel**: the sum over all errors that flip none of the first bits of `d` -/
theorem H_kept_often {G : DecoderProof.Graph} (sum : LerProof.Syndromes.Kept (S.circuit f) first G κ few many low high) {s : Sign}
    (le : s = .ge ∧ q.at V ≤ few ∨ s = .le ∧ many ≤ q.at V) : (KeptNearFact.often s q).Holds e f S first V := by
  rcases le with ⟨rfl, h⟩ | ⟨rfl, h⟩
  · exact h.trans (Rat.cast_le.2 sum.few)
  · exact (Rat.cast_le.2 sum.many).trans h

/-- **By the kernel**: those of them for which every set in `near(∂T)` gives another value, divided by all of them -/
theorem H_kept_every (sum : LerProof.Syndromes.Kept (S.circuit f) first (refined S.weighs.graph l) κ few many low high) (some : 0 < few) (pos : 0 ≤ low)
    (whole : S.Rounded e f V k l t) (light : ∀ a ∈ l, κ < a) (room : k * S.δ.at (e.noise.values V) + f.asked.bits.length ≤ κ) (le : q.at V ≤ (low / many : ℚ)) :
    (KeptNearFact.every q).Holds e f S first V := fun T is => by
  have here : 0 < keptOften (S.circuit f) first := some.trans_le sum.few
  refine ⟨here, le.trans (Rat.cast_le.2 (div_le_div₀ (pos.trans ?_) ?_ here sum.many))⟩ <;>
  · refine sum.lower.trans (expect_mono sum.proper fun s _ o _ => LerProof.ind_mono fun ⟨zero, h⟩ => ⟨zero, fun C near => ?_⟩)
    rw [← refined_observables whole.length]
    exact h C (S.best is whole light room near)

/-- The same for one set in `near(∂T)` that gives another value. -/
theorem H_kept_some (sum : LerProof.Syndromes.Kept (S.circuit f) first (refined S.weighs.graph l) κ few many low high) (some : 0 < few) (pos : 0 ≤ high)
    (whole : S.Rounded e f V k l t) (light : ∀ a ∈ l, κ < a) (room : k * S.δ.at (e.noise.values V) + f.asked.bits.length ≤ κ) (le : (high / few : ℚ) ≤ q.at V) :
    (KeptNearFact.some q).Holds e f S first V := fun T is => by
  refine ⟨some.trans_le sum.few, (Rat.cast_le.2 (div_le_div₀ pos ?_ some sum.few)).trans le⟩
  refine (expect_mono sum.proper fun s _ o _ => LerProof.ind_mono fun ⟨zero, C, near, other⟩ => ⟨zero, fun all => ?_⟩).trans sum.upper
  rw [← refined_observables whole.length] at other
  exact other (all C (S.best is whole light room near))

section
variable (each : f.asked.each = true) (one : f.asked.parts.length = 1) (proper : (S.circuit f).Proper) (small : (S.weighs.graph.all fun g => decide (g.obs < 2)) = true)
include each one proper small

/-- **H-weaken**: if every set in `near(∂T)` gives another value, then `E` happens. -/
theorem H_kept_weaken_every (le : r.at V ≤ q.at V) (takes : KeptNearFact.takes.Holds e f S first V) (every : (KeptNearFact.every q).Holds e f S first V) :
    (KeptNearFact.bound .ge r).Holds e f S first V := fun T is decoder about => by
  obtain ⟨here, every⟩ := every T is
  refine ⟨here, (le.trans every).trans (Rat.cast_le.2 (div_le_div_of_nonneg_right (expect_mono proper fun s hs l hl => LerProof.ind_mono fun ⟨zero, h⟩ => ⟨zero, ?_⟩) here.le))⟩
  rw [asCircuit_observables, one] at hl; rw [asCircuit_detectors] at hs
  obtain ⟨C, near, answer⟩ := takes T is decoder about s hs zero
  rw [answer, Asked.one_at each one l hl _ (observables_small small C)]
  exact decide_eq_true (h C near)
/-- **H-weaken**: if `E` happens, then a set in `near(∂T)` gives another value. -/
theorem H_kept_weaken_some (le : q.at V ≤ r.at V) (takes : KeptNearFact.takes.Holds e f S first V) (some : (KeptNearFact.some q).Holds e f S first V) :
    (KeptNearFact.bound .le r).Holds e f S first V := fun T is decoder about => by
  obtain ⟨here, some⟩ := some T is
  refine ⟨here, (Rat.cast_le.2 (div_le_div_of_nonneg_right (expect_mono proper fun s hs l hl => LerProof.ind_mono fun ⟨zero, h⟩ => ⟨zero, ?_⟩) here.le)).trans (some.trans le)⟩
  rw [asCircuit_observables, one] at hl; rw [asCircuit_detectors] at hs
  obtain ⟨C, near, answer⟩ := takes T is decoder about s hs zero
  rw [answer, Asked.one_at each one l hl _ (observables_small small C)] at h
  exact ⟨C, near, of_decide_eq_true h⟩
end
end

/-- **Born's rule**: from the lines to the assertion about the final state -/
theorem Experiment.holds_kept_lines (e : Experiment n) (f : Found) (S : Priced) (first : ℕ) {t : ℝ} {often : List (Sign × Rate)} (weighs : e.whose = .keptSets S.weighs first often)
    (near : S.weighs.takes = .near S.δ) (bits : 0 < first ∧ first ≤ f.asked.bits.length) (told : often ≠ [])
    (same : f.same e = true) (known : f.known e = true) (shared : f.shared e S.names S.L S.m S.α S.β S.shares = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) {M : Shares} (fitted : S.weighs.fits S.den f.asked.bits.length S.shares M = true)
    (h0 : 0 ≤ t) (h1 : t ≤ S.α / S.β) (unit : S.den * t = S.L) (value : ∀ V, e.InRange V → S.names.Right (e.noise.values V) t)
    (own : ∀ V, e.InRange V → NearFact.own.Holds e f S V) (much : ∀ V, e.InRange V → ∀ b ∈ often, (KeptNearFact.often b.1 b.2).Holds e f S first V)
    (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, (KeptNearFact.bound b.1 b.2).Holds e f S first V)
    (right : e.Right := by exact Experiment.right_none rfl) : e.Holds := by
  simp only [Found.same, Bool.and_eq_true, decide_eq_true_eq] at same
  refine ⟨right, f.given, f.asked, f.operators, same.1, same.2, fun V fits_V inside x hx => ?_⟩
  obtain ⟨start, T, is, table, shares, prob⟩ := e.told f known shared fits h0 h1 unit value fits_V inside x
  have zero := prob fun d _ => decide (d % 2 ^ first = 0)
  rw [show f.asked.tells (fun d _ => decide (d % 2 ^ first = 0)) = fun r _ => f.asked.word r % 2 ^ first = 0 by funext r v; simp [Asked.tells],
    show ((asCircuit S.den f.asked.bits.length f.asked.parts.length S.shares).expect fun d a => if decide (d % 2 ^ first = 0) = true then 1 else 0) = keptOften (S.circuit f) first from
      expect_congr fun s l _ => by
        by_cases h : s % 2 ^ first = 0
        · rw [LerProof.ind_true h, if_pos (decide_eq_true h)]
        · rw [LerProof.ind_false h, if_neg (by simp [h])]] at zero
  have right_own : S.weighs.Right (e.noise.values V) T f.asked.bits.length e.decoder.decoder := by
    rw [Weighs.Right, near]
    refine ⟨(Weighs.fitted fitted shares (value V inside) h0 h1 unit).1, fun s hs => ?_⟩
    obtain ⟨C, close, answer⟩ := own V inside T shares s hs
    exact ⟨C, close.1, answer, close.2⟩
  refine ⟨start, is, ?_⟩
  dsimp only
  rw [weighs]
  refine ⟨bits.1, bits.2, told, fun b hb => zero.of_eq (much V inside b hb), T, table, right_own, fun decoder one about like b hb => ?_⟩
  obtain ⟨here, h⟩ := ends V inside b hb T shares decoder (by rw [Experiment.About, weighs]; exact ⟨one, about, like⟩)
  have two := prob fun d a => f.asked.at a (decoder d) && decide (d % 2 ^ first = 0)
  rw [show f.asked.tells (fun d a => f.asked.at a (decoder d) && decide (d % 2 ^ first = 0)) = fun r v => f.asked.holds decoder r v ∧ f.asked.word r % 2 ^ first = 0 by
      funext r v; simp [Asked.tells, Asked.holds],
    show ((asCircuit S.den f.asked.bits.length f.asked.parts.length S.shares).expect fun d a => if (f.asked.at a (decoder d) && decide (d % 2 ^ first = 0)) = true then 1 else 0)
        = keptAnd (S.circuit f) first fun s l => f.asked.at l (decoder s) = true from
      expect_congr fun s l _ => by
        by_cases h : s % 2 ^ first = 0 ∧ f.asked.at l (decoder s) = true
        · rw [LerProof.ind_true h, if_pos (by simp [h.1, h.2])]
        · rw [LerProof.ind_false h, if_neg (by simpa [and_comm] using h)]] at two
  exact Model.ends_if two zero (by exact_mod_cast here) (by rw [← Rat.cast_div]; exact h)

/-! ## The text of the lines -/

/-- `∂T[0..11] = 0` -/
def firstBits (first : ℕ) : String := if first = 1 then "∂T[0] = 0" else s!"∂T[0..{first - 1}] = 0"
def KeptNearFact.text (e : Experiment n) (f : Found) (first : ℕ) : KeptNearFact → String
  | near φ => φ.text e f
  | takes => s!"∀ s with {(firstBits first).replace "∂T" "s"}: \{ s = d } D \{ c = L(C) for a C ∈ near(s) }"
  | often s q => s!"ℙ[ {firstBits first} ] {Fact.sign s} {q.short}"
  | every q => s!"ℙ[ L(C) ≠ L(T) for every C ∈ near(∂T) | {firstBits first} ] ≥ {q.short}"
  | some q => s!"ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) | {firstBits first} ] ≤ {q.short}"
  | bound s q => s!"ℙ[ E | {firstBits first} ] {Fact.sign s} {q.short}"

end LogicalQ
