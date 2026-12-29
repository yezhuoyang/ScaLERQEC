import LerProof.Channel
import LerProof.Program
import LerProof.Obligations
/-!
# The proof obligations for a circuit

A circuit has too many runs to look at them one by one, and the faults of one noisy operation exclude each other.  A
*coupling* sorts the faults by the marks that they leave.  Each run then goes with a choice of marks: those that were left
an odd number of times.  The marks can be the edges of a matching graph (`SoundExtract`) or all symptoms of the circuit
(`Symptoms`).

With a coupling, the claim about a decoder `D` follows from two triples, by the rule for sequences:

    {no difference}  noisy circuit         {`Safe`: no decoder within the contract errs}    with budget `hi`
    {`Safe`}         out := D (detectors)  {out = observables}                              with budget 0

The second triple is the contract.  `Circuit.Obligations` lists the holes that have to be filled for the first one.  Nothing
put in a hole can weaken the conclusion: `Circuit.Obligations.sound` turns any filled structure into the claim.

| hole | reasoning | content |
| --- | --- | --- |
| `Shows`, `price`, `noise` | about the circuit only | the marks, their prices, and the coupling |
| `Bad` | none | the choices of marks that are given up |
| `safe` | deterministic | if a decoder within the contract errs in a run, the marks of the run are in `Bad` |
| `risk` | probabilistic | the noise leaves marks in `Bad` with probability at most `hi` |
| `floor` | probabilistic | no decoder within the contract does better than `lo` |

`Circuit.Exploration` is the standard way to fill `safe` and `risk` together.  As in `Obligations`, one set `Bad` serves all
decoders within the contract, so it contains the failures of each of them.
-/
namespace LerProof
open DecoderProof

/-! ## Couplings -/

/-- The faults behind mark `i` have the total probability `price i` or less, and if a run ends with the syndrome `s` and the
observables `l`, then the marks `y` that were left an odd number of times satisfy `Shows s l y`.  So an event is at most as
likely as the choices of marks that can show it. -/
structure Circuit.Coupling (C : Circuit) (Shows : Nat → Nat → Choice → Prop) (price : Nat → Rat) : Prop where
  proper : C.Proper
  acts : ∃ cs : List Channel, Exclusive C.den cs ∧ (∀ i, (load i cs : Rat) / C.den ≤ price i) ∧
    ∀ {A : Nat → Nat → Prop} {B : Choice → Prop}, (∀ s l y, Shows s l y → A s l → B y) →
      C.expect (fun s l => ind (A s l)) ≤ flipped C.den (fun y => ind (B y)) cs quiet

namespace Circuit.Coupling
variable {C : Circuit} {Shows : Nat → Nat → Choice → Prop} {price : Nat → Rat} (h : C.Coupling Shows price)
include h

/-- The noisy operations, seen from the marks. -/
noncomputable def channels : List Channel := Classical.choose h.acts

theorem exclusive : Exclusive C.den h.channels := (Classical.choose_spec h.acts).1

theorem priced (i : Nat) : (load i h.channels : Rat) / C.den ≤ price i := (Classical.choose_spec h.acts).2.1 i

theorem price_nonneg (i : Nat) : 0 ≤ price i := Rat.le_trans (ratio_nonneg _ _) (h.priced i)

/-- Probability that the choice of marks has the property `A`. -/
noncomputable def Pr (A : Choice → Prop) : Rat := flipped C.den (fun y => ind (A y)) h.channels quiet

/-- An event is at most as likely as the choices that can show it. -/
theorem event_le {A : Nat → Nat → Prop} {B : Choice → Prop} (hAB : ∀ s l y, Shows s l y → A s l → B y) :
    C.expect (fun s l => ind (A s l)) ≤ h.Pr B := (Classical.choose_spec h.acts).2.2 hAB

theorem mono {A B : Choice → Prop} (hAB : ∀ y, A y → B y) : h.Pr A ≤ h.Pr B :=
  flipped_mono h.exclusive (fun y => ind_mono (hAB y)) quiet

/-- A set of different marks occurs with at most the product of their prices. -/
theorem all_le {F : List Nat} (hF : F.Nodup) : h.Pr (fun y => ∀ i ∈ F, y i = true) ≤ wgt price F :=
  hit_le h.exclusive h.priced hF

/-- **Union bound.**  If each bad choice contains one of the listed sets, the bad choices are at most as likely as the sum
of the products of prices. -/
theorem cover (𝓕 : List (List Nat)) {A : Choice → Prop} (hA : ∀ y, A y → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, y i = true) :
    h.Pr A ≤ rsum 𝓕 (wgt price) := flipped_cover h.exclusive h.priced 𝓕 hA

/-- The union bound for the sets that a search finds. -/
theorem explore {σ : Type} {S : Search σ} {I : σ → Prop} {Φ : σ → Rat} (super : Super S price I Φ) (n : Nat) (start : σ)
    (hs : I start) {A : Choice → Prop} (hA : ∀ y, A y → ∃ F ∈ S.sets n start, F.Nodup ∧ ∀ i ∈ F, y i = true) :
    h.Pr A ≤ Φ start := Rat.le_trans (h.cover _ hA) (super.sets_le h.price_nonneg n start hs)

/-- Two reasons for a failure. -/
theorem either (A B : Choice → Prop) : h.Pr (fun y => A y ∨ B y) ≤ h.Pr A + h.Pr B := by
  have sum := flipped_rsum C.den h.channels [true, false] (fun a y => ind (if a then A y else B y)) quiet
  simp only [rsum_cons, rsum_nil, Rat.add_zero, if_true, Bool.false_eq_true, if_false] at sum
  refine Rat.le_trans (flipped_mono h.exclusive (g := fun y => ind (A y) + ind (B y)) (fun y => ?_) quiet)
    (sum ▸ Rat.le_refl)
  have a0 := ind_nonneg (A y); have b0 := ind_nonneg (B y)
  show ind (A y ∨ B y) ≤ ind (A y) + ind (B y)
  by_cases a : A y
  · rw [ind_true (Or.inl a), ind_true a]; grind
  · by_cases b : B y
    · rw [ind_true (Or.inr b), ind_true b]; grind
    · rw [ind_false fun c => c.elim a b]; grind

/-- Marks may tell less about a run, and cost more. -/
theorem weaken {Shows' : Nat → Nat → Choice → Prop} {price' : Nat → Rat} (hS : ∀ s l y, Shows s l y → Shows' s l y)
    (hp : ∀ i, price i ≤ price' i) : C.Coupling Shows' price' where
  proper := h.proper
  acts :=
    have ⟨cs, hc, hq, le⟩ := h.acts
    ⟨cs, hc, fun i => Rat.le_trans (hq i) (hp i), fun hAB => le fun s l y shows => hAB s l y (hS s l y shows)⟩

/-- **Coupling rule.**  If only bad choices of marks can show a state outside of `B`, the circuit ends in `B`, up to the
probability of the bad choices. -/
theorem triple {B : Nat → Nat → Prop} {Bad : Choice → Prop} (safe : ∀ s l y, Shows s l y → ¬ B s l → Bad y) {ε : Rat}
    (risk : h.Pr Bad ≤ ε) : Risk (fun r => r = ⟨.none, 0⟩) (program C.den C.ops)
      (fun r => B (parities r.frame.m C.detectors) (parities r.frame.m C.observables)) ε := fun r hr => by
  subst hr
  have := C.expect_eq fun s l => ind (¬ B s l)
  exact this ▸ Rat.le_trans (h.event_le safe) risk

/-- **Exploration rule.**  If a search explains every state outside of `B` by a set of marks that were all left, the potential
of its start is the budget for `B`. -/
theorem explored {B : Nat → Nat → Prop} {σ : Type} {S : Search σ} {I : σ → Prop} {Φ : σ → Rat}
    (super : Super S price I Φ) (n : Nat) (start : σ) (hs : I start)
    (cover : ∀ s l y, Shows s l y → ¬ B s l → ∃ F ∈ S.sets n start, F.Nodup ∧ ∀ i ∈ F, y i = true) :
    Risk (fun r => r = ⟨.none, 0⟩) (program C.den C.ops)
      (fun r => B (parities r.frame.m C.detectors) (parities r.frame.m C.observables)) (Φ start) :=
  h.triple (Bad := fun y => ∃ F ∈ S.sets n start, F.Nodup ∧ ∀ i ∈ F, y i = true) cover
    (h.explore super n start hs fun _ found => found)

end Circuit.Coupling

/-! ## The obligations -/

/-- No decoder within the contract errs if the syndrome is `s` and the observables `l` were flipped. -/
def Safe (Spec : (Nat → Nat) → Prop) (s l : Nat) : Prop := ∀ D, Spec D → D s = l

/-- What has to be supplied for the claim that every decoder within the contract `Spec` has a logical error rate between
`lo` and `hi` on the circuit `C`. -/
structure Circuit.Obligations (C : Circuit) (Spec : (Nat → Nat) → Prop) (lo hi : Rat) where
  Shows : Nat → Nat → Choice → Prop
  price : Nat → Rat
  noise : C.Coupling Shows price
  Bad : Choice → Prop
  safe : ∀ D, Spec D → ∀ s l y, Shows s l y → D s ≠ l → Bad y
  risk : noise.Pr Bad ≤ hi
  floor : ∀ D, Spec D → lo ≤ C.ler D

namespace Circuit.Obligations
variable {C : Circuit} {Spec : (Nat → Nat) → Prop} {lo hi : Rat} (o : C.Obligations Spec lo hi)
include o

/-- The triple for the circuit.  It does not mention any decoder in particular. -/
theorem circuit_triple : Risk (fun r => r = ⟨.none, 0⟩) (program C.den C.ops)
    (fun r => Safe Spec (parities r.frame.m C.detectors) (parities r.frame.m C.observables)) hi :=
  o.noise.triple (fun s l y shows fails => by
    obtain ⟨D, h⟩ := Classical.not_forall.1 fails
    obtain ⟨hD, wrong⟩ := Classical.not_imp.1 h
    exact o.safe D hD s l y shows wrong) o.risk

/-- The triple for the program "noisy circuit, then decoder", by the rule for sequences. -/
theorem triple {D : Nat → Nat} (h : Spec D) :
    Risk (fun r => r = ⟨.none, 0⟩) (C.experiment D) (fun r => r.out = parities r.frame.m C.observables) hi :=
  Rat.add_zero hi ▸ Risk.seq o.noise.proper.fair trivial Rat.le_refl o.circuit_triple (Risk.act fun _ safe => safe D h)

/-- **Soundness.**  Filled obligations prove the claim. -/
theorem sound {D : Nat → Nat} (h : Spec D) : lo ≤ C.ler D ∧ C.ler D ≤ hi :=
  ⟨o.floor D h, (C.ler_iff_risk D hi).1 (o.triple h)⟩

end Circuit.Obligations

/-- A search with a potential, for a circuit.  Filling it fills `safe` and `risk`. -/
structure Circuit.Exploration (C : Circuit) (Spec : (Nat → Nat) → Prop) (hi : Rat) where
  Shows : Nat → Nat → Choice → Prop
  price : Nat → Rat
  noise : C.Coupling Shows price
  σ : Type
  search : Search σ
  start : σ
  moves : Nat
  /-- Deterministic: whenever a decoder within the contract errs, the search finds different marks that were all left. -/
  cover : ∀ D, Spec D → ∀ s l y, Shows s l y → D s ≠ l →
    ∃ F ∈ search.sets moves start, F.Nodup ∧ ∀ i ∈ F, y i = true
  /-- Probabilistic: the potential satisfies one local inequality for each search state. -/
  Φ : σ → Rat
  inv : σ → Prop
  holds : inv start
  super : Super search price inv Φ
  closes : Φ start ≤ hi

namespace Circuit.Exploration
variable {C : Circuit} {Spec : (Nat → Nat) → Prop} {hi : Rat}

/-- An exploration fills the obligations. -/
def obligations (x : C.Exploration Spec hi) {lo : Rat} (floor : ∀ D, Spec D → lo ≤ C.ler D) : C.Obligations Spec lo hi where
  Shows := x.Shows
  price := x.price
  noise := x.noise
  Bad := fun y => ∃ F ∈ x.search.sets x.moves x.start, F.Nodup ∧ ∀ i ∈ F, y i = true
  safe := x.cover
  risk := Rat.le_trans (x.noise.explore x.super x.moves x.start x.holds fun _ found => found) x.closes
  floor := floor

/-- An exploration bounds the logical error rate of every decoder within the contract. -/
theorem sound (x : C.Exploration Spec hi) {D : Nat → Nat} (h : Spec D) : C.ler D ≤ hi :=
  ((x.obligations fun D _ => C.ler_nonneg x.noise.proper D).sound h).2

end Circuit.Exploration

end LerProof
