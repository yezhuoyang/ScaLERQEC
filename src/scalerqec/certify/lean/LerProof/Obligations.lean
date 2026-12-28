import LerProof.Model
/-!
# The proof obligations

`Obligations M Spec lo hi` lists everything that has to be supplied, by a generator, a person or an AI agent, for the
claim that every decoder within the contract `Spec` has a logical error rate between `lo` and `hi` on the model `M`.
The statement (`M`, `Spec`, `lo`, `hi`) is fixed before any proof is attempted; the fields are the holes.  Nothing put in
a hole can weaken the conclusion: `Obligations.sound` turns any filled structure into the claim.

| hole | reasoning | content |
| --- | --- | --- |
| `Bad` | none | the error patterns that are given up |
| `safe` | deterministic | within the contract, a failure only happens on a pattern in `Bad` |
| `risk` | probabilistic | the noise produces a pattern in `Bad` with probability at most `hi` |
| `floor` | probabilistic | no decoder within the contract does better than `lo` |

`Exploration` is the standard way to fill `safe` and `risk` together when the bad patterns are too many to list.  That a
concrete decoder program meets `Spec` is one more deterministic obligation, about the program alone: it is proved once
for each decoder, not for each model.

One set `Bad` serves all decoders within the contract.  So it contains every pattern on which at least one of them fails,
and if ties can be broken in several ways, `hi` cannot come closer than the probability of this union.  If a bound has to be
tighter than that, `Spec` should fix the answers for ties, or the decoder itself.
-/
namespace LerProof
open DecoderProof

structure Obligations (M : Dem) (Spec : (Nat → Nat) → Prop) (lo hi : Rat) where
  proper : M.Proper
  Bad : Choice → Prop
  safe : ∀ D, Spec D → ∀ e, M.Fails D e → Bad e
  risk : Pr M.probs Bad ≤ hi
  floor : ∀ D, Spec D → lo ≤ ler M D

namespace Obligations
variable {M : Dem} {Spec : (Nat → Nat) → Prop} {lo hi : Rat}

/-- **Soundness.**  Filled obligations prove the claim. -/
theorem sound (o : Obligations M Spec lo hi) {D : Nat → Nat} (h : Spec D) : lo ≤ ler M D ∧ ler M D ≤ hi := by
  refine ⟨o.floor D h, ?_⟩
  rw [ler_eq]
  exact Rat.le_trans (Pr_mono o.proper.law (o.safe D h)) o.risk

/-- The same claim as an error-budget triple for the program "noise, then decode". -/
theorem triple (o : Obligations M Spec lo hi) {D : Nat → Nat} (h : Spec D) :
    Risk (fun s => s = ⟨0, 0, 0⟩) (experiment M D) (fun s => s.out = s.flips) hi :=
  (ler_iff_risk M D hi).2 (o.sound h).2

/-- **Completeness.**  A true interval for one decoder can always be proved by filling the obligations. -/
def complete (hM : M.Proper) (D : Nat → Nat) (h₁ : lo ≤ ler M D) (h₂ : ler M D ≤ hi) :
    Obligations M (fun D' => D' = D) lo hi where
  proper := hM
  Bad := M.Fails D
  safe := fun _ h _ hf => h ▸ hf
  risk := ler_eq M D ▸ h₂
  floor := fun _ h => h ▸ h₁

/-- Narrower contracts and wider intervals cost nothing. -/
def weaken {Spec' : (Nat → Nat) → Prop} {lo' hi' : Rat} (o : Obligations M Spec lo hi) (hS : ∀ D, Spec' D → Spec D)
    (h₁ : lo' ≤ lo) (h₂ : hi ≤ hi') : Obligations M Spec' lo' hi' where
  proper := o.proper
  Bad := o.Bad
  safe := fun D h => o.safe D (hS D h)
  risk := Rat.le_trans o.risk h₂
  floor := fun D h => Rat.le_trans h₁ (o.floor D (hS D h))

end Obligations

/-- An explanation search with a potential.  Filling it fills `safe` and `risk`. -/
structure Exploration (M : Dem) (Spec : (Nat → Nat) → Prop) (hi : Rat) where
  /-- Search states, and the search. -/
  σ : Type
  search : Search σ
  start : σ
  moves : Nat
  /-- Deterministic: whenever a decoder within the contract fails, the search finds distinct faults that all occurred. -/
  cover : ∀ D, Spec D → ∀ e, M.Fails D e → ∃ F ∈ search.sets moves start, F.Nodup ∧ ∀ i ∈ F, e i = true
  /-- Price of each fault. -/
  price : Nat → Rat
  priced : ∀ i, M.probs.getD i 0 ≤ price i
  /-- Probabilistic: the potential satisfies one local inequality for each search state. -/
  Φ : σ → Rat
  inv : σ → Prop
  holds : inv start
  super : Super search price inv Φ
  closes : Φ start ≤ hi

/-- An exploration bounds the logical error rate of every decoder within the contract. -/
def Exploration.obligations {M : Dem} {Spec : (Nat → Nat) → Prop} {lo hi : Rat} (x : Exploration M Spec hi)
    (hM : M.Proper) (floor : ∀ D, Spec D → lo ≤ ler M D) : Obligations M Spec lo hi where
  proper := hM
  Bad := fun e => ∃ F ∈ x.search.sets x.moves x.start, F.Nodup ∧ ∀ i ∈ F, e i = true
  safe := x.cover
  risk := Rat.le_trans (explore hM.law x.priced x.super x.moves x.start x.holds fun _ h => h) x.closes
  floor := floor

end LerProof
