import LerProof.Product
import LerProof.Program
/-!
# Shares of twins

Two errors are *twins* if they look the same to a decoder and no answer fits both.  A lower end for every decoder
comes from shares: each error gives parts of its probability to pairs of twins, and never more than it has.  Every decoder
fails for one error of each pair, so it fails with at least the probability that all pairs have together (the rule H-twins).

`Gives E Twin q` says that there are such shares with the total `q`.  A share is a sum over pairs (`sum`): it adds up, it
looks only at twins, and for a quantity `f` that is not negative the pairs get at most the mean of `f`.  The sums are given
by their terms wherever they are made (`Product.gives_swaps`).  `Gives.mix` moves them from one law to another one: the
errors of the second law are moved by something that a decoder may know.
-/
namespace LerProof
open DecoderProof

/-- The errors give shares to pairs of twins, together at least `q`. -/
def Gives {α : Type} (E : (α → Rat) → Rat) (Twin : α → α → Prop) (q : Rat) : Prop :=
  ∃ sum : (α → α → Rat) → Rat,
    (∀ Φ Ψ : α → α → Rat, sum (fun x y => Φ x y + Ψ x y) = sum Φ + sum Ψ) ∧
    (∀ Φ Ψ : α → α → Rat, (∀ x y, Twin x y → Φ x y ≤ Ψ x y) → sum Φ ≤ sum Ψ) ∧
    (∀ f : α → Rat, (∀ x, 0 ≤ f x) → sum (fun x y => f x + f y) ≤ E f) ∧ q ≤ sum fun _ _ => 1

namespace Gives
variable {α β : Type} {E : (α → Rat) → Rat} {Twin : α → α → Prop} {q : Rat}

/-- Shares with a total are shares with any smaller total. -/
theorem less (h : Gives E Twin q) {r : Rat} (le : r ≤ q) : Gives E Twin r :=
  have ⟨sum, add, mono, own, total⟩ := h
  ⟨sum, add, mono, own, Rat.le_trans le total⟩

/-- Nobody has to give anything. -/
theorem nothing (nonneg : ∀ f : α → Rat, (∀ x, 0 ≤ f x) → 0 ≤ E f) : Gives E Twin 0 :=
  ⟨fun _ => 0, fun _ _ => (Rat.add_zero 0).symm, fun _ _ _ => Rat.le_refl, fun f hf => nonneg f hf, Rat.le_refl⟩

/-- **Shares move along with the errors.**  An error of the law `E` is an error `y` of the law `E'` that is moved by `g i`, where `i` is
drawn first, with the probabilities of the list `μ`.  If each `g i` moves twins to twins, the shares for `E'` are shares for `E`. -/
theorem mix {ι : Type} {E' : (β → Rat) → Rat} {Twin' : β → β → Prop} (h : Gives E' Twin' q) (μ : List (Rat × ι)) (g : ι → β → α)
    (nonneg : ∀ a ∈ μ, 0 ≤ a.1) (one : rsum μ (·.1) = 1) (law : ∀ f, E f = rsum μ fun a => a.1 * E' fun y => f (g a.2 y))
    (twins : ∀ i y z, Twin' y z → Twin (g i y) (g i z)) : Gives E Twin q := by
  obtain ⟨sum, add, mono, own, total⟩ := h
  refine ⟨fun Φ => rsum μ fun a => a.1 * sum fun y z => Φ (g a.2 y) (g a.2 z), fun Φ Ψ => ?_, fun Φ Ψ le => ?_, fun f hf => ?_, ?_⟩
  · simp only [add, Rat.mul_add, rsum_add]
  · exact rsum_le fun a ha => Rat.mul_le_mul_of_nonneg_left (mono _ _ fun y z t => le _ _ (twins a.2 y z t)) (nonneg a ha)
  · rw [law]
    exact rsum_le fun a ha => Rat.mul_le_mul_of_nonneg_left (own (fun y => f (g a.2 y)) fun y => hf _) (nonneg a ha)
  · have : (rsum μ fun a => a.1 * sum fun _ _ => 1) = (sum fun _ _ => 1) * rsum μ (·.1) := by
      rw [← rsum_mul]; exact rsum_congr fun a _ => Rat.mul_comm _ _
    show q ≤ rsum μ fun a => a.1 * sum fun _ _ => 1
    rw [this, one, Rat.mul_one]; exact total

/-- The same without a draw: each error is moved by the same `g`. -/
theorem map {E' : (β → Rat) → Rat} {Twin' : β → β → Prop} (h : Gives E' Twin' q) (g : β → α) (law : ∀ f, E f = E' fun y => f (g y))
    (twins : ∀ y z, Twin' y z → Twin (g y) (g z)) : Gives E Twin q :=
  h.mix [((1 : Rat), ())] (fun _ => g) (fun a ha => by rw [List.mem_singleton.1 ha]; exact (by decide : (0 : Rat) ≤ 1))
    (by rw [rsum_cons, rsum_nil]; exact Rat.add_zero _) (fun f => by rw [rsum_cons, rsum_nil, Rat.one_mul, Rat.add_zero, law])
    fun _ => twins

end Gives

/-- The law of what the errors of a circuit do, as pairs: `look` of the syndrome, which is what the decoder sees of it, and the observables
that were flipped. -/
def Circuit.sees (C : Circuit) (look : Nat → Nat) (f : Nat × Nat → Rat) : Rat := C.expect fun s l => f (look s, l)

/-- What a pattern of marks flips, as a pair. -/
def shown (dets obs : List Nat) (y : Choice) : Nat × Nat := (pick dets y, pick obs y)

/-- What an error did, as a pair: the detectors that the decoder sees, and the observables that were flipped.  Two such pairs are twins
if the detectors are the same and the observables are not. -/
def Twinned (t t' : Nat × Nat) : Prop := t.1 = t'.1 ∧ t.2 ≠ t'.2

theorem Twinned.symm {t t' : Nat × Nat} (h : Twinned t t') : Twinned t' t := ⟨h.1.symm, Ne.symm h.2⟩

/-- Twins stay twins if something is added to both. -/
theorem Twinned.xor {t t' : Nat × Nat} (h : Twinned t t') (s l : Nat) : Twinned (s ^^^ t.1, l ^^^ t.2) (s ^^^ t'.1, l ^^^ t'.2) := by
  refine ⟨by show s ^^^ t.1 = s ^^^ t'.1; rw [h.1], fun e => h.2 ?_⟩
  have := congrArg (l ^^^ ·) (show l ^^^ t.2 = l ^^^ t'.2 from e)
  simpa only [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor] using this

/-- The detectors of a larger mask are enough. -/
theorem within_mask {mask by_ : Nat} (h : mask &&& by_ = by_) (s : Nat) : s &&& mask &&& by_ = s &&& by_ := by
  rw [Nat.and_assoc, h]

end LerProof
