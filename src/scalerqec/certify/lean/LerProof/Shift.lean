import LerProof.Strip
import LerProof.SoundExtract
/-!
# The observable and some detectors

A decoder that reads a set of detectors knows their parity.  So it can as well answer the question for the observable
together with these detectors: its answers differ from the two values in the same runs.

`Circuit.together` is the circuit that is asked for the observable together with the detectors of a mask.  The two circuits have the
same twins, therefore shares for one are shares for the other (`Circuit.gives_together`).
This is of use for an operation such as a lattice surgery, whose observable is a product of many results: with the right
detectors only the faults at a side of the matching graph flip the shifted observable.

`Circuit.together` is not part of what is claimed: the theorems that use it are about `C`.
-/
namespace LerProof
open DecoderProof
open Tables (odd)

/-- The parity of the first `n` bits. -/
def parityOf : Nat → Nat → Bool
  | 0, _ => false
  | n + 1, s => (s % 2 == 1) ^^ parityOf n (s / 2)

/-- The circuit that is asked for each observable together with the detectors of the mask. -/
def Circuit.together (C : Circuit) (mask : Nat) : Circuit :=
  { C with observables := C.observables.map (· ++ (keepSets mask C.detectors).flatten) }

private theorem odd_append (m : Nat → Bool) (a b : List Nat) : odd m (a ++ b) = (odd m a ^^ odd m b) := by
  induction a with
  | nil => exact (Bool.false_xor _).symm
  | cons i a ih => show (m i ^^ odd m (a ++ b)) = ((m i ^^ odd m a) ^^ odd m b); rw [ih, Bool.xor_assoc]

/-- The parity of all results of some sets is the parity of the parities. -/
private theorem odd_flatten (m : Nat → Bool) (sets : List (List Nat)) :
    odd m sets.flatten = parityOf sets.length (parities m sets) := by
  induction sets with
  | nil => rfl
  | cons l sets ih =>
    have low : ((if odd m l then 1 else 0) + 2 * parities m sets) % 2 = if odd m l then 1 else 0 := by split <;> omega
    have high : ((if odd m l then 1 else 0) + 2 * parities m sets) / 2 = parities m sets := by split <;> omega
    show odd m (l ++ sets.flatten) = ((((if odd m l then 1 else 0) + 2 * parities m sets) % 2 == 1) ^^
      parityOf sets.length (((if odd m l then 1 else 0) + 2 * parities m sets) / 2))
    rw [odd_append, ih, low, high]
    cases odd m l <;> rfl

/-- The parity of the detectors of the mask, as a number. -/
private def parity (n mask s : Nat) : Nat := if parityOf n (s &&& mask) then 1 else 0

private theorem xor_twice (a b : Nat) : a ^^^ b ^^^ b = a := by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

/-- What the errors do to the shifted observable. -/
private theorem parities_together {C : Circuit} (one : C.observables.length = 1) (mask : Nat) (m : Nat → Bool) :
    parities m (C.observables.map (· ++ (keepSets mask C.detectors).flatten)) =
      parities m C.observables ^^^ parity C.detectors.length mask (parities m C.detectors) := by
  obtain ⟨o, ho⟩ := List.length_eq_one_iff.1 one
  have flat := odd_flatten m (keepSets mask C.detectors)
  rw [keepSets_length, parities_keep] at flat
  rw [ho, parity]
  show (if odd m (o ++ (keepSets mask C.detectors).flatten) then 1 else 0) + 2 * 0 =
    ((if odd m o then 1 else 0) + 2 * 0) ^^^ _
  rw [odd_append, flat]
  cases odd m o <;> cases parityOf C.detectors.length (parities m C.detectors &&& mask) <;> rfl

/-- **Shares for the shifted observable are shares for the observable**, if the decoder sees all detectors by which it is shifted. -/
theorem Circuit.gives_together {C : Circuit} (one : C.observables.length = 1) (by_ : Nat) {look : Nat → Nat}
    (within : ∀ s, look s &&& by_ = s &&& by_) {q : Rat} (gives : Gives ((C.together by_).sees look) Twinned q) :
    Gives (C.sees look) Twinned q := by
  refine gives.map (fun t => (t.1, t.2 ^^^ parity C.detectors.length by_ t.1)) (fun f => ?_) fun y z t => ⟨t.1, fun e => t.2 ?_⟩
  · show outcome C.den (fun s => f (look (parities s.m C.detectors), parities s.m C.observables)) C.ops .none =
      outcome C.den (fun s => f (look (parities s.m C.detectors),
        parities s.m (C.observables.map (· ++ (keepSets by_ C.detectors).flatten)) ^^^
          parity C.detectors.length by_ (look (parities s.m C.detectors)))) C.ops .none
    congr 1; funext s
    rw [parities_together one, parity, parity, within, xor_twice]
  · have e : y.2 ^^^ parity C.detectors.length by_ y.1 = z.2 ^^^ parity C.detectors.length by_ z.1 := e
    rw [t.1] at e
    rw [← xor_twice y.2, e, xor_twice]

end LerProof
