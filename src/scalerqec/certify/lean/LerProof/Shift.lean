import LerProof.Strip
import LerProof.SoundExtract
/-!
# The observable and some detectors

A decoder that reads a set of detectors knows their parity.  So it can as well answer the question for the observable
together with these detectors: its answers differ from the two values in the same runs.

`Circuit.together` is the circuit that is asked for the observable together with the detectors of a mask.  The best decoders of the
two circuits have the same logical error rate, therefore a floor for one is a floor for the other (`Circuit.floor_together`).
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

/-- What a decoder of `C` answers for the shifted observable: its answer, inverted if the parity of the detectors is odd. -/
def inverted (n mask : Nat) (D : Nat → Nat) (s : Nat) : Nat := D s ^^^ if parityOf n (s &&& mask) then 1 else 0

/-- **The two circuits have the same decoders.** -/
theorem Circuit.ler_together {C : Circuit} (one : C.observables.length = 1) (mask : Nat) (D : Nat → Nat) :
    (C.together mask).ler (inverted C.detectors.length mask D) = C.ler D := by
  obtain ⟨o, ho⟩ := List.length_eq_one_iff.1 one
  show outcome C.den (fun s => if inverted C.detectors.length mask D (parities s.m C.detectors) =
      parities s.m (C.observables.map (· ++ (keepSets mask C.detectors).flatten)) then 0 else 1) C.ops .none =
    outcome C.den (fun s => if D (parities s.m C.detectors) = parities s.m C.observables then 0 else 1) C.ops .none
  congr 1; funext s
  have flat := odd_flatten s.m (keepSets mask C.detectors)
  rw [keepSets_length, parities_keep] at flat
  have right : parities s.m (C.observables.map (· ++ (keepSets mask C.detectors).flatten)) =
      parities s.m C.observables ^^^ if parityOf C.detectors.length (parities s.m C.detectors &&& mask) then 1 else 0 := by
    rw [ho]
    show (if odd s.m (o ++ (keepSets mask C.detectors).flatten) then 1 else 0) + 2 * 0 =
      ((if odd s.m o then 1 else 0) + 2 * 0) ^^^ _
    rw [odd_append, flat]
    cases odd s.m o <;> cases parityOf C.detectors.length (parities s.m C.detectors &&& mask) <;> rfl
  rw [right, inverted]
  have same (a b c : Nat) : (a ^^^ c = b ^^^ c) = (a = b) :=
    propext ⟨fun h => by have := congrArg (· ^^^ c) h; simpa [Nat.xor_assoc] using this, fun h => h ▸ rfl⟩
  simp only [same]

/-- **A floor for the shifted observable is a floor for the observable**, for the decoders that read only the detectors of
`mask`, which has all that the observable is shifted by. -/
theorem Circuit.floor_together {C : Circuit} (one : C.observables.length = 1) {by_ mask : Nat} (within : mask &&& by_ = by_)
    {low : Rat} (h : ∀ D : Nat → Nat, (∀ s, D s = D (s &&& mask)) → low ≤ (C.together by_).ler D) (D : Nat → Nat)
    (reads : ∀ s, D s = D (s &&& mask)) : low ≤ C.ler D :=
  C.ler_together one by_ D ▸ h _ fun s => by rw [inverted, inverted, reads s, Nat.and_assoc, within]

/-- The same for every decoder. -/
theorem Circuit.floor_together_every {C : Circuit} (one : C.observables.length = 1) (mask : Nat) {low : Rat}
    (h : ∀ D : Nat → Nat, low ≤ (C.together mask).ler D) (D : Nat → Nat) : low ≤ C.ler D :=
  C.ler_together one mask D ▸ h _

end LerProof
