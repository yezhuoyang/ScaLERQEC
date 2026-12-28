import LerProof.Circuit
/-!
# Decoders that read only some of the detectors

A matching decoder for a memory experiment looks at the detectors of one kind only: those in the part of its graph that
the observable crosses.  A set of detectors is a mask, and

    reads : ∀ s, D s = D (s &&& mask)

says that the decoder `D` reads only the detectors of the mask: its answer to a syndrome is its answer to the part of the
syndrome in the mask.

`Circuit.keep` is the circuit in which the other detectors never fire.  For a decoder that reads only the mask the two
circuits have the same logical error rate (`Circuit.ler_keep`).  So a floor for every decoder of the circuit `C.keep mask`
is a floor, for the circuit `C` itself, for every decoder that reads only the mask (`Circuit.floor_strip`).  Such a floor
is larger than a floor for all decoders of `C`: a decoder that reads all detectors can tell faults apart that a matching
decoder cannot.

`Circuit.keep` is not part of what is claimed: the theorems that use it are about `C`, with the hypothesis `reads`.
-/
namespace LerProof
open DecoderProof

/-- The sets of results, with the empty set in place of each set whose bit is not in the mask. -/
def keepSets : Nat → List (List Nat) → List (List Nat)
  | _, [] => []
  | mask, l :: ls => (if mask % 2 = 1 then l else []) :: keepSets (mask / 2) ls

theorem keepSets_length (mask : Nat) (sets : List (List Nat)) : (keepSets mask sets).length = sets.length := by
  induction sets generalizing mask with
  | nil => rfl
  | cons l ls ih => show (keepSets (mask / 2) ls).length + 1 = ls.length + 1; rw [ih]

private theorem bit_zero {b : Nat} (hb : b ≤ 1) (x : Nat) : (b + 2 * x).testBit 0 = decide (b = 1) := by
  rw [Nat.testBit_zero]; congr 1; exact propext ⟨fun h => by omega, fun h => by omega⟩

private theorem bit_succ {b : Nat} (hb : b ≤ 1) (x j : Nat) : (b + 2 * x).testBit (j + 1) = x.testBit j := by
  rw [Nat.testBit_succ]; congr 1; omega

/-- The parities of the kept sets are the parities of all sets, within the mask. -/
theorem parities_keep (m : Nat → Bool) (mask : Nat) (sets : List (List Nat)) :
    parities m (keepSets mask sets) = parities m sets &&& mask := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  induction sets generalizing mask i with
  | nil => show (0 : Nat).testBit i = ((0 : Nat) &&& mask).testBit i; rw [Nat.zero_and]
  | cons l ls ih =>
    rw [Nat.testBit_and]
    have one (o : Bool) : (if o then 1 else 0) ≤ 1 := by split <;> omega
    by_cases keep : mask % 2 = 1
    · show ((if (if mask % 2 = 1 then l else []).foldr (fun i b => m i ^^ b) false then 1 else 0)
          + 2 * parities m (keepSets (mask / 2) ls)).testBit i
        = (((if l.foldr (fun i b => m i ^^ b) false then 1 else 0) + 2 * parities m ls).testBit i && mask.testBit i)
      rw [if_pos keep]
      cases i with
      | zero => rw [bit_zero (one _), bit_zero (one _), Nat.testBit_zero, decide_eq_true keep, Bool.and_true]
      | succ i => rw [bit_succ (one _), bit_succ (one _), ih, Nat.testBit_and, Nat.testBit_succ]
    · show ((if (if mask % 2 = 1 then l else []).foldr (fun i b => m i ^^ b) false then 1 else 0)
          + 2 * parities m (keepSets (mask / 2) ls)).testBit i
        = (((if l.foldr (fun i b => m i ^^ b) false then 1 else 0) + 2 * parities m ls).testBit i && mask.testBit i)
      rw [if_neg keep]
      cases i with
      | zero =>
        rw [bit_zero (one _), Nat.testBit_zero (x := mask), decide_eq_false keep, Bool.and_false]; rfl
      | succ i => rw [bit_succ (one _), bit_succ (one _), ih, Nat.testBit_and, Nat.testBit_succ]

/-- The circuit in which only the detectors of the mask can fire. -/
def Circuit.keep (C : Circuit) (mask : Nat) : Circuit := { C with detectors := keepSets mask C.detectors }

/-- **A decoder that reads only the detectors of the mask** fails as often on the circuit as on the circuit in which the
other detectors never fire. -/
theorem Circuit.ler_keep (C : Circuit) (mask : Nat) {D : Nat → Nat} (reads : ∀ s, D s = D (s &&& mask)) :
    (C.keep mask).ler D = C.ler D := by
  show outcome C.den (fun s => if D (parities s.m (keepSets mask C.detectors)) = parities s.m C.observables then 0 else 1)
    C.ops .none = outcome C.den (fun s => if D (parities s.m C.detectors) = parities s.m C.observables then 0 else 1) C.ops .none
  congr 1; funext s
  rw [parities_keep, ← reads]

/-- **A floor for the decoders that read only the detectors of the mask**, from a floor for every decoder of the circuit
in which the other detectors never fire. -/
theorem Circuit.floor_strip {C : Circuit} {mask : Nat} {low : Rat} (h : ∀ D, low ≤ (C.keep mask).ler D) (D : Nat → Nat)
    (reads : ∀ s, D s = D (s &&& mask)) : low ≤ C.ler D :=
  C.ler_keep mask reads ▸ h D

/-- A decoder that reads only the detectors of a mask reads only those of any larger mask.  So the hypothesis of a floor is
at hand for a decoder that is known to read, say, only the detectors that the edges of a graph touch. -/
theorem reads_larger {D : Nat → Nat} {small large : Nat} (within : small &&& large = small)
    (reads : ∀ s, D s = D (s &&& small)) (s : Nat) : D s = D (s &&& large) := by
  rw [reads (s &&& large), Nat.and_assoc, Nat.and_comm large, within, ← reads]

end LerProof
