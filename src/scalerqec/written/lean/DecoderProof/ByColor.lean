import DecoderProof.Graph
/-!
# Matching for color codes, said with the errors

The bits of a syndrome `s` take turns with their colors: bit `i` has the color `i % 3`.  For each color `a` there are two steps.

1. `E` is a lightest set of pairs with `∂E` = `s` without the color `a`.  A pair is what is left of an error without the color `a`.
2. `V` is a lightest set of errors with `∂V = s` of which `E` is left: a pair is in `E` if and only if it is left of an odd number of errors in `V`.

The answer is `L(V)` for a color whose `V` is not heavier than that of any color.  Where several sets are lightest, all of them count.
-/
namespace DecoderProof

/-- The errors, each one with its weight and with what it flips, and for each color the pairs that are left of them. -/
structure ByColor where
  detectors : Nat
  errors : Graph
  pairs : Nat → Graph

namespace ByColor
variable (C : ByColor)

/-- `s` without the color `a`: only the bits `i` with `i % 3 ≠ a`. -/
def without (a s : Nat) : Nat := s &&& flips ((List.range C.detectors).filter fun i => i % 3 != a)

/-- Is `x` left of an odd number of errors in `V`? -/
def odd (a : Nat) (V : Choice) (x : Nat) : Bool := par C.errors.length fun j => V j && (C.errors[j]?.map fun e => C.without a e.dets) == some x

/-- `E` is left of `V`. -/
def Left (a : Nat) (E V : Choice) : Prop := ∀ k p, (C.pairs a)[k]? = some p → E k = C.odd a V p.dets

/-- The two steps for the color `a`. -/
structure Steps (a s : Nat) (E V : Choice) : Prop where
  first : (C.pairs a).Best (C.without a s) E
  second : C.errors.syndrome V = s ∧ C.Left a E V
  least : ∀ W, C.errors.syndrome W = s ∧ C.Left a E W → C.errors.weight V ≤ C.errors.weight W

/-- **The answers that are possible for `s`.** -/
def Answer (s c : Nat) : Prop := ∃ E V : Nat → Choice, (∀ a < 3, C.Steps a s (E a) (V a)) ∧
  ∃ a < 3, (∀ b < 3, C.errors.weight (V a) ≤ C.errors.weight (V b)) ∧ c = C.errors.observables (V a)

end ByColor
end DecoderProof
