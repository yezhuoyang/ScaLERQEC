import LogicalQ.Derivation
/-!
# Gates

The names in a printed program.  Every gate is an abbreviation for some rotations `(1 - i p) / √2`.  `Matrices.lean` proves that each
one does what its usual matrix does, up to a phase.
-/
namespace LogicalQ
variable {n : ℕ}

/-- The Pauli operators on one qubit.  `Word.X 7` is an error if there is no qubit 7. -/
def Word.X (q : ℕ) (_ : q < n := by decide) : Word n := ⟨0, .twoPow n q, 0⟩
def Word.Z (q : ℕ) (_ : q < n := by decide) : Word n := ⟨0, 0, .twoPow n q⟩
/-- `Y = i X Z` -/
def Word.Y (q : ℕ) (_ : q < n := by decide) : Word n := ⟨1, .twoPow n q, .twoPow n q⟩

namespace Circuit
/-- `Kernel` has the same sign for `Prog.seq`.  Without a priority Lean would try both, for every `;;` of a text. -/
infixr:60 (priority := high) " ;; " => Circuit.seq

section One
variable (q : ℕ) (h : q < n := by decide)
def S : Circuit n := rot (.Z q h)
def S_DAG : Circuit n := rot (Word.Z q h).neg
def SQRT_X : Circuit n := rot (.X q h)
def SQRT_X_DAG : Circuit n := rot (Word.X q h).neg
def SQRT_Y : Circuit n := rot (.Y q h)
def SQRT_Y_DAG : Circuit n := rot (Word.Y q h).neg
def H : Circuit n := rot (.Z q h) ;; rot (.X q h) ;; rot (.Z q h)
/-- `X ↦ Y ↦ Z ↦ X` -/
def C_XYZ : Circuit n := rot (.X q h) ;; rot (.Z q h)
def C_ZYX : Circuit n := rot (Word.Z q h).neg ;; rot (Word.X q h).neg
end One

/-- `(1 + p + q - p q) / 2`: do `q` if `p` is -1. -/
def controlled (p q : Word n) : Circuit n := rot p ;; rot q ;; rot (p.mul q).neg
section Two
variable (a b : ℕ) (h : a < n := by decide) (k : b < n := by decide)
def CX : Circuit n := controlled (.Z a h) (.X b k)
def CY : Circuit n := controlled (.Z a h) (.Y b k)
def CZ : Circuit n := controlled (.Z a h) (.Z b k)
def SWAP : Circuit n := CX a b h k ;; CX b a k h ;; CX a b h k
end Two

/-- `p`, if `e` holds: two quarter turns are a half turn. -/
def fix (e : Cond) (p : Word n) : Circuit n := ite e (rot p ;; rot p) skip
/-- The Pauli operator `p` as a gate -/
def pauli (p : Word n) : Circuit n := rot p ;; rot p
/-- The shot is discarded if `e` holds. -/
def discard (e : Cond) : Circuit n := ite e abort skip
/-- `q ← |0⟩`: measure `Z`, and correct with `X`.  This has a result, which nobody needs. -/
def prepare (q : ℕ) (h : q < n := by decide) : Circuit n := meas (.Z q h) ;; fix (.back 0) (.X q h)
end Circuit
end LogicalQ
