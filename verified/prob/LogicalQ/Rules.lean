import LogicalQ.Gates
/-!
# The names of the rules

Every line of a proof starts with the name of a rule: `H_init A q`, then the next line.  This is only another way to write the lines of
`Derivation`, and the same checker reads them.  `Hoare.lean` says what each rule means, as a theorem about `{ A } c { B }`.
-/
namespace LogicalQ
variable {n : ℕ}

/-- `{ A } q ← |0⟩` -/
abbrev H_init (A : Assertion n) (q : ℕ) (next : Derivation n) (h : q < n := by decide) : Derivation n := .line A (.prepare q h) next
/-- `{ A } M(p)` -/
abbrev H_meas (A : Assertion n) (p : Word n) (next : Derivation n) : Derivation n := .line A (.meas p) next
/-- `{ A } p^e` -/
abbrev H_pauli (A : Assertion n) (e : Cond) (p : Word n) (next : Derivation n) : Derivation n := .line A (.fix e p) next
/-- `{ A } gates` -/
abbrev H_gate (A : Assertion n) (gates : Circuit n) (next : Derivation n) : Derivation n := .line A gates next
/-- `{ A } abort` -/
abbrev H_abort (A : Assertion n) (next : Derivation n) : Derivation n := .line A .abort next
/-- `{ A } skip` -/
abbrev H_skip (A : Assertion n) (next : Derivation n) : Derivation n := .line A .skip next
/-- `{ A } c ; d ; …`, in one line -/
abbrev H_seq (A : Assertion n) (commands : Circuit n) (next : Derivation n) : Derivation n := .line A commands next
/-- `{ A } if e { yes } else { no }` -/
abbrev H_if (A : Assertion n) (e : Cond) (yes no : Derivation n) (next : Derivation n) : Derivation n := .cases A e yes no next

end LogicalQ
