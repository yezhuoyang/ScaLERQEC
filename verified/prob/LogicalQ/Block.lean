import LogicalQ.Certificate
/-!
# Programs whose inputs are blocks of a code

The states of a block are those on which every check has the value 1.  For such a state, an operator and the same operator times some
checks do the same.  So a flow has to be right only up to checks of the input.

`On` gives a specification with codes its meaning.  It has to be read.
-/
namespace LogicalQ
variable {n : ℕ}

/-- **`c ⊨ A ↦ B`, if every operator in `S` has the value 1 at the beginning**: in every course of events, measuring `B` afterwards is the
same as measuring `A` before. -/
def On (S : List (Word n)) (c : Circuit n) (A : Word n) (B : Assertion n) : Prop :=
  ∀ ψ : State n, (∀ s ∈ S, s.pauli.op ψ = ψ) → ∀ t K, Run c.prog [] t K → ∃ b, B.at t = .is b ∧ b.op (K ψ) = K (A.pauli.op ψ)

/-- A product of checks has the value 1, too. -/
theorem span_one {ψ : State n} : ∀ {S : List (Word n)}, (∀ s ∈ S, s.pauli.op ψ = ψ) → ∀ m, (Word.span S m).pauli.op ψ = ψ
  | [], _, _ => by rw [Word.span, Word.pauli_one, op_one]; rfl
  | s :: S, h, m => by
    have ih := span_one (S := S) (fun t k => h t (List.mem_cons_of_mem s k)) (m / 2)
    rw [Word.span]; split
    · rw [Word.pauli_mul, op_mul, Module.End.mul_apply, ih, h s List.mem_cons_self]
    · exact ih

/-- It is enough to prove the flow for `A` times some checks. -/
theorem Meets.on {S : List (Word n)} {c : Circuit n} {A A' : Word n} {B : Assertion n} (h : Meets c A' B) (m : ℕ)
    (e : A' = A.mul (.span S m)) : On S c A B := by
  intro ψ s t K r
  obtain ⟨b, hb, k⟩ := h t K r
  refine ⟨b, hb, ?_⟩
  have := congrArg (· ψ) k
  simp only [Module.End.mul_apply, e, Word.pauli_mul, op_mul, span_one s] at this
  exact this

/-- A flow in one step, for the whole circuit. -/
theorem Meets.whole {c : Circuit n} {A : Word n} {B : Assertion n} (h : (c.pull 0 B == .is A 0 && B.definite) = true) : Meets c A B := by
  rw [Bool.and_eq_true, beq_iff_eq] at h
  intro t K r
  have g := c.pull_right (N := 0) (w := B) rfl r
  obtain ⟨b, hb⟩ := Assertion.definite_right (s := t) h.2
  refine ⟨b, hb, ?_⟩
  rw [h.1, hb] at g
  simp only [Assertion.at, value_zero, Pauli.sg, Bool.false_eq_true, if_false] at g
  rcases g with rfl | g | ⟨b', x, g⟩
  · simp
  · cases g
  · cases x; exact g

end LogicalQ
