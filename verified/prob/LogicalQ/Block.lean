import LogicalQ.Term
/-!
# From lines to the specification of a program

`Derivation.meets` proves one flow of a circuit.  Here such flows are put together to a proof of `Program.Meets`, which is defined in
`Spec.lean`.  Nobody has to read this file.

The states of a block of a code are those on which every check has the value 1.  For such a state, an operator and the same operator times some
checks do the same.  So a flow has to be right only up to checks of the input.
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
theorem Meets.whole {c : Circuit n} {A : Word n} {B : Assertion n} (h : (Assertion.both (fun a b => a = b) (.is A 0) (c.pull 0 B) && B.definite) = true) :
    Meets c A B := by
  rw [Bool.and_eq_true] at h
  intro t K r
  have g := Circuit.Right.of_both h.1 (c.pull_right (N := 0) (w := B) rfl r)
  obtain ⟨b, hb⟩ := Assertion.definite_right (s := t) h.2
  refine ⟨b, hb, ?_⟩
  rw [hb] at g
  simp only [Assertion.at, value_zero, Pauli.sg, Bool.false_eq_true, if_false] at g
  rcases g with rfl | g | ⟨b', x, g⟩
  · simp
  · cases g
  · cases x; exact g

/-! ## Results that are certain

If a sum of results always has the same value, then the other courses of events never happen: their operator is 0 on every state of the
input.  So a flow may be proved for the circuit that gives up in these courses. -/

/-- No condition on the input. -/
theorem On.free {c : Circuit n} {A : Word n} {B : Assertion n} (d : B.definite = true) (h : On [] c A B) : Meets c A B := by
  intro t K r
  obtain ⟨b, hb⟩ := Assertion.definite_right (s := t) d
  refine ⟨b, hb, LinearMap.ext fun ψ => ?_⟩
  obtain ⟨b', hb', e⟩ := h ψ (by simp) t K r
  rw [hb] at hb'; cases hb'; exact e

namespace Circuit
/-- `c`, then `g`.  The last `skip` of `c` is left out. -/
def andThen : Circuit n → Circuit n → Circuit n
  | .skip, g => g
  | .seq c d, g => .seq c (d.andThen g)
  | c, g => .seq c g
theorem andThen_right (g : Circuit n) (c : Circuit n) : ∀ {s t u K L}, Run c.prog s t K → Run g.prog t u L → Run (c.andThen g).prog s u (L * K) := by
  induction c with
  | skip => intro s t u K L r q; cases r; rw [mul_one]; exact q
  | seq c d _ ih => intro s t u K L r q; cases r with | seq r r' => rw [← mul_assoc]; exact .seq r (ih r' q)
  | _ => intro s t u K L r q; exact .seq r q

/-- Give up if one of these sums does not have the value that stands next to it. -/
def guard : List (ℕ × Bool) → Circuit n
  | [] => .skip
  | (m, v) :: l => .seq (.ite (if v then .not (.sum m) else .sum m) (.seq .abort .skip) .skip) (guard l)
theorem guard_right : ∀ {l : List (ℕ × Bool)} {t : Record}, (∀ f ∈ l, value f.1 t = f.2) → Run (guard (n := n) l).prog t t 1
  | [], _, _ => .skip
  | (m, v) :: l, t, h => by
    have ih := guard_right (l := l) fun f k => h f (List.mem_cons_of_mem _ k)
    have e : value m t = v := h _ List.mem_cons_self
    have : Run (.ite (Cond.at (if v then .not (.sum m) else .sum m)) (.seq (.seq .abort .skip) .skip) (.seq .skip .skip)) t t (1 * 1 : Oper n) :=
      .no (by cases v <;> simp [Cond.at, e]) (.seq .skip .skip)
    simpa only [mul_one] using Run.seq this ih
end Circuit

/-- **A flow may use what is certain.** -/
theorem On.certain {S : List (Word n)} {c : Circuit n} {A : Word n} {B : Assertion n} (l : List (ℕ × Bool))
    (known : ∀ f ∈ l, On S c (Word.one.sg f.2) (.is .one f.1)) (a : (S.all fun s => s.comm A) = true) (d : B.definite = true)
    (h : On S (c.andThen (.guard l)) A B) : On S c A B := by
  intro ψ s t K r
  by_cases e : ∀ f ∈ l, value f.1 t = f.2
  · simpa only [one_mul] using h ψ s t _ (Circuit.andThen_right _ c r (Circuit.guard_right e))
  · push Not at e
    obtain ⟨⟨m, v⟩, i, e⟩ := e
    have never : ∀ φ : State n, (∀ s ∈ S, s.pauli.op φ = φ) → K φ = 0 := by
      intro φ k
      obtain ⟨b, hb, q⟩ := known _ i φ k t K r
      simp only [Assertion.at, Want.is.injEq] at hb
      rw [← hb] at q
      simp only [Word.pauli_sg, Word.pauli_one, Pauli.op_sg, op_one] at q
      have two : (2 : ℂ) • K φ = 0 := by
        cases v <;> cases w : value m t <;> simp only [w, ne_eq, not_true, Bool.false_eq_true, if_true, if_false, one_smul, neg_smul,
          Module.End.one_apply, LinearMap.smul_apply, map_neg] at e q
        · rw [two_smul]; nth_rewrite 1 [← q]; simp
        · rw [two_smul]; nth_rewrite 1 [q]; simp
      exact (smul_eq_zero.1 two).resolve_left two_ne_zero
    obtain ⟨b, hb⟩ := Assertion.definite_right (s := t) d
    refine ⟨b, hb, ?_⟩
    rw [never ψ s, map_zero, never]
    intro p m
    have := List.all_eq_true.1 a p m
    rw [← Word.pauli_comm] at this
    have q := op_comm (p := p.pauli) (q := A.pauli); rw [if_pos this] at q
    have := congrArg (· ψ) q
    simp only [Module.End.mul_apply] at this
    rw [this, s p m]

/-! ## From flows to the specification -/

theorem Meets.free {S : List (Word n)} {c : Circuit n} {A : Word n} {B : Assertion n} (h : Meets c A B) : On S c A B := by
  intro ψ _ t K r
  obtain ⟨b, e, k⟩ := h t K r
  exact ⟨b, e, congrArg (· ψ) k⟩

namespace Program
/-- A line of the specification as a flow: what is measured before, and what is measured afterwards. -/
def before (p : Program n) (f : Term × Term) : Word n := (f.1.word p.inputs).sg ((f.1.cond p.inputs).at [])
def after (p : Program n) (f : Term × Term) : Assertion n :=
  let w := f.2.word p.outputs
  .branch p.circuit.size (f.2.cond p.outputs) (.is w.neg 0) (.is w 0)

/-- **It is enough to prove the flows**: one for every check in `W`, and one for every line of the specification.  `S` are some checks of the
inputs, and all checks of the outputs are products of those in `W`. -/
theorem meets {p : Program n} {spec : List (Term × Term)} {S W : List (Word n)} {products : List ℕ} (given : S.Sublist (checks p.inputs))
    (wanted : checks p.outputs = products.map (.span W)) (blocks : ∀ s ∈ W, On S p.circuit .one (.is s 0))
    (flows : ∀ f ∈ spec, On S p.circuit (p.before f) (p.after f)) : p.Meets spec := by
  intro ψ h' t K r
  have h : ∀ s ∈ S, s.pauli.op ψ = ψ := fun s m => h' s (given.subset m)
  constructor
  · rw [wanted]; intro s m
    obtain ⟨u, -, rfl⟩ := List.mem_map.1 m
    refine span_one (fun s m => ?_) u
    obtain ⟨b, e, k⟩ := blocks s m ψ h t K r
    simp only [Assertion.at, value_zero, Pauli.sg, Bool.false_eq_true, if_false, Want.is.injEq] at e
    rw [e, k, Word.pauli_one, op_one]; rfl
  · intro f m
    obtain ⟨b, e, k⟩ := flows f m ψ h t K r
    rw [after, Assertion.at_branch _ (by simpa using Circuit.size_right _ r)] at e
    rw [Term.word_right, Term.word_right, ← Word.pauli_sg _ (f.1.word _)]
    simp only [before] at k; rw [← k]; congr 1; congr 1
    simp only [Assertion.at, value_zero, Pauli.sg, Bool.false_eq_true, if_false] at e
    unfold Pauli.sg; split at e <;> rename_i x <;> cases e <;> simp [x, Word.pauli_neg]
end Program
end LogicalQ
