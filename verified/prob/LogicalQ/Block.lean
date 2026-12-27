import LogicalQ.Rules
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

/-! ## Cases

A flow may be proved for one part of the courses of events after the other.  In each part, some sums of results are known. -/

/-- In this course of events, these sums of results have these values. -/
def holds (l : List (ℕ × Bool)) (t : Record) : Prop := ∀ f ∈ l, value f.1 t = f.2

/-- The flow, for the courses of events in which `l` holds. -/
def OnIf (S : List (Word n)) (c : Circuit n) (l : List (ℕ × Bool)) (A : Word n) (B : Assertion n) : Prop :=
  ∀ ψ : State n, (∀ s ∈ S, s.pauli.op ψ = ψ) → ∀ t K, Run c.prog [] t K → holds l t → ∃ b, B.at t = .is b ∧ b.op (K ψ) = K (A.pauli.op ψ)

/-- `B` where `l` holds, and nothing for other results -/
def Assertion.within (B : Assertion n) : List (ℕ × Bool) → Assertion n
  | [] => B
  | (m, true) :: l => .cases m (B.within l) .any
  | (m, false) :: l => .cases m .any (B.within l)
theorem Assertion.at_within {B : Assertion n} {t : Record} : ∀ {l : List (ℕ × Bool)}, holds l t → (B.within l).at t = B.at t
  | [], _ => rfl
  | (m, v) :: l, h => by
    have ih := at_within (B := B) (l := l) fun f k => h f (List.mem_cons_of_mem _ k)
    have e : value m t = v := h _ List.mem_cons_self
    cases v <;> simp [within, Assertion.at, e, ih]

theorem On.all {S : List (Word n)} {c : Circuit n} {A : Word n} {B : Assertion n} (h : OnIf S c [] A B) : On S c A B :=
  fun ψ s t K r => h ψ s t K r (by simp [holds])

theorem OnIf.of_right {S : List (Word n)} {c : Circuit n} {l : List (ℕ × Bool)} {A A' : Word n} {B W : Assertion n} (m : ℕ)
    (e : A' = A.mul (.span S m)) (start : Assertion.both (fun a b => a = b) (.is A' 0) W = true) (clear : B.definite = true)
    (right : ∀ {t K}, Run c.prog [] t K → Circuit.Right (W.at []) ((B.within l).at t) K) : OnIf S c l A B := by
  intro ψ s t K r k
  obtain ⟨b, hb⟩ := Assertion.definite_right (s := t) clear
  refine ⟨b, hb, ?_⟩
  have g := Circuit.Right.of_both start (right r)
  rw [Assertion.at_within k, hb] at g
  simp only [Assertion.at, value_zero, Pauli.sg, Bool.false_eq_true, if_false] at g
  rcases g with rfl | g | ⟨c, x, g⟩
  · simp
  · cases g
  · cases x
    have := congrArg (· ψ) g
    simp only [Module.End.mul_apply, e, Word.pauli_mul, op_mul, span_one s] at this
    exact this

/-- H-lines: every line is right where `l` holds, and the first one needs `A` times some checks of the input. -/
theorem H_lines {S : List (Word n)} {l : List (ℕ × Bool)} {A A' : Word n} {B : Assertion n} (d : Derivation n) (m : ℕ) (e : A' = A.mul (.span S m))
    (h : (Assertion.both (fun a b => a = b) (.is A' 0) (d.first (B.within l)) && B.definite && d.ok 0 (B.within l)) = true) :
    OnIf S d.circuit l A B := by
  simp only [Bool.and_eq_true] at h
  exact .of_right m e h.1.1 h.1.2 fun r => d.right h.2 rfl r

/-- The same in one step: the lines are not written down. -/
theorem H_short {S : List (Word n)} {c : Circuit n} {l : List (ℕ × Bool)} {A A' : Word n} {B : Assertion n} (m : ℕ) (e : A' = A.mul (.span S m))
    (h : (Assertion.both (fun a b => a = b) (.is A' 0) (c.pull 0 (B.within l)) && B.definite) = true) : OnIf S c l A B := by
  simp only [Bool.and_eq_true] at h
  exact .of_right m e h.1 h.2 fun r => c.pull_right rfl r

/-- H-cases: one proof for the results with the sum 1, and one for all others. -/
theorem H_cases {S : List (Word n)} {c : Circuit n} {l : List (ℕ × Bool)} {A : Word n} {B : Assertion n} (m : ℕ)
    (yes : OnIf S c ((m, true) :: l) A B) (no : OnIf S c ((m, false) :: l) A B) : OnIf S c l A B := by
  intro ψ s t K r k
  cases e : value m t
  · exact no ψ s t K r (by simpa [holds, e] using k)
  · exact yes ψ s t K r (by simpa [holds, e] using k)

/-- H-never: a sum of results always has the value `v`.  So the other value never happens, and nothing has to be proved for it. -/
theorem H_never {S : List (Word n)} {c : Circuit n} {l l' : List (ℕ × Bool)} {A : Word n} {B : Assertion n} {m : ℕ} {v : Bool}
    (h : OnIf S c l' (Word.one.sg v) (.is .one m)) (sub : (((m, !v) :: l').all fun f => l.contains f) = true) (a : (S.all fun s => s.comm A) = true)
    (d : B.definite = true) : OnIf S c l A B := by
  intro ψ s t K r k
  have k' : holds ((m, !v) :: l') t := fun f i => k f (by simpa using List.all_eq_true.1 sub f i)
  have never : ∀ φ : State n, (∀ s ∈ S, s.pauli.op φ = φ) → K φ = 0 := by
    intro φ s
    obtain ⟨b, hb, q⟩ := h φ s t K r fun f i => k' f (List.mem_cons_of_mem _ i)
    have e : value m t = !v := k' _ List.mem_cons_self
    simp only [Assertion.at, Want.is.injEq, e] at hb
    rw [← hb] at q
    simp only [Word.pauli_sg, Word.pauli_one, Pauli.op_sg, op_one] at q
    have two : (2 : ℂ) • K φ = 0 := by
      cases v <;> simp only [Bool.not_true, Bool.not_false, Bool.false_eq_true, if_true, if_false, one_smul, neg_smul, Module.End.one_apply,
        LinearMap.smul_apply, map_neg] at q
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

/-! ### The checks of blocks

Those that are 1 are only operators, and it is enough to prove some of them, if the others are products of these.  Those with a sign are like
lines `1 ↦ (−1)^s[i]·S[i](q)` of the specification. -/

section Checks
variable (ports : List (Port n))
/-- The checks that are 1 -/
def unsigned : List (Word n) := ports.flatMap fun p => match p.code, p.signs with
  | some c, .one => c.S.map (·.placed p.qubits)
  | _, _ => []
/-- The checks with a sign -/
def signed : List Term := ports.zipIdx.flatMap fun (b, p) => match b.code, b.signs with
  | some c, .bits s => (List.range c.S.length).map fun i => .mul (.sign (.is (.part s i))) (.check i p)
  | _, _ => []

theorem checks_iff (t : Record) (φ : State n) : (∀ s ∈ checks ports, s.op ports t φ = φ) ↔
    (∀ s ∈ unsigned ports, s.pauli.op φ = φ) ∧ ∀ s ∈ signed ports, s.op ports t φ = φ := by
  have at_ : ∀ b p, (b, p) ∈ ports.zipIdx → port ports p = b := fun b p h => by
    rw [port, List.getD_eq_getElem?_getD, List.mem_zipIdx_iff_getElem?.1 h, Option.getD_some]
  have plain : ∀ b p, (b, p) ∈ ports.zipIdx → ∀ c, b.code = some c → ∀ i (h : i < c.S.length),
      Term.op ports t (.check i p) = (c.S[i].placed b.qubits).pauli.op := fun b p m c e i h => by
    simp only [Term.op, at_ b p m, Port.word, e, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h, Option.getD_some]
  constructor
  · intro h; constructor
    · intro s m
      obtain ⟨b, k, m⟩ := List.mem_flatMap.1 m
      obtain ⟨p, q⟩ := List.mem_iff_getElem?.1 k
      have q : (b, p) ∈ ports.zipIdx := List.mem_zipIdx_iff_getElem?.2 q
      split at m
      · rename_i c e f
        obtain ⟨w, x, rfl⟩ := List.mem_map.1 m
        obtain ⟨i, l, rfl⟩ := List.mem_iff_getElem.1 x
        rw [← plain b p q c e i l]
        exact h _ (List.mem_flatMap.2 ⟨(b, p), q, by simp only [e, f]; exact List.mem_map.2 ⟨i, List.mem_range.2 l, rfl⟩⟩)
      · cases m
    · intro s m
      obtain ⟨⟨b, p⟩, k, m⟩ := List.mem_flatMap.1 m
      refine h _ (List.mem_flatMap.2 ⟨(b, p), k, ?_⟩)
      dsimp only at m ⊢
      split at m
      · rename_i c s' e f; simp only [e, f]; exact m
      · cases m
  · rintro ⟨h, k⟩ s m
    obtain ⟨⟨b, p⟩, q, m⟩ := List.mem_flatMap.1 m
    dsimp only at m
    split at m
    · rename_i c e f
      obtain ⟨i, l, rfl⟩ := List.mem_map.1 m
      have l := List.mem_range.1 l
      rw [plain b p q c e i l]
      refine h _ (List.mem_flatMap.2 ⟨b, List.mem_of_getElem? (List.mem_zipIdx_iff_getElem?.1 q), ?_⟩)
      simp only [e, f]; exact List.mem_map.2 ⟨_, List.getElem_mem l, rfl⟩
    · rename_i c s' e f
      exact k _ (List.mem_flatMap.2 ⟨(b, p), q, by simp only [e, f]; exact m⟩)
    · cases m
end Checks

namespace Program
/-- A line of the specification as a flow: what is measured before, and what is measured afterwards. -/
def before (p : Program n) (f : Term × Term) : Word n := (f.1.word p.inputs).sg ((f.1.cond p.inputs).at [])
def after (p : Program n) (f : Term × Term) : Assertion n :=
  let w := f.2.word p.outputs
  .branch p.circuit.size (f.2.cond p.outputs) (.is w.neg 0) (.is w 0)

theorem before_one (p : Program n) (t : Term) : p.before (.one, t) = .one := by
  simp [before, Term.word, Term.cond, Cond.at, value_zero, Word.sg]
/-- After the circuit, this is the operator that the line means. -/
theorem after_right {p : Program n} {f : Term × Term} {t : Record} {K : Oper n} (r : Run p.circuit.prog [] t K) {b : Pauli n}
    (e : (p.after f).at t = .is b) : f.2.op p.outputs t = b.op := by
  rw [after, Assertion.at_branch _ (by simpa using Circuit.size_right _ r)] at e
  rw [Term.word_right]; congr 1
  simp only [Assertion.at, value_zero, Pauli.sg, Bool.false_eq_true, if_false] at e
  unfold Pauli.sg; split at e <;> rename_i x <;> cases e <;> simp [x, Word.pauli_neg]

/-- **It is enough to prove the flows**: one for every check in `W`, one for every check with a sign, and one for every line of the
specification.  `S` are some checks of the inputs, and all checks of the outputs that are 1 are products of those in `W`. -/
theorem meets {p : Program n} {spec : List (Term × Term)} {S W : List (Word n)} {products : List ℕ} (given : S.Sublist (unsigned p.inputs))
    (wanted : unsigned p.outputs = products.map (.span W)) (blocks : ∀ s ∈ W, On S p.circuit .one (.is s 0))
    (signs : ∀ s ∈ signed p.outputs, On S p.circuit .one (p.after (.one, s)))
    (flows : ∀ f ∈ spec, On S p.circuit (p.before f) (p.after f)) : p.Meets spec := by
  intro ψ h' t K r
  have h : ∀ s ∈ S, s.pauli.op ψ = ψ := fun s m => ((checks_iff _ _ _).1 h').1 s (given.subset m)
  refine ⟨(checks_iff _ _ _).2 ⟨?_, fun s m => ?_⟩, fun f m => ?_⟩
  · rw [wanted]; intro s m
    obtain ⟨u, -, rfl⟩ := List.mem_map.1 m
    refine span_one (fun s m => ?_) u
    obtain ⟨b, e, k⟩ := blocks s m ψ h t K r
    simp only [Assertion.at, value_zero, Pauli.sg, Bool.false_eq_true, if_false, Want.is.injEq] at e
    rw [e, k, Word.pauli_one, op_one]; rfl
  · obtain ⟨b, e, k⟩ := signs s m ψ h t K r
    rw [after_right (f := (.one, s)) r e, k, Word.pauli_one, op_one]; rfl
  · obtain ⟨b, e, k⟩ := flows f m ψ h t K r
    rw [after_right r e, k, Term.word_right, ← Word.pauli_sg _ (f.1.word _)]; rfl
end Program
end LogicalQ
