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
same as measuring `A` before.  At the beginning, `k` results are there already, and they can have any values. -/
def On (S : List (Word n)) (c : Circuit n) (A : Word n) (B : Assertion n) (k : ℕ := 0) : Prop := ∀ r : Record, r.length = k →
  ∀ ψ : State n, (∀ s ∈ S, s.pauli.op ψ = ψ) → ∀ t K, Run c.prog r t K → ∃ b, B.at t = .is b ∧ b.op (K ψ) = K (A.pauli.op ψ)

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
def OnIf (S : List (Word n)) (c : Circuit n) (l : List (ℕ × Bool)) (A : Word n) (B : Assertion n) (k : ℕ := 0) : Prop := ∀ r : Record, r.length = k →
  ∀ ψ : State n, (∀ s ∈ S, s.pauli.op ψ = ψ) → ∀ t K, Run c.prog r t K → holds l t → ∃ b, B.at t = .is b ∧ b.op (K ψ) = K (A.pauli.op ψ)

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

theorem On.zero {S : List (Word n)} {c : Circuit n} {A : Word n} {B : Assertion n} (h : ∀ ψ : State n, (∀ s ∈ S, s.pauli.op ψ = ψ) →
    ∀ t K, Run c.prog [] t K → ∃ b, B.at t = .is b ∧ b.op (K ψ) = K (A.pauli.op ψ)) : On S c A B := fun u e => by
  obtain rfl := List.eq_nil_of_length_eq_zero e; exact h

theorem On.all {S : List (Word n)} {c : Circuit n} {A : Word n} {B : Assertion n} {k : ℕ} (h : OnIf S c [] A B k) : On S c A B k :=
  fun u e ψ s t K r => h u e ψ s t K r (by simp [holds])

theorem OnIf.of_right {S : List (Word n)} {c : Circuit n} {l : List (ℕ × Bool)} {A A' : Word n} {B W : Assertion n} {k : ℕ} (m : ℕ)
    (e : A' = A.mul (.span S m)) (start : Assertion.both (fun a b => a = b) (.is A' 0) W = true) (clear : B.definite = true)
    (right : ∀ {u t K}, u.length = k → Run c.prog u t K → Circuit.Right (W.at u) ((B.within l).at t) K) : OnIf S c l A B k := by
  intro u here ψ s t K r k
  obtain ⟨b, hb⟩ := Assertion.definite_right (s := t) clear
  refine ⟨b, hb, ?_⟩
  have g := Circuit.Right.of_both start (right here r)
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
theorem H_lines {S : List (Word n)} {l : List (ℕ × Bool)} {A A' : Word n} {B : Assertion n} {k : ℕ} (d : Derivation n) (m : ℕ)
    (e : A' = A.mul (.span S m))
    (h : (Assertion.both (fun a b => a = b) (.is A' 0) (d.first (B.within l)) && B.definite && d.ok k (B.within l)) = true) :
    OnIf S d.circuit l A B k := by
  simp only [Bool.and_eq_true] at h
  exact .of_right m e h.1.1 h.1.2 fun u r => d.right h.2 u r

/-- The same in one step: the lines are not written down. -/
theorem H_short {S : List (Word n)} {c : Circuit n} {l : List (ℕ × Bool)} {A A' : Word n} {B : Assertion n} {k : ℕ} (m : ℕ)
    (e : A' = A.mul (.span S m)) (h : (Assertion.both (fun a b => a = b) (.is A' 0) (c.pull k (B.within l)) && B.definite) = true) :
    OnIf S c l A B k := by
  simp only [Bool.and_eq_true] at h
  exact .of_right m e h.1 h.2 fun u r => c.pull_right u r

/-- H-cases: one proof for the results with the sum 1, and one for all others. -/
theorem H_cases {S : List (Word n)} {c : Circuit n} {l : List (ℕ × Bool)} {A : Word n} {B : Assertion n} {k : ℕ} (m : ℕ)
    (yes : OnIf S c ((m, true) :: l) A B k) (no : OnIf S c ((m, false) :: l) A B k) : OnIf S c l A B k := by
  intro u len ψ s t K r k
  cases e : value m t
  · exact no u len ψ s t K r (by simpa [holds, e] using k)
  · exact yes u len ψ s t K r (by simpa [holds, e] using k)

/-- H-never: a sum of results always has the value `v`.  So the other value never happens, and nothing has to be proved for it. -/
theorem H_never {S : List (Word n)} {c : Circuit n} {l l' : List (ℕ × Bool)} {A : Word n} {B : Assertion n} {m : ℕ} {v : Bool} {k : ℕ}
    (h : OnIf S c l' (Word.one.sg v) (.is .one m) k) (sub : (((m, !v) :: l').all fun f => l.contains f) = true) (a : (S.all fun s => s.comm A) = true)
    (d : B.definite = true) : OnIf S c l A B k := by
  intro u len ψ s t K r k
  have k' : holds ((m, !v) :: l') t := fun f i => k f (by simpa using List.all_eq_true.1 sub f i)
  have never : ∀ φ : State n, (∀ s ∈ S, s.pauli.op φ = φ) → K φ = 0 := by
    intro φ s
    obtain ⟨b, hb, q⟩ := h u len φ s t K r fun f i => k' f (List.mem_cons_of_mem _ i)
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

theorem Meets.free {S : List (Word n)} {c : Circuit n} {A : Word n} {B : Assertion n} (h : Meets c A B) : On S c A B :=
  .zero fun ψ _ t K r => by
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

/-! ### Bits that go in

A block `q : Five[s]` that goes in is a block whose checks have been measured, with the results `s`.  So a proof is about the circuit that
measures these checks first (`Program.whole`): for a state with the checks `(−1)^s[i]`, these measurements change nothing.  All other bits are
there before this circuit begins (`Program.free`), and it is right for all their values. -/

/-- These operators are measured, and then comes `c`. -/
def measured (l : List (Word n)) (c : Circuit n) : Circuit n := l.foldr (fun w c => .seq (.meas w) c) c
theorem measured_size (c : Circuit n) : ∀ l : List (Word n), (measured l c).size = l.length + c.size
  | [] => (Nat.zero_add _).symm
  | w :: l => by rw [measured, List.foldr_cons, Circuit.size, ← measured, measured_size c l, Circuit.size, List.length_cons]; omega

/-- If the operators have the values of the first results already, their measurements change nothing. -/
theorem run_measured {c : Circuit n} {r t : Record} {K : Oper n} (run : Run c.prog r t K) : ∀ (l : List (Word n)) {s : Record},
    r.drop l.length = s → r.length = l.length + s.length → ∃ K', Run (measured l c).prog s t K' ∧ ∀ φ : State n,
      (∀ i (h : i < l.length), (if value (2 ^ (s.length + i)) r then -1 else 1 : ℂ) • l[i].pauli.op φ = φ) → K' φ = K φ
  | [], s, e, _ => ⟨K, by rwa [← e], fun _ _ => rfl⟩
  | w :: l, s, e, len => by
    have low : l.length < r.length := by rw [len, List.length_cons]; omega
    have bit : value (2 ^ s.length) r = r[l.length] := by
      have := value_back r l.length low
      rwa [show r.length - 1 - l.length = s.length by rw [len, List.length_cons]; omega, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem low,
        Option.getD_some] at this
    have next : r.drop l.length = r[l.length] :: s := by rw [List.drop_eq_getElem_cons low, ← e]; rfl
    obtain ⟨K', q, same⟩ := run_measured run l next (by rw [len, List.length_cons, List.length_cons]; omega)
    refine ⟨_, .seq (.meas _) q, fun φ h => ?_⟩
    have first := h 0 (by simp)
    rw [Nat.add_zero, bit, List.getElem_cons_zero] at first
    rw [Module.End.mul_apply, LinearMap.smul_apply, LinearMap.add_apply, LinearMap.smul_apply, first, Module.End.one_apply, ← two_smul ℂ φ,
      smul_smul, show (2 : ℂ)⁻¹ * 2 = 1 by norm_num, one_smul]
    refine same φ fun i k => ?_
    have := h (i + 1) (by simpa using k)
    rwa [List.getElem_cons_succ, show s.length + (i + 1) = (r[l.length] :: s).length + i by rw [List.length_cons]; omega] at this


/-- The number of a result, if the condition is only this result -/
def Cond.mask : Cond → Option ℕ
  | .sum m => some m
  | _ => none
/-- The checks with a sign, and the bit that is their sign -/
def signs (ports : List (Port n)) : List (Word n × Option Cond) := ports.flatMap fun p => match p.code, p.signs with
  | some c, .bits s => c.S.zipIdx.map fun (w, i) => (w.placed p.qubits, (port ports s).bits[i]?)
  | _, _ => []
theorem signs_right {ports : List (Port n)} {t : Record} {φ : State n} (h : ∀ s ∈ signed ports, s.op ports t φ = φ) {w : Word n} {e : Cond}
    (m : (w, some e) ∈ signs ports) : (if e.at t then -1 else 1 : ℂ) • w.pauli.op φ = φ := by
  obtain ⟨b, k, m⟩ := List.mem_flatMap.1 m
  obtain ⟨p, q⟩ := List.mem_iff_getElem?.1 k
  split at m
  · rename_i c s ec es
    obtain ⟨⟨v, i⟩, x, y⟩ := List.mem_map.1 m
    simp only [Prod.mk.injEq] at y
    have x := List.mem_zipIdx_iff_getElem?.1 x
    obtain ⟨l, x⟩ := List.getElem?_eq_some_iff.1 x
    have := h (.mul (.sign (.is (.part s i))) (.check i p)) (List.mem_flatMap.2 ⟨(b, p), List.mem_zipIdx_iff_getElem?.2 q, by
      simp only [ec, es]; exact List.mem_map.2 ⟨i, List.mem_range.2 l, rfl⟩⟩)
    have at_ : port ports p = b := by rw [port, List.getD_eq_getElem?_getD, q, Option.getD_some]
    simp only [Term.op, Bit.at, Place.bits, y.2, at_, Port.word, ec, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem l, Option.getD_some,
      Option.toList_some, List.any_cons, List.any_nil, Bool.or_false, x, y.1] at this
    cases a : e.at t <;> simp only [a, if_true, Bool.false_eq_true, if_false, Module.End.mul_apply] at this ⊢
    · rw [one_smul]; simpa using this
    · rw [neg_one_smul]; simpa using this
  · cases m

theorem Cond.mask_right {e : Cond} {m : ℕ} (h : e.mask = some m) : e = .sum m := by cases e <;> simp_all [Cond.mask]
/-- Conditions on what goes in are about the first results. -/
theorem Term.cond_low {ports : List (Port n)} {r : Record} (low : ∀ q ∈ ports, ∀ e ∈ q.bits, ∃ m < 2 ^ r.length, e = .sum m) (u : Record) (t : Term) :
    (t.cond ports).at (u ++ r) = (t.cond ports).at r := by
  have bit : ∀ e : Bit, e.at ports (u ++ r) = e.at ports r := by
    intro e; induction e with
    | is p =>
      have each : ∀ e ∈ p.bits ports, e.at (u ++ r) = e.at r := by
        have part : ∀ i, ∀ e ∈ (port ports i).bits, e.at (u ++ r) = e.at r := by
          intro i e m
          rw [port, List.getD_eq_getElem?_getD] at m
          cases k : ports[i]? with
          | none => rw [k] at m; simp at m
          | some q => rw [k] at m; obtain ⟨m, l, rfl⟩ := low q (List.mem_of_getElem? k) e m; exact value_early l u
        cases p with
        | all i => exact part i
        | part i j => intro e m; exact part i e (List.mem_of_getElem? (Option.mem_toList.1 m))
      rw [Bit.at, Bit.at, Bool.eq_iff_iff, List.any_eq_true, List.any_eq_true]
      exact exists_congr fun e => and_congr_right fun m => by rw [each e m]
    | const b => rfl
    | not e h => simp only [Bit.at, h]
    | _ e f h k => simp only [Bit.at, h, k]
  induction t with
  | neg t h => exact h
  | mul s t h k => simp only [cond, Cond.at, h, k]
  | sign e => simp only [cond, Bit.cond_right, bit]
  | _ => simp only [cond, Cond.at, value_zero]

namespace Program
/-- The circuit after the measurements of the checks that go in with a sign -/
def whole (p : Program n) : Circuit n := measured ((LogicalQ.signs p.inputs).map (·.1)) p.circuit
/-- The number of bits that go in and are the sign of no check.  They come before all others. -/
def free (p : Program n) : ℕ := p.known - (LogicalQ.signs p.inputs).length
/-- The last bits that go in are the signs of the checks, in the same order, and no left side changes these checks. -/
def fits (p : Program n) (spec : List (Term × Term)) : Bool :=
  Nat.ble (LogicalQ.signs p.inputs).length p.known &&
  (LogicalQ.signs p.inputs).map (·.2.bind Cond.mask) = (List.range (LogicalQ.signs p.inputs).length).map (fun i => some (2 ^ (p.free + i))) &&
  (p.inputs.all fun q => q.bits.all fun e => e.mask.any (· < 2 ^ p.known)) &&
  spec.all fun f => (LogicalQ.signs p.inputs).all fun s => s.1.comm (f.1.word p.inputs)

/-- The number of results at the end, with the bits that go in -/
def size (p : Program n) : ℕ := p.known + p.circuit.size
/-- A line of the specification as a flow: what is measured before, and what is measured afterwards.  If bits go in, they can change the sign
of the left side, and then this is a part of the right side. -/
def turn (p : Program n) (f : Term × Term) : Bool := (f.1.cond p.inputs).at []
def sign (p : Program n) (f : Term × Term) : Cond := if p.known = 0 then f.2.cond p.outputs else
  .xor (f.2.cond p.outputs) (if p.turn f then .not (f.1.cond p.inputs) else f.1.cond p.inputs)
def before (p : Program n) (f : Term × Term) : Word n := (f.1.word p.inputs).sg (p.turn f)
def after (p : Program n) (f : Term × Term) : Assertion n :=
  let w := f.2.word p.outputs
  .branch p.size (p.sign f) (.is w.neg 0) (.is w 0)

theorem before_one (p : Program n) (t : Term) : p.before (.one, t) = .one := by
  simp [before, turn, Term.word, Term.cond, Cond.at, value_zero, Word.sg]
/-- After the circuit, this is the operator of the right side, with the sign of the line. -/
theorem after_at {p : Program n} (f : Term × Term) {t : Record} (l : t.length = p.size) :
    (p.after f).at t = .is ((f.2.word p.outputs).pauli.sg ((p.sign f).at t)) := by
  rw [after, Assertion.at_branch _ l]
  simp only [Assertion.at, value_zero, Pauli.sg, Bool.false_eq_true, if_false]
  split <;> simp [Word.pauli_neg]

/-- The number of results after the circuit -/
theorem size_right {p : Program n} {spec : List (Term × Term)} (fits : p.fits spec = true) {s t : Record} {K : Oper n} (l : s.length = p.free)
    (r : Run p.whole.prog s t K) : t.length = p.size := by
  simp only [Program.fits, Bool.and_eq_true] at fits
  have := Circuit.size_right _ r
  have number := Nat.le_of_ble_eq_true fits.1.1.1
  rw [whole, measured_size, List.length_map, l, free] at this; rw [this, size]; omega

/-- **It is enough to prove the flows**: one for every check in `W`, one for every check with a sign, and one for every line of the
specification.  `S` are some checks of the inputs, and all checks of the outputs that are 1 are products of those in `W`. -/
theorem meets_whole {p : Program n} {spec : List (Term × Term)} {S W : List (Word n)} {products : List ℕ} {c : Circuit n} {k : ℕ}
    (whole : p.whole = c) (free : p.free = k) (fits : p.fits spec = true) (given : S.Sublist (unsigned p.inputs))
    (wanted : unsigned p.outputs = products.map (.span W)) (blocks : ∀ s ∈ W, On S c .one (.is s 0) k)
    (flows : ∀ f ∈ spec, On S c (p.before f) (p.after f) k) (signs : ∀ s ∈ signed p.outputs, On S c .one (p.after (.one, s)) k) :
    p.Meets spec := by
  subst whole free
  have size {s t : Record} {K : Oper n} := size_right (s := s) (t := t) (K := K) fits
  simp only [Program.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
  obtain ⟨⟨⟨number, order⟩, low⟩, com⟩ := fits
  have number := Nat.le_of_ble_eq_true number
  intro r len ψ h' t K run
  have h := (checks_iff _ _ _).1 h'
  have hS : ∀ s ∈ S, s.pauli.op ψ = ψ := fun s m => h.1 s (given.subset m)
  have begin : (r.drop (LogicalQ.signs p.inputs).length).length = p.free := by rw [List.length_drop, len, Program.free]
  -- the measurements before the circuit
  obtain ⟨K', q, same⟩ := run_measured run ((LogicalQ.signs p.inputs).map (·.1)) (s := r.drop (LogicalQ.signs p.inputs).length)
    (by rw [List.length_map]) (by rw [List.length_map, begin, len, Program.free]; omega)
  have size : t.length = p.size := size begin q
  have signs_ : ∀ i (k : i < (LogicalQ.signs p.inputs).length),
      (if value (2 ^ (p.free + i)) r then -1 else 1 : ℂ) • (LogicalQ.signs p.inputs)[i].1.pauli.op ψ = ψ := by
    intro i k
    have e : (LogicalQ.signs p.inputs)[i].2.bind Cond.mask = some (2 ^ (p.free + i)) := by
      have := congrArg (·[i]?) order
      simpa [List.getElem?_eq_getElem k, List.getElem?_range k] using this
    obtain ⟨c, a, b⟩ := Option.bind_eq_some_iff.1 e
    have := signs_right (t := r) h.2 (w := (LogicalQ.signs p.inputs)[i].1) (e := c) (by rw [← a]; exact List.getElem_mem k)
    rwa [Cond.mask_right b] at this
  have keep : ∀ A : Word n, (∀ s ∈ LogicalQ.signs p.inputs, s.1.comm A = true) → K' (A.pauli.op ψ) = K (A.pauli.op ψ) := fun A c =>
    same _ fun i k => by
      have k : i < (LogicalQ.signs p.inputs).length := by simpa using k
      have x := op_comm (p := (LogicalQ.signs p.inputs)[i].1.pauli) (q := A.pauli)
      rw [Word.pauli_comm, if_pos (c _ (List.getElem_mem k))] at x
      have x := congrArg (· ψ) x
      simp only [Module.End.mul_apply] at x
      rw [List.getElem_map, begin, x, ← map_smul, signs_ i k]
  have one : K' ψ = K ψ := by
    have := keep .one fun s _ => by rw [← Word.pauli_comm, Word.pauli_one]; simp [Pauli.comm, Pauli.one]
    rwa [Word.pauli_one, op_one] at this
  refine ⟨(checks_iff _ _ _).2 ⟨?_, fun s m => ?_⟩, fun f m => ?_⟩
  · rw [wanted]; intro s m
    obtain ⟨u, -, rfl⟩ := List.mem_map.1 m
    refine span_one (fun s m => ?_) u
    obtain ⟨b, e, k⟩ := blocks s m _ begin ψ hS t K' q
    simp only [Assertion.at, value_zero, Pauli.sg, Bool.false_eq_true, if_false, Want.is.injEq] at e
    rw [Word.pauli_one, op_one, Module.End.one_apply, one] at k
    rw [e, k]
  · obtain ⟨b, e, k⟩ := signs s m _ begin ψ hS t K' q
    rw [Word.pauli_one, op_one, Module.End.one_apply, one] at k
    rw [after_at _ size, Want.is.injEq] at e
    have none : (p.sign (.one, s)).at t = (s.cond p.outputs).at t := by
      unfold sign turn; split
      · rfl
      · simp [Term.cond, Cond.at, value_zero]
    rw [Term.word_right, ← none, e, k]
  · obtain ⟨b, e, k⟩ := flows f m _ begin ψ hS t K' q
    rw [after_at _ size, Want.is.injEq] at e
    have c : ∀ s ∈ LogicalQ.signs p.inputs, s.1.comm (p.before f) = true := fun s i => by
      rw [← Word.pauli_comm, before, Word.pauli_sg, Pauli.comm_sg, Word.pauli_comm]
      exact List.all_eq_true.1 (List.all_eq_true.1 com f m) s i
    rw [one, keep _ c, ← e, before, Word.pauli_sg] at k
    rw [Term.word_right, Term.word_right]
    obtain ⟨u, rfl⟩ := run_more run
    by_cases z : p.known = 0
    · obtain rfl : r = [] := List.eq_nil_of_length_eq_zero (len.trans z)
      simpa only [sign, turn, z, if_true] using k
    · have low : ∀ q ∈ p.inputs, ∀ e ∈ q.bits, ∃ m < 2 ^ r.length, e = .sum m := fun q i e j => by
        have := List.all_eq_true.1 (List.all_eq_true.1 low q i) e j
        obtain ⟨m, a, b⟩ := (Option.any_eq_true ..).1 this
        exact ⟨m, by rw [len]; exact of_decide_eq_true b, Cond.mask_right a⟩
      have both : (p.sign f).at (u ++ r) = ((f.2.cond p.outputs).at (u ++ r) ^^ ((f.1.cond p.inputs).at r ^^ p.turn f)) := by
        rw [sign, if_neg z, Cond.at]
        cases p.turn f <;> simp [Cond.at, Term.cond_low low u]
      rw [both] at k
      simp only [Pauli.op_sg, LinearMap.smul_apply, map_smul] at k ⊢
      generalize p.turn f = a at k
      generalize (f.1.cond p.inputs).at r = b at k ⊢
      generalize (f.2.cond p.outputs).at (u ++ r) = c at k ⊢
      cases a <;> cases b <;> cases c <;> simpa [neg_eq_iff_eq_neg] using k

/-- The same for a program in which no bits go in: then nothing comes before the circuit.  Without a block `q : Five[s]` there are no `signs`. -/
theorem meets {p : Program n} {spec : List (Term × Term)} {S W : List (Word n)} {products : List ℕ} (given : S.Sublist (unsigned p.inputs))
    (wanted : unsigned p.outputs = products.map (.span W)) (blocks : ∀ s ∈ W, On S p.circuit .one (.is s 0))
    (flows : ∀ f ∈ spec, On S p.circuit (p.before f) (p.after f))
    (signs : ∀ s ∈ signed p.outputs, On S p.circuit .one (p.after (.one, s)) := by nofun) (none : p.known = 0 := by rfl)
    (none' : LogicalQ.signs p.inputs = [] := by rfl) (none'' : p.inputs.all (·.bits.isEmpty) = true := by rfl) : p.Meets spec := by
  have whole : p.whole = p.circuit := by rw [Program.whole, none']; rfl
  have free : p.free = 0 := by rw [Program.free, none, Nat.zero_sub]
  refine meets_whole whole free ?_ given wanted blocks flows signs
  simp only [Program.fits, none', none, Bool.and_eq_true, List.all_eq_true]
  refine ⟨⟨⟨rfl, by simp⟩, fun q m e k => ?_⟩, by simp⟩
  have := List.all_eq_true.1 none'' q m
  rw [List.isEmpty_iff.1 this] at k; cases k
end Program
end LogicalQ
