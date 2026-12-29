import LogicalQ.Block
import LogicalQ.Experiment
/-!
# The smallest memory with an injected state

Three qubits with the checks `S[0] = ZZI` and `S[1] = IZZ`.  `q[0]` and `q[1]` begin in |0⟩, `q[2]` begins in |+⟩, and `X̄(q)` follows if `x` is 1.  So `S[0](q)` is 1 after
the preparation, and nothing is known about `S[1](q)`.  The last measurements read both.  This is `known := [0]` and `basis := [0, 1]`.
-/
set_option linter.dupNamespace false
namespace LogicalQ.InjectedExample
open Circuit

def Rep3 : Rows where
  name := "Rep3"
  k := 3
  S := [⟨0, 0x0#3, 0x3#3⟩, ⟨0, 0x0#3, 0x6#3⟩]
  X := [⟨0, 0x7#3, 0x0#3⟩]
  Z := [⟨0, 0x0#3, 0x1#3⟩]

/-- `a ← |0⟩ ; q ← Inject(a) ; X̄(q)^x`.  The bit `x` has the number 0, and the three preparations have the numbers 1, 2 and 3. -/
def start : Program 3 where
  circuit := prepare 0 ;; prepare 1 ;; prepare 2 ;; H 2 ;; fix (.back 3) ⟨0, 0x7#3, 0x0#3⟩ ;; .skip
  inputs := [{ name := "x", bits := [.sum 0b1] }]
  outputs := [{ name := "q", qubits := [0, 1, 2], code := some Rep3, signs := .any }]
  known := 1
/-- Both checks -/
def round : Program 3 where
  circuit := .meas ⟨0, 0x0#3, 0x3#3⟩ ;; .meas ⟨0, 0x0#3, 0x6#3⟩ ;; .skip
  inputs := [{ name := "q", qubits := [0, 1, 2], code := some Rep3, signs := .any }]
  outputs := [{ name := "q", qubits := [0, 1, 2], code := some Rep3, signs := .bits 1 }, { name := "s", bits := [.sum 0b1, .sum 0b10] }]
/-- All qubits, and the values of `Z̄` and of both checks -/
def finish : Program 3 where
  circuit := .meas ⟨0, 0x0#3, 0x1#3⟩ ;; .meas ⟨0, 0x0#3, 0x2#3⟩ ;; .meas ⟨0, 0x0#3, 0x4#3⟩ ;; .skip
  inputs := [{ name := "q", qubits := [0, 1, 2], code := some Rep3, signs := .any }]
  outputs := [{ name := "L", bits := [.sum 0b1] }, { name := "c", bits := [.sum 0b11, .sum 0b110] }]

def memory : Memory 3 where
  start
  round
  finish
  X := false
  logical := [none]
  basis := [0, 1]
  known := [0]
  compared := [0, 1]
  startTime := [some start.circuit]
  roundTime := [some round.circuit]
  finishTime := [some finish.circuit]
  between := true

/-! ## The text -/

/-- `L, s, e ← Memory(rounds)(x)` -/
def call (m : Memory 3) (rounds : ℕ) : Call 3 where
  returns := [⟨"L", none⟩, ⟨"s", none⟩, ⟨"e", none⟩]
  calls := s!"Memory({rounds})"
  takes := ["x"]
  program := .memory m rounds
#guard Experiment.memoryText (call memory 2) memory 2 = [
  "  q : Rep3, one logical qubit, prepared with Z̄(q) = (−1)^x and S[i](q) = 1 | i ∈ {0}",
  "  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {0..1}, i ∈ {0..1}",
  "  (−1)^L ≔ Z̄(q), measured at the end",
  "  (−1)^e[i] ≔ (−1)^s[1, i] · S[i](q), measured at the end | i ∈ {0..1}"]
#guard (memory.program 2).says (memory.spec 2) = [
  "(−1)^x ↦ (−1)^L",
  "1 ↦ (−1)^s[0, 0]",
  "1 ↦ (−1)^(s[0, 0] ⊕ s[1, 0])",
  "1 ↦ (−1)^(s[0, 1] ⊕ s[1, 1])",
  "1 ↦ (−1)^e[0]",
  "1 ↦ (−1)^e[1]"]

/-- If all qubits begin in |0⟩, both checks are known, `known` is not written, and the text does not have this part. -/
def plain : Memory 3 := { start, round, finish, X := false, logical := [none], basis := [0, 1], compared := [0, 1], startTime := [], roundTime := [], finishTime := [], between := true }
theorem plain_known : plain.known = plain.basis := rfl
#guard (Experiment.memoryText (call plain 2) plain 2).head? = some "  q : Rep3, one logical qubit, prepared with Z̄(q) = (−1)^x"

/-! ## The proof -/

/-- `{ (−1)^x } start { Z̄(q) }` and `{ 1 } start { S[0](q) }` -/
theorem begins : memory.start.Meets memory.begins :=
  Program.meets_whole (k := 1) (S := []) (W := []) (products := []) (c := measured [] start.circuit) (congrArg (measured · start.circuit) (by decide +kernel))
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) (List.forall_mem_nil _)
    (List.forall_mem_cons.2 ⟨.all <| H_short (A' := ⟨0, 0x0#3, 0x0#3⟩) 0b0 (by decide +kernel) (by decide +kernel),
    List.forall_mem_cons.2 ⟨.all <| H_short (A' := ⟨0, 0x0#3, 0x0#3⟩) 0b0 (by decide +kernel) (by decide +kernel), List.forall_mem_nil _⟩⟩)
    (List.forall_mem_nil _)
/-- `{ Z̄(q) } round { Z̄(q) }` and `{ S[i](q) } round { (−1)^s[i] }` -/
theorem keeps : memory.round.Meets memory.keeps :=
  Program.meets (S := []) (W := []) (products := []) (by decide +kernel) (by decide +kernel) (List.forall_mem_nil _)
    (List.forall_mem_cons.2 ⟨.all <| H_short (A' := ⟨0, 0x0#3, 0x1#3⟩) 0b0 (by decide +kernel) (by decide +kernel),
    List.forall_mem_cons.2 ⟨.all <| H_short (A' := ⟨0, 0x0#3, 0x3#3⟩) 0b0 (by decide +kernel) (by decide +kernel),
    List.forall_mem_cons.2 ⟨.all <| H_short (A' := ⟨0, 0x0#3, 0x6#3⟩) 0b0 (by decide +kernel) (by decide +kernel), List.forall_mem_nil _⟩⟩⟩)
    (List.forall_mem_cons.2 ⟨.all <| H_short (A' := ⟨0, 0x0#3, 0x0#3⟩) 0b0 (by decide +kernel) (by decide +kernel),
    List.forall_mem_cons.2 ⟨.all <| H_short (A' := ⟨0, 0x0#3, 0x0#3⟩) 0b0 (by decide +kernel) (by decide +kernel), List.forall_mem_nil _⟩⟩)
/-- `{ Z̄(q) } read out { (−1)^L }` and `{ S[i](q) } read out { (−1)^c[i] }` -/
theorem ends : memory.finish.Meets memory.ends :=
  Program.meets (S := []) (W := []) (products := []) (by decide +kernel) (by decide +kernel) (List.forall_mem_nil _)
    (List.forall_mem_cons.2 ⟨.all <| H_short (A' := ⟨0, 0x0#3, 0x1#3⟩) 0b0 (by decide +kernel) (by decide +kernel),
    List.forall_mem_cons.2 ⟨.all <| H_short (A' := ⟨0, 0x0#3, 0x3#3⟩) 0b0 (by decide +kernel) (by decide +kernel),
    List.forall_mem_cons.2 ⟨.all <| H_short (A' := ⟨0, 0x0#3, 0x6#3⟩) 0b0 (by decide +kernel) (by decide +kernel), List.forall_mem_nil _⟩⟩⟩)
    (List.forall_mem_nil _)
/-- **The memory with `n` rounds meets its specification, for every `n ≥ 1`.** -/
theorem meets (n : ℕ) (one : 0 < n) : (memory.program n).Meets (memory.spec n) :=
  Memory.meets begins keeps ends (by decide +kernel) one

/-! ## What is refused -/

/-- What H-short asks for `{ 1 } start { S[i](q) }` -/
def short (i : ℕ) : Bool :=
  let B := start.after (.one, .check i 0)
  Assertion.both (fun a b => a = b) (.is ⟨0, 0x0#3, 0x0#3⟩ 0) ((measured [] start.circuit).pull 1 (B.within [])) && B.definite
example : short 0 = true := by decide +kernel
/-- **`S[1](q)` has no value after the preparation**, because it has `Z(q[2])`, and `q[2]` begins in |+⟩. -/
theorem not_known : short 1 = false := by decide +kernel
/-- The code has no check with the number 2. -/
theorem not_there : { memory with known := [0, 2] }.fits = false := by decide +kernel
end LogicalQ.InjectedExample
