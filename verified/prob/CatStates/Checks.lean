import LogicalQ.Block
import LogicalQ.Text
/-!
# The six checks without noise, after the last round

    q, s ← Checks(q)

Python writes the text up to `meets`: the program, its specification and the proof.  `on n` is the same circuit in a program with `n` qubits, and the block has the first seven of them.
-/
set_option maxRecDepth 100000
set_option linter.dupNamespace false
namespace LogicalQ.Checked.Checks
open Circuit
/-! Checks
Checks (q : Color(3)) : (q : Color(3), s : 𝔹^6)
       ⊨ X̄(q) ↦ X̄(q),
         Z̄(q) ↦ Z̄(q),
         S[i](q) ↦ (−1)^s[i] | i ∈ {0..5} -/

/-- Color(3) -/
def code1 : Rows where
  name := "Color(3)"
  k := 7
  S := [⟨0, 0x1e#7, 0x0#7⟩,
    ⟨0, 0x2b#7, 0x0#7⟩,
    ⟨0, 0x78#7, 0x0#7⟩,
    ⟨0, 0x0#7, 0x1e#7⟩,
    ⟨0, 0x0#7, 0x2b#7⟩,
    ⟨0, 0x0#7, 0x78#7⟩]
  X := [⟨0, 0x7#7, 0x0#7⟩]
  Z := [⟨0, 0x0#7, 0x7#7⟩]

def circuit : Circuit 7 :=
  .meas ⟨0, 0x1e#7, 0x0#7⟩ ;;
  .meas ⟨0, 0x2b#7, 0x0#7⟩ ;;
  .meas ⟨0, 0x78#7, 0x0#7⟩ ;;
  .meas ⟨0, 0x0#7, 0x1e#7⟩ ;;
  .meas ⟨0, 0x0#7, 0x2b#7⟩ ;;
  .meas ⟨0, 0x0#7, 0x78#7⟩ ;;
  .skip

-- This circuit is the one that people get.
#guard circuit.reads [(0, "s[0]"), (1, "s[1]"), (2, "s[2]"), (3, "s[3]"), (4, "s[4]"), (5, "s[5]")] [
  "s[0] = MPP X1*X2*X3*X4",
  "s[1] = MPP X0*X1*X3*X5",
  "s[2] = MPP X3*X4*X5*X6",
  "s[3] = MPP Z1*Z2*Z3*Z4",
  "s[4] = MPP Z0*Z1*Z3*Z5",
  "s[5] = MPP Z3*Z4*Z5*Z6"]

/-- The circuit, and what its names are. -/
def program : Program 7 where
  circuit := circuit
  inputs := [{ name := "q", qubits := [0, 1, 2, 3, 4, 5, 6], code := some code1 }]
  outputs := [{ name := "q", qubits := [0, 1, 2, 3, 4, 5, 6], code := some code1 },
    { name := "s", bits := [(.sum 0b1), (.sum 0b10), (.sum 0b100), (.sum 0b1000), (.sum 0b10000), (.sum 0b100000)] }]

-- The specification, part by part as it is written.
def line1 : Term × Term := ((.xbar none 0), (.xbar none 0))
def line2 : Term × Term := ((.zbar none 0), (.zbar none 0))
def line3 : Term × Term := ((.check 0 0), (.sign (.is (.part 1 0))))
def line4 : Term × Term := ((.check 1 0), (.sign (.is (.part 1 1))))
def line5 : Term × Term := ((.check 2 0), (.sign (.is (.part 1 2))))
def line6 : Term × Term := ((.check 3 0), (.sign (.is (.part 1 3))))
def line7 : Term × Term := ((.check 4 0), (.sign (.is (.part 1 4))))
def line8 : Term × Term := ((.check 5 0), (.sign (.is (.part 1 5))))
def spec : List (Term × Term) := [line1, line2, line3, line4, line5, line6, line7, line8]

-- Lean prints them. These are the names that people get, and the specification that they read.
#guard program.names [(0, "s[0]"), (1, "s[1]"), (2, "s[2]"), (3, "s[3]"), (4, "s[4]"), (5, "s[5]")] ["q : Color(3) = 0, 1, 2, 3, 4, 5, 6"] ["q : Color(3) = 0, 1, 2, 3, 4, 5, 6", "s = s[0], s[1], s[2], s[3], s[4], s[5]"]
#guard program.says spec = [
  "X̄(q) ↦ X̄(q)",
  "Z̄(q) ↦ Z̄(q)",
  "S[0](q) ↦ (−1)^s[0]",
  "S[1](q) ↦ (−1)^s[1]",
  "S[2](q) ↦ (−1)^s[2]",
  "S[3](q) ↦ (−1)^s[3]",
  "S[4](q) ↦ (−1)^s[4]",
  "S[5](q) ↦ (−1)^s[5]"]

/-- Checks of the blocks at the beginning. All others are products of these. -/
def given : List (Word 7) := [
  ⟨0, 0x1e#7, 0x0#7⟩,
  ⟨0, 0x2b#7, 0x0#7⟩,
  ⟨0, 0x78#7, 0x0#7⟩,
  ⟨0, 0x0#7, 0x1e#7⟩,
  ⟨0, 0x0#7, 0x2b#7⟩,
  ⟨0, 0x0#7, 0x78#7⟩]

/-- 1 ↦ IXXXXII(q) -/
theorem check1 : On given circuit .one (.is ⟨0, 0x1e#7, 0x0#7⟩ 0b0) :=
  .all <| H_short (A' := ⟨0, 0x1e#7, 0x0#7⟩) 0b1 (by decide +kernel) (by decide +kernel)

/-- 1 ↦ XXIXIXI(q) -/
theorem check2 : On given circuit .one (.is ⟨0, 0x2b#7, 0x0#7⟩ 0b0) :=
  .all <| H_short (A' := ⟨0, 0x2b#7, 0x0#7⟩) 0b10 (by decide +kernel) (by decide +kernel)

/-- 1 ↦ IIIXXXX(q) -/
theorem check3 : On given circuit .one (.is ⟨0, 0x78#7, 0x0#7⟩ 0b0) :=
  .all <| H_short (A' := ⟨0, 0x78#7, 0x0#7⟩) 0b100 (by decide +kernel) (by decide +kernel)

/-- 1 ↦ IZZZZII(q) -/
theorem check4 : On given circuit .one (.is ⟨0, 0x0#7, 0x1e#7⟩ 0b0) :=
  .all <| H_short (A' := ⟨0, 0x0#7, 0x1e#7⟩) 0b1000 (by decide +kernel) (by decide +kernel)

/-- 1 ↦ ZZIZIZI(q) -/
theorem check5 : On given circuit .one (.is ⟨0, 0x0#7, 0x2b#7⟩ 0b0) :=
  .all <| H_short (A' := ⟨0, 0x0#7, 0x2b#7⟩) 0b10000 (by decide +kernel) (by decide +kernel)

/-- 1 ↦ IIIZZZZ(q) -/
theorem check6 : On given circuit .one (.is ⟨0, 0x0#7, 0x78#7⟩ 0b0) :=
  .all <| H_short (A' := ⟨0, 0x0#7, 0x78#7⟩) 0b100000 (by decide +kernel) (by decide +kernel)

def flow1_lines : Derivation 7 :=
  -- { XXXIIII(q) }  s[0] ← M(S[0](q))
  H_meas (.is ⟨0, 0x7#7, 0x0#7⟩ 0b0) ⟨0, 0x1e#7, 0x0#7⟩ <|
  -- { XXXIIII(q) }  s[1] ← M(S[1](q))
  H_meas (.is ⟨0, 0x7#7, 0x0#7⟩ 0b0) ⟨0, 0x2b#7, 0x0#7⟩ <|
  -- { XXXIIII(q) }  s[2] ← M(S[2](q))
  H_meas (.is ⟨0, 0x7#7, 0x0#7⟩ 0b0) ⟨0, 0x78#7, 0x0#7⟩ <|
  -- { XXXIIII(q) }  s[3] ← M(S[3](q))
  H_meas (.is ⟨0, 0x7#7, 0x0#7⟩ 0b0) ⟨0, 0x0#7, 0x1e#7⟩ <|
  -- { XXXIIII(q) }  s[4] ← M(S[4](q))
  H_meas (.is ⟨0, 0x7#7, 0x0#7⟩ 0b0) ⟨0, 0x0#7, 0x2b#7⟩ <|
  -- { XXXIIII(q) }  s[5] ← M(S[5](q))
  H_meas (.is ⟨0, 0x7#7, 0x0#7⟩ 0b0) ⟨0, 0x0#7, 0x78#7⟩ <|
  .done

/-- XXXIIII(q) ↦ XXXIIII(q) -/
theorem flow1 : On given circuit (program.before line1) (program.after line1) :=
  .all <| H_lines flow1_lines (A' := ⟨0, 0x7#7, 0x0#7⟩) 0b0 (by decide +kernel) (by decide +kernel)

def flow2_lines : Derivation 7 :=
  -- { ZZZIIII(q) }  s[0] ← M(S[0](q))
  H_meas (.is ⟨0, 0x0#7, 0x7#7⟩ 0b0) ⟨0, 0x1e#7, 0x0#7⟩ <|
  -- { ZZZIIII(q) }  s[1] ← M(S[1](q))
  H_meas (.is ⟨0, 0x0#7, 0x7#7⟩ 0b0) ⟨0, 0x2b#7, 0x0#7⟩ <|
  -- { ZZZIIII(q) }  s[2] ← M(S[2](q))
  H_meas (.is ⟨0, 0x0#7, 0x7#7⟩ 0b0) ⟨0, 0x78#7, 0x0#7⟩ <|
  -- { ZZZIIII(q) }  s[3] ← M(S[3](q))
  H_meas (.is ⟨0, 0x0#7, 0x7#7⟩ 0b0) ⟨0, 0x0#7, 0x1e#7⟩ <|
  -- { ZZZIIII(q) }  s[4] ← M(S[4](q))
  H_meas (.is ⟨0, 0x0#7, 0x7#7⟩ 0b0) ⟨0, 0x0#7, 0x2b#7⟩ <|
  -- { ZZZIIII(q) }  s[5] ← M(S[5](q))
  H_meas (.is ⟨0, 0x0#7, 0x7#7⟩ 0b0) ⟨0, 0x0#7, 0x78#7⟩ <|
  .done

/-- ZZZIIII(q) ↦ ZZZIIII(q) -/
theorem flow2 : On given circuit (program.before line2) (program.after line2) :=
  .all <| H_lines flow2_lines (A' := ⟨0, 0x0#7, 0x7#7⟩) 0b0 (by decide +kernel) (by decide +kernel)

def flow3_lines : Derivation 7 :=
  -- { IXXXXII(q) }  s[0] ← M(S[0](q))
  H_meas (.is ⟨0, 0x1e#7, 0x0#7⟩ 0b0) ⟨0, 0x1e#7, 0x0#7⟩ <|
  -- { (−1)^s[0] }  s[1] ← M(S[1](q))
  H_meas (.is ⟨0, 0x0#7, 0x0#7⟩ 0b1) ⟨0, 0x2b#7, 0x0#7⟩ <|
  -- { (−1)^s[0] }  s[2] ← M(S[2](q))
  H_meas (.is ⟨0, 0x0#7, 0x0#7⟩ 0b1) ⟨0, 0x78#7, 0x0#7⟩ <|
  -- { (−1)^s[0] }  s[3] ← M(S[3](q))
  H_meas (.is ⟨0, 0x0#7, 0x0#7⟩ 0b1) ⟨0, 0x0#7, 0x1e#7⟩ <|
  -- { (−1)^s[0] }  s[4] ← M(S[4](q))
  H_meas (.is ⟨0, 0x0#7, 0x0#7⟩ 0b1) ⟨0, 0x0#7, 0x2b#7⟩ <|
  -- { (−1)^s[0] }  s[5] ← M(S[5](q))
  H_meas (.is ⟨0, 0x0#7, 0x0#7⟩ 0b1) ⟨0, 0x0#7, 0x78#7⟩ <|
  .done

/-- IXXXXII(q) ↦ (−1)^s[0] -/
theorem flow3 : On given circuit (program.before line3) (program.after line3) :=
  .all <| H_lines flow3_lines (A' := ⟨0, 0x1e#7, 0x0#7⟩) 0b0 (by decide +kernel) (by decide +kernel)

def flow4_lines : Derivation 7 :=
  -- { XXIXIXI(q) }  s[0] ← M(S[0](q))
  H_meas (.is ⟨0, 0x2b#7, 0x0#7⟩ 0b0) ⟨0, 0x1e#7, 0x0#7⟩ <|
  -- { XXIXIXI(q) }  s[1] ← M(S[1](q))
  H_meas (.is ⟨0, 0x2b#7, 0x0#7⟩ 0b0) ⟨0, 0x2b#7, 0x0#7⟩ <|
  -- { (−1)^s[1] }  s[2] ← M(S[2](q))
  H_meas (.is ⟨0, 0x0#7, 0x0#7⟩ 0b10) ⟨0, 0x78#7, 0x0#7⟩ <|
  -- { (−1)^s[1] }  s[3] ← M(S[3](q))
  H_meas (.is ⟨0, 0x0#7, 0x0#7⟩ 0b10) ⟨0, 0x0#7, 0x1e#7⟩ <|
  -- { (−1)^s[1] }  s[4] ← M(S[4](q))
  H_meas (.is ⟨0, 0x0#7, 0x0#7⟩ 0b10) ⟨0, 0x0#7, 0x2b#7⟩ <|
  -- { (−1)^s[1] }  s[5] ← M(S[5](q))
  H_meas (.is ⟨0, 0x0#7, 0x0#7⟩ 0b10) ⟨0, 0x0#7, 0x78#7⟩ <|
  .done

/-- XXIXIXI(q) ↦ (−1)^s[1] -/
theorem flow4 : On given circuit (program.before line4) (program.after line4) :=
  .all <| H_lines flow4_lines (A' := ⟨0, 0x2b#7, 0x0#7⟩) 0b0 (by decide +kernel) (by decide +kernel)

def flow5_lines : Derivation 7 :=
  -- { IIIXXXX(q) }  s[0] ← M(S[0](q))
  H_meas (.is ⟨0, 0x78#7, 0x0#7⟩ 0b0) ⟨0, 0x1e#7, 0x0#7⟩ <|
  -- { IIIXXXX(q) }  s[1] ← M(S[1](q))
  H_meas (.is ⟨0, 0x78#7, 0x0#7⟩ 0b0) ⟨0, 0x2b#7, 0x0#7⟩ <|
  -- { IIIXXXX(q) }  s[2] ← M(S[2](q))
  H_meas (.is ⟨0, 0x78#7, 0x0#7⟩ 0b0) ⟨0, 0x78#7, 0x0#7⟩ <|
  -- { (−1)^s[2] }  s[3] ← M(S[3](q))
  H_meas (.is ⟨0, 0x0#7, 0x0#7⟩ 0b100) ⟨0, 0x0#7, 0x1e#7⟩ <|
  -- { (−1)^s[2] }  s[4] ← M(S[4](q))
  H_meas (.is ⟨0, 0x0#7, 0x0#7⟩ 0b100) ⟨0, 0x0#7, 0x2b#7⟩ <|
  -- { (−1)^s[2] }  s[5] ← M(S[5](q))
  H_meas (.is ⟨0, 0x0#7, 0x0#7⟩ 0b100) ⟨0, 0x0#7, 0x78#7⟩ <|
  .done

/-- IIIXXXX(q) ↦ (−1)^s[2] -/
theorem flow5 : On given circuit (program.before line5) (program.after line5) :=
  .all <| H_lines flow5_lines (A' := ⟨0, 0x78#7, 0x0#7⟩) 0b0 (by decide +kernel) (by decide +kernel)

def flow6_lines : Derivation 7 :=
  -- { IZZZZII(q) }  s[0] ← M(S[0](q))
  H_meas (.is ⟨0, 0x0#7, 0x1e#7⟩ 0b0) ⟨0, 0x1e#7, 0x0#7⟩ <|
  -- { IZZZZII(q) }  s[1] ← M(S[1](q))
  H_meas (.is ⟨0, 0x0#7, 0x1e#7⟩ 0b0) ⟨0, 0x2b#7, 0x0#7⟩ <|
  -- { IZZZZII(q) }  s[2] ← M(S[2](q))
  H_meas (.is ⟨0, 0x0#7, 0x1e#7⟩ 0b0) ⟨0, 0x78#7, 0x0#7⟩ <|
  -- { IZZZZII(q) }  s[3] ← M(S[3](q))
  H_meas (.is ⟨0, 0x0#7, 0x1e#7⟩ 0b0) ⟨0, 0x0#7, 0x1e#7⟩ <|
  -- { (−1)^s[3] }  s[4] ← M(S[4](q))
  H_meas (.is ⟨0, 0x0#7, 0x0#7⟩ 0b1000) ⟨0, 0x0#7, 0x2b#7⟩ <|
  -- { (−1)^s[3] }  s[5] ← M(S[5](q))
  H_meas (.is ⟨0, 0x0#7, 0x0#7⟩ 0b1000) ⟨0, 0x0#7, 0x78#7⟩ <|
  .done

/-- IZZZZII(q) ↦ (−1)^s[3] -/
theorem flow6 : On given circuit (program.before line6) (program.after line6) :=
  .all <| H_lines flow6_lines (A' := ⟨0, 0x0#7, 0x1e#7⟩) 0b0 (by decide +kernel) (by decide +kernel)

def flow7_lines : Derivation 7 :=
  -- { ZZIZIZI(q) }  s[0] ← M(S[0](q))
  H_meas (.is ⟨0, 0x0#7, 0x2b#7⟩ 0b0) ⟨0, 0x1e#7, 0x0#7⟩ <|
  -- { ZZIZIZI(q) }  s[1] ← M(S[1](q))
  H_meas (.is ⟨0, 0x0#7, 0x2b#7⟩ 0b0) ⟨0, 0x2b#7, 0x0#7⟩ <|
  -- { ZZIZIZI(q) }  s[2] ← M(S[2](q))
  H_meas (.is ⟨0, 0x0#7, 0x2b#7⟩ 0b0) ⟨0, 0x78#7, 0x0#7⟩ <|
  -- { ZZIZIZI(q) }  s[3] ← M(S[3](q))
  H_meas (.is ⟨0, 0x0#7, 0x2b#7⟩ 0b0) ⟨0, 0x0#7, 0x1e#7⟩ <|
  -- { ZZIZIZI(q) }  s[4] ← M(S[4](q))
  H_meas (.is ⟨0, 0x0#7, 0x2b#7⟩ 0b0) ⟨0, 0x0#7, 0x2b#7⟩ <|
  -- { (−1)^s[4] }  s[5] ← M(S[5](q))
  H_meas (.is ⟨0, 0x0#7, 0x0#7⟩ 0b10000) ⟨0, 0x0#7, 0x78#7⟩ <|
  .done

/-- ZZIZIZI(q) ↦ (−1)^s[4] -/
theorem flow7 : On given circuit (program.before line7) (program.after line7) :=
  .all <| H_lines flow7_lines (A' := ⟨0, 0x0#7, 0x2b#7⟩) 0b0 (by decide +kernel) (by decide +kernel)

def flow8_lines : Derivation 7 :=
  -- { IIIZZZZ(q) }  s[0] ← M(S[0](q))
  H_meas (.is ⟨0, 0x0#7, 0x78#7⟩ 0b0) ⟨0, 0x1e#7, 0x0#7⟩ <|
  -- { IIIZZZZ(q) }  s[1] ← M(S[1](q))
  H_meas (.is ⟨0, 0x0#7, 0x78#7⟩ 0b0) ⟨0, 0x2b#7, 0x0#7⟩ <|
  -- { IIIZZZZ(q) }  s[2] ← M(S[2](q))
  H_meas (.is ⟨0, 0x0#7, 0x78#7⟩ 0b0) ⟨0, 0x78#7, 0x0#7⟩ <|
  -- { IIIZZZZ(q) }  s[3] ← M(S[3](q))
  H_meas (.is ⟨0, 0x0#7, 0x78#7⟩ 0b0) ⟨0, 0x0#7, 0x1e#7⟩ <|
  -- { IIIZZZZ(q) }  s[4] ← M(S[4](q))
  H_meas (.is ⟨0, 0x0#7, 0x78#7⟩ 0b0) ⟨0, 0x0#7, 0x2b#7⟩ <|
  -- { IIIZZZZ(q) }  s[5] ← M(S[5](q))
  H_meas (.is ⟨0, 0x0#7, 0x78#7⟩ 0b0) ⟨0, 0x0#7, 0x78#7⟩ <|
  .done

/-- IIIZZZZ(q) ↦ (−1)^s[5] -/
theorem flow8 : On given circuit (program.before line8) (program.after line8) :=
  .all <| H_lines flow8_lines (A' := ⟨0, 0x0#7, 0x78#7⟩) 0b0 (by decide +kernel) (by decide +kernel)

/-- Checks of the blocks at the end. All others are products of these. -/
def wanted : List (Word 7) := [
  ⟨0, 0x1e#7, 0x0#7⟩,
  ⟨0, 0x2b#7, 0x0#7⟩,
  ⟨0, 0x78#7, 0x0#7⟩,
  ⟨0, 0x0#7, 0x1e#7⟩,
  ⟨0, 0x0#7, 0x2b#7⟩,
  ⟨0, 0x0#7, 0x78#7⟩]

/-- **The program meets its specification.** -/
theorem meets : program.Meets spec :=
  Program.meets (S := given) (W := wanted) (products := [1, 2, 4, 8, 16, 32]) (by decide +kernel) (by decide +kernel)
    (List.forall_mem_cons.2 ⟨check1,
    List.forall_mem_cons.2 ⟨check2,
    List.forall_mem_cons.2 ⟨check3,
    List.forall_mem_cons.2 ⟨check4,
    List.forall_mem_cons.2 ⟨check5,
    List.forall_mem_cons.2 ⟨check6,
    List.forall_mem_nil _⟩⟩⟩⟩⟩⟩)
    (List.forall_mem_cons.2 ⟨flow1,
    List.forall_mem_cons.2 ⟨flow2,
    List.forall_mem_cons.2 ⟨flow3,
    List.forall_mem_cons.2 ⟨flow4,
    List.forall_mem_cons.2 ⟨flow5,
    List.forall_mem_cons.2 ⟨flow6,
    List.forall_mem_cons.2 ⟨flow7,
    List.forall_mem_cons.2 ⟨flow8,
    List.forall_mem_nil _⟩⟩⟩⟩⟩⟩⟩⟩)
    (List.forall_mem_nil _)

/-! ## In a longer program -/

/-- The same checks of the first seven of `n` qubits -/
def on (n : ℕ) : Circuit n :=
  .meas ⟨0, 0x1e#n, 0x0#n⟩ ;;
  .meas ⟨0, 0x2b#n, 0x0#n⟩ ;;
  .meas ⟨0, 0x78#n, 0x0#n⟩ ;;
  .meas ⟨0, 0x0#n, 0x1e#n⟩ ;;
  .meas ⟨0, 0x0#n, 0x2b#n⟩ ;;
  .meas ⟨0, 0x0#n, 0x78#n⟩ ;;
  .skip
theorem on_block : on 7 = circuit := rfl
/-- The results `s`: X checks first, then Z checks -/
def s : List Cond := (port program.outputs 1).bits
example : s = (List.range 6).map fun i => .sum (2 ^ i) := rfl
end LogicalQ.Checked.Checks
