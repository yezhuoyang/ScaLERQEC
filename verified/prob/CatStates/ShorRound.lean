import LogicalQ.Many
import LogicalQ.Text
/-!
# A round: the six checks, each with a cat state

Python writes this file: `python reproductions/cats.py`.
-/
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option linter.dupNamespace false
namespace LogicalQ.Checked.ShorRound
open Circuit
open scoped LogicalQ.Many
/-! ShorRound
ShorRound (q : Color(3)) : (q : Color(3), s : 𝔹^6)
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

def circuit : Circuit 31 :=
  (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#31, 0x0#31⟩ ;; .meas ⟨0, 0x100#31, 0x0#31⟩ ;; .meas ⟨0, 0x200#31, 0x0#31⟩ ;; .meas ⟨0, 0x400#31, 0x0#31⟩ ;; .skip) ;;
  (prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#31, 0x0#31⟩ ;; .meas ⟨0, 0x1000#31, 0x0#31⟩ ;; .meas ⟨0, 0x2000#31, 0x0#31⟩ ;; .meas ⟨0, 0x4000#31, 0x0#31⟩ ;; .skip) ;;
  (prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#31, 0x0#31⟩ ;; .meas ⟨0, 0x10000#31, 0x0#31⟩ ;; .meas ⟨0, 0x20000#31, 0x0#31⟩ ;; .meas ⟨0, 0x40000#31, 0x0#31⟩ ;; .skip) ;;
  (prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#31, 0x0#31⟩ ;; .meas ⟨0, 0x100000#31, 0x0#31⟩ ;; .meas ⟨0, 0x200000#31, 0x0#31⟩ ;; .meas ⟨0, 0x400000#31, 0x0#31⟩ ;; .skip) ;;
  (prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#31, 0x0#31⟩ ;; .meas ⟨0, 0x1000000#31, 0x0#31⟩ ;; .meas ⟨0, 0x2000000#31, 0x0#31⟩ ;; .meas ⟨0, 0x4000000#31, 0x0#31⟩ ;; .skip) ;;
  (prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#31, 0x0#31⟩ ;; .meas ⟨0, 0x10000000#31, 0x0#31⟩ ;; .meas ⟨0, 0x20000000#31, 0x0#31⟩ ;; .meas ⟨0, 0x40000000#31, 0x0#31⟩ ;; .skip) ;;
  .skip

-- This circuit is the one that people get.
#guard circuit.reads [(4, "catZ_m[0]"), (5, "catZ_m[1]"), (6, "catZ_m[2]"), (7, "catZ_m[3]"), (12, "result12"), (13, "result13"), (14, "result14"), (15, "result15"), (20, "result20"), (21, "result21"), (22, "result22"), (23, "result23"), (28, "catX_m[0]"), (29, "catX_m[1]"), (30, "catX_m[2]"), (31, "catX_m[3]"), (36, "result36"), (37, "result37"), (38, "result38"), (39, "result39"), (44, "result44"), (45, "result45"), (46, "result46"), (47, "result47")] [
  "R 7",
  "R 8",
  "H 8",
  "R 9",
  "H 9",
  "R 10",
  "H 10",
  "CX 8 7",
  "CX 9 7",
  "CX 10 7",
  "H 7",
  "H 8",
  "H 9",
  "H 10",
  "CZ 7 0",
  "CZ 8 1",
  "CZ 9 3",
  "CZ 10 5",
  "catZ_m[0] = MX 7",
  "catZ_m[1] = MX 8",
  "catZ_m[2] = MX 9",
  "catZ_m[3] = MX 10",
  "R 11",
  "R 12",
  "H 12",
  "R 13",
  "H 13",
  "R 14",
  "H 14",
  "CX 12 11",
  "CX 13 11",
  "CX 14 11",
  "H 11",
  "H 12",
  "H 13",
  "H 14",
  "CZ 11 1",
  "CZ 12 2",
  "CZ 13 3",
  "CZ 14 4",
  "result12 = MX 11",
  "result13 = MX 12",
  "result14 = MX 13",
  "result15 = MX 14",
  "R 15",
  "R 16",
  "H 16",
  "R 17",
  "H 17",
  "R 18",
  "H 18",
  "CX 16 15",
  "CX 17 15",
  "CX 18 15",
  "H 15",
  "H 16",
  "H 17",
  "H 18",
  "CZ 15 3",
  "CZ 16 4",
  "CZ 17 5",
  "CZ 18 6",
  "result20 = MX 15",
  "result21 = MX 16",
  "result22 = MX 17",
  "result23 = MX 18",
  "R 19",
  "R 20",
  "H 20",
  "R 21",
  "H 21",
  "R 22",
  "H 22",
  "CX 20 19",
  "CX 21 19",
  "CX 22 19",
  "H 19",
  "H 20",
  "H 21",
  "H 22",
  "CX 19 0",
  "CX 20 1",
  "CX 21 3",
  "CX 22 5",
  "catX_m[0] = MX 19",
  "catX_m[1] = MX 20",
  "catX_m[2] = MX 21",
  "catX_m[3] = MX 22",
  "R 23",
  "R 24",
  "H 24",
  "R 25",
  "H 25",
  "R 26",
  "H 26",
  "CX 24 23",
  "CX 25 23",
  "CX 26 23",
  "H 23",
  "H 24",
  "H 25",
  "H 26",
  "CX 23 1",
  "CX 24 2",
  "CX 25 3",
  "CX 26 4",
  "result36 = MX 23",
  "result37 = MX 24",
  "result38 = MX 25",
  "result39 = MX 26",
  "R 27",
  "R 28",
  "H 28",
  "R 29",
  "H 29",
  "R 30",
  "H 30",
  "CX 28 27",
  "CX 29 27",
  "CX 30 27",
  "H 27",
  "H 28",
  "H 29",
  "H 30",
  "CX 27 3",
  "CX 28 4",
  "CX 29 5",
  "CX 30 6",
  "result44 = MX 27",
  "result45 = MX 28",
  "result46 = MX 29",
  "result47 = MX 30"]

/-- The circuit, and what its names are. -/
def program : Program 31 where
  circuit := circuit
  inputs := [{ name := "q", qubits := [0, 1, 2, 3, 4, 5, 6], code := some code1 }]
  outputs := [{ name := "q", qubits := [0, 1, 2, 3, 4, 5, 6], code := some code1 },
    { name := "s", bits := [(.sum 0b1111000000000000000000000000000000000000), (.sum 0b11110000000000000000000000000000), (.sum 0b111100000000000000000000000000000000000000000000), (.sum 0b1111000000000000), (.sum 0b11110000), (.sum 0b111100000000000000000000)] }]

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
#guard program.names [(4, "catZ_m[0]"), (5, "catZ_m[1]"), (6, "catZ_m[2]"), (7, "catZ_m[3]"), (12, "result12"), (13, "result13"), (14, "result14"), (15, "result15"), (20, "result20"), (21, "result21"), (22, "result22"), (23, "result23"), (28, "catX_m[0]"), (29, "catX_m[1]"), (30, "catX_m[2]"), (31, "catX_m[3]"), (36, "result36"), (37, "result37"), (38, "result38"), (39, "result39"), (44, "result44"), (45, "result45"), (46, "result46"), (47, "result47")] ["q : Color(3) = 0, 1, 2, 3, 4, 5, 6"] ["q : Color(3) = 0, 1, 2, 3, 4, 5, 6", "s = result36 ^ result37 ^ result38 ^ result39, catX_m[0] ^ catX_m[1] ^ catX_m[2] ^ catX_m[3], result44 ^ result45 ^ result46 ^ result47, result12 ^ result13 ^ result14 ^ result15, catZ_m[0] ^ catZ_m[1] ^ catZ_m[2] ^ catZ_m[3], result20 ^ result21 ^ result22 ^ result23"]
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
def given : List (Word 31) := [
  ⟨0, 0x1e#31, 0x0#31⟩,
  ⟨0, 0x2b#31, 0x0#31⟩,
  ⟨0, 0x78#31, 0x0#31⟩,
  ⟨0, 0x0#31, 0x1e#31⟩,
  ⟨0, 0x0#31, 0x2b#31⟩,
  ⟨0, 0x0#31, 0x78#31⟩]

/-- Checks of the blocks at the end. All others are products of these. -/
def wanted : List (Word 31) := [
  ⟨0, 0x1e#31, 0x0#31⟩,
  ⟨0, 0x2b#31, 0x0#31⟩,
  ⟨0, 0x78#31, 0x0#31⟩,
  ⟨0, 0x0#31, 0x1e#31⟩,
  ⟨0, 0x0#31, 0x2b#31⟩,
  ⟨0, 0x0#31, 0x78#31⟩]

/-- The circuit again, with a list of qubits beside every operator -/
def plan : Many.Plan 31 :=
  (.step (.prepare 7) ;> .step (.prepare 8) ;> .step (.one .H 8) ;> .step (.prepare 9) ;> .step (.one .H 9) ;> .step (.prepare 10) ;> .step (.one .H 10) ;> .step (.two .CX 8 7) ;> .step (.two .CX 9 7) ;> .step (.two .CX 10 7) ;> .step (.one .H 7) ;> .step (.one .H 8) ;> .step (.one .H 9) ;> .step (.one .H 10) ;> .step (.two .CZ 7 0) ;> .step (.two .CZ 8 1) ;> .step (.two .CZ 9 3) ;> .step (.two .CZ 10 5) ;> .step (.meas ⟨0, 0x80#31, 0x0#31⟩ ⟨false, false, [7], []⟩) ;> .step (.meas ⟨0, 0x100#31, 0x0#31⟩ ⟨false, false, [8], []⟩) ;> .step (.meas ⟨0, 0x200#31, 0x0#31⟩ ⟨false, false, [9], []⟩) ;> .step (.meas ⟨0, 0x400#31, 0x0#31⟩ ⟨false, false, [10], []⟩) ;> .skip) ;>
  (.step (.prepare 11) ;> .step (.prepare 12) ;> .step (.one .H 12) ;> .step (.prepare 13) ;> .step (.one .H 13) ;> .step (.prepare 14) ;> .step (.one .H 14) ;> .step (.two .CX 12 11) ;> .step (.two .CX 13 11) ;> .step (.two .CX 14 11) ;> .step (.one .H 11) ;> .step (.one .H 12) ;> .step (.one .H 13) ;> .step (.one .H 14) ;> .step (.two .CZ 11 1) ;> .step (.two .CZ 12 2) ;> .step (.two .CZ 13 3) ;> .step (.two .CZ 14 4) ;> .step (.meas ⟨0, 0x800#31, 0x0#31⟩ ⟨false, false, [11], []⟩) ;> .step (.meas ⟨0, 0x1000#31, 0x0#31⟩ ⟨false, false, [12], []⟩) ;> .step (.meas ⟨0, 0x2000#31, 0x0#31⟩ ⟨false, false, [13], []⟩) ;> .step (.meas ⟨0, 0x4000#31, 0x0#31⟩ ⟨false, false, [14], []⟩) ;> .skip) ;>
  (.step (.prepare 15) ;> .step (.prepare 16) ;> .step (.one .H 16) ;> .step (.prepare 17) ;> .step (.one .H 17) ;> .step (.prepare 18) ;> .step (.one .H 18) ;> .step (.two .CX 16 15) ;> .step (.two .CX 17 15) ;> .step (.two .CX 18 15) ;> .step (.one .H 15) ;> .step (.one .H 16) ;> .step (.one .H 17) ;> .step (.one .H 18) ;> .step (.two .CZ 15 3) ;> .step (.two .CZ 16 4) ;> .step (.two .CZ 17 5) ;> .step (.two .CZ 18 6) ;> .step (.meas ⟨0, 0x8000#31, 0x0#31⟩ ⟨false, false, [15], []⟩) ;> .step (.meas ⟨0, 0x10000#31, 0x0#31⟩ ⟨false, false, [16], []⟩) ;> .step (.meas ⟨0, 0x20000#31, 0x0#31⟩ ⟨false, false, [17], []⟩) ;> .step (.meas ⟨0, 0x40000#31, 0x0#31⟩ ⟨false, false, [18], []⟩) ;> .skip) ;>
  (.step (.prepare 19) ;> .step (.prepare 20) ;> .step (.one .H 20) ;> .step (.prepare 21) ;> .step (.one .H 21) ;> .step (.prepare 22) ;> .step (.one .H 22) ;> .step (.two .CX 20 19) ;> .step (.two .CX 21 19) ;> .step (.two .CX 22 19) ;> .step (.one .H 19) ;> .step (.one .H 20) ;> .step (.one .H 21) ;> .step (.one .H 22) ;> .step (.two .CX 19 0) ;> .step (.two .CX 20 1) ;> .step (.two .CX 21 3) ;> .step (.two .CX 22 5) ;> .step (.meas ⟨0, 0x80000#31, 0x0#31⟩ ⟨false, false, [19], []⟩) ;> .step (.meas ⟨0, 0x100000#31, 0x0#31⟩ ⟨false, false, [20], []⟩) ;> .step (.meas ⟨0, 0x200000#31, 0x0#31⟩ ⟨false, false, [21], []⟩) ;> .step (.meas ⟨0, 0x400000#31, 0x0#31⟩ ⟨false, false, [22], []⟩) ;> .skip) ;>
  (.step (.prepare 23) ;> .step (.prepare 24) ;> .step (.one .H 24) ;> .step (.prepare 25) ;> .step (.one .H 25) ;> .step (.prepare 26) ;> .step (.one .H 26) ;> .step (.two .CX 24 23) ;> .step (.two .CX 25 23) ;> .step (.two .CX 26 23) ;> .step (.one .H 23) ;> .step (.one .H 24) ;> .step (.one .H 25) ;> .step (.one .H 26) ;> .step (.two .CX 23 1) ;> .step (.two .CX 24 2) ;> .step (.two .CX 25 3) ;> .step (.two .CX 26 4) ;> .step (.meas ⟨0, 0x800000#31, 0x0#31⟩ ⟨false, false, [23], []⟩) ;> .step (.meas ⟨0, 0x1000000#31, 0x0#31⟩ ⟨false, false, [24], []⟩) ;> .step (.meas ⟨0, 0x2000000#31, 0x0#31⟩ ⟨false, false, [25], []⟩) ;> .step (.meas ⟨0, 0x4000000#31, 0x0#31⟩ ⟨false, false, [26], []⟩) ;> .skip) ;>
  (.step (.prepare 27) ;> .step (.prepare 28) ;> .step (.one .H 28) ;> .step (.prepare 29) ;> .step (.one .H 29) ;> .step (.prepare 30) ;> .step (.one .H 30) ;> .step (.two .CX 28 27) ;> .step (.two .CX 29 27) ;> .step (.two .CX 30 27) ;> .step (.one .H 27) ;> .step (.one .H 28) ;> .step (.one .H 29) ;> .step (.one .H 30) ;> .step (.two .CX 27 3) ;> .step (.two .CX 28 4) ;> .step (.two .CX 29 5) ;> .step (.two .CX 30 6) ;> .step (.meas ⟨0, 0x8000000#31, 0x0#31⟩ ⟨false, false, [27], []⟩) ;> .step (.meas ⟨0, 0x10000000#31, 0x0#31⟩ ⟨false, false, [28], []⟩) ;> .step (.meas ⟨0, 0x20000000#31, 0x0#31⟩ ⟨false, false, [29], []⟩) ;> .step (.meas ⟨0, 0x40000000#31, 0x0#31⟩ ⟨false, false, [30], []⟩) ;> .skip) ;>
  .skip

/-- The first qubit of each block that goes in, if the others follow it, and the same for those that come out -/
def first : List (Option ℕ) := [some 0]
def last : List (Option ℕ) := [some 0, none]
/-- What is before the circuit, what is after it, and the results that change the sign: first the checks of the blocks at the
end, and then the specification -/
def lines : List (Many.Line 31) := [
  ⟨⟨0, 0x1e#31, 0x0#31⟩, ⟨0, 0x1e#31, 0x0#31⟩, 0x0⟩,
  ⟨⟨0, 0x2b#31, 0x0#31⟩, ⟨0, 0x2b#31, 0x0#31⟩, 0x0⟩,
  ⟨⟨0, 0x78#31, 0x0#31⟩, ⟨0, 0x78#31, 0x0#31⟩, 0x0⟩,
  ⟨⟨0, 0x0#31, 0x1e#31⟩, ⟨0, 0x0#31, 0x1e#31⟩, 0x0⟩,
  ⟨⟨0, 0x0#31, 0x2b#31⟩, ⟨0, 0x0#31, 0x2b#31⟩, 0x0⟩,
  ⟨⟨0, 0x0#31, 0x78#31⟩, ⟨0, 0x0#31, 0x78#31⟩, 0x0⟩,
  ⟨⟨0, 0x7#31, 0x0#31⟩, ⟨0, 0x7#31, 0x0#31⟩, 0x0⟩,
  ⟨⟨0, 0x0#31, 0x7#31⟩, ⟨0, 0x0#31, 0x7#31⟩, 0x0⟩,
  ⟨⟨0, 0x1e#31, 0x0#31⟩, ⟨0, 0x0#31, 0x0#31⟩, 0xf000000000⟩,
  ⟨⟨0, 0x2b#31, 0x0#31⟩, ⟨0, 0x0#31, 0x0#31⟩, 0xf0000000⟩,
  ⟨⟨0, 0x78#31, 0x0#31⟩, ⟨0, 0x0#31, 0x0#31⟩, 0xf00000000000⟩,
  ⟨⟨0, 0x0#31, 0x1e#31⟩, ⟨0, 0x0#31, 0x0#31⟩, 0xf000⟩,
  ⟨⟨0, 0x0#31, 0x2b#31⟩, ⟨0, 0x0#31, 0x0#31⟩, 0xf0⟩,
  ⟨⟨0, 0x0#31, 0x78#31⟩, ⟨0, 0x0#31, 0x0#31⟩, 0xf00000⟩]
/-- Which checks of the input are used for each line -/
def used : List ℕ := [0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0]
/-- Every check of the blocks at the end, as a product of those in `wanted` -/
def products : List ℕ := [0x1, 0x2, 0x4, 0x8, 0x10, 0x20]

theorem same : Many.same_as plan.circuit program.whole = true := by decide +kernel
theorem agree : Many.agree (Many.goals 5 program (program.inputs.zip first) (program.outputs.zip last) given wanted spec) used lines = true := by
  decide +kernel
/-- The lines 1 to 14 go backwards through the circuit, all at once. -/
theorem part0 : Many.check plan 48 (Many.part 0 lines) = true := by decide +kernel

/-- **The program meets its specification.** -/
theorem meets : program.Meets spec :=
  Many.program (S := given) (W := wanted) (products := products) 5 rfl
    first last (Nat.le_of_ble_eq_true rfl) (Nat.le_of_ble_eq_true rfl)
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) same agree 48 1 (by decide +kernel) (Many.one_more Many.none_yet part0)

#print axioms meets
end LogicalQ.Checked.ShorRound
