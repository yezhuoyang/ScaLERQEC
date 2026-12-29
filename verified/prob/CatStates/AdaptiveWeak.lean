import LogicalQ.CondSums
import LogicalQ.CounterText
import LogicalQ.Block
import LogicalQ.Text
/-!
# The weak rule: a second round if a check is violated

Python writes this file: `python reproductions/cats.py`.
-/
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option linter.dupNamespace false
namespace LogicalQ.Checked.AdaptiveWeak
open Circuit
/-! AdaptiveWeak
AdaptiveWeak (q : Color(3)) : (q : Color(3), u : 𝔹^6, rounds : ℕ)
             ⊨ X̄(q) ↦ X̄(q),
               Z̄(q) ↦ Z̄(q),
               S[i](q) ↦ (−1)^u[i] | i ∈ {0..5},
               1 ≤ rounds ≤ 2 -/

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

def circuit : Circuit 55 :=
  .skip ;;
  (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#55, 0x0#55⟩ ;; .meas ⟨0, 0x100#55, 0x0#55⟩ ;; .meas ⟨0, 0x200#55, 0x0#55⟩ ;; .meas ⟨0, 0x400#55, 0x0#55⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000#55, 0x0#55⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000#55, 0x0#55⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000#55, 0x0#55⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000#55, 0x0#55⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000#55, 0x0#55⟩ ;; .skip) ;;
  .skip ;;
  .ite (.or (.or (.or (.or (.or (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))) ((prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000#55, 0x0#55⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000#55, 0x0#55⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000#55, 0x0#55⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000000#55, 0x0#55⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000000#55, 0x0#55⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000000#55, 0x0#55⟩ ;; .skip) ;;
  .skip ;;
  .ite (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (.skip ;;
  .skip ;;
  .skip ;;
  .skip ;;
  .skip ;;
  .skip ;;
  .skip) (.skip ;;
  .skip ;;
  .skip ;;
  .skip ;;
  .skip ;;
  .skip ;;
  .skip) ;;
  .skip) (.skip ;;
  .skip ;;
  .skip ;;
  .skip ;;
  .skip ;;
  .skip ;;
  .skip) ;;
  .skip

-- This circuit is the one that people get.
#guard circuit.reads [(4, "shorRound_CatZ_m[0]"), (5, "shorRound_CatZ_m[1]"), (6, "shorRound_CatZ_m[2]"), (7, "shorRound_CatZ_m[3]"), (12, "result12"), (13, "result13"), (14, "result14"), (15, "result15"), (20, "result20"), (21, "result21"), (22, "result22"), (23, "result23"), (28, "shorRound_CatX_m[0]"), (29, "shorRound_CatX_m[1]"), (30, "shorRound_CatX_m[2]"), (31, "shorRound_CatX_m[3]"), (36, "result36"), (37, "result37"), (38, "result38"), (39, "result39"), (44, "result44"), (45, "result45"), (46, "result46"), (47, "result47"), (52, "result52"), (53, "result53"), (54, "result54"), (55, "result55"), (60, "result60"), (61, "result61"), (62, "result62"), (63, "result63"), (68, "result68"), (69, "result69"), (70, "result70"), (71, "result71"), (76, "result76"), (77, "result77"), (78, "result78"), (79, "result79"), (84, "result84"), (85, "result85"), (86, "result86"), (87, "result87"), (92, "result92"), (93, "result93"), (94, "result94"), (95, "result95")] [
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
  "shorRound_CatZ_m[0] = MX 7",
  "shorRound_CatZ_m[1] = MX 8",
  "shorRound_CatZ_m[2] = MX 9",
  "shorRound_CatZ_m[3] = MX 10",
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
  "shorRound_CatX_m[0] = MX 19",
  "shorRound_CatX_m[1] = MX 20",
  "shorRound_CatX_m[2] = MX 21",
  "shorRound_CatX_m[3] = MX 22",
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
  "result47 = MX 30",
  "IF (result36 ^ result37 ^ result38 ^ result39) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3]) | (result44 ^ result45 ^ result46 ^ result47) | (result12 ^ result13 ^ result14 ^ result15) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3]) | (result20 ^ result21 ^ result22 ^ result23) {",
  "    R 31",
  "    R 32",
  "    H 32",
  "    R 33",
  "    H 33",
  "    R 34",
  "    H 34",
  "    CX 32 31",
  "    CX 33 31",
  "    CX 34 31",
  "    H 31",
  "    H 32",
  "    H 33",
  "    H 34",
  "    CZ 31 0",
  "    CZ 32 1",
  "    CZ 33 3",
  "    CZ 34 5",
  "    result52 = MX 31",
  "    result53 = MX 32",
  "    result54 = MX 33",
  "    result55 = MX 34",
  "    R 35",
  "    R 36",
  "    H 36",
  "    R 37",
  "    H 37",
  "    R 38",
  "    H 38",
  "    CX 36 35",
  "    CX 37 35",
  "    CX 38 35",
  "    H 35",
  "    H 36",
  "    H 37",
  "    H 38",
  "    CZ 35 1",
  "    CZ 36 2",
  "    CZ 37 3",
  "    CZ 38 4",
  "    result60 = MX 35",
  "    result61 = MX 36",
  "    result62 = MX 37",
  "    result63 = MX 38",
  "    R 39",
  "    R 40",
  "    H 40",
  "    R 41",
  "    H 41",
  "    R 42",
  "    H 42",
  "    CX 40 39",
  "    CX 41 39",
  "    CX 42 39",
  "    H 39",
  "    H 40",
  "    H 41",
  "    H 42",
  "    CZ 39 3",
  "    CZ 40 4",
  "    CZ 41 5",
  "    CZ 42 6",
  "    result68 = MX 39",
  "    result69 = MX 40",
  "    result70 = MX 41",
  "    result71 = MX 42",
  "    R 43",
  "    R 44",
  "    H 44",
  "    R 45",
  "    H 45",
  "    R 46",
  "    H 46",
  "    CX 44 43",
  "    CX 45 43",
  "    CX 46 43",
  "    H 43",
  "    H 44",
  "    H 45",
  "    H 46",
  "    CX 43 0",
  "    CX 44 1",
  "    CX 45 3",
  "    CX 46 5",
  "    result76 = MX 43",
  "    result77 = MX 44",
  "    result78 = MX 45",
  "    result79 = MX 46",
  "    R 47",
  "    R 48",
  "    H 48",
  "    R 49",
  "    H 49",
  "    R 50",
  "    H 50",
  "    CX 48 47",
  "    CX 49 47",
  "    CX 50 47",
  "    H 47",
  "    H 48",
  "    H 49",
  "    H 50",
  "    CX 47 1",
  "    CX 48 2",
  "    CX 49 3",
  "    CX 50 4",
  "    result84 = MX 47",
  "    result85 = MX 48",
  "    result86 = MX 49",
  "    result87 = MX 50",
  "    R 51",
  "    R 52",
  "    H 52",
  "    R 53",
  "    H 53",
  "    R 54",
  "    H 54",
  "    CX 52 51",
  "    CX 53 51",
  "    CX 54 51",
  "    H 51",
  "    H 52",
  "    H 53",
  "    H 54",
  "    CX 51 3",
  "    CX 52 4",
  "    CX 53 5",
  "    CX 54 6",
  "    result92 = MX 51",
  "    result93 = MX 52",
  "    result94 = MX 53",
  "    result95 = MX 54",
  "    IF (result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71) {",
  "    }",
  "} ELSE {",
  "    LET result52 = 0",
  "    LET result53 = 0",
  "    LET result54 = 0",
  "    LET result55 = 0",
  "    LET result60 = 0",
  "    LET result61 = 0",
  "    LET result62 = 0",
  "    LET result63 = 0",
  "    LET result68 = 0",
  "    LET result69 = 0",
  "    LET result70 = 0",
  "    LET result71 = 0",
  "    LET result76 = 0",
  "    LET result77 = 0",
  "    LET result78 = 0",
  "    LET result79 = 0",
  "    LET result84 = 0",
  "    LET result85 = 0",
  "    LET result86 = 0",
  "    LET result87 = 0",
  "    LET result92 = 0",
  "    LET result93 = 0",
  "    LET result94 = 0",
  "    LET result95 = 0",
  "}"]

/-- The circuit, and what its names are. -/
def program : Program 55 where
  circuit := circuit
  inputs := [{ name := "q", qubits := [0, 1, 2, 3, 4, 5, 6], code := some code1 }]
  outputs := [{ name := "q", qubits := [0, 1, 2, 3, 4, 5, 6], code := some code1 },
    { name := "u", bits := [(.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000)) (.sum 0b11110000)) (.sum 0b111100000000000000000000)) (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000)) (.sum 0b0)) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000))) (.sum 0b1111000000000000000000000000000000000000000000000000000000000000000000000000000000000000)))) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000)) (.sum 0b11110000)) (.sum 0b111100000000000000000000))) (.sum 0b1111000000000000000000000000000000000000))), (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000)) (.sum 0b11110000)) (.sum 0b111100000000000000000000)) (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000)) (.sum 0b0)) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000))) (.sum 0b11110000000000000000000000000000000000000000000000000000000000000000000000000000)))) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000)) (.sum 0b11110000)) (.sum 0b111100000000000000000000))) (.sum 0b11110000000000000000000000000000))), (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000)) (.sum 0b11110000)) (.sum 0b111100000000000000000000)) (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000)) (.sum 0b0)) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000))) (.sum 0b111100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000)))) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000)) (.sum 0b11110000)) (.sum 0b111100000000000000000000))) (.sum 0b111100000000000000000000000000000000000000000000))), (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000)) (.sum 0b11110000)) (.sum 0b111100000000000000000000)) (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000)) (.sum 0b0)) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000))) (.sum 0b1111000000000000000000000000000000000000000000000000000000000000)))) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000)) (.sum 0b11110000)) (.sum 0b111100000000000000000000))) (.sum 0b1111000000000000))), (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000)) (.sum 0b11110000)) (.sum 0b111100000000000000000000)) (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000)) (.sum 0b0)) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000))) (.sum 0b11110000000000000000000000000000000000000000000000000000)))) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000)) (.sum 0b11110000)) (.sum 0b111100000000000000000000))) (.sum 0b11110000))), (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000)) (.sum 0b11110000)) (.sum 0b111100000000000000000000)) (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000)) (.sum 0b0)) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000))) (.sum 0b111100000000000000000000000000000000000000000000000000000000000000000000)))) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000)) (.sum 0b11110000)) (.sum 0b111100000000000000000000))) (.sum 0b111100000000000000000000)))] }]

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
#guard program.names [(4, "shorRound_CatZ_m[0]"), (5, "shorRound_CatZ_m[1]"), (6, "shorRound_CatZ_m[2]"), (7, "shorRound_CatZ_m[3]"), (12, "result12"), (13, "result13"), (14, "result14"), (15, "result15"), (20, "result20"), (21, "result21"), (22, "result22"), (23, "result23"), (28, "shorRound_CatX_m[0]"), (29, "shorRound_CatX_m[1]"), (30, "shorRound_CatX_m[2]"), (31, "shorRound_CatX_m[3]"), (36, "result36"), (37, "result37"), (38, "result38"), (39, "result39"), (44, "result44"), (45, "result45"), (46, "result46"), (47, "result47"), (52, "result52"), (53, "result53"), (54, "result54"), (55, "result55"), (60, "result60"), (61, "result61"), (62, "result62"), (63, "result63"), (68, "result68"), (69, "result69"), (70, "result70"), (71, "result71"), (76, "result76"), (77, "result77"), (78, "result78"), (79, "result79"), (84, "result84"), (85, "result85"), (86, "result86"), (87, "result87"), (92, "result92"), (93, "result93"), (94, "result94"), (95, "result95")] ["q : Color(3) = 0, 1, 2, 3, 4, 5, 6"] ["q : Color(3) = 0, 1, 2, 3, 4, 5, 6", "u = (((result36 ^ result37 ^ result38 ^ result39) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3]) | (result44 ^ result45 ^ result46 ^ result47) | (result12 ^ result13 ^ result14 ^ result15) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3]) | (result20 ^ result21 ^ result22 ^ result23)) & ((((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & 0) ^ (!((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result84 ^ result85 ^ result86 ^ result87)))) ^ (!((result36 ^ result37 ^ result38 ^ result39) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3]) | (result44 ^ result45 ^ result46 ^ result47) | (result12 ^ result13 ^ result14 ^ result15) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3]) | (result20 ^ result21 ^ result22 ^ result23)) & (result36 ^ result37 ^ result38 ^ result39)), (((result36 ^ result37 ^ result38 ^ result39) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3]) | (result44 ^ result45 ^ result46 ^ result47) | (result12 ^ result13 ^ result14 ^ result15) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3]) | (result20 ^ result21 ^ result22 ^ result23)) & ((((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & 0) ^ (!((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result76 ^ result77 ^ result78 ^ result79)))) ^ (!((result36 ^ result37 ^ result38 ^ result39) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3]) | (result44 ^ result45 ^ result46 ^ result47) | (result12 ^ result13 ^ result14 ^ result15) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3]) | (result20 ^ result21 ^ result22 ^ result23)) & (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3])), (((result36 ^ result37 ^ result38 ^ result39) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3]) | (result44 ^ result45 ^ result46 ^ result47) | (result12 ^ result13 ^ result14 ^ result15) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3]) | (result20 ^ result21 ^ result22 ^ result23)) & ((((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & 0) ^ (!((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result92 ^ result93 ^ result94 ^ result95)))) ^ (!((result36 ^ result37 ^ result38 ^ result39) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3]) | (result44 ^ result45 ^ result46 ^ result47) | (result12 ^ result13 ^ result14 ^ result15) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3]) | (result20 ^ result21 ^ result22 ^ result23)) & (result44 ^ result45 ^ result46 ^ result47)), (((result36 ^ result37 ^ result38 ^ result39) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3]) | (result44 ^ result45 ^ result46 ^ result47) | (result12 ^ result13 ^ result14 ^ result15) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3]) | (result20 ^ result21 ^ result22 ^ result23)) & ((((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & 0) ^ (!((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result60 ^ result61 ^ result62 ^ result63)))) ^ (!((result36 ^ result37 ^ result38 ^ result39) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3]) | (result44 ^ result45 ^ result46 ^ result47) | (result12 ^ result13 ^ result14 ^ result15) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3]) | (result20 ^ result21 ^ result22 ^ result23)) & (result12 ^ result13 ^ result14 ^ result15)), (((result36 ^ result37 ^ result38 ^ result39) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3]) | (result44 ^ result45 ^ result46 ^ result47) | (result12 ^ result13 ^ result14 ^ result15) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3]) | (result20 ^ result21 ^ result22 ^ result23)) & ((((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & 0) ^ (!((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result52 ^ result53 ^ result54 ^ result55)))) ^ (!((result36 ^ result37 ^ result38 ^ result39) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3]) | (result44 ^ result45 ^ result46 ^ result47) | (result12 ^ result13 ^ result14 ^ result15) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3]) | (result20 ^ result21 ^ result22 ^ result23)) & (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3])), (((result36 ^ result37 ^ result38 ^ result39) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3]) | (result44 ^ result45 ^ result46 ^ result47) | (result12 ^ result13 ^ result14 ^ result15) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3]) | (result20 ^ result21 ^ result22 ^ result23)) & ((((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & 0) ^ (!((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result68 ^ result69 ^ result70 ^ result71)))) ^ (!((result36 ^ result37 ^ result38 ^ result39) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3]) | (result44 ^ result45 ^ result46 ^ result47) | (result12 ^ result13 ^ result14 ^ result15) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3]) | (result20 ^ result21 ^ result22 ^ result23)) & (result20 ^ result21 ^ result22 ^ result23))"]
#guard program.says spec = [
  "X̄(q) ↦ X̄(q)",
  "Z̄(q) ↦ Z̄(q)",
  "S[0](q) ↦ (−1)^u[0]",
  "S[1](q) ↦ (−1)^u[1]",
  "S[2](q) ↦ (−1)^u[2]",
  "S[3](q) ↦ (−1)^u[3]",
  "S[4](q) ↦ (−1)^u[4]",
  "S[5](q) ↦ (−1)^u[5]"]

/-- Checks of the blocks at the beginning. All others are products of these. -/
def given : List (Word 55) := [
  ⟨0, 0x1e#55, 0x0#55⟩,
  ⟨0, 0x2b#55, 0x0#55⟩,
  ⟨0, 0x78#55, 0x0#55⟩,
  ⟨0, 0x0#55, 0x1e#55⟩,
  ⟨0, 0x0#55, 0x2b#55⟩,
  ⟨0, 0x0#55, 0x78#55⟩]

def certain1_lines : Derivation 55 :=
  -- { IXXXXII(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#55, 0x0#55⟩ ;; .meas ⟨0, 0x100#55, 0x0#55⟩ ;; .meas ⟨0, 0x200#55, 0x0#55⟩ ;; .meas ⟨0, 0x400#55, 0x0#55⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000#55, 0x0#55⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000#55, 0x0#55⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000#55, 0x0#55⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000#55, 0x0#55⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000#55, 0x0#55⟩ ;; .skip) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  if a[0] ∨ a[1] ∨ a[2] ∨ a[3] ∨ a[4] ∨ a[5]
  H_if (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) (.or (.or (.or (.or (.or (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))) (
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  q, b ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000#55, 0x0#55⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000#55, 0x0#55⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000#55, 0x0#55⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000000#55, 0x0#55⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000000#55, 0x0#55⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000000#55, 0x0#55⟩ ;; .skip) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  if a ≠ b
  H_if (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[0] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[1] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[2] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[3] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[4] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[5] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) <|
  .done) (
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[0] ← b[0]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[1] ← b[1]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[2] ← b[2]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[3] ← b[3]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[4] ← b[4]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[5] ← b[5]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000000000000000000000000000) <|
  .done) <|
  .done) (
  -- { 1 }  u[0] ← a[0]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[1] ← a[1]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[2] ← a[2]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[3] ← a[3]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[4] ← a[4]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[5] ← a[5]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  .done) <|
  .done

/-- Certain: ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] = 0 -/
theorem certain1 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b1111000000000000000000000000000000000000) :=
  H_lines certain1_lines (A' := ⟨0, 0x1e#55, 0x0#55⟩) 0b1 (by decide +kernel) (by decide +kernel)

def certain2_lines : Derivation 55 :=
  -- { XXIXIXI(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#55, 0x0#55⟩ ;; .meas ⟨0, 0x100#55, 0x0#55⟩ ;; .meas ⟨0, 0x200#55, 0x0#55⟩ ;; .meas ⟨0, 0x400#55, 0x0#55⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000#55, 0x0#55⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000#55, 0x0#55⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000#55, 0x0#55⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000#55, 0x0#55⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000#55, 0x0#55⟩ ;; .skip) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  if a[0] ∨ a[1] ∨ a[2] ∨ a[3] ∨ a[4] ∨ a[5]
  H_if (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) (.or (.or (.or (.or (.or (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))) (
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  q, b ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000#55, 0x0#55⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000#55, 0x0#55⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000#55, 0x0#55⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000000#55, 0x0#55⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000000#55, 0x0#55⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000000#55, 0x0#55⟩ ;; .skip) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  if a ≠ b
  H_if (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[0] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[1] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[2] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[3] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[4] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[5] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) <|
  .done) (
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[0] ← b[0]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[1] ← b[1]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[2] ← b[2]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[3] ← b[3]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[4] ← b[4]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[5] ← b[5]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000000000000000000000000000) <|
  .done) <|
  .done) (
  -- { 1 }  u[0] ← a[0]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[1] ← a[1]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[2] ← a[2]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[3] ← a[3]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[4] ← a[4]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[5] ← a[5]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  .done) <|
  .done

/-- Certain: ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] = 0 -/
theorem certain2 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b11110000000000000000000000000000) :=
  H_lines certain2_lines (A' := ⟨0, 0x2b#55, 0x0#55⟩) 0b10 (by decide +kernel) (by decide +kernel)

def certain3_lines : Derivation 55 :=
  -- { IIIXXXX(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#55, 0x0#55⟩ ;; .meas ⟨0, 0x100#55, 0x0#55⟩ ;; .meas ⟨0, 0x200#55, 0x0#55⟩ ;; .meas ⟨0, 0x400#55, 0x0#55⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000#55, 0x0#55⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000#55, 0x0#55⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000#55, 0x0#55⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000#55, 0x0#55⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000#55, 0x0#55⟩ ;; .skip) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  if a[0] ∨ a[1] ∨ a[2] ∨ a[3] ∨ a[4] ∨ a[5]
  H_if (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) (.or (.or (.or (.or (.or (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))) (
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  q, b ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000#55, 0x0#55⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000#55, 0x0#55⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000#55, 0x0#55⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000000#55, 0x0#55⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000000#55, 0x0#55⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000000#55, 0x0#55⟩ ;; .skip) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  if a ≠ b
  H_if (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[0] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[1] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[2] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[3] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[4] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[5] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) <|
  .done) (
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[0] ← b[0]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[1] ← b[1]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[2] ← b[2]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[3] ← b[3]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[4] ← b[4]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) <|
  -- { (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) }  u[5] ← b[5]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000000000000000000000000000) <|
  .done) <|
  .done) (
  -- { 1 }  u[0] ← a[0]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[1] ← a[1]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[2] ← a[2]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[3] ← a[3]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[4] ← a[4]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[5] ← a[5]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  .done) <|
  .done

/-- Certain: ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] = 0 -/
theorem certain3 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b111100000000000000000000000000000000000000000000) :=
  H_lines certain3_lines (A' := ⟨0, 0x78#55, 0x0#55⟩) 0b100 (by decide +kernel) (by decide +kernel)

def certain4_lines : Derivation 55 :=
  -- { IZZZZII(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#55, 0x0#55⟩ ;; .meas ⟨0, 0x100#55, 0x0#55⟩ ;; .meas ⟨0, 0x200#55, 0x0#55⟩ ;; .meas ⟨0, 0x400#55, 0x0#55⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000#55, 0x0#55⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000#55, 0x0#55⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000#55, 0x0#55⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000#55, 0x0#55⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000#55, 0x0#55⟩ ;; .skip) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  if a[0] ∨ a[1] ∨ a[2] ∨ a[3] ∨ a[4] ∨ a[5]
  H_if (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) (.or (.or (.or (.or (.or (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))) (
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  q, b ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000#55, 0x0#55⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000#55, 0x0#55⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000#55, 0x0#55⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000000#55, 0x0#55⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000000#55, 0x0#55⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000000#55, 0x0#55⟩ ;; .skip) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  if a ≠ b
  H_if (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[0] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[1] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[2] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[3] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[4] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[5] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) <|
  .done) (
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[0] ← b[0]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[1] ← b[1]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[2] ← b[2]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[3] ← b[3]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[4] ← b[4]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[5] ← b[5]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b1111000000000000) <|
  .done) <|
  .done) (
  -- { 1 }  u[0] ← a[0]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[1] ← a[1]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[2] ← a[2]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[3] ← a[3]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[4] ← a[4]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[5] ← a[5]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  .done) <|
  .done

/-- Certain: ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] = 0 -/
theorem certain4 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b1111000000000000) :=
  H_lines certain4_lines (A' := ⟨0, 0x0#55, 0x1e#55⟩) 0b1000 (by decide +kernel) (by decide +kernel)

def certain5_lines : Derivation 55 :=
  -- { ZZIZIZI(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#55, 0x0#55⟩ ;; .meas ⟨0, 0x100#55, 0x0#55⟩ ;; .meas ⟨0, 0x200#55, 0x0#55⟩ ;; .meas ⟨0, 0x400#55, 0x0#55⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000#55, 0x0#55⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000#55, 0x0#55⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000#55, 0x0#55⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000#55, 0x0#55⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000#55, 0x0#55⟩ ;; .skip) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  if a[0] ∨ a[1] ∨ a[2] ∨ a[3] ∨ a[4] ∨ a[5]
  H_if (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) (.or (.or (.or (.or (.or (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))) (
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  q, b ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000#55, 0x0#55⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000#55, 0x0#55⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000#55, 0x0#55⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000000#55, 0x0#55⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000000#55, 0x0#55⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000000#55, 0x0#55⟩ ;; .skip) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  if a ≠ b
  H_if (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[0] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[1] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[2] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[3] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[4] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[5] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) <|
  .done) (
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[0] ← b[0]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[1] ← b[1]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[2] ← b[2]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[3] ← b[3]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[4] ← b[4]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[5] ← b[5]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b11110000) <|
  .done) <|
  .done) (
  -- { 1 }  u[0] ← a[0]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[1] ← a[1]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[2] ← a[2]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[3] ← a[3]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[4] ← a[4]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[5] ← a[5]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  .done) <|
  .done

/-- Certain: ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] = 0 -/
theorem certain5 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b11110000) :=
  H_lines certain5_lines (A' := ⟨0, 0x0#55, 0x2b#55⟩) 0b10000 (by decide +kernel) (by decide +kernel)

def certain6_lines : Derivation 55 :=
  -- { IIIZZZZ(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#55, 0x0#55⟩ ;; .meas ⟨0, 0x100#55, 0x0#55⟩ ;; .meas ⟨0, 0x200#55, 0x0#55⟩ ;; .meas ⟨0, 0x400#55, 0x0#55⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000#55, 0x0#55⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000#55, 0x0#55⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000#55, 0x0#55⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000#55, 0x0#55⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000#55, 0x0#55⟩ ;; .skip) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  if a[0] ∨ a[1] ∨ a[2] ∨ a[3] ∨ a[4] ∨ a[5]
  H_if (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) (.or (.or (.or (.or (.or (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))) (
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  q, b ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000#55, 0x0#55⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000#55, 0x0#55⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000#55, 0x0#55⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000000#55, 0x0#55⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000000#55, 0x0#55⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000000#55, 0x0#55⟩ ;; .skip) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  if a ≠ b
  H_if (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[0] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[1] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[2] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[3] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[4] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[5] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) <|
  .done) (
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[0] ← b[0]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[1] ← b[1]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[2] ← b[2]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[3] ← b[3]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[4] ← b[4]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) <|
  -- { (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) }  u[5] ← b[5]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b111100000000000000000000) <|
  .done) <|
  .done) (
  -- { 1 }  u[0] ← a[0]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[1] ← a[1]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[2] ← a[2]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[3] ← a[3]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[4] ← a[4]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  -- { 1 }  u[5] ← a[5]
  H_skip (.is ⟨0, 0x0#55, 0x0#55⟩ 0b0) <|
  .done) <|
  .done

/-- Certain: ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] = 0 -/
theorem certain6 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b111100000000000000000000) :=
  H_lines certain6_lines (A' := ⟨0, 0x0#55, 0x78#55⟩) 0b100000 (by decide +kernel) (by decide +kernel)

def check1_lines : Derivation 55 :=
  -- { IXXXXII(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#55, 0x0#55⟩ ;; .meas ⟨0, 0x100#55, 0x0#55⟩ ;; .meas ⟨0, 0x200#55, 0x0#55⟩ ;; .meas ⟨0, 0x400#55, 0x0#55⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000#55, 0x0#55⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000#55, 0x0#55⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000#55, 0x0#55⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000#55, 0x0#55⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000#55, 0x0#55⟩ ;; .skip) <|
  -- { IXXXXII(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  if a[0] ∨ a[1] ∨ a[2] ∨ a[3] ∨ a[4] ∨ a[5]
  H_if (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))) (
  -- { IXXXXII(q) }  q, b ← ShorRound(q)
  H_seq (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000#55, 0x0#55⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000#55, 0x0#55⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000#55, 0x0#55⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000000#55, 0x0#55⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000000#55, 0x0#55⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000000#55, 0x0#55⟩ ;; .skip) <|
  -- { IXXXXII(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  if a ≠ b
  H_if (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { IXXXXII(q) }  u[0] ← 0
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  u[1] ← 0
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  u[2] ← 0
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  u[3] ← 0
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  u[4] ← 0
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  u[5] ← 0
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  .done) (
  -- { IXXXXII(q) }  u[0] ← b[0]
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  u[1] ← b[1]
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  u[2] ← b[2]
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  u[3] ← b[3]
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  u[4] ← b[4]
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  u[5] ← b[5]
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  .done) <|
  .done) (
  -- { IXXXXII(q) }  u[0] ← a[0]
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  u[1] ← a[1]
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  u[2] ← a[2]
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  u[3] ← a[3]
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  u[4] ← a[4]
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  -- { IXXXXII(q) }  u[5] ← a[5]
  H_skip (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) <|
  .done) <|
  .done

/-- 1 ↦ IXXXXII(q) -/
theorem check1 : On given circuit .one (.is ⟨0, 0x1e#55, 0x0#55⟩ 0b0) :=
  .all <| H_lines check1_lines (A' := ⟨0, 0x1e#55, 0x0#55⟩) 0b1 (by decide +kernel) (by decide +kernel)

def check2_lines : Derivation 55 :=
  -- { XXIXIXI(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#55, 0x0#55⟩ ;; .meas ⟨0, 0x100#55, 0x0#55⟩ ;; .meas ⟨0, 0x200#55, 0x0#55⟩ ;; .meas ⟨0, 0x400#55, 0x0#55⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000#55, 0x0#55⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000#55, 0x0#55⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000#55, 0x0#55⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000#55, 0x0#55⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000#55, 0x0#55⟩ ;; .skip) <|
  -- { XXIXIXI(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  if a[0] ∨ a[1] ∨ a[2] ∨ a[3] ∨ a[4] ∨ a[5]
  H_if (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))) (
  -- { XXIXIXI(q) }  q, b ← ShorRound(q)
  H_seq (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000#55, 0x0#55⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000#55, 0x0#55⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000#55, 0x0#55⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000000#55, 0x0#55⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000000#55, 0x0#55⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000000#55, 0x0#55⟩ ;; .skip) <|
  -- { XXIXIXI(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  if a ≠ b
  H_if (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { XXIXIXI(q) }  u[0] ← 0
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  u[1] ← 0
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  u[2] ← 0
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  u[3] ← 0
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  u[4] ← 0
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  u[5] ← 0
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  .done) (
  -- { XXIXIXI(q) }  u[0] ← b[0]
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  u[1] ← b[1]
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  u[2] ← b[2]
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  u[3] ← b[3]
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  u[4] ← b[4]
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  u[5] ← b[5]
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  .done) <|
  .done) (
  -- { XXIXIXI(q) }  u[0] ← a[0]
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  u[1] ← a[1]
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  u[2] ← a[2]
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  u[3] ← a[3]
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  u[4] ← a[4]
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  -- { XXIXIXI(q) }  u[5] ← a[5]
  H_skip (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) <|
  .done) <|
  .done

/-- 1 ↦ XXIXIXI(q) -/
theorem check2 : On given circuit .one (.is ⟨0, 0x2b#55, 0x0#55⟩ 0b0) :=
  .all <| H_lines check2_lines (A' := ⟨0, 0x2b#55, 0x0#55⟩) 0b10 (by decide +kernel) (by decide +kernel)

def check3_lines : Derivation 55 :=
  -- { IIIXXXX(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#55, 0x0#55⟩ ;; .meas ⟨0, 0x100#55, 0x0#55⟩ ;; .meas ⟨0, 0x200#55, 0x0#55⟩ ;; .meas ⟨0, 0x400#55, 0x0#55⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000#55, 0x0#55⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000#55, 0x0#55⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000#55, 0x0#55⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000#55, 0x0#55⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000#55, 0x0#55⟩ ;; .skip) <|
  -- { IIIXXXX(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  if a[0] ∨ a[1] ∨ a[2] ∨ a[3] ∨ a[4] ∨ a[5]
  H_if (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))) (
  -- { IIIXXXX(q) }  q, b ← ShorRound(q)
  H_seq (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000#55, 0x0#55⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000#55, 0x0#55⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000#55, 0x0#55⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000000#55, 0x0#55⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000000#55, 0x0#55⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000000#55, 0x0#55⟩ ;; .skip) <|
  -- { IIIXXXX(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  if a ≠ b
  H_if (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { IIIXXXX(q) }  u[0] ← 0
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  u[1] ← 0
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  u[2] ← 0
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  u[3] ← 0
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  u[4] ← 0
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  u[5] ← 0
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  .done) (
  -- { IIIXXXX(q) }  u[0] ← b[0]
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  u[1] ← b[1]
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  u[2] ← b[2]
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  u[3] ← b[3]
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  u[4] ← b[4]
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  u[5] ← b[5]
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  .done) <|
  .done) (
  -- { IIIXXXX(q) }  u[0] ← a[0]
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  u[1] ← a[1]
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  u[2] ← a[2]
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  u[3] ← a[3]
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  u[4] ← a[4]
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  -- { IIIXXXX(q) }  u[5] ← a[5]
  H_skip (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) <|
  .done) <|
  .done

/-- 1 ↦ IIIXXXX(q) -/
theorem check3 : On given circuit .one (.is ⟨0, 0x78#55, 0x0#55⟩ 0b0) :=
  .all <| H_lines check3_lines (A' := ⟨0, 0x78#55, 0x0#55⟩) 0b100 (by decide +kernel) (by decide +kernel)

def check4_lines : Derivation 55 :=
  -- { IZZZZII(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#55, 0x0#55⟩ ;; .meas ⟨0, 0x100#55, 0x0#55⟩ ;; .meas ⟨0, 0x200#55, 0x0#55⟩ ;; .meas ⟨0, 0x400#55, 0x0#55⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000#55, 0x0#55⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000#55, 0x0#55⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000#55, 0x0#55⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000#55, 0x0#55⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000#55, 0x0#55⟩ ;; .skip) <|
  -- { IZZZZII(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  if a[0] ∨ a[1] ∨ a[2] ∨ a[3] ∨ a[4] ∨ a[5]
  H_if (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))) (
  -- { IZZZZII(q) }  q, b ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000#55, 0x0#55⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000#55, 0x0#55⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000#55, 0x0#55⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000000#55, 0x0#55⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000000#55, 0x0#55⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000000#55, 0x0#55⟩ ;; .skip) <|
  -- { IZZZZII(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  if a ≠ b
  H_if (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { IZZZZII(q) }  u[0] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  u[1] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  u[2] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  u[3] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  u[4] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  u[5] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  .done) (
  -- { IZZZZII(q) }  u[0] ← b[0]
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  u[1] ← b[1]
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  u[2] ← b[2]
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  u[3] ← b[3]
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  u[4] ← b[4]
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  u[5] ← b[5]
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  .done) <|
  .done) (
  -- { IZZZZII(q) }  u[0] ← a[0]
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  u[1] ← a[1]
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  u[2] ← a[2]
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  u[3] ← a[3]
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  u[4] ← a[4]
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  -- { IZZZZII(q) }  u[5] ← a[5]
  H_skip (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) <|
  .done) <|
  .done

/-- 1 ↦ IZZZZII(q) -/
theorem check4 : On given circuit .one (.is ⟨0, 0x0#55, 0x1e#55⟩ 0b0) :=
  .all <| H_lines check4_lines (A' := ⟨0, 0x0#55, 0x1e#55⟩) 0b1000 (by decide +kernel) (by decide +kernel)

def check5_lines : Derivation 55 :=
  -- { ZZIZIZI(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#55, 0x0#55⟩ ;; .meas ⟨0, 0x100#55, 0x0#55⟩ ;; .meas ⟨0, 0x200#55, 0x0#55⟩ ;; .meas ⟨0, 0x400#55, 0x0#55⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000#55, 0x0#55⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000#55, 0x0#55⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000#55, 0x0#55⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000#55, 0x0#55⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000#55, 0x0#55⟩ ;; .skip) <|
  -- { ZZIZIZI(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  if a[0] ∨ a[1] ∨ a[2] ∨ a[3] ∨ a[4] ∨ a[5]
  H_if (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))) (
  -- { ZZIZIZI(q) }  q, b ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000#55, 0x0#55⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000#55, 0x0#55⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000#55, 0x0#55⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000000#55, 0x0#55⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000000#55, 0x0#55⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000000#55, 0x0#55⟩ ;; .skip) <|
  -- { ZZIZIZI(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  if a ≠ b
  H_if (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { ZZIZIZI(q) }  u[0] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  u[1] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  u[2] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  u[3] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  u[4] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  u[5] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  .done) (
  -- { ZZIZIZI(q) }  u[0] ← b[0]
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  u[1] ← b[1]
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  u[2] ← b[2]
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  u[3] ← b[3]
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  u[4] ← b[4]
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  u[5] ← b[5]
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  .done) <|
  .done) (
  -- { ZZIZIZI(q) }  u[0] ← a[0]
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  u[1] ← a[1]
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  u[2] ← a[2]
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  u[3] ← a[3]
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  u[4] ← a[4]
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  -- { ZZIZIZI(q) }  u[5] ← a[5]
  H_skip (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) <|
  .done) <|
  .done

/-- 1 ↦ ZZIZIZI(q) -/
theorem check5 : On given circuit .one (.is ⟨0, 0x0#55, 0x2b#55⟩ 0b0) :=
  .all <| H_lines check5_lines (A' := ⟨0, 0x0#55, 0x2b#55⟩) 0b10000 (by decide +kernel) (by decide +kernel)

def check6_lines : Derivation 55 :=
  -- { IIIZZZZ(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#55, 0x0#55⟩ ;; .meas ⟨0, 0x100#55, 0x0#55⟩ ;; .meas ⟨0, 0x200#55, 0x0#55⟩ ;; .meas ⟨0, 0x400#55, 0x0#55⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000#55, 0x0#55⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000#55, 0x0#55⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000#55, 0x0#55⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000#55, 0x0#55⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000#55, 0x0#55⟩ ;; .skip) <|
  -- { IIIZZZZ(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  if a[0] ∨ a[1] ∨ a[2] ∨ a[3] ∨ a[4] ∨ a[5]
  H_if (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))) (
  -- { IIIZZZZ(q) }  q, b ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000#55, 0x0#55⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000#55, 0x0#55⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000#55, 0x0#55⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000000#55, 0x0#55⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000000#55, 0x0#55⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000000#55, 0x0#55⟩ ;; .skip) <|
  -- { IIIZZZZ(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  if a ≠ b
  H_if (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { IIIZZZZ(q) }  u[0] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  u[1] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  u[2] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  u[3] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  u[4] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  u[5] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  .done) (
  -- { IIIZZZZ(q) }  u[0] ← b[0]
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  u[1] ← b[1]
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  u[2] ← b[2]
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  u[3] ← b[3]
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  u[4] ← b[4]
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  u[5] ← b[5]
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  .done) <|
  .done) (
  -- { IIIZZZZ(q) }  u[0] ← a[0]
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  u[1] ← a[1]
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  u[2] ← a[2]
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  u[3] ← a[3]
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  u[4] ← a[4]
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  -- { IIIZZZZ(q) }  u[5] ← a[5]
  H_skip (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) <|
  .done) <|
  .done

/-- 1 ↦ IIIZZZZ(q) -/
theorem check6 : On given circuit .one (.is ⟨0, 0x0#55, 0x78#55⟩ 0b0) :=
  .all <| H_lines check6_lines (A' := ⟨0, 0x0#55, 0x78#55⟩) 0b100000 (by decide +kernel) (by decide +kernel)

def flow1_lines : Derivation 55 :=
  -- { XXXIIII(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#55, 0x0#55⟩ ;; .meas ⟨0, 0x100#55, 0x0#55⟩ ;; .meas ⟨0, 0x200#55, 0x0#55⟩ ;; .meas ⟨0, 0x400#55, 0x0#55⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000#55, 0x0#55⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000#55, 0x0#55⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000#55, 0x0#55⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000#55, 0x0#55⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000#55, 0x0#55⟩ ;; .skip) <|
  -- { XXXIIII(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  if a[0] ∨ a[1] ∨ a[2] ∨ a[3] ∨ a[4] ∨ a[5]
  H_if (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))) (
  -- { XXXIIII(q) }  q, b ← ShorRound(q)
  H_seq (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000#55, 0x0#55⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000#55, 0x0#55⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000#55, 0x0#55⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000000#55, 0x0#55⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000000#55, 0x0#55⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000000#55, 0x0#55⟩ ;; .skip) <|
  -- { XXXIIII(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  if a ≠ b
  H_if (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { XXXIIII(q) }  u[0] ← 0
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  u[1] ← 0
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  u[2] ← 0
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  u[3] ← 0
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  u[4] ← 0
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  u[5] ← 0
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  .done) (
  -- { XXXIIII(q) }  u[0] ← b[0]
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  u[1] ← b[1]
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  u[2] ← b[2]
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  u[3] ← b[3]
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  u[4] ← b[4]
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  u[5] ← b[5]
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  .done) <|
  .done) (
  -- { XXXIIII(q) }  u[0] ← a[0]
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  u[1] ← a[1]
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  u[2] ← a[2]
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  u[3] ← a[3]
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  u[4] ← a[4]
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  -- { XXXIIII(q) }  u[5] ← a[5]
  H_skip (.is ⟨0, 0x7#55, 0x0#55⟩ 0b0) <|
  .done) <|
  .done

/-- XXXIIII(q) ↦ XXXIIII(q) -/
theorem flow1 : On given circuit (program.before line1) (program.after line1) :=
  .all <| H_lines flow1_lines (A' := ⟨0, 0x7#55, 0x0#55⟩) 0b0 (by decide +kernel) (by decide +kernel)

def flow2_lines : Derivation 55 :=
  -- { ZZZIIII(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#55, 0x0#55⟩ ;; .meas ⟨0, 0x100#55, 0x0#55⟩ ;; .meas ⟨0, 0x200#55, 0x0#55⟩ ;; .meas ⟨0, 0x400#55, 0x0#55⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000#55, 0x0#55⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000#55, 0x0#55⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000#55, 0x0#55⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000#55, 0x0#55⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000#55, 0x0#55⟩ ;; .skip) <|
  -- { ZZZIIII(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  if a[0] ∨ a[1] ∨ a[2] ∨ a[3] ∨ a[4] ∨ a[5]
  H_if (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))) (
  -- { ZZZIIII(q) }  q, b ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000#55, 0x0#55⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000#55, 0x0#55⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000#55, 0x0#55⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x100000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x200000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x400000000000#55, 0x0#55⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x1000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x2000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x4000000000000#55, 0x0#55⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x10000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x20000000000000#55, 0x0#55⟩ ;; .meas ⟨0, 0x40000000000000#55, 0x0#55⟩ ;; .skip) <|
  -- { ZZZIIII(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  if a ≠ b
  H_if (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { ZZZIIII(q) }  u[0] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  u[1] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  u[2] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  u[3] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  u[4] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  u[5] ← 0
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  .done) (
  -- { ZZZIIII(q) }  u[0] ← b[0]
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  u[1] ← b[1]
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  u[2] ← b[2]
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  u[3] ← b[3]
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  u[4] ← b[4]
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  u[5] ← b[5]
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  .done) <|
  .done) (
  -- { ZZZIIII(q) }  u[0] ← a[0]
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  u[1] ← a[1]
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  u[2] ← a[2]
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  u[3] ← a[3]
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  u[4] ← a[4]
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  -- { ZZZIIII(q) }  u[5] ← a[5]
  H_skip (.is ⟨0, 0x0#55, 0x7#55⟩ 0b0) <|
  .done) <|
  .done

/-- ZZZIIII(q) ↦ ZZZIIII(q) -/
theorem flow2 : On given circuit (program.before line2) (program.after line2) :=
  .all <| H_lines flow2_lines (A' := ⟨0, 0x0#55, 0x7#55⟩) 0b0 (by decide +kernel) (by decide +kernel)

/-- IXXXXII(q) ↦ if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else −(−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else 1 -/
theorem flow3 : On given circuit (program.before line3) (program.after line3) :=
  .all <| H_cases 0b1111000000000000000000000000000000000000
    (H_never certain1 (by decide +kernel) (by decide +kernel) (by decide +kernel))
    (H_cases 0b1111000000000000000000000000000000000000
      (H_never certain1 (by decide +kernel) (by decide +kernel) (by decide +kernel))
      (H_short (A' := ⟨0, 0x0#55, 0x0#55⟩) 0b1 (by decide +kernel) (by decide +kernel)))

/-- XXIXIXI(q) ↦ if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else −(−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else 1 -/
theorem flow4 : On given circuit (program.before line4) (program.after line4) :=
  .all <| H_cases 0b11110000000000000000000000000000
    (H_never certain2 (by decide +kernel) (by decide +kernel) (by decide +kernel))
    (H_cases 0b11110000000000000000000000000000
      (H_never certain2 (by decide +kernel) (by decide +kernel) (by decide +kernel))
      (H_short (A' := ⟨0, 0x0#55, 0x0#55⟩) 0b10 (by decide +kernel) (by decide +kernel)))

/-- IIIXXXX(q) ↦ if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else −(−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else 1 -/
theorem flow5 : On given circuit (program.before line5) (program.after line5) :=
  .all <| H_cases 0b111100000000000000000000000000000000000000000000
    (H_never certain3 (by decide +kernel) (by decide +kernel) (by decide +kernel))
    (H_cases 0b111100000000000000000000000000000000000000000000
      (H_never certain3 (by decide +kernel) (by decide +kernel) (by decide +kernel))
      (H_short (A' := ⟨0, 0x0#55, 0x0#55⟩) 0b100 (by decide +kernel) (by decide +kernel)))

/-- IZZZZII(q) ↦ if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else −(−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else 1 -/
theorem flow6 : On given circuit (program.before line6) (program.after line6) :=
  .all <| H_cases 0b1111000000000000
    (H_never certain4 (by decide +kernel) (by decide +kernel) (by decide +kernel))
    (H_cases 0b1111000000000000
      (H_never certain4 (by decide +kernel) (by decide +kernel) (by decide +kernel))
      (H_short (A' := ⟨0, 0x0#55, 0x0#55⟩) 0b1000 (by decide +kernel) (by decide +kernel)))

/-- ZZIZIZI(q) ↦ if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then −(−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else 1 -/
theorem flow7 : On given circuit (program.before line7) (program.after line7) :=
  .all <| H_cases 0b11110000
    (H_never certain5 (by decide +kernel) (by decide +kernel) (by decide +kernel))
    (H_cases 0b11110000
      (H_never certain5 (by decide +kernel) (by decide +kernel) (by decide +kernel))
      (H_short (A' := ⟨0, 0x0#55, 0x0#55⟩) 0b10000 (by decide +kernel) (by decide +kernel)))

/-- IIIZZZZ(q) ↦ if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then 1 else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else 1 -/
theorem flow8 : On given circuit (program.before line8) (program.after line8) :=
  .all <| H_cases 0b111100000000000000000000
    (H_never certain6 (by decide +kernel) (by decide +kernel) (by decide +kernel))
    (H_cases 0b111100000000000000000000
      (H_never certain6 (by decide +kernel) (by decide +kernel) (by decide +kernel))
      (H_short (A' := ⟨0, 0x0#55, 0x0#55⟩) 0b100000 (by decide +kernel) (by decide +kernel)))

/-- Checks of the blocks at the end. All others are products of these. -/
def wanted : List (Word 55) := [
  ⟨0, 0x1e#55, 0x0#55⟩,
  ⟨0, 0x2b#55, 0x0#55⟩,
  ⟨0, 0x78#55, 0x0#55⟩,
  ⟨0, 0x0#55, 0x1e#55⟩,
  ⟨0, 0x0#55, 0x2b#55⟩,
  ⟨0, 0x0#55, 0x78#55⟩]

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


/-- The program with its counter `rounds` -/
def counted : Counted 55 := .of circuit <| .pass <| .pass <| .add 1 <| .decide (.pass <| .add 1 <| .decide (.pass <| .pass <| .pass <| .pass <| .pass <| .pass <| .done) (.pass <| .pass <| .pass <| .pass <| .pass <| .pass <| .done) <| .done) (.pass <| .pass <| .pass <| .pass <| .pass <| .pass <| .done) <| .done
/-- Without the counter it is the circuit. -/
theorem counted_right : counted.plain = circuit := Counted.of_plain _ _
-- Lean prints what the program does to it.
#guard counted.shown "rounds" = [
  "…",
  "rounds ← rounds + 1",
  "if … {",
  "  …",
  "  rounds ← rounds + 1",
  "  if … {",
  "  }",
  "}"]
/-- 1 ≤ rounds ≤ 2 -/
theorem bound1 : counted.Between 1 2 := Counted.between (by decide +kernel)

#print axioms bound1
#print axioms meets
end LogicalQ.Checked.AdaptiveWeak
