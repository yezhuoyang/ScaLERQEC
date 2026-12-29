import LogicalQ.CounterText
import LogicalQ.Block
import LogicalQ.Text
/-!
# The strong rule: a third round if the first two differ

Python writes this file: `python reproductions/cats.py`.
-/
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option linter.dupNamespace false
namespace LogicalQ.Checked.AdaptiveStrong
open Circuit
/-! AdaptiveStrong
AdaptiveStrong (q : Color(3)) : (q : Color(3), u : 𝔹^6, rounds : ℕ)
               ⊨ X̄(q) ↦ X̄(q),
                 Z̄(q) ↦ Z̄(q),
                 S[i](q) ↦ (−1)^u[i] | i ∈ {0..5},
                 2 ≤ rounds ≤ 3 -/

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

def circuit : Circuit 79 :=
  .skip ;;
  (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#79, 0x0#79⟩ ;; .meas ⟨0, 0x100#79, 0x0#79⟩ ;; .meas ⟨0, 0x200#79, 0x0#79⟩ ;; .meas ⟨0, 0x400#79, 0x0#79⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000#79, 0x0#79⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000#79, 0x0#79⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#79, 0x0#79⟩ ;; .meas ⟨0, 0x100000#79, 0x0#79⟩ ;; .meas ⟨0, 0x200000#79, 0x0#79⟩ ;; .meas ⟨0, 0x400000#79, 0x0#79⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000000#79, 0x0#79⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000000#79, 0x0#79⟩ ;; .skip) ;;
  .skip ;;
  (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x100000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x200000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x400000000#79, 0x0#79⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000000000#79, 0x0#79⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000000000#79, 0x0#79⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x100000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x200000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x400000000000#79, 0x0#79⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000000000000#79, 0x0#79⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000000000000#79, 0x0#79⟩ ;; .skip) ;;
  .skip ;;
  .ite (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) ((prepare 55 ;; prepare 56 ;; H 56 ;; prepare 57 ;; H 57 ;; prepare 58 ;; H 58 ;; CX 56 55 ;; CX 57 55 ;; CX 58 55 ;; H 55 ;; H 56 ;; H 57 ;; H 58 ;; CZ 55 0 ;; CZ 56 1 ;; CZ 57 3 ;; CZ 58 5 ;; .meas ⟨0, 0x80000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x100000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x200000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x400000000000000#79, 0x0#79⟩ ;; prepare 59 ;; prepare 60 ;; H 60 ;; prepare 61 ;; H 61 ;; prepare 62 ;; H 62 ;; CX 60 59 ;; CX 61 59 ;; CX 62 59 ;; H 59 ;; H 60 ;; H 61 ;; H 62 ;; CZ 59 1 ;; CZ 60 2 ;; CZ 61 3 ;; CZ 62 4 ;; .meas ⟨0, 0x800000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000000000000000#79, 0x0#79⟩ ;; prepare 63 ;; prepare 64 ;; H 64 ;; prepare 65 ;; H 65 ;; prepare 66 ;; H 66 ;; CX 64 63 ;; CX 65 63 ;; CX 66 63 ;; H 63 ;; H 64 ;; H 65 ;; H 66 ;; CZ 63 3 ;; CZ 64 4 ;; CZ 65 5 ;; CZ 66 6 ;; .meas ⟨0, 0x8000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000000000000000#79, 0x0#79⟩ ;; prepare 67 ;; prepare 68 ;; H 68 ;; prepare 69 ;; H 69 ;; prepare 70 ;; H 70 ;; CX 68 67 ;; CX 69 67 ;; CX 70 67 ;; H 67 ;; H 68 ;; H 69 ;; H 70 ;; CX 67 0 ;; CX 68 1 ;; CX 69 3 ;; CX 70 5 ;; .meas ⟨0, 0x80000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x100000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x200000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x400000000000000000#79, 0x0#79⟩ ;; prepare 71 ;; prepare 72 ;; H 72 ;; prepare 73 ;; H 73 ;; prepare 74 ;; H 74 ;; CX 72 71 ;; CX 73 71 ;; CX 74 71 ;; H 71 ;; H 72 ;; H 73 ;; H 74 ;; CX 71 1 ;; CX 72 2 ;; CX 73 3 ;; CX 74 4 ;; .meas ⟨0, 0x800000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000000000000000000#79, 0x0#79⟩ ;; prepare 75 ;; prepare 76 ;; H 76 ;; prepare 77 ;; H 77 ;; prepare 78 ;; H 78 ;; CX 76 75 ;; CX 77 75 ;; CX 78 75 ;; H 75 ;; H 76 ;; H 77 ;; H 78 ;; CX 75 3 ;; CX 76 4 ;; CX 77 5 ;; CX 78 6 ;; .meas ⟨0, 0x8000000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000000000000000000#79, 0x0#79⟩ ;; .skip) ;;
  .skip ;;
  .skip) (.skip) ;;
  .skip

-- This circuit is the one that people get.
#guard circuit.reads [(4, "shorRound_CatZ_m[0]"), (5, "shorRound_CatZ_m[1]"), (6, "shorRound_CatZ_m[2]"), (7, "shorRound_CatZ_m[3]"), (12, "result12"), (13, "result13"), (14, "result14"), (15, "result15"), (20, "result20"), (21, "result21"), (22, "result22"), (23, "result23"), (28, "shorRound_CatX_m[0]"), (29, "shorRound_CatX_m[1]"), (30, "shorRound_CatX_m[2]"), (31, "shorRound_CatX_m[3]"), (36, "result36"), (37, "result37"), (38, "result38"), (39, "result39"), (44, "result44"), (45, "result45"), (46, "result46"), (47, "result47"), (52, "result52"), (53, "result53"), (54, "result54"), (55, "result55"), (60, "result60"), (61, "result61"), (62, "result62"), (63, "result63"), (68, "result68"), (69, "result69"), (70, "result70"), (71, "result71"), (76, "result76"), (77, "result77"), (78, "result78"), (79, "result79"), (84, "result84"), (85, "result85"), (86, "result86"), (87, "result87"), (92, "result92"), (93, "result93"), (94, "result94"), (95, "result95"), (100, "result100"), (101, "result101"), (102, "result102"), (103, "result103"), (108, "result108"), (109, "result109"), (110, "result110"), (111, "result111"), (116, "result116"), (117, "result117"), (118, "result118"), (119, "result119"), (124, "result124"), (125, "result125"), (126, "result126"), (127, "result127"), (132, "result132"), (133, "result133"), (134, "result134"), (135, "result135"), (140, "result140"), (141, "result141"), (142, "result142"), (143, "result143")] [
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
  "R 31",
  "R 32",
  "H 32",
  "R 33",
  "H 33",
  "R 34",
  "H 34",
  "CX 32 31",
  "CX 33 31",
  "CX 34 31",
  "H 31",
  "H 32",
  "H 33",
  "H 34",
  "CZ 31 0",
  "CZ 32 1",
  "CZ 33 3",
  "CZ 34 5",
  "result52 = MX 31",
  "result53 = MX 32",
  "result54 = MX 33",
  "result55 = MX 34",
  "R 35",
  "R 36",
  "H 36",
  "R 37",
  "H 37",
  "R 38",
  "H 38",
  "CX 36 35",
  "CX 37 35",
  "CX 38 35",
  "H 35",
  "H 36",
  "H 37",
  "H 38",
  "CZ 35 1",
  "CZ 36 2",
  "CZ 37 3",
  "CZ 38 4",
  "result60 = MX 35",
  "result61 = MX 36",
  "result62 = MX 37",
  "result63 = MX 38",
  "R 39",
  "R 40",
  "H 40",
  "R 41",
  "H 41",
  "R 42",
  "H 42",
  "CX 40 39",
  "CX 41 39",
  "CX 42 39",
  "H 39",
  "H 40",
  "H 41",
  "H 42",
  "CZ 39 3",
  "CZ 40 4",
  "CZ 41 5",
  "CZ 42 6",
  "result68 = MX 39",
  "result69 = MX 40",
  "result70 = MX 41",
  "result71 = MX 42",
  "R 43",
  "R 44",
  "H 44",
  "R 45",
  "H 45",
  "R 46",
  "H 46",
  "CX 44 43",
  "CX 45 43",
  "CX 46 43",
  "H 43",
  "H 44",
  "H 45",
  "H 46",
  "CX 43 0",
  "CX 44 1",
  "CX 45 3",
  "CX 46 5",
  "result76 = MX 43",
  "result77 = MX 44",
  "result78 = MX 45",
  "result79 = MX 46",
  "R 47",
  "R 48",
  "H 48",
  "R 49",
  "H 49",
  "R 50",
  "H 50",
  "CX 48 47",
  "CX 49 47",
  "CX 50 47",
  "H 47",
  "H 48",
  "H 49",
  "H 50",
  "CX 47 1",
  "CX 48 2",
  "CX 49 3",
  "CX 50 4",
  "result84 = MX 47",
  "result85 = MX 48",
  "result86 = MX 49",
  "result87 = MX 50",
  "R 51",
  "R 52",
  "H 52",
  "R 53",
  "H 53",
  "R 54",
  "H 54",
  "CX 52 51",
  "CX 53 51",
  "CX 54 51",
  "H 51",
  "H 52",
  "H 53",
  "H 54",
  "CX 51 3",
  "CX 52 4",
  "CX 53 5",
  "CX 54 6",
  "result92 = MX 51",
  "result93 = MX 52",
  "result94 = MX 53",
  "result95 = MX 54",
  "IF (result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71) {",
  "    R 55",
  "    R 56",
  "    H 56",
  "    R 57",
  "    H 57",
  "    R 58",
  "    H 58",
  "    CX 56 55",
  "    CX 57 55",
  "    CX 58 55",
  "    H 55",
  "    H 56",
  "    H 57",
  "    H 58",
  "    CZ 55 0",
  "    CZ 56 1",
  "    CZ 57 3",
  "    CZ 58 5",
  "    result100 = MX 55",
  "    result101 = MX 56",
  "    result102 = MX 57",
  "    result103 = MX 58",
  "    R 59",
  "    R 60",
  "    H 60",
  "    R 61",
  "    H 61",
  "    R 62",
  "    H 62",
  "    CX 60 59",
  "    CX 61 59",
  "    CX 62 59",
  "    H 59",
  "    H 60",
  "    H 61",
  "    H 62",
  "    CZ 59 1",
  "    CZ 60 2",
  "    CZ 61 3",
  "    CZ 62 4",
  "    result108 = MX 59",
  "    result109 = MX 60",
  "    result110 = MX 61",
  "    result111 = MX 62",
  "    R 63",
  "    R 64",
  "    H 64",
  "    R 65",
  "    H 65",
  "    R 66",
  "    H 66",
  "    CX 64 63",
  "    CX 65 63",
  "    CX 66 63",
  "    H 63",
  "    H 64",
  "    H 65",
  "    H 66",
  "    CZ 63 3",
  "    CZ 64 4",
  "    CZ 65 5",
  "    CZ 66 6",
  "    result116 = MX 63",
  "    result117 = MX 64",
  "    result118 = MX 65",
  "    result119 = MX 66",
  "    R 67",
  "    R 68",
  "    H 68",
  "    R 69",
  "    H 69",
  "    R 70",
  "    H 70",
  "    CX 68 67",
  "    CX 69 67",
  "    CX 70 67",
  "    H 67",
  "    H 68",
  "    H 69",
  "    H 70",
  "    CX 67 0",
  "    CX 68 1",
  "    CX 69 3",
  "    CX 70 5",
  "    result124 = MX 67",
  "    result125 = MX 68",
  "    result126 = MX 69",
  "    result127 = MX 70",
  "    R 71",
  "    R 72",
  "    H 72",
  "    R 73",
  "    H 73",
  "    R 74",
  "    H 74",
  "    CX 72 71",
  "    CX 73 71",
  "    CX 74 71",
  "    H 71",
  "    H 72",
  "    H 73",
  "    H 74",
  "    CX 71 1",
  "    CX 72 2",
  "    CX 73 3",
  "    CX 74 4",
  "    result132 = MX 71",
  "    result133 = MX 72",
  "    result134 = MX 73",
  "    result135 = MX 74",
  "    R 75",
  "    R 76",
  "    H 76",
  "    R 77",
  "    H 77",
  "    R 78",
  "    H 78",
  "    CX 76 75",
  "    CX 77 75",
  "    CX 78 75",
  "    H 75",
  "    H 76",
  "    H 77",
  "    H 78",
  "    CX 75 3",
  "    CX 76 4",
  "    CX 77 5",
  "    CX 78 6",
  "    result140 = MX 75",
  "    result141 = MX 76",
  "    result142 = MX 77",
  "    result143 = MX 78",
  "} ELSE {",
  "    LET result100 = 0",
  "    LET result101 = 0",
  "    LET result102 = 0",
  "    LET result103 = 0",
  "    LET result108 = 0",
  "    LET result109 = 0",
  "    LET result110 = 0",
  "    LET result111 = 0",
  "    LET result116 = 0",
  "    LET result117 = 0",
  "    LET result118 = 0",
  "    LET result119 = 0",
  "    LET result124 = 0",
  "    LET result125 = 0",
  "    LET result126 = 0",
  "    LET result127 = 0",
  "    LET result132 = 0",
  "    LET result133 = 0",
  "    LET result134 = 0",
  "    LET result135 = 0",
  "    LET result140 = 0",
  "    LET result141 = 0",
  "    LET result142 = 0",
  "    LET result143 = 0",
  "}"]

/-- The circuit, and what its names are. -/
def program : Program 79 where
  circuit := circuit
  inputs := [{ name := "q", qubits := [0, 1, 2, 3, 4, 5, 6], code := some code1 }]
  outputs := [{ name := "q", qubits := [0, 1, 2, 3, 4, 5, 6], code := some code1 },
    { name := "u", bits := [(.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000)) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000))) (.sum 0b1111000000000000000000000000000000000000000000000000000000000000000000000000000000000000))), (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000)) (.sum 0b11110000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000)) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000))) (.sum 0b11110000000000000000000000000000000000000000000000000000000000000000000000000000))), (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000)) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000))) (.sum 0b111100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000))), (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000)) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000))) (.sum 0b1111000000000000000000000000000000000000000000000000000000000000))), (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000)) (.sum 0b11110000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000)) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000))) (.sum 0b11110000000000000000000000000000000000000000000000000000))), (.xor (.and (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000)) (.and (.not (.or (.or (.or (.or (.or (.sum 0b1111000000000000000000000000000000000000000000001111000000000000000000000000000000000000) (.sum 0b11110000000000000000000000000000000000000000000011110000000000000000000000000000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000000000000000000000000000)) (.sum 0b1111000000000000000000000000000000000000000000001111000000000000)) (.sum 0b11110000000000000000000000000000000000000000000011110000)) (.sum 0b111100000000000000000000000000000000000000000000111100000000000000000000))) (.sum 0b111100000000000000000000000000000000000000000000000000000000000000000000)))] }]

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
#guard program.names [(4, "shorRound_CatZ_m[0]"), (5, "shorRound_CatZ_m[1]"), (6, "shorRound_CatZ_m[2]"), (7, "shorRound_CatZ_m[3]"), (12, "result12"), (13, "result13"), (14, "result14"), (15, "result15"), (20, "result20"), (21, "result21"), (22, "result22"), (23, "result23"), (28, "shorRound_CatX_m[0]"), (29, "shorRound_CatX_m[1]"), (30, "shorRound_CatX_m[2]"), (31, "shorRound_CatX_m[3]"), (36, "result36"), (37, "result37"), (38, "result38"), (39, "result39"), (44, "result44"), (45, "result45"), (46, "result46"), (47, "result47"), (52, "result52"), (53, "result53"), (54, "result54"), (55, "result55"), (60, "result60"), (61, "result61"), (62, "result62"), (63, "result63"), (68, "result68"), (69, "result69"), (70, "result70"), (71, "result71"), (76, "result76"), (77, "result77"), (78, "result78"), (79, "result79"), (84, "result84"), (85, "result85"), (86, "result86"), (87, "result87"), (92, "result92"), (93, "result93"), (94, "result94"), (95, "result95"), (100, "result100"), (101, "result101"), (102, "result102"), (103, "result103"), (108, "result108"), (109, "result109"), (110, "result110"), (111, "result111"), (116, "result116"), (117, "result117"), (118, "result118"), (119, "result119"), (124, "result124"), (125, "result125"), (126, "result126"), (127, "result127"), (132, "result132"), (133, "result133"), (134, "result134"), (135, "result135"), (140, "result140"), (141, "result141"), (142, "result142"), (143, "result143")] ["q : Color(3) = 0, 1, 2, 3, 4, 5, 6"] ["q : Color(3) = 0, 1, 2, 3, 4, 5, 6", "u = (((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result132 ^ result133 ^ result134 ^ result135)) ^ (!((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result84 ^ result85 ^ result86 ^ result87)), (((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result124 ^ result125 ^ result126 ^ result127)) ^ (!((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result76 ^ result77 ^ result78 ^ result79)), (((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result140 ^ result141 ^ result142 ^ result143)) ^ (!((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result92 ^ result93 ^ result94 ^ result95)), (((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result108 ^ result109 ^ result110 ^ result111)) ^ (!((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result60 ^ result61 ^ result62 ^ result63)), (((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result100 ^ result101 ^ result102 ^ result103)) ^ (!((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result52 ^ result53 ^ result54 ^ result55)), (((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result116 ^ result117 ^ result118 ^ result119)) ^ (!((result36 ^ result37 ^ result38 ^ result39 ^ result84 ^ result85 ^ result86 ^ result87) | (shorRound_CatX_m[0] ^ shorRound_CatX_m[1] ^ shorRound_CatX_m[2] ^ shorRound_CatX_m[3] ^ result76 ^ result77 ^ result78 ^ result79) | (result44 ^ result45 ^ result46 ^ result47 ^ result92 ^ result93 ^ result94 ^ result95) | (result12 ^ result13 ^ result14 ^ result15 ^ result60 ^ result61 ^ result62 ^ result63) | (shorRound_CatZ_m[0] ^ shorRound_CatZ_m[1] ^ shorRound_CatZ_m[2] ^ shorRound_CatZ_m[3] ^ result52 ^ result53 ^ result54 ^ result55) | (result20 ^ result21 ^ result22 ^ result23 ^ result68 ^ result69 ^ result70 ^ result71)) & (result68 ^ result69 ^ result70 ^ result71))"]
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
def given : List (Word 79) := [
  ⟨0, 0x1e#79, 0x0#79⟩,
  ⟨0, 0x2b#79, 0x0#79⟩,
  ⟨0, 0x78#79, 0x0#79⟩,
  ⟨0, 0x0#79, 0x1e#79⟩,
  ⟨0, 0x0#79, 0x2b#79⟩,
  ⟨0, 0x0#79, 0x78#79⟩]

/-- Certain: ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] = 0 -/
theorem certain1 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b11110000) :=
  H_short (A' := ⟨0, 0x0#79, 0x2b#79⟩) 0b10000 (by decide +kernel) (by decide +kernel)

/-- Certain: ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] = 0 -/
theorem certain2 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b1111000000000000) :=
  H_short (A' := ⟨0, 0x0#79, 0x1e#79⟩) 0b1000 (by decide +kernel) (by decide +kernel)

/-- Certain: ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] = 0 -/
theorem certain3 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b111100000000000000000000) :=
  H_short (A' := ⟨0, 0x0#79, 0x78#79⟩) 0b100000 (by decide +kernel) (by decide +kernel)

/-- Certain: ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] = 0 -/
theorem certain4 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b11110000000000000000000000000000) :=
  H_short (A' := ⟨0, 0x2b#79, 0x0#79⟩) 0b10 (by decide +kernel) (by decide +kernel)

/-- Certain: ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] = 0 -/
theorem certain5 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b1111000000000000000000000000000000000000) :=
  H_short (A' := ⟨0, 0x1e#79, 0x0#79⟩) 0b1 (by decide +kernel) (by decide +kernel)

/-- Certain: ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] = 0 -/
theorem certain6 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b111100000000000000000000000000000000000000000000) :=
  H_short (A' := ⟨0, 0x78#79, 0x0#79⟩) 0b100 (by decide +kernel) (by decide +kernel)

/-- Certain: ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] = 0 -/
theorem certain7 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b11110000000000000000000000000000000000000000000000000000) :=
  H_short (A' := ⟨0, 0x0#79, 0x2b#79⟩) 0b10000 (by decide +kernel) (by decide +kernel)

/-- Certain: ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] = 0 -/
theorem certain8 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b1111000000000000000000000000000000000000000000000000000000000000) :=
  H_short (A' := ⟨0, 0x0#79, 0x1e#79⟩) 0b1000 (by decide +kernel) (by decide +kernel)

/-- Certain: ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] = 0 -/
theorem certain9 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b111100000000000000000000000000000000000000000000000000000000000000000000) :=
  H_short (A' := ⟨0, 0x0#79, 0x78#79⟩) 0b100000 (by decide +kernel) (by decide +kernel)

/-- Certain: ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] = 0 -/
theorem certain10 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b11110000000000000000000000000000000000000000000000000000000000000000000000000000) :=
  H_short (A' := ⟨0, 0x2b#79, 0x0#79⟩) 0b10 (by decide +kernel) (by decide +kernel)

/-- Certain: ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] = 0 -/
theorem certain11 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b1111000000000000000000000000000000000000000000000000000000000000000000000000000000000000) :=
  H_short (A' := ⟨0, 0x1e#79, 0x0#79⟩) 0b1 (by decide +kernel) (by decide +kernel)

/-- Certain: ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] = 0 -/
theorem certain12 :
    OnIf given circuit [] (Word.one.sg false) (.is .one 0b111100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000) :=
  H_short (A' := ⟨0, 0x78#79, 0x0#79⟩) 0b100 (by decide +kernel) (by decide +kernel)

/-- 1 ↦ IXXXXII(q) -/
theorem check1 : On given circuit .one (.is ⟨0, 0x1e#79, 0x0#79⟩ 0b0) :=
  .all <| H_short (A' := ⟨0, 0x1e#79, 0x0#79⟩) 0b1 (by decide +kernel) (by decide +kernel)

/-- 1 ↦ XXIXIXI(q) -/
theorem check2 : On given circuit .one (.is ⟨0, 0x2b#79, 0x0#79⟩ 0b0) :=
  .all <| H_short (A' := ⟨0, 0x2b#79, 0x0#79⟩) 0b10 (by decide +kernel) (by decide +kernel)

/-- 1 ↦ IIIXXXX(q) -/
theorem check3 : On given circuit .one (.is ⟨0, 0x78#79, 0x0#79⟩ 0b0) :=
  .all <| H_short (A' := ⟨0, 0x78#79, 0x0#79⟩) 0b100 (by decide +kernel) (by decide +kernel)

/-- 1 ↦ IZZZZII(q) -/
theorem check4 : On given circuit .one (.is ⟨0, 0x0#79, 0x1e#79⟩ 0b0) :=
  .all <| H_short (A' := ⟨0, 0x0#79, 0x1e#79⟩) 0b1000 (by decide +kernel) (by decide +kernel)

/-- 1 ↦ ZZIZIZI(q) -/
theorem check5 : On given circuit .one (.is ⟨0, 0x0#79, 0x2b#79⟩ 0b0) :=
  .all <| H_short (A' := ⟨0, 0x0#79, 0x2b#79⟩) 0b10000 (by decide +kernel) (by decide +kernel)

/-- 1 ↦ IIIZZZZ(q) -/
theorem check6 : On given circuit .one (.is ⟨0, 0x0#79, 0x78#79⟩ 0b0) :=
  .all <| H_short (A' := ⟨0, 0x0#79, 0x78#79⟩) 0b100000 (by decide +kernel) (by decide +kernel)

def flow1_lines : Derivation 79 :=
  -- { XXXIIII(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x7#79, 0x0#79⟩ 0b0) <|
  -- { XXXIIII(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x7#79, 0x0#79⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#79, 0x0#79⟩ ;; .meas ⟨0, 0x100#79, 0x0#79⟩ ;; .meas ⟨0, 0x200#79, 0x0#79⟩ ;; .meas ⟨0, 0x400#79, 0x0#79⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000#79, 0x0#79⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000#79, 0x0#79⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#79, 0x0#79⟩ ;; .meas ⟨0, 0x100000#79, 0x0#79⟩ ;; .meas ⟨0, 0x200000#79, 0x0#79⟩ ;; .meas ⟨0, 0x400000#79, 0x0#79⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000000#79, 0x0#79⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000000#79, 0x0#79⟩ ;; .skip) <|
  -- { XXXIIII(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x7#79, 0x0#79⟩ 0b0) <|
  -- { XXXIIII(q) }  q, u ← ShorRound(q)
  H_seq (.is ⟨0, 0x7#79, 0x0#79⟩ 0b0) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x100000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x200000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x400000000#79, 0x0#79⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000000000#79, 0x0#79⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000000000#79, 0x0#79⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x100000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x200000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x400000000000#79, 0x0#79⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000000000000#79, 0x0#79⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000000000000#79, 0x0#79⟩ ;; .skip) <|
  -- { XXXIIII(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x7#79, 0x0#79⟩ 0b0) <|
  -- { XXXIIII(q) }  if a ≠ u
  H_if (.is ⟨0, 0x7#79, 0x0#79⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { XXXIIII(q) }  q, u ← ShorRound(q)
  H_seq (.is ⟨0, 0x7#79, 0x0#79⟩ 0b0) (prepare 55 ;; prepare 56 ;; H 56 ;; prepare 57 ;; H 57 ;; prepare 58 ;; H 58 ;; CX 56 55 ;; CX 57 55 ;; CX 58 55 ;; H 55 ;; H 56 ;; H 57 ;; H 58 ;; CZ 55 0 ;; CZ 56 1 ;; CZ 57 3 ;; CZ 58 5 ;; .meas ⟨0, 0x80000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x100000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x200000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x400000000000000#79, 0x0#79⟩ ;; prepare 59 ;; prepare 60 ;; H 60 ;; prepare 61 ;; H 61 ;; prepare 62 ;; H 62 ;; CX 60 59 ;; CX 61 59 ;; CX 62 59 ;; H 59 ;; H 60 ;; H 61 ;; H 62 ;; CZ 59 1 ;; CZ 60 2 ;; CZ 61 3 ;; CZ 62 4 ;; .meas ⟨0, 0x800000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000000000000000#79, 0x0#79⟩ ;; prepare 63 ;; prepare 64 ;; H 64 ;; prepare 65 ;; H 65 ;; prepare 66 ;; H 66 ;; CX 64 63 ;; CX 65 63 ;; CX 66 63 ;; H 63 ;; H 64 ;; H 65 ;; H 66 ;; CZ 63 3 ;; CZ 64 4 ;; CZ 65 5 ;; CZ 66 6 ;; .meas ⟨0, 0x8000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000000000000000#79, 0x0#79⟩ ;; prepare 67 ;; prepare 68 ;; H 68 ;; prepare 69 ;; H 69 ;; prepare 70 ;; H 70 ;; CX 68 67 ;; CX 69 67 ;; CX 70 67 ;; H 67 ;; H 68 ;; H 69 ;; H 70 ;; CX 67 0 ;; CX 68 1 ;; CX 69 3 ;; CX 70 5 ;; .meas ⟨0, 0x80000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x100000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x200000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x400000000000000000#79, 0x0#79⟩ ;; prepare 71 ;; prepare 72 ;; H 72 ;; prepare 73 ;; H 73 ;; prepare 74 ;; H 74 ;; CX 72 71 ;; CX 73 71 ;; CX 74 71 ;; H 71 ;; H 72 ;; H 73 ;; H 74 ;; CX 71 1 ;; CX 72 2 ;; CX 73 3 ;; CX 74 4 ;; .meas ⟨0, 0x800000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000000000000000000#79, 0x0#79⟩ ;; prepare 75 ;; prepare 76 ;; H 76 ;; prepare 77 ;; H 77 ;; prepare 78 ;; H 78 ;; CX 76 75 ;; CX 77 75 ;; CX 78 75 ;; H 75 ;; H 76 ;; H 77 ;; H 78 ;; CX 75 3 ;; CX 76 4 ;; CX 77 5 ;; CX 78 6 ;; .meas ⟨0, 0x8000000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000000000000000000#79, 0x0#79⟩ ;; .skip) <|
  -- { XXXIIII(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x7#79, 0x0#79⟩ 0b0) <|
  .done) (
  .done) <|
  .done

/-- XXXIIII(q) ↦ XXXIIII(q) -/
theorem flow1 : On given circuit (program.before line1) (program.after line1) :=
  .all <| H_lines flow1_lines (A' := ⟨0, 0x7#79, 0x0#79⟩) 0b0 (by decide +kernel) (by decide +kernel)

def flow2_lines : Derivation 79 :=
  -- { ZZZIIII(q) }  rounds ← 0
  H_skip (.is ⟨0, 0x0#79, 0x7#79⟩ 0b0) <|
  -- { ZZZIIII(q) }  q, a ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#79, 0x7#79⟩ 0b0) (prepare 7 ;; prepare 8 ;; H 8 ;; prepare 9 ;; H 9 ;; prepare 10 ;; H 10 ;; CX 8 7 ;; CX 9 7 ;; CX 10 7 ;; H 7 ;; H 8 ;; H 9 ;; H 10 ;; CZ 7 0 ;; CZ 8 1 ;; CZ 9 3 ;; CZ 10 5 ;; .meas ⟨0, 0x80#79, 0x0#79⟩ ;; .meas ⟨0, 0x100#79, 0x0#79⟩ ;; .meas ⟨0, 0x200#79, 0x0#79⟩ ;; .meas ⟨0, 0x400#79, 0x0#79⟩ ;; prepare 11 ;; prepare 12 ;; H 12 ;; prepare 13 ;; H 13 ;; prepare 14 ;; H 14 ;; CX 12 11 ;; CX 13 11 ;; CX 14 11 ;; H 11 ;; H 12 ;; H 13 ;; H 14 ;; CZ 11 1 ;; CZ 12 2 ;; CZ 13 3 ;; CZ 14 4 ;; .meas ⟨0, 0x800#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000#79, 0x0#79⟩ ;; prepare 15 ;; prepare 16 ;; H 16 ;; prepare 17 ;; H 17 ;; prepare 18 ;; H 18 ;; CX 16 15 ;; CX 17 15 ;; CX 18 15 ;; H 15 ;; H 16 ;; H 17 ;; H 18 ;; CZ 15 3 ;; CZ 16 4 ;; CZ 17 5 ;; CZ 18 6 ;; .meas ⟨0, 0x8000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000#79, 0x0#79⟩ ;; prepare 19 ;; prepare 20 ;; H 20 ;; prepare 21 ;; H 21 ;; prepare 22 ;; H 22 ;; CX 20 19 ;; CX 21 19 ;; CX 22 19 ;; H 19 ;; H 20 ;; H 21 ;; H 22 ;; CX 19 0 ;; CX 20 1 ;; CX 21 3 ;; CX 22 5 ;; .meas ⟨0, 0x80000#79, 0x0#79⟩ ;; .meas ⟨0, 0x100000#79, 0x0#79⟩ ;; .meas ⟨0, 0x200000#79, 0x0#79⟩ ;; .meas ⟨0, 0x400000#79, 0x0#79⟩ ;; prepare 23 ;; prepare 24 ;; H 24 ;; prepare 25 ;; H 25 ;; prepare 26 ;; H 26 ;; CX 24 23 ;; CX 25 23 ;; CX 26 23 ;; H 23 ;; H 24 ;; H 25 ;; H 26 ;; CX 23 1 ;; CX 24 2 ;; CX 25 3 ;; CX 26 4 ;; .meas ⟨0, 0x800000#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000000#79, 0x0#79⟩ ;; prepare 27 ;; prepare 28 ;; H 28 ;; prepare 29 ;; H 29 ;; prepare 30 ;; H 30 ;; CX 28 27 ;; CX 29 27 ;; CX 30 27 ;; H 27 ;; H 28 ;; H 29 ;; H 30 ;; CX 27 3 ;; CX 28 4 ;; CX 29 5 ;; CX 30 6 ;; .meas ⟨0, 0x8000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000000#79, 0x0#79⟩ ;; .skip) <|
  -- { ZZZIIII(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#79, 0x7#79⟩ 0b0) <|
  -- { ZZZIIII(q) }  q, u ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#79, 0x7#79⟩ 0b0) (prepare 31 ;; prepare 32 ;; H 32 ;; prepare 33 ;; H 33 ;; prepare 34 ;; H 34 ;; CX 32 31 ;; CX 33 31 ;; CX 34 31 ;; H 31 ;; H 32 ;; H 33 ;; H 34 ;; CZ 31 0 ;; CZ 32 1 ;; CZ 33 3 ;; CZ 34 5 ;; .meas ⟨0, 0x80000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x100000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x200000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x400000000#79, 0x0#79⟩ ;; prepare 35 ;; prepare 36 ;; H 36 ;; prepare 37 ;; H 37 ;; prepare 38 ;; H 38 ;; CX 36 35 ;; CX 37 35 ;; CX 38 35 ;; H 35 ;; H 36 ;; H 37 ;; H 38 ;; CZ 35 1 ;; CZ 36 2 ;; CZ 37 3 ;; CZ 38 4 ;; .meas ⟨0, 0x800000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000000000#79, 0x0#79⟩ ;; prepare 39 ;; prepare 40 ;; H 40 ;; prepare 41 ;; H 41 ;; prepare 42 ;; H 42 ;; CX 40 39 ;; CX 41 39 ;; CX 42 39 ;; H 39 ;; H 40 ;; H 41 ;; H 42 ;; CZ 39 3 ;; CZ 40 4 ;; CZ 41 5 ;; CZ 42 6 ;; .meas ⟨0, 0x8000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000000000#79, 0x0#79⟩ ;; prepare 43 ;; prepare 44 ;; H 44 ;; prepare 45 ;; H 45 ;; prepare 46 ;; H 46 ;; CX 44 43 ;; CX 45 43 ;; CX 46 43 ;; H 43 ;; H 44 ;; H 45 ;; H 46 ;; CX 43 0 ;; CX 44 1 ;; CX 45 3 ;; CX 46 5 ;; .meas ⟨0, 0x80000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x100000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x200000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x400000000000#79, 0x0#79⟩ ;; prepare 47 ;; prepare 48 ;; H 48 ;; prepare 49 ;; H 49 ;; prepare 50 ;; H 50 ;; CX 48 47 ;; CX 49 47 ;; CX 50 47 ;; H 47 ;; H 48 ;; H 49 ;; H 50 ;; CX 47 1 ;; CX 48 2 ;; CX 49 3 ;; CX 50 4 ;; .meas ⟨0, 0x800000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000000000000#79, 0x0#79⟩ ;; prepare 51 ;; prepare 52 ;; H 52 ;; prepare 53 ;; H 53 ;; prepare 54 ;; H 54 ;; CX 52 51 ;; CX 53 51 ;; CX 54 51 ;; H 51 ;; H 52 ;; H 53 ;; H 54 ;; CX 51 3 ;; CX 52 4 ;; CX 53 5 ;; CX 54 6 ;; .meas ⟨0, 0x8000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000000000000#79, 0x0#79⟩ ;; .skip) <|
  -- { ZZZIIII(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#79, 0x7#79⟩ 0b0) <|
  -- { ZZZIIII(q) }  if a ≠ u
  H_if (.is ⟨0, 0x0#79, 0x7#79⟩ 0b0) (.or (.or (.or (.or (.or (.xor (.back 59) (.xor (.back 58) (.xor (.back 57) (.xor (.back 56) (.xor (.back 11) (.xor (.back 10) (.xor (.back 9) (.back 8)))))))) (.xor (.back 67) (.xor (.back 66) (.xor (.back 65) (.xor (.back 64) (.xor (.back 19) (.xor (.back 18) (.xor (.back 17) (.back 16))))))))) (.xor (.back 51) (.xor (.back 50) (.xor (.back 49) (.xor (.back 48) (.xor (.back 3) (.xor (.back 2) (.xor (.back 1) (.back 0))))))))) (.xor (.back 83) (.xor (.back 82) (.xor (.back 81) (.xor (.back 80) (.xor (.back 35) (.xor (.back 34) (.xor (.back 33) (.back 32))))))))) (.xor (.back 91) (.xor (.back 90) (.xor (.back 89) (.xor (.back 88) (.xor (.back 43) (.xor (.back 42) (.xor (.back 41) (.back 40))))))))) (.xor (.back 75) (.xor (.back 74) (.xor (.back 73) (.xor (.back 72) (.xor (.back 27) (.xor (.back 26) (.xor (.back 25) (.back 24))))))))) (
  -- { ZZZIIII(q) }  q, u ← ShorRound(q)
  H_seq (.is ⟨0, 0x0#79, 0x7#79⟩ 0b0) (prepare 55 ;; prepare 56 ;; H 56 ;; prepare 57 ;; H 57 ;; prepare 58 ;; H 58 ;; CX 56 55 ;; CX 57 55 ;; CX 58 55 ;; H 55 ;; H 56 ;; H 57 ;; H 58 ;; CZ 55 0 ;; CZ 56 1 ;; CZ 57 3 ;; CZ 58 5 ;; .meas ⟨0, 0x80000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x100000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x200000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x400000000000000#79, 0x0#79⟩ ;; prepare 59 ;; prepare 60 ;; H 60 ;; prepare 61 ;; H 61 ;; prepare 62 ;; H 62 ;; CX 60 59 ;; CX 61 59 ;; CX 62 59 ;; H 59 ;; H 60 ;; H 61 ;; H 62 ;; CZ 59 1 ;; CZ 60 2 ;; CZ 61 3 ;; CZ 62 4 ;; .meas ⟨0, 0x800000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000000000000000#79, 0x0#79⟩ ;; prepare 63 ;; prepare 64 ;; H 64 ;; prepare 65 ;; H 65 ;; prepare 66 ;; H 66 ;; CX 64 63 ;; CX 65 63 ;; CX 66 63 ;; H 63 ;; H 64 ;; H 65 ;; H 66 ;; CZ 63 3 ;; CZ 64 4 ;; CZ 65 5 ;; CZ 66 6 ;; .meas ⟨0, 0x8000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000000000000000#79, 0x0#79⟩ ;; prepare 67 ;; prepare 68 ;; H 68 ;; prepare 69 ;; H 69 ;; prepare 70 ;; H 70 ;; CX 68 67 ;; CX 69 67 ;; CX 70 67 ;; H 67 ;; H 68 ;; H 69 ;; H 70 ;; CX 67 0 ;; CX 68 1 ;; CX 69 3 ;; CX 70 5 ;; .meas ⟨0, 0x80000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x100000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x200000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x400000000000000000#79, 0x0#79⟩ ;; prepare 71 ;; prepare 72 ;; H 72 ;; prepare 73 ;; H 73 ;; prepare 74 ;; H 74 ;; CX 72 71 ;; CX 73 71 ;; CX 74 71 ;; H 71 ;; H 72 ;; H 73 ;; H 74 ;; CX 71 1 ;; CX 72 2 ;; CX 73 3 ;; CX 74 4 ;; .meas ⟨0, 0x800000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x1000000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x2000000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x4000000000000000000#79, 0x0#79⟩ ;; prepare 75 ;; prepare 76 ;; H 76 ;; prepare 77 ;; H 77 ;; prepare 78 ;; H 78 ;; CX 76 75 ;; CX 77 75 ;; CX 78 75 ;; H 75 ;; H 76 ;; H 77 ;; H 78 ;; CX 75 3 ;; CX 76 4 ;; CX 77 5 ;; CX 78 6 ;; .meas ⟨0, 0x8000000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x10000000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x20000000000000000000#79, 0x0#79⟩ ;; .meas ⟨0, 0x40000000000000000000#79, 0x0#79⟩ ;; .skip) <|
  -- { ZZZIIII(q) }  rounds ← rounds + 1
  H_skip (.is ⟨0, 0x0#79, 0x7#79⟩ 0b0) <|
  .done) (
  .done) <|
  .done

/-- ZZZIIII(q) ↦ ZZZIIII(q) -/
theorem flow2 : On given circuit (program.before line2) (program.after line2) :=
  .all <| H_lines flow2_lines (A' := ⟨0, 0x0#79, 0x7#79⟩) 0b0 (by decide +kernel) (by decide +kernel)

/-- IXXXXII(q) ↦ if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) -/
theorem flow3 : On given circuit (program.before line3) (program.after line3) :=
  .all <| H_cases 0b11110000
    (H_never certain1 (by decide +kernel) (by decide +kernel) (by decide +kernel))
    (H_cases 0b1111000000000000
      (H_never certain2 (by decide +kernel) (by decide +kernel) (by decide +kernel))
      (H_cases 0b111100000000000000000000
        (H_never certain3 (by decide +kernel) (by decide +kernel) (by decide +kernel))
        (H_cases 0b11110000000000000000000000000000
          (H_never certain4 (by decide +kernel) (by decide +kernel) (by decide +kernel))
          (H_cases 0b1111000000000000000000000000000000000000
            (H_never certain5 (by decide +kernel) (by decide +kernel) (by decide +kernel))
            (H_cases 0b111100000000000000000000000000000000000000000000
              (H_never certain6 (by decide +kernel) (by decide +kernel) (by decide +kernel))
              (H_cases 0b11110000000000000000000000000000000000000000000000000000
                (H_never certain7 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                (H_cases 0b1111000000000000000000000000000000000000000000000000000000000000
                  (H_never certain8 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                  (H_cases 0b111100000000000000000000000000000000000000000000000000000000000000000000
                    (H_never certain9 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                    (H_cases 0b11110000000000000000000000000000000000000000000000000000000000000000000000000000
                      (H_never certain10 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                      (H_cases 0b1111000000000000000000000000000000000000000000000000000000000000000000000000000000000000
                        (H_never certain11 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                        (H_cases 0b111100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
                          (H_never certain12 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                          (H_short (A' := ⟨0, 0x0#79, 0x0#79⟩) 0b1 (by decide +kernel) (by decide +kernel)))))))))))))

/-- XXIXIXI(q) ↦ if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) -/
theorem flow4 : On given circuit (program.before line4) (program.after line4) :=
  .all <| H_cases 0b11110000
    (H_never certain1 (by decide +kernel) (by decide +kernel) (by decide +kernel))
    (H_cases 0b1111000000000000
      (H_never certain2 (by decide +kernel) (by decide +kernel) (by decide +kernel))
      (H_cases 0b111100000000000000000000
        (H_never certain3 (by decide +kernel) (by decide +kernel) (by decide +kernel))
        (H_cases 0b11110000000000000000000000000000
          (H_never certain4 (by decide +kernel) (by decide +kernel) (by decide +kernel))
          (H_cases 0b1111000000000000000000000000000000000000
            (H_never certain5 (by decide +kernel) (by decide +kernel) (by decide +kernel))
            (H_cases 0b111100000000000000000000000000000000000000000000
              (H_never certain6 (by decide +kernel) (by decide +kernel) (by decide +kernel))
              (H_cases 0b11110000000000000000000000000000000000000000000000000000
                (H_never certain7 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                (H_cases 0b1111000000000000000000000000000000000000000000000000000000000000
                  (H_never certain8 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                  (H_cases 0b111100000000000000000000000000000000000000000000000000000000000000000000
                    (H_never certain9 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                    (H_cases 0b11110000000000000000000000000000000000000000000000000000000000000000000000000000
                      (H_never certain10 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                      (H_cases 0b1111000000000000000000000000000000000000000000000000000000000000000000000000000000000000
                        (H_never certain11 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                        (H_cases 0b111100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
                          (H_never certain12 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                          (H_short (A' := ⟨0, 0x0#79, 0x0#79⟩) 0b10 (by decide +kernel) (by decide +kernel)))))))))))))

/-- IIIXXXX(q) ↦ if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) else (−1)^(ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3]) -/
theorem flow5 : On given circuit (program.before line5) (program.after line5) :=
  .all <| H_cases 0b11110000
    (H_never certain1 (by decide +kernel) (by decide +kernel) (by decide +kernel))
    (H_cases 0b1111000000000000
      (H_never certain2 (by decide +kernel) (by decide +kernel) (by decide +kernel))
      (H_cases 0b111100000000000000000000
        (H_never certain3 (by decide +kernel) (by decide +kernel) (by decide +kernel))
        (H_cases 0b11110000000000000000000000000000
          (H_never certain4 (by decide +kernel) (by decide +kernel) (by decide +kernel))
          (H_cases 0b1111000000000000000000000000000000000000
            (H_never certain5 (by decide +kernel) (by decide +kernel) (by decide +kernel))
            (H_cases 0b111100000000000000000000000000000000000000000000
              (H_never certain6 (by decide +kernel) (by decide +kernel) (by decide +kernel))
              (H_cases 0b11110000000000000000000000000000000000000000000000000000
                (H_never certain7 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                (H_cases 0b1111000000000000000000000000000000000000000000000000000000000000
                  (H_never certain8 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                  (H_cases 0b111100000000000000000000000000000000000000000000000000000000000000000000
                    (H_never certain9 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                    (H_cases 0b11110000000000000000000000000000000000000000000000000000000000000000000000000000
                      (H_never certain10 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                      (H_cases 0b1111000000000000000000000000000000000000000000000000000000000000000000000000000000000000
                        (H_never certain11 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                        (H_cases 0b111100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
                          (H_never certain12 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                          (H_short (A' := ⟨0, 0x0#79, 0x0#79⟩) 0b100 (by decide +kernel) (by decide +kernel)))))))))))))

/-- IZZZZII(q) ↦ if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) -/
theorem flow6 : On given circuit (program.before line6) (program.after line6) :=
  .all <| H_cases 0b11110000
    (H_never certain1 (by decide +kernel) (by decide +kernel) (by decide +kernel))
    (H_cases 0b1111000000000000
      (H_never certain2 (by decide +kernel) (by decide +kernel) (by decide +kernel))
      (H_cases 0b111100000000000000000000
        (H_never certain3 (by decide +kernel) (by decide +kernel) (by decide +kernel))
        (H_cases 0b11110000000000000000000000000000
          (H_never certain4 (by decide +kernel) (by decide +kernel) (by decide +kernel))
          (H_cases 0b1111000000000000000000000000000000000000
            (H_never certain5 (by decide +kernel) (by decide +kernel) (by decide +kernel))
            (H_cases 0b111100000000000000000000000000000000000000000000
              (H_never certain6 (by decide +kernel) (by decide +kernel) (by decide +kernel))
              (H_cases 0b11110000000000000000000000000000000000000000000000000000
                (H_never certain7 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                (H_cases 0b1111000000000000000000000000000000000000000000000000000000000000
                  (H_never certain8 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                  (H_cases 0b111100000000000000000000000000000000000000000000000000000000000000000000
                    (H_never certain9 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                    (H_cases 0b11110000000000000000000000000000000000000000000000000000000000000000000000000000
                      (H_never certain10 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                      (H_cases 0b1111000000000000000000000000000000000000000000000000000000000000000000000000000000000000
                        (H_never certain11 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                        (H_cases 0b111100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
                          (H_never certain12 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                          (H_short (A' := ⟨0, 0x0#79, 0x0#79⟩) 0b1000 (by decide +kernel) (by decide +kernel)))))))))))))

/-- ZZIZIZI(q) ↦ if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) -/
theorem flow7 : On given circuit (program.before line7) (program.after line7) :=
  .all <| H_cases 0b11110000
    (H_never certain1 (by decide +kernel) (by decide +kernel) (by decide +kernel))
    (H_cases 0b1111000000000000
      (H_never certain2 (by decide +kernel) (by decide +kernel) (by decide +kernel))
      (H_cases 0b111100000000000000000000
        (H_never certain3 (by decide +kernel) (by decide +kernel) (by decide +kernel))
        (H_cases 0b11110000000000000000000000000000
          (H_never certain4 (by decide +kernel) (by decide +kernel) (by decide +kernel))
          (H_cases 0b1111000000000000000000000000000000000000
            (H_never certain5 (by decide +kernel) (by decide +kernel) (by decide +kernel))
            (H_cases 0b111100000000000000000000000000000000000000000000
              (H_never certain6 (by decide +kernel) (by decide +kernel) (by decide +kernel))
              (H_cases 0b11110000000000000000000000000000000000000000000000000000
                (H_never certain7 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                (H_cases 0b1111000000000000000000000000000000000000000000000000000000000000
                  (H_never certain8 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                  (H_cases 0b111100000000000000000000000000000000000000000000000000000000000000000000
                    (H_never certain9 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                    (H_cases 0b11110000000000000000000000000000000000000000000000000000000000000000000000000000
                      (H_never certain10 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                      (H_cases 0b1111000000000000000000000000000000000000000000000000000000000000000000000000000000000000
                        (H_never certain11 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                        (H_cases 0b111100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
                          (H_never certain12 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                          (H_short (A' := ⟨0, 0x0#79, 0x0#79⟩) 0b10000 (by decide +kernel) (by decide +kernel)))))))))))))

/-- IIIZZZZ(q) ↦ if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else if ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] ⊕ ShorRound.CatX.m[0] ⊕ ShorRound.CatX.m[1] ⊕ ShorRound.CatX.m[2] ⊕ ShorRound.CatX.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else if ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] ⊕ ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3] then (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) else (−1)^(ShorRound.CatZ.m[0] ⊕ ShorRound.CatZ.m[1] ⊕ ShorRound.CatZ.m[2] ⊕ ShorRound.CatZ.m[3]) -/
theorem flow8 : On given circuit (program.before line8) (program.after line8) :=
  .all <| H_cases 0b11110000
    (H_never certain1 (by decide +kernel) (by decide +kernel) (by decide +kernel))
    (H_cases 0b1111000000000000
      (H_never certain2 (by decide +kernel) (by decide +kernel) (by decide +kernel))
      (H_cases 0b111100000000000000000000
        (H_never certain3 (by decide +kernel) (by decide +kernel) (by decide +kernel))
        (H_cases 0b11110000000000000000000000000000
          (H_never certain4 (by decide +kernel) (by decide +kernel) (by decide +kernel))
          (H_cases 0b1111000000000000000000000000000000000000
            (H_never certain5 (by decide +kernel) (by decide +kernel) (by decide +kernel))
            (H_cases 0b111100000000000000000000000000000000000000000000
              (H_never certain6 (by decide +kernel) (by decide +kernel) (by decide +kernel))
              (H_cases 0b11110000000000000000000000000000000000000000000000000000
                (H_never certain7 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                (H_cases 0b1111000000000000000000000000000000000000000000000000000000000000
                  (H_never certain8 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                  (H_cases 0b111100000000000000000000000000000000000000000000000000000000000000000000
                    (H_never certain9 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                    (H_cases 0b11110000000000000000000000000000000000000000000000000000000000000000000000000000
                      (H_never certain10 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                      (H_cases 0b1111000000000000000000000000000000000000000000000000000000000000000000000000000000000000
                        (H_never certain11 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                        (H_cases 0b111100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
                          (H_never certain12 (by decide +kernel) (by decide +kernel) (by decide +kernel))
                          (H_short (A' := ⟨0, 0x0#79, 0x0#79⟩) 0b100000 (by decide +kernel) (by decide +kernel)))))))))))))

/-- Checks of the blocks at the end. All others are products of these. -/
def wanted : List (Word 79) := [
  ⟨0, 0x1e#79, 0x0#79⟩,
  ⟨0, 0x2b#79, 0x0#79⟩,
  ⟨0, 0x78#79, 0x0#79⟩,
  ⟨0, 0x0#79, 0x1e#79⟩,
  ⟨0, 0x0#79, 0x2b#79⟩,
  ⟨0, 0x0#79, 0x78#79⟩]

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
def counted : Counted 79 := .of circuit <| .pass <| .pass <| .add 1 <| .pass <| .add 1 <| .decide (.pass <| .add 1 <| .done) (.done) <| .done
/-- Without the counter it is the circuit. -/
theorem counted_right : counted.plain = circuit := Counted.of_plain _ _
-- Lean prints what the program does to it.
#guard counted.shown "rounds" = [
  "…",
  "rounds ← rounds + 1",
  "…",
  "rounds ← rounds + 1",
  "if … {",
  "  …",
  "  rounds ← rounds + 1",
  "}"]
/-- 2 ≤ rounds ≤ 3 -/
theorem bound1 : counted.Between 2 3 := Counted.between (by decide +kernel)

#print axioms bound1
#print axioms meets
end LogicalQ.Checked.AdaptiveStrong
