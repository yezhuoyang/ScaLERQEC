import LogicalQ.Experiment
/-!
# Which circuits `Experiment.same` accepts

A theorem has the text `(q, d ← Wait(q)) ∥ Flip(p)`, and Lean knows a circuit with noise.  `same` says that this circuit is that of the text.  Here it is asked about one program with
two measurements, and about circuits that are not that of the text: one operation is marked as ideal, there is noise on another qubit than the text says, or in a program beside `nothing`.
-/
set_option linter.dupNamespace false
namespace LogicalQ.SameNoise
open Noise
open ScalerCore.Clifford (Op)

/-- Two checks of three qubits. -/
def wait : Program 3 where
  circuit := .meas ⟨0, 0x0#3, 0x3#3⟩ ;; .meas ⟨0, 0x0#3, 0x6#3⟩ ;; .skip
  inputs := [{ name := "q", qubits := [0, 1, 2] }]
  outputs := [{ name := "q", qubits := [0, 1, 2] }, { name := "d", bits := [.sum 0b1, .sum 0b10] }]

/-- `at round ↦ {X : p} ; joint ↦ nothing`, or `joint ↦ flip_result(p)` -/
def flip (wrong : Bool) : Model where
  name := "Flip"
  parameters := [(["p"], .number)]
  promises := []
  lets := []
  rules := [⟨.mark "round", [], none, [⟨.choice [([(.X, "")], (.name "p"))] none, .there, ""⟩]⟩,
    ⟨.op [.all .joint], [], none, if wrong then [⟨.wrong (.name "p"), .there, ""⟩] else []⟩]

/-- `q, d ← Wait(q)` with this noise -/
def call (noise : Beside) (d : Called := ⟨"d", none⟩) : Call 3 :=
  { returns := [⟨"q", none⟩, d], calls := "Wait", takes := ["q"], program := wait, noise }
/-- The program once with noise on these qubits. -/
def noisy (qubits : List ℕ) (ideal : Bool := false) : List Noisy :=
  [.line (.mark "round" (qubits.map ([·]))), .noise (.X_ERROR (.name "p")) (qubits.map ([·])), .line (.op .MPP [[0, 1]] ideal), .line (.op .MPP [[1, 2]])]
/-- The program once without noise, or with a second measurement that is not marked. -/
def quiet (second : Bool := true) : List Noisy := [.line (.op .MPP [[0, 1]] true), .line (.op .MPP [[1, 2]] second)]
/-- What the lines of a program with noise measure, and of one without. -/
def checks : List (List Op) := [[.measure false [⟨0, false, true⟩, ⟨1, false, true⟩]], [.measure false [⟨1, false, true⟩, ⟨2, false, true⟩]]]
def given : List (List Op) := [] :: checks

/-- Are these programs that circuit? -/
def asks (runs : List (Turns 3)) (circuit : List Noisy) (given : List (List Op)) (wrong : Bool := false) : Bool :=
  ({ name := "Small", range := [[.num 0 0, .name "p"]], event := .equal (.const true) (.const true), ends := [], input := [], runs, noise := flip wrong, resting := [0, 1, 2], circuit := [⟨1, circuit⟩],
     decoded := "D", decoder := ⟨.skip, 0, 0, 0, [], 0⟩, reads := 1, answer := ("c", 1) } : Experiment 3).same given

/-! ## Noise beside the whole program -/

theorem whole : asks [{ calls := [call .all] }] (noisy [0, 1, 2]) given = true := by decide +kernel
/-- **One operation is marked as ideal**: then the circuit has less noise than the text says. -/
theorem not_ideal : asks [{ calls := [call .all] }] (noisy [0, 1, 2] true) given = false := by decide +kernel
theorem not_fewer_qubits : asks [{ calls := [call .all] }] (noisy [0, 1]) given = false := by decide +kernel
theorem not_quiet : asks [{ calls := [call .all] }] quiet checks = false := by decide +kernel

/-! ## Noise on some qubits -/

def some' (l : List ℕ) : List (Turns 3) := [{ calls := [call (.only (l.map (("q", ·))))] }]
theorem on_two : asks (some' [0, 1]) (noisy [0, 1]) given = true := by decide +kernel
/-- **`on {q[0]}`, and the circuit has noise on `q[0]` and `q[1]`.** -/
theorem not_one : asks (some' [0]) (noisy [0, 1]) given = false := by decide +kernel
theorem not_three : asks (some' [0, 1, 2]) (noisy [0, 1]) given = false := by decide +kernel
theorem not_twice : asks (some' [0, 0]) (noisy [0, 0]) given = false := by decide +kernel
/-- `on {…}` does not say which operations have noise, so a noise with results that are flipped is refused. -/
theorem not_with_wrong : asks (some' [0, 1]) (noisy [0, 1]) given true = false := by decide +kernel

/-! ## No noise -/

theorem nothing : asks [{ calls := [call .nothing] }] quiet checks = true := by decide +kernel
theorem not_a_noisy_result : asks [{ calls := [call .nothing] }] (quiet false) checks = false := by decide +kernel
theorem not_a_round : asks [{ calls := [call .nothing] }] (noisy [0, 1, 2]) given = false := by decide +kernel

/-! ## A loop, and then a program without noise -/

def rounds (many : ℕ) : List (Turns 3) := [{ loop := some ("t", many), calls := [call .all ⟨"a", some "t"⟩] }, { calls := [call .nothing] }]
theorem two_rounds : asks (rounds 2) (noisy [0, 1, 2] ++ (noisy [0, 1, 2] ++ quiet)) (given ++ (given ++ checks)) = true := by decide +kernel
theorem not_three_rounds : asks (rounds 3) (noisy [0, 1, 2] ++ (noisy [0, 1, 2] ++ quiet)) (given ++ (given ++ checks)) = false := by decide +kernel
/-- One round has noise on two qubits only. -/
theorem not_one_round : asks (rounds 2) (noisy [0, 1, 2] ++ (noisy [0, 1] ++ quiet)) (given ++ (given ++ checks)) = false := by decide +kernel

/-! ## Rounds of a memory -/

/-- `|000⟩`, rounds of the two checks, and a measurement of each qubit. -/
def memory : Memory 3 where
  start := { circuit := .prepare 0 ;; .prepare 1 ;; .prepare 2 ;; .skip, inputs := [], outputs := [{ name := "q", qubits := [0, 1, 2] }] }
  round := wait
  finish := { circuit := .meas ⟨0, 0x0#3, 0x1#3⟩ ;; .meas ⟨0, 0x0#3, 0x2#3⟩ ;; .meas ⟨0, 0x0#3, 0x4#3⟩ ;; .skip, inputs := [{ name := "q", qubits := [0, 1, 2] }],
              outputs := [{ name := "L", bits := [.sum 0b1] }, { name := "c", bits := [] }] }
  X := false
  logical := []
  basis := []
  compared := []
  startTime := [some (.prepare 0), some (.prepare 1), some (.prepare 2)]
  roundTime := [some (.meas ⟨0, 0x0#3, 0x3#3⟩), some (.meas ⟨0, 0x0#3, 0x6#3⟩)]
  finishTime := [some (.meas ⟨0, 0x0#3, 0x1#3⟩), some (.meas ⟨0, 0x0#3, 0x2#3⟩), some (.meas ⟨0, 0x0#3, 0x4#3⟩)]
  between := false
/-- `L, s, e ← Memory(rounds)` with this noise -/
def remember (rounds : ℕ) (noise : Beside := .all) : List (Turns 3) :=
  [{ calls := [{ returns := [⟨"L", none⟩, ⟨"s", none⟩, ⟨"e", none⟩], calls := "Memory", takes := [], program := .memory memory rounds, noise }] }]
/-- One round, with a mark on these qubits before it or after its first check. -/
def one (qubits : List ℕ) (late : Bool := false) : List Noisy :=
  let mark := [Noisy.line (.mark "round" (qubits.map ([·]))), .noise (.X_ERROR (.name "p")) (qubits.map ([·]))]
  if late then .line (.op .MPP [[0, 1]]) :: (mark ++ [.line (.op .MPP [[1, 2]])]) else mark ++ [.line (.op .MPP [[0, 1]]), .line (.op .MPP [[1, 2]])]
def start : Noisy := .line (.op .R [[0], [1], [2]])
def finish : Noisy := .line (.op .M [[0], [1], [2]])
/-- What the lines `MPP` measure, with a mark in each round. -/
def measured (late : Bool := false) : List (List Op) := if late then [checks[0], [], checks[1]] else [] :: checks
/-- Are two rounds of the memory this circuit? -/
def two (circuit : List Noisy) (given : List (List Op)) (noise : Beside := .all) : Bool := asks (remember 2 noise) circuit given

/-- **`at round` is before each round of a memory**, on all qubits of the block. -/
theorem in_rounds : two (start :: (one [0, 1, 2] ++ (one [0, 1, 2] ++ [finish]))) ([] :: (measured ++ (measured ++ [[]]))) = true := by decide +kernel
/-- **The second round has no noise.** -/
theorem not_once : two (start :: (one [0, 1, 2] ++ [.line (.op .MPP [[0, 1]]), .line (.op .MPP [[1, 2]]), finish])) ([] :: (measured ++ (checks ++ [[]]))) = false := by decide +kernel
theorem not_two_qubits : two (start :: (one [0, 1, 2] ++ (one [0, 1] ++ [finish]))) ([] :: (measured ++ (measured ++ [[]]))) = false := by decide +kernel
/-- The noise of the second round is after its first check. -/
theorem not_late : two (start :: (one [0, 1, 2] ++ (one [0, 1, 2] true ++ [finish]))) ([] :: (measured ++ (measured true ++ [[]]))) = false := by decide +kernel
/-- The noise is before the preparation, too. -/
theorem not_before : two (.line (.mark "round" [[0], [1], [2]]) :: start :: (one [0, 1, 2] ++ (one [0, 1, 2] ++ [finish]))) ([] :: [] :: (measured ++ (measured ++ [[]]))) = false := by
  decide +kernel
/-- The noise is at the end, too. -/
theorem not_after : two (start :: (one [0, 1, 2] ++ (one [0, 1, 2] ++ [.line (.mark "round" [[0], [1], [2]]), finish]))) ([] :: (measured ++ (measured ++ [[], []]))) = false := by
  decide +kernel
end LogicalQ.SameNoise
