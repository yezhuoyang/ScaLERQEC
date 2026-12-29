import LogicalQ.Text
import LogicalQ.Certificate
/-!
# The Steane code

Python writes this file: `python reproductions/cats.py`.
-/
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option linter.dupNamespace false
namespace LogicalQ.Checked.Steane
/-!
Color(d = 3) ⊨ ⟦7, 1, 3⟧, X̄ = XXXIIII, Z̄ = ZZZIIII, weight ≤ 6, CSS
-/


/-- The operators, part by part as they are written. -/
def listed : Listed where
  S := [(.mul (.mul (.mul (.on [.X] [.part 0 1]) (.on [.X] [.part 0 2])) (.mul (.on [.X] [.part 0 3]) (.on [.X] [.part 0 4]))) .one),
    (.mul (.mul (.on [.X] [.part 0 0]) (.on [.X] [.part 0 1])) (.mul (.on [.X] [.part 0 3]) (.on [.X] [.part 0 5]))),
    (.mul (.mul (.on [.X] [.part 0 3]) (.on [.X] [.part 0 4])) (.mul (.on [.X] [.part 0 5]) (.on [.X] [.part 0 6]))),
    (.mul (.mul (.mul (.on [.Z] [.part 0 1]) (.on [.Z] [.part 0 2])) (.mul (.on [.Z] [.part 0 3]) (.on [.Z] [.part 0 4]))) .one),
    (.mul (.mul (.on [.Z] [.part 0 0]) (.on [.Z] [.part 0 1])) (.mul (.on [.Z] [.part 0 3]) (.on [.Z] [.part 0 5]))),
    (.mul (.mul (.on [.Z] [.part 0 3]) (.on [.Z] [.part 0 4])) (.mul (.on [.Z] [.part 0 5]) (.on [.Z] [.part 0 6])))]
  X := [(.mul (.mul (.on [.X] [.part 0 0]) (.on [.X] [.part 0 1])) (.on [.X] [.part 0 2]))]
  Z := [(.mul (.mul (.on [.Z] [.part 0 0]) (.on [.Z] [.part 0 1])) (.on [.Z] [.part 0 2]))]

-- Lean prints them.
#guard listed.says 7 = [
  ["X[1]·X[2]·(X[3]·X[4])·1", "X[0]·X[1]·(X[3]·X[5])", "X[3]·X[4]·(X[5]·X[6])", "Z[1]·Z[2]·(Z[3]·Z[4])·1", "Z[0]·Z[1]·(Z[3]·Z[5])", "Z[3]·Z[4]·(Z[5]·Z[6])"],
  ["X[0]·X[1]·X[2]"],
  ["Z[0]·Z[1]·Z[2]"]]

/-- The same multiplied out, for programs that use the code. -/
def rows : Rows where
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
theorem rows_right : listed.words 7 = rows.words := rows.right (by decide +kernel)

/-- The code with these operators -/
def code : Code 7 1 := (Sheet.of (listed.words 7) 1 [0, 1, 2, 3, 4, 5]).code

/-- The independent checks, and then the others -/
def sheet : Sheet 7 1 where
  S := [⟨0, 0x1e#7, 0x0#7⟩,
    ⟨0, 0x2b#7, 0x0#7⟩,
    ⟨0, 0x78#7, 0x0#7⟩,
    ⟨0, 0x0#7, 0x1e#7⟩,
    ⟨0, 0x0#7, 0x2b#7⟩,
    ⟨0, 0x0#7, 0x78#7⟩]
  X := [⟨0, 0x7#7, 0x0#7⟩]
  Z := [⟨0, 0x0#7, 0x7#7⟩]
theorem same : code = sheet.code := Sheet.of_right rows_right (by decide +kernel)

/-- S[i]·S[j] = S[j]·S[i] -/
theorem commute : code.Commute :=
  same ▸ sheet.C_commute (by decide +kernel)

/-- For every check in `S` an error that only this check sees. -/
def errors : List (Word 7) := [⟨0, 0x0#7, 0x50#7⟩,
    ⟨0, 0x0#7, 0x60#7⟩,
    ⟨0, 0x0#7, 0x40#7⟩,
    ⟨0, 0x50#7, 0x0#7⟩,
    ⟨0, 0x60#7, 0x0#7⟩,
    ⟨0, 0x40#7, 0x0#7⟩]

/-- 6 checks are independent, n − k = 7 − 1 -/
theorem count : code.Count :=
  same ▸ sheet.C_count errors [] (by decide +kernel)

/-- X̄·S[i] = S[i]·X̄, Z̄·S[i] = S[i]·Z̄, X̄·Z̄ = −Z̄·X̄ -/
theorem logical : code.Logical :=
  same ▸ sheet.C_logical (by decide +kernel)

def columns0 : List (List ℕ) := [[0x20], [0x30], [0x28], [0x38], [0x88], [0x98], [0x90]]
def table0 : Tree := (.node (.node (.node (.node .leaf 0x0 0x0 .leaf) 0x8 0x88 .leaf) 0x10 0x90 (.node .leaf 0x18 0x98 .leaf)) 0x20 0x20 (.node (.node .leaf 0x28 0x28 .leaf) 0x30 0x30 (.node .leaf 0x38 0x38 .leaf)))
def columns1 : List (List ℕ) := [[0x4], [0x6], [0x5], [0x7], [0x41], [0x43], [0x42]]
def table1 : Tree := (.node (.node (.node (.node .leaf 0x0 0x0 .leaf) 0x1 0x41 .leaf) 0x2 0x42 (.node .leaf 0x3 0x43 .leaf)) 0x4 0x4 (.node (.node .leaf 0x5 0x5 .leaf) 0x6 0x6 (.node .leaf 0x7 0x7 .leaf)))

/-- distance ≥ 3 -/
theorem lower : code.AtLeast 3 :=
  same ▸ sheet.C_distance (by decide +kernel) (Sheet.C_halves table0 table1 1 1 columns0 columns1 (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel))

/-- distance ≤ 3 -/
theorem upper : code.AtMost 3 :=
  same ▸ sheet.C_operator ⟨0, 0x7#7, 0x0#7⟩ 0 (by decide +kernel)

/-- weight ≤ 6 -/
theorem weight : code.Weight 6 :=
  same ▸ sheet.C_weight (by decide +kernel)

/-- CSS -/
theorem css : code.CSS :=
  same ▸ sheet.C_css (by decide +kernel)

/-- The specification. What is only assumed is not there. -/
def spec : List Promise := [.size, .atLeast 3, .atMost 3, .weight 6, .css]
#guard spec.map (·.text 7 1) = ["⟦7, 1⟧", "distance ≥ 3", "distance ≤ 3", "weight ≤ 6", "CSS"]

/-- **The code meets its specification.** -/
theorem meets : ∀ c ∈ spec, code.Has c :=
  List.forall_mem_cons.2 ⟨⟨commute, count, logical⟩,
    List.forall_mem_cons.2 ⟨lower,
    List.forall_mem_cons.2 ⟨upper,
    List.forall_mem_cons.2 ⟨weight,
    List.forall_mem_cons.2 ⟨css,
    List.forall_mem_nil _⟩⟩⟩⟩⟩

#print axioms rows_right
#print axioms meets
end LogicalQ.Checked.Steane
