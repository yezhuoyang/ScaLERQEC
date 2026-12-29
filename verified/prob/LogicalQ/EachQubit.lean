import LogicalQ.Steps
/-!
# ∀ and ∃ over the logical qubits of a block

`∃ i ∈ {0..1}, Z̄[i](q) ≠ (−1)^c[i]` is one event, and `∀ i ∈ {0..1}, Z̄[i](q) = 1` is known at the beginning.  Here is a block with two logical qubits, what Lean prints for it,
and what it refuses: a range with a qubit that is not there, and ∀ in the place of ∃.
-/
set_option linter.dupNamespace false
namespace LogicalQ.EachQubit
open Noise

/-- Two qubits without checks. -/
def two : Rows where
  name := "Two"
  k := 2
  S := []
  X := [⟨0, 0x1#2, 0x0#2⟩, ⟨0, 0x2#2, 0x0#2⟩]
  Z := [⟨0, 0x0#2, 0x1#2⟩, ⟨0, 0x0#2, 0x2#2⟩]
/-- `q ← Wait(q)`, which does nothing. -/
def wait : Program 2 where
  circuit := .skip
  inputs := [{ name := "q", qubits := [0, 1], code := some two }]
  outputs := [{ name := "q", qubits := [0, 1], code := some two }]

/-- A theorem with this beginning and this event. -/
def asks (input : List Input) (event : Event) : Experiment 2 where
  name := "Small"
  input
  event
  ends := []
  runs := [{ calls := [{ returns := [⟨"q", none⟩], calls := "Wait", takes := ["q"], program := wait, noise := .nothing }] }]
  noise := { name := "Flip", parameters := [], promises := [], lets := [], rules := [] }
  resting := [0, 1]
  circuit := []
  decoded := "D"
  decoder := ⟨.skip, 0, 0, 0, [], 0⟩
  reads := 0
  answer := ("c", 2)

/-- `Z̄[i](q) = 1` -/
def one (i : ℕ) : Term × Term := (.zbar (some i) 0, .one)
/-- `Z̄[i](q) ≠ (−1)^c[i]` -/
def other (i : ℕ) : Event := .differ (.zbar (some i) 0) (.sign (.is (.part 1 i)))
def each : Experiment 2 := asks [.all "i" 0 1 one] (.any "i" 0 1 other)
/-- The same, written out. -/
def long : Experiment 2 := asks [.is (one 0).1 (one 0).2, .is (one 1).1 (one 1).2] (.or (other 0) (other 1))

/-! ## The text -/

#guard each.input.map (·.text each.before) = ["∀ i ∈ {0..1}, Z̄[i](q) = 1"]
#guard (each.event.text each.after).text = "∃ i ∈ {0..1}, Z̄[i](q) ≠ (−1)^c[i]"
#guard (long.event.text long.after).text = "Z̄[0](q) ≠ (−1)^c[0] ∨ Z̄[1](q) ≠ (−1)^c[1]"
#guard each.event.rows each.after false 0 = ["L(T)[i] ≔ 1 if T changes the sign of Z̄[i](q), otherwise 0, for each i ∈ {0..1}"]
#guard long.event.rows long.after false 0 = ["L(T)[0] ≔ 1 if T changes the sign of Z̄[0](q), otherwise 0", "L(T)[1] ≔ 1 if T changes the sign of Z̄[1](q), otherwise 0"]
/-- With something beside it, it stands in parentheses. -/
def beside : Event := .and (.any "i" 0 1 other) (other 0)
#guard (beside.text each.after).text = "(∃ i ∈ {0..1}, Z̄[i](q) ≠ (−1)^c[i]) ∧ Z̄[0](q) ≠ (−1)^c[0]"
/-- Another event for one of the numbers has no text, and neither has a range whose variable is the name of a block. -/
def uneven : Event := .any "i" 0 1 fun i => if i = 1 then .same (.zbar (some i) 0) .one else other i
#guard (uneven.text each.after).text = "∃ i ∈ {0..1}, ?"
#guard ((Event.any "q" 0 1 other).text each.after).text = "∃ q ∈ {0..1}, ?"

/-- `s` has three rows, and two results in each. -/
def three : List (Port 0) := [{ name := "s", columns := 2, bits := (List.range 6).map fun i => .sum (2 ^ i) }]
def steps (e : ℕ → ℕ → Bit) : LogicalQ.Row := .each "r" 0 1 "i" 0 1 e
#guard (steps fun r i => .xor (.is (.part 0 (2 * r + i))) (.is (.part 0 (2 * (r + 1) + i)))).text three = "s[r, i] ⊕ s[r + 1, i] | r ∈ {0..1}, i ∈ {0..1}"
#guard (steps fun r i => .xor (.is (.part 0 (2 * r + i))) (.is (.part 0 (2 * (r + 1) + i)))).bits.map (fun b => (b.text three).text) =
  ["s[0, 0] ⊕ s[1, 0]", "s[0, 1] ⊕ s[1, 1]", "s[1, 0] ⊕ s[2, 0]", "s[1, 1] ⊕ s[2, 1]"]
-- another one for r = 1
#guard (steps fun r i => if r = 1 then .is (.part 0 i) else .is (.part 0 (2 * r + i))).text three = "?"

-- The assertion can be about each function to an answer or `⊥`.  Then each end is `ℙ[E] ≥ q`, because some function has the rate 1.
#guard { each with whose := .every, ends := [(.ge, .num 1 3)] }.programs.getLast? = some "c ← D(q), for every decoder D"
#guard { each with whose := .every, ends := [(.ge, .num 1 3), (.le, .num 1 0)] }.programs.getLast? = some "?"

-- The block has the logical qubits 0 and 1, and the qubits 0 and 1.
#guard wait.says [one 1, (.zbar (some 2) 0, .check 0 0), (.on [.Z] [.part 0 1], .on [.Z] [.part 0 2])] =
  ["Z̄[1](q) ↦ 1", "? ↦ ?", "Z(q[1]) ↦ ?"]

/-! ## The meaning -/

/-- **Both forms begin with the same states, and ask for the same.** -/
theorem same_start : each.start [] = long.start [] ∧ (each.start []).isSome = true := by decide +kernel
theorem same_event : each.asked = long.asked ∧ each.asked.isSome = true := by decide +kernel

/-! ## What is refused -/

/-- **A range that is one too long**: the block has no logical qubit 2.  Then there is no state at the beginning, and no event. -/
theorem too_long : (asks [.all "i" 0 2 one] each.event).start [] = none := by decide +kernel
theorem too_long' : (asks each.input (.any "i" 0 2 other)).asked.isNone = true := by decide +kernel
/-- `Z̄(q)` does not say which of the two. -/
theorem not_one : (asks [.is (.zbar none 0) .one] each.event).start [] = none := by decide +kernel
/-- **∀ in the place of ∃** is another event: it does not happen if only one of the logical qubits has the other sign. -/
theorem not_all : (Event.all "i" 0 1 other).tree 0 ≠ each.event.tree 0 := by decide +kernel
theorem not_all' : ((Event.all "i" 0 1 other).tree 0).at (· = 0) = false ∧ (each.event.tree 0).at (· = 0) = true := by decide +kernel
end LogicalQ.EachQubit
