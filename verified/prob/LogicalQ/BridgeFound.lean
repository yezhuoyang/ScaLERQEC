import LogicalQ.BridgeCurve
/-!
# What the kernel finds itself

`Stored.found`: what the three parts of the memory do alone, and which results the numbers are.  `Matches.of`: the comparison with the circuit of `LerProof.memory d`, where the
operations of that circuit get the names of the program.
-/
namespace LogicalQ
open Noise (Terms Laps ReadsAs Matches Same Surface.first Surface.round Surface.last alike)
variable {n : ℕ}



/-- The mask of a sum of results -/
def Cond.number : Cond → ℕ
  | .sum m => m
  | _ => 0

/-- **All numbers of `Local`**, from the program -/
def Stored.found (S : Stored n) : Local :=
  let a := (Memory.does S.memory.part1 [.value false]).getD ⟨[], [], 0⟩
  let b := (Memory.does S.memory.part2 []).getD ⟨[], [], 0⟩
  let c := (Memory.does S.memory.part3 []).getD ⟨[], [], 0⟩
  let before := a.results.length - (S.memory.start.known + S.memory.start.circuit.size)
  let later := 2 ^ (S.memory.round.circuit.size - before)
  let checks := (port S.memory.round.outputs 1).bits.map fun e => (e.number / 2 ^ before, ((readIn b.results (e.number / 2 ^ before)).getD []).headD 0)
  let value := (port S.memory.finish.outputs 0).bits.foldr (fun e _ => e.number) 0
  let ends := (port S.memory.finish.outputs 1).bits.map Cond.number
  { a, b, c, before, checks, value, ends
    row := (readIn c.results (value * later)).getD []
    last := S.memory.basis.zipIdx.map fun x => (x, (readIn c.results ((checks.getD x.1 (0, 0)).1 ^^^ ends.getD x.2 0 * later)).getD []) }

/-- The three parts do something. -/
def Stored.runs_ (S : Stored n) : Bool := (Memory.does S.memory.part1 [.value false]).isSome && ((Memory.does S.memory.part2 []).isSome && (Memory.does S.memory.part3 []).isSome)
theorem some_getD {α : Type} {x : Option α} (h : x.isSome = true) (d : α) : x = some (x.getD d) := by cases x <;> simp_all
theorem Stored.found_parts {S : Stored n} (h : S.runs_ = true) :
    Memory.does S.memory.part1 [.value false] = some S.found.a ∧ Memory.does S.memory.part2 [] = some S.found.b ∧ Memory.does S.memory.part3 [] = some S.found.c := by
  simp only [Stored.runs_, Bool.and_eq_true] at h
  exact ⟨some_getD h.1 _, some_getD h.2.1 _, some_getD h.2.2 _⟩
/-- The bit that goes in is the first result. -/
def onlyBit (l : List (Port n)) : Bool := match l with
  | [⟨_, [], [.sum 1], none, .one, 0⟩] => true
  | _ => false
theorem onlyBit_right {l : List (Port n)} (h : onlyBit l = true) : ∃ name, l = [{ name, bits := [.sum 1] }] := by
  unfold onlyBit at h
  split at h
  · exact ⟨_, rfl⟩
  · cases h

namespace Noise
/-- The operations of the other circuit, with the names of the program. -/
def back (cells : List ℕ) (q : ℕ) : ℕ := cells.idxOf q
/-- **The kernel compares a part of the program with a part of the memory of distance `d`.** -/
def Same.meets (qubits results : List ℕ) (m : ℕ) (P Q : List LerProof.Op) : Bool :=
  Same.check qubits results m 0 P Q (Q.map (renamed (back qubits) (back results)))
theorem Same.of_meets {qubits results : List ℕ} {m : ℕ} {P Q : List LerProof.Op} (h : Same.meets qubits results m P Q = true) :
    Same qubits.length m (Same.named qubits) (Same.named results) P Q := Same.checked h
end Noise
end LogicalQ
