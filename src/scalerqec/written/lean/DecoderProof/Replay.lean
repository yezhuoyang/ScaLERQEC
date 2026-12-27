import DecoderProof.Emulate
import DecoderProof.ImageFast
import DecoderProof.Tabled
import DecoderProof.Searched
import DecoderProof.Correlated
import DecoderProof.Load
/-!
# Lean runs the machine code

A theorem about the machine code of a decoder says what `Machine.run` does with a certain memory.  Another program runs the code
for all shots: the processor in the C++ engine of ScaLERQEC.  The commands here run the code for some shots with `start`,
from the definitions that the theorems mention, so that both can be compared.  This is a test and no proof, but it is one of the
right things: `start_run` says that `start` finds what `Machine.run` does, and `layout_image` that `layout` is `image`, for both programs that check.

* `replay_matching n "graph" "shots" "read"`: `Checker.program` with `Checker.image`, for `n` detectors.  A shot is a line with the number
  of the syndrome and the words of the proposal.
* `replay_correlated n long "graph" "rules" "shots" "read"`: the same with `Checker.twice` and `Checker.both`, for matching in two
  passes.  A line with rules has the numbers of two edges and a weight.  In a shot, the number of words in the first proposal comes after the
  syndrome, and then the words of both proposals.  The file `"read"` also has the machine code, in its first line.
* `replay_searched n m "graph" "shots" "read"`: the same with `Searched.program` and `Searched.image`, for payments that are multiples
  of `1 / m`.  Then the file `"read"` also has the machine code, in its first line.
* `replayTabled L "shots" "read"`: the decoder `L : Tabled`, for example `M.loaded` for BP+OSD.  A shot is a line with a syndrome.  The first
  line of the file `"read"` is the machine code.  This is no command, but a program for `#eval`.

For each shot the result is a line with `x1`, `x24`, the number of instructions, and a check sum of the memory at the start.
-/
namespace DecoderProof.Load
open Lean Elab Command

/-- A check sum of a memory. -/
def checkSum (memory : List Nat) : Nat := memory.foldl (fun h w => (h * 1000003 + w) % 2305843009213693951) 0

/-- One shot, as text. -/
def shot (code memory : List Nat) (most : Nat) : String :=
  match Machine.start code memory most with
  | some (reg, steps) => s!"{reg[1]!} {reg[24]!} {steps} {checkSum memory}"
  | none => s!"fault {checkSum memory}"

/-- The lines of a file with numbers. -/
def rows (path : String) : IO (List (List Nat)) := do
  return ((← IO.FS.readFile path).splitOn "\n").filterMap fun l =>
    match (l.splitOn " ").filterMap String.toNat? with
    | [] => none
    | r => some r

/-- See above. -/
def replayTabled (L : IR.Tabled) (shots out : String) : IO Unit := do
  let code := L.whole.words
  let lines := (← rows shots).map fun r => shot code (L.image (r.headD 0)) 4000000000
  IO.FS.writeFile out ("\n".intercalate (" ".intercalate (code.map toString) :: lines) ++ "\n")

elab "replay_matching " n:num graph:str shots:str out:str : command => do
  let G ← readGraph graph
  let code := Checker.program.words
  let memory := Checker.layout G.toList n.getNat
  let lines := (← rows shots.getString).map fun r => shot code (memory (r.headD 0) r.tail) 100000000
  IO.FS.writeFile out.getString ("\n".intercalate lines ++ "\n")

elab "replay_correlated " n:num long:num graph:str rules:str shots:str out:str : command => do
  let G := (← readGraph graph).toList
  let R : List Rule := (← rows rules.getString).filterMap fun | [a, b, w] => some ⟨a, b, w⟩ | _ => none
  let code := Checker.twice.words
  let lines := (← rows shots.getString).map fun r =>
    let words := r.drop 2
    let first := r.getD 1 0
    shot code (Checker.both G n.getNat R long.getNat (r.headD 0) (words.take first) (words.drop first)) 100000000
  IO.FS.writeFile out.getString ("\n".intercalate (" ".intercalate (code.map toString) :: lines) ++ "\n")

elab "replay_searched " n:num m:num graph:str shots:str out:str : command => do
  let G := Graph.scale m.getNat (← readGraph graph).toList
  let code := Searched.program.words
  let memory := Searched.layout G n.getNat (m.getNat - 1)
  let lines := (← rows shots.getString).map fun r =>
    shot code (memory (r.headD 0) r.tail) 100000000
  IO.FS.writeFile out.getString ("\n".intercalate (" ".intercalate (code.map toString) :: lines) ++ "\n")

end DecoderProof.Load
