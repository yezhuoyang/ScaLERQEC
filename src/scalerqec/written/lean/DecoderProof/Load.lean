import DecoderProof.Graph
import Lean.Elab.Command
/-!
# What the commands of this library share

`atomically` makes a command do all or nothing.  Nothing here is trusted: every fact becomes a theorem that the kernel accepts.
-/
namespace DecoderProof.Load
open Lean Elab Command

/-- Do all or nothing.  Every command of this library runs inside this, so that a command that fails leaves nothing behind:
the environment is again the one before the command, and no later theorem in the same file can use what the command had
defined until then.  A command fails if it throws an error, and also if it only reports one: Lean's own commands go on after
an error in a proof, with a theorem that depends on `sorryAx`, and `elabCommand` reports an error and returns.  One
declaration is checked after the other, so that every error is there when the command ends.

A command that is added to the library begins with it: `elab "my_command " … : command => atomically do …`. -/
def atomically {α : Type} (x : CommandElabM α) : CommandElabM α := do
  let env ← getEnv
  let before := (← get).messages
  modify fun s => { s with messages := {} }
  let finish : CommandElabM Bool := modifyGet fun s => (s.messages.hasErrors, { s with messages := before ++ s.messages })
  let a ← try withScope (fun s => { s with opts := Elab.async.set s.opts false }) x catch e =>
    discard finish
    setEnv env
    throw e
  if ← finish then
    setEnv env
    throwAbortCommand
  return a

/-- Numbers between bars. -/
def fields (l : String) : Option (List (List Nat)) :=
  (l.splitOn "|").mapM fun f => ((f.trimAscii.toString.splitOn " ").filter (· ≠ "")).mapM (·.toNat?)

/-- The edges in a file with one line `weight | detectors | observables` for each. -/
def readGraph (path : StrLit) : CommandElabM (Array Edge) := do
  let mut out := #[]
  for l in (← IO.FS.readFile path.getString).splitOn "\n" do
    if l.trimAscii.toString ≠ "" then
      let some [[w], D, L] := fields l | throwErrorAt path "bad edge {l}"
      out := out.push { w, D, L }
  return out

end DecoderProof.Load
