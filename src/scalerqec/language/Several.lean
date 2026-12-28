import Lean.Elab.Frontend
/-!
# Several texts in one run: `lean --run Several.lean A/Proof.lean B/Proof.lean …`

Lean needs up to half a minute to load what a text imports.  Here this happens once, and every text starts from there, as if it were alone: it
does not see the others.  For every text, one line in JSON says what Lean says about it, and whether there is an error.
-/
open Lean Elab

unsafe def main (files : List String) : IO UInt32 := do
  enableInitializersExecution
  initSearchPath (← findSysroot)
  let mut last : Option (Array Import × Environment) := none
  for file in files do
    let input := Parser.mkInputContext (← IO.FS.readFile file) ((System.FilePath.mk file).fileName.getD file)
    let (header, start, messages) ← Parser.parseHeader input
    let imports := headerToImports header
    let known := last.filter fun x => x.1.map (·.module) == imports.map (·.module)
    let env ← match known with
      | some (_, env) => pure env
      | none => importModules (loadExts := true) imports {}
    last := some (imports, env)
    let read ← IO.processCommands input start (Command.mkState env messages {})
    let said ← read.commandState.messages.toList.mapM (·.toString)
    let wrong := read.commandState.messages.hasErrors
    let line := Json.mkObj [("file", file), ("wrong", wrong), ("said", String.join said)]
    let out ← IO.getStdout
    out.putStrLn line.compress
    out.flush
  return 0
