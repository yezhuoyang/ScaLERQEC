import Lean.Elab.Frontend
import Lean.Replay
/-!
# A proof from outside: `lean --run Given.lean Proof.lean`

`Proof.lean` has two parts.  The first one is from ScaLERQEC: a program, its specification, and `LogicalQ.Checked.Goal`, which
says that the program meets it.  After the line `mark`, and one line with `open`, the text is from a person or a machine, and nobody
has to trust it.
It is a proof if

* it only has `commands` that cannot run a program or change how a text is read,
* Lean finds no error,
* the kernel of Lean checks every definition and theorem of it once more, on top of the first part as it was before,
* the kernel accepts `proof` as a proof of `Goal`, and
* only the three standard axioms are used.
-/
open Lean Elab Command

namespace LogicalQ.Given

def mark : String := "-- From here on, this text is not from ScaLERQEC."
def goal : Name := `LogicalQ.Checked.Goal
def standard : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- What a proof from outside can have. -/
def commands : List Name :=
  [``Parser.Command.declaration, `lemma, ``Parser.Command.mutual, ``Parser.Command.namespace, ``Parser.Command.section, ``Parser.Command.end,
    ``Parser.Command.open, ``Parser.Command.variable, ``Parser.Command.universe, ``Parser.Command.include, ``Parser.Command.omit, ``Parser.Command.in,
    ``Parser.Command.set_option, ``Parser.Command.moduleDoc, ``Parser.Command.eoi]
/-- Limits of time and depth.  A proof can change them, and no other option. -/
def options : List Name := [`maxHeartbeats, `maxRecDepth, `synthInstance.maxHeartbeats]
/-- These words leave something open, run a program or ask a service, or make something that the kernel does not see. -/
def words : List String := ["sorry", "admit", "axiom", "opaque", "unsafe", "partial", "native_decide", "bv_decide", "polyrith", "run_tac", "by_elab", "run_cmd",
  "run_elab", "run_meta", "eval_expr", "include_str"]

/-- The first thing in a command that a proof cannot have -/
partial def inside : Syntax → Option String
  | .atom _ w => if words.contains w || (w.length > 2 && w.startsWith "#") then some w else none
  | s@(.node _ k parts) =>
    if k.getString! == "set_option" && !options.contains s[1].getId then some s!"set_option {s[1].getId}"
    else if k == ``Parser.Term.attrInstance && s[1].getKind != ``Parser.Attr.simp then some s!"the attribute {s[1].reprint.getD ""}".trimAscii.toString
    else parts.findSome? inside
  | _ => none

partial def refused (s : Syntax) : Option String :=
  if s.getKind == ``Parser.Command.in then refused s[0] <|> refused s[2]
  else if s.getKind == ``Parser.Command.mutual then s[1].getArgs.findSome? refused
  else if commands.contains s.getKind then inside s
  else some ((s.getHead?.map fun h => h.getAtomVal).getD s.getKind.toString)

/-- What has been read so far: all that Lean has said, and the environment before the first command from outside, if there was one. -/
structure Read where
  state : Command.State
  said : MessageLog := {}
  before : Option Environment := none

partial def read (input : Parser.InputContext) (line : Nat) (from_ : String.Pos.Raw) (at_ : Parser.ModuleParserState) (r : Read) : IO Read := do
  let mut r := r
  if r.before.isNone && from_ ≤ at_.pos then
    if r.said.hasErrors then return r
    let own := ({} : Options).setBool `autoImplicit false |>.setBool `relaxedAutoImplicit false
    r := { r with state := Command.mkState r.state.env {} own, before := some r.state.env }
  let scope := r.state.scopes.head!
  let start := { env := r.state.env, options := scope.opts, currNamespace := scope.currNamespace, openDecls := scope.openDecls : Parser.ParserModuleContext }
  let (s, next, messages) := Parser.parseCommand input start at_ {}
  if r.before.isSome then if let some what := refused s then
    let place := input.fileMap.toPosition (s.getPos?.getD at_.pos)
    throw <| .userError s!"line {place.line - line}: a proof cannot use '{what}'"
  let (_, state) ← (elabCommandTopLevel s).run { fileName := input.fileName, fileMap := input.fileMap, snap? := none, cancelTk? := none }
    |>.run r.state |>.toIO fun _ => .userError "Lean stopped"
  r := { r with state, said := r.said ++ messages ++ state.messages }
  if Parser.isTerminalCommand s then return r
  read input line from_ next r

/-- The kernel checks the text from outside again, and that `proof` proves the goal.  Then: which axioms are used? -/
def again (before after : Environment) : IO (List Name) := do
  let new := after.constants.map₂.toList.filter fun (n, _) => !before.constants.contains n
  if !new.any (·.1 == `proof) then throw <| .userError "there is no theorem with the name proof"
  let env ← before.replay (Std.HashMap.ofList new)
  let last := .thmDecl { name := `LogicalQ.Given.last, levelParams := [], type := mkConst goal, value := mkConst `proof }
  let env ← match env.addDeclCore 0 last none with
    | .ok env => pure env
    | .error _ => throw <| .userError "the theorem proof is about something else, and not about Goal"
  let (_, s) := ((CollectAxioms.collect `LogicalQ.Given.last).run env).run {}
  return s.axioms.toList

/-- Ends with an error if the text is no proof. -/
def judge (text : String) (input : Parser.InputContext) (start : Parser.ModuleParserState) (messages : MessageLog) (env : Environment) : IO Unit := do
  let own := (text.splitOn mark).head!
  let line := (own.splitOn "\n").length + 1
  let r ← read input line own.rawEndPos start { state := Command.mkState env {} {}, said := messages }
  let wrong := r.said.toList.filter (·.severity == .error)
  unless wrong.isEmpty do
    let shown ← wrong.take 5 |>.mapM fun m => return s!"line {(m.pos.line : Int) - line}: {(← m.data.toString).trimAscii}"
    throw <| .userError ("\n".intercalate shown)
  let some before := r.before | throw <| .userError "there is no proof"
  unless before.contains goal do throw <| .userError "there is no goal"
  for a in ← again before r.state.env do
    unless standard.contains a do
      throw <| .userError <| if a == ``sorryAx then "it uses sorry, so something is not proved" else s!"it uses the axiom {a}, which is not one of the three standard ones"

end LogicalQ.Given

/-- Prints for every file `accepted`, or why not. -/
unsafe def main (files : List String) : IO UInt32 := do
  enableInitializersExecution
  initSearchPath (← findSysroot)
  let mut wrong : UInt32 := 0
  let mut last : Array Name × Option Environment := (#[], none)  -- most files import the same
  for file in files do
    let text ← IO.FS.readFile file
    let input := Parser.mkInputContext text file
    let (header, start, messages) ← Parser.parseHeader input
    let imports := headerToImports header
    let names := imports.map (·.module)
    let env ← match last with
      | (known, some env) => if known == names then pure env else importModules (loadExts := true) imports {}
      | _ => importModules (loadExts := true) imports {}
    last := (names, some env)
    try
      LogicalQ.Given.judge text input start messages env
      IO.println "accepted"
    catch e =>
      IO.println s!"refused: {e}"
      wrong := 1
  return wrong
