import Lean.Elab.Command
/-!
`#behind name "file"` writes the names of all constants that a theorem depends on, and of its modules, to a file.
-/
open Lean Elab Command

elab "#behind " name:ident path:str : command => do
  let env ← getEnv
  let mut todo := #[← liftCoreM <| realizeGlobalConstNoOverloadWithInfo name]
  let mut seen : NameSet := {}
  while h : todo.size > 0 do
    let c := todo[todo.size - 1]
    todo := todo.pop
    if seen.contains c then continue
    seen := seen.insert c
    if let some info := env.find? c then
      todo := todo ++ info.type.getUsedConstants ++ ((info.value? (allowOpaque := true)).map (·.getUsedConstants)).getD #[]
  let lines := seen.toList.map fun c => s!"{((env.getModuleIdxFor? c).map (env.header.moduleNames[·]!)).getD `here} {c}"
  IO.FS.writeFile path.getString ("\n".intercalate lines)
