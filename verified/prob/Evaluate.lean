import ScalerProb.Engine

/-!
# The functions in the theorems, evaluated

`lake env lean --run Evaluate.lean FILE` reads tables of the engine and states of its random number generator. It prints what
`Sampler.chunks`, `LongSampler.chunk` and `EventSampler.exec` make of them. So Lean runs the programs that are printed as C code, with
the arguments that Code.lean, Window.lean and EventSampler.lean say. `evaluate.py` writes the file, and compares the results with
those of the compiled engine.

This is a test, and no part of the proofs. The structures also contain the rates of the noise model, and proofs that the tables are
what they should be. No result depends on them, so they are left out here (`sorry`).
-/

open ScalerCore ScalerProb

/-- A file with an array of numbers in every line. -/
abbrev Input := StateT (List (Array UInt64)) Option

def array : Input (Array UInt64) := fun | l :: ls => some (l, ls) | [] => none
def number : Input ℕ := do
  let #[n] ← array | failure
  return n.toNat
/-- A number, and then so many things. -/
def many {α : Type} (p : Input α) : Input (List α) := do (List.range (← number)).mapM fun _ => p

def aliasTable : Input Alias := do
  let #[k, shift, lo] ← array | failure
  return { k := k.toNat, shift, lo, slots := ← array
           one_le := sorry, le_max := sorry, size := sorry, shift_eq := sorry, no_wrap := sorry }

def columns : Input Model.Columns := do
  return { stride := ← number, word := ← array, mask := ← array }

def block (m words : ℕ) : Input (Block m words) := do
  return { size := ← number, count := ← aliasTable, event := ← aliasTable, columns := ← columns, rate := fun _ => sorry
           event_lo := sorry, bits := sorry, packed := sorry, drawn := sorry, some_rate := sorry }

def eventTable (words : ℕ) : Input (EventTable words) := do
  return { size := ← number, event := ← aliasTable, columns := ← columns, groups := ← number, group := ← array, rate := fun _ => sorry
           event_lo := sorry, packed := sorry, null := sorry, size_lt := sorry, size_le := sorry, group_size := sorry
           group_le := sorry, groups_lt := sorry, drawn := sorry, some_rate := sorry }

def background (words : ℕ) : Input (Background words) := do
  let coins ← many do
    return { table := ← aliasTable, columns := ← columns, coin := fun _ _ => sorry
             table_lo := sorry, equal := sorry, packed := sorry, subset := sorry }
  return { coins, constant := ← array }

/-- What a thread has before its first chunk. -/
def nothing : Memory := ⟨#[], #[], #[], #[], #[], 0⟩

/-- Some chunks of `Sampler`, which one thread computes one after the other: the rows of each. -/
def short (m words : ℕ) : Input (Option (List (Array UInt64))) := do
  let blocks ← many (block m words)
  let grouped ← many do
    return { ← eventTable words with count := ← aliasTable, group_eq := sorry, some_group := sorry, count_small := sorry }
  let stages := blocks.map Stage.block ++ grouped.map Stage.grouped ++ [Stage.background (← background words)]
  return Sampler.chunks stages (← many array) nothing

/-- The same for a sampler with a sliding window. -/
def long (m : ℕ) : Input (Option (List (Array UInt64))) := do
  let #[body, tail, step, width] := (← array).map UInt64.toNat | failure
  let steps ← many <| many do
    return { ← block m (body + tail) with stored := ← columns, stored_packed := sorry }
  let sampler : LongSampler m :=
    { body, tail, step, width, steps, step_le := sorry, starts := sorry, ends := sorry, some_step := sorry, moved := sorry }
  return (← many array).mapM fun state => sampler.chunk state (Array.replicate (2 ^ m * (body + tail)) 0)

/-- A chunk of `EventSampler`: the events that it draws, the rows, and the rows if these events are given. -/
def events (words : ℕ) : Input (Option (List (Array UInt64))) := do
  let sampler : EventSampler words := { ← eventTable words with background := ← background words, group_eq := sorry }
  let count ← array
  let state ← array
  let state' ← array
  return do
    let (drawn, memory) ← sampler.exec count.size count none state nothing
    let (_, memory') ← sampler.exec count.size count (some drawn) state' memory
    return [drawn, memory.out, memory'.out]

def problem : Input (Option (List (Array UInt64))) := do
  let #[kind, m, words] := (← array).map UInt64.toNat | failure
  if kind = 0 then short m words else if kind = 1 then long m else events words

partial def main (files : List String) : IO Unit := do
  let mut lines := (← IO.FS.lines files.head!).toList.map fun line =>
    ((line.splitOn " ").filterMap String.toNat?).toArray.map UInt64.ofNat
  while !lines.isEmpty do
    match problem.run lines with
    | none => throw (IO.userError "this input makes no sense")
    | some (none, _) => throw (IO.userError "undefined behaviour")
    | some (some results, rest) =>
      IO.println results.length
      for a in results do IO.println (" ".intercalate (a.toList.map toString))
      lines := rest
