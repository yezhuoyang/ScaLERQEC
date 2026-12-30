import Lean
import LogicalQ.SpectrumTables
import LogicalQ.StepsShare
/-!
# A long sum in several theorems

    sum_tables total 90 44 40 steps1 steps2 steps3

finds the table after each part and makes a theorem for each part, `total.part1 : Leads 90 44 steps1 0 (2 ^ 40) 7 total.table1`, and then `total` for all of them together.  The
kernel computes each of these tables again.  What finds them is not trusted: with another table the theorem has no proof.
-/
namespace LogicalQ.Noise.Spectrum
open Lean Elab Command Meta LerProof

/-- The masks that are known already, by the number of slots and the bit -/
abbrev Masks := Std.HashMap (ℕ × ℕ) ℕ
private def mask (w n b : ℕ) : StateM Masks ℕ := do
  if let .some m := (← get)[(n, b)]? then return m
  let m := odds w n b
  modify (·.insert (n, b) m)
  return m
/-- `lines` with these masks -/
def linesOf (w n : ℕ) (gens : List (List ℕ)) : StateM Masks ℕ := do
  let mut all := 0
  for g in gens do
    let mut one := 0
    for b in g do one := one ^^^ (← mask w n b)
    all := all ||| one
  return all
/-- `go` with these masks -/
private def next (w t : ℕ) (x : ℕ × ℕ) : Step → StateM Masks (ℕ × ℕ)
  | .times C gens _ => do
    let part := x.2 &&& (← linesOf w x.1 gens)
    return (x.1, (x.2 ^^^ part) + halved w x.1 t (part * C))
  | p => return go w t p x

private unsafe def stepsOfUnsafe (n : Lean.Name) : CoreM (List Step) := evalConst (List Step) n
@[implemented_by stepsOfUnsafe] private opaque stepsOf (n : Lean.Name) : CoreM (List Step)

/-- One theorem for each part of the steps, and one for all of them.  `run`, `leads`, `of` and `append` are the names for this kind of table, `values` its numbers, and `step` is what a step does. -/
def tablesOf (whole : Lean.Name) (run leads of append : Lean.Name) (values : Array Expr) (first : Expr) (start : ℕ) (step : Step → ℕ × ℕ → StateM Masks (ℕ × ℕ)) (parts : Array Ident) :
    TermElabM Unit := do
  let nat := mkConst ``Nat
  let leads (l n A n' A' : Expr) := mkAppN (mkConst leads) (values ++ #[l, n, A, n', A'])
  let mut (x, masks) := ((0, start), ({} : Masks))
  let mut before := first
  let mut done : Array (Expr × Expr × Expr × Expr) := #[]  -- the steps, the slots and the table after them, and the theorem
  for part in parts, k in [1:parts.size + 1] do
    let steps ← realizeGlobalConstNoOverloadWithInfo part
    let n := x.1
    for p in ← stepsOf steps do (x, masks) := (step p x).run masks
    let last := k = parts.size
    let table := whole ++ .mkSimple s!"table{k}"
    unless last do
      addDecl (.defnDecl (mkDefinitionValEx table [] nat (mkRawNatLit x.2) ReducibilityHints.abbrev .safe [table]))
    let after := if last then mkNatLit x.2 else mkConst table
    let (slots, slots') := (mkNatLit n, mkNatLit x.1)
    -- `run … = true`, by evaluation
    let ends ← withLocalDeclD `m nat fun m => withLocalDeclD `B nat fun B =>
      mkLambdaFVars #[m, B] (mkApp2 (mkConst ``Bool.and) (mkApp2 (mkConst ``Nat.beq) m slots') (mkApp2 (mkConst ``Nat.beq) B after))
    let is ← mkEq (mkAppN (mkConst run) (values ++ #[mkConst steps, slots, before, ends])) (mkConst ``true)
    let value := mkApp3 (mkConst ``of_decide_eq_true) is (← synthInstance (mkApp (mkConst ``Decidable) is)) (← mkEqRefl (mkConst ``true))
    let theorem_ := whole ++ .mkSimple s!"part{k}"
    let proof := mkAppN (mkConst of) (values ++ #[mkConst steps, slots, before, slots', after, value])
    addDecl (.thmDecl { name := theorem_, levelParams := [], type := leads (mkConst steps) slots before slots' after, value := proof })
    done := done.push (mkConst steps, slots', after, mkConst theorem_)
    before := after
  -- all parts together
  let (l, n', A', proof) := done.back!
  let mut (l, proof) := (l, proof)
  for k in (List.range (done.size - 1)).reverse do
    let (l₁, _, _, h) := done[k]!
    proof ← mkAppM append #[h, proof]
    l ← mkAppM ``HAppend.hAppend #[l₁, l]
  addDecl (.thmDecl { name := whole, levelParams := [], type := leads l (mkNatLit 0) first n' A', value := proof })

/-- `sum_tables name w t s steps1 steps2 …` -/
elab "sum_tables " name:ident w:num t:num s:num parts:ident+ : command => liftTermElabM do
  let (w, t, s) := (w.getNat, t.getNat, s.getNat)
  tablesOf ((← getCurrNamespace) ++ name.getId) ``run ``Leads ``Leads.of ``Leads.append #[mkNatLit w, mkNatLit t] (← mkAppM ``HPow.hPow #[mkNatLit 2, mkNatLit s]) (2 ^ s)
    (fun p x => next w t x p) parts

/-! ## The smallest example

Three qubits with the checks `ZZI` and `IZZ`, and each qubit is flipped with probability 1/10: `(1 + 3·(4/5)²)/4 = 0.73`.
-/
namespace Example
def circuit : LerProof.Circuit := asCircuit 10 2 1 [[(1, 1)], [(3, 1)], [(2, 1)]]
/-- The first qubit is in the first check, the second one in both, and the third one in the second check. -/
def steps1 : List Step := [.grow 1, .times 13107 [[0]] [[(1, [0])]], .grow 2, .times 13107 [[0, 1]] [[(1, [0])]]]
def steps2 : List Step := [.next 0 0 [0], .times 13107 [[1]] [[(1, [0])]], .drop [1], .cut]
sum_tables total 34 14 14 steps1 steps2
/-- The circuit has the places in the order first, second, third.  So have the steps, and nothing is dealt. -/
theorem right : ready 34 14 14 circuit (steps1 ++ steps2) [] = true := by decide +kernel
theorem sum : 729 / 1000 ≤ zeros circuit ∧ zeros circuit ≤ 731 / 1000 :=
  zeros_ends right total (by norm_num) (by rw [show (steps1 ++ steps2).length = 8 by decide +kernel]; norm_num)
/-- With a factor that is larger by one unit, Lean refuses the steps. -/
theorem not_larger : ready 34 14 14 circuit ([.grow 1, .times 13108 [[0]] [[(1, [0])]], .grow 2, .times 13107 [[0, 1]] [[(1, [0])]]] ++ steps2) [] = false := by decide +kernel
/-- The same, if a place is missing … -/
theorem not_two : ready 34 14 14 circuit [.grow 1, .times 13107 [[0]] [[(1, [0])]], .grow 2, .times 13107 [[0, 1]] [[(1, [0])]], .next 0 0 [0], .drop [1], .cut] [] = false := by decide +kernel
/-- … or if the last two places are exchanged. -/
theorem not_dealt : ready 34 14 14 circuit (steps1 ++ steps2) [4, 2] = false := by decide +kernel
#print axioms sum
end Example
end LogicalQ.Noise.Spectrum
