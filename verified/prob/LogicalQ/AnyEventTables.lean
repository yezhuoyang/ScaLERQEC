import LogicalQ.AnyEvent
/-!
# The numbers of an event, in several theorems

    any_event_tables numbers 520 410 50 13 test steps1 steps2

finds the table of the signs of the event `test`, which is about 13 outputs, and then the table after each part of the steps with `x = −2^50`, modulo `2^410`, in lanes of 520 bits.  It makes a theorem for each
part and then one for all of them, as `digit_tables` does.  The kernel computes each of these tables again.  What finds them is not trusted.
-/
namespace LogicalQ.Noise.Spectrum
open LerProof

/-- The signs of an event from those of its two halves -/
def fromHalves (w N m A B : ℕ) : ℕ :=
  Nat.add (cutTo w N m (Nat.add A B)) (Nat.shiftLeft (cutTo w N m (Nat.add A (Nat.add (Nat.xor B (rep w (Nat.sub (Nat.pow 2 N) 1) m)) (rep w 1 m)))) (Nat.mul w (Nat.pow 2 m)))
theorem signs_joined {w N m lo A B C T : ℕ} (first : force T (fun E => signsB w N E.testBit m lo (Nat.beq · A)) = true) (second : force T (fun E => signsB w N E.testBit m (Nat.add lo (Nat.pow 2 m)) (Nat.beq · B)) = true)
    (both : Nat.beq (fromHalves w N m A B) C = true) : force T (fun E => signsB w N E.testBit (Nat.succ m) lo (Nat.beq · C)) = true := by
  rw [Syndromes.force_true, signsB_true] at first second ⊢
  obtain rfl := Nat.eq_of_beq_eq_true first
  obtain rfl := Nat.eq_of_beq_eq_true second
  exact both

open Lean Elab Command Meta

/-- `goB` with masks that are known already -/
private def nextOf (w N B : ℕ) (x : ℕ × ℕ) : Step → StateM Masks (ℕ × ℕ)
  | .times _ gens places => do
    let part := x.2 &&& (← linesOf w x.1 gens)
    return (x.1, (x.2 ^^^ part) + cutTo w N x.1 (part * big B places))
  | p => return goB w N B p x

private unsafe def stepsOfUnsafe (n : Lean.Name) : CoreM (List Step) := evalConst (List Step) n
@[implemented_by stepsOfUnsafe] private opaque stepsAt (n : Lean.Name) : CoreM (List Step)
private unsafe def testOfUnsafe (n : Lean.Name) : CoreM Factors.Test := evalConst Factors.Test n
@[implemented_by testOfUnsafe] private opaque testAt (n : Lean.Name) : CoreM Factors.Test

private def isTrue (whole : Lean.Name) (name : String) (is : Expr) : TermElabM Lean.Name := do
  let is ← mkEq is (mkConst ``true)
  let value := mkApp3 (mkConst ``of_decide_eq_true) is (← synthInstance (mkApp (mkConst ``Decidable) is)) (← mkEqRefl (mkConst ``true))
  let n := whole ++ .mkSimple name
  addDecl (.thmDecl { name := n, levelParams := [], type := is, value })
  return n

/-- `any_event_tables name w N b m test steps1 steps2 …`: the theorems `name.start` and `name`, about the tables `name.table0`, `name.table1`, … -/
elab "any_event_tables " name:ident w:num N:num b:num m:num test:ident parts:ident+ : command => liftTermElabM do
  let (w, N, B, m) := (w.getNat, N.getNat, 2 ^ b.getNat, m.getNat)
  let whole := (← getCurrNamespace) ++ name.getId
  let nat := mkConst ``Nat
  let table (k : ℕ) (value : ℕ) : TermElabM Expr := do
    let n := whole ++ .mkSimple s!"table{k}"
    addDecl (.defnDecl (mkDefinitionValEx n [] nat (mkRawNatLit value) ReducibilityHints.abbrev .safe [n]))
    return mkConst n
  let numbers := #[mkNatLit w, mkNatLit N, mkNatLit B]
  -- the signs of the event
  let g ← realizeGlobalConstNoOverloadWithInfo test
  let known := truth m (← testAt g)
  let truths := mkApp2 (mkConst ``truth) (mkNatLit m) (mkConst g)
  let signs (n lo : ℕ) (are : Expr) : TermElabM Expr := do
    let is ← withLocalDeclD `x nat fun a => mkLambdaFVars #[a] (mkApp2 (mkConst ``Nat.beq) a are)
    let all ← withLocalDeclD `E nat fun E => mkLambdaFVars #[E] (mkAppN (mkConst ``signsB) #[mkNatLit w, mkNatLit N, mkApp (mkConst ``Nat.testBit) E, mkNatLit n, mkNatLit lo, is])
    return mkApp3 (mkConst ``force) (mkConst ``Bool) truths all
  let mut x := (m, signsOf w N known.testBit m 0)
  let mut before ← table 0 x.2
  let rec start (n lo : ℕ) (are : Expr) (name : String) : TermElabM Lean.Name := do
    match n with
    | 0 => isTrue whole name (← signs n lo are)
    | k + 1 =>
      if n ≤ 13 then return ← isTrue whole name (← signs n lo are)
      let halves ← [0, 1].mapM fun i => do
        let at_ := lo + i * 2 ^ k
        let half := signsOf w N known.testBit k at_
        let c := whole ++ .mkSimple s!"half{k}_{at_}"
        addDecl (.defnDecl (mkDefinitionValEx c [] nat (mkRawNatLit half) ReducibilityHints.abbrev .safe [c]))
        return (mkConst c, ← start k at_ (mkConst c) s!"start{k}_{at_}")
      let [(A, first), (B, second)] := halves | throwError "two halves"
      let both ← isTrue whole s!"both{k}_{lo}" (mkApp2 (mkConst ``Nat.beq) (mkAppN (mkConst ``fromHalves) #[mkNatLit w, mkNatLit N, mkNatLit k, A, B]) are)
      let n₁ := whole ++ .mkSimple name
      let value := mkAppN (mkConst ``signs_joined) #[mkNatLit w, mkNatLit N, mkNatLit k, mkNatLit lo, A, B, are, truths, mkConst first, mkConst second, mkConst both]
      addDecl (.thmDecl { name := n₁, levelParams := [], type := ← mkEq (← signs n lo are) (mkConst ``true), value })
      return n₁
  discard <| start m 0 before "start"
  let first := before
  let mut masks : Masks := {}
  let mut done : Array (Expr × Expr) := #[]
  for part in parts, k in [1:parts.size + 1] do
    let steps ← realizeGlobalConstNoOverloadWithInfo part
    let n := x.1
    for p in ← stepsAt steps do (x, masks) := (nextOf w N B x p).run masks
    let after ← table k x.2
    let ends ← withLocalDeclD `m nat fun m => withLocalDeclD `A nat fun A =>
      mkLambdaFVars #[m, A] (mkApp2 (mkConst ``Bool.and) (mkApp2 (mkConst ``Nat.beq) m (mkNatLit x.1)) (mkApp2 (mkConst ``Nat.beq) A after))
    let here ← isTrue whole s!"run{k}" (mkAppN (mkConst ``runB) (numbers ++ #[mkConst steps, mkNatLit n, before, ends]))
    let proof := mkAppN (mkConst ``LeadsB.of) (numbers ++ #[mkConst steps, mkNatLit n, before, mkNatLit x.1, after, mkConst here])
    done := done.push (mkConst steps, proof)
    before := after
  let (l, proof) := done.back!
  let mut (l, proof) := (l, proof)
  for k in (List.range (done.size - 1)).reverse do
    let (l₁, h) := done[k]!
    proof ← mkAppM ``LeadsB.append #[h, proof]
    l ← mkAppM ``HAppend.hAppend #[l₁, l]
  addDecl (.thmDecl { name := whole, levelParams := [], type := mkAppN (mkConst ``LeadsB) (numbers ++ #[l, mkNatLit m, first, mkNatLit x.1, before]), value := proof })

/-! ## The smallest example

Two places.  At the first one the output 0 is flipped with probability p, at the second one both outputs with probability p.  The event: output 1 is 1, and output 0 is 0.  This needs both errors: `N₂ = 1`.
-/
namespace AnyEventExample
def places : Shares := [[(1, 1)], [(3, 1)]]
/-- Bit 0 of the event is output 0, bit 1 is output 1. -/
def test : Factors.Test := .and (.not (.bit [0])) (.bit [1])
def steps : List Step := [.times 0 [[0]] [[(1, [0])]], .times 0 [[0, 1]] [[(1, [0])]], .drop [1], .drop [0]]
any_event_tables numbers 24 14 4 2 test steps
set_option maxRecDepth 100000 in
theorem is : Signs.Coefficients places 2 1 2 (Signs.asked (others 2 [0, 1]) [[0], [1]] test) [0, 0, 1] :=
  .of_steps (b := 4) (n := 2) (ys := [0, 1]) (g := test) (steps := steps) (ms := []) (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) numbers.start numbers
    (by decide +kernel)
#print axioms is
end AnyEventExample
end LogicalQ.Noise.Spectrum
