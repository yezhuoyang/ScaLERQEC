import LogicalQ.AdaptiveRate
import LogicalQ.AnyEventTables
/-!
# The event on one way through a program, found by Lean

    event_of here assertion comparisons outs bits₀ bits decisions [4, 5, 6]

finds these `decisions` as conditions `here.k` on the sums `bits`, what the program returns after them as conditions `here.w`, and the event together with those decisions that say 1, as one condition `here.g` about the outputs
`[4, 5, 6]`.  All other outputs are 0 on this way.  What finds them is not trusted: `Adaptive.isWay` compares them with the program.
-/
namespace LogicalQ.Noise
open ScalerCore ScalerCore.Clifford
/-- The operators of the lines `MPP`, which these lines measure one after the other.  The other lines need none. -/
def measuredAt : List Line → List Product → List (List Op)
  | [], _ => []
  | .op .MPP qs _ :: l, Ps => (Ps.take qs.length).map (.measure false) :: measuredAt l (Ps.drop qs.length)
  | _ :: l, Ps => [] :: measuredAt l Ps
/-- A part of a program without decisions, which measures these operators with `MPP` -/
def Straight.measures (circuit : List Noisy) (Ps : List Product) (h : (steps (measuredAt (clean circuit) Ps) (clean circuit)).isSome = true := by decide +kernel) : Straight :=
  ⟨measuredAt (clean circuit) Ps, circuit, (steps (measuredAt (clean circuit) Ps) (clean circuit)).get h, 0, (Option.some_get h).symm⟩
end LogicalQ.Noise

namespace LogicalQ.Adaptive
open Lean Elab Command Meta
open LerProof (Factors.Test)
open Noise Noise.Conditions
variable {n : ℕ}

/-- `φ` as a sum of the sums `B`, by elimination.  If it is none, a number that is not there. -/
def express (B : List (List ℕ)) (φ : List ℕ) : List ℕ :=
  let mask (l : List ℕ) : ℕ := l.foldr (fun i m => 2 ^ i ^^^ m) 0
  -- each row is a sum of some of `B`, and which ones these are
  let reduced (rows : List (ℕ × ℕ)) (x : ℕ × ℕ) : ℕ × ℕ := rows.foldl (fun x r => if x.1.testBit r.1.log2 then (x.1 ^^^ r.1, x.2 ^^^ r.2) else x) x
  let rows := B.zipIdx.foldl (fun rows b => match reduced rows (mask b.1, 2 ^ b.2) with
    | (0, _) => rows
    | x => rows.map (fun r => if r.1.testBit x.1.log2 then (r.1 ^^^ x.1, r.2 ^^^ x.2) else r) ++ [x]) []
  match reduced rows (mask φ, 0) with
  | (0, m) => (List.range B.length).filter m.testBit
  | _ => [B.length]
/-- A condition on results as one on these sums -/
def onSums (B : List (List ℕ)) : Factors.Test → Factors.Test
  | .bit φ => .bit (express B φ)
  | .not a => .not (onSums B a)
  | .and a b => .and (onSums B a) (onSums B b)
  | .xor a b => .xor (onSums B a) (onSums B b)
/-- The same condition, where the output `ys[i]` has the number `i` -/
def among (ys : List ℕ) : Factors.Test → Factors.Test
  | .bit φ => .bit (φ.map ys.idxOf)
  | .not a => .not (among ys a)
  | .and a b => .and (among ys a) (among ys b)
  | .xor a b => .xor (among ys a) (among ys b)
/-- What `event_of` finds -/
def eventOn (e : Adaptive n) (cs : List Compared) (o : Outs) (B₀ B : List (List ℕ)) (K : List (List Factors.Test × Bool)) (ys : List ℕ) : List Factors.Test × List Factors.Test × Factors.Test :=
  let k := (Plan.conditions K).map fun a => folded (onSums B (onResults B₀ a))
  let w := ((o.under (Plan.onRuns B₀ K)).getD []).map (onSums B)
  let some := (k.flatMap conj).filter fun
    | .not (.bit [_]) => false
    | _ => true
  (k, w, among ys (every (some ++ [e.happening cs B.length w])))

deriving instance ToExpr for LerProof.Factors.Test

private unsafe def foundUnsafe (n : Lean.Name) : CoreM (List Factors.Test × List Factors.Test × Factors.Test) := evalConst (List Factors.Test × List Factors.Test × Factors.Test) n
@[implemented_by foundUnsafe] private opaque foundAt (n : Lean.Name) : CoreM (List Factors.Test × List Factors.Test × Factors.Test)

/-- `event_of name e cs o B₀ B K ys` makes `name.k`, `name.w` and `name.g`. -/
elab "event_of " name:ident e:term:max cs:term:max o:term:max B₀:term:max B:term:max K:term:max ys:term:max : command => do
  let found := mkIdent (name.getId ++ `found)
  elabCommand (← `(def $found := eventOn $e $cs $o $B₀ $B $K $ys))
  liftTermElabM do
    let whole := (← getCurrNamespace) ++ name.getId
    let (k, w, g) ← foundAt (whole ++ `found)
    for (part, value) in [(`k, toExpr k), (`w, toExpr w), (`g, toExpr g)] do
      let n := whole ++ part
      addAndCompile (.defnDecl (mkDefinitionValEx n [] (← inferType value) value ReducibilityHints.abbrev .safe [n]))
end LogicalQ.Adaptive
