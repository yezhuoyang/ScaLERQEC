import LerProof.SyndromesEnds
import LerProof.Vec
import Lean
/-!
# The exact sum in the print of a derivation

`sumReason` says in one line what `Syndromes.Sum` rests on: for how many syndromes the promise fixes the answer, with one of them as an example.
It reads the edges and the detectors from the statement, and works out the lightest weights again.  Nothing here is part of a proof.
-/
namespace LerProof.Load
open Lean Meta

/-- What the kernel makes of a closed term. -/
def kernelValue (e : Expr) : MetaM Expr := do
  match Kernel.whnf (← getEnv) (← getLCtx) (← instantiateMVars e) with
  | .ok e => return e
  | .error _ => throwError "the kernel does not evaluate {e}"

/-- A number that the kernel computes. -/
def sizeOf (e : Expr) : MetaM Nat := do
  match ← kernelValue e with
  | .lit (.natVal n) => return n
  | _ => throwError "not a number: {e}"

/-- The entries of a closed list. -/
partial def closedList (e : Expr) : MetaM (List Expr) := do
  match_expr ← kernelValue e with
  | List.nil _ => return []
  | List.cons _ a l => return a :: (← closedList l)
  | _ => throwError "not a list: {e}"

namespace LightTable

/-- The width of a lane.  All weights are at most `Syndromes.far`. -/
def width : Nat := 48

/-- One in each lane where `x ≤ y`. -/
def le (n x y : Nat) : Nat := lanesCmp width (2 ^ n) (rep width (2 ^ (width - 1)) n) x y

/-- The lightest weight of a set of edges for each value of `n` bits.  An edge is given by its weight and what it flips. -/
def of (n : Nat) (edges : List (Nat × Nat)) : Nat :=
  edges.foldl (init := rep width Syndromes.far n - Syndromes.far) fun W (w, e) =>
    let U := Vec.perm width n ((List.range n).filter e.testBit) W + rep width w n
    let c := le n W U
    let full := 2 ^ width - 1
    (W &&& c * full) ||| (U &&& (rep width 1 n - c) * full)

/-- For so many values two sets with the same weight differ in bit `0`. -/
def ties (n W : Nat) : Nat :=
  let F := Vec.flip width n 0 W
  (le n W F &&& le n F W &&& le n W (rep width (Syndromes.far - 1) n)) % (2 ^ width - 1)

/-- For so many values of the detectors only one value of the first `K` bits is at most `κ` heavier than the lightest one. -/
def single (n K κ W : Nat) : Nat :=
  let each (f : Nat → Nat → Nat) (x : Nat) := (List.range K).foldl (fun x i => f x (Vec.flip width n i x)) x
  let full := 2 ^ width - 1
  let least := each (fun x y => let c := le n x y; (x &&& c * full) ||| (y &&& (rep width 1 n - c) * full)) W
  let allowed := each (· + ·) (le n W (least + rep width κ n))
  le n allowed (rep width 1 n) % full / 2 ^ K

end LightTable

/-- `4096` as `4,096` -/
def commas (n : Nat) : String :=
  if n < 1000 then toString n else commas (n / 1000) ++ "," ++ (toString (1000 + n % 1000)).drop 1

/-- The edges of a closed graph for `LightTable.of`: the weight, and what each one flips of the detectors in `sel` and of the observable. -/
def lightEdges (sel G : Expr) : MetaM (List (Nat × Nat)) := do
  let edges ← (← closedList G).mapM fun g => return (← sizeOf (← mkAppM ``DecoderProof.Edge.w #[g]), ← sizeOf (← mkAppM ``Syndromes.look
    #[sel, ← mkAppM ``DecoderProof.Edge.dets #[g], ← mkAppM ``DecoderProof.flips #[← mkAppM ``DecoderProof.Edge.L #[g]]]))
  return edges.filter (·.2 != 0)

/-- What a sum over all groups rests on, from its statement `Syndromes.groups κ L C hints sel G K low high unit = true`. -/
def groupReason (κ sel G K : Expr) : MetaM String := do
  let (κ, K, n) := (← sizeOf κ, ← sizeOf K, (← closedList sel).length + 1)
  let all := 2 ^ (n - K)
  let fixed := LightTable.single n K κ (LightTable.of n (← lightEdges sel G))
  return s!"o ranges over the values that the promise allows for s. There are {commas all} values of s, and for {commas fixed} of them only one o"

/-- What a sum over all syndromes rests on, from its statement `Syndromes.Sum C sel G low high`.  `counts` says whether the syndromes for which the
promise does not fix the answer are in the sum. -/
def sumReason (sel G : Expr) (counts : Bool) : MetaM String := do
  let names ← (← closedList sel).mapM sizeOf
  let n := names.length + 1
  let edges ← lightEdges sel G
  let W := LightTable.of n edges
  let at_ (v : Nat) : Nat := lane LightTable.width W v
  let all := 2 ^ names.length
  let ties := LightTable.ties n W / 2
  let fixes := if ties = 0 then s!"for each of the {commas all} values of s on {names.length} detectors the promise fixes c"
    else s!"for {commas (all - ties)} of the {commas all} values of s on {names.length} detectors the promise fixes c. For the others " ++
      s!"two lightest C differ in L(C), and they {if counts then "count" else "do not count"} here"
  -- an edge that flips the observable is a good example
  let some (_, v) := edges.find? fun (_, e) => e % 2 = 1 && e != 1 && at_ e < Syndromes.far && at_ (e ^^^ 1) < Syndromes.far && at_ e != at_ (e ^^^ 1) | return fixes
  let dets := names.zipIdx.filterMap fun (d, j) => if v.testBit (j + 1) then some (toString d) else none
  let (less, more) := if at_ v < at_ (v ^^^ 1) then (v, v ^^^ 1) else (v ^^^ 1, v)
  return s!"{fixes}. For example s = \{{", ".intercalate dets}}: the lightest C with L(C) = {less % 2} weighs {at_ less}, " ++
    s!"with L(C) = {more % 2} it weighs {at_ more}, so c = {less % 2}"

end LerProof.Load
