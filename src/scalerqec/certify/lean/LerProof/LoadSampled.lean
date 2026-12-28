import LerProof.LoadCircuit
import LerProof.Sampled
/-!
# From a sample to a theorem

The command `sampled_certificate name "circuit.stim" shots failures "δ"` is for a sample that was taken elsewhere: a decoder
has failed `failures` times in `shots` independent runs of the circuit.  It defines `name.circuit` and proves

    theorem name.sampled {D : Nat → Nat} (h : hi < name.circuit.ler D) : atMost (name.circuit.ler D) shots failures ≤ δ

In words: if the logical error rate of the decoder were larger than `hi`, then so few failures would have had a probability
of at most `δ`.  Here `hi` is the least fraction with four digits that passes the check `tailOk`.  How it is found does not
matter, because the kernel repeats the check.

The theorem holds for every decoder `D`, but a sample says something about one only: the decoder that was run.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

/-- The least fraction with four digits that passes the check, or nothing if none below one does. -/
def leastLimit (n k d₁ d₂ : Nat) : Option (Nat × Nat) := Id.run do
  let ok (m e : Nat) : Bool := tailOk n k m (10 ^ e) d₁ d₂
  -- the power of ten: begin near `k / n`, since fractions far above it make the check slow
  let mut e := 4
  while (k + 1) * 10 ^ e < 1000 * n do e := e + 1
  while 4 < e && !ok 9999 e do e := e - 1
  unless ok 9999 e do return none
  let mut low := 1000
  let mut high := 9999
  while ok low e do
    e := e + 1
    high := 10000
  -- the digits: `low / 10 ^ e` fails and `high / 10 ^ e` passes
  while low + 1 < high do
    let mid := (low + high) / 2
    if ok mid e then high := mid else low := mid
  return some (if high = 10000 then (1000, 10 ^ (e - 1)) else (high, 10 ^ e))

/-- Have the kernel check the probabilities in the circuit, one stretch after the other.  This proves `name.fair`, which says
that the circuit is proper. -/
def checkFair (base : Name) (C : Circuit) : CommandElabM Unit := do
  let op := mkConst ``Op
  let den := lit C.den
  let refl := mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) (mkConst ``Bool.true)
  let mut proof := refl
  let mut ops := nil op
  for j in (List.range (stretchesOf C).size).reverse do
    let part := mkConst (item base "ops" j)
    let fair := item base "fair" j
    evaluate fair (mkApp2 (mkConst ``Circuit.fairOk) den part)
    proof := mkAppN (mkConst ``Circuit.fairOk_append) #[den, part, ops, mkConst fair, proof]
    ops := append op part ops
  let circuit := mkConst (base ++ `circuit)
  prove (base ++ `fair) (mkApp (mkConst ``Circuit.Proper) circuit)
    (mkApp3 (mkConst ``Circuit.proper_of_ok) circuit refl proof)

/-- Read the circuit, find the limit, and prove the theorem. -/
def loadSampled (name : Ident) (stim : StrLit) (n k : Nat) (δ : StrLit) : CommandElabM Unit := do
  let base := (← getCurrNamespace) ++ name.getId
  let start ← IO.monoMsNow
  let C ← match Stim.readStim (← IO.FS.readFile stim.getString) with
    | .ok C => pure C
    | .error e => throwError "{stim}: {e}"
  let (d₁, d₂) ← match Stim.decimal δ.getString with
    | .ok d => pure (d.m, 10 ^ d.k)
    | .error e => throwError e
  unless 0 < d₁ && d₁ < d₂ do throwError "{δ} is not a probability between zero and one"
  if n < k then throwError "{k} failures are more than {n} shots"
  let read ← IO.monoMsNow
  let some (u₁, u₂) := leastLimit n k d₁ d₂ | throwError "{k} failures in {n} shots exclude no logical error rate"
  let found ← IO.monoMsNow
  loadOps base C
  checkFair base C
  let circuit ← IO.monoMsNow
  evaluate (base ++ `tail) (mkAppN (mkConst ``tailOk) (#[n, k, u₁, u₂, d₁, d₂].map lit))
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  let num (n : Nat) := Syntax.mkNatLit n
  let D := mkIdent `D
  elabCommand <| ← `(/-- If the logical error rate were larger, so few failures in so many runs would be unlikely. -/
    theorem $(id `sampled) {$D : Nat → Nat}
        (h : ($(num u₁) : Rat) / $(num u₂) < Circuit.ler $(id `circuit) $D) :
        atMost (Circuit.ler $(id `circuit) $D) $(num n) $(num k) ≤ ($(num d₁) : Rat) / $(num d₂) :=
      Circuit.sampled $(id `fair) $(id `tail) h)
  logInfo m!"the logical error rate is at most {u₁}/{u₂}, or so few failures ({k} in {n} shots) had a probability of {""
    }at most {d₁}/{d₂}; {C.ops.length} operations; milliseconds: file {read - start}, search {found - read}, {""
    }circuit {circuit - found}, claim {(← IO.monoMsNow) - circuit}"

elab "sampled_certificate " name:ident stim:str shots:num failures:num δ:str : command => atomically do
  -- one theorem after the other, so that not all of them are in memory at the same time
  withScope (fun s => { s with opts := Elab.async.set s.opts false }) do
    loadSampled name stim shots.getNat failures.getNat δ

end LerProof.Load
