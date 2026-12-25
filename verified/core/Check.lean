import ScalerCore.CertificateParse
import ScalerCore.CircuitQuantum

/-! `lake exe check FILE` reads a certificate (format: `ScalerCore/CertificateParse.lean`) and compares what the C++
compiler claims with the verified backward pass. It prints `ok` and exits with 0, or prints the first wrong line and
exits with 1; it exits with 2 if it cannot read the file. That `check` accepts only true claims is theorem `check_sound`.

`lake exe check --weights N FILE` is for the tests. It ignores the claims, runs the circuit on `N` qubits in the state
`|0…0⟩` according to the definitions in `ScalerCore/CircuitQuantum.lean`, and prints every possible course of events as
`weight : results that are 1 : outputs that are 1`. The time grows exponentially with the size of the circuit. -/

open ScalerCore.Clifford

/-- Compute all amplitudes now. Otherwise every use of the state would compute them again. -/
def tabulate (n : Nat) (b : Branch) : Branch :=
  let amplitudes := (Array.range (2 ^ n)).map fun i => b.state i.testBit
  { b with state := fun s => amplitudes.getD ((List.range n).foldr (fun q i => 2 * i + (s q).toNat) 0) 0 }

/-- `branches` without those that are impossible. -/
def possible (n D : Nat) : List Op → Pos → Branch → List Branch
  | [], _, b => [b]
  | op :: c, p, b => (op.act D p b).flatMap fun b =>
    let b := tabulate n b
    if norm n b.state = 0 then [] else possible n D c (op.next p) b

def weights (n : Nat) (c : List Op) : List String :=
  let last := after c
  let observables := c.foldl (fun m op => match op with | .observable j _ _ => max m (j + 1) | _ => m) 0
  let ones (k : Nat) (s : Nat → Bool) := " ".intercalate (((List.range k).filter s).map toString)
  (possible n last.dets c {} ⟨fun _ => false, fun _ => false, zeros n⟩).map fun b =>
    s!"{norm n b.state} : {ones last.recs b.recs} : {ones (last.dets + observables) b.out}"

def withCertificate (path : String) (f : Certificate → IO UInt32) : IO UInt32 := do
  match parse (← IO.FS.readFile path) with
  | .ok c => f c
  | .error e => IO.println s!"malformed certificate, {e}"; return 2

def main : List String → IO UInt32
  | [path] => withCertificate path fun c => do
    match check c with
    | none => IO.println s!"ok: {c.length} lines"; return 0
    | some (0, what) => IO.println s!"refused: {what}"; return 1
    | some (line, what) => IO.println s!"refused, line {line}: {what}"; return 1
  | ["--weights", n, path] => withCertificate path fun c => do
    let some n := n.toNat? | IO.println s!"expected a number of qubits instead of {n}"; return 2
    unless (circuitOf c).all (·.physical n) do IO.println s!"this circuit makes no sense on {n} qubits"; return 1
    (weights n (circuitOf c)).forM IO.println
    return 0
  | _ => do IO.println "usage: check [--weights N] FILE"; return 2
