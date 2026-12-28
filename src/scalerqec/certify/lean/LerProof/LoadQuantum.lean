import LerProof.LoadCircuit
import LerProof.Fixed
/-!
# The rate of a circuit by Born's rule

    circuit_quantum name "circuit.stim"

reads a circuit, has the kernel find out whether its detectors and observables are fixed without noise, and states

    theorem name.quantum : (∃ o, name.circuit.Possible n o) ∧
      ∀ o, name.circuit.Possible n o → ∀ E, name.circuit.quantum n o E = name.circuit.expect fun d x => if E d x then 1 else 0

for its `n` qubits. So the numbers in the theorems about this circuit are probabilities of quantum mechanics: see `Circuit.ler_eq`,
`Circuit.otherAnswer_eq` and `Circuit.noneOrOther_eq`. It may follow
other commands with the same name and the same circuit.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

/-- The largest qubit in an operation. -/
def Op.last : Op → Nat
  | .H q | .S q | .R q | .M q _ => q
  | .CX a b | .CZ a b => max a b
  | .noise l => l.foldl (fun n a => (a.x ++ a.z).foldl max n) 0

elab "circuit_quantum " name:ident stim:str : command => atomically <| withLargeProofs do
  let base := (← getCurrNamespace) ++ name.getId
  let start ← IO.monoMsNow
  let C ← match Stim.readStim (← IO.FS.readFile stim.getString) with
    | .ok C => pure C
    | .error e => throwErrorAt stim "{stim}: {e}"
  let n := C.ops.foldl (fun n op => max n (Op.last op)) 0 + 1
  loadOps base C
  let read ← IO.monoMsNow
  try evaluate (base ++ `fixed) (mkApp2 (mkConst ``Circuit.fixedOk) (mkConst (base ++ `circuit)) (lit n)) catch e =>
    throwErrorAt stim "{stim}: the kernel does not find that all detectors and observables are fixed without noise: {e.toMessageData}"
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  let n := Syntax.mkNatLit n
  elabCommand <| ← `(/-- Each event about the detectors and observables has the probability that Born's rule gives. -/
    theorem $(id `quantum) : (∃ o, Circuit.Possible $(id `circuit) $n o) ∧
        ∀ o, Circuit.Possible $(id `circuit) $n o → ∀ E, Circuit.quantum $(id `circuit) $n o E =
          Circuit.expect $(id `circuit) fun d x => if E d x then 1 else 0 :=
      Circuit.born $(id `fixed))
  logInfo m!"the probabilities are those of quantum mechanics, for {n} qubits, {C.ops.length} operations and {""
    }{C.detectors.length} detectors; milliseconds: files {read - start}, kernel {(← IO.monoMsNow) - read}"

end LerProof.Load
