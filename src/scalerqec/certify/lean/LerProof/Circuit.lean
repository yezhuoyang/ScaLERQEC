import LerProof.Spec
/-!
# Claims about circuits

With this file a claim can be made about a noisy circuit instead of a detector error model:

    theorem certified (D : Nat → Nat) (h : MinWeight graph D) : circuit.ler D ≤ hi

In addition to `Spec`, a reader then has to trust the definitions below.  They say how faults spread through a circuit of
Clifford gates, and which detectors they flip.  This is the Pauli-frame semantics from which Stim samples.  It describes
the difference to the run without faults, so it presumes that all detectors and observables are deterministic in that run.
The commands that read a Stim file make sure of this, see `Stim`.
-/
namespace LerProof
open DecoderProof

/-- The difference to the run without faults: the qubits with a bit flip, the qubits with a phase flip, and the inverted
measurement results. -/
structure PauliFrame where
  x : Nat → Bool
  z : Nat → Bool
  m : Nat → Bool

/-- No difference. -/
def PauliFrame.none : PauliFrame := ⟨fun _ => false, fun _ => false, fun _ => false⟩

/-- A fault.  With probability `p / den` it flips the bits of the qubits `x` and the phases of the qubits `z`, where a `Y`
error does both, and it inverts the measurement results `m`. -/
structure Fault where
  p : Nat
  x : List Nat
  z : List Nat
  m : List Nat
deriving Repr, DecidableEq

/-- The operations of a circuit, on qubits `q`, `a`, `b`. -/
inductive Op where
  | H (q : Nat)
  /-- The phase gate or its inverse. -/
  | S (q : Nat)
  | CX (a b : Nat)
  | CZ (a b : Nat)
  | R (q : Nat)
  /-- Measure `q`; this is result number `i`. -/
  | M (q i : Nat)
  /-- At most one of the faults occurs. -/
  | noise (faults : List Fault)
deriving Repr, DecidableEq

/-- What an operation does to the difference, noise apart. -/
def Op.spread : Op → PauliFrame → PauliFrame
  | .H q, s => { s with
      x := fun i => if i = q then s.z q else s.x i
      z := fun i => if i = q then s.x q else s.z i }
  | .S q, s => { s with z := fun i => if i = q then s.z q ^^ s.x q else s.z i }
  | .CX a b, s => { s with
      x := fun i => if i = b then s.x b ^^ s.x a else s.x i
      z := fun i => if i = a then s.z a ^^ s.z b else s.z i }
  | .CZ a b, s => { s with z := fun i => if i = a then s.z a ^^ s.x b else if i = b then s.z b ^^ s.x a else s.z i }
  | .R q, s => { s with
      x := fun i => if i = q then false else s.x i
      z := fun i => if i = q then false else s.z i }
  | .M q i, s => { s with m := fun j => if j = i then s.m i ^^ s.x q else s.m j }
  | .noise _, s => s

/-- `f` with the listed entries inverted. -/
def invert (f : Nat → Bool) : List Nat → Nat → Bool
  | [], i => f i
  | q :: l, i => if i = q then !invert f l i else invert f l i

/-- The difference after a fault. -/
def PauliFrame.hit (s : PauliFrame) (a : Fault) : PauliFrame := ⟨invert s.x a.x, invert s.z a.z, invert s.m a.m⟩

/-- Expected value of `f` after at most one of the listed faults, where `rest` is the probability of all other cases. -/
def oneOf (den : Nat) (f : PauliFrame → Rat) (s : PauliFrame) : List Fault → Rat → Rat
  | [], rest => rest * f s
  | a :: l, rest => (a.p : Rat) / den * f (s.hit a) + oneOf den f s l (rest - (a.p : Rat) / den)

/-- Expected value of `f` at the end of the operations. -/
def outcome (den : Nat) (f : PauliFrame → Rat) : List Op → PauliFrame → Rat
  | [], s => f s
  | .noise faults :: ops, s => oneOf den (outcome den f ops) s faults 1
  | op :: ops, s => outcome den f ops (op.spread s)

/-- Bit `d` tells whether an odd number of the results in set number `d` is inverted. -/
def parities (m : Nat → Bool) : List (List Nat) → Nat
  | [] => 0
  | l :: ls => (if l.foldr (fun i b => m i ^^ b) false then 1 else 0) + 2 * parities m ls

/-- A noisy circuit.  Detectors and observables are parities of measurement results. -/
structure Circuit where
  den : Nat
  ops : List Op
  detectors : List (List Nat)
  observables : List (List Nat)
deriving Repr, DecidableEq

/-- The logical error rate of the decoder `D`: the probability that the observables it predicts from the detectors are not
the observables that were flipped. -/
def Circuit.ler (C : Circuit) (D : Nat → Nat) : Rat :=
  outcome C.den (fun s => if D (parities s.m C.detectors) = parities s.m C.observables then 0 else 1) C.ops .none

/-- The same circuit with another denominator, so that all fault probabilities are multiplied by the factor `C.den / den`. -/
def Circuit.rescale (C : Circuit) (den : Nat) : Circuit := { C with den := den }

/-- The faults `l'` with the denominator `den'` are the faults `l` with the denominator `den`, but none of them is more than
`r` times as likely as before. -/
def Fault.Below (r : Rat) (den' den : Nat) : List Fault → List Fault → Prop
  | [], [] => True
  | a' :: l', a :: l =>
    (a'.x = a.x ∧ a'.z = a.z ∧ a'.m = a.m ∧ (a'.p : Rat) / den' ≤ r * ((a.p : Rat) / den)) ∧ Fault.Below r den' den l' l
  | _, _ => False

/-- The same operations, but no fault is more than `r` times as likely as before. -/
def Op.Below (r : Rat) (den' den : Nat) : List Op → List Op → Prop
  | [], [] => True
  | .noise l' :: ops', .noise l :: ops => Fault.Below r den' den l' l ∧ Op.Below r den' den ops' ops
  | op' :: ops', op :: ops => op' = op ∧ Op.Below r den' den ops' ops
  | _, _ => False

/-- `C'` is the circuit `C` with weaker noise: no fault is more than `r` times as likely as in `C`.  The faults need not become
weaker by the same factor.  A decoder for `C` keeps its weights when it is used for `C'`. -/
structure Circuit.Below (C' : Circuit) (r : Rat) (C : Circuit) : Prop where
  den : 0 < C'.den
  ops : Op.Below r C'.den C.den C'.ops C.ops
  detectors : C'.detectors = C.detectors
  observables : C'.observables = C.observables

/-- The operations may lead from the difference `s` to the difference `s'` with exactly `k` faults. -/
inductive Runs : List Op → PauliFrame → Nat → PauliFrame → Prop
  | done (s : PauliFrame) : Runs [] s 0 s
  /-- A gate, or a noisy operation without a fault, which does nothing. -/
  | step {op : Op} {ops : List Op} {s s' : PauliFrame} {k : Nat} (rest : Runs ops (op.spread s) k s') :
      Runs (op :: ops) s k s'
  | fault {faults : List Fault} {ops : List Op} {s s' : PauliFrame} {k : Nat} {a : Fault} (listed : a ∈ faults)
      (possible : 0 < a.p) (rest : Runs ops (s.hit a) k s') : Runs (.noise faults :: ops) s (k + 1) s'

/-- After a run with `k` faults or less, the decoder `D` predicts all observables correctly. -/
def Circuit.Corrects (C : Circuit) (D : Nat → Nat) (k : Nat) : Prop :=
  ∀ j ≤ k, ∀ s, Runs C.ops .none j s → D (parities s.m C.detectors) = parities s.m C.observables

/-! ## Names for common noise -/

/-- `X_ERROR(p / den)`. -/
def Op.flipX (p q : Nat) : Op := .noise [⟨p, [q], [], []⟩]

/-- `Z_ERROR(p / den)`. -/
def Op.flipZ (p q : Nat) : Op := .noise [⟨p, [], [q], []⟩]

/-- Invert the measurement result `i` with probability `p / den`. -/
def Op.flipM (p i : Nat) : Op := .noise [⟨p, [], [], [i]⟩]

/-- `DEPOLARIZE1(3 p / den)`: the three errors `X`, `Y`, `Z` have probability `p / den` each. -/
def Op.depolarize1 (p q : Nat) : Op := .noise [⟨p, [q], [], []⟩, ⟨p, [q], [q], []⟩, ⟨p, [], [q], []⟩]

/-- `DEPOLARIZE2(15 p / den)`: the fifteen errors on two qubits have probability `p / den` each. -/
def Op.depolarize2 (p a b : Nat) : Op := .noise [
  ⟨p, [b], [], []⟩, ⟨p, [b], [b], []⟩, ⟨p, [], [b], []⟩,
  ⟨p, [a], [], []⟩, ⟨p, [a, b], [], []⟩, ⟨p, [a, b], [b], []⟩, ⟨p, [a], [b], []⟩,
  ⟨p, [a], [a], []⟩, ⟨p, [a, b], [a], []⟩, ⟨p, [a, b], [a, b], []⟩, ⟨p, [a], [a, b], []⟩,
  ⟨p, [], [a], []⟩, ⟨p, [b], [a], []⟩, ⟨p, [b], [a, b], []⟩, ⟨p, [], [a, b], []⟩]

end LerProof
