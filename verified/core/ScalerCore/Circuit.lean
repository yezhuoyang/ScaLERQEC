import ScalerCore.Gates

/-!
# Stabilizer circuits

A circuit is a list of operations in the order of execution, each acting on one target, one pair or
one Pauli product. This is Stim's circuit language after unrolling `REPEAT`, splitting instructions
with many targets, and dropping annotations. `verified/tools/certify.py` does that translation.

Two of the operations, `error` and `flip`, are faults. A circuit without them is called *ideal*.
A noisy circuit is an ideal circuit into which a random choice of faults has been inserted.
-/

namespace ScalerCore.Clifford

/-- One factor of a Pauli product: a qubit with an X part and a Z part; both together mean `Y`. -/
structure Factor where
  qubit : Nat
  x : Bool
  z : Bool
  deriving DecidableEq, Repr

/-- A product of Pauli operators on different qubits. -/
abbrev Product := List Factor

inductive Op
  /-- A gate of the table on one qubit. -/
  | gate1 (g : Gate) (q : Nat)
  /-- A gate of the table on the pair `(a, b)`. -/
  | gate2 (g : Gate) (a b : Nat)
  /-- `exp(-iπ/4 P)`, or `exp(iπ/4 P)` if `dag`: Stim's `SPP` and `SPP_DAG` up to a global phase. -/
  | spp (dag : Bool) (P : Product)
  /-- Measure `P`, or `-P` if `neg`, and append the result to the record: `M`, `MX`, `MXX`, `MPP`, … -/
  | measure (neg : Bool) (P : Product)
  /-- Reset a qubit to the state with eigenvalue `+1` of the given Pauli operator. -/
  | reset (a : Factor)
  /-- Append a constant to the record: `MPAD`, and the herald of a heralded error. -/
  | pad (v : Bool)
  /-- Apply `P` if the result `rec[-k]` is 1. -/
  | feedback (k : Nat) (P : Product)
  /-- The next detector is the parity of the results `rec[-k]`, `k ∈ ks`. -/
  | detector (ks : List Nat)
  /-- Add the results `rec[-k]`, `k ∈ ks`, to observable `j`; the errors that anticommute with `P` also flip it. -/
  | observable (j : Nat) (ks : List Nat) (P : Product)
  /-- Fault: the Pauli error `P` happens here. -/
  | error (P : Product)
  /-- Fault: the result recorded last is wrong. -/
  | flip
  deriving Repr

/-- The number of results and of detectors before a point of a circuit. -/
structure Pos where
  recs : Nat := 0
  dets : Nat := 0
  deriving DecidableEq, Repr

/-- The position after one operation. -/
def Op.next : Op → Pos → Pos
  | .measure _ _, p | .pad _, p => { p with recs := p.recs + 1 }
  | .detector _, p => { p with dets := p.dets + 1 }
  | _, p => p

/-- The position after a circuit that starts at position `p`. -/
def after (c : List Op) (p : Pos := {}) : Pos := c.foldl (fun p op => op.next p) p

/-- Whether an operation is a fault. -/
def Op.isFault : Op → Bool
  | .error _ | .flip => true
  | _ => false

/-- The circuit without its faults. -/
def ideal (c : List Op) : List Op := c.filter (!·.isFault)

/-- No qubit occurs twice. -/
def Product.distinct (P : Product) : Bool := decide (P.map (·.qubit)).Nodup

/-- What Stim's parser guarantees: gates are used with the right number of different qubits, products
do not repeat a qubit, and a lookback stays within the record. The checker tests this. -/
def Op.wellFormed (p : Pos) : Op → Bool
  | .gate1 g _ => table.contains g && g.qubits == 1
  | .gate2 g a b => table.contains g && g.qubits == 2 && a != b
  | .spp _ P | .measure _ P | .error P => P.distinct
  | .reset a => a.x || a.z
  | .pad _ => true
  | .feedback k P => 0 < k && k ≤ p.recs && P.distinct
  | .detector ks => ks.all fun k => 0 < k && k ≤ p.recs
  | .observable _ ks P => (ks.all fun k => 0 < k && k ≤ p.recs) && P.distinct
  | .flip => 0 < p.recs

end ScalerCore.Clifford
