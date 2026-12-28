import LogicalQ.Kernel
/-!
# Circuits as data, and what a line of a derivation says

A program of the kernel contains functions, and nothing can look into a function.  Here is the same program as data.
Sets of qubits and sets of results are numbers in binary: Lean computes with them quickly.

This page gives the printed text its meaning (`Word.pauli`, `value`, `Circuit.prog`, `Assertion.at`, `Meets`).  It has to be read.
-/
namespace LogicalQ
variable {n : ℕ}

/-! ## Pauli operators -/

/-- `i^a X^x Z^z`.  Bit `q` of the numbers `x` and `z` belongs to qubit `q`. -/
structure Word (n : ℕ) where
  a : ZMod 4
  x : BitVec n
  z : BitVec n
deriving DecidableEq

def bits (v : BitVec n) (q : Fin n) : ZMod 2 := if v.toNat.testBit q then 1 else 0
/-- The operator that a word stands for. -/
def Word.pauli (w : Word n) : Pauli n := ⟨w.a, bits w.x, bits w.z⟩

/-- `(-1)^b p` -/
def Pauli.sg (b : Bool) (p : Pauli n) : Pauli n := if b then p.neg else p

/-! ## Results -/

/-- The sum (XOR) of some results.  Bit `i` of `m` says if the result number `i` takes part; the first result of a program has the
number 0.  A record has its last result first. -/
def value (m : ℕ) : Record → Bool
  | [] => false
  | r :: s => (m.testBit s.length && r) ^^ value m s

/-- A condition on the results. -/
inductive Cond
  | sum (m : ℕ)
  /-- one result: `back 0` is the last one, `back 1` the one before -/
  | back (k : ℕ)
  | not (e : Cond)
  | and (e f : Cond)
  | or (e f : Cond)
  | xor (e f : Cond)

def Cond.at : Cond → Record → Bool
  | sum m, s => value m s
  | back k, s => s.getD k false
  | not e, s => !e.at s
  | and e f, s => e.at s && f.at s
  | or e f, s => e.at s || f.at s
  | xor e f, s => e.at s ^^ f.at s

/-! ## Circuits -/

inductive Circuit (n : ℕ)
  | skip
  | abort
  | rot (p : Word n)
  | meas (p : Word n)
  | seq (c d : Circuit n)
  | ite (e : Cond) (c d : Circuit n)

namespace Circuit

/-- The number of results. -/
def size : Circuit n → ℕ
  | meas _ => 1
  | seq c d => c.size + d.size
  | ite _ c d => max c.size d.size
  | _ => 0

/-- `k` times the result 0, without touching a qubit: the operator 1 is measured. -/
def pad : ℕ → Prog n
  | 0 => .skip
  | k + 1 => .seq (.meas .one) (pad k)

/-- **What a circuit means**: a program of the kernel.  A result that was not measured, because the other branch was taken, is 0. -/
def prog : Circuit n → Prog n
  | skip => .skip
  | abort => .abort
  | rot p => .rot p.pauli
  | meas p => .meas p.pauli
  | seq c d => .seq c.prog d.prog
  | ite e c d => .ite e.at (.seq c.prog (pad (d.size - c.size))) (.seq d.prog (pad (c.size - d.size)))

end Circuit

/-! ## Assertions -/

/-- What a line of a derivation says about its place.  `is p m` is the operator `(-1)^m p`; `cases m a b` is `a` if the sum `m` is 1,
else `b`; `any`: whoever comes here is discarded later, so nothing has to hold; `fail`: nothing can help. -/
inductive Assertion (n : ℕ)
  | any
  | fail
  | is (p : Word n) (m : ℕ)
  | cases (m : ℕ) (a b : Assertion n)
deriving DecidableEq

def Assertion.at : Assertion n → Record → Want n
  | any, _ => .any
  | fail, _ => .fail
  | is p m, s => .is (p.pauli.sg (value m s))
  | cases m a b, s => if value m s then a.at s else b.at s

/-- **`c ⊨ A ↦ B`**: in every course of events, measuring `B` afterwards is the same as measuring `A` before. -/
def Meets (c : Circuit n) (A : Word n) (B : Assertion n) : Prop :=
  ∀ t K, Run c.prog [] t K → ∃ b, B.at t = .is b ∧ b.op * K = K * A.pauli.op

end LogicalQ
