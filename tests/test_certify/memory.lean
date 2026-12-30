import Std.Data.HashMap
import LerProof.EveryModel
import LerProof.Stim
open LerProof

/-- For the program `matching` with `2 ^ 24` words of its memory for proposals, `d = r` up to 291 and `p = 1 / 1000`. -/
theorem every (d : Nat) (hd : 3 ≤ d) (odd : d % 2 = 1) (small : d ≤ 291) (propose : Nat → List Nat) (proper : (memory d d 1 1000).Proper) :
    ((memory d d 1 1000).withNoise proper).risk (matching (Memory.net d d).graph (Memory.net d d).n (2 ^ 24) propose)
      ((memory d d 1 1000).withNoise proper).otherAnswer ≤ (d + 1) * (d + 1) / 11 / 2 ^ d := by
  have a : (d + 1) * (d * (d + 1)) ≤ 292 * (291 * 292) := Nat.mul_le_mul (by omega) (Nat.mul_le_mul small (by omega))
  have b : (d + 1) * (d ^ 2 - 1) ≤ 292 * (291 ^ 2 - 1) := Nat.mul_le_mul (by omega) (Nat.sub_le_sub_right (Nat.pow_le_pow_left small 2) 1)
  have := (memory_matching d d 1 1000 ((d + 1) / 2) (2 ^ 24) odd hd (by omega) (by omega) (by decide) (by decide)
    (by rw [Nat.mul_assoc]; omega) propose).sound
  have one : (1000 * (((1 : Nat) : Rat) / (1000 : Nat))) = 1 := by decide +kernel
  rwa [one, one_pow', Rat.mul_one] at this

#print axioms every
#print axioms memory_matching_small

/-! ## The family is the circuit of ScaLERQEC -/

/-- New names for qubits and results, in the order in which they appear in the operations. -/
structure Names' where
  q : Std.HashMap Nat Nat := {}
  m : Std.HashMap Nat Nat := {}

def Names'.qubit (s : Names') (q : Nat) : Names' := if s.q.contains q then s else { s with q := s.q.insert q s.q.size }
def Names'.result (s : Names') (i : Nat) : Names' := if s.m.contains i then s else { s with m := s.m.insert i s.m.size }

def Names'.see (s : Names') : Op → Names'
  | .H q | .S q | .R q => s.qubit q
  | .CX a b | .CZ a b => (s.qubit a).qubit b
  | .M q i => (s.qubit q).result i
  | .noise l => l.foldl (fun s f => f.m.foldl Names'.result ((f.x ++ f.z).foldl Names'.qubit s)) s

def Names'.op (s : Names') : Op → Op
  | .H q => .H s.q[q]! | .S q => .S s.q[q]! | .R q => .R s.q[q]!
  | .CX a b => .CX s.q[a]! s.q[b]! | .CZ a b => .CZ s.q[a]! s.q[b]! | .M q i => .M s.q[q]! s.m[i]!
  | .noise l => .noise (l.map fun f => { f with x := f.x.map (s.q[·]!), z := f.z.map (s.q[·]!), m := f.m.map (s.m[·]!) })

def renamed (C : Circuit) : Circuit :=
  let s := C.ops.foldl Names'.see {}
  let set (l : List Nat) := (l.map (s.m[·]!)).mergeSort
  ⟨C.den, C.ops.map s.op, C.detectors.map set, C.observables.map set⟩

/-- All numerators times `k`, without the errors that never happen. -/
def scaled (k : Nat) (C : Circuit) : List Op :=
  C.ops.filterMap fun
    | .noise l =>
      let l := (l.filter (0 < ·.p)).map fun f => { f with p := f.p * k }
      if l.isEmpty then none else some (.noise l)
    | op => some op

/-- The circuit in the file and the member of the family with the rates `N` and `p = 1 / 1000`: do they have the same operations, the same faults,
the same observable, and does the file have all changes of the family, each once?  With the number of operations and of changes. -/
def compare (file : String) (N : Rates) (d r : Nat) : IO String := do
  let .ok C := Stim.readStim (← IO.FS.readFile file) | return "not read"
  let A := renamed C
  let B := renamed (memoryOf (N.times 1 1000) d r)
  let ops := scaled A.den B
  let both := B.detectors.filter fun D => A.detectors.count D = 1 && B.detectors.count D = 1
  return s!"{scaled B.den A == ops && A.observables == B.observables && both.length == B.detectors.length} {ops.length} {B.detectors.length}"
