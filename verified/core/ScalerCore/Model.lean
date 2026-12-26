import ScalerCore.Kernel

/-!
# What the kernels compute, as plain functions

`ScalerCore/Spec.lean` proves that running a kernel gives exactly these functions of its inputs.
`verified/prob` proves what their results are distributed like when the random words are uniform.
Out-of-range reads give 0 here; the theorems in `Spec.lean` assume inputs for which there are none.
-/

namespace ScalerCore.Model

/-! ### Random words -/

/-- State of the generator xoshiro256++. -/
structure Rng where
  s0 : UInt64
  s1 : UInt64
  s2 : UInt64
  s3 : UInt64
  deriving DecidableEq, Repr, Inhabited

/-- The word that the next step outputs. -/
def Rng.out (s : Rng) : UInt64 :=
  let x := s.s0 + s.s3
  ((x <<< 23) ||| (x >>> 41)) + s.s0

/-- The state after one step. -/
def Rng.next (s : Rng) : Rng :=
  let s2 := s.s2 ^^^ s.s0
  let s3 := s.s3 ^^^ s.s1
  { s0 := s.s0 ^^^ s3
    s1 := s.s1 ^^^ s2
    s2 := s2 ^^^ (s.s1 <<< 17)
    s3 := (s3 <<< 45) ||| (s3 >>> 19) }

/-- The state after `n` steps. -/
def Rng.skip (s : Rng) : Nat → Rng
  | 0 => s
  | n + 1 => (s.skip n).next

/-- The `i`-th word drawn from state `s`, counting from 0. -/
def Rng.word (s : Rng) (i : Nat) : UInt64 := (s.skip i).out

/-- A generator state as the kernels keep it in memory, in the array `st`. -/
def Rng.ofArray (a : Array UInt64) : Rng := ⟨a.getD 0 0, a.getD 1 0, a.getD 2 0, a.getD 3 0⟩
def Rng.toArray (s : Rng) : Array UInt64 := #[s.s0, s.s1, s.s2, s.s3]

/-! ### Alias tables -/

/-- The outcome of alias table `tab` for the random word `r`. -/
def pick (tab : Array UInt64) (shift r : UInt64) : UInt64 :=
  let slot := r >>> shift
  let z := tab.getD slot.toNat 0
  if (r &&& (0xffffffffff : UInt64)) < z >>> 24 then slot else z &&& 0xffffff

/-! ### Fault columns -/

/-- Columns in kernel form: column `c` XORs `mask[c·stride+j]` into word `word[c·stride+j]` of a row.
These are the kernels' arrays `mk` and `wd`. -/
structure Columns where
  stride : Nat
  word : Array UInt64
  mask : Array UInt64

/-- Column `c` exists: its entries lie inside the arrays. -/
def Columns.Has (cols : Columns) (c : Nat) : Prop :=
  (c + 1) * cols.stride ≤ cols.word.size ∧ (c + 1) * cols.stride ≤ cols.mask.size

/-- Every word that a column touches lies inside a row of `words` words. -/
def Columns.Fits (cols : Columns) (words : Nat) : Prop := ∀ w ∈ cols.word, w.toNat < words

/-- XOR `m` into word `w`. -/
def xorAt (out : Array UInt64) (w : Nat) (m : UInt64) : Array UInt64 :=
  out.setIfInBounds w (out.getD w 0 ^^^ m)

/-- XOR column `c` into the row that starts at word `base`. -/
def flip (cols : Columns) (base c : Nat) (out : Array UInt64) : Array UInt64 :=
  (List.range cols.stride).foldl (init := out) fun o j =>
    xorAt o (base + (cols.word.getD (c * cols.stride + j) 0).toNat) (cols.mask.getD (c * cols.stride + j) 0)

/-! ### The kernels -/

/-- The row and the column of the event drawn with random word `r`. -/
def event (tab : Array UInt64) (shift smask r : UInt64) : Nat × Nat :=
  (((r >>> 40) &&& smask).toNat, (pick tab shift r).toNat)

/-- Kernel `scatter`, as a function of its random words `word 0, word 1, …` -/
def scatter (ctab : Array UInt64) (cshift lo : UInt64) (tab : Array UInt64) (shift smask : UInt64)
    (words : Nat) (cols : Columns) (word : Nat → UInt64) (out : Array UInt64) : Array UInt64 :=
  (List.range (lo + pick ctab cshift (word 0)).toNat).foldl (init := out) fun o i =>
    let (row, c) := event tab shift smask (word (i + 1))
    flip cols (row * words) c o

/-- Kernel `draw`: the values stored in `dst`. -/
def draw (tab : Array UInt64) (shift lo : UInt64) (n : Nat) (word : Nat → UInt64) : Array UInt64 :=
  Array.ofFn (n := n) fun i => (lo + pick tab shift (word i)) &&& 0xffffffff

/-- Kernel `sum`. -/
def sum (cnt : Array UInt64) (shots : Nat) : UInt64 :=
  (List.range shots).foldl (fun t i => t + cnt.getD i 0) 0

/-- Position of shot `i`'s first event: the events are stored shot after shot. -/
def first (cnt : Array UInt64) (i : Nat) : Nat :=
  (List.range i).foldl (fun t k => t + (cnt.getD k 0).toNat) 0

/-- The columns drawn in shot `i`, in order. -/
def eventsOf (cnt ev : Array UInt64) (i : Nat) : List Nat :=
  (List.range (cnt.getD i 0).toNat).map fun k => (ev.getD (first cnt i + k) 0).toNat

/-- Replace all but the first event of each group by `null`; group 0 is "no group". -/
def keepFirst (grp : Nat → Nat) (null : Nat) : List Nat → List Nat → List Nat
  | _, [] => []
  | seen, c :: cs =>
    if grp c ≠ 0 ∧ grp c ∈ seen then null :: keepFirst grp null seen cs
    else c :: keepFirst grp null (grp c :: seen) cs

/-- Kernel `apply`. -/
def apply (cnt ev : Array UInt64) (cols : Columns) (shots words : Nat) (out : Array UInt64) : Array UInt64 :=
  (List.range shots).foldl (init := out) fun o i =>
    (eventsOf cnt ev i).foldl (init := o) fun o c => flip cols (i * words) c o

/-- Kernel `weigh`: the value stored in `res[i]`. -/
def weigh (cnt ev lw : Array UInt64) (i : Nat) : UInt64 :=
  (eventsOf cnt ev i).foldl (fun t c => t + lw.getD c 0) 0

/-! ### Reading results bit by bit -/

/-- Bit `b` of row `row`. -/
def bit (words : Nat) (out : Array UInt64) (row b : Nat) : Bool :=
  (out.getD (row * words + b / 64) 0).toNat.testBit (b % 64)

/-- Whether column `c` flips bit `b`. -/
def Columns.flips (cols : Columns) (c b : Nat) : Bool :=
  (List.range cols.stride).foldl (init := false) fun p j =>
    p ^^ ((cols.word.getD (c * cols.stride + j) 0).toNat == b / 64 &&
      (cols.mask.getD (c * cols.stride + j) 0).toNat.testBit (b % 64))

end ScalerCore.Model
