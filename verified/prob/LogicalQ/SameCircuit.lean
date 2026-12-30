import LogicalQ.Block
import LogicalQ.Text
import LogicalQ.NoiseResults
/-!
# The circuit of an experiment is the program that is proved

A program is a circuit of LogicalQ, and noise is about the operations of a circuit.  Here the first becomes a list of the second, and two such lists are
compared.  This page has to be read.

* The program becomes a list of operations: `Circuit.ops`.  The bits that go in are known, so every decision about them is made.
* Both lists have the same operations on every qubit, in the same order, and the same measurements in the same order (`sameOps`).  So one list becomes the
  other if operations without a common qubit change their places.
* A sum of results becomes the numbers of the measurements in it: `numbersOf`.  `onesOf m k` are the bits of `m` below `k` that are 1 (`onesOf_eq`).
-/
namespace LogicalQ
open ScalerCore.Clifford (Op Factor)
variable {n : ℕ}

/-- What is known about a result: its value, the number of its measurement, or nothing. -/
inductive Result
  | value (b : Bool)
  | number (i : ℕ)
  | hidden
deriving DecidableEq

/-- The values of a sum of results, if all of them are known.  The last result is the first one of the list. -/
def valueOf (m : ℕ) : List Result → Option Bool
  | [] => some false
  | r :: s => if m.testBit s.length then match r with
      | .value b => (valueOf m s).map (b ^^ ·)
      | _ => none
    else valueOf m s

def Cond.known (s : List Result) : Cond → Option Bool
  | .sum m => valueOf m s
  | .back k => match s[k]? with
    | some (.value b) => some b
    | _ => none
  | .not e => (e.known s).map (!·)
  | .and e f => (e.known s).bind fun a => (f.known s).map (a && ·)
  | .or e f => (e.known s).bind fun a => (f.known s).map (a || ·)
  | .xor e f => (e.known s).bind fun a => (f.known s).map (a ^^ ·)

/-- `f x`, where the kernel computes the number `x` first. -/
def computed {α : Type} (x : ℕ) (f : ℕ → α) : α := match x with
  | 0 => f 0
  | n + 1 => f (n + 1)
theorem computed_eq {α : Type} (x : ℕ) (f : ℕ → α) : computed x f = f x := by cases x <;> rfl

/-- The bits that are 1 of a number with `2 ^ k` bits, from the lowest one on, and `a` more. -/
def bitsFrom : ℕ → ℕ → ℕ → List ℕ
  | 0, a, m => if m = 0 then [] else [a]
  | k + 1, a, m => if m = 0 then [] else computed (m % 2 ^ 2 ^ k) fun low => computed (m / 2 ^ 2 ^ k) fun high => bitsFrom k a low ++ bitsFrom k (a + 2 ^ k) high

/-- **The bits of `m` that are 1**, below `k`: this is `(List.range k).filter m.testBit` (`onesOf_eq`).  The kernel of Lean needs much time for many numbers with more than 64 bits,
so this cuts the number in halves. -/
def onesOf (m k : ℕ) : List ℕ := bitsFrom (k.log2 + 1) 0 (m % 2 ^ k)

theorem bitsFrom_eq : ∀ k a m, m < 2 ^ 2 ^ k → bitsFrom k a m = ((List.range (2 ^ k)).filter m.testBit).map (a + ·)
  | 0, a, m, h => by
    have : m = 0 ∨ m = 1 := by have : m < 2 := by simpa using h
                               omega
    rcases this with rfl | rfl <;> simp [bitsFrom]
  | k + 1, a, m, h => by
    rw [bitsFrom, computed_eq, computed_eq]
    split_ifs with z
    · subst z; simp
    · have two : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by ring
      rw [bitsFrom_eq k _ _ (Nat.mod_lt _ (by positivity)), bitsFrom_eq k _ _ (Nat.div_lt_of_lt_mul (by rwa [← pow_add, ← two])), two, List.range_add, List.filter_append,
        List.map_append, List.filter_map, List.map_map]
      congr 1
      · congr 1
        exact List.filter_congr fun i hi => by rw [Nat.testBit_mod_two_pow, decide_eq_true (List.mem_range.1 hi), Bool.true_and]
      · congr 1
        · funext i; simp only [Function.comp_apply]; omega
        · exact List.filter_congr fun i _ => by rw [Nat.testBit_div_two_pow, Function.comp_apply, Nat.add_comm]

theorem onesOf_eq (m k : ℕ) : onesOf m k = (List.range k).filter m.testBit := by
  have le : k ≤ 2 ^ (k.log2 + 1) := Nat.lt_log2_self.le
  rw [onesOf, bitsFrom_eq _ _ _ ((Nat.mod_lt _ (by positivity)).trans_le (Nat.pow_le_pow_right (by norm_num) le)), ← Nat.add_sub_cancel' le, List.range_add, List.filter_append]
  have none : ((List.range (2 ^ (k.log2 + 1) - k)).map (k + ·)).filter (m % 2 ^ k).testBit = [] := by
    refine List.filter_eq_nil_iff.2 fun i hi => ?_
    obtain ⟨j, -, rfl⟩ := List.mem_map.1 hi
    simp [Nat.testBit_mod_two_pow]
  rw [none, List.append_nil]
  simp only [Nat.zero_add, List.map_id']
  exact List.filter_congr fun i hi => by rw [Nat.testBit_mod_two_pow, decide_eq_true (List.mem_range.1 hi), Bool.true_and]

/-- An operator as a product, from the lowest qubit on: those with an X, Y or Z. -/
def Word.factors (p : Word n) : List Factor := (onesOf (p.x.toNat ||| p.z.toNat) n).map fun q => ⟨q, p.x.toNat.testBit q, p.z.toNat.testBit q⟩
/-- Every qubit is asked, and each one with a letter is there once. -/
theorem Word.factors_eq (p : Word n) :
    p.factors = ((List.range n).filter fun q => p.x.toNat.testBit q || p.z.toNat.testBit q).map fun q => ⟨q, p.x.toNat.testBit q, p.z.toNat.testBit q⟩ := by
  rw [factors, onesOf_eq]
  congr 1
  exact List.filter_congr fun q _ => Nat.testBit_or ..

/-- Is the operator `-1` times the product of its letters?  `none` if it is `i` or `-i` times this product.  Each Y is `i` times X and Z. -/
def Word.minus (p : Word n) : Option Bool :=
  let ys := (p.factors.filter fun f => f.x && f.z).length
  if p.a.val = ys % 4 then some false else if p.a.val = (ys + 2) % 4 then some true else none
/-- The same with numbers modulo 4 -/
theorem Word.minus_eq (p : Word n) : p.minus = let ys := (p.factors.filter fun f => f.x && f.z).length
    if p.a = ys then some false else if p.a = ys + 2 then some true else none := by
  have key (m : ℕ) : p.a.val = m % 4 ↔ p.a = (m : ZMod 4) := by rw [← ZMod.val_natCast 4 m]; exact ⟨fun h => ZMod.val_injective 4 h, congrArg _⟩
  simp only [minus, key]
  push_cast
  rfl

/-- The names of the gates of `ones` and `twos`, for the other circuit. -/
def oneGates : List (Noise.Gate × ((q : ℕ) → q < n → Circuit n)) :=
  [(.S, @Circuit.S n), (.S_DAG, @Circuit.S_DAG n), (.SQRT_X, @Circuit.SQRT_X n), (.SQRT_X_DAG, @Circuit.SQRT_X_DAG n), (.SQRT_Y, @Circuit.SQRT_Y n),
    (.SQRT_Y_DAG, @Circuit.SQRT_Y_DAG n), (.H, @Circuit.H n), (.C_XYZ, @Circuit.C_XYZ n), (.C_ZYX, @Circuit.C_ZYX n)]
def twoGates : List (Noise.Gate × ((a b : ℕ) → a < n → b < n → Circuit n)) :=
  [(.CX, @Circuit.CX n), (.CY, @Circuit.CY n), (.CZ, @Circuit.CZ n), (.SWAP, @Circuit.SWAP n)]

/-- The gates that a circuit is.  A Pauli operator is twice the same rotation.  The longest gate, SWAP, has nine rotations. -/
def Circuit.gates (c : Circuit n) : Option (List Op) := c.turns.bind fun ps =>
  let pauli := match ps with
    | [p, q] => if p = q && p.minus.isSome then some p.factors else none
    | _ => none
  match pauli with
  | some l => l.mapM fun f => (Noise.Gate.entry (if f.x then if f.z then .Y else .X else .Z)).map (.gate1 · f.qubit)
  | none =>
    if 9 < ps.length then none else
    let is := fun g : Circuit n => decide (g.turns = some ps)
    let one : ℕ → List Op := fun a => if h : a < n then (oneGates.filter fun g => is (g.2 a h)).filterMap fun g => g.1.entry.map (.gate1 · a) else []
    let two : ℕ → ℕ → List Op := fun a b => if h : a < n ∧ b < n ∧ a ≠ b then (twoGates.filter fun g => is (g.2 a b h.1 h.2.1)).filterMap fun g => g.1.entry.map (.gate2 · a b) else []
    match ((ps.flatMap Word.factors).map (·.qubit)).eraseDups with
    | [a] => (one a).head?.map ([·])
    | [a, b] => (two a b ++ two b a).head?.map ([·])
    | _ => none

/-- The operations of a circuit and its results, after the results `s` and `k` measurements.  `none`: something has no operation there, or a decision is
about a result that is not known. -/
def Circuit.ops : Circuit n → List Result → ℕ → Option (List Op × List Result × ℕ)
  | .skip, s, k => some ([], s, k)
  | .abort, _, _ => none
  | .rot p, s, k => (Circuit.rot p).gates.map (·, s, k)
  | .meas p, s, k => if p.factors = [] then none else p.minus.map fun b => ([.measure b p.factors], .number k :: s, k + 1)
  | .seq c d, s, k => match prepared (.seq c d), (Circuit.seq c d).gates with
    | some q, _ => some ([.reset ⟨q, false, true⟩], .hidden :: s, k)
    | _, some l => some (l, s, k)
    | _, _ => (c.ops s k).bind fun x => (d.ops x.2.1 x.2.2).map fun y => (x.1 ++ y.1, y.2)
  | .ite e c d, s, k => (e.known s).bind fun b =>
    let zeros := List.replicate (max c.size d.size - (if b then c.size else d.size)) (.value false)
    (if b then c.ops s k else d.ops s k).map fun x => (x.1, zeros ++ x.2.1, x.2.2)

/-- The qubits of an operation. -/
def qubitsOf : Op → List ℕ
  | .gate1 _ q => [q]
  | .gate2 _ a b => [a, b]
  | .spp _ P | .measure _ P | .feedback _ P | .error P | .observable _ _ P => P.map (·.qubit)
  | .reset a => [a.qubit]
  | _ => []

/-- A gate on one qubit, as an operation. -/
def Noise.Gate.on (g : Noise.Gate) (q : ℕ) : List Op := (g.entry.map (.gate1 · q)).toList

/-- Is this the same operation? -/
def sameOp : Op → Op → Bool
  | .gate1 g q, .gate1 h r => g = h && q = r
  | .gate2 g a b, .gate2 h c d => g = h && a = c && b = d
  | .measure b P, .measure c Q => b = c && P = Q
  | .reset a, .reset b => a = b
  | .spp b P, .spp c Q => b = c && P = Q
  | _, _ => false

def sameList (l l' : List Op) : Bool := l.length = l'.length && (l.zip l').all fun x => sameOp x.1 x.2
def isMeasure : Op → Bool
  | .measure .. => true
  | _ => false

/-- **The same operations on every qubit in the same order, and the same measurements in the same order.** -/
def sameOps (n : ℕ) (l l' : List Op) : Bool :=
  l.length = l'.length && sameList (l.filter isMeasure) (l'.filter isMeasure) && ((l ++ l').all fun o => (qubitsOf o).all (· < n)) &&
  (List.range n).all fun q => sameList (l.filter fun o => (qubitsOf o).contains q) (l'.filter fun o => (qubitsOf o).contains q)

/-- The numbers of the measurements in a sum of results, and the sum of its known values.  `none`: a result is in it that nobody sees.  The result 0 is the last one of `s`. -/
def numbersOf (m : ℕ) (s : List Result) : Option (List ℕ × Bool) :=
  (onesOf m s.length).foldlM (fun x i => match s.reverse[i]? with
    | some (Result.value b) => some (x.1, x.2 ^^ b)
    | some (Result.number j) => some (x.1 ++ [j], x.2)
    | _ => none) ([], false)

end LogicalQ
