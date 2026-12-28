import LerProof.Circuit
import LerProof.EverySteps
/-!
# A memory of the rotated surface code, for every distance and every number of rounds

`memory d r a b` keeps `|0⟩` in the rotated surface code of odd distance `d` for `r` rounds, with the noise SD6 of strength
`p = a / b`: every preparation, gate, idle step and measurement fails with probability `p`.  The decoder gets the changes of
the checks `Z`, and `L(T)` tells whether `Z̄`, the product of `Z` on the column `x = 1`, was flipped.

The qubits have places `(x, y)` with `0 ≤ x, y ≤ 2 d`:

* data where both are odd,
* checks `Z` where both are even and `x + y` is a multiple of 4, between the sides `x = 0` and `x = 2 d`,
* checks `X` where both are even and `x + y` is not a multiple of 4, between the sides `y = 0` and `y = 2 d`.
-/
namespace LerProof.Memory

/-- A place of a qubit. -/
abbrev Cell := Nat × Nat

section
variable (d : Nat) (q : Cell)

def Data : Prop := q.1 % 2 = 1 ∧ q.2 % 2 = 1 ∧ q.1 < 2 * d ∧ q.2 < 2 * d
def CheckZ : Prop := q.1 % 2 = 0 ∧ q.2 % 2 = 0 ∧ (q.1 + q.2) % 4 = 0 ∧ 2 ≤ q.1 ∧ q.1 + 2 ≤ 2 * d ∧ q.2 ≤ 2 * d
def CheckX : Prop := q.1 % 2 = 0 ∧ q.2 % 2 = 0 ∧ (q.1 + q.2) % 4 = 2 ∧ 2 ≤ q.2 ∧ q.2 + 2 ≤ 2 * d ∧ q.1 ≤ 2 * d

instance : Decidable (Data d q) := by unfold Data; infer_instance
instance : Decidable (CheckZ d q) := by unfold CheckZ; infer_instance
instance : Decidable (CheckX d q) := by unfold CheckX; infer_instance
end

variable (d r a : Nat)

/-- All places, row by row. -/
def board : List Cell := (List.range (2 * d + 1)).flatMap fun y => (List.range (2 * d + 1)).map fun x => (x, y)

def datas : List Cell := (board d).filter fun q => Data d q
def checksZ : List Cell := (board d).filter fun q => CheckZ d q
def checksX : List Cell := (board d).filter fun q => CheckX d q

/-- The data qubit that the check `X` at `q` meets in step `s` of a round. -/
def meetX (s : Nat) (q : Cell) : Cell := match s with
  | 0 => (q.1 + 1, q.2 + 1)
  | 1 => (q.1 + 1, q.2 - 1)
  | 2 => (q.1 - 1, q.2 + 1)
  | _ => (q.1 - 1, q.2 - 1)

/-- The data qubit that the check `Z` at `q` meets in step `s` of a round. -/
def meetZ (s : Nat) (q : Cell) : Cell := match s with
  | 0 => (q.1 + 1, q.2 + 1)
  | 1 => (q.1 - 1, q.2 + 1)
  | 2 => (q.1 + 1, q.2 - 1)
  | _ => (q.1 - 1, q.2 - 1)

/-- The gates `CX` of step `s`, each with its control and its target. -/
def gates (s : Nat) : List (Cell × Cell) :=
  ((checksX d).filter fun q => Data d (meetX s q)).map (fun q => (q, meetX s q)) ++
    ((checksZ d).filter fun q => Data d (meetZ s q)).map fun q => (meetZ s q, q)

/-- The qubits without a gate in step `s`. -/
def idle (s : Nat) : List Cell :=
  (datas d ++ checksX d ++ checksZ d).filter fun q => ∀ g ∈ gates d s, q ≠ g.1 ∧ q ≠ g.2

/-- The number of the qubit at a place. -/
def num (q : Cell) : Nat := q.2 * (2 * d + 1) + q.1

/-- The number of the result of the qubit at `q` in round `t`. -/
def result (t : Nat) (q : Cell) : Nat := t * (2 * d + 1) ^ 2 + num d q

/-- Step `s` of a round: the gates, each with the noise of two qubits, and the noise of the other qubits. -/
def step (s : Nat) : List Op :=
  (gates d s).map (fun g => .CX (num d g.1) (num d g.2)) ++
    ((gates d s).map (fun g => .depolarize2 a (num d g.1) (num d g.2)) ++
      (idle d s).map fun q => .depolarize1 (5 * a) (num d q))

def start : List Op :=
  (datas d).map (fun q => .R (num d q)) ++ ((datas d).map (fun q => .flipX (15 * a) (num d q)) ++
    ((checksX d).flatMap (fun q => [.R (num d q), .H (num d q)]) ++ ((checksX d).map (fun q => .flipZ (15 * a) (num d q)) ++
      ((checksZ d).map (fun q => .R (num d q)) ++ (checksZ d).map fun q => .flipX (15 * a) (num d q)))))

/-- After round `t`, if it is not the last one: measure the checks and prepare them again, while the data are idle. -/
def between (t : Nat) : List Op :=
  (checksX d).map (fun q => .flipZ (15 * a) (num d q)) ++
    ((checksX d).flatMap (fun q => [.H (num d q), .M (num d q) (result d t q), .R (num d q), .H (num d q)]) ++
      ((checksX d).map (fun q => .flipZ (15 * a) (num d q)) ++ ((checksZ d).map (fun q => .flipX (15 * a) (num d q)) ++
        ((checksZ d).flatMap (fun q => [.M (num d q) (result d t q), .R (num d q)]) ++
          ((checksZ d).map (fun q => .flipX (15 * a) (num d q)) ++ (datas d).map fun q => .depolarize1 (5 * a) (num d q))))))

/-- After the last round `t`: measure the checks and the data. -/
def finish (t : Nat) : List Op :=
  (checksX d).map (fun q => .flipZ (15 * a) (num d q)) ++
    ((checksX d).flatMap (fun q => [.H (num d q), .M (num d q) (result d t q), .H (num d q)]) ++
      ((checksZ d ++ datas d).map (fun q => .flipX (15 * a) (num d q)) ++
        (checksZ d ++ datas d).map fun q => .M (num d q) (result d t q)))

/-- Round `t` and the `n` rounds after it, which are the last ones. -/
def rounds : Nat → Nat → List Op
  | t, 0 => step d a 0 ++ (step d a 1 ++ (step d a 2 ++ (step d a 3 ++ finish d a t)))
  | t, n + 1 => step d a 0 ++ (step d a 1 ++ (step d a 2 ++ (step d a 3 ++ (between d a t ++ rounds (t + 1) n))))

/-- The qubit of the check at a place `(l, a, b)`. -/
def cell (P : Point) : Cell := (2 * P.1, 4 * P.2.1 - 2 * P.1)

/-- The data qubits of the check `Z` at `q`. -/
def corners (q : Cell) : List Cell :=
  [(q.1 - 1, q.2 - 1), (q.1 + 1, q.2 - 1), (q.1 - 1, q.2 + 1), (q.1 + 1, q.2 + 1)].filter fun q => Data d q

/-- **The change of the check at `P`** in layer `t` of `0, …, r`: its result in round `t` and in round `t - 1`, where the round
before the first one does not count, and after the last round the results of its data qubits stand for its result. -/
def change (P : Point) : List Nat :=
  (if P.2.2 < P.2.1 + r then [result d (P.2.2 - P.2.1) (cell P)] else (corners d (cell P)).map (result d (r - 1))) ++
    if P.2.1 < P.2.2 then [result d (P.2.2 - P.2.1 - 1) (cell P)] else []

/-- `Z̄`: the results of the data qubits in the first column. -/
def logical : List Nat := ((datas d).filter fun q => q.1 = 1).map (result d (r - 1))

/-- **A memory of `r ≥ 1` rounds with the noise SD6 of strength `a / b`.** -/
def _root_.LerProof.memory (d r a b : Nat) : Circuit where
  den := 15 * b
  ops := start d a ++ rounds d a 0 (r - 1)
  detectors := (places d r).map (change d r)
  observables := [logical d r]

end LerProof.Memory
