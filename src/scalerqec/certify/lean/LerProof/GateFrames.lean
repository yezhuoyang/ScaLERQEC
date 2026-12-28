import LerProof.Born
import LerProof.Stim
/-!
# The gates of Stim, written with H, S, CX and CZ

`readStim` writes each gate with H, S, CX and CZ, and leaves out Pauli gates and signs. `gate1_moves` and `gate2_moves` prove that this moves
each difference between two runs as the gate itself does, with its matrix in `ScalerCore/Gates.lean`.

They cover the 46 gates of `ScalerCore.Clifford.table`, which are all unitary gates that Stim had when the table was made: `reduced_names` lists
them. A gate with another name has no reduction (`none`).
-/
namespace LerProof.Born
open ScalerCore.Clifford (Gate Pos Frame step put table)

/-- What `readStim` makes of a gate on one qubit. Pauli gates move no difference. -/
def reduce1 (name : String) (q : Nat) : Option (List Op) :=
  if ["I", "X", "Y", "Z"].contains name then some [] else Stim.single name q

/-- What `readStim` makes of a gate on two qubits. -/
def reduce2 (name : String) (a b : Nat) : Option (List Op) := if name == "II" then some [] else Stim.double name a b

/-- Operations without noise, one after the other. -/
def spreads (ops : List Op) (s : PauliFrame) : PauliFrame := ops.foldl (fun s op => op.spread s) s

/-! ## Two places instead of all qubits -/

/-- The gate on the qubits 0 and 1 becomes one on `a` and `b`. -/
def move (a b : Nat) : Op → Op
  | .H q => .H (if q = 0 then a else b)
  | .S q => .S (if q = 0 then a else b)
  | .R q => .R (if q = 0 then a else b)
  | .CX q r => .CX (if q = 0 then a else b) (if r = 0 then a else b)
  | .CZ q r => .CZ (if q = 0 then a else b) (if r = 0 then a else b)
  | op => op

/-- A gate on the qubits 0 and 1. -/
def small : Op → Bool
  | .H q | .S q => q == 0 || q == 1
  | .CX a b | .CZ a b => (a == 0 && b == 1) || (a == 1 && b == 0)
  | _ => false

/-- H, S, CX and CZ. -/
def unitary : Op → Bool
  | .H _ | .S _ | .CX _ _ | .CZ _ _ => true
  | _ => false

theorem unitary_moves {ops : List Op} (h : ops.all small = true) (a b : Nat) : (ops.map (move a b)).all unitary = true := by
  rw [List.all_map]
  refine List.all_eq_true.2 fun op hop => ?_
  have := List.all_eq_true.1 h op hop
  cases op <;> first | rfl | cases this

/-- The difference on two qubits. -/
def bits (x₁ z₁ x₂ z₂ : Bool) : PauliFrame := ⟨fun i => if i = 0 then x₁ else x₂, fun i => if i = 0 then z₁ else z₂, fun _ => false⟩

/-- `s`, where the qubits `a` and `b` have the difference of the qubits 0 and 1 in `t`. -/
def within (s : PauliFrame) (a b : Nat) (t : PauliFrame) : PauliFrame :=
  { s with x := put (put s.x a (t.x 0)) b (t.x 1), z := put (put s.z a (t.z 0)) b (t.z 1) }

theorem within_self {s : PauliFrame} {a b : Nat} (h : a ≠ b) : within s a b (bits (s.x a) (s.z a) (s.x b) (s.z b)) = s := by
  obtain ⟨x, z, m⟩ := s
  simp only [within, bits, PauliFrame.mk.injEq, and_true]
  constructor <;> funext i <;> simp only [put] <;> by_cases ea : i = a <;> by_cases eb : i = b <;> simp_all

theorem spread_within {s t : PauliFrame} {a b : Nat} (h : a ≠ b) {op : Op} (hop : small op = true) :
    (move a b op).spread (within s a b t) = within s a b (op.spread t) := by
  have h' : b ≠ a := fun e => h e.symm
  cases op with
  | H q =>
    rcases (by simpa [small] using hop : q = 0 ∨ q = 1) with rfl | rfl <;>
      simp only [move, Op.spread, within, PauliFrame.mk.injEq, and_true] <;> constructor <;> funext i <;> simp only [put] <;>
      by_cases ea : i = a <;> by_cases eb : i = b <;> simp_all
  | S q =>
    rcases (by simpa [small] using hop : q = 0 ∨ q = 1) with rfl | rfl <;>
      simp only [move, Op.spread, within, PauliFrame.mk.injEq, and_true, true_and] <;> funext i <;> simp only [put] <;>
      by_cases ea : i = a <;> by_cases eb : i = b <;> simp_all
  | CX q r =>
    rcases (by simpa [small] using hop : q = 0 ∧ r = 1 ∨ q = 1 ∧ r = 0) with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      simp only [move, Op.spread, within, PauliFrame.mk.injEq, and_true] <;> constructor <;> funext i <;> simp only [put] <;>
      by_cases ea : i = a <;> by_cases eb : i = b <;> simp_all
  | CZ q r =>
    rcases (by simpa [small] using hop : q = 0 ∧ r = 1 ∨ q = 1 ∧ r = 0) with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      simp only [move, Op.spread, within, PauliFrame.mk.injEq, and_true, true_and] <;> funext i <;> simp only [put] <;>
      by_cases ea : i = a <;> by_cases eb : i = b <;> simp_all
  | _ => cases hop

theorem spreads_within {s t : PauliFrame} {a b : Nat} (h : a ≠ b) {ops : List Op} (hops : ops.all small = true) :
    spreads (ops.map (move a b)) (within s a b t) = within s a b (spreads ops t) := by
  induction ops generalizing t with
  | nil => rfl
  | cons op ops ih =>
    rw [List.all_cons, Bool.and_eq_true] at hops
    simp only [spreads, List.map_cons, List.foldl_cons] at ih ⊢
    rw [spread_within h hops.1, ih hops.2]

/-! ## The names -/

theorem single_moves (name : String) (a b : Nat) : Stim.single name a = (Stim.single name 0).map (·.map (move a b)) := by
  unfold Stim.single
  split <;> rfl

theorem double_moves (name : String) (a b : Nat) : Stim.double name a b = (Stim.double name 0 1).map (·.map (move a b)) := by
  unfold Stim.double
  dsimp only
  split <;> rfl

/-! ## The table -/

/-- The reduction of the gate moves every difference as the gate does. Both are compared on the qubits 0 and 1. -/
def agrees (g : Gate) : Bool :=
  match if g.qubits = 1 then reduce1 g.name 0 else reduce2 g.name 0 1 with
  | none => false
  | some ops => ops.all small && [false, true].all fun x₁ => [false, true].all fun z₁ => [false, true].all fun x₂ => [false, true].all fun z₂ =>
      let t := spreads ops (bits x₁ z₁ x₂ z₂)
      let v := if g.qubits = 1 then g.conj x₁ z₁ false false else g.conj x₁ z₁ x₂ z₂
      t.x 0 == v.testBit 0 && t.z 0 == v.testBit 1 &&
        t.x 1 == (if g.qubits = 1 then x₂ else v.testBit 2) && t.z 1 == (if g.qubits = 1 then z₂ else v.testBit 3)

/-- The finite check: 16 differences for each of the 46 gates. -/
theorem table_agrees : ∀ g ∈ table, agrees g = true := by decide +kernel

/-- The gates that are covered. -/
theorem reduced_names : table.map (·.name) =
    ["CX", "CXSWAP", "CY", "CZ", "CZSWAP", "C_NXYZ", "C_NZYX", "C_XNYZ", "C_XYNZ", "C_XYZ", "C_ZNYX", "C_ZYNX", "C_ZYX", "H", "H_NXY", "H_NXZ",
      "H_NYZ", "H_XY", "H_YZ", "I", "II", "ISWAP", "ISWAP_DAG", "S", "SQRT_X", "SQRT_XX", "SQRT_XX_DAG", "SQRT_X_DAG", "SQRT_Y", "SQRT_YY",
      "SQRT_YY_DAG", "SQRT_Y_DAG", "SQRT_ZZ", "SQRT_ZZ_DAG", "SWAP", "SWAPCX", "S_DAG", "X", "XCX", "XCY", "XCZ", "Y", "YCX", "YCY", "YCZ", "Z"] := by
  decide +kernel

theorem all_bits {p : Bool → Bool} (h : [false, true].all p = true) (b : Bool) : p b = true := by
  cases b <;> simp_all

/-- **A gate on one qubit** and its reduction move every difference in the same way. -/
theorem gate1_moves {g : Gate} (hg : g ∈ table) (one : g.qubits = 1) (q : Nat) : ∃ ops, reduce1 g.name q = some ops ∧ ops.all unitary = true ∧
    ∀ {s : PauliFrame} {f : Frame} {m : Nat → Bool} (p : Pos), Same s f m → Same (spreads ops s) (step 0 (.gate1 g q) p f) m := by
  have h := table_agrees g hg
  simp only [agrees, one, if_true] at h
  have hq : q ≠ q + 1 := by omega
  cases e : reduce1 g.name 0 with
  | none => rw [e] at h; cases h
  | some ops =>
    rw [e] at h
    simp only [Bool.and_eq_true] at h
    refine ⟨ops.map (move q (q + 1)), ?_, unitary_moves h.1 _ _, ?_⟩
    · unfold reduce1 at e ⊢
      split at e
      · next h => rw [if_pos h]; cases e; rfl
      · next h => rw [if_neg h, single_moves _ q (q + 1), e]; rfl
    · rintro ⟨x, z, m₀⟩ ⟨fx, fz, fm, fo⟩ m p ⟨hx, hz, hm⟩
      simp only at hx hz hm
      subst hx hz hm
      have moved := spreads_within (s := ⟨x, z, fun i => fm i ^^ m i⟩) (t := bits (x q) (z q) (x (q + 1)) (z (q + 1))) hq h.1
      rw [within_self (s := ⟨x, z, fun i => fm i ^^ m i⟩) hq] at moved
      have h := all_bits (all_bits (all_bits (all_bits h.2 (x q)) (z q)) (x (q + 1))) (z (q + 1))
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      obtain ⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩ := h
      rw [moved]
      constructor
      · simp only [within, step, h₁, h₃]; funext i; simp only [put]; by_cases e : i = q + 1 <;> simp [e]
      · simp only [within, step, h₂, h₄]; funext i; simp only [put]; by_cases e : i = q + 1 <;> simp [e]
      · rfl

/-- **A gate on two qubits** and its reduction move every difference in the same way. -/
theorem gate2_moves {g : Gate} (hg : g ∈ table) (two : g.qubits = 2) {a b : Nat} (hab : a ≠ b) : ∃ ops, reduce2 g.name a b = some ops ∧
    ops.all unitary = true ∧ ∀ {s : PauliFrame} {f : Frame} {m : Nat → Bool} (p : Pos), Same s f m → Same (spreads ops s) (step 0 (.gate2 g a b) p f) m := by
  have h := table_agrees g hg
  simp only [agrees, two, show ¬(2 = 1) by decide, if_false] at h
  cases e : reduce2 g.name 0 1 with
  | none => rw [e] at h; cases h
  | some ops =>
    rw [e] at h
    simp only [Bool.and_eq_true] at h
    refine ⟨ops.map (move a b), ?_, unitary_moves h.1 _ _, ?_⟩
    · unfold reduce2 at e ⊢
      split at e
      · next h => rw [if_pos h]; cases e; rfl
      · next h => rw [if_neg h, double_moves _ a b, e]; rfl
    · rintro ⟨x, z, m₀⟩ ⟨fx, fz, fm, fo⟩ m p ⟨hx, hz, hm⟩
      simp only at hx hz hm
      subst hx hz hm
      have moved := spreads_within (s := ⟨x, z, fun i => fm i ^^ m i⟩) (t := bits (x a) (z a) (x b) (z b)) hab h.1
      rw [within_self (s := ⟨x, z, fun i => fm i ^^ m i⟩) hab] at moved
      have h := all_bits (all_bits (all_bits (all_bits h.2 (x a)) (z a)) (x b)) (z b)
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      obtain ⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩ := h
      rw [moved]
      exact ⟨by simp only [within, step, h₁, h₃], by simp only [within, step, h₂, h₄], rfl⟩

end LerProof.Born
