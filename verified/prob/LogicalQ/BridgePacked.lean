import LogicalQ.BridgeQuick
import LerProof.SyndromesLaw
/-!
# The errors of a program and of a circuit, compared with little memory

`Same.meets` goes back through two lists of operations, and at each place there is one set of bits for each qubit.  Here all these sets are one large number, with a lane for each
qubit, so a step is a few operations with numbers.  The numbers in the operations are written out once, and errors in another order are looked for once.  Then a whole round of distance 9
needs less memory than one of its time steps before.

* `Same.of_packed`: the kernel's check says that both parts have the same errors, as `Same.of_meets`.
* `Same.of_round`, `Same.of_last`: the circuit in `LerProof` may be written with a shorter search for the qubits without a gate.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open LerProof (force force_eq Op)
open LerProof.Syndromes (mix lane_bits lane_phases)

/-! ## Operations with written-out numbers

A program gives its operations as expressions, and the kernel would work them out each time that it looks at them. -/

section
variable (π ρ : ℕ → ℕ)
noncomputable def writtenNums (π : ℕ → ℕ) (l : List ℕ) : (List ℕ → Bool) → Bool := List.rec (fun k => k []) (fun a _ ih k => force a fun a => force (π a) fun b => ih fun l => k (b :: l)) l
theorem writtenNums_eq (π : ℕ → ℕ) (l : List ℕ) : ∀ k, writtenNums π l k = k (l.map π) := by
  induction l with
  | nil => exact fun _ => rfl
  | cons a l ih =>
    intro k
    rw [show writtenNums π (a :: l) k = force a fun a => force (π a) fun b => writtenNums π l fun l => k (b :: l) from rfl, force_eq, force_eq, ih]; rfl
noncomputable def writtenFaults (l : List LerProof.Fault) : (List LerProof.Fault → Bool) → Bool :=
  List.rec (fun k => k []) (fun a _ ih k => force a.p fun p => writtenNums π a.x fun x => writtenNums π a.z fun z => writtenNums ρ a.m fun m => ih fun l => k (⟨p, x, z, m⟩ :: l)) l
theorem writtenFaults_eq (l : List LerProof.Fault) : ∀ k, writtenFaults π ρ l k = k (l.map fun a => ⟨a.p, a.x.map π, a.z.map π, a.m.map ρ⟩) := by
  induction l with
  | nil => exact fun _ => rfl
  | cons a l ih =>
    intro k
    rw [show writtenFaults π ρ (a :: l) k = force a.p fun p => writtenNums π a.x fun x => writtenNums π a.z fun z => writtenNums ρ a.m fun m => writtenFaults π ρ l fun l => k (⟨p, x, z, m⟩ :: l) from rfl,
      force_eq, writtenNums_eq, writtenNums_eq, writtenNums_eq, ih]; rfl
/-- One operation with other names, in written-out numbers -/
noncomputable def writtenOp (op : Op) (k : Op → Bool) : Bool :=
  Op.rec (motive := fun _ => Bool) (fun q => force q fun q => force (π q) fun q => k (.H q)) (fun q => force q fun q => force (π q) fun q => k (.S q))
    (fun a b => force a fun a => force (π a) fun a => force b fun b => force (π b) fun b => k (.CX a b)) (fun a b => force a fun a => force (π a) fun a => force b fun b => force (π b) fun b => k (.CZ a b))
    (fun q => force q fun q => force (π q) fun q => k (.R q)) (fun q i => force q fun q => force (π q) fun q => force i fun i => force (ρ i) fun i => k (.M q i))
    (fun l => writtenFaults π ρ l fun l => k (.noise l)) op
theorem writtenOp_eq (op : Op) (k : Op → Bool) : writtenOp π ρ op k = k (renamed π ρ op) := by
  cases op with
  | noise l => exact writtenFaults_eq π ρ l _
  | _ => simp only [writtenOp, force_eq, renamed]
noncomputable def written (ops : List Op) : (List Op → Bool) → Bool := List.rec (fun k => k []) (fun op _ ih k => writtenOp π ρ op fun op => ih fun l => k (op :: l)) ops
theorem written_eq (ops : List Op) : ∀ k, written π ρ ops k = k (ops.map (renamed π ρ)) := by
  induction ops with
  | nil => exact fun _ => rfl
  | cons op ops ih =>
    intro k
    rw [show written π ρ (op :: ops) k = writtenOp π ρ op fun op => written π ρ ops fun l => k (op :: l) from rfl, writtenOp_eq, ih]; rfl
end

section
variable (w : ℕ) (R : ℕ → ℕ)

/-- What the errors of one operation flip, each with its share, in written-out numbers. -/
noncomputable def errorRow (X Z : ℕ) (l : List LerProof.Fault) : (List (ℕ × ℕ) → Bool) → Bool :=
  List.rec (fun k => k []) (fun a _ ih k => ih fun c => force (LerProof.Syndromes.effect w R X Z a) fun e => force a.p fun p => k ((e, p) :: c)) l

theorem errorRow_eq (X Z : ℕ) (l : List LerProof.Fault) : ∀ k, errorRow w R X Z l k = k (l.map fun a => (LerProof.Syndromes.effect w R X Z a, a.p)) := by
  induction l with
  | nil => exact fun _ => rfl
  | cons a l ih =>
    intro k
    show errorRow w R X Z l _ = _
    rw [ih, force_eq, force_eq]; rfl

/-- All operations, from the last one to the first.  The lane `q` of `X` is what one more X on the qubit `q` flips. -/
noncomputable def packed (X₀ Z₀ : ℕ) (ops : List Op) : (ℕ → ℕ → Shares → Bool) → Bool :=
  List.rec (fun k => k X₀ Z₀ []) (fun op _ ih k => ih fun X Z S =>
    Op.rec (motive := fun _ => Bool → Bool) (fun _ b => b) (fun _ b => b) (fun _ _ b => b) (fun _ _ b => b) (fun _ b => b) (fun _ _ b => b)
      (fun l _ => errorRow w R X Z l fun c => k X Z (c :: S)) op
      (force (LerProof.Syndromes.bits w R X Z op) fun X' => force (LerProof.Syndromes.phases w X Z op) fun Z' => k X' Z' S)) ops

theorem packed_eq {w : ℕ} {R : ℕ → ℕ} (small : ∀ i, R i < 2 ^ w) (X₀ Z₀ : ℕ) (ops : List Op) : ∃ X Z S, (∀ k, packed w R X₀ Z₀ ops k = k X Z S) ∧
    Below.all R ops ⟨LerProof.lane w X₀, LerProof.lane w Z₀, []⟩ = ⟨LerProof.lane w X, LerProof.lane w Z, S⟩ := by
  induction ops with
  | nil => exact ⟨X₀, Z₀, [], fun _ => rfl, rfl⟩
  | cons op ops ih =>
    obtain ⟨X, Z, S, h, e⟩ := ih
    have x := funext (lane_bits small X Z op)
    have z := funext (lane_phases (q := w) X Z op)
    have e' : Below.all R (op :: ops) ⟨LerProof.lane w X₀, LerProof.lane w Z₀, []⟩ = Below.before R op ⟨LerProof.lane w X, LerProof.lane w Z, S⟩ := congrArg (Below.before R op) e
    rw [e']
    cases op with
    | noise l =>
      refine ⟨X, Z, _, fun k => (h _).trans (errorRow_eq w R X Z l _), ?_⟩
      unfold Below.before
      rw [← x, ← z]; rfl
    | _ =>
      refine ⟨_, _, S, fun k => (h _).trans ((force_eq _ _).trans (force_eq _ _)), ?_⟩
      rw [x, z]; rfl
end

/-! ## The same errors in another order -/

/-- Two errors that flip the same with the same share -/
noncomputable def rowEq (l : List (ℕ × ℕ)) : List (ℕ × ℕ) → Bool :=
  List.rec (fun l' => List.rec true (fun _ _ _ => false) l') (fun a _ ih l' => List.rec false (fun b t _ => Nat.beq a.1 b.1 && (Nat.beq a.2 b.2 && ih t)) l') l
theorem rowEq_eq : ∀ {l l' : List (ℕ × ℕ)}, rowEq l l' = true → l = l'
  | [], [], _ => rfl
  | [], _ :: _, h => by cases h
  | _ :: _, [], h => by cases h
  | a :: l, b :: l', h => by
    change (Nat.beq a.1 b.1 && (Nat.beq a.2 b.2 && rowEq l l')) = true at h
    simp only [Bool.and_eq_true, Nat.beq_eq] at h
    rw [rowEq_eq h.2.2, Prod.ext h.1 h.2.1]

/-- `a` is taken out of the list.  `List.isPerm` does it again for each later entry, and this one does not. -/
noncomputable def pull (a : List (ℕ × ℕ)) (l : Shares) : (Shares → Bool) → Bool := List.rec (fun _ => false) (fun b l ih k => cond (rowEq a b) (k l) (ih fun l' => k (b :: l'))) l
theorem pull_perm {a : List (ℕ × ℕ)} : ∀ {l : Shares} {k : Shares → Bool}, pull a l k = true → ∃ l', l.Perm (a :: l') ∧ k l' = true
  | [], _, h => by cases h
  | b :: l, k, h => by
    change cond (rowEq a b) (k l) (pull a l fun l' => k (b :: l')) = true at h
    cases e : rowEq a b with
    | true => rw [e] at h; exact ⟨l, by rw [rowEq_eq e], h⟩
    | false =>
      rw [e] at h
      obtain ⟨l', perm, h⟩ := pull_perm (l := l) h
      exact ⟨b :: l', (perm.cons b).trans (.swap a b l'), h⟩
noncomputable def permuted (S : Shares) : Shares → Bool := List.rec (fun l => List.rec true (fun _ _ _ => false) l) (fun a _ ih l => pull a l ih) S
theorem permuted_perm : ∀ {S S' : Shares}, permuted S S' = true → S.Perm S'
  | [], [], _ => .refl _
  | [], _ :: _, h => by cases h
  | a :: S, S', h => by
    obtain ⟨l, perm, h⟩ := pull_perm (a := a) (l := S') h
    exact ((permuted_perm h).cons a).trans perm.symm

/-- What the result `i` flips, if it is one of the first `m`. -/
def resultTo (m i : ℕ) : ℕ := bif Nat.blt i m then resultEach i else 0
/-- The lane `q` is `2 ^ (3 * q + j)`, for the first `n` qubits. -/
noncomputable def startAs (w j n : ℕ) : ℕ := Nat.rec 0 (fun q v => mix w v q (Nat.pow 2 (Nat.add (Nat.mul 3 q) j))) n

theorem lane_start {w j n : ℕ} (room : 3 * n + j ≤ w) : ∀ q < n, LerProof.lane w (startAs w j n) q = 2 ^ (3 * q + j) := by
  have all : ∀ k ≤ n, ∀ q, LerProof.lane w (startAs w j k) q = if q < k then 2 ^ (3 * q + j) else 0 := by
    intro k
    induction k with
    | zero => intro _ q; simp [startAs, LerProof.lane]
    | succ k ih =>
      intro hk q
      have lt : 2 ^ (3 * k + j) < 2 ^ w := Nat.pow_lt_pow_right (by omega) (by omega)
      show LerProof.lane w (mix w (startAs w j k) k (2 ^ (3 * k + j))) q = _
      rw [LerProof.Syndromes.lane_mix _ _ lt, ih (by omega), ih (by omega)]
      by_cases e : q = k
      · subst e; simp
      · rw [if_neg e]
        by_cases l : q < k
        · rw [if_pos l, if_pos (by omega)]
        · rw [if_neg l, if_neg (by omega)]
  intro q hq
  rw [all n le_rfl, if_pos hq]

/-- **The kernel compares two parts**, as `alike`, but with one large number for all qubits. -/
noncomputable def alikePacked (n m : ℕ) (P Q : List Op) : Bool :=
  force n fun n => force m fun m => P.all (withinOp n m) && (Q.all (withinOp n m) && force (3 * (n + m) + 3) fun w => force (startAs w 0 n) fun X => force (startAs w 1 n) fun Z =>
    packed w (resultTo m) X Z P fun A B S => packed w (resultTo m) X Z Q fun A' B' S' => Nat.beq A A' && (Nat.beq B B' && permuted S S'))

theorem alike_packed {n m : ℕ} {P Q : List Op} (h : alikePacked n m P Q = true) : alike n m P Q = true := by
  unfold alikePacked at h
  simp only [force_eq, Bool.and_eq_true] at h
  obtain ⟨p, q, h⟩ := h
  set w := 3 * (n + m) + 3 with hw
  have small (i : ℕ) : resultTo m i < 2 ^ w := by
    unfold resultTo
    cases e : Nat.blt i m with
    | false => exact Nat.pow_pos (by omega)
    | true =>
      have : i < m := Nat.blt_eq ▸ e
      exact Nat.pow_lt_pow_right (by omega) (by omega)
  have results (i : ℕ) (hi : i < m) : resultEach i = resultTo m i := by
    unfold resultTo
    rw [show Nat.blt i m = true from Nat.blt_eq.symm ▸ hi]; rfl
  obtain ⟨A, B, S, a, a'⟩ := packed_eq small (startAs w 0 n) (startAs w 1 n) P
  obtain ⟨A', B', S', b, b'⟩ := packed_eq small (startAs w 0 n) (startAs w 1 n) Q
  rw [a, b] at h
  simp only [Bool.and_eq_true, Nat.beq_eq] at h
  obtain ⟨rfl, rfl, perm⟩ := h
  have agree : Below.each.Agree n id ⟨LerProof.lane w (startAs w 0 n), LerProof.lane w (startAs w 1 n), []⟩ := fun q hq =>
    ⟨(lane_start (w := w) (j := 0) (by omega) q hq).symm, (lane_start (w := w) (j := 1) (by omega) q hq).symm⟩
  have left := Follows.renamed (n := n) (π := id) (ρ := id) (P := P) p (fun _ _ _ _ e => e) results _ _ agree
  have right := Follows.renamed (n := n) (π := id) (ρ := id) (P := Q) q (fun _ _ _ _ e => e) results _ _ agree
  rw [renamed_id] at left right
  unfold Below.new at left right
  rw [a'] at left
  rw [b'] at right
  simp only [alike, Bool.and_eq_true, List.all_eq_true, List.mem_range, Nat.beq_eq]
  refine ⟨⟨⟨List.all_eq_true.1 p, List.all_eq_true.1 q⟩, fun j hj => ⟨(left.1 j hj).1.trans (right.1 j hj).1.symm, (left.1 j hj).2.trans (right.1 j hj).2.symm⟩⟩, ?_⟩
  exact List.isPerm_iff.2 (left.2.trans ((permuted_perm perm).trans right.2.symm))

theorem withinOp_mono {n m m' : ℕ} (h : m ≤ m') {op : Op} (inside : withinOp n m op = true) : withinOp n m' op = true := by
  cases op with
  | noise l =>
    simp only [withinOp, List.all_eq_true, Bool.and_eq_true, decide_eq_true_eq] at inside ⊢
    exact fun a ha => ⟨(inside a ha).1, fun i hi => lt_of_lt_of_le ((inside a ha).2 i hi) h⟩
  | M q i =>
    simp only [withinOp, Bool.and_eq_true, decide_eq_true_eq] at inside ⊢
    exact ⟨inside.1, lt_of_lt_of_le inside.2 h⟩
  | _ => exact inside

/-- The names of the circuit come back if each of them is in the lists. -/
theorem renamed_back {qubits results : List ℕ} {op : Op} (h : withinOp qubits.length results.length (renamed (back qubits) (back results) op) = true) :
    renamed (Same.named qubits) (Same.named results) (renamed (back qubits) (back results) op) = op := by
  have one {cells : List ℕ} {q : ℕ} (h : back cells q < cells.length) : Same.named cells (back cells q) = q := by
    unfold Same.named back at *
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h, Option.getD_some]
    exact List.getElem_idxOf h
  have many {cells : List ℕ} : ∀ {l : List ℕ}, ((l.map (back cells)).all (decide <| · < cells.length)) = true → (l.map (back cells)).map (Same.named cells) = l := by
    intro l h
    rw [List.map_map]
    refine (List.map_congr_left fun q hq => one ?_).trans (List.map_id l)
    simpa using List.all_eq_true.1 h _ (List.mem_map_of_mem hq)
  cases op with
  | noise l =>
    simp only [renamed, withinOp, List.map_map, List.all_eq_true, List.mem_map, Bool.and_eq_true, forall_exists_index, and_imp, forall_apply_eq_imp_iff₂] at h ⊢
    refine congrArg Op.noise ((List.map_congr_left fun a ha => ?_).trans (List.map_id l))
    obtain ⟨⟨x, z⟩, r⟩ := h a ha
    show LerProof.Fault.mk a.p ((a.x.map (back qubits)).map _) ((a.z.map (back qubits)).map _) ((a.m.map (back results)).map _) = a
    rw [many (List.all_eq_true.2 (by simpa using x)), many (List.all_eq_true.2 (by simpa using z)), many (List.all_eq_true.2 (by simpa using r))]
  | _ =>
    simp only [renamed, withinOp, Bool.and_eq_true, decide_eq_true_eq] at h ⊢
    first
      | rw [one h]
      | rw [one h.1, one h.2]

/-- **The kernel compares a part of the program with a part of the memory of distance `d`**, as `Same.meets`. -/
noncomputable def Same.packed (qubits results : List ℕ) (m : ℕ) (P Q : List Op) : Bool :=
  decide qubits.Nodup && (Nat.ble m results.length && written id id P fun P => written (back qubits) (back results) Q fun T => alikePacked qubits.length m P T)
theorem Same.of_packed {qubits results : List ℕ} {m m' : ℕ} {P Q : List Op} (size : m' = m) (h : Same.packed qubits results m P Q = true) :
    Same qubits.length m' (Same.named qubits) (Same.named results) P Q := by
  subst size
  simp only [Same.packed, Bool.and_eq_true, decide_eq_true_eq, written_eq, renamed_id] at h
  obtain ⟨nodup, le, h⟩ := h
  have like := alike_packed h
  have within : (Q.map (renamed (back qubits) (back results))).all (withinOp qubits.length m') = true := by
    simp only [alike, Bool.and_eq_true] at like; exact like.1.1.2
  have all : (Q.map (renamed (back qubits) (back results))).map (renamed (Same.named qubits) (Same.named results)) = Q := by
    rw [List.map_map]
    exact (List.map_congr_left fun op hop => renamed_back (withinOp_mono (Nat.le_of_ble_eq_true le) (List.all_eq_true.1 within _ (List.mem_map_of_mem hop)))).trans (List.map_id Q)
  refine Same.of_meets ?_
  simp [Same.meets, Same.check, nodup, like, all]

/-! ## The circuit without a long search

`LerProof.Memory.idle` compares each qubit with each gate, which is `d⁴` comparisons.  Here each qubit is asked only about the two checks next to it. -/
namespace Surface
open LerProof.Memory
variable (d : ℕ)

/-- The check `X` that meets the data qubit at `q` in step `s` -/
def fromX (s : ℕ) (q : Cell) : Cell := match s with
  | 0 => (q.1 - 1, q.2 - 1)
  | 1 => (q.1 - 1, q.2 + 1)
  | 2 => (q.1 + 1, q.2 - 1)
  | _ => (q.1 + 1, q.2 + 1)
/-- The check `Z` that meets the data qubit at `q` in step `s` -/
def fromZ (s : ℕ) (q : Cell) : Cell := match s with
  | 0 => (q.1 - 1, q.2 - 1)
  | 1 => (q.1 + 1, q.2 - 1)
  | 2 => (q.1 - 1, q.2 + 1)
  | _ => (q.1 + 1, q.2 + 1)

/-- The qubit at `q` has no gate in step `s`. -/
def Rests (s : ℕ) (q : Cell) : Prop :=
  ¬(LerProof.Memory.Data d q ∧ (CheckX d (fromX s q) ∨ CheckZ d (fromZ s q))) ∧ (¬(CheckX d q ∧ LerProof.Memory.Data d (meetX s q)) ∧ ¬(CheckZ d q ∧ LerProof.Memory.Data d (meetZ s q)))
instance (s : ℕ) (q : Cell) : Decidable (Rests d s q) := by unfold Rests; infer_instance

variable {d}
theorem mem_board {q : Cell} : q ∈ board d ↔ q.1 < 2 * d + 1 ∧ q.2 < 2 * d + 1 := by
  obtain ⟨x, y⟩ := q
  simp [board, and_comm]
theorem mem_checksX {q : Cell} : q ∈ checksX d ↔ CheckX d q := by
  simp only [checksX, List.mem_filter, mem_board, decide_eq_true_eq, and_iff_right_iff_imp]
  intro h; unfold CheckX at h; omega
theorem mem_checksZ {q : Cell} : q ∈ checksZ d ↔ CheckZ d q := by
  simp only [checksZ, List.mem_filter, mem_board, decide_eq_true_eq, and_iff_right_iff_imp]
  intro h; unfold CheckZ at h; omega

theorem met_iff (s : ℕ) (q : Cell) : (∀ g ∈ LerProof.Memory.gates d s, q ≠ g.1 ∧ q ≠ g.2) ↔ Rests d s q := by
  obtain ⟨x, y⟩ := q
  have both : (∀ g ∈ LerProof.Memory.gates d s, (x, y) ≠ g.1 ∧ (x, y) ≠ g.2) ↔
      (∀ c, CheckX d c → LerProof.Memory.Data d (meetX s c) → (x, y) ≠ c ∧ (x, y) ≠ meetX s c) ∧ ∀ c, CheckZ d c → LerProof.Memory.Data d (meetZ s c) → (x, y) ≠ meetZ s c ∧ (x, y) ≠ c := by
    simp only [LerProof.Memory.gates, List.mem_append, List.mem_map, List.mem_filter, mem_checksX, mem_checksZ, decide_eq_true_eq]
    constructor
    · exact fun h => ⟨fun c hc hm => h _ (.inl ⟨c, ⟨hc, hm⟩, rfl⟩), fun c hc hm => h _ (.inr ⟨c, ⟨hc, hm⟩, rfl⟩)⟩
    · rintro ⟨h, h'⟩ g (⟨c, ⟨hc, hm⟩, rfl⟩ | ⟨c, ⟨hc, hm⟩, rfl⟩)
      · exact h c hc hm
      · exact h' c hc hm
  rw [both]
  constructor
  · rintro ⟨h, h'⟩
    refine ⟨?_, fun ⟨a, b⟩ => (h _ a b).1 rfl, fun ⟨a, b⟩ => (h' _ a b).2 rfl⟩
    rintro ⟨a, b | b⟩
    · have back : meetX s (fromX s (x, y)) = (x, y) := by
        unfold LerProof.Memory.Data at a; unfold meetX fromX; split <;> simp only [Prod.mk.injEq] at * <;> omega
      exact (h _ b (by rw [back]; exact a)).2 back.symm
    · have back : meetZ s (fromZ s (x, y)) = (x, y) := by
        unfold LerProof.Memory.Data at a; unfold meetZ fromZ; split <;> simp only [Prod.mk.injEq] at * <;> omega
      exact (h' _ b (by rw [back]; exact a)).1 back.symm
  · rintro ⟨h, h', h''⟩
    refine ⟨fun c hc hm => ⟨fun e => h' (e ▸ ⟨hc, hm⟩), fun e => h ⟨e ▸ hm, .inl ?_⟩⟩, fun c hc hm => ⟨fun e => h ⟨e ▸ hm, .inr ?_⟩, fun e => h'' (e ▸ ⟨hc, hm⟩)⟩⟩
    · have back : fromX s (meetX s c) = c := by
        obtain ⟨u, v⟩ := c
        unfold LerProof.Memory.Data at hm; unfold CheckX at hc; unfold meetX at hm ⊢; unfold fromX; split <;> simp only [Prod.mk.injEq] at * <;> omega
      rw [e, back]; exact hc
    · have back : fromZ s (meetZ s c) = c := by
        obtain ⟨u, v⟩ := c
        unfold LerProof.Memory.Data at hm; unfold CheckZ at hc; unfold meetZ at hm ⊢; unfold fromZ; split <;> simp only [Prod.mk.injEq] at * <;> omega
      rw [e, back]; exact hc

variable (d)
/-- Step `s` of a round, as `LerProof.Memory.step` -/
def quickStep (s : ℕ) : List LerProof.Op :=
  (LerProof.Memory.gates d s).map (fun g => .CX (num d g.1) (num d g.2)) ++ ((LerProof.Memory.gates d s).map (fun g => .depolarize2 1 (num d g.1) (num d g.2)) ++
    ((datas d ++ checksX d ++ checksZ d).filter fun q => Rests d s q).map fun q => .depolarize1 5 (num d q))
theorem step_quick (s : ℕ) : LerProof.Memory.step d 1 s = quickStep d s := by
  unfold LerProof.Memory.step quickStep idle
  rw [List.filter_congr fun q _ => decide_eq_decide.2 (met_iff s q)]
def quickGates : List LerProof.Op := quickStep d 0 ++ (quickStep d 1 ++ (quickStep d 2 ++ quickStep d 3))
def quickRound : List LerProof.Op := quickGates d ++ between d 1 0
def quickLast : List LerProof.Op := quickGates d ++ finish d 1 0
theorem gates_quick : gates d = quickGates d := by simp only [gates, quickGates, step_quick]
end Surface

theorem Same.of_round {d n m : ℕ} {π μ : ℕ → ℕ} {P : List LerProof.Op} (h : Same n m π μ P (Surface.quickRound d)) : Same n m π μ P (Surface.round d) := by
  rw [Surface.round, Surface.gates_quick]; exact h
theorem Same.of_last {d n m : ℕ} {π μ : ℕ → ℕ} {P : List LerProof.Op} (h : Same n m π μ P (Surface.quickLast d)) : Same n m π μ P (Surface.last d) := by
  rw [Surface.last, Surface.gates_quick]; exact h
end LogicalQ.Noise
