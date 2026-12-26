import ScalerCore.Frame

/-!
# The backward pass (theorem T1)

One walk through the circuit, from its end to its start, finds what every possible fault does: at
each point it knows the outputs that an X or a Z error on each qubit would flip from there on, and the
outputs that each result flips. The C++ fault compiler works like this. Here the walk is an executable
function on bit masks, and the theorems at the end say that it agrees with the frame simulation of
`ScalerCore/Frame.lean` for every fault at every place of every circuit.
-/

namespace ScalerCore.Clifford

/-- Sets of output bits, numbered 0, 1, 2, …; a set is the bit mask of its elements. All sets behind the
end of the array are empty. -/
structure Sets where
  data : Array Nat := #[]
  deriving Repr

namespace Sets

def get (t : Sets) (i : Nat) : Nat := t.data.getD i 0

def set (t : Sets) (i v : Nat) : Sets :=
  if i < t.data.size then ⟨t.data.setIfInBounds i v⟩
  else ⟨(t.data ++ Array.replicate (i - t.data.size) 0).push v⟩

theorem get_set (t : Sets) (i v j : Nat) : (t.set i v).get j = if j = i then v else t.get j := by
  simp only [set, get]
  split
  · simp only [Array.getD_eq_getD_getElem?, Array.getElem?_setIfInBounds]
    split
    · simp_all
    · simp_all [Ne.symm]
  · simp only [Array.getD_eq_getD_getElem?, Array.getElem?_push, Array.getElem?_append, Array.size_append,
      Array.size_replicate, Array.getElem?_replicate]
    grind

@[simp] theorem get_empty (i : Nat) : ({} : Sets).get i = 0 := by simp [get]

end Sets

/-- What every single fault does from some point of a circuit on. -/
structure Sens where
  /-- `x.get q`: the outputs that an X error on qubit `q` flips. -/
  x : Sets := {}
  /-- `z.get q`: the outputs that a Z error on qubit `q` flips. -/
  z : Sets := {}
  /-- `recs.get m`: the outputs that depend on result `m`. -/
  recs : Sets := {}

/-- `v ^^^ w` if `b`, else `w`. -/
def xorIf (b : Bool) (v w : Nat) : Nat := if b then v ^^^ w else w

/-- The outputs that the Pauli error `P` flips. -/
def Sens.of (s : Sens) (P : Product) : Nat :=
  P.foldr (fun a v => xorIf a.x (s.x.get a.qubit) (xorIf a.z (s.z.get a.qubit) v)) 0

/-- The same for the errors on one or two qubits with the bits `m`, as in the gate table. -/
def Sens.of₁ (s : Sens) (q m : Nat) : Nat :=
  xorIf (m.testBit 0) (s.x.get q) (xorIf (m.testBit 1) (s.z.get q) 0)
def Sens.of₂ (s : Sens) (a b m : Nat) : Nat :=
  xorIf (m.testBit 0) (s.x.get a) (xorIf (m.testBit 1) (s.z.get a)
    (xorIf (m.testBit 2) (s.x.get b) (xorIf (m.testBit 3) (s.z.get b) 0)))

/-- From now on, every error that anticommutes with `P` also flips `v`. -/
def Sens.anti (s : Sens) (P : Product) (v : Nat) : Sens :=
  P.foldr (fun a s =>
    { s with
      x := if a.z then s.x.set a.qubit (v ^^^ s.x.get a.qubit) else s.x
      z := if a.x then s.z.set a.qubit (v ^^^ s.z.get a.qubit) else s.z }) s

/-- From now on, results `rec[-k]` with `k ∈ ks` also flip `v`. -/
def Sens.look (s : Sens) (n : Nat) (ks : List Nat) (v : Nat) : Sens :=
  { s with recs := ks.foldr (fun k t => t.set (n - k) (v ^^^ t.get (n - k))) s.recs }

/-- Move `s` from just after to just before an operation at position `p`. -/
def back (D : Nat) : Op → Pos → Sens → Sens
  | .gate1 g q, _, s =>
    { s with x := s.x.set q (s.of₁ q (g.image.getD 0 0)), z := s.z.set q (s.of₁ q (g.image.getD 1 0)) }
  | .gate2 g a b, _, s =>
    { s with
      x := (s.x.set a (s.of₂ a b (g.image.getD 0 0))).set b (s.of₂ a b (g.image.getD 2 0))
      z := (s.z.set a (s.of₂ a b (g.image.getD 1 0))).set b (s.of₂ a b (g.image.getD 3 0)) }
  | .spp _ P, _, s => s.anti P (s.of P)
  | .measure _ P, p, s => s.anti P (s.recs.get p.recs)
  | .reset a, _, s => { s with x := s.x.set a.qubit 0, z := s.z.set a.qubit 0 }
  | .pad _, _, s => s
  | .feedback k P, p, s => s.look p.recs [k] (s.of P)
  | .detector ks, p, s => s.look p.recs ks (1 <<< p.dets)
  | .observable j ks P, p, s => (s.look p.recs ks (1 <<< (D + j))).anti P (1 <<< (D + j))
  | .error _, _, s | .flip, _, s => s

/-- The backward pass over the circuit `c`, which starts at position `p`. -/
def sens (D : Nat) : List Op → Pos → Sens
  | [], _ => {}
  | op :: c, p => back D op p (sens D c (op.next p))

/-! ### One operation, on the frames of single faults -/

open Frame

theorem put_false (i : Nat) : put (fun _ => false) i false = fun _ => false := by
  funext j; simp [put]

theorem Gate.conj_false (g : Gate) : g.conj false false false false = 0 := by simp [Gate.conj]

/-- The Pauli error on qubits `a` and `b` with the bits `m`, as in the gate table. -/
def ofNibble (a b m : Nat) : Frame :=
  keep (m.testBit 0) (ofX a) ^^^ (keep (m.testBit 1) (ofZ a) ^^^
    (keep (m.testBit 2) (ofX b) ^^^ keep (m.testBit 3) (ofZ b)))

/-- A frame without Pauli errors passes through most operations. -/
theorem step_noPauli (D : Nat) {op : Op} (h : op.isFault = false) (p : Pos) (f : Frame)
    (hx : f.x = fun _ => false) (hz : f.z = fun _ => false) :
    step D op p f = f ^^^ match op with
      | .feedback k P => keep (f.recs (p.recs - k)) (ofProduct P)
      | .detector ks => keep (lookback p.recs ks f.recs) (ofOut p.dets)
      | .observable j ks _ => keep (lookback p.recs ks f.recs) (ofOut (D + j))
      | _ => 0 := by
  obtain ⟨x, z, recs, out⟩ := f
  subst hx hz
  have anti (P : Product) : P.anti ⟨fun _ => false, fun _ => false, recs, out⟩ = false := P.anti_zero
  cases op <;> simp [step, Op.isFault, Gate.conj_false, put_false, anti] at h ⊢

theorem step_gate1 (D : Nat) (g : Gate) (q r : Nat) (p : Pos) :
    step D (.gate1 g q) p (ofX r) =
      (if r = q then keep ((g.image.getD 0 0).testBit 0) (ofX q) ^^^ keep ((g.image.getD 0 0).testBit 1) (ofZ q) else ofX r) ∧
    step D (.gate1 g q) p (ofZ r) =
      (if r = q then keep ((g.image.getD 1 0).testBit 0) (ofX q) ^^^ keep ((g.image.getD 1 0).testBit 1) (ofZ q) else ofZ r) := by
  constructor <;> split <;> apply Frame.ext <;> funext j <;> by_cases hj : j = q <;>
    simp_all [step, put, Gate.conj, -Nat.testBit_zero] <;> grind

theorem step_gate2 (D : Nat) (g : Gate) {a b : Nat} (hab : a ≠ b) (r : Nat) (p : Pos) :
    step D (.gate2 g a b) p (ofX r) =
      (if r = b then ofNibble a b (g.image.getD 2 0) else if r = a then ofNibble a b (g.image.getD 0 0) else ofX r) ∧
    step D (.gate2 g a b) p (ofZ r) =
      (if r = b then ofNibble a b (g.image.getD 3 0) else if r = a then ofNibble a b (g.image.getD 1 0) else ofZ r) := by
  constructor <;> split <;> (try split) <;> apply Frame.ext <;> funext j <;> by_cases hb : j = b <;> by_cases ha : j = a <;>
    simp_all [step, put, Gate.conj, ofNibble, Ne.symm hab, -Nat.testBit_zero] <;> grind

theorem step_reset (D : Nat) (a : Factor) (q : Nat) (p : Pos) :
    step D (.reset a) p (ofX q) = (if q = a.qubit then 0 else ofX q) ∧
    step D (.reset a) p (ofZ q) = (if q = a.qubit then 0 else ofZ q) := by
  constructor <;> split <;> apply Frame.ext <;> funext j <;> simp [step, put] <;> grind

theorem lookback_ofX (n q : Nat) (ks : List Nat) :
    lookback n ks (ofX q).recs = false ∧ lookback n ks (ofZ q).recs = false := ⟨lookback_zero n ks, lookback_zero n ks⟩

/-! ### The backward steps, bit by bit -/

theorem testBit_xorIf (b : Bool) (v w i : Nat) :
    (xorIf b v w).testBit i = ((b && v.testBit i) ^^ w.testBit i) := by
  cases b <;> simp [xorIf]

theorem testBit_bit (j i : Nat) : (1 <<< j).testBit i = decide (i = j) := by
  rw [Nat.one_shiftLeft, Nat.testBit_two_pow]; simp [eq_comm]

theorem Sens.testBit_anti (s : Sens) (P : Product) (v q i : Nat) :
    ((s.anti P v).x.get q).testBit i = ((s.x.get q).testBit i ^^ (P.anti (ofX q) && v.testBit i)) ∧
    ((s.anti P v).z.get q).testBit i = ((s.z.get q).testBit i ^^ (P.anti (ofZ q) && v.testBit i)) ∧
    (s.anti P v).recs = s.recs := by
  induction P with
  | nil => simp [Sens.anti, Product.anti]
  | cons a P ih =>
    simp only [Sens.anti, Product.anti, List.foldr_cons] at ih ⊢
    refine ⟨?_, ?_, ih.2.2⟩
    · rw [Bool.and_xor_distrib_right, ← Bool.xor_assoc, Bool.xor_right_comm, ← ih.1]
      cases hz : a.z <;> by_cases hq : a.qubit = q <;> simp [Sets.get_set, hq, @eq_comm _ q a.qubit, Bool.xor_comm]
    · rw [Bool.and_xor_distrib_right, ← Bool.xor_assoc, Bool.xor_right_comm, ← ih.2.1]
      cases hx : a.x <;> by_cases hq : a.qubit = q <;> simp [Sets.get_set, hq, @eq_comm _ q a.qubit, Bool.xor_comm]

theorem Sens.testBit_look (s : Sens) (n : Nat) (ks : List Nat) (v m i : Nat) :
    ((s.look n ks v).recs.get m).testBit i =
      ((s.recs.get m).testBit i ^^ (lookback n ks (ofRec m).recs && v.testBit i)) := by
  induction ks with
  | nil => simp [Sens.look, lookback]
  | cons k ks ih =>
    simp only [Sens.look, lookback, List.foldr_cons] at ih ⊢
    rw [Bool.and_xor_distrib_right, ← Bool.xor_assoc, Bool.xor_right_comm, ← ih, Sets.get_set]
    by_cases hm : m = n - k <;> simp [hm] <;> grind

/-! ### Theorem T1 -/

/-- Output bit `i` at the end of the ideal circuit `c`, if it starts with the frame `f`. -/
abbrev eff (D : Nat) (c : List Op) (p : Pos) (i : Nat) (f : Frame) : Bool := (run D c p f).out i

section
variable {D : Nat} {c : List Op} (h : IsIdeal c) (p : Pos) (i : Nat)
include h

theorem eff_xor (f g : Frame) : eff D c p i (f ^^^ g) = (eff D c p i f ^^ eff D c p i g) := by
  simp [eff, run_xor D h]

theorem eff_keep (b : Bool) (f : Frame) : eff D c p i (keep b f) = (b && eff D c p i f) := by
  cases b <;> simp [eff, run_zero D h]

/-- Outputs that are flipped already stay flipped. -/
theorem eff_ofOut (j : Nat) : eff D c p i (ofOut j) = decide (i = j) := by
  induction c generalizing p with
  | nil => simp [eff, run]
  | cons op c ih =>
    simp only [IsIdeal, List.mem_cons, forall_eq_or_imp] at h
    have : step D op p (ofOut j) = ofOut j := by
      rw [step_noPauli D h.1 p _ rfl rfl]
      cases op <;> simp [show (ofOut j).recs = fun _ => false from rfl]
    simp only [eff, run, this] at ih ⊢
    exact ih h.2 _

end

/-- `s` is right for the circuit `c` that starts at position `p`. -/
structure Sens.Right (s : Sens) (D : Nat) (c : List Op) (p : Pos) : Prop where
  x : ∀ q i, (s.x.get q).testBit i = eff D c p i (ofX q)
  z : ∀ q i, (s.z.get q).testBit i = eff D c p i (ofZ q)
  recs : ∀ m i, (s.recs.get m).testBit i = eff D c p i (ofRec m)

/-- The effect of a Pauli error on several qubits is the XOR of the effects of its factors. -/
theorem Sens.Right.of {s : Sens} {D : Nat} {c : List Op} {p : Pos} (r : s.Right D c p) (h : IsIdeal c) (P : Product)
    (i : Nat) : (s.of P).testBit i = eff D c p i (ofProduct P) := by
  induction P with
  | nil => simp [Sens.of, ofProduct, eff, run_zero D h]
  | cons a P ih =>
    simp only [Sens.of, ofProduct, List.foldr_cons] at ih ⊢
    rw [testBit_xorIf, testBit_xorIf, ih, r.x, r.z, eff_xor h, ofFactor, eff_xor h, eff_keep h, eff_keep h, Bool.xor_assoc]

theorem Sens.Right.of₂ {s : Sens} {D : Nat} {c : List Op} {p : Pos} (r : s.Right D c p) (h : IsIdeal c)
    (a b m i : Nat) : (s.of₂ a b m).testBit i = eff D c p i (ofNibble a b m) := by
  simp only [Sens.of₂, ofNibble, testBit_xorIf, r.x, r.z, eff_xor h, eff_keep h, Nat.zero_testBit, Bool.xor_false]

theorem Sens.Right.of₁ {s : Sens} {D : Nat} {c : List Op} {p : Pos} (r : s.Right D c p) (h : IsIdeal c)
    (q m i : Nat) : (s.of₁ q m).testBit i =
      eff D c p i (keep (m.testBit 0) (ofX q) ^^^ keep (m.testBit 1) (ofZ q)) := by
  simp only [Sens.of₁, testBit_xorIf, r.x, r.z, eff_xor h, eff_keep h, Nat.zero_testBit, Bool.xor_false]

/-- One backward step keeps the invariant. -/
theorem back_right {D : Nat} {op : Op} {c : List Op} (hop : op.isFault = false) (h : IsIdeal c) (hw : ∀ g a b, op = .gate2 g a b → a ≠ b)
    {p : Pos} {s : Sens} (r : s.Right D c (op.next p)) : (back D op p s).Right D (op :: c) p := by
  have run_cons (f : Frame) (i : Nat) : eff D (op :: c) p i f = eff D c (op.next p) i (step D op p f) := rfl
  cases op with
  | gate1 g q =>
    refine ⟨fun r' i => ?_, fun r' i => ?_, fun m i => ?_⟩
    · rw [run_cons, (step_gate1 D g q r' p).1, back, Sets.get_set]
      split <;> simp only [r.of₁ h, r.x]
    · rw [run_cons, (step_gate1 D g q r' p).2, back, Sets.get_set]
      split <;> simp only [r.of₁ h, r.z]
    · rw [run_cons, step_noPauli D rfl p _ rfl rfl, xor_zero]; exact r.recs m i
  | gate2 g a b =>
    have hab := hw g a b rfl
    refine ⟨fun r' i => ?_, fun r' i => ?_, fun m i => ?_⟩
    · rw [run_cons, (step_gate2 D g hab r' p).1, back, Sets.get_set, Sets.get_set]
      split <;> (try split) <;> simp only [r.of₂ h, r.x]
    · rw [run_cons, (step_gate2 D g hab r' p).2, back, Sets.get_set, Sets.get_set]
      split <;> (try split) <;> simp only [r.of₂ h, r.z]
    · rw [run_cons, step_noPauli D rfl p _ rfl rfl, xor_zero]; exact r.recs m i
  | spp d P =>
    refine ⟨fun q i => ?_, fun q i => ?_, fun m i => ?_⟩
    · rw [run_cons, back, (s.testBit_anti P _ q i).1, r.of h, r.x, step, eff_xor h, eff_keep h]
    · rw [run_cons, back, (s.testBit_anti P _ q i).2.1, r.of h, r.z, step, eff_xor h, eff_keep h]
    · rw [run_cons, step_noPauli D rfl p _ rfl rfl, xor_zero, back, (s.testBit_anti P _ m i).2.2]; exact r.recs m i
  | measure neg P =>
    refine ⟨fun q i => ?_, fun q i => ?_, fun m i => ?_⟩
    · rw [run_cons, back, (s.testBit_anti P _ q i).1, r.recs, r.x, step, eff_xor h, eff_keep h]
    · rw [run_cons, back, (s.testBit_anti P _ q i).2.1, r.recs, r.z, step, eff_xor h, eff_keep h]
    · rw [run_cons, step_noPauli D rfl p _ rfl rfl, xor_zero, back, (s.testBit_anti P _ m i).2.2]; exact r.recs m i
  | reset a =>
    refine ⟨fun q i => ?_, fun q i => ?_, fun m i => ?_⟩
    · rw [run_cons, (step_reset D a q p).1, back, Sets.get_set]
      split
      · simp [eff, run_zero D h]
      · exact r.x q i
    · rw [run_cons, (step_reset D a q p).2, back, Sets.get_set]
      split
      · simp [eff, run_zero D h]
      · exact r.z q i
    · rw [run_cons, step_noPauli D rfl p _ rfl rfl, xor_zero]; exact r.recs m i
  | pad v => exact ⟨r.x, r.z, r.recs⟩
  | feedback k P =>
    refine ⟨fun q i => ?_, fun q i => ?_, fun m i => ?_⟩
    · rw [run_cons, step, show (ofX q).recs (p.recs - k) = false from rfl, keep_false, xor_zero]; exact r.x q i
    · rw [run_cons, step, show (ofZ q).recs (p.recs - k) = false from rfl, keep_false, xor_zero]; exact r.z q i
    · rw [run_cons, step_noPauli D rfl p _ rfl rfl, back, s.testBit_look, r.recs, r.of h, eff_xor h, eff_keep h]
      simp [lookback]
  | detector ks =>
    refine ⟨fun q i => ?_, fun q i => ?_, fun m i => ?_⟩
    · rw [run_cons, step, (lookback_ofX p.recs q ks).1, keep_false, xor_zero]; exact r.x q i
    · rw [run_cons, step, (lookback_ofX p.recs q ks).2, keep_false, xor_zero]; exact r.z q i
    · rw [run_cons, step_noPauli D rfl p _ rfl rfl, back, s.testBit_look, r.recs, testBit_bit, eff_xor h, eff_keep h,
        eff_ofOut h]
  | observable j ks P =>
    refine ⟨fun q i => ?_, fun q i => ?_, fun m i => ?_⟩
    · rw [run_cons, step, (lookback_ofX p.recs q ks).1, Bool.false_xor, back, (Sens.testBit_anti _ P _ q i).1, testBit_bit,
        eff_xor h, eff_keep h, eff_ofOut h]
      exact congrArg (· ^^ _) (r.x q i)
    · rw [run_cons, step, (lookback_ofX p.recs q ks).2, Bool.false_xor, back, (Sens.testBit_anti _ P _ q i).2.1, testBit_bit,
        eff_xor h, eff_keep h, eff_ofOut h]
      exact congrArg (· ^^ _) (r.z q i)
    · rw [run_cons, step_noPauli D rfl p _ rfl rfl, back, (Sens.testBit_anti _ P _ m i).2.2, s.testBit_look, r.recs,
        testBit_bit, eff_xor h, eff_keep h, eff_ofOut h]
  | error P => simp [Op.isFault] at hop
  | flip => simp [Op.isFault] at hop

/-- The two-qubit gates of the circuit act on two different qubits. -/
def Paired (c : List Op) : Prop := ∀ g a b, .gate2 g a b ∈ c → a ≠ b

/-- The backward pass is right at every point of an ideal circuit. -/
theorem sens_right {D : Nat} {c : List Op} (h : IsIdeal c) (hw : Paired c) (p : Pos) : (sens D c p).Right D c p := by
  induction c generalizing p with
  | nil => constructor <;> intros <;> simp [sens, eff, run]
  | cons op c ih =>
    simp only [IsIdeal, Paired, List.mem_cons, forall_eq_or_imp] at h hw
    exact back_right h.1 h.2 (fun g a b e => hw g a b (.inl e.symm)) (ih h.2 (fun g a b m => hw g a b (.inr m)) _)

/-- **Theorem T1, errors.** Take any circuit, cut it anywhere into `c₁` and `c₂`, and let any Pauli error `P` happen
there. The outputs that it flips in the frame simulation are exactly the set that the backward pass over `c₂` assigns to
`P`: the XOR of the sets that it holds for the X and Z parts of `P` on every qubit. -/
theorem flips_error {D : Nat} {c₁ c₂ : List Op} (h₁ : IsIdeal c₁) (h₂ : IsIdeal c₂) (hw : Paired c₂) (P : Product) (i : Nat) :
    flips D (c₁ ++ .error P :: c₂) i = ((sens D c₂ (after c₁)).of P).testBit i := by
  rw [(sens_right h₂ hw _).of h₂, flips, run_append, run_zero D h₁, run, step, zero_xor]; rfl

/-- **Theorem T1, results.** If the result recorded last before the cut is wrong, the outputs that flip are exactly the
set that the backward pass holds for this result. -/
theorem flips_flip {D : Nat} {c₁ c₂ : List Op} (h₁ : IsIdeal c₁) (h₂ : IsIdeal c₂) (hw : Paired c₂) (i : Nat) :
    flips D (c₁ ++ .flip :: c₂) i = ((sens D c₂ (after c₁)).recs.get ((after c₁).recs - 1)).testBit i := by
  rw [(sens_right h₂ hw _).recs, flips, run_append, run_zero D h₁, run, step, zero_xor]; rfl

end ScalerCore.Clifford
