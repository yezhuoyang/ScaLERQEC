import ScalerCore.Circuit

/-!
# Pauli frames: what faults do to the outputs of a circuit

The forward semantics. Compare the run of a circuit with faults with a run without them. At every
point the two quantum states differ by a Pauli operator, and some of the results recorded so far
differ. `Frame` holds these differences, and `run` moves them through the circuit, gate by gate,
as Stim's frame simulator does. (Stim also mixes in random stabilizers; for us they are the *gauge
sets* of `ScalerCore/Certificate.lean`. And a reset drops the whole error on its qubit here, while Stim
may keep the part that commutes with the basis of the reset. That part stabilizes the new state, so it
flips only what is random anyway.) That frames describe quantum mechanics is proved in
`ScalerCore/FrameQuantum.lean`.

The main fact of this file is linearity: the effect of several faults is the XOR of their separate
effects (`flips_alone`), and the same holds for the factors of a Pauli error on several qubits
(`flips_product`). So a table that has a column for X and Z on every single qubit says everything.
-/

namespace ScalerCore.Clifford

/-- `b` at place `i`, `false` everywhere else. -/
def only (i : Nat) (b : Bool) : Nat → Bool := fun j => decide (j = i) && b

/-- The difference that faults have made so far. -/
@[ext] structure Frame where
  /-- The Pauli error on qubit `q` has an X part. -/
  x : Nat → Bool
  /-- The Pauli error on qubit `q` has a Z part. -/
  z : Nat → Bool
  /-- Result `m` is flipped (counted from the start of the circuit). -/
  recs : Nat → Bool
  /-- Output bit `i` is flipped: detector `i`, or observable `i - D` if there are `D` detectors. -/
  out : Nat → Bool

namespace Frame

/-- No difference. -/
instance : Zero Frame := ⟨⟨fun _ => false, fun _ => false, fun _ => false, fun _ => false⟩⟩

/-- Both differences together. -/
instance : XorOp Frame :=
  ⟨fun f g => ⟨fun q => f.x q ^^ g.x q, fun q => f.z q ^^ g.z q, fun m => f.recs m ^^ g.recs m, fun i => f.out i ^^ g.out i⟩⟩

/-- `f` if `b`, else no difference. -/
def keep (b : Bool) (f : Frame) : Frame := if b then f else 0

def ofX (q : Nat) : Frame := { (0 : Frame) with x := only q true }
def ofZ (q : Nat) : Frame := { (0 : Frame) with z := only q true }
def ofRec (m : Nat) : Frame := { (0 : Frame) with recs := only m true }
def ofOut (i : Nat) : Frame := { (0 : Frame) with out := only i true }

def ofFactor (a : Factor) : Frame := keep a.x (ofX a.qubit) ^^^ keep a.z (ofZ a.qubit)

/-- The Pauli error `P`. -/
def ofProduct (P : Product) : Frame := P.foldr (fun a f => ofFactor a ^^^ f) 0

end Frame

/-- Whether the error in the frame `f` anticommutes with `P`. -/
def Product.anti (P : Product) (f : Frame) : Bool :=
  P.foldr (fun a b => ((a.x && f.z a.qubit) ^^ (a.z && f.x a.qubit)) ^^ b) false

/-- The parity of the bits `s (n - k)`, `k ∈ ks`: a detector looks back from result number `n`. -/
def lookback (n : Nat) (ks : List Nat) (s : Nat → Bool) : Bool := ks.foldr (fun k b => s (n - k) ^^ b) false

/-- `U P U†` for the Pauli operator `P` with the given bits: the XOR of the images of its generators,
as a set of generators (bit 0 is `X₁`, bit 1 is `Z₁`, bit 2 is `X₂`, bit 3 is `Z₂`). -/
def Gate.conj (g : Gate) (x₁ z₁ x₂ z₂ : Bool) : Nat :=
  (if x₁ then g.image.getD 0 0 else 0) ^^^ (if z₁ then g.image.getD 1 0 else 0) ^^^
  (if x₂ then g.image.getD 2 0 else 0) ^^^ (if z₂ then g.image.getD 3 0 else 0)

/-- Replace the value at `i`. -/
def put {α : Type} (s : Nat → α) (i : Nat) (v : α) : Nat → α := fun j => if j = i then v else s j

open Frame in
/-- The frame after an operation. `D` is the number of detectors of the whole circuit: observable `j`
is output bit `D + j`. -/
def step (D : Nat) : Op → Pos → Frame → Frame
  | .gate1 g q, _, f =>
    let v := g.conj (f.x q) (f.z q) false false
    { f with x := put f.x q (v.testBit 0), z := put f.z q (v.testBit 1) }
  | .gate2 g a b, _, f =>
    let v := g.conj (f.x a) (f.z a) (f.x b) (f.z b)
    { f with x := put (put f.x a (v.testBit 0)) b (v.testBit 2)
             z := put (put f.z a (v.testBit 1)) b (v.testBit 3) }
  -- `exp(-iπ/4 P) E = E exp(±iπ/4 P)`, and `exp(iπ/4 P) = iP exp(-iπ/4 P)`
  | .spp _ P, _, f => f ^^^ keep (P.anti f) (ofProduct P)
  | .measure _ P, p, f => f ^^^ keep (P.anti f) (ofRec p.recs)
  | .reset a, _, f => { f with x := put f.x a.qubit false, z := put f.z a.qubit false }
  | .pad _, _, f => f
  | .feedback k P, p, f => f ^^^ keep (f.recs (p.recs - k)) (ofProduct P)
  | .detector ks, p, f => f ^^^ keep (lookback p.recs ks f.recs) (ofOut p.dets)
  | .observable j ks P, p, f => f ^^^ keep (lookback p.recs ks f.recs ^^ P.anti f) (ofOut (D + j))
  | .error P, _, f => f ^^^ ofProduct P
  | .flip, p, f => f ^^^ ofRec (p.recs - 1)

/-- The frame after a circuit that starts at position `p` with frame `f`. -/
def run (D : Nat) : List Op → Pos → Frame → Frame
  | [], _, f => f
  | op :: c, p, f => run D c (op.next p) (step D op p f)

/-- The outputs that the faults in the circuit `c` flip. -/
def flips (D : Nat) (c : List Op) : Nat → Bool := (run D c {} 0).out

/-! ### Linearity -/

instance : Std.Commutative (α := Bool) (· ^^ ·) := ⟨Bool.xor_comm⟩

namespace Frame

theorem xor_def (f g : Frame) : f ^^^ g =
    ⟨fun q => f.x q ^^ g.x q, fun q => f.z q ^^ g.z q, fun m => f.recs m ^^ g.recs m, fun i => f.out i ^^ g.out i⟩ := rfl

theorem zero_def : (0 : Frame) = ⟨fun _ => false, fun _ => false, fun _ => false, fun _ => false⟩ := rfl

theorem xor_comm (f g : Frame) : f ^^^ g = g ^^^ f := by simp [xor_def, Bool.xor_comm]
theorem xor_assoc (f g h : Frame) : f ^^^ g ^^^ h = f ^^^ (g ^^^ h) := by simp [xor_def]
@[simp] theorem xor_zero (f : Frame) : f ^^^ 0 = f := by simp [xor_def, zero_def]
@[simp] theorem zero_xor (f : Frame) : 0 ^^^ f = f := by simp [xor_def, zero_def]
@[simp] theorem xor_self (f : Frame) : f ^^^ f = 0 := by simp [xor_def, zero_def]

instance : Std.Associative (α := Frame) (· ^^^ ·) := ⟨xor_assoc⟩
instance : Std.Commutative (α := Frame) (· ^^^ ·) := ⟨xor_comm⟩

@[simp] theorem keep_true (f : Frame) : keep true f = f := rfl
@[simp] theorem keep_false (f : Frame) : keep false f = 0 := rfl

theorem keep_xor (b c : Bool) (f : Frame) : keep (b ^^ c) f = keep b f ^^^ keep c f := by
  cases b <;> cases c <;> simp

section
variable (f g : Frame) (b : Bool) (i j : Nat)

@[simp] theorem zero_apply : (0 : Frame).x i = false ∧ (0 : Frame).z i = false ∧
    (0 : Frame).recs i = false ∧ (0 : Frame).out i = false := ⟨rfl, rfl, rfl, rfl⟩

@[simp] theorem xor_apply : (f ^^^ g).x i = (f.x i ^^ g.x i) ∧ (f ^^^ g).z i = (f.z i ^^ g.z i) ∧
    (f ^^^ g).recs i = (f.recs i ^^ g.recs i) ∧ (f ^^^ g).out i = (f.out i ^^ g.out i) := ⟨rfl, rfl, rfl, rfl⟩

@[simp] theorem keep_apply : (keep b f).x i = (b && f.x i) ∧ (keep b f).z i = (b && f.z i) ∧
    (keep b f).recs i = (b && f.recs i) ∧ (keep b f).out i = (b && f.out i) := by cases b <;> simp

@[simp] theorem ofX_apply : (ofX j).x i = decide (i = j) ∧ (ofX j).z i = false ∧
    (ofX j).recs i = false ∧ (ofX j).out i = false := by simp [ofX, only]

@[simp] theorem ofZ_apply : (ofZ j).x i = false ∧ (ofZ j).z i = decide (i = j) ∧
    (ofZ j).recs i = false ∧ (ofZ j).out i = false := by simp [ofZ, only]

@[simp] theorem ofRec_apply : (ofRec j).x i = false ∧ (ofRec j).z i = false ∧
    (ofRec j).recs i = decide (i = j) ∧ (ofRec j).out i = false := by simp [ofRec, only]

@[simp] theorem ofOut_apply : (ofOut j).x i = false ∧ (ofOut j).z i = false ∧
    (ofOut j).recs i = false ∧ (ofOut j).out i = decide (i = j) := by simp [ofOut, only]

end

end Frame

open Frame

theorem Product.anti_xor (P : Product) (f g : Frame) : P.anti (f ^^^ g) = (P.anti f ^^ P.anti g) := by
  induction P with
  | nil => rfl
  | cons a P ih =>
    simp only [Product.anti, List.foldr_cons] at ih ⊢
    rw [ih]
    simp only [xor_def, Bool.and_xor_distrib_left]
    ac_rfl

@[simp] theorem Product.anti_zero (P : Product) : P.anti 0 = false := by
  induction P with
  | nil => rfl
  | cons a P ih => simp only [Product.anti, List.foldr_cons] at ih ⊢; rw [ih]; simp [zero_def]

theorem lookback_xor (n : Nat) (ks : List Nat) (s t : Nat → Bool) :
    lookback n ks (fun m => s m ^^ t m) = (lookback n ks s ^^ lookback n ks t) := by
  induction ks with
  | nil => rfl
  | cons k ks ih => simp only [lookback, List.foldr_cons] at ih ⊢; rw [ih]; ac_rfl

@[simp] theorem lookback_zero (n : Nat) (ks : List Nat) : lookback n ks (fun _ => false) = false := by
  induction ks with
  | nil => rfl
  | cons k ks ih => simp only [lookback, List.foldr_cons] at ih ⊢; rw [ih]; rfl

theorem Gate.conj_xor (g : Gate) (a b c d a' b' c' d' : Bool) :
    g.conj (a ^^ a') (b ^^ b') (c ^^ c') (d ^^ d') = g.conj a b c d ^^^ g.conj a' b' c' d' := by
  have key (u v : Bool) (n : Nat) :
      (if (u ^^ v) = true then n else 0) = (if u = true then n else 0) ^^^ (if v = true then n else 0) := by
    cases u <;> cases v <;> simp
  simp only [Gate.conj, key]
  ac_rfl

theorem Gate.conj_xor₁ (g : Gate) (a b a' b' : Bool) :
    g.conj (a ^^ a') (b ^^ b') false false = g.conj a b false false ^^^ g.conj a' b' false false :=
  g.conj_xor a b false false a' b' false false

theorem put_xor (s t : Nat → Bool) (i : Nat) (u v : Bool) :
    put (fun q => s q ^^ t q) i (u ^^ v) = fun q => put s i u q ^^ put t i v q := by
  funext q; simp only [put]; split <;> rfl

/-- An ideal operation acts on the XOR of two frames as on each of them. -/
theorem step_xor (D : Nat) {op : Op} (h : op.isFault = false) (p : Pos) (f g : Frame) :
    step D op p (f ^^^ g) = step D op p f ^^^ step D op p g := by
  cases op with
  | gate1 u q => simp only [step, xor_def, Gate.conj_xor₁, Nat.testBit_xor, put_xor]
  | gate2 u a b => simp only [step, xor_def, Gate.conj_xor, Nat.testBit_xor, put_xor]
  | spp _ P => simp only [step, Product.anti_xor, keep_xor]; ac_rfl
  | measure _ P => simp only [step, Product.anti_xor, keep_xor]; ac_rfl
  | reset a =>
    have key (s t : Nat → Bool) := put_xor s t a.qubit false false
    simp only [Bool.xor_false] at key
    simp only [step, xor_def, key]
  | pad v => rfl
  | feedback k P =>
    simp only [step, show (f ^^^ g).recs (p.recs - k) = (f.recs (p.recs - k) ^^ g.recs (p.recs - k)) from rfl, keep_xor]
    ac_rfl
  | detector ks =>
    simp only [step, show (f ^^^ g).recs = fun m => f.recs m ^^ g.recs m from rfl, lookback_xor, keep_xor]
    ac_rfl
  | observable j ks P =>
    simp only [step, show (f ^^^ g).recs = fun m => f.recs m ^^ g.recs m from rfl, lookback_xor, Product.anti_xor,
      keep_xor]
    ac_rfl
  | error P => simp [Op.isFault] at h
  | flip => simp [Op.isFault] at h

theorem step_zero (D : Nat) {op : Op} (h : op.isFault = false) (p : Pos) : step D op p 0 = 0 := by
  have := step_xor D h p 0 0
  rwa [xor_self, xor_self] at this

/-- Ideal circuits have no faults. -/
def IsIdeal (c : List Op) : Prop := ∀ op ∈ c, op.isFault = false

theorem isIdeal_ideal (c : List Op) : IsIdeal (ideal c) := by simp [IsIdeal, ideal]

theorem ideal_eq {c : List Op} (h : IsIdeal c) : ideal c = c := by
  simp only [ideal, List.filter_eq_self]; intro op hop; simp [h op hop]

/-- **Linearity.** A circuit without faults moves the XOR of two frames as it moves each of them: what several
errors do together is the XOR of what they do separately. -/
theorem run_xor (D : Nat) {c : List Op} (h : IsIdeal c) (p : Pos) (f g : Frame) :
    run D c p (f ^^^ g) = run D c p f ^^^ run D c p g := by
  induction c generalizing p f g with
  | nil => rfl
  | cons op c ih =>
    simp only [IsIdeal, List.mem_cons, forall_eq_or_imp] at h
    simp only [run, step_xor D h.1, ih h.2]

/-- Without faults nothing is flipped. -/
theorem run_zero (D : Nat) {c : List Op} (h : IsIdeal c) (p : Pos) : run D c p 0 = 0 := by
  have := run_xor D h p 0 0
  rwa [xor_self, xor_self] at this

theorem run_keep (D : Nat) {c : List Op} (h : IsIdeal c) (p : Pos) (b : Bool) (f : Frame) :
    run D c p (keep b f) = keep b (run D c p f) := by
  cases b
  · exact run_zero D h p
  · rfl

theorem run_append (D : Nat) (c₁ c₂ : List Op) (p : Pos) (f : Frame) :
    run D (c₁ ++ c₂) p f = run D c₂ (after c₁ p) (run D c₁ p f) := by
  induction c₁ generalizing p f with
  | nil => rfl
  | cons op c ih => simp only [List.cons_append, run, ih]; rfl

/-- The frame that a fault makes out of nothing. -/
def Op.fault (p : Pos) : Op → Frame
  | .error P => ofProduct P
  | .flip => ofRec (p.recs - 1)
  | _ => 0

theorem step_fault (D : Nat) {op : Op} (h : op.isFault = true) (p : Pos) (f : Frame) :
    step D op p f = f ^^^ op.fault p := by
  cases op <;> first | rfl | simp [Op.isFault] at h

theorem next_fault {op : Op} (h : op.isFault = true) (p : Pos) : op.next p = p := by
  cases op <;> first | rfl | simp [Op.isFault] at h

theorem after_ideal (c : List Op) (p : Pos) : after (ideal c) p = after c p := by
  induction c generalizing p with
  | nil => rfl
  | cons op c ih =>
    have ih' : ∀ p, after (ideal c) p = after c p := ih
    simp only [after, ideal] at ih'
    cases h : op.isFault <;> simp [after, ideal, h, ih', next_fault]

/-- A circuit with faults does to a frame what the ideal circuit does, and adds the frame of its own faults. -/
theorem run_faulty (D : Nat) (c : List Op) (p : Pos) (f : Frame) :
    run D c p f = run D (ideal c) p f ^^^ run D c p 0 := by
  induction c generalizing p f with
  | nil => simp [run, ideal]
  | cons op c ih =>
    cases h : op.isFault with
    | false =>
      simp only [ideal, List.filter_cons, h, Bool.not_false, if_true, run, step_zero D h]
      exact ih ..
    | true =>
      simp only [ideal, List.filter_cons, h, Bool.not_true, Bool.false_eq_true, if_false, run, next_fault h, step_fault D h,
        zero_xor]
      rw [ih p (f ^^^ op.fault p), ih p (op.fault p), run_xor D (isIdeal_ideal c), xor_assoc]
      rfl

/-- Adding one fault `e` to a circuit that may already have faults flips the outputs that `e` flips in the ideal circuit,
whatever the other faults are. -/
theorem flips_insert (D : Nat) (c₁ c₂ : List Op) {e : Op} (h : e.isFault = true) (i : Nat) :
    flips D (c₁ ++ e :: c₂) i = (flips D (c₁ ++ c₂) i ^^ flips D (ideal c₁ ++ e :: ideal c₂) i) := by
  have key : run D (c₁ ++ e :: c₂) {} 0 = run D (c₁ ++ c₂) {} 0 ^^^ run D (ideal c₁ ++ e :: ideal c₂) {} 0 := by
    simp only [run_append, run, next_fault h, step_fault D h, after_ideal, run_zero D (isIdeal_ideal _), zero_xor]
    rw [run_faulty D c₂ _ (_ ^^^ _), run_faulty D c₂ _ (run D c₁ _ 0), run_xor D (isIdeal_ideal _)]
    ac_rfl
  exact congrArg (fun f : Frame => f.out i) key

/-- For every fault in the circuit `c`: the same circuit with this fault only. `c₀` is the ideal circuit before `c`. -/
def alone (c₀ : List Op) : List Op → List (List Op)
  | [] => []
  | op :: c => if op.isFault then (c₀ ++ op :: ideal c) :: alone c₀ c else alone (c₀ ++ [op]) c

theorem flips_alone' (D : Nat) {c₀ : List Op} (h₀ : IsIdeal c₀) (c : List Op) (i : Nat) :
    flips D (c₀ ++ c) i = (alone c₀ c).foldr (fun c' b => flips D c' i ^^ b) false := by
  induction c generalizing c₀ with
  | nil => simp [alone, flips, run_zero D h₀]
  | cons op c ih =>
    cases h : op.isFault with
    | true => rw [flips_insert D c₀ c h, ih h₀, ideal_eq h₀]; simp [alone, h, Bool.xor_comm]
    | false =>
      have := ih (c₀ := c₀ ++ [op]) fun o ho => by
        rcases List.mem_append.1 ho with ho | ho
        · exact h₀ o ho
        · rw [List.mem_singleton.1 ho]; exact h
      simpa [alone, h] using this

/-- **Superposition of faults.** The outputs that all faults of a circuit flip together are the XOR of the outputs that each
of them flips alone. -/
theorem flips_alone (D : Nat) (c : List Op) (i : Nat) :
    flips D c i = (alone [] c).foldr (fun c' b => flips D c' i ^^ b) false :=
  flips_alone' D (c₀ := []) (by simp [IsIdeal]) c i

/-- One error in an ideal circuit. -/
theorem flips_one (D : Nat) {c₁ c₂ : List Op} (h₁ : IsIdeal c₁) (P : Product) :
    flips D (c₁ ++ .error P :: c₂) = (run D c₂ (after c₁) (ofProduct P)).out := by
  rw [flips, run_append, run_zero D h₁, run, step, zero_xor]; rfl

/-- **Products of Pauli operators.** An error on several qubits flips the XOR of the outputs that its X and Z parts on the
single qubits flip. -/
theorem flips_product (D : Nat) {c₁ c₂ : List Op} (h₁ : IsIdeal c₁) (h₂ : IsIdeal c₂) (a : Factor) (P : Product) (i : Nat) :
    flips D (c₁ ++ .error (a :: P) :: c₂) i =
      (((a.x && flips D (c₁ ++ .error [⟨a.qubit, true, false⟩] :: c₂) i) ^^
        (a.z && flips D (c₁ ++ .error [⟨a.qubit, false, true⟩] :: c₂) i)) ^^ flips D (c₁ ++ .error P :: c₂) i) := by
  simp only [flips_one D h₁, show ofProduct (a :: P) = ofFactor a ^^^ ofProduct P from rfl, ofFactor, run_xor D h₂,
    run_keep D h₂, xor_apply, keep_apply]
  simp [ofProduct, ofFactor]

end ScalerCore.Clifford
