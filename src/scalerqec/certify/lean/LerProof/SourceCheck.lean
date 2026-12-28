import LerProof.SourceBorn
/-!
# The kernel compares a circuit with the reduction of its source

`Source.reducesTo S C n` goes once through both and says whether `C` is what the reader makes of `S`, on `n` qubits. The kernel evaluates it for the
circuits of a certificate. `Source.quantum_eq`: then the numbers in the theorems about `C` are the probabilities that Born's rule gives for `S`.
-/
namespace LerProof.Born
open ScalerCore.Clifford (Gate Factor Product)

/-! ## Equal operations -/

noncomputable def eqNats (l : List Nat) : List Nat → Bool :=
  List.rec (fun l' => List.rec true (fun _ _ _ => false) l')
    (fun a _ ih l' => List.rec false (fun b bs _ => if! (Nat.beq a b) then (ih bs) else false) l') l

theorem eqNats_eq {l l' : List Nat} (h : eqNats l l' = true) : l = l' := by
  induction l generalizing l' with
  | nil => cases l' with
    | nil => rfl
    | cons b l' => cases h
  | cons a l ih => cases l' with
    | nil => cases h
    | cons b l' =>
      obtain ⟨h₁, h₂⟩ := both.1 h
      rw [Nat.eq_of_beq_eq_true h₁, ih h₂]

noncomputable def eqFaults (l : List Fault) : List Fault → Bool :=
  List.rec (fun l' => List.rec true (fun _ _ _ => false) l')
    (fun a _ ih l' => List.rec false (fun b bs _ => if! (Nat.beq a.p b.p) then (if! (eqNats a.x b.x) then (if! (eqNats a.z b.z) then
      (if! (eqNats a.m b.m) then (ih bs) else false) else false) else false) else false) l') l

theorem eqFaults_eq {l l' : List Fault} (h : eqFaults l l' = true) : l = l' := by
  induction l generalizing l' with
  | nil => cases l' with
    | nil => rfl
    | cons b l' => cases h
  | cons a l ih => cases l' with
    | nil => cases h
    | cons b l' =>
      obtain ⟨h₁, k₁⟩ := both.1 h
      obtain ⟨h₂, k₂⟩ := both.1 k₁
      obtain ⟨h₃, k₃⟩ := both.1 k₂
      obtain ⟨h₄, k₄⟩ := both.1 k₃
      obtain ⟨p, x, z, m⟩ := a
      obtain ⟨p', x', z', m'⟩ := b
      rw [show p = p' from Nat.eq_of_beq_eq_true h₁, show x = x' from eqNats_eq h₂, show z = z' from eqNats_eq h₃, show m = m' from eqNats_eq h₄, ih k₄]

noncomputable def eqOp (x y : Op) : Bool :=
  Op.rec
    (fun q => Op.rec (fun q' => Nat.beq q q') (fun _ => false) (fun _ _ => false) (fun _ _ => false) (fun _ => false) (fun _ _ => false) (fun _ => false) y)
    (fun q => Op.rec (fun _ => false) (fun q' => Nat.beq q q') (fun _ _ => false) (fun _ _ => false) (fun _ => false) (fun _ _ => false) (fun _ => false) y)
    (fun a b => Op.rec (fun _ => false) (fun _ => false) (fun a' b' => if! (Nat.beq a a') then (Nat.beq b b') else false) (fun _ _ => false)
      (fun _ => false) (fun _ _ => false) (fun _ => false) y)
    (fun a b => Op.rec (fun _ => false) (fun _ => false) (fun _ _ => false) (fun a' b' => if! (Nat.beq a a') then (Nat.beq b b') else false)
      (fun _ => false) (fun _ _ => false) (fun _ => false) y)
    (fun q => Op.rec (fun _ => false) (fun _ => false) (fun _ _ => false) (fun _ _ => false) (fun q' => Nat.beq q q') (fun _ _ => false) (fun _ => false) y)
    (fun q i => Op.rec (fun _ => false) (fun _ => false) (fun _ _ => false) (fun _ _ => false) (fun _ => false)
      (fun q' i' => if! (Nat.beq q q') then (Nat.beq i i') else false) (fun _ => false) y)
    (fun l => Op.rec (fun _ => false) (fun _ => false) (fun _ _ => false) (fun _ _ => false) (fun _ => false) (fun _ _ => false) (fun l' => eqFaults l l') y)
    x

theorem eqOp_eq {x y : Op} (h : eqOp x y = true) : x = y := by
  cases x <;> cases y <;> first
    | exact congrArg _ (Nat.eq_of_beq_eq_true h)
    | exact congrArg _ (eqFaults_eq h)
    | (obtain ⟨h₁, h₂⟩ := both.1 h
       rw [Nat.eq_of_beq_eq_true h₁, Nat.eq_of_beq_eq_true h₂])
    | cases h

/-- `ys` begins with `xs`, and `k` holds for the rest. -/
noncomputable def strip (xs : List Op) : List Op → (List Op → Bool) → Bool :=
  List.rec (fun ys k => k ys) (fun x _ ih ys k => List.rec false (fun y ys _ => if! (eqOp x y) then (ih ys k) else false) ys) xs

theorem strip_sound {xs ys : List Op} {k : List Op → Bool} (h : strip xs ys k = true) : ∃ rest, ys = xs ++ rest ∧ k rest = true := by
  induction xs generalizing ys with
  | nil => exact ⟨ys, rfl, h⟩
  | cons x xs ih => cases ys with
    | nil => cases h
    | cons y ys =>
      obtain ⟨h₁, h₂⟩ := both.1 h
      obtain ⟨rest, e, hk⟩ := ih h₂
      exact ⟨rest, by rw [eqOp_eq h₁, e]; rfl, hk⟩

/-! ## One instruction -/

/-- The gate of Stim with this name. -/
def gate (name : String) : Gate := (ScalerCore.Clifford.table.find? fun g => g.name == name).getD ⟨name, 0, 0, [], [], 0⟩

/-- The gate is in the table, and has this number of qubits. This depends on the gate alone, so the kernel does it once for each gate. -/
def known (g : Gate) (qubits : Nat) : Bool := ScalerCore.Clifford.table.contains g && Nat.beq g.qubits qubits

/-- The reduction of a gate on the qubits 0 and 1. The kernel does it once for each gate, too. -/
def pattern1 (g : Gate) : List Op := (reduce1 g.name 0).getD []
def pattern2 (g : Gate) : List Op := (reduce2 g.name 0 1).getD []

theorem pattern1_eq (g : Gate) (q : Nat) : (pattern1 g).map (move q q) = (reduce1 g.name q).getD [] := by
  unfold pattern1 reduce1
  split
  · rfl
  · rw [single_moves g.name q q]; cases Stim.single g.name 0 <;> rfl

theorem pattern2_eq (g : Gate) (a b : Nat) : (pattern2 g).map (move a b) = (reduce2 g.name a b).getD [] := by
  unfold pattern2 reduce2
  split
  · rfl
  · rw [double_moves g.name a b]; cases Stim.double g.name 0 1 <;> rfl

/-- X, Y or Z on different qubits. -/
def properOk (n : Nat) : Product → Bool
  | [] => true
  | a :: P => (a.x || a.z) && Nat.blt a.qubit n && P.all (fun b => !(Nat.beq a.qubit b.qubit)) && properOk n P

theorem properOk_sound {n : Nat} {P : Product} (h : properOk n P = true) : Proper P ∧ P.distinct = true ∧ ∀ a ∈ P, a.qubit < n := by
  suffices Proper P ∧ ∀ a ∈ P, a.qubit < n from ⟨this.1, by simpa [ScalerCore.Clifford.Product.distinct] using this.1.1, this.2⟩
  induction P with
  | nil => exact ⟨⟨by simp, by simp⟩, by simp⟩
  | cons a P ih =>
    simp only [properOk, Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true', Bool.or_eq_true] at h
    obtain ⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩ := h
    obtain ⟨⟨nodup, ok⟩, below⟩ := ih h₄
    refine ⟨⟨?_, ?_⟩, ?_⟩
    · rw [List.map_cons, List.nodup_cons]
      refine ⟨fun hm => ?_, nodup⟩
      obtain ⟨b, hb, e⟩ := List.mem_map.1 hm
      have := h₃ b hb
      rw [e, Nat.beq_refl] at this; cases this
    · intro b hb; rcases List.mem_cons.1 hb with rfl | hb
      · exact h₁
      · exact ok b hb
    · intro b hb; rcases List.mem_cons.1 hb with rfl | hb
      · exact blt_iff.1 h₂
      · exact below b hb

/-- `Line.Fits`. -/
def lineOk (n : Nat) : Line → Bool
  | .gate1 g q => known g 1 && Nat.blt q n
  | .gate2 g a b => known g 2 && !(Nat.beq a b) && Nat.blt a n && Nat.blt b n
  | .spp _ P | .measure _ P _ => !P.isEmpty && properOk n P
  | .reset a | .measureReset _ a _ => properOk n [a]
  | .pad _ _ => true
  | .noise faults => faults.all fun a => a.x.all (Nat.blt · n) && a.z.all (Nat.blt · n)

theorem known_sound {g : Gate} {k : Nat} (h : known g k = true) : g ∈ ScalerCore.Clifford.table ∧ g.qubits = k := by
  simp only [known, Bool.and_eq_true, List.contains_iff_mem] at h
  exact ⟨h.1, Nat.eq_of_beq_eq_true h.2⟩

theorem lineOk_sound {n : Nat} {l : Line} (h : lineOk n l = true) : l.Fits n := by
  have empty : ∀ {P : Product}, (!P.isEmpty) = true → P ≠ [] := fun h e => by subst e; cases h
  cases l with
  | gate1 g q =>
    simp only [lineOk, Bool.and_eq_true] at h
    obtain ⟨hg, one⟩ := known_sound h.1
    exact ⟨by simpa [Line.steps, ScalerCore.Clifford.Op.physical] using ⟨hg, one, blt_iff.1 h.2⟩, trivial⟩
  | gate2 g a b =>
    simp only [lineOk, Bool.and_eq_true, Bool.not_eq_true'] at h
    obtain ⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩ := h
    obtain ⟨hg, two⟩ := known_sound h₁
    have ab : a ≠ b := fun e => by subst e; rw [Nat.beq_refl] at h₂; cases h₂
    exact ⟨by simpa [Line.steps, ScalerCore.Clifford.Op.physical] using ⟨hg, two, ab, blt_iff.1 h₃, blt_iff.1 h₄⟩, trivial⟩
  | spp dag P =>
    simp only [lineOk, Bool.and_eq_true] at h
    obtain ⟨proper, distinct, below⟩ := properOk_sound h.2
    exact ⟨by simpa [Line.steps, ScalerCore.Clifford.Op.physical] using ⟨distinct, below⟩, empty h.1, proper⟩
  | measure neg P w =>
    simp only [lineOk, Bool.and_eq_true] at h
    obtain ⟨proper, distinct, below⟩ := properOk_sound h.2
    exact ⟨by simpa [Line.steps, ScalerCore.Clifford.Op.physical] using ⟨distinct, below⟩, empty h.1, proper⟩
  | reset a =>
    obtain ⟨proper, -, below⟩ := properOk_sound (P := [a]) h
    have ok := proper.2 a List.mem_cons_self
    exact ⟨by simpa [Line.steps, ScalerCore.Clifford.Op.physical] using ⟨ok, below a List.mem_cons_self⟩, trivial⟩
  | measureReset neg a w =>
    obtain ⟨proper, distinct, below⟩ := properOk_sound (P := [a]) h
    have ok := proper.2 a List.mem_cons_self
    refine ⟨?_, ok⟩
    intro s hs
    rcases (by simpa [Line.steps] using hs : s = .measure neg [a] ∨ s = .reset a) with rfl | rfl
    · exact ⟨distinct, below⟩
    · exact ⟨by simpa using ok, below a List.mem_cons_self⟩
  | pad v w => exact ⟨by simp [Line.steps, ScalerCore.Clifford.Op.physical], trivial⟩
  | noise faults =>
    simp only [lineOk, List.all_eq_true, Bool.and_eq_true] at h
    exact ⟨by simp [Line.steps], fun a ha => ⟨fun q hq => blt_iff.1 ((h a ha).1 q hq), fun q hq => blt_iff.1 ((h a ha).2 q hq)⟩⟩

/-- `Line.reduce`, with the patterns of the gates. -/
def quick (r : Nat) : Line → List Op
  | .gate1 g q => (pattern1 g).map (move q q)
  | .gate2 g a b => (pattern2 g).map (move a b)
  | l => l.reduce r

theorem quick_eq (r : Nat) (l : Line) : quick r l = l.reduce r := by
  cases l with
  | gate1 g q => simp [quick, Line.reduce, Line.before, Line.behind, Line.faults, noiseOf, pattern1_eq]
  | gate2 g a b => simp [quick, Line.reduce, Line.before, Line.behind, Line.faults, noiseOf, pattern2_eq]
  | _ => rfl

/-! ## The whole circuit -/

/-- The operations are the reductions of the instructions, one after the other. The number of results is evaluated at each of them. -/
noncomputable def follows (n : Nat) (lines : List Line) : Nat → List Op → Bool :=
  List.rec (fun _ ops => List.rec true (fun _ _ _ => false) ops)
    (fun l _ ih r ops => if! (lineOk n l) then (strip (quick r l) ops fun rest => if! (Nat.ble 0 (l.results r)) then (ih (l.results r) rest) else false)
      else false) lines

theorem follows_sound {n : Nat} {lines : List Line} {r : Nat} {ops : List Op} (h : follows n lines r ops = true) :
    ops = reduceAll lines r ∧ ∀ l ∈ lines, l.Fits n := by
  induction lines generalizing r ops with
  | nil => cases ops with
    | nil => exact ⟨rfl, by simp⟩
    | cons op ops => cases h
  | cons l lines ih =>
    obtain ⟨h₁, h₂⟩ := both.1 h
    obtain ⟨rest, e₁, h₃⟩ := strip_sound h₂
    rw [show Nat.ble 0 (l.results r) = true from Nat.ble_eq_true_of_le (Nat.zero_le _)] at h₃
    obtain ⟨e, fits⟩ := ih (r := l.results r) (ops := rest) h₃
    subst e₁
    exact ⟨by rw [quick_eq, reduceAll, e], fun l' hl' => (List.mem_cons.1 hl').elim (fun e => e ▸ lineOk_sound h₁) (fits l')⟩

noncomputable def eqSets (l : List (List Nat)) : List (List Nat) → Bool :=
  List.rec (fun l' => List.rec true (fun _ _ _ => false) l')
    (fun a _ ih l' => List.rec false (fun b bs _ => if! (eqNats a b) then (ih bs) else false) l') l

theorem eqSets_eq {l l' : List (List Nat)} (h : eqSets l l' = true) : l = l' := by
  induction l generalizing l' with
  | nil => cases l' with
    | nil => rfl
    | cons b l' => cases h
  | cons a l ih => cases l' with
    | nil => cases h
    | cons b l' =>
      obtain ⟨h₁, h₂⟩ := both.1 h
      rw [eqNats_eq h₁, ih h₂]

/-- `C` is the reduction of `S`, and `S` is a circuit on `n` qubits. -/
noncomputable def _root_.LerProof.Source.reducesTo (S : Source) (C : Circuit) (n : Nat) : Bool :=
  if! (Nat.beq S.den C.den) then (if! (eqSets S.detectors C.detectors) then (if! (eqSets S.observables C.observables) then
    (follows n S.lines 0 C.ops) else false) else false) else false

theorem _root_.LerProof.Source.reduce_eq {S : Source} {C : Circuit} {n : Nat} (h : S.reducesTo C n = true) : S.reduce = C ∧ ∀ l ∈ S.lines, l.Fits n := by
  obtain ⟨h₁, h⟩ := both.1 h
  obtain ⟨h₂, h⟩ := both.1 h
  obtain ⟨h₃, h⟩ := both.1 h
  obtain ⟨e, fits⟩ := follows_sound h
  refine ⟨?_, fits⟩
  obtain ⟨den, ops, detectors, observables⟩ := C
  simp only at h₁ h₂ h₃ e
  rw [Source.reduce, Nat.eq_of_beq_eq_true h₁, eqSets_eq h₂, eqSets_eq h₃, e]

/-- **The numbers in the theorems about `C` are probabilities of quantum mechanics for `S`**, the circuit with all its gates and signs, if two passes of
the kernel accept them. -/
theorem _root_.LerProof.Source.quantum_eq {S : Source} {C : Circuit} {n : Nat} (same : S.reducesTo C n = true) (fixed : C.fixedOk n = true) :
    (∃ o, S.Possible n o) ∧ ∀ o, S.Possible n o → ∀ E, S.quantum n o E = C.expect fun d x => if E d x then 1 else 0 := by
  obtain ⟨rfl, fits⟩ := S.reduce_eq same
  exact Source.born fits fixed

end LerProof.Born
