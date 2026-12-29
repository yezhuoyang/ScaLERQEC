import LerProof.SourceCheck
/-!
# The kernel compares a circuit with the reduction of its source, one stretch after the other

`Source.reducesTo` goes through the whole circuit in one computation, and the kernel keeps everything until the end. Here there is one computation for each stretch, and
`Source.reducesTo_of` puts them together: the result is the same.
-/
namespace LerProof.Born

/-- How many results the instruction has. The kernel makes a number of `r + counts l` at once, but unfolds `l.results r` back to the last measurement. -/
noncomputable def counts (l : Line) : Nat :=
  Line.rec (fun _ _ => 0) (fun _ _ _ => 0) (fun _ _ => 0) (fun _ => 0) (fun _ _ _ => 1) (fun _ _ _ => 1) (fun _ _ => 1) (fun _ => 0) l

theorem counts_eq (l : Line) (r : Nat) : Nat.add r (counts l) = l.results r := by cases l <;> rfl

/-- The operations begin with the reduction of the instruction, which is one on `n` qubits, and `k` holds for the rest. Noise is compared at once. -/
noncomputable def lineTo (n r : Nat) (l : Line) (ops : List Op) (k : List Op → Bool) : Bool :=
  let any : Line → Bool := fun l => if! (lineOk n l) then (strip (quick r l) ops k) else false
  Line.rec (fun g q => any (.gate1 g q)) (fun g a b => any (.gate2 g a b)) (fun dag P => any (.spp dag P)) (fun a => any (.reset a))
    (fun neg P p => any (.measure neg P p)) (fun neg a p => any (.measureReset neg a p)) (fun v p => any (.pad v p))
    (fun faults => if! (faultsBelow n faults) then
      (List.rec (k ops) (fun a l _ => List.rec false (fun y ys _ => if! (eqOp (.noise (a :: l)) y) then (k ys) else false) ops) faults) else false) l

/-- The operations are the reductions of the instructions, and there are `r'` results after them. -/
noncomputable def readsTo (n r' : Nat) (lines : List Line) : Nat → List Op → Bool :=
  List.rec (fun r ops => List.rec (Nat.beq r r') (fun _ _ _ => false) ops)
    (fun l _ ih r ops => lineTo n r l ops fun rest => if! (Nat.ble 0 (Nat.add r (counts l))) then (ih (Nat.add r (counts l)) rest) else false) lines

theorem lineTo_sound {n r : Nat} {l : Line} {ops : List Op} {k : List Op → Bool} (h : lineTo n r l ops k = true) :
    lineOk n l = true ∧ ∃ rest, ops = l.reduce r ++ rest ∧ k rest = true := by
  have any (h : (if! (lineOk n l) then (strip (quick r l) ops k) else false : Bool) = true) :
      lineOk n l = true ∧ ∃ rest, ops = l.reduce r ++ rest ∧ k rest = true := by
    obtain ⟨h₁, h₂⟩ := both.1 h
    rw [quick_eq] at h₂
    exact ⟨h₁, strip_sound h₂⟩
  cases l with
  | noise faults =>
    obtain ⟨h₁, h₂⟩ := both.1 h
    have fine : lineOk n (.noise faults) = true := by
      simp only [lineOk, List.all_eq_true, Bool.and_eq_true]
      exact fun a ha => ⟨fun q hq => blt_iff.2 ((faultsBelow_iff.1 h₁ a ha).1 q hq), fun q hq => blt_iff.2 ((faultsBelow_iff.1 h₁ a ha).2 q hq)⟩
    refine ⟨fine, ?_⟩
    cases faults with
    | nil => exact ⟨ops, rfl, h₂⟩
    | cons a l => cases ops with
      | nil => cases h₂
      | cons y ys =>
        obtain ⟨h₂, h₃⟩ := both.1 h₂
        exact ⟨ys, by rw [← eqOp_eq h₂]; rfl, h₃⟩
  | _ => exact any h

/-- The operations are the reductions of the instructions after `r` results, and the instructions are ones on `n` qubits. -/
structure Reads (n : Nat) (lines : List Line) (r : Nat) (ops : List Op) : Prop where
  same : ops = reduceAll lines r
  fine : ∀ l ∈ lines, lineOk n l = true

theorem Reads.nil (n r : Nat) : Reads n [] r [] := ⟨rfl, by simp⟩

/-- One stretch, and what comes behind it. -/
theorem Reads.step {n r r' : Nat} {L M : List Line} {O P : List Op} (h : readsTo n r' L r O = true) (rest : Reads n M r' P) :
    Reads n (List.append L M) r (List.append O P) := by
  show Reads n (L ++ M) r (O ++ P)
  induction L generalizing r O with
  | nil => cases O with
    | nil => obtain rfl : r = r' := Nat.eq_of_beq_eq_true h; exact rest
    | cons op O => cases h
  | cons l L ih =>
    obtain ⟨fine, ops, rfl, go⟩ := lineTo_sound h
    have go : (if! (Nat.ble 0 (Nat.add r (counts l))) then (readsTo n r' L (Nat.add r (counts l)) ops) else false : Bool) = true := go
    rw [counts_eq, Nat.ble_eq_true_of_le (Nat.zero_le (l.results r))] at go
    have again := ih (r := l.results r) (O := ops) go
    refine ⟨?_, fun l' hl' => (List.mem_cons.1 hl').elim (fun e => e ▸ fine) (again.fine l')⟩
    rw [List.append_assoc, again.same]; rfl

theorem Reads.assoc {n r : Nat} {L : List Line} {A B P : List Op} (h : Reads n L r (List.append (List.append A B) P)) : Reads n L r (List.append A (List.append B P)) :=
  (show List.append (List.append A B) P = List.append A (List.append B P) from List.append_assoc A B P) ▸ h

/-! ## The whole comparison misses nothing -/

theorem eqNats_self (l : List Nat) : eqNats l l = true := by
  induction l with
  | nil => rfl
  | cons a l ih => exact both.2 ⟨Nat.beq_refl a, ih⟩

theorem eqFaults_self (l : List Fault) : eqFaults l l = true := by
  induction l with
  | nil => rfl
  | cons a l ih => exact both.2 ⟨Nat.beq_refl _, both.2 ⟨eqNats_self _, both.2 ⟨eqNats_self _, both.2 ⟨eqNats_self _, ih⟩⟩⟩⟩

theorem eqOp_self (x : Op) : eqOp x x = true := by
  cases x with
  | CX a b | CZ a b | M a b => exact both.2 ⟨Nat.beq_refl a, Nat.beq_refl b⟩
  | noise l => exact eqFaults_self l
  | H q | S q | R q => exact Nat.beq_refl q

theorem strip_self (xs rest : List Op) (k : List Op → Bool) : strip xs (xs ++ rest) k = k rest := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    show (if! (eqOp x x) then (strip xs (xs ++ rest) k) else false : Bool) = k rest
    rw [eqOp_self, ih]

theorem follows_self {n : Nat} {lines : List Line} (fine : ∀ l ∈ lines, lineOk n l = true) (r : Nat) : follows n lines r (reduceAll lines r) = true := by
  induction lines generalizing r with
  | nil => rfl
  | cons l lines ih =>
    refine both.2 ⟨fine l List.mem_cons_self, ?_⟩
    rw [quick_eq, reduceAll, strip_self]
    exact both.2 ⟨Nat.ble_eq_true_of_le (Nat.zero_le (l.results r)), ih (fun l' m => fine l' (List.mem_cons_of_mem _ m)) _⟩

/-- **All stretches together** say the same as the comparison of the whole circuit. -/
theorem _root_.LerProof.Source.reducesTo_of {S : Source} {C : Circuit} {n : Nat} (den : Nat.beq S.den C.den = true) (detectors : eqSets S.detectors C.detectors = true)
    (observables : eqSets S.observables C.observables = true) (all : Reads n S.lines 0 C.ops) : S.reducesTo C n = true := by
  refine both.2 ⟨den, both.2 ⟨detectors, both.2 ⟨observables, ?_⟩⟩⟩
  rw [all.same]
  exact follows_self all.fine 0

end LerProof.Born
