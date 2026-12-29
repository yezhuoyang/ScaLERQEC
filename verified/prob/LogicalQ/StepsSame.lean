import LogicalQ.Experiment

/-!
# The circuit of the text, for long circuits

`Experiment.same` compares the circuit with the calls of the text, one list of operations for each qubit.  That takes long for many qubits and many rounds.  If the operations of the
circuit are written in the order of the program, it is enough to go once through both lists (`inLine`).

`Experiment.sameInLine` is this comparison, and `Experiment.same_of` says that it is enough.
-/
namespace LogicalQ
open ScalerCore.Clifford (Op)
open Noise (Line Step)

theorem eq_of_sameOp : ∀ {o o' : Op}, sameOp o o' = true → o = o'
  | .gate1 .., .gate1 .., h | .gate2 .., .gate2 .., h | .measure .., .measure .., h | .reset _, .reset _, h | .spp .., .spp .., h => by
    simp only [sameOp, Bool.and_eq_true, decide_eq_true_eq] at h
    simp [h]

/-- The same operations, one after the other, on the qubits below `n`. -/
def inLine (n : ℕ) : List Op → List Op → Bool
  | [], [] => true
  | o :: l, o' :: l' => sameOp o o' && ((qubitsOf o).all (· < n) && inLine n l l')
  | _, _ => false

theorem inLine_right {n : ℕ} : ∀ {l l' : List Op}, inLine n l l' = true → l = l' ∧ ∀ o ∈ l, sameOp o o = true ∧ (qubitsOf o).all (· < n) = true
  | [], [], _ => ⟨rfl, by simp⟩
  | o :: l, o' :: l', h => by
    simp only [inLine, Bool.and_eq_true] at h
    obtain ⟨a, b, c⟩ := h
    obtain rfl := eq_of_sameOp a
    obtain ⟨rfl, all⟩ := inLine_right c
    exact ⟨rfl, List.forall_mem_cons.2 ⟨⟨a, b⟩, all⟩⟩

theorem sameList_self {l : List Op} (h : ∀ o ∈ l, sameOp o o = true) : sameList l l = true := by
  simp only [sameList, decide_true, Bool.true_and, List.all_eq_true]
  intro x hx
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hx
  simp only [List.getElem_zip]
  exact h _ (List.getElem_mem _)

theorem sameOps_of {n : ℕ} {l l' : List Op} (h : inLine n l l' = true) : sameOps n l l' = true := by
  obtain ⟨rfl, all⟩ := inLine_right h
  have part (p : Op → Bool) : sameList (l.filter p) (l.filter p) = true := sameList_self fun o ho => (all o (List.mem_filter.1 ho).1).1
  simp only [sameOps, decide_true, Bool.true_and, Bool.and_eq_true, List.all_append, List.all_eq_true (l := List.range n)]
  exact ⟨⟨part _, List.all_eq_true.2 fun o ho => (all o ho).2, List.all_eq_true.2 fun o ho => (all o ho).2⟩, fun q _ => part _⟩

namespace Experiment
variable {n : ℕ}

theorem atRounds_of {groups : List (List ℕ)} : ∀ {parts : List (List Op)} {c : List (Line × Step)},
    atRounds (inLine n) groups parts c = true → atRounds (sameOps n) groups parts c = true
  | [], _, h => h
  | [part], c, h => by
    simp only [atRounds, Bool.and_eq_true] at h ⊢
    exact ⟨h.1, sameOps_of h.2⟩
  | part :: next :: more, c, h => by
    unfold atRounds at h ⊢
    simp only [Bool.and_eq_true] at h ⊢
    obtain ⟨⟨a, b⟩, d⟩ := h
    refine ⟨⟨a, sameOps_of b⟩, ?_⟩
    split at d
    · simp only [Bool.and_eq_true] at d ⊢
      exact ⟨d.1, atRounds_of d.2⟩
    · cases d

theorem placed_of {marks : Bool} {did : Did} {own : List (Line × Step)} (h : placed (inLine n) marks did own = true) : placed (sameOps n) marks did own = true := by
  unfold placed at h ⊢
  dsimp only at h ⊢
  split at h
  · rename_i block parts _ _
    cases marks
    · exact h
    · cases parts with
      | none => cases h
      | some l => exact atRounds_of h
  · exact h
  · exact h

/-- As `fits`, with the operations in the order of the program. -/
def fitsInLine (marks : Bool) : List Did → List (Line × Step) → Bool
  | [], c => c.isEmpty
  | did :: more, c =>
    let (own, rest) := if more.isEmpty then (c, []) else cut did.steps.flatten.length c
    inLine n did.steps.flatten (Noise.allOps (own.map (·.2))) && fitsInLine marks more rest && placed (inLine n) marks did own

theorem fits_of {marks : Bool} : ∀ {l : List Did} {c : List (Line × Step)}, fitsInLine (n := n) marks l c = true → fits (n := n) marks l c = true
  | [], _, h => h
  | did :: more, c, h => by
    unfold fitsInLine at h
    unfold fits
    simp only [Bool.and_eq_true] at h ⊢
    exact ⟨⟨sameOps_of h.1.1, fits_of h.1.2⟩, placed_of h.2⟩

/-- As `sameTime`, with the operations in the order of the program. -/
def timeInLine (l : List Did) (c : List (Line × Step)) : Bool := go (inTime c) (l.flatMap (·.steps) ++ [[]]) where
  go : List (List Op) → List (List Op) → Bool
    | [], [] => true
    | a :: l, b :: l' => inLine n a b && go l l'
    | _, _ => false

theorem time_of {l : List Did} {c : List (Line × Step)} (h : timeInLine (n := n) l c = true) : sameTime (n := n) l c = true := by
  have key : ∀ {a b : List (List Op)}, timeInLine.go (n := n) a b = true → (a.length = b.length && (a.zip b).all fun x => sameOps n x.1 x.2) = true := by
    intro a
    induction a with
    | nil => intro b h; cases b with
      | nil => rfl
      | cons => cases h
    | cons x a ih => intro b h; cases b with
      | nil => cases h
      | cons y b =>
        simp only [timeInLine.go, Bool.and_eq_true] at h
        have := ih h.2
        simp only [Bool.and_eq_true, decide_eq_true_eq] at this
        simp only [List.length_cons, List.zip_cons_cons, List.all_cons, Bool.and_eq_true, decide_eq_true_eq]
        exact ⟨by rw [this.1], sameOps_of h.1, this.2⟩
  exact key h

variable (e : Experiment n)
/-- As `same`, with the operations in the order of the program. -/
def sameInLine (given : List (List Op)) : Bool :=
  let c := Noise.clean (Noise.unroll e.circuit)
  e.named && e.complete && e.allowed && (!e.partly || e.marked) && e.resting = List.range n && match e.course, Noise.steps given c with
  | some w, some s => fitsInLine (n := n) e.marks w.done (c.zip s) && (!e.rests || timeInLine (n := n) w.done (c.zip s))
  | _, _ => false

/-- **The circuit with noise is that of the calls**, if it is so with all operations in one line. -/
theorem same_of {e : Experiment n} {given : List (List Op)} (h : e.sameInLine given = true) : e.same given = true := by
  unfold sameInLine at h
  unfold same
  revert h
  dsimp only
  cases e.course <;> cases Noise.steps given (Noise.clean (Noise.unroll e.circuit))
  case some.some w s =>
    simp only [Bool.and_eq_true, Bool.or_eq_true]
    exact fun h => ⟨h.1, fits_of h.2.1, h.2.2.imp id time_of⟩
  all_goals simp
end Experiment
end LogicalQ
