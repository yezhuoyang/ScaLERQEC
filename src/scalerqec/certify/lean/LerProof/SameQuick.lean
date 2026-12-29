import LerProof.SameLaw
/-!
# Two large circuits with the same law

`sameLaw` lists what the errors of two circuits flip, and looks for each entry of one list in the other one.  With some thousand places the kernel needs too much memory for that.  Here both lists are
sorted before, in eleven passes, by a small number for each entry.  Then equal entries stand side by side, and the time grows with the number of places and not with its square.

`sameQuick_right`: the quick check says the same as `sameLaw`, so every theorem about `sameLaw` can be used.
-/
namespace LerProof
open Syndromes

section
variable (q : Nat) (R : Nat → Nat)
/-- `Syndromes.before`, but the errors are not sorted. -/
noncomputable def before' (op : Op) (X Z : Nat) (S : List Kind) (k : Nat → Nat → List Kind → Bool) : Bool :=
  Op.rec (motive := fun _ => Bool → Bool) (fun _ b => b) (fun _ b => b) (fun _ _ b => b) (fun _ _ b => b) (fun _ b => b) (fun _ _ b => b)
    (fun l _ => kind q R X Z l fun c => k X Z (c :: S)) op
    (force (bits q R X Z op) fun X' => force (phases q X Z op) fun Z' => k X' Z' S)
/-- `Syndromes.pass`, but the errors are not sorted. -/
noncomputable def pass' (ops : List Op) : (Nat → Nat → List Kind → Bool) → Bool := List.rec (fun k => k 0 0 []) (fun op _ ih k => ih fun X Z S => before' q R op X Z S k) ops
end

/-- A small number for an entry: it depends on what the errors flip, and not on how likely they are. -/
noncomputable def small (c : Kind) : Nat := Nat.mod (List.rec 0 (fun a _ ih => Nat.add a.2 ih) c) 2039
noncomputable def keyed (S : List Kind) : (List (Nat × Kind) → Bool) → Bool := List.rec (fun k => k []) (fun c _ ih k => force (small c) fun x => ih fun l => k ((x, c) :: l)) S
/-- The entries whose bit `j` is 0, and the others -/
noncomputable def part (j : Nat) (l : List (Nat × Kind)) : (List (Nat × Kind) → List (Nat × Kind) → Bool) → Bool :=
  List.rec (fun k => k [] []) (fun a _ ih k => ih fun x y => Bool.rec (k (a :: x) y) (k x (a :: y)) (Nat.beq (Nat.mod (Nat.shiftRight a.1 j) 2) 1)) l
/-- Sorted by the bits `0, …, m − 1` of the small numbers -/
noncomputable def sortedBy (m : Nat) (l : List (Nat × Kind)) : (List (Nat × Kind) → Bool) → Bool := Nat.rec (fun k => k l) (fun j ih k => ih fun l => part j l fun x y => k (x ++ y)) m
noncomputable def sortedKinds (S : List Kind) (k : List Kind → Bool) : Bool := keyed S fun l => sortedBy 11 l fun l => k (l.map (·.2))

/-- **The quick check** -/
noncomputable def sameQuick (C T : Circuit) : Bool :=
  Nat.blt 0 C.den &&! Nat.blt 0 T.den &&! Nat.beq C.detectors.length T.detectors.length &&! Nat.beq C.observables.length T.observables.length &&!
    force (Nat.add C.detectors.length C.observables.length) fun q =>
      pass' q C.turns C.ops fun _ _ S => pass' q T.turns T.ops fun _ _ S' => sortedKinds S fun S => sortedKinds S' fun S' => (times T.den S).isPerm (times C.den S')

/-! ## Each function gives one value to its continuation -/

theorem put_eq (p e : Nat) (c : Kind) : ∃ y, ∀ k, put p e c k = k y := by
  induction c with
  | nil => exact ⟨_, fun _ => rfl⟩
  | cons a c ih =>
    obtain ⟨y, hy⟩ := ih
    cases h : Nat.beq a.2 e with
    | true => exact ⟨(a.1 + p, e) :: c, fun k => by
        show @Bool.rec (fun _ => Bool) (put p e c fun c => k (a :: c)) (force (Nat.add a.1 p) fun p => k ((p, e) :: c)) (Nat.beq a.2 e) = _
        rw [h, force_eq]; rfl⟩
    | false => exact ⟨a :: y, fun k => by
        show @Bool.rec (fun _ => Bool) (put p e c fun c => k (a :: c)) (force (Nat.add a.1 p) fun p => k ((p, e) :: c)) (Nat.beq a.2 e) = _
        rw [h]; exact hy _⟩
theorem kind_eq (q : Nat) (R : Nat → Nat) (X Z : Nat) (l : List Fault) : ∃ y, ∀ k, kind q R X Z l k = k y := by
  induction l with
  | nil => exact ⟨_, fun _ => rfl⟩
  | cons a l ih =>
    obtain ⟨y, hy⟩ := ih
    have step (k : Kind → Bool) : kind q R X Z (a :: l) k = @Bool.rec (fun _ => Bool) (put a.p (effect q R X Z a) y k) (k y) (Nat.beq (effect q R X Z a) 0) := by
      show (kind q R X Z l fun c => force (effect q R X Z a) fun e => @Bool.rec (fun _ => Bool) (put a.p e c k) (k c) (Nat.beq e 0)) = _
      rw [hy, force_eq]
    cases h : Nat.beq (effect q R X Z a) 0 with
    | true => exact ⟨y, fun k => by rw [step, h]⟩
    | false =>
      obtain ⟨z, hz⟩ := put_eq a.p (effect q R X Z a) y
      exact ⟨z, fun k => by rw [step, h]; exact hz k⟩
theorem insert_eq {α : Type} (key : α → Nat) (c : α) (S : List α) : ∃ y, y.Perm (c :: S) ∧ ∀ k, Syndromes.insert key c S k = k y := by
  induction S with
  | nil => exact ⟨_, .refl _, fun _ => rfl⟩
  | cons d S ih =>
    obtain ⟨y, perm, hy⟩ := ih
    have step (k : List α → Bool) : Syndromes.insert key c (d :: S) k = @Bool.rec (fun _ => Bool) (Syndromes.insert key c S fun S => k (d :: S)) (k (c :: d :: S)) (Nat.ble (key c) (key d)) := rfl
    cases h : Nat.ble (key c) (key d) with
    | true => exact ⟨_, .refl _, fun k => by rw [step, h]⟩
    | false => exact ⟨d :: y, (perm.cons d).trans (.swap c d S), fun k => by rw [step, h]; exact hy _⟩

/-- **Both passes have the same list**, in another order. -/
theorem pass_eq (q : Nat) (R : Nat → Nat) (ops : List Op) : ∃ X Z S S', S'.Perm S ∧ (∀ k, pass q R ops k = k X Z S) ∧ ∀ k, pass' q R ops k = k X Z S' := by
  induction ops with
  | nil => exact ⟨0, 0, [], [], .refl _, fun _ => rfl, fun _ => rfl⟩
  | cons op ops ih =>
    obtain ⟨X, Z, S, S', perm, h, h'⟩ := ih
    have step (k : Nat → Nat → List Kind → Bool) : pass q R (op :: ops) k = before q R op X Z S k := h _
    have step' (k : Nat → Nat → List Kind → Bool) : pass' q R (op :: ops) k = before' q R op X Z S' k := h' _
    have quiet (all : ∀ k, before q R op X Z S k = force (bits q R X Z op) fun X' => force (phases q X Z op) fun Z' => k X' Z' S)
        (all' : ∀ k, before' q R op X Z S' k = force (bits q R X Z op) fun X' => force (phases q X Z op) fun Z' => k X' Z' S') :
        ∃ X Z S S', S'.Perm S ∧ (∀ k, pass q R (op :: ops) k = k X Z S) ∧ ∀ k, pass' q R (op :: ops) k = k X Z S' :=
      ⟨bits q R X Z op, phases q X Z op, S, S', perm, fun k => by rw [step, all, force_eq, force_eq], fun k => by rw [step', all', force_eq, force_eq]⟩
    cases op with
    | noise l =>
      obtain ⟨c, hc⟩ := kind_eq q R X Z l
      obtain ⟨y, sorted, hy⟩ := insert_eq top c S
      refine ⟨X, Z, y, c :: S', (perm.cons c).trans sorted.symm, fun k => ?_, fun k => ?_⟩
      · rw [step]; exact (hc _).trans (hy _)
      · rw [step']; exact hc _
    | _ => exact quiet (fun _ => rfl) fun _ => rfl

theorem keyed_eq (S : List Kind) : ∃ y, y.map (·.2) = S ∧ ∀ k, keyed S k = k y := by
  induction S with
  | nil => exact ⟨[], rfl, fun _ => rfl⟩
  | cons c S ih =>
    obtain ⟨y, same, hy⟩ := ih
    exact ⟨(small c, c) :: y, congrArg (c :: ·) same, fun k => by
      show (force (small c) fun x => keyed S fun l => k ((x, c) :: l)) = _
      rw [force_eq]; exact hy _⟩
theorem part_eq (j : Nat) (l : List (Nat × Kind)) : ∃ x y, (x ++ y).Perm l ∧ ∀ k, part j l k = k x y := by
  induction l with
  | nil => exact ⟨[], [], .refl _, fun _ => rfl⟩
  | cons a l ih =>
    obtain ⟨x, y, perm, h⟩ := ih
    have step (k : List (Nat × Kind) → List (Nat × Kind) → Bool) : part j (a :: l) k = @Bool.rec (fun _ => Bool) (k (a :: x) y) (k x (a :: y)) (Nat.beq (Nat.mod (Nat.shiftRight a.1 j) 2) 1) := h _
    cases h : Nat.beq (Nat.mod (Nat.shiftRight a.1 j) 2) 1 with
    | true => exact ⟨x, a :: y, List.perm_middle.trans (perm.cons a), fun k => by rw [step, h]⟩
    | false => exact ⟨a :: x, y, perm.cons a, fun k => by rw [step, h]⟩
theorem sortedBy_eq (l : List (Nat × Kind)) : ∀ m, ∃ y, y.Perm l ∧ ∀ k, sortedBy m l k = k y
  | 0 => ⟨l, .refl _, fun _ => rfl⟩
  | m + 1 => by
    obtain ⟨y, perm, hy⟩ := sortedBy_eq l m
    obtain ⟨u, v, perm', huv⟩ := part_eq m y
    exact ⟨u ++ v, perm'.trans perm, fun k => (hy _).trans (huv _)⟩
theorem sortedKinds_eq (S : List Kind) : ∃ y, y.Perm S ∧ ∀ k, sortedKinds S k = k y := by
  obtain ⟨l, same, hl⟩ := keyed_eq S
  obtain ⟨y, perm, hy⟩ := sortedBy_eq l 11
  exact ⟨y.map (·.2), same ▸ perm.map _, fun k => (hl _).trans (hy _)⟩

/-- **The quick check says the same.** -/
theorem sameQuick_right {C T : Circuit} (h : sameQuick C T = true) : sameLaw C T = true := by
  simp only [sameQuick, if_true', force_true] at h
  obtain ⟨h1, h2, h3, h4, h⟩ := h
  simp only [sameLaw, if_true', force_true]
  refine ⟨h1, h2, h3, h4, ?_⟩
  obtain ⟨X, Z, S, S', perm, e, e'⟩ := pass_eq (Nat.add C.detectors.length C.observables.length) C.turns C.ops
  obtain ⟨X₁, Z₁, S₁, S₁', perm₁, e₁, e₁'⟩ := pass_eq (Nat.add C.detectors.length C.observables.length) T.turns T.ops
  obtain ⟨y, hy, ey⟩ := sortedKinds_eq S'
  obtain ⟨y₁, hy₁, ey₁⟩ := sortedKinds_eq S₁'
  rw [e', e₁', ey, ey₁] at h
  rw [e, e₁]
  refine List.isPerm_iff.2 ?_
  exact (((hy.trans perm).map _).symm.trans (List.isPerm_iff.1 h)).trans ((hy₁.trans perm₁).map _)
end LerProof
