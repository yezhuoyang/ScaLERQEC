import LerProof.Check
import LerProof.Bare
/-!
# Fast forms of common functions

These functions are written with bare recursors, see `Bare`.
-/
namespace LerProof
open DecoderProof

section
variable {α : Type}

/-- The same as `List.any`. -/
noncomputable def anyOf (p : α → Bool) (l : List α) : Bool := List.rec false (fun a _ ih => if! (p a) then true else ih) l

theorem anyOf_eq (p : α → Bool) (l : List α) : anyOf p l = l.any p := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.any_cons, ← ih]; change (if! (p a) then true else (anyOf p l) : Bool) = _; cases p a <;> rfl

end

/-- A table of numbers, stored as a search tree with the entries at its leaves.  Entry `i` is on the right side of
`node k l r` if `k ≤ i`. -/
inductive Bin where
  | leaf (a : Nat)
  | node (k : Nat) (l r : Bin)

namespace Bin

/-- Entry `i`.  Numbers beyond the last entry give the last entry. -/
noncomputable def get (t : Bin) (i : Nat) : Nat := Bin.rec (fun a => a) (fun k _ _ l r => if! (Nat.ble k i) then r else l) t

/-- The entries are numbered `lo … hi - 1`. -/
noncomputable def fills (t : Bin) : Nat → Nat → Bool :=
  Bin.rec (fun _ lo hi => Nat.beq (Nat.succ lo) hi) (fun k _ _ l r lo hi => if! (l lo k) then (r k hi) else false) t

noncomputable def sum (t : Bin) : Nat := Bin.rec (fun a => a) (fun _ _ _ l r => Nat.add l r) t

end Bin

namespace Tree
variable {α : Type} [Inhabited α]

/-- The tree `s` is the part of `t` with the entries `lo … hi - 1`.  With this, the entries of a large table can be read off one
after the other, without a search for each of them. -/
def Within (t : Tree α) (lo hi : Nat) (s : Tree α) : Prop := s.fills lo hi = true ∧ ∀ i, lo ≤ i → i < hi → t.get i = s.get i

variable {t l r : Tree α} {lo hi k : Nat} {a : α}

theorem Within.root (h : t.fills lo hi = true) : t.Within lo hi t := ⟨h, fun _ _ _ => rfl⟩

omit [Inhabited α] in
private theorem fills_node (l r : Tree α) (k : Nat) (a : α) (lo hi : Nat) :
    (node l k a r).fills lo hi = (l.fills lo k && r.fills (k + 1) hi) := by
  change cond (l.fills lo k) (r.fills (k + 1) hi) false = _
  cases l.fills lo k <;> rfl

omit [Inhabited α] in
private theorem fills_le {t : Tree α} {lo hi : Nat} (h : t.fills lo hi = true) : lo ≤ hi := by
  induction t generalizing lo hi with
  | leaf => exact Nat.le_of_eq (Nat.eq_of_beq_eq_true h)
  | node l k a r il ir =>
    rw [fills_node, Bool.and_eq_true] at h
    have := il h.1; have := ir h.2; omega

private theorem get_node (l r : Tree α) (k : Nat) (a : α) (i : Nat) :
    (node l k a r).get i = if i = k then a else if i < k then l.get i else r.get i := by
  change cond (Nat.beq i k) a (cond (Nat.blt i k) (l.get i) (r.get i)) = _
  rw [Bool.cond_eq_ite, Bool.cond_eq_ite]
  simp only [Nat.beq_eq, Nat.blt_eq]

theorem Within.left (h : t.Within lo hi (node l k a r)) : t.Within lo k l := by
  obtain ⟨f, e⟩ := h
  rw [fills_node, Bool.and_eq_true] at f
  have := fills_le f.2
  exact ⟨f.1, fun i h₁ h₂ => by rw [e i h₁ (by omega), get_node, if_neg (by omega), if_pos h₂]⟩

theorem Within.right (h : t.Within lo hi (node l k a r)) : t.Within (Nat.succ k) hi r := by
  obtain ⟨f, e⟩ := h
  rw [fills_node, Bool.and_eq_true] at f
  have := fills_le f.1
  exact ⟨f.2, fun i h₁ h₂ => by rw [e i (by omega) h₂, get_node, if_neg (by omega), if_neg (by omega)]⟩

theorem Within.entry (h : t.Within lo hi (node l k a r)) : t.get k = a := by
  obtain ⟨f, e⟩ := h
  rw [fills_node, Bool.and_eq_true] at f
  have := fills_le f.1
  have := fills_le f.2
  rw [e k (by omega) (by omega), get_node, if_pos rfl]

end Tree
end LerProof
