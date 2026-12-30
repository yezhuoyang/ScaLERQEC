import LogicalQ.PieceCount
import Mathlib.Logic.Equiv.Fintype
/-!
# The same graph with other names

If a code looks the same for X and for Z, up to the names of its qubits and checks, then the search of one graph also counts the sets of the other one.  `renamed` is what the kernel
checks: the error `q` of the new graph is the error `π q` of the old one, and the check `i` is the check `σ i`.  The logical operators do not have to be the same: those that an error
of the new graph changes follow from all that it flips in the old one, with `t i` for the bit `i`.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Layers
open Finset
variable {n K m : ℕ}

def renamed (n K m : ℕ) (col col' π σ t : ℕ → ℕ) : Bool :=
  (List.range n).all (fun q => Nat.blt (π q) n && ((List.range q).all (fun q' => !Nat.beq (π q') (π q)) &&
    ((List.range m).all (fun i => (col' q).testBit (K + i) == (col (π q)).testBit (K + σ i)) &&
      (List.range K).all fun j => (col' q).testBit j == ((List.range (K + m)).foldr (fun i s => (if (col (π q)).testBit i then t i else 0) ^^^ s) 0).testBit j))) &&
  ((List.range m).all (fun i => Nat.blt (σ i) m) && (List.range m).all fun j => (List.range m).any fun i => Nat.beq (σ i) j)

theorem fold_xor (col : ℕ) (t : ℕ → ℕ) (j : ℕ) : ∀ L : List ℕ, ((L.foldr (fun i s => (if col.testBit i then t i else 0) ^^^ s) 0).testBit j = true ↔
    (L.map fun i => (if col.testBit i then 1 else 0 : ZMod 2) * if (t i).testBit j then 1 else 0).sum ≠ 0)
  | [] => by simp
  | i :: L => by
    rw [List.foldr_cons, Nat.testBit_xor, List.map_cons, List.sum_cons, bit_xor, ← fold_xor col t j L]
    cases col.testBit i <;> cases h : (t i).testBit j <;> cases (L.foldr (fun i s => (if col.testBit i then t i else 0) ^^^ s) 0).testBit j <;> simp [h]

variable {col col' π σ t : ℕ → ℕ}

open Classical in
/-- **The new graph has at most as many sets of each class.** -/
theorem counts_renamed (h : renamed n K m col col' π σ t = true) (c : ℕ × Bool) :
    #(univ.filter fun z : Bits n => Piece (act (lights K m col')) z ∧ InClass K col' c z) ≤ #(univ.filter fun z : Bits n => Piece (act (lights K m col)) z ∧ InClass K col c z) := by
  simp only [renamed, Bool.and_eq_true, List.all_eq_true, List.mem_range, Nat.blt_eq, List.any_eq_true, Nat.beq_eq, beq_iff_eq, Bool.not_eq_true'] at h
  obtain ⟨h1, h2, h3⟩ := h
  have inj : Function.Injective fun q : Fin n => (⟨π q, (h1 q q.isLt).1⟩ : Fin n) := fun q q' e => by
    have e : π q = π q' := congrArg Fin.val e
    by_contra ne
    rcases Nat.lt_or_gt_of_ne (fun x => ne (Fin.ext x)) with lt | lt
    · have := (h1 q' q'.isLt).2.1 q lt; rw [e] at this; simp at this
    · have := (h1 q q.isLt).2.1 q' lt; rw [e] at this; simp at this
  let e : Fin n ≃ Fin n := Equiv.ofBijective _ (Finite.injective_iff_bijective.1 inj)
  have he : ∀ q, (e q).val = π q := fun q => rfl
  -- what a set flips in the old graph, bit by bit
  have old : ∀ (z : Bits n) (f : ℕ → Prop) [DecidablePred f], ∑ q, z (e.symm q) * (if f (col q) then 1 else 0 : ZMod 2) = ∑ q, z q * if f (col (π q)) then 1 else 0 := fun z f _ => by
    rw [← Equiv.sum_comp e]
    exact sum_congr rfl fun q _ => by rw [Equiv.symm_apply_apply, he]
  have checks : ∀ (z : Bits n) (i : Fin m), act (lights K m col) (fun q => z (e.symm q)) ⟨σ i, h2 i i.isLt⟩ = act (lights K m col') z i := fun z i => by
    show ∑ q, z (e.symm q) * (if (col q).testBit (K + σ i) then 1 else 0 : ZMod 2) = ∑ q, z q * if (col' q).testBit (K + i) then 1 else 0
    rw [old z fun x => x.testBit (K + σ i) = true]
    exact sum_congr rfl fun q _ => by rw [(h1 q q.isLt).2.2.1 i i.isLt]
  have closed : ∀ z : Bits n, act (lights K m col) (fun q => z (e.symm q)) = 0 ↔ act (lights K m col') z = 0 := fun z => by
    refine ⟨fun x => funext fun i => ?_, fun x => funext fun j => ?_⟩
    · rw [← checks, x]; rfl
    · obtain ⟨i, hi, e'⟩ := h3 j j.isLt
      have := checks z ⟨i, hi⟩
      rw [x] at this
      rw [show j = ⟨σ i, h2 i hi⟩ from Fin.ext e'.symm]
      exact this
  have values : ∀ z : Bits n, act (lights K m col') z = 0 → act (changes K col) (fun q => z (e.symm q)) = 0 → act (changes K col') z = 0 := fun z x y => by
    funext j
    have x := (closed z).2 x
    have bit : ∀ i ∈ range (K + m), ∑ q, z q * (if (col (π q)).testBit i then 1 else 0 : ZMod 2) = 0 := fun i hi => by
      rw [← old z fun x => x.testBit i = true]
      by_cases k : i < K
      · exact congrFun y ⟨i, k⟩
      · have := congrFun x ⟨i - K, by have := mem_range.1 hi; omega⟩
        simpa only [act, lights, AddMonoidHom.coe_mk, ZeroHom.coe_mk, show K + (i - K) = i by omega] using this
    have own : ∀ q : Fin n, (if (col' q).testBit j then 1 else 0 : ZMod 2) = ∑ i ∈ range (K + m), (if (col (π q)).testBit i then 1 else 0) * if (t i).testBit j then 1 else 0 := fun q => by
      have f := fold_xor (col (π q)) t j (List.range (K + m))
      rw [← (h1 q q.isLt).2.2.2 j j.isLt] at f
      rw [← List.toFinset_range, List.sum_toFinset _ List.nodup_range]
      have two : ∀ a : ZMod 2, a ≠ 0 → a = 1 := by decide
      split
      · rename_i b; exact (two _ (f.1 b)).symm
      · rename_i b; exact (not_not.1 fun x => b (f.2 x)).symm
    show ∑ q, z q * (if (col' q).testBit j then 1 else 0 : ZMod 2) = 0
    simp only [own, mul_sum]
    rw [sum_comm]
    refine sum_eq_zero fun i hi => ?_
    simp only [← mul_assoc, ← sum_mul]
    rw [bit i hi, zero_mul]
  refine card_le_card_of_injOn (fun z q => z (e.symm q)) (fun z hz => ?_) fun z _ z' _ x => funext fun q => ?_
  · rw [mem_coe, mem_filter] at hz ⊢
    obtain ⟨-, piece, size, change⟩ := hz
    refine ⟨mem_univ _, ⟨(closed z).2 piece.closed, fun x => piece.some (funext fun q => ?_), fun w part zero => ?_⟩, ?_, fun flag x => change flag (values z piece.closed x)⟩
    · have := congrFun x (e q); simpa using this
    · have back : (fun q => (fun q => w (e q)) (e.symm q)) = w := funext fun q => by simp
      have := piece.one (fun q => w (e q)) (fun q ne => by have := part (e q) ne; simpa using this) ((closed _).1 (by rw [back]; exact zero))
      rcases this with x | x
      · left; rw [← back, x]; rfl
      · right; rw [← back, x]
    · rw [← size, wt, wt]
      refine card_bij (fun q _ => e.symm q) (fun q hq => by simpa using hq) (fun q _ q' _ x => e.symm.injective x) fun q hq => ⟨e q, by simpa using hq, by simp⟩
  · have := congrFun x (e q); simpa using this
end LogicalQ.Layers
