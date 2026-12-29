import LogicalQ.MeasureAll
import LogicalQ.OneLayer
/-!
# From the operators of a code to its circuit with noise, for every code

A code in `library/` has its operators as functions of the qubits (`Pauli`), a program has them as bits (`Word`), and a circuit with noise as products of factors (`Product`).  Here are the
translations, for every number of qubits.

* `Pauli.word`: the same operator as a word (`word_pauli`)
* `places_word`: a Z on the qubit `q` flips the value of the word if and only if the word has an X or a Y there.
* `good_words`: the checks and the operators X̄ of a code of this kind are as `OneLayer.ends` needs them.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Finset ScalerCore.Clifford
variable {n : ℕ}

/-- The numbers of the places where `f` is not 0, as bits -/
def bitsOn (f : Fin n → ZMod 2) : BitVec n := .ofNatLT (Nat.ofBits fun q => decide (f q ≠ 0)) (Nat.ofBits_lt_two_pow _)
/-- The same operator as a word -/
def Pauli.word (P : Pauli n) : Word n := ⟨P.a, bitsOn P.x, bitsOn P.z⟩

theorem bits_on (f : Fin n → ZMod 2) : bits (bitsOn f) = f := funext fun q => by
  have two : ∀ a : ZMod 2, (if decide (a ≠ 0) = true then (1 : ZMod 2) else 0) = a := by decide
  rw [bits, bitsOn, BitVec.toNat_ofNatLT, Nat.testBit_ofBits_lt _ _ q.isLt]
  exact two _
theorem word_pauli (P : Pauli n) : P.word.pauli = P := by rw [Word.pauli, Pauli.word, bits_on, bits_on]

namespace Word
theorem bit_x (w : Word n) (q : Fin n) : w.x.toNat.testBit q = decide (w.pauli.x q ≠ 0) := by
  show _ = decide (bits w.x q ≠ 0); rw [bits]; cases w.x.toNat.testBit q <;> simp
theorem bit_z (w : Word n) (q : Fin n) : w.z.toNat.testBit q = decide (w.pauli.z q ≠ 0) := by
  show _ = decide (bits w.z q ≠ 0); rw [bits]; cases w.z.toNat.testBit q <;> simp

theorem factors_distinct (w : Word n) : Product.distinct w.factors = true := by
  rw [Product.distinct, factors_eq, List.map_map]
  exact decide_eq_true (by simpa [Function.comp_def] using List.nodup_range.filter _)
theorem factors_lt (w : Word n) : ∀ a ∈ w.factors, a.qubit < n := fun a h => by
  rw [factors_eq] at h; obtain ⟨q, m, rfl⟩ := List.mem_map.1 h; exact List.mem_range.1 (List.mem_filter.1 m).1
theorem factors_ne {w : Word n} {q : Fin n} (h : w.pauli.x q ≠ 0 ∨ w.pauli.z q ≠ 0) : w.factors ≠ [] := by
  rw [factors_eq]
  refine List.ne_nil_of_mem (List.mem_map.2 ⟨q, List.mem_filter.2 ⟨List.mem_range.2 q.isLt, ?_⟩, rfl⟩)
  rw [bit_x, bit_z]; simpa using h
/-- A product of X, or a product of Z, has no other sign than the one that is written. -/
theorem minus_of {w : Word n} (a : w.a = 0) (h : w.pauli.x = 0 ∨ w.pauli.z = 0) : w.minus = some false := by
  have none : (w.factors.filter fun f => f.x && f.z) = [] := by
    rw [List.filter_eq_nil_iff, factors_eq]
    intro f hf
    obtain ⟨q, m, rfl⟩ := List.mem_map.1 hf
    have q' := List.mem_range.1 (List.mem_filter.1 m).1
    have x := w.bit_x ⟨q, q'⟩; have z := w.bit_z ⟨q, q'⟩
    simp only at x z ⊢
    rw [x, z]; rcases h with h | h <;> simp [h]
  rw [minus_eq, none]; simp [a]
end Word

/-- What a frame flips, if it is a Z on the qubit `q` -/
theorem anti_ofZ : ∀ {l : List ℕ} (_ : l.Nodup) (x z : ℕ → Bool) (q : ℕ),
    Product.anti (l.map fun i => ⟨i, x i, z i⟩) (Frame.ofZ q) = (decide (q ∈ l) && x q)
  | [], _, x, z, q => by simp [Product.anti]
  | i :: l, h, x, z, q => by
    have ih := anti_ofZ (List.nodup_cons.1 h).2 x z q
    simp only [Product.anti, List.map_cons, List.foldr_cons] at ih ⊢
    rw [ih]
    have n := (List.nodup_cons.1 h).1
    by_cases e : q = i
    · subst e; simp [Frame.ofZ, only, Frame.zero_def, n]
    · simp [Frame.ofZ, only, Frame.zero_def, Ne.symm e, e]

/-- **A Z on the qubit `q` flips the value of the word** if and only if the word has an X or a Y there. -/
theorem places_word (w : Word n) : Noise.OneLayer.places n w.factors = univ.filter fun q => w.pauli.x q ≠ 0 := by
  ext q
  simp only [Noise.OneLayer.places, mem_filter, mem_univ, true_and]
  rw [Word.factors_eq, anti_ofZ (List.nodup_range.filter _), w.bit_x]
  simp only [List.mem_filter, List.mem_range, q.isLt, true_and, w.bit_x, Bool.and_eq_true, decide_eq_true_eq, Bool.or_eq_true]
  tauto

/-- **What the decoder gets** is the same for two sets of errors if and only if they flip the same checks. -/
theorem seen_iff {S : List Product} (T U : Finset (Fin n)) : Noise.OneLayer.seen S T = Noise.OneLayer.seen S U ↔ ∀ P ∈ S, Noise.OneLayer.turns T P = Noise.OneLayer.turns U P := by
  unfold Noise.OneLayer.seen
  constructor
  · intro h P hP
    obtain ⟨i, l, rfl⟩ := List.getElem_of_mem hP
    have := congrArg (Nat.testBit · i) h
    simpa [Nat.testBit_ofBits_lt _ _ l] using this
  · intro h; exact congrArg Nat.ofBits (funext fun i => h _ (List.getElem_mem _))

/-- Products of X have values together. -/
theorem together_x : ∀ {l : List (Word n)}, (∀ w ∈ l, w.pauli.z = 0) → Noise.together (l.map Word.factors) = true
  | [], _ => rfl
  | w :: l, h => by
    have plain (v : Word n) (hv : v.pauli.z = 0) : ∀ a ∈ v.factors, a.z = false := fun a ha => by
      rw [Word.factors_eq] at ha; obtain ⟨q, m, rfl⟩ := List.mem_map.1 ha
      have := v.bit_z ⟨q, List.mem_range.1 (List.mem_filter.1 m).1⟩
      simpa [hv] using this
    have none : ∀ P : Product, (∀ a ∈ P, a.z = false) → ∀ q, (Frame.ofProduct P).z q = false := fun P => by
      induction P with
      | nil => exact fun _ _ => rfl
      | cons a P ih =>
        intro h q
        have := ih (fun b hb => h b (List.mem_cons_of_mem _ hb)) q
        simp only [Frame.ofProduct, List.foldr_cons] at this ⊢
        have a0 := h a List.mem_cons_self
        have add (f g : Frame) : (f ^^^ g).z q = (f.z q ^^ g.z q) := rfl
        rw [add, this, Frame.ofFactor, add, a0]
        cases a.x <;> rfl
    have silent : ∀ (P Q : Product), (∀ a ∈ P, a.z = false) → (∀ a ∈ Q, a.z = false) → P.anti (Frame.ofProduct Q) = false := fun P Q hP hQ => by
      induction P with
      | nil => rfl
      | cons a P ih =>
        have := ih fun b hb => hP b (List.mem_cons_of_mem _ hb)
        simp only [Product.anti, List.foldr_cons] at this ⊢
        rw [this, none Q hQ, hP a List.mem_cons_self]; simp
    simp only [List.map_cons, Noise.together, Bool.and_eq_true, List.all_eq_true, List.mem_map]
    refine ⟨?_, together_x fun v hv => h v (List.mem_cons_of_mem _ hv)⟩
    rintro _ ⟨v, hv, rfl⟩
    rw [silent _ _ (plain w (h w List.mem_cons_self)) (plain v (h v (List.mem_cons_of_mem _ hv)))]; rfl

/-- **As `OneLayer.ends` needs them**: checks that are not 1, and logical operators that are products of X -/
theorem good_words {S X : List (Word n)} (some : ∀ w ∈ S, ∃ q, w.pauli.x q ≠ 0 ∨ w.pauli.z q ≠ 0) (x : ∀ w ∈ X, w.pauli.z = 0) (h : 0 < X.length) :
    Noise.OneLayer.Good n (S.map Word.factors) (X.map Word.factors) where
  physical P hP := by
    rw [← List.map_append] at hP; obtain ⟨w, -, rfl⟩ := List.mem_map.1 hP; exact ⟨w.factors_distinct, w.factors_lt⟩
  some P hP := by obtain ⟨w, hw, rfl⟩ := List.mem_map.1 hP; obtain ⟨q, hq⟩ := some w hw; exact Word.factors_ne hq
  together := together_x x
  logical := by rwa [List.length_map]
end LogicalQ
