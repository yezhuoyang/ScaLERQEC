import LerProof.Prob
/-!
# Independent marks

The bounds from above only need that a set of marks occurs with at most the product of their prices (`Circuit.Coupling`).
A bound from below, and the bound that counts a tie only once, need the probabilities themselves.  They hold for noise in
which each mark occurs independently of all others, mark `i` with probability `π i`.

`Product E π` says this about an expected value `E`, by what it does to a function that looks at one mark and at the others
separately (`indep`).  Detector error models are of this kind (`Product.ofEx`), and `SoundLaw` shows it for circuits in which
each noisy operation flips one mark.  All that is used later follows from the five rules of the structure:

* `Product.exactly`: the marks of a list `L` are exactly those of a pattern with the product of `π i` over the marks of the
  pattern and of `1 - π i` over the others, independently of what happens outside of `L`;
* `Product.ofEx`: the expected value `Ex` of a detector error model obeys the rules.  (That the rules determine `E` on
  quantities that look at finitely many marks follows from `Product.exactly` and the linearity; this is not stated as a
  theorem.)
-/
namespace LerProof
open DecoderProof

/-- `E` is the expected value if each mark occurs independently, mark `i` with probability `π i`: it is monotone and linear,
and a quantity `G` that does not look at mark `i` is independent of it. -/
structure Product (E : (Choice → Rat) → Rat) (π : Nat → Rat) : Prop where
  mono : ∀ {f g : Choice → Rat}, (∀ y, f y ≤ g y) → E f ≤ E g
  add : ∀ f g : Choice → Rat, E (fun y => f y + g y) = E f + E g
  mul : ∀ (c : Rat) (f : Choice → Rat), E (fun y => c * f y) = c * E f
  one : E (fun _ => 1) = 1
  indep : ∀ (i : Nat) (G : Choice → Rat), (∀ y b, G (put y i b) = G y) → E (fun y => if y i then G y else 0) = π i * E G

namespace Product
variable {E : (Choice → Rat) → Rat} {π : Nat → Rat} (h : Product E π)
include h

/-- The expected value of a constant. -/
theorem const (c : Rat) : E (fun _ => c) = c := by
  have := h.mul c fun _ => 1
  rw [h.one] at this
  simpa only [Rat.mul_one] using this

theorem zero : E (fun _ => 0) = 0 := h.const 0

theorem nonneg {f : Choice → Rat} (hf : ∀ y, 0 ≤ f y) : 0 ≤ E f := h.zero ▸ h.mono hf

/-- The expected value of a difference. -/
theorem sub (f g : Choice → Rat) : E (fun y => f y - g y) = E f - E g := by
  have := h.add (fun y => f y - g y) g
  rw [show (fun y => f y - g y + g y) = f from funext fun y => by grind] at this
  grind

/-- The expected value of a sum. -/
theorem sum {α : Type} (l : List α) (f : α → Choice → Rat) :
    E (fun y => rsum l fun a => f a y) = rsum l fun a => E (f a) := by
  induction l with
  | nil => exact h.zero
  | cons a l ih => simp only [rsum_cons, h.add, ih]

/-- The probability of a mark is the expected value of its indicator. -/
theorem prob_eq (i : Nat) : π i = E fun y => if y i then 1 else 0 := by
  rw [h.indep i (fun _ => 1) fun _ _ => rfl, h.one, Rat.mul_one]

theorem prob_nonneg (i : Nat) : 0 ≤ π i := by
  rw [h.prob_eq]; exact h.nonneg fun y => by show (0 : Rat) ≤ if y i then 1 else 0; split <;> decide

theorem prob_le_one (i : Nat) : π i ≤ 1 := by
  have := h.mono (f := fun y => if y i then 1 else 0) (g := fun _ => 1) fun y => by show (if y i then 1 else 0) ≤ (1 : Rat); split <;> decide
  rwa [← h.prob_eq, h.one] at this

/-- Mark `i` is as the bit `b` says, with its probability or with the rest, independently of a quantity that does not look
at it. -/
theorem single (i : Nat) (b : Bool) {G : Choice → Rat} (hG : ∀ y c, G (put y i c) = G y) :
    E (fun y => if y i = b then G y else 0) = (if b then π i else 1 - π i) * E G := by
  cases b with
  | true => simpa using h.indep i G hG
  | false =>
    have split : (fun y : Choice => if y i = false then G y else 0) = fun y => G y - if y i then G y else 0 :=
      funext fun y => by cases y i <;> simp <;> grind
    rw [split, h.sub, h.indep i G hG]
    simp only [Bool.false_eq_true, if_false]; grind

/-- **The marks of a list are exactly those of a pattern.**  The pattern `a` says for each mark of the list `L` whether it
occurs.  This has the probability that is the product over the list, and it is independent of a quantity `G` that does not
look at the marks of the list. -/
theorem exactly {L : List Nat} (nodup : L.Nodup) (a : Choice) {G : Choice → Rat} (hG : ∀ i ∈ L, ∀ y c, G (put y i c) = G y) :
    E (fun y => ind (∀ i ∈ L, y i = a i) * G y) = wgt (fun i => if a i then π i else 1 - π i) L * E G := by
  induction L with
  | nil =>
    have : (fun y : Choice => ind (∀ i ∈ ([] : List Nat), y i = a i) * G y) = G :=
      funext fun y => by rw [ind_true (by simp), Rat.one_mul]
    rw [this, wgt, Rat.one_mul]
  | cons j L ih =>
    obtain ⟨hj, nodup⟩ := List.nodup_cons.1 nodup
    have split : (fun y : Choice => ind (∀ i ∈ j :: L, y i = a i) * G y)
        = fun y => if y j = a j then ind (∀ i ∈ L, y i = a i) * G y else 0 := funext fun y => by
      by_cases e : y j = a j
      · rw [if_pos e]; congr 2; simp [e]
      · rw [if_neg e, ind_false (fun all => e (all j (by simp))), Rat.zero_mul]
    have free (y : Choice) (c : Bool) :
        ind (∀ i ∈ L, put y j c i = a i) * G (put y j c) = ind (∀ i ∈ L, y i = a i) * G y := by
      rw [hG j (by simp)]; congr 2; apply propext
      constructor <;> intro all i hi <;> have ne : i ≠ j := (fun e => hj (e ▸ hi)) <;> have := all i hi <;>
        simpa [put, ne] using this
    rw [split, h.single j (a j) free, ih nodup fun i hi => hG i (by simp [hi]), wgt, Rat.mul_assoc]

end Product

/-- The product law of `Prob`, where the probabilities are listed. -/
theorem Product.ofEx {ps : List Rat} (law : Law ps) : Product (Ex ps) fun i => ps.getD i 0 where
  mono := Ex_mono law
  add := Ex_add ps
  mul := Ex_mul ps
  one := Ex_const ps 1
  indep := Ex_indep ps

end LerProof
