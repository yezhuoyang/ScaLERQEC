import LogicalQ.WeighsFast
import LerProof.MaskOf
/-!
# The edges of a very large circuit

For the same checks as in `WeighsFast`.  The table `split` should come from `LerProof.masksOf`: the kernel is slow with many sets of edges above the number 63, see
`LerProof.MaskOf`.  Measured for 1749 places of errors and 342 edges: the weights need 19 s, and 1845 s with `Weighs.sharp_of` and sets that are written as numbers.

`Weighs.sharp` compares the weight of each edge with a logarithm.  Here the kernel first calculates how likely an edge is, as two numbers.  Edges that are equally likely
then ask the same question, and the kernel answers it once.  The errors are split into halves from the first edge to the last one, so an error is looked at a few times for
each of its edges, and not once for every eight edges of the circuit.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise.Back (now now_is)
namespace Weighs
variable {den k : ℕ} {M : Noise.Shares}

/-- `sharpIn`, but `rounded` gets numbers that are calculated before. -/
def onceIn (den k : ℕ) : (d lo : ℕ) → Noise.Shares → List ℕ → Bool
  | 0, lo, M, l => match l with
    | [] => true
    | a :: _ => now (products den lo M).1 fun x => now (products den lo M).2 fun y => now a fun a => now (y - x) fun n => now (2 * y) fun e => rounded k a n e
  | d + 1, lo, M, l => onceIn den k d lo (only ((2 ^ 2 ^ d - 1) <<< lo) M) (l.take (2 ^ d)) && onceIn den k d (lo + 2 ^ d) (only ((2 ^ 2 ^ d - 1) <<< (lo + 2 ^ d)) M) (l.drop (2 ^ d))

theorem onceIn_is : ∀ (d lo : ℕ) (M : Noise.Shares) (l : List ℕ), onceIn den k d lo M l = sharpIn den k d lo M l
  | 0, _, _, [] => rfl
  | 0, _, _, _ :: _ => rfl
  | d + 1, lo, M, l => by rw [onceIn, sharpIn, onceIn_is d, onceIn_is d]

/-- **All weights**, for at most `2^d` edges -/
theorem sharp_once (d : ℕ) {l : List ℕ} (h : (Nat.ble l.length (2 ^ d) && onceIn den k d 0 M l) = true) : sharp den M k l = true := by
  rw [Bool.and_eq_true, Nat.ble_eq, onceIn_is] at h
  refine List.all_eq_true.2 fun e he => ?_
  obtain ⟨a, i⟩ := e
  have hi := List.mem_zipIdx_iff_getElem?.1 he
  have := sharpIn_right h.2 i a ((List.getElem?_eq_some_iff.1 hi).1.trans_le h.1) hi
  rwa [Nat.zero_add] at this

/-- `quick`, where the errors with their edges are those that `split` gives, so there is no second table of them. -/
def once (w : Weighs) (den D b : ℕ) (W : Noise.Shares) : Bool :=
  let l := w.graph.map fun g => g.dets ||| g.obs <<< D
  (Nat.blt 0 den && l.all (Nat.blt · (2 ^ b))) && ((decide (W.length = w.split.length) && now (packed b l) fun E =>
    (W.zip w.split).all fun r => decide (r.1.length = r.2.length) && (r.1.zip r.2).all fun x => decide (pick b E 64 x.2 0 = some x.1.1)) &&
  (w.within W).all fun r => Nat.ble (2 * (r.map (·.2)).sum) den)
/-- **All edges.**  An edge flips less than `2^b`. -/
theorem fits_once {w : Weighs} {D : ℕ} (b : ℕ) {W : Noise.Shares} (h : w.once den D b W = true) : w.fits den D W (w.within W) = true := by
  refine fits_of b ?_
  simp only [once, Bool.and_eq_true] at h
  simp only [quick, Bool.and_eq_true, decide_true, and_true]
  exact h
end Weighs
end LogicalQ
