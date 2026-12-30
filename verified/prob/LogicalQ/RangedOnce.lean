import LogicalQ.RangeWeights
import LogicalQ.WeighsOnce
/-!
# The weights of all edges for every `p ≤ p₀`, in a large circuit

`Weighs.ranged` goes through all places of errors for each edge.  Here the kernel splits the edges into halves, again and again, as in `WeighsOnce`, and takes along only the errors with one of them.
It calculates each number once.  Edges that are equally likely ask the same question, and the kernel answers it once.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise
open Noise.Back (now now_is)
namespace Ranged
variable {den K : ℕ} {M : Shares}

/-- The sum of the list and the sum of all products of two of them, `(s, e)` -/
def sumsK : List ℕ → ℕ → ℕ → (ℕ → ℕ → Bool) → Bool
  | [], s, e, f => f s e
  | a :: l, s, e, f => now (e + a * s) fun e => now (s + a) fun s => sumsK l s e f

/-- `edge` for numbers that are calculated before -/
def edgeK (den K lo hi x y s e : ℕ) : Bool :=
  now (y - x) fun a => now ((s * den - 2 * e) ^ 2) fun r => now (2 * e * den ^ 2 * 128) fun q => now ((q + r - 1) / r - 128) fun z =>
  now (128 * a) fun u => now (128 * (y + x) - z * a) fun o => now (u + o) fun v => now (128 * s) fun g => now (g + (128 * den + z * s)) fun h =>
    Nat.blt 0 a && Nat.ble ((128 + z) * a) o && Nat.blt 0 s && Nat.ble s den && Nat.blt (2 * e) (s * den) && Nat.ble q ((128 + z) * r) &&
      decide ((lo : ℚ) ≤ K * (lnEnds u v).1) && decide (K * (lnEnds g h).2 ≤ (hi : ℚ))

theorem edge_is (i lo hi : ℕ) : edge den M K i lo hi =
    edgeK den K lo hi (Weighs.products den i M).1 (Weighs.products den i M).2 ((sharesAt M i).filter (0 < ·)).sum (pairs ((sharesAt M i).filter (0 < ·))) := by
  simp only [edge, edgeK, now_is]

/-- The shares of an edge that are not 0 -/
def someAt (M : Shares) (i : ℕ) : List ℕ := (sharesAt M i).filter (0 < ·)

theorem someAt_only {i m : ℕ} (hm : m.testBit i = true) : someAt (Weighs.only m M) i = someAt M i := by
  have row (r : List (ℕ × ℕ)) : ((r.filter fun a => !Nat.beq (a.1 &&& m) 0).map fun a => if a.1.testBit i then a.2 else 0).sum = (r.map fun a => if a.1.testBit i then a.2 else 0).sum := by
    induction r with
    | nil => rfl
    | cons a r ih =>
      rw [List.filter_cons]
      split
      · rw [List.map_cons, List.sum_cons, ih, List.map_cons, List.sum_cons]
      · rename_i h
        have none : a.1.testBit i = false := by
          have := congrArg (·.testBit i) (by simpa using h : a.1 &&& m = 0)
          simpa [hm] using this
        rw [ih, List.map_cons, List.sum_cons, none]; simp
  induction M with
  | nil => rfl
  | cons r M ih =>
    have step (r : List (ℕ × ℕ)) (M : Shares) : someAt (r :: M) i = if 0 < (r.map fun a => if a.1.testBit i then a.2 else 0).sum then (r.map fun a => if a.1.testBit i then a.2 else 0).sum :: someAt M i else someAt M i := by
      unfold someAt; rw [sharesAt, List.map_cons, ← sharesAt, List.filter_cons]; simp only [decide_eq_true_eq]
    rw [step, ← row, ← ih]
    unfold Weighs.only
    rw [List.map_cons, List.filter_cons]
    split
    · rw [step]
    · rename_i h
      rw [(by simpa using h : (r.filter fun a => !Nat.beq (a.1 &&& m) 0) = [])]; simp

theorem edge_only {i m : ℕ} (hm : m.testBit i = true) (lo hi : ℕ) : edge den (Weighs.only m M) K i lo hi = edge den M K i lo hi := by
  have h := someAt_only (M := M) hm
  unfold someAt at h
  rw [edge_is, edge_is, h, Weighs.products_only hm]

/-- What `(sumsK l s e f)` gives to `f` -/
theorem sumsK_is : ∀ (l : List ℕ) (s e : ℕ) (f : ℕ → ℕ → Bool), sumsK l s e f = f (s + l.sum) (e + pairs l + s * l.sum)
  | [], s, e, f => by simp [sumsK, pairs]
  | a :: l, s, e, f => by
    rw [sumsK, now_is, now_is, sumsK_is l, List.sum_cons, pairs]
    congr 1 <;> ring

/-- The edges `lo`, …, `lo + 2^d − 1`; `l` has the two numbers of each edge from `lo` on. -/
def rangedIn (den K : ℕ) : (d lo : ℕ) → Shares → List (ℕ × ℕ) → Bool
  | 0, lo, M, l => match l with
    | [] => true
    | a :: _ => now (Weighs.products den lo M).1 fun x => now (Weighs.products den lo M).2 fun y => now a.1 fun a1 => now a.2 fun a2 => sumsK (someAt M lo) 0 0 fun s e => edgeK den K a1 a2 x y s e
  | d + 1, lo, M, l => rangedIn den K d lo (Weighs.only ((2 ^ 2 ^ d - 1) <<< lo) M) (l.take (2 ^ d)) &&
      rangedIn den K d (lo + 2 ^ d) (Weighs.only ((2 ^ 2 ^ d - 1) <<< (lo + 2 ^ d)) M) (l.drop (2 ^ d))

theorem rangedIn_one (lo : ℕ) (a : ℕ × ℕ) (l : List (ℕ × ℕ)) : rangedIn den K 0 lo M (a :: l) = edge den M K lo a.1 a.2 := by
  have h : rangedIn den K 0 lo M (a :: l) = now (Weighs.products den lo M).1 fun x => now (Weighs.products den lo M).2 fun y => now a.1 fun a1 => now a.2 fun a2 =>
    sumsK (someAt M lo) 0 0 fun s e => edgeK den K a1 a2 x y s e := by rw [rangedIn]
  rw [h, now_is, now_is, now_is, now_is, sumsK_is, edge_is, Nat.zero_add, Nat.zero_add, Nat.zero_mul, Nat.add_zero, someAt]

theorem rangedIn_right : ∀ {d lo : ℕ} {M : Shares} {l : List (ℕ × ℕ)}, rangedIn den K d lo M l = true → ∀ i a, i < 2 ^ d → l[i]? = some a → edge den M K (lo + i) a.1 a.2 = true
  | 0, lo, M, l, h, i, a, hi, ha => by
    obtain rfl : i = 0 := by simpa using hi
    cases l with
    | nil => cases ha
    | cons b l =>
      obtain rfl : b = a := by simpa using ha
      rw [Nat.add_zero, ← rangedIn_one lo b l]; exact h
  | d + 1, lo, M, l, h, i, a, hi, ha => by
    have inside (from' j : ℕ) (hj : j < 2 ^ d) : ((2 ^ 2 ^ d - 1) <<< from').testBit (from' + j) = true := by
      rw [Nat.testBit_shiftLeft, Nat.testBit_two_pow_sub_one]; simp [hj]
    rw [rangedIn, Bool.and_eq_true] at h
    rw [pow_succ] at hi
    by_cases low : i < 2 ^ d
    · have := rangedIn_right h.1 i a low (by rw [List.getElem?_take, if_pos low, ha])
      rwa [edge_only (inside _ _ low)] at this
    · have := rangedIn_right h.2 (i - 2 ^ d) a (by omega) (by rw [List.getElem?_drop, show 2 ^ d + (i - 2 ^ d) = i by omega, ha])
      rwa [edge_only (inside _ _ (by omega)), show lo + 2 ^ d + (i - 2 ^ d) = lo + i by omega] at this
end Ranged

/-- **All edges for every `p ≤ p₀`**, for at most `2^d` edges -/
theorem Weighs.ranged_once {den K : ℕ} {M : Shares} (d : ℕ) {l : List (ℕ × ℕ)} (h : (Nat.ble l.length (2 ^ d) && Ranged.rangedIn den K d 0 M l) = true) : Weighs.ranged den M K l = true := by
  rw [Bool.and_eq_true, Nat.ble_eq] at h
  refine List.all_eq_true.2 fun e he => ?_
  obtain ⟨a, i⟩ := e
  have hi := List.mem_zipIdx_iff_getElem?.1 he
  have := Ranged.rangedIn_right h.2 i a ((List.getElem?_eq_some_iff.1 hi).1.trans_le h.1) hi
  rwa [Nat.zero_add] at this
end LogicalQ
