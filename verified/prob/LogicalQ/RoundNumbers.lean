import LogicalQ.Polys
import LogicalQ.FarGroups
/-!
# The numbers of both ends, for several rounds

The sums of `StepsRounds.lean` as polynomials in `u = p/parts`, so the kernel can compare them with the ends of the theorem.  An error on a qubit has the probability `x·u`.
-/
namespace LogicalQ.Layers
open Finset Far

/-- The whole numbers `c` as a polynomial. -/
def whole (c : List ℕ) : List ℤ := c.map Int.ofNat
theorem whole_sum (u : ℝ) (c : List ℕ) (n : ℕ) (h : c.length = n) : ∑ h ∈ range n, (c.getD h 0 : ℝ) * u ^ h = poly (whole c) u := by
  subst h
  rw [← poly_sum, whole, List.length_map]
  refine sum_congr rfl fun h _ => ?_
  congr 1
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map]
  cases c[h]? <;> simp

/-- One `z`: `c` without `(x·u)³` for each of the `threes` families, for `15·six + 18·threes` times `(x·u)⁴`. -/
def firstP (c : List ℕ) (six threes x : ℕ) : List ℤ := addP (whole c) (addP (powP ((15 * six + 18 * threes) * x ^ 4) 4) (powP (-(threes * x ^ 3)) 3))
theorem first_sum (c : List ℕ) (six threes x : ℕ) (u : ℝ) :
    poly (whole c) u + six * (15 * (x * u) ^ 4) + threes * (18 * (x * u) ^ 4 - (x * u) ^ 3) = poly (firstP c six threes x) u := by
  rw [firstP, poly_add, poly_add, poly_pow, poly_pow]; push_cast; ring

/-- `(a + b·u)^n` -/
def lineP (a b : ℤ) : ℕ → List ℤ
  | 0 => [1]
  | n + 1 => mulP [a, b] (lineP a b n)
theorem poly_line (a b : ℤ) (u : ℝ) : ∀ n : ℕ, poly (lineP a b n) u = (a + b * u) ^ n
  | 0 => by simp [lineP, poly]
  | n + 1 => by rw [lineP, poly_mul, poly_line a b u n, pow_succ']; simp only [poly]; ring

/-- `share` for `p = x·u` -/
def shareP (R H x : ℕ) (k : ℕ × ℕ × ℕ × ℕ) : List ℤ :=
  scaleP ((k.1 - 1 : ℕ) : ℤ) (mulP (mulP (powP (x ^ 3) 3) (lineP 1 (-x) (3 * k.1 - 3)))
    [1, -(k.2.1 * x), -(k.2.2.1 * x ^ 2), -((k.2.2.2 + (R - 1 : ℕ) * H) * x ^ 3)])
theorem share_poly (R H x : ℕ) (k : ℕ × ℕ × ℕ × ℕ) (u : ℝ) : share R H (x * u) k = poly (shareP R H x k) u := by
  rw [shareP, poly_scale, poly_mul, poly_mul, poly_pow, poly_line, share]; simp only [poly]; push_cast; ring

/-- The sum over all families of one round, with `m` kinds, for `R` rounds. -/
def aloneP (R H x : ℕ) (kind : ℕ → ℕ × ℕ × ℕ × ℕ) (ks : List ℕ) (m : ℕ) : List ℤ :=
  scaleP R ((List.range m).foldr (fun i l => addP (scaleP (ks.count i) (shareP R H x (kind i))) l) [])

theorem sum_kinds_of (f : ℕ → ℝ) (m : ℕ) : ∀ {ks : List ℕ}, (∀ k ∈ ks, k < m) → (ks.map f).sum = ∑ i ∈ range m, (ks.count i : ℝ) * f i := fun {ks} => by
  induction ks with
  | nil => intro _; simp
  | cons k ks ih =>
    intro h
    simp only [List.mem_cons, forall_eq_or_imp] at h
    rw [List.map_cons, List.sum_cons, ih h.2]
    have : ∀ i ∈ range m, ((k :: ks).count i : ℝ) * f i = (if k = i then f i else 0) + ks.count i * f i := fun i _ => by
      rw [List.count_cons]; by_cases e : k = i <;> simp [e]; ring
    rw [sum_congr rfl this, sum_add_distrib, sum_ite_eq, if_pos (mem_range.2 h.1)]

theorem poly_fold (g : ℕ → List ℤ) (u : ℝ) (l : List ℕ) : poly (l.foldr (fun i s => addP (g i) s) []) u = (l.map fun i => poly (g i) u).sum := by
  induction l with
  | nil => rfl
  | cons i l ih => rw [List.foldr_cons, poly_add, ih, List.map_cons, List.sum_cons]

theorem alone_sum {R H x m : ℕ} {kind : ℕ → ℕ × ℕ × ℕ × ℕ} {ks : List ℕ} (few : (ks.all fun k => Nat.blt k m) = true) (u : ℝ) :
    (R : ℝ) * (ks.map fun k => share R H (x * u) (kind k)).sum = poly (aloneP R H x kind ks m) u := by
  rw [aloneP, poly_scale, poly_fold, sum_kinds_of _ m fun k hk => Nat.blt_eq.mp (List.all_eq_true.1 few k hk), Int.cast_natCast]
  congr 1
  rw [← List.sum_toFinset _ (List.nodup_range (n := m)), List.toFinset_range]
  refine sum_congr rfl fun i _ => ?_
  rw [poly_scale, share_poly, Int.cast_natCast]
end LogicalQ.Layers
