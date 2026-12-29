import LogicalQ.CurveLines
import LogicalQ.RateCalls
/-!
# Lines of a derivation about all `p`

The rules of `RateCalls.lean` with ends of the form `N₂·(p/S)²·(1 − p)ⁿ⁻² + … ≤ ℙ[ … ] ≤ the same + C·pᵐ`: one line for each way through the program, and their sum.  From the last line follows what
the assertion says at a point, `at p = 1/1000`, with numbers that the kernel calculates.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Signs

/-! ## The value at `p = a/b` -/

/-- `N₀·Sᴹ·aᵒ·cⁿ + N₁·Sᴹ⁻¹·a·cⁿ⁻¹ + …` -/
def raised (n S M a c : ℕ) : ℕ → List ℕ → ℕ
  | _, [] => 0
  | k, N :: Ns => N * S ^ (M - k) * a ^ k * c ^ (n - k) + raised n S M a c (k + 1) Ns
/-- For `p = a/b` the first number is not above the lower end, and the second one not below the upper end. -/
def around (n S M C : ℕ) (Ns : List ℕ) (a b : ℕ) (low high : ℕ × ℕ) : Bool :=
  let X := raised n S M a (b - a) 0 Ns
  decide (low.1 * (S ^ M * b ^ n) ≤ X * 10 ^ low.2) && decide ((X * b ^ (M + 1) + C * a ^ (M + 1) * (S ^ M * b ^ n)) * 10 ^ high.2 ≤ high.1 * (S ^ M * b ^ n * b ^ (M + 1)))

theorem raised_is {n S M a b c : ℕ} (hS : S ≠ 0) (hb : b ≠ 0) (hM : M ≤ n) : ∀ (Ns : List ℕ) (k : ℕ), k + Ns.length ≤ M + 1 →
    (raised n S M a c k Ns : ℝ) = (∑ i ∈ Finset.range Ns.length, (Ns.getD i 0 : ℝ) * ((a / b : ℝ) / S) ^ (k + i) * (c / b : ℝ) ^ (n - (k + i))) * (S ^ M * b ^ n)
  | [], k, _ => by simp [raised]
  | N :: Ns, k, h => by
    have S0 : (S : ℝ) ≠ 0 := by exact_mod_cast hS
    have b0 : (b : ℝ) ≠ 0 := by exact_mod_cast hb
    rw [List.length_cons] at h
    rw [raised, List.length_cons, Finset.sum_range_succ', add_mul]
    push_cast
    rw [raised_is hS hb hM Ns (k + 1) (by omega), add_comm]
    congr 1
    · congr 1
      exact Finset.sum_congr rfl fun i _ => by rw [show k + 1 + i = k + (i + 1) by omega]; simp
    · rw [List.getD_cons_zero, add_zero]
      have e1 : (S : ℝ) ^ M = S ^ (M - k) * S ^ k := by rw [← pow_add]; congr 1; omega
      have e2 : (b : ℝ) ^ n = b ^ (n - k) * b ^ k := by rw [← pow_add]; congr 1; omega
      rw [e1, e2, div_pow, div_pow, div_pow]
      field_simp
theorem raised_right {n S M a b : ℕ} (hS : S ≠ 0) (hb : b ≠ 0) (hab : a ≤ b) (hM : M ≤ n) (Ns : List ℕ) (len : Ns.length ≤ M + 1) :
    (raised n S M a (b - a) 0 Ns : ℝ) = (∑ i ∈ Finset.range Ns.length, (Ns.getD i 0 : ℝ) * ((a / b : ℝ) / S) ^ i * (1 - S * ((a / b : ℝ) / S)) ^ (n - i)) * (S ^ M * b ^ n) := by
  have S0 : (S : ℝ) ≠ 0 := by exact_mod_cast hS
  have b0 : (b : ℝ) ≠ 0 := by exact_mod_cast hb
  have e : (((b - a : ℕ) : ℝ)) / b = 1 - S * ((a / b : ℝ) / S) := by rw [mul_div_cancel₀ _ S0, Nat.cast_sub hab]; field_simp
  rw [raised_is hS hb hM Ns 0 (by omega), e]
  simp only [Nat.zero_add]

/-- **From the curve to a point** -/
theorem around_right {n S M C : ℕ} {Ns : List ℕ} {a b : ℕ} {low high : ℕ × ℕ} (h : around n S M C Ns a b low high = true) (hS : S ≠ 0) (hb : b ≠ 0) (hab : a ≤ b) (hM : M ≤ n) (len : Ns.length = M + 1)
    {V : Values} {p : Rate} (hp : p.at V = a / b) : (Rate.num low.1 low.2).at V ≤ (least n S p Ns).at V ∧ (most n S p Ns C (M + 1)).at V ≤ (Rate.num high.1 high.2).at V := by
  simp only [around, Bool.and_eq_true, decide_eq_true_eq] at h
  have S0 : (0 : ℝ) < S := by exact_mod_cast Nat.pos_of_ne_zero hS
  have b0 : (0 : ℝ) < b := by exact_mod_cast Nat.pos_of_ne_zero hb
  have X := raised_right hS hb hab hM Ns (by omega)
  obtain ⟨h1, h2⟩ := h
  have h1 : (low.1 : ℝ) * (S ^ M * b ^ n) ≤ raised n S M a (b - a) 0 Ns * 10 ^ low.2 := by exact_mod_cast h1
  have h2 : ((raised n S M a (b - a) 0 Ns : ℝ) * b ^ (M + 1) + C * a ^ (M + 1) * (S ^ M * b ^ n)) * 10 ^ high.2 ≤ high.1 * (S ^ M * b ^ n * b ^ (M + 1)) := by exact_mod_cast h2
  rw [least_at V hS p len, most_at V hS p len, hp, Digits.first, ← len]
  set Y := ∑ i ∈ Finset.range Ns.length, (Ns.getD i 0 : ℝ) * ((a / b : ℝ) / S) ^ i * (1 - S * ((a / b : ℝ) / S)) ^ (n - i)
  rw [X] at h1 h2
  have D : (0 : ℝ) < S ^ M * b ^ n := by positivity
  simp only [Rate.at]
  constructor
  · rw [div_le_iff₀ (by positivity)]
    nlinarith [h1, D]
  · rw [le_div_iff₀ (by positivity), len, div_pow]
    have E : (0 : ℝ) < b ^ (M + 1) := by positivity
    refine le_of_mul_le_mul_right ?_ (mul_pos D E)
    calc _ = (Y * (S ^ M * b ^ n) * b ^ (M + 1) + C * a ^ (M + 1) * (S ^ M * b ^ n)) * 10 ^ high.2 := by field_simp
      _ ≤ _ := h2
      _ = _ := by ring

end LogicalQ.Noise.Signs

namespace LogicalQ
open Noise Noise.Signs ScalerProb
namespace RateCalls
variable {m k n : ℕ} {e : RateCalls m k n} {reads : ℕ × List (List ℕ)} {last : List (List ℕ)} {c : Compared} {start : Bool → Start} {R : Deciding} {V : Values} {i : ℕ}

/-- **H-sum** for one way, about all `p`: the numbers `Ns` are those of the event in the table `U`. -/
theorem H_way_curve {way : Straight × ((ℕ → Bool) → Bool)} {U : Shares} {N S M C : ℕ} {tests : List LerProof.Factors.Test} {Ns : List ℕ} {p : Rate} (is : R.paths[i]? = some way)
    (h : ∀ x ψ, (start x).Of n ψ → e.chance reads last c start V x ψ way = meanOf U (p.at V / S) (fun v => if tests.all (·.at_ v) then 1 else 0) 0)
    (numbers : Coefficients U N S M tests Ns) (p0 : 0 ≤ p.at V) (p1 : p.at V < 1) {places : ℕ} (hU : U.length = places) (hS : S ≠ 0) (len : Ns.length = M + 1) (hC : places.choose (M + 1) = C) :
    e.fact reads last c start R V (.way i [(.ge, least places S p Ns), (.le, most places S p Ns C (M + 1))]) := by
  have S0 : (0 : ℝ) < S := by exact_mod_cast Nat.pos_of_ne_zero hS
  have both := numbers.ends (x := p.at V / S) (by positivity) (by rwa [mul_div_cancel₀ _ S0.ne'])
  rw [mul_div_cancel₀ _ S0.ne', hU, hC] at both
  refine ⟨way, is, fun x ψ hψ => ?_⟩
  rw [h x ψ hψ]
  refine List.forall_mem_cons.2 ⟨?_, List.forall_mem_cons.2 ⟨?_, List.forall_mem_nil _⟩⟩
  · show (least places S p Ns).at V ≤ _
    rw [least_at V hS p len]; exact both.1
  · show _ ≤ (most places S p Ns C (M + 1)).at V
    rw [most_at V hS p len]; exact both.2

theorem first_sum {places S M : ℕ} {x : ℝ} : ∀ (cs : List (List ℕ × ℕ)), (cs.map fun y => Digits.first places S M (y.1.getD · 0) x).sum = Digits.first places S M (fun k => (cs.map (·.1.getD k 0)).sum) x
  | [] => by simp [Digits.first]
  | y :: cs => by
    rw [List.map_cons, List.sum_cons, first_sum cs, Digits.first, Digits.first, Digits.first, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun k _ => by simp only [List.map_cons, List.sum_cons]; push_cast; ring

/-- **H-ways**, about all `p`: the numbers of the ways are added up. -/
theorem H_ways_curve (fine : ∀ x, R.Right n { recs := (start x).length }) (small : ∀ a ∈ c.operator, a.qubit < n) {places S M C : ℕ} {p : Rate} {cs : List (List ℕ × ℕ)} {Ls : List ℕ}
    (ways : ∀ x ∈ cs.zipIdx, e.fact reads last c start R V (.way x.2 [(.ge, least places S p x.1.1), (.le, most places S p x.1.1 x.1.2 (M + 1))])) (all : R.paths.length = cs.length)
    (sum : (cs.all fun y => y.1.length = M + 1) = true ∧ Ls = (List.range (M + 1)).map (fun k => (cs.map (·.1.getD k 0)).sum) ∧ C = (cs.map (·.2)).sum) (p0 : 0 ≤ p.at V) (hS : S ≠ 0) :
    e.fact reads last c start R V (.rate [(.ge, least places S p Ls), (.le, most places S p Ls C (M + 1))]) := by
  obtain ⟨lens, rfl, rfl⟩ := sum
  simp only [List.all_eq_true, decide_eq_true_eq] at lens
  have len : ((List.range (M + 1)).map fun k => (cs.map (·.1.getD k 0)).sum).length = M + 1 := by simp
  have curve : Digits.first places S M (((List.range (M + 1)).map fun k => (cs.map (·.1.getD k 0)).sum).getD · 0) (p.at V / S) = (cs.map fun y => Digits.first places S M (y.1.getD · 0) (p.at V / S)).sum := by
    rw [first_sum]
    exact Finset.sum_congr rfl fun k hk => by simp [List.getD_eq_getElem?_getD, Finset.mem_range.1 hk]
  have low : (cs.map fun y => (least places S p y.1).at V).sum = (cs.map fun y => Digits.first places S M (y.1.getD · 0) (p.at V / S)).sum :=
    congrArg List.sum (List.map_congr_left fun y hy => least_at V hS p (lens y hy))
  have high : (cs.map fun y => (most places S p y.1 y.2 (M + 1)).at V).sum = (cs.map fun y => Digits.first places S M (y.1.getD · 0) (p.at V / S)).sum + (cs.map (·.2)).sum * p.at V ^ (M + 1) := by
    rw [congrArg List.sum (List.map_congr_left fun y hy => most_at V hS p (lens y hy) y.2), List.sum_map_add, List.sum_map_mul_right, Nat.cast_list_sum, List.map_map]; rfl
  have pos : (0 : ℝ) ≤ (cs.map (·.2)).sum * p.at V ^ (M + 1) := by positivity
  refine H_ways_lines fine small (rs := cs.map fun y => (least places S p y.1, most places S p y.1 y.2 (M + 1))) (by simpa using all) (fun x hx => ?_) ?_
  · rw [List.zipIdx_map] at hx
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    exact ways y hy
  · simp only [List.map_map, Function.comp_def, low, high]
    refine List.forall_mem_cons.2 ⟨?_, List.forall_mem_cons.2 ⟨?_, List.forall_mem_nil _⟩⟩
    · simp only [Sign.Holds, least_at V hS p len, curve]; constructor <;> linarith
    · simp only [Sign.Holds, most_at V hS p len, curve]; constructor <;> linarith

theorem runFrom_part (name : String) (range : List (List Rate)) (ends : List (Sign × Rate)) (z : ℕ) (x : ℕ × List (List ℕ)) : ∀ (t : Calls) (names : List String) (before : Option Straight),
    ({ e with name, range, ends } : RateCalls m k n).runFrom z x t names before = e.runFrom z x t names before
  | .done _, _, _ => rfl
  | .call a next, names, before => by simp only [AverageCalls.runFrom, runFrom_part name range ends z x next]; rfl
  | .differ a b yes no, names, before => by simp only [AverageCalls.runFrom, runFrom_part name range ends z x yes, runFrom_part name range ends z x no]

/-- **A part of the range, and other ends** -/
theorem Holds.part (h : e.Holds) {name : String} {range : List (List Rate)} {ends : List (Sign × Rate)} (some' : ends ≠ [])
    (inside : ∀ V, ({ e with name, range, ends } : RateCalls m k n).InRange V → e.InRange V)
    (follows : ∀ V, ({ e with name, range, ends } : RateCalls m k n).InRange V → ∀ q : ℝ, (∀ b ∈ e.ends, b.1.Holds q (b.2.at V)) → ∀ b ∈ ends, b.1.Holds q (b.2.at V)) :
    ({ e with name, range, ends } : RateCalls m k n).Holds := by
  obtain ⟨fits, meets, check, allows, -, z, reads, last, c, start, R, parts, outs, runs, is⟩ := h
  have run : (({ e with name, range, ends } : RateCalls m k n).run z).map (·.followed e.ending) = some R := by
    refine Eq.trans (congrArg _ ?_) parts.run
    show e.reads.bind _ = e.reads.bind _
    exact congrArg _ (funext fun x => runFrom_part name range ends z x e.tree [] none)
  exact ⟨fits, meets, check, fun V hV => allows V (inside V hV), some', z, reads, last, c, start, R, ⟨parts.reads, parts.last, parts.differ, parts.start, run⟩, outs, runs, fun V hV x ψ hψ => follows V hV _ (is V (inside V hV) x ψ hψ)⟩

/-- **A point**: the value of `p`, and both ends there.  `(166242, 8)` is 0.00166242. -/
structure Point where
  p : ℕ × ℕ
  low : ℕ × ℕ
  high : ℕ × ℕ
namespace Point
variable (x : Point)
def value : Rate := .num x.p.1 x.p.2
def ends : List (Sign × Rate) := [(.ge, .num x.low.1 x.low.2), (.le, .num x.high.1 x.high.2)]
end Point
/-- **The assertion at one point** -/
def atPoint (e : RateCalls m k n) (x : Point) : RateCalls m k n := { e with range := e.numbers.map fun p => [x.value, .name p, x.value], ends := x.ends }
/-- `p = 0.001: 0.00166242 ≤ ℙ[ … ] ≤ 0.00166243` -/
def pointText (e : RateCalls m k n) (x : Point) : String := s!"{comma (e.numbers.map fun p => s!"{p} = {x.value.text}")}: {Experiment.endsOf e.asksRate x.ends}"

/-- The assertion says `x ≤ p ≤ x`. -/
theorem in_point {x : Point} (one : e.numbers = ["p"]) (h : (e.atPoint x).InRange V) : e.data.Fits V ∧ V.number "p" = x.p.1 / (10 ^ x.p.2 : ℕ) := by
  refine ⟨h.1, ?_⟩
  have h := h.2 [x.value, .name "p", x.value] (by show _ ∈ e.numbers.map _; rw [one]; exact List.mem_singleton.2 rfl)
  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h
  have := le_antisymm h.2.1 h.1.1
  simpa [Rate.at, Point.value] using this

/-- **Points of a curve**: the kernel puts each `p` into the two polynomials. -/
theorem Holds.points (h : e.Holds) {places S M C t d : ℕ} {Ns : List ℕ} (one : e.numbers = ["p"]) (range : e.range = [[.num 0 0, .name "p", .num t d]])
    (ends : e.ends = [(.ge, least places S (.name "p") Ns), (.le, most places S (.name "p") Ns C (M + 1))]) (size : (S ≠ 0 ∧ M ≤ places ∧ t ≤ 10 ^ d) ∧ Ns.length = M + 1) {points : List Point}
    (all : (points.all fun x => decide (x.p.1 * 10 ^ d ≤ t * 10 ^ x.p.2) && around places S M C Ns x.p.1 (10 ^ x.p.2) x.low x.high) = true) : ∀ x ∈ points, (e.atPoint x).Holds := fun x hx => by
  have hx := List.all_eq_true.1 all x hx
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hx
  obtain ⟨inside, both⟩ := hx
  have unit : (0 : ℝ) < (10 ^ x.p.2 : ℕ) := by positivity
  have below : (x.p.1 : ℝ) / (10 ^ x.p.2 : ℕ) ≤ t / 10 ^ d := by
    rw [div_le_div_iff₀ unit (by positivity)]; exact_mod_cast inside
  have small : x.p.1 ≤ 10 ^ x.p.2 := by
    have : x.p.1 * 10 ^ d ≤ 10 ^ x.p.2 * 10 ^ d := inside.trans (by rw [Nat.mul_comm]; exact Nat.mul_le_mul_left _ size.1.2.2)
    exact Nat.le_of_mul_le_mul_right this (by positivity)
  refine h.part (name := e.name) (by simp [Point.ends]) (fun V hV => ⟨hV.1, ?_⟩) fun V hV q hq => ?_
  · have p := (in_point (x := x) one hV).2
    show ∀ r ∈ e.range, _
    rw [range]
    intro r hr
    obtain rfl := List.mem_singleton.1 hr
    have e1 : (Rate.name "p").at V = x.p.1 / (10 ^ x.p.2 : ℕ) := p
    have p0 : (0 : ℝ) ≤ x.p.1 / (10 ^ x.p.2 : ℕ) := by positivity
    simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, e1]
    refine ⟨⟨by simpa [Rate.at] using p0, by simp [Rate.at]; positivity⟩, by simpa [Rate.at] using below, by simp⟩
  · have p := (in_point (x := x) one hV).2
    have both := around_right both size.1.1 (by positivity) small size.1.2.1 size.2 (V := V) (p := .name "p") p
    rw [ends] at hq
    have low := hq _ (List.mem_cons_self ..)
    have high := hq _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
    simp only [Sign.Holds] at low high
    refine List.forall_mem_cons.2 ⟨?_, List.forall_mem_cons.2 ⟨?_, List.forall_mem_nil _⟩⟩
    · exact both.1.trans low
    · exact high.trans both.2
end RateCalls
end LogicalQ
