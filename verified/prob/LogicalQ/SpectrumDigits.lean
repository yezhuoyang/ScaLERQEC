import Lean
import LogicalQ.Curve
import LogicalQ.SpectrumTables
import Mathlib.Algebra.Polynomial.Roots
/-!
# How often nothing is flipped, for every p: the digits of one sum

`SpectrumTables` has the probability that no output is flipped for one value of `x`, as the last entry of a table.  Here the same steps run with `x = −B`, for a large `B`.  Then every place has a
positive factor `1 + 2·h·B`, all numbers are whole, and only their remainder modulo `2^N` is needed.  The result has the first coefficients of `LogicalQ.Curve` as its digits.

So the kernel runs the steps two times: once with `x = −B` for the coefficients, and once at `x₀` for one upper end.  `zeros_curve` puts both together:

    P₀(x)·Σ_{k < m} T_k·x^k  ≤  ℙ[ no output is flipped ]  ≤  P₀(x)·(Σ_{k < m} T_k·x^k + K·x^m)      for all 0 ≤ x ≤ x₀,

where `P₀(x) = (1 − ρ₁·x)^n₁·(1 − ρ₂·x)^n₂·…` is the probability that no place has an error.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Spectrum
open Finset LerProof LerProof.Syndromes Characters Polynomial Curves

/-! ## The steps with polynomials -/

/-- The factor of some places together, as a polynomial in `x` -/
noncomputable def togetherP (places : List Even) : ℚ[X] := (places.map fun p => 1 - C (2 * share p 1 : ℚ) * Polynomial.X).prod
/-- `exact` with polynomials in the place of numbers -/
noncomputable def exactP : Step → ℕ × (ℕ → ℚ[X]) → ℕ × (ℕ → ℚ[X])
  | .times _ gens places, (n, f) => (n, fun u => if some gens u then f u * togetherP places else f u)
  | .next j _ _, (n, f) => (n, fun u => C (1 / 2) * (f u + f (u ^^^ 2 ^ j)))
  | .grow _, (n, f) => (n + 1, fun u => f (u % 2 ^ n))
  | .drop _, (n, f) => (n - 1, fun u => C (1 / 2) * (f u + f (u + 2 ^ (n - 1))))
  | .cut, (n, f) => (n - 1, f)
/-- The probability that nothing is flipped, as a polynomial -/
noncomputable def shareP (steps : List Step) : ℚ[X] := (steps.foldl (fun y p => exactP p y) (0, fun _ => 1)).2 0

theorem togetherP_eval (den : ℕ) (places : List Even) : (togetherP places).eval ((den : ℚ)⁻¹) = together den places := by
  rw [togetherP, together, eval_list_prod, List.map_map]
  exact congrArg _ (List.map_congr_left fun p _ => by simp [div_eq_mul_inv])

theorem exactP_eval (den : ℕ) : ∀ (l : List Step) (n : ℕ) (f : ℕ → ℚ[X]),
    ((l.foldl (fun y p => exactP p y) (n, f)).1, fun u => ((l.foldl (fun y p => exactP p y) (n, f)).2 u).eval ((den : ℚ)⁻¹)) =
      l.foldl (fun y p => exact den p y) (n, fun u => (f u).eval ((den : ℚ)⁻¹))
  | [], _, _ => rfl
  | p :: l, n, f => by
    have one : exact den p (n, fun u => (f u).eval ((den : ℚ)⁻¹)) = ((exactP p (n, f)).1, fun u => ((exactP p (n, f)).2 u).eval ((den : ℚ)⁻¹)) := by
      cases p with
      | times C gens places =>
        refine Prod.ext rfl (funext fun u => ?_)
        simp only [exact, exactP]
        split <;> simp [togetherP_eval]
      | next j a φ => refine Prod.ext rfl (funext fun u => ?_); simp only [exact, exactP, eval_mul, eval_add, eval_C]; ring
      | grow a => rfl
      | drop φ => refine Prod.ext rfl (funext fun u => ?_); simp only [exact, exactP, eval_mul, eval_add, eval_C]; ring
      | cut => rfl
    rw [List.foldl_cons, List.foldl_cons, one]
    exact exactP_eval den l _ _

/-- `product` as a polynomial -/
noncomputable def productP (D χ : ℕ) (S : List Errors) : ℚ[X] := (S.map fun c => 1 - C (2 * hits (oddIn D χ) c : ℚ) * Polynomial.X).prod
theorem productP_eval (den D χ : ℕ) (S : List Errors) : (productP D χ S).eval ((den : ℚ)⁻¹) = product den D χ S := by
  rw [productP, product, eval_list_prod, List.map_map]
  exact congrArg _ (List.map_congr_left fun p _ => by simp [factor, div_eq_mul_inv])

/-- **The steps have the sum over all sets, for every `x`**: this holds for each `x = 1/den`, and so both polynomials are the same. -/
theorem shareP_right {D : ℕ} {l : List Step} {r : List Errors × List ℕ} (h : about l [] = .some r) (hl : ∀ s ∈ l, match s with
      | .next _ _ φ | .drop φ => within D φ
      | _ => True) : ∑ χ ∈ range (2 ^ D), productP D χ r.1 = 2 ^ D * shareP l := by
  refine eq_of_infinite_eval_eq _ _ (Set.Infinite.mono ?_ (Set.infinite_range_of_injective (f := fun n : ℕ => ((n + 1 : ℕ) : ℚ)⁻¹) fun a b h => by simpa using h))
  rintro _ ⟨n, rfl⟩
  have all := total_exact (n + 1) h hl fun _ => 1
  have same := congrArg (fun y : ℕ × (ℕ → ℚ) => y.2 0) (exactP_eval (n + 1) l 0 fun _ => 1)
  simp only [eval_one] at same
  show eval _ _ = eval _ _
  rw [eval_finset_sum, eval_mul, eval_pow, eval_ofNat, shareP, same]
  simp only [productP_eval]
  refine Eq.trans ?_ all
  exact sum_congr rfl fun χ _ => (one_mul _).symm

/-! ## The same probability as in `Curve` -/

/-- No output is flipped. -/
def quiet (D v : ℕ) : Bool := Nat.beq (v % 2 ^ D) 0
/-- The places with their errors: those that flip the same are one error, and those that flip nothing are none.  A place that is empty then is no place. -/
def seen (W : Shares) : Shares := (W.map merge).filter fun c => !c.isEmpty
/-- `(what it flips, share)` and `(share, what it flips)` -/
def swapped (W : Shares) : List Errors := W.map fun c => c.map Prod.swap

theorem withOne_sum {R : Type*} [CommRing R] (h : ℕ → R) (x : ℕ × ℕ) : ∀ l : List (ℕ × ℕ), ((withOne x l).map fun y => (y.2 : R) * h y.1).sum = x.2 * h x.1 + (l.map fun y => (y.2 : R) * h y.1).sum
  | [] => by simp [withOne]
  | y :: l => by
    rw [withOne]; split
    · rename_i e
      simp only [List.map_cons, List.sum_cons, Nat.cast_add, e]; ring
    · simp only [List.map_cons, List.sum_cons, withOne_sum h x l]; ring
theorem merge_sum {R : Type*} [CommRing R] {h : ℕ → R} (zero : h 0 = 0) : ∀ l : List (ℕ × ℕ), ((merge l).map fun y => (y.2 : R) * h y.1).sum = (l.map fun y => (y.2 : R) * h y.1).sum
  | [] => rfl
  | x :: l => by
    rw [merge]; split
    · rename_i e; rw [merge_sum zero l, List.map_cons, List.sum_cons, e, zero, mul_zero, zero_add]
    · rw [withOne_sum, merge_sum zero l, List.map_cons, List.sum_cons]

theorem likely_seen {R : Type*} [CommRing R] (E : ℕ → Bool) (x : R) : ∀ (W : Shares) (v : ℕ), likely E x (seen W) v = likely E x W v
  | [], _ => rfl
  | c :: W, v => by
    have ih := likely_seen E x W
    rw [likely, ← merge_sum (h := fun a => likely E x W (v ^^^ a) - likely E x W v) (by simp) c]
    unfold seen at ih ⊢
    rw [List.map_cons]
    by_cases h : merge c = []
    · rw [List.filter_cons_of_neg (by simp [h]), ih, h]; simp
    · rw [List.filter_cons_of_pos (by simpa [List.isEmpty_iff] using h), likely]; simp only [ih]

theorem likely_map {R S : Type*} [CommRing R] [CommRing S] (g : R →+* S) (E : ℕ → Bool) (x : R) : ∀ (W : Shares) (v : ℕ), g (likely E x W v) = likely E (g x) W v
  | [], v => by simp only [likely]; split <;> simp
  | c :: W, v => by simp only [likely, map_add, map_mul, map_list_sum, List.map_map, Function.comp_def, map_sub, map_natCast, likely_map g E x W]

/-- **The mean over all sets of outputs**, as polynomials -/
theorem likely_mean (D : ℕ) : ∀ (W : Shares) (v : ℕ), 2 ^ D * likely (quiet D) (Polynomial.X : ℚ[X]) W v = ∑ χ ∈ range (2 ^ D), C (sgn D χ v) * productP D χ (swapped W)
  | [], v => by
    simp only [likely, swapped, List.map_nil, productP, List.prod_nil, mul_one, ← map_sum, sum_sgn, quiet, Nat.beq_eq]
    split_ifs
    · rw [mul_one, map_pow, map_ofNat]
    · rw [mul_zero, map_zero]
  | c :: W, v => by
    have ih := likely_mean D W
    have lists : ∀ c : List (ℕ × ℕ), 2 ^ D * (c.map fun a => (a.2 : ℚ[X]) * (likely (quiet D) Polynomial.X W (v ^^^ a.1) - likely (quiet D) Polynomial.X W v)).sum =
        ∑ χ ∈ range (2 ^ D), C (sgn D χ v) * productP D χ (swapped W) * -C (2 * hits (oddIn D χ) (c.map Prod.swap) : ℚ) := by
      intro c
      induction c with
      | nil => simp [hits]
      | cons a c hc =>
        rw [List.map_cons, List.sum_cons, mul_add, hc, mul_left_comm, mul_sub, ih, ih, ← sum_sub_distrib, mul_sum, ← sum_add_distrib]
        refine sum_congr rfl fun χ _ => ?_
        rw [sgn_xor, show hits (oddIn D χ) ((a :: c).map Prod.swap) = (if oddIn D χ a.1 then a.2 else 0) + hits (oddIn D χ) (c.map Prod.swap) by simp [hits],
          show sgn D χ a.1 = 1 - 2 * if oddIn D χ a.1 then 1 else 0 by unfold sgn; split <;> norm_num]
        split_ifs
        · simp only [Nat.cast_add, map_mul, map_add, map_sub, map_one, map_ofNat, map_natCast, mul_one]; ring
        · simp only [Nat.cast_add, Nat.cast_zero, map_mul, map_add, map_sub, map_one, map_zero, map_ofNat, map_natCast, mul_zero]; ring
    rw [likely, mul_add, mul_left_comm, lists, ih, mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun χ _ => ?_
    rw [show productP D χ (swapped (c :: W)) = (1 - C (2 * hits (oddIn D χ) (c.map Prod.swap) : ℚ) * Polynomial.X) * productP D χ (swapped W) by simp [productP, swapped]]
    ring

/-- **The steps have the probability that no output is flipped**, if their places are those of `W` in another order. -/
theorem likely_steps {D : ℕ} {W : Shares} {l : List Step} {r : List Errors × List ℕ} (h : about l [] = .some r) (hl : ∀ s ∈ l, match s with
      | .next _ _ φ | .drop φ => within D φ
      | _ => True) (perm : List.Perm (swapped (seen W)) r.1) : likely (quiet D) (Polynomial.X : ℚ[X]) W 0 = shareP l := by
  have two : (2 : ℚ[X]) ^ D ≠ 0 := pow_ne_zero _ two_ne_zero
  refine mul_left_cancel₀ two ?_
  rw [← likely_seen, likely_mean, ← shareP_right h hl]
  refine sum_congr rfl fun χ _ => ?_
  rw [sgn_zero, map_one, one_mul, productP, productP, (perm.map _).prod_eq]

/-! ## The run with `x = −B` -/

/-- The remainder modulo `2^N` of each entry -/
def cutTo (w N n A : ℕ) : ℕ := Nat.land A (rep w (Nat.sub (Nat.pow 2 N) 1) n)
/-- The factor of some places together, for `x = −B` -/
def big (B : ℕ) (places : List Even) : ℕ := places.foldr (fun p a => Nat.mul (Nat.succ (Nat.mul (Nat.mul 2 (share p 1)) B)) a) 1
/-- One step.  The mean over a slot is a sum here: the halves are counted. -/
def goB (w N B : ℕ) : Step → ℕ × ℕ → ℕ × ℕ
  | .times _ gens places, (n, A) => (n, Nat.add (Nat.xor A (Nat.land A (lines w n gens))) (cutTo w N n (Nat.mul (Nat.land A (lines w n gens)) (big B places))))
  | .next j _ _, (n, A) => (n, cutTo w N n (Nat.add A (Vec.flip w n j A)))
  | .grow _, (n, A) => (Nat.add n 1, Nat.add A (Nat.shiftLeft A (Nat.mul w (Nat.pow 2 n))))
  | .cut, (n, A) => (Nat.sub n 1, Nat.land A (Nat.sub (Nat.pow 2 (Nat.mul w (Nat.pow 2 (Nat.sub n 1)))) 1))
  | .drop _, (n, A) => (Nat.sub n 1, cutTo w N (Nat.sub n 1) (Nat.add A (Nat.shiftRight A (Nat.mul w (Nat.pow 2 (Nat.sub n 1))))))
/-- How many halves there are -/
def halves : List Step → ℕ
  | [] => 0
  | .next .. :: l | .drop _ :: l => halves l + 1
  | _ :: l => halves l
/-- There is room for each factor, and all bits are there. -/
def roomy (w N B n : ℕ) : Step → Bool
  | .times _ gens places => gens.all (·.all (Nat.blt · n)) && Nat.ble (Nat.mul (big B places) (Nat.pow 2 N)) (Nat.pow 2 w)
  | .next j _ _ => Nat.blt j n
  | .grow _ => true
  | .cut | .drop _ => Nat.blt 0 n
def roomyAll (w N B : ℕ) : List Step → ℕ → Bool
  | [], _ => true
  | s :: l, n => roomy w N B n s && roomyAll w N B l (slots s n)

/-- The entries are `2^h` times the polynomials at `−B`, up to a multiple of `2^N`. -/
structure Has (w N B h : ℕ) (x : ℕ × ℕ) (y : ℕ × (ℕ → ℚ[X])) : Prop where
  size : y.1 = x.1
  lt : x.2 < 2 ^ (w * 2 ^ x.1)
  small : ∀ u, lane w x.2 u < 2 ^ N
  is : ∀ u < 2 ^ x.1, ∃ g : ℕ, (g : ℚ) = 2 ^ h * (y.2 u).eval (-B : ℚ) ∧ lane w x.2 u % 2 ^ N = g % 2 ^ N

variable {w N B : ℕ}

theorem lane_cutTo (hN : N ≤ w) (n A u : ℕ) : lane w (cutTo w N n A) u = if u < 2 ^ n then lane w A u % 2 ^ N else 0 := by
  show lane w (A &&& rep w (2 ^ N - 1) n) u = _
  have : 2 ^ N - 1 < 2 ^ w := (Nat.sub_lt (Nat.two_pow_pos _) Nat.one_pos).trans_le (Nat.pow_le_pow_right (by decide) hN)
  rw [rep_eq, lane_and, lane_fill this]
  split
  · exact Nat.and_two_pow_sub_one_eq_mod ..
  · exact Nat.and_zero _

theorem big_eval (B : ℕ) : ∀ places : List Even, ((big B places : ℕ) : ℚ) = (togetherP places).eval (-B : ℚ)
  | [] => by simp [big, togetherP]
  | p :: l => by
    have ih := big_eval B l
    show ((Nat.succ (2 * share p 1 * B) * big B l : ℕ) : ℚ) = _
    rw [Nat.cast_mul, ih]
    simp only [togetherP, List.map_cons, List.prod_cons, eval_mul, eval_sub, eval_one, eval_C, Polynomial.eval_X]
    push_cast; ring

theorem Has.start (hN : 0 < N) (hw : N < w) : Has w N B 0 (0, 1) (0, fun _ => 1) := by
  have one (u : ℕ) : lane w 1 u = if u = 0 then 1 else 0 := by
    have := lane_single (Nat.one_lt_two_pow (by omega : w ≠ 0)) 0 u
    rwa [Nat.mul_zero, Nat.shiftLeft_zero] at this
  have lt : 1 < 2 ^ N := Nat.one_lt_two_pow (by omega)
  refine ⟨rfl, ?_, fun u => ?_, fun u hu => ⟨1, by simp, ?_⟩⟩
  · simpa using Nat.one_lt_two_pow (by omega : w ≠ 0)
  · show lane w 1 u < _
    rw [one]; split <;> omega
  · obtain rfl : u = 0 := by simpa using hu
    show lane w 1 0 % _ = _
    rw [one]; simp

theorem Has.step (hw : N < w) {h : ℕ} {x : ℕ × ℕ} {y : ℕ × (ℕ → ℚ[X])} (has : Has w N B h x y) {p : Step} (ok : roomy w N B x.1 p = true) :
    Has w N B (h + halves [p]) (goB w N B p x) (exactP p y) := by
  obtain ⟨n, A⟩ := x
  obtain ⟨n', f⟩ := y
  obtain ⟨rfl, lt, small, is⟩ := has
  dsimp only at lt small is ok
  have w₀ : 0 < w := by omega
  have pos := Nat.two_pow_pos N
  have wide : 2 ^ N * 2 ≤ 2 ^ w := by rw [← pow_succ]; exact Nat.pow_le_pow_right (by decide) hw
  have below : 2 ^ N ≤ 2 ^ w := by omega
  have cutLt (n A u : ℕ) : lane w (cutTo w N n A) u < 2 ^ N := by
    rw [lane_cutTo hw.le]; split
    · exact Nat.mod_lt _ pos
    · exact pos
  have cutSmall (n A : ℕ) : cutTo w N n A < 2 ^ (w * 2 ^ n) := Vec.lt_of_lanes w₀ fun j hj => by rw [lane_cutTo hw.le, if_neg (Nat.not_lt.2 hj)]
  -- a sum of two entries
  have both {a b g g' : ℕ} {P Q : ℚ[X]} (ha : (g : ℚ) = 2 ^ h * P.eval (-B : ℚ)) (hb : (g' : ℚ) = 2 ^ h * Q.eval (-B : ℚ)) (ea : a % 2 ^ N = g % 2 ^ N) (eb : b % 2 ^ N = g' % 2 ^ N) :
      ∃ k : ℕ, (k : ℚ) = 2 ^ (h + 1) * (C (1 / 2) * (P + Q)).eval (-B : ℚ) ∧ (a + b) % 2 ^ N % 2 ^ N = k % 2 ^ N :=
    ⟨g + g', by push_cast; rw [ha, hb]; simp only [eval_mul, eval_add, eval_C]; ring, by rw [Nat.mod_mod, Nat.add_mod, ea, eb, ← Nat.add_mod]⟩
  cases p with
  | times c gens places =>
    simp only [roomy, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, List.all_eq_true] at ok
    obtain ⟨inside, room⟩ := ok
    obtain ⟨-, mask⟩ := lane_lines (w := w) w₀ inside
    have full (a : ℕ) : lane w A a &&& (2 ^ w - 1) = lane w A a := Nat.and_two_pow_sub_one_of_lt_two_pow (lane_lt w A a)
    have part (u : ℕ) : lane w (A &&& lines w n' gens) u = if u < 2 ^ n' ∧ some gens u = true then lane w A u else 0 := by
      rw [lane_and]
      by_cases hu : u < 2 ^ n'
      · rw [mask u hu]; cases some gens u <;> simp [hu, full]
      · rw [lane_eq_zero lt (Nat.not_lt.1 hu)]; simp [hu]
    have scaled (u : ℕ) : lane w ((A &&& lines w n' gens) * big B places) u = lane w (A &&& lines w n' gens) u * big B places := by
      rw [Nat.mul_comm, lane_mul fun j => ?_, Nat.mul_comm]
      have less : lane w (A &&& lines w n' gens) j < 2 ^ N := by
        rw [part]; split
        · exact small j
        · exact pos
      rcases Nat.eq_zero_or_pos (big B places) with zero | some
      · rw [zero, Nat.zero_mul]; exact Nat.two_pow_pos w
      · exact (Nat.mul_lt_mul_of_pos_left less some).trans_le room
    have old (u : ℕ) : lane w (A ^^^ (A &&& lines w n' gens)) u = if u < 2 ^ n' ∧ some gens u = true then 0 else lane w A u := by
      rw [lane_xor, part]; split <;> simp
    have new (u : ℕ) : lane w (cutTo w N n' ((A &&& lines w n' gens) * big B places)) u = if u < 2 ^ n' ∧ some gens u = true then lane w A u * big B places % 2 ^ N else 0 := by
      rw [lane_cutTo hw.le, scaled, part]
      by_cases hu : u < 2 ^ n'
      · cases some gens u <;> simp [hu]
      · simp [hu]
    have lanes (u : ℕ) : lane w (goB w N B (.times c gens places) (n', A)).2 u = if u < 2 ^ n' ∧ some gens u = true then lane w A u * big B places % 2 ^ N else lane w A u := by
      show lane w ((A ^^^ (A &&& lines w n' gens)) + cutTo w N n' ((A &&& lines w n' gens) * big B places)) u = _
      rw [lane_add fun j => ?_, old, new]
      · split <;> simp
      · rw [old, new]
        have := small j; have := Nat.mod_lt (lane w A j * big B places) pos
        split <;> omega
    refine ⟨rfl, Vec.lt_of_lanes w₀ fun j hj => ?_, fun u => ?_, fun u hu => ?_⟩
    · rw [lanes, if_neg fun h => Nat.not_lt.2 hj h.1, lane_eq_zero lt hj]
    · rw [lanes]; split
      · exact Nat.mod_lt _ pos
      · exact small u
    · have hu : u < 2 ^ n' := hu
      obtain ⟨g, value, rest⟩ := is u hu
      rw [lanes]
      simp only [exactP, hu, true_and, halves, Nat.add_zero]
      cases some gens u with
      | true =>
        refine ⟨g * big B places, ?_, ?_⟩
        · simp only [if_true, eval_mul]; push_cast; rw [value, big_eval]; ring
        · simp only [if_true]; rw [Nat.mod_mod, Nat.mul_mod, rest, ← Nat.mul_mod]
      | false => exact ⟨g, by simpa using value, by simpa using rest⟩
  | next j a φ =>
    simp only [roomy, Nat.blt_eq] at ok
    obtain ⟨-, flip⟩ := Vec.lane_flip w₀ ok lt
    have there {u : ℕ} (hu : u < 2 ^ n') : u ^^^ 2 ^ j < 2 ^ n' := Nat.xor_lt_two_pow hu (Nat.pow_lt_pow_right (by decide) ok)
    refine ⟨rfl, cutSmall _ _, cutLt _ _, fun u hu => ?_⟩
    have hu : u < 2 ^ n' := hu
    obtain ⟨g, value, rest⟩ := is u hu
    obtain ⟨g', value', rest'⟩ := is _ (there hu)
    have small' (i : ℕ) : lane w (Vec.flip w n' j A) i < 2 ^ N := by
      by_cases hi : i < 2 ^ n'
      · rw [flip i hi]; exact small _
      · rw [lane_eq_zero (Vec.lane_flip w₀ ok lt).1 (Nat.not_lt.1 hi)]; exact pos
    show ∃ g, _ ∧ lane w (cutTo w N n' (A + Vec.flip w n' j A)) u % 2 ^ N = _
    rw [lane_cutTo hw.le, if_pos hu, lane_add fun i => by have := small i; have := small' i; omega, flip u hu]
    exact both value value' rest rest'
  | grow a =>
    have lanes (u : ℕ) : lane w (goB w N B (.grow a) (n', A)).2 u = if u < 2 ^ n' then lane w A u else lane w A (u - 2 ^ n') := by
      show lane w (A + A <<< (w * 2 ^ n')) u = _
      have (j : ℕ) : lane w A j + lane w (A <<< (w * 2 ^ n')) j = if j < 2 ^ n' then lane w A j else lane w A (j - 2 ^ n') := by
        rw [lane_shiftLeft]; split
        · rfl
        · next h => rw [lane_eq_zero lt (Nat.not_lt.1 h), Nat.zero_add]
      rw [lane_add fun j => ?_, this]
      rw [this]; split <;> exact lane_lt _ _ _
    refine ⟨rfl, Vec.lt_of_lanes w₀ fun j hj => ?_, fun u => ?_, fun u hu => ?_⟩
    · have hj : 2 ^ n' * 2 ≤ j := by rw [← pow_succ]; exact hj
      rw [lanes, if_neg (by omega), lane_eq_zero lt (by omega)]
    · rw [lanes]; split <;> exact small _
    · have hu : u < 2 ^ n' * 2 := by rw [← pow_succ]; exact hu
      have rest : (if u < 2 ^ n' then lane w A u else lane w A (u - 2 ^ n')) = lane w A (u % 2 ^ n') := by
        split
        · next h => rw [Nat.mod_eq_of_lt h]
        · next h => rw [Nat.mod_eq_sub_mod (Nat.not_lt.1 h), Nat.mod_eq_of_lt (by omega)]
      rw [lanes, rest]
      exact is _ (Nat.mod_lt u (Nat.two_pow_pos n'))
  | drop φ =>
    simp only [roomy, Nat.blt_eq] at ok
    obtain ⟨m, rfl⟩ : ∃ m, n' = m + 1 := ⟨n' - 1, by omega⟩
    refine ⟨rfl, cutSmall _ _, cutLt _ _, fun u hu => ?_⟩
    have hu : u < 2 ^ m := hu
    obtain ⟨g, value, rest⟩ := is u (by rw [pow_succ]; omega)
    obtain ⟨g', value', rest'⟩ := is (u + 2 ^ m) (by rw [pow_succ]; omega)
    show ∃ g, _ ∧ lane w (cutTo w N m (A + A >>> (w * 2 ^ m))) u % 2 ^ N = _
    have (j : ℕ) : lane w (A >>> (w * 2 ^ m)) j = lane w A (j + 2 ^ m) := lane_shiftRight ..
    rw [lane_cutTo hw.le, if_pos hu, lane_add fun i => by rw [this]; have := small i; have := small (i + 2 ^ m); omega, this]
    exact both value value' rest rest'
  | cut =>
    simp only [roomy, Nat.blt_eq] at ok
    obtain ⟨m, rfl⟩ : ∃ m, n' = m + 1 := ⟨n' - 1, by omega⟩
    have lanes (u : ℕ) : lane w (goB w N B .cut (m + 1, A)).2 u = if u < 2 ^ m then lane w A u else 0 := by
      show lane w (A &&& (2 ^ (w * 2 ^ m) - 1)) u = _
      rw [Nat.and_two_pow_sub_one_eq_mod, lane_mod]
    refine ⟨rfl, Vec.lt_of_lanes w₀ fun j hj => ?_, fun u => ?_, fun u hu => ?_⟩
    · have hj : 2 ^ m ≤ j := hj
      rw [lanes, if_neg (Nat.not_lt.2 hj)]
    · rw [lanes]; split
      · exact small u
      · exact pos
    · have hu : u < 2 ^ m := hu
      rw [lanes, if_pos hu]
      exact is u (by rw [pow_succ]; omega)

theorem slots_goB (p : Step) (x : ℕ × ℕ) : (goB w N B p x).1 = slots p x.1 := by cases p <;> rfl
theorem halves_cons (p : Step) (l : List Step) : halves (p :: l) = halves [p] + halves l := by cases p <;> simp [halves, Nat.add_comm]

theorem Has.all (hw : N < w) : ∀ {l : List Step} {h : ℕ} {x : ℕ × ℕ} {y : ℕ × (ℕ → ℚ[X])}, Has w N B h x y → roomyAll w N B l x.1 = true →
    Has w N B (h + halves l) (l.foldl (fun x p => goB w N B p x) x) (l.foldl (fun y p => exactP p y) y)
  | [], _, _, _, has, _ => has
  | p :: l, h, x, y, has, ok => by
    rw [roomyAll, Bool.and_eq_true] at ok
    have := Has.all hw (l := l) (has.step hw ok.1) (by rw [slots_goB]; exact ok.2)
    rw [halves_cons, ← Nat.add_assoc]; exact this

/-! ## For the kernel -/

/-- All steps of `goB`.  Every number is evaluated when it is there. -/
noncomputable def runB (w N B : ℕ) (l : List Step) : ℕ → ℕ → (ℕ → ℕ → Bool) → Bool :=
  List.rec (fun n A K => K n A) (fun p _ ih n A K => Step.rec (motive := fun _ => Bool)
    (fun _ gens places => force (lines w n gens) fun M => force (Nat.land A M) fun a => force (Nat.mul a (big B places)) fun b => force (Nat.add (Nat.xor A a) (cutTo w N n b)) fun A => ih n A K)
    (fun j _ _ => force (Nat.add A (Vec.flip w n j A)) fun A => force (cutTo w N n A) fun A => ih n A K)
    (fun _ => force (Nat.add A (Nat.shiftLeft A (Nat.mul w (Nat.pow 2 n)))) fun A => force (Nat.add n 1) fun n => ih n A K)
    (fun _ => force (Nat.sub n 1) fun n => force (Nat.add A (Nat.shiftRight A (Nat.mul w (Nat.pow 2 n)))) fun A => force (cutTo w N n A) fun A => ih n A K)
    (force (Nat.sub n 1) fun n => force (Nat.land A (Nat.sub (Nat.pow 2 (Nat.mul w (Nat.pow 2 n))) 1)) fun A => ih n A K) p) l

theorem runB_true (w N B : ℕ) (K : ℕ → ℕ → Bool) : ∀ (l : List Step) (n A : ℕ),
    runB w N B l n A K = true ↔ K (l.foldl (fun x p => goB w N B p x) (n, A)).1 (l.foldl (fun x p => goB w N B p x) (n, A)).2 = true
  | [], n, A => Iff.rfl
  | .times c gens places :: l, n, A => by
    rw [show runB w N B (.times c gens places :: l) n A K = force (lines w n gens) fun M => force (Nat.land A M) fun a => force (Nat.mul a (big B places)) fun b =>
      force (Nat.add (Nat.xor A a) (cutTo w N n b)) fun A => runB w N B l n A K from rfl, force_true, force_true, force_true, force_true]
    exact runB_true w N B K l n _
  | .next j a φ :: l, n, A => by
    rw [show runB w N B (.next j a φ :: l) n A K = force (Nat.add A (Vec.flip w n j A)) fun A => force (cutTo w N n A) fun A => runB w N B l n A K from rfl, force_true, force_true]
    exact runB_true w N B K l n _
  | .grow a :: l, n, A => by
    rw [show runB w N B (.grow a :: l) n A K = force (Nat.add A (Nat.shiftLeft A (Nat.mul w (Nat.pow 2 n)))) fun A => force (Nat.add n 1) fun n => runB w N B l n A K from rfl,
      force_true, force_true]
    exact runB_true w N B K l (n + 1) _
  | .drop φ :: l, n, A => by
    rw [show runB w N B (.drop φ :: l) n A K = force (Nat.sub n 1) fun n => force (Nat.add A (Nat.shiftRight A (Nat.mul w (Nat.pow 2 n)))) fun A => force (cutTo w N n A) fun A =>
      runB w N B l n A K from rfl, force_true, force_true, force_true]
    exact runB_true w N B K l (n - 1) _
  | .cut :: l, n, A => by
    rw [show runB w N B (.cut :: l) n A K = force (Nat.sub n 1) fun n => force (Nat.land A (Nat.sub (Nat.pow 2 (Nat.mul w (Nat.pow 2 n))) 1)) fun A => runB w N B l n A K from rfl,
      force_true, force_true]
    exact runB_true w N B K l (n - 1) _

/-- **The steps with `x = −B` lead from one table to the other one.** -/
def LeadsB (w N B : ℕ) (l : List Step) (n A n' A' : ℕ) : Prop := l.foldl (fun x p => goB w N B p x) (n, A) = (n', A')
theorem LeadsB.of {l : List Step} {n A n' A' : ℕ} (h : runB w N B l n A (fun m b => Nat.beq m n' && Nat.beq b A') = true) : LeadsB w N B l n A n' A' := by
  rw [runB_true, Bool.and_eq_true] at h
  exact Prod.ext (Nat.eq_of_beq_eq_true h.1) (Nat.eq_of_beq_eq_true h.2)
theorem LeadsB.append {l l' : List Step} {n A n' A' n'' A'' : ℕ} (h : LeadsB w N B l n A n' A') (h' : LeadsB w N B l' n' A' n'' A'') : LeadsB w N B (l ++ l') n A n'' A'' := by
  rw [LeadsB, List.foldl_append, h]; exact h'

/-- The places of `W`, dealt with `ms`, are those of the steps. -/
noncomputable def matched (W : Shares) (steps : List Step) (ms : List ℕ) : Bool :=
  Option.rec (motive := fun _ => Bool) false (fun r => dealt ms (swapped (seen W)) fun S => same S r.1) (about steps [])

theorem matched_right {W : Shares} {steps : List Step} {ms : List ℕ} (h : matched W steps ms = true) : ∃ r, about steps [] = .some r ∧ List.Perm (swapped (seen W)) r.1 := by
  unfold matched at h
  revert h
  cases about steps [] with
  | none => intro h; cases h
  | some r =>
    intro h
    obtain ⟨_, perm, h⟩ := dealt_perm ms _ h
    exact ⟨r, rfl, (same_eq h ▸ perm).symm⟩

/-! ## The kinds of places

A place of the noise has one of a few rates, such as `p/10`, `p`, `2·p` or `5·p`.  If some of its errors flip nothing, the others have a smaller rate together.  The place still counts with its whole rate. -/

/-- The first of these rates that is large enough -/
def kindOf (ks : List ℕ) (c : List (ℕ × ℕ)) : ℕ := (ks.find? fun k => Nat.ble (Curves.rate c) k).getD (Curves.rate c)
theorem rate_le_kindOf (ks : List ℕ) (c : List (ℕ × ℕ)) : Curves.rate c ≤ kindOf ks c := by
  unfold kindOf
  cases h : ks.find? fun k => Nat.ble (Curves.rate c) k with
  | none => exact le_rfl
  | some k => exact Nat.le_of_ble_eq_true (List.find?_some (p := fun k => Nat.ble (Curves.rate c) k) h)
/-- `(ρ, n)`: the number `ρ` stands `n` times in the list. -/
def tally : List (ℕ × ℕ) → List ℕ → Bool
  | [], l => l.isEmpty
  | k :: ks, l => Nat.beq (l.countP (Nat.beq · k.1)) k.2 && tally ks (l.filter fun a => !Nat.beq a k.1)
theorem tally_prod {R : Type*} [CommMonoid R] (g : ℕ → R) : ∀ {ks : List (ℕ × ℕ)} {l : List ℕ}, tally ks l = true → (l.map g).prod = (ks.map fun k => g k.1 ^ k.2).prod
  | [], l, h => by rw [tally, List.isEmpty_iff] at h; rw [h]; rfl
  | k :: ks, l, h => by
    rw [tally, Bool.and_eq_true] at h
    rw [List.map_cons, List.prod_cons, ← tally_prod g h.2, ← Nat.eq_of_beq_eq_true h.1]
    clear h
    induction l with
    | nil => simp
    | cons a l ih =>
      cases e : Nat.beq a k.1 with
      | true =>
        rw [List.countP_cons_of_pos (by simpa using e), List.filter_cons_of_neg (by simp [e]), List.map_cons, List.prod_cons, ih, pow_succ, Nat.eq_of_beq_eq_true e]
        rw [mul_comm (g k.1 ^ _) (g k.1), mul_assoc]
      | false =>
        rw [List.countP_cons_of_neg (by simp [e]), List.filter_cons_of_pos (by simp [e]), List.map_cons, List.map_cons, List.prod_cons, List.prod_cons, ih, mul_left_comm]
theorem tally_sum : ∀ {ks : List (ℕ × ℕ)} {l : List ℕ}, tally ks l = true → l.sum = (ks.map fun k => k.2 * k.1).sum := fun {ks l} h => by
  have := tally_prod (fun a => Multiplicative.ofAdd a) h
  refine Multiplicative.ofAdd.injective ?_
  rw [ofAdd_list_prod, ofAdd_list_prod, this, List.map_map]
  exact congrArg _ (List.map_congr_left fun k _ => by simp [← ofAdd_nsmul])

/-- **The probability of no error**: `(1 − ρ₁·x)^n₁·(1 − ρ₂·x)^n₂·…` -/
def noErrors {R : Type*} [CommRing R] (kinds : List (ℕ × ℕ)) (x : R) : R := (kinds.map fun k => (1 - (k.1 : R) * x) ^ k.2).prod
theorem noErrors_eq {R : Type*} [CommRing R] {kinds : List (ℕ × ℕ)} {W : Shares} (h : tally kinds (W.map (kindOf (kinds.map (·.1)))) = true) (x : R) :
    noError (kindOf (kinds.map (·.1))) x W = noErrors kinds x := by
  rw [noErrors, ← tally_prod (fun ρ => 1 - (ρ : R) * x) h, List.map_map]; rfl

/-! ## The numbers -/

/-- `Σ_k T_k·x^k` -/
def poly {R : Type*} [CommRing R] : List ℕ → R → R
  | [], _ => 0
  | a :: T, x => a + x * poly T x
theorem poly_eq {R : Type*} [CommRing R] (x : R) : ∀ T : List ℕ, poly T x = ∑ k ∈ range T.length, (T.getD k 0 : R) * x ^ k
  | [] => by simp [poly]
  | a :: T => by
    rw [poly, poly_eq x T, List.length_cons, sum_range_succ', mul_sum, add_comm]
    simp only [List.getD_cons_succ, List.getD_cons_zero, pow_zero, mul_one]
    exact congrArg (· + _) (sum_congr rfl fun k _ => by ring)
/-- `poly T (−B)` as a difference of two natural numbers -/
def signed (B : ℕ) : List ℕ → ℕ × ℕ
  | [] => (0, 0)
  | a :: T => (Nat.add a (Nat.mul B (signed B T).2), Nat.mul B (signed B T).1)
theorem signed_eq (B : ℕ) : ∀ T : List ℕ, poly T (-B : ℤ) = (signed B T).1 - (signed B T).2
  | [] => rfl
  | a :: T => by
    rw [poly, signed_eq B T]
    show _ = ((a + B * (signed B T).2 : ℕ) : ℤ) - ((B * (signed B T).1 : ℕ) : ℤ)
    push_cast; ring
/-- `poly T (1/X)·X^m` for `m` numbers -/
def scaledBy (X : ℕ) : List ℕ → ℕ
  | [] => 0
  | a :: T => Nat.add (Nat.mul a (Nat.pow X (Nat.succ T.length))) (scaledBy X T)
theorem scaledBy_eq {X : ℕ} (X₀ : 0 < X) : ∀ T : List ℕ, poly T (1 / X : ℝ) = scaledBy X T / X ^ T.length
  | [] => by simp [poly, scaledBy]
  | a :: T => by
    have : (X : ℝ) ≠ 0 := Nat.cast_ne_zero.2 X₀.ne'
    rw [poly, scaledBy_eq X₀ T]
    show _ = ((a * X ^ (T.length + 1) + scaledBy X T : ℕ) : ℝ) / X ^ (T.length + 1)
    push_cast; field_simp; ring

/-- **The digits are the numbers `T`.**  `Y` is the result with `x = −2^b`, and `h` counts the halves. -/
def reads (b h : ℕ) (kinds : List (ℕ × ℕ)) (T : List ℕ) (Y : ℕ) : Bool :=
  let B := Nat.pow 2 b
  let N := Nat.add h (Nat.mul b T.length)
  let P := (kinds.map fun k => Nat.pow (Nat.succ (Nat.mul k.1 B)) k.2).prod
  let S := signed B T
  Nat.blt 0 b && T.all (Nat.blt · B) && Nat.blt (Nat.pow (Nat.succ (kinds.map fun k => Nat.mul k.2 k.1).sum) (Nat.pred T.length)) B &&
    Nat.beq (Nat.mod (Nat.add Y (Nat.mul (Nat.pow 2 h) (Nat.mul P S.2))) (Nat.pow 2 N)) (Nat.mod (Nat.mul (Nat.pow 2 h) (Nat.mul P S.1)) (Nat.pow 2 N))
/-- **The last coefficient `K` is large enough**: `most / den` is an upper end at `x = 1/X`. -/
def covers (X den : ℕ) (kinds : List (ℕ × ℕ)) (T : List ℕ) (K most : ℕ) : Bool :=
  Nat.blt 0 X && Nat.blt 0 den && kinds.all (fun k => Nat.blt k.1 X) &&
    Nat.ble (Nat.mul most (Nat.mul (Nat.pow X (kinds.map (·.2)).sum) (Nat.pow X T.length)))
      (Nat.mul den (Nat.mul (kinds.map fun k => Nat.pow (Nat.sub X k.1) k.2).prod (Nat.add (scaledBy X T) K)))

theorem noErrors_at {X : ℕ} (X₀ : 0 < X) : ∀ {kinds : List (ℕ × ℕ)}, (∀ k ∈ kinds, k.1 < X) →
    noErrors kinds (1 / X : ℝ) = (kinds.map fun k => (X - k.1) ^ k.2).prod / X ^ (kinds.map (·.2)).sum
  | [], _ => by simp [noErrors]
  | k :: ks, h => by
    obtain ⟨one, rest⟩ := List.forall_mem_cons.1 h
    have ih := noErrors_at X₀ rest
    have : (X : ℝ) ≠ 0 := Nat.cast_ne_zero.2 X₀.ne'
    unfold noErrors at ih ⊢
    simp only [List.map_cons, List.prod_cons, List.sum_cons, Nat.cast_mul, Nat.cast_pow, Nat.cast_sub one.le, pow_add]
    rw [ih, show (1 - (k.1 : ℝ) * (1 / X)) = (X - k.1) / X by field_simp, div_pow]
    field_simp

theorem noErrors_signed (B : ℕ) : ∀ kinds : List (ℕ × ℕ), noErrors kinds (-B : ℤ) = ((kinds.map fun k => (k.1 * B + 1) ^ k.2).prod : ℕ)
  | [] => rfl
  | k :: ks => by
    have ih := noErrors_signed B ks
    unfold noErrors at ih ⊢
    simp only [List.map_cons, List.prod_cons, Nat.cast_mul, ← ih]
    push_cast; ring

section
variable {D X s t w y v b N B Y K : ℕ} {W : Shares} {steps : List Step} {ms : List ℕ} {kinds : List (ℕ × ℕ)} {T : List ℕ}

/-- **One value, at `x = 1/X`**: an upper end from one run of the steps -/
theorem zeros_at (places : matched W steps ms = true) (numbers : (Nat.blt (Nat.add s t) w && Nat.ble s t && Nat.blt 0 t && Nat.blt 0 X && fitsAll D X t steps 0) = true)
    (value : Leads w t steps 0 (2 ^ s) 0 y) : likely (quiet D) (1 / X : ℝ) W 0 ≤ (y + 2 * steps.length : ℕ) / 2 ^ s := by
  obtain ⟨r, known, perm⟩ := matched_right places
  simp only [Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at numbers
  obtain ⟨⟨⟨⟨hw, hs⟩, ht⟩, X₀⟩, numbers⟩ := numbers
  have as_poly := likely_steps known (within_of_fits numbers) perm
  have one := likely_map (Polynomial.evalRingHom ((X : ℚ)⁻¹)) (quiet D) Polynomial.X W 0
  rw [as_poly] at one
  simp only [coe_evalRingHom, Polynomial.eval_X] at one
  have two := likely_map (Rat.castHom ℝ) (quiet D) ((X : ℚ)⁻¹) W 0
  rw [← one] at two
  simp only [map_inv₀, map_natCast, eq_ratCast] at two
  rw [one_div, ← two]
  have same := congrArg (fun y : ℕ × (ℕ → ℚ) => y.2 0) (exactP_eval X steps 0 fun _ => 1)
  simp only [eval_one] at same
  have holds := Holds.all (D := D) hw hs ht X₀ (.start (by have : s + t < w := hw; omega)) numbers
  rw [show steps.foldl (fun x p => go w t p x) (0, 2 ^ s) = (0, y) from value] at holds
  have lt : y < 2 ^ w := by simpa using holds.lt
  have above := holds.above 0 (by simp)
  rw [lane_zero, Nat.mod_eq_of_lt lt, ← same] at above
  rw [le_div_iff₀ (by positivity)]
  have : (shareP steps).eval ((X : ℚ)⁻¹) * 2 ^ s ≤ ((y + 2 * steps.length : ℕ) : ℚ) := by
    push_cast at above ⊢; unfold shareP; linarith
  exact_mod_cast this

/-- **The digits are the first numbers of the curve**, from the other run -/
theorem zeros_numbers (places : matched W steps ms = true) (counted : tally kinds ((seen W).map (kindOf (kinds.map (·.1)))) = true) (inside : fitsAll D X t steps 0 = true)
    (sizes : (Nat.beq N (Nat.add (halves steps) (Nat.mul b T.length)) && Nat.beq B (Nat.pow 2 b)) = true)
    (room : (Nat.blt 0 N && Nat.blt N v && roomyAll v N B steps 0) = true) (digits : LeadsB v N B steps 0 1 0 Y) (are : reads b (halves steps) kinds T Y = true) :
    ∀ k < T.length, counts (quiet D) (kindOf (kinds.map (·.1))) (seen W) 0 k = T.getD k 0 := by
  obtain ⟨r, known, perm⟩ := matched_right places
  simp only [Bool.and_eq_true, Nat.beq_eq] at sizes
  obtain rfl : N = halves steps + b * T.length := sizes.1
  obtain rfl : B = 2 ^ b := sizes.2
  simp only [Bool.and_eq_true, Nat.blt_eq] at room
  obtain ⟨⟨N₀, hv⟩, room⟩ := room
  simp only [reads, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true] at are
  obtain ⟨⟨⟨b₀, small⟩, wide⟩, are⟩ := are
  set κ := kindOf (kinds.map (·.1)) with hκ
  have as_poly := likely_steps known (within_of_fits inside) perm
  have has := Has.all hv (Has.start (B := 2 ^ b) N₀ hv) room
  rw [show steps.foldl (fun x p => goB v (halves steps + b * T.length) (2 ^ b) p x) (0, 1) = (0, Y) from digits] at has
  obtain ⟨g, value, rest⟩ := has.is 0 (by simp)
  have lt : Y < 2 ^ v := by simpa using has.lt
  rw [lane_zero, Nat.mod_eq_of_lt lt] at rest
  have one := likely_map (Polynomial.evalRingHom (-(2 ^ b : ℕ) : ℚ)) (quiet D) Polynomial.X W 0
  rw [as_poly] at one
  simp only [coe_evalRingHom, Polynomial.eval_X] at one
  have two := likely_map (Int.castRingHom ℚ) (quiet D) (-(2 ^ b : ℕ) : ℤ) W 0
  simp only [map_neg, map_natCast, eq_intCast] at two
  rw [Nat.zero_add] at value
  change (g : ℚ) = 2 ^ halves steps * (shareP steps).eval (-(2 ^ b : ℕ) : ℚ) at value
  rw [one, ← two] at value
  have value : (g : ℤ) = 2 ^ halves steps * likely (quiet D) (-(2 ^ b : ℕ) : ℤ) (seen W) 0 := by rw [likely_seen]; exact_mod_cast value
  refine counts_of_mod (y := noError κ (-(2 ^ b : ℕ) : ℤ) (seen W) * poly T (-(2 ^ b : ℕ) : ℤ)) (fun c _ => rate_le_kindOf _ c) (fun k hk => ?_) (fun k hk => ?_) ?_ (by rw [poly_eq, sub_self]; exact dvd_zero _)
  · have total : ((seen W).map κ).sum = (kinds.map fun k => k.2 * k.1).sum := tally_sum counted
    rw [total]
    calc _ ≤ (Nat.succ (kinds.map fun k => k.2 * k.1).sum) ^ k := Nat.pow_le_pow_left (Nat.le_succ _) _
      _ ≤ (Nat.succ (kinds.map fun k => k.2 * k.1).sum) ^ (T.length - 1) := Nat.pow_le_pow_right (Nat.succ_pos _) (Nat.le_sub_one_of_lt hk)
      _ < _ := wide
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk]; exact small _ (List.getElem_mem hk)
  · -- both sides times 2^h
    have two : (2 : ℤ) ^ halves steps ≠ 0 := by positivity
    refine Int.dvd_of_mul_dvd_mul_left two ?_
    have same := Nat.eq_of_beq_eq_true are
    have e₁ : Y ≡ g [MOD 2 ^ (halves steps + b * T.length)] := rest
    have e₂ : Y + 2 ^ halves steps * ((kinds.map fun k => (k.1 * 2 ^ b + 1) ^ k.2).prod * (signed (2 ^ b) T).2) ≡
      2 ^ halves steps * ((kinds.map fun k => (k.1 * 2 ^ b + 1) ^ k.2).prod * (signed (2 ^ b) T).1) [MOD 2 ^ (halves steps + b * T.length)] := same
    have e₃ := ((e₁.symm.add_right _).trans e₂)
    have e₄ := (Int.natCast_modEq_iff.2 e₃).symm.dvd
    rw [noErrors_eq counted, noErrors_signed, signed_eq, mul_sub, ← value]
    refine (dvd_of_eq ?_).trans (e₄.trans (dvd_of_eq ?_))
    · push_cast; rw [← pow_mul, ← pow_add]
    · push_cast; ring

/-- All rates are less than 1 at `x = 1/X`. -/
def smaller (X : ℕ) (kinds : List (ℕ × ℕ)) : Bool := Nat.blt 0 X && kinds.all fun k => Nat.blt k.1 X

/-- **The probability that no output is flipped is a curve** with these numbers. -/
theorem zeros_series (counted : tally kinds ((seen W).map (kindOf (kinds.map (·.1)))) = true) (small : smaller X kinds = true) :
    Curve (fun x => likely (quiet D) x W 0) (noErrors kinds) id (fun k => counts (quiet D) (kindOf (kinds.map (·.1))) (seen W) 0 k) (1 / X) := by
  simp only [smaller, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true] at small
  obtain ⟨X₀, below⟩ := small
  set κ := kindOf (kinds.map (·.1)) with hκ
  have all : ∀ c ∈ seen W, Curves.rate c ≤ κ c ∧ κ c * (1 / X : ℝ) < 1 := fun c hc => ⟨rate_le_kindOf _ c, by
    have mem : κ c ∈ kinds.map (·.1) := by
      by_contra no
      have e := tally_prod (R := ℕ) (fun ρ => if ρ ∈ kinds.map (·.1) then 1 else 0) counted
      rw [List.prod_eq_one (l := kinds.map _) fun a ha => by
        obtain ⟨k, hk, rfl⟩ := List.mem_map.1 ha
        show (if k.1 ∈ kinds.map (·.1) then 1 else 0) ^ k.2 = 1
        rw [if_pos (List.mem_map_of_mem hk), one_pow]] at e
      refine absurd (List.prod_eq_zero (List.mem_map.2 ⟨κ c, List.mem_map_of_mem hc, if_neg no⟩)) (by rw [e]; exact one_ne_zero)
    obtain ⟨k, hk, e⟩ := List.mem_map.1 mem
    rw [mul_one_div, div_lt_one (Nat.cast_pos.2 X₀), ← e]
    exact_mod_cast below k hk⟩
  have curve := Curve.of_places (quiet D) all
  rw [show (fun x : ℝ => noError κ x (seen W)) = noErrors kinds from funext fun x => noErrors_eq counted x] at curve
  simpa only [likely_seen] using curve

/-- **Both ends for every `x ≤ 1/X`**, from the numbers and one value -/
theorem zeros_ends_for {N : ℕ → ℕ} {f : ℝ → ℝ} (curve : Curve f (noErrors kinds) id (fun k => N k) (1 / X)) (first : ∀ k < T.length, N k = T.getD k 0) {most den : ℕ} (at_top : f (1 / X) ≤ most / den)
    (last : covers X den kinds T K most = true) {x : ℝ} (x0 : 0 ≤ x) (x1 : x ≤ 1 / X) :
    noErrors kinds x * poly T x ≤ f x ∧ f x ≤ noErrors kinds x * (poly T x + K * x ^ T.length) := by
  simp only [covers, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, List.all_eq_true] at last
  obtain ⟨⟨⟨X₀, den₀⟩, below⟩, last⟩ := last
  have den₀ : (0 : ℝ) < den := Nat.cast_pos.2 den₀
  have none₀ : 0 < noErrors kinds (1 / X : ℝ) := by
    rw [noErrors_at X₀ below]
    refine div_pos (Nat.cast_pos.2 (List.prod_pos fun a ha => ?_)) (by positivity)
    obtain ⟨k, hk, rfl⟩ := List.mem_map.1 ha
    exact Nat.pow_pos (Nat.sub_pos_of_lt (below k hk))
  have low := curve.lower (m := T.length) (c := fun k => (T.getD k 0 : ℝ)) (fun k hk => by rw [first k hk]) x0 x1
  have high := curve.upper (m := T.length) (c := fun k => (T.getD k 0 : ℝ)) (d := fun k => (T.getD k 0 : ℝ)) (K := K) (fun k hk => by rw [first k hk]) (fun k hk => by rw [first k hk])
    none₀ (by simp only [id]; positivity) (by
      simp only [id]
      rw [← poly_eq, scaledBy_eq X₀, noErrors_at X₀ below]
      refine at_top.trans ?_
      have last : ((most * (X ^ (kinds.map (·.2)).sum * X ^ T.length) : ℕ) : ℝ) ≤ ((den * ((kinds.map fun k => (X - k.1) ^ k.2).prod * (scaledBy X T + K)) : ℕ) : ℝ) :=
        Nat.cast_le.2 last
      have pos : (0 : ℝ) < X := Nat.cast_pos.2 X₀
      rw [one_div, inv_pow, ← div_eq_mul_inv, ← add_div, div_mul_div_comm, div_le_div_iff₀ (by positivity) (by positivity)]
      push_cast at last ⊢
      linarith) x0 x1
  simp only [id, ← poly_eq] at low high
  exact ⟨low, high⟩
end
end LogicalQ.Noise.Spectrum
