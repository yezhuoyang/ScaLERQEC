import LogicalQ.Digits
import LogicalQ.RateCurve
import LogicalQ.Characters
import Mathlib.Data.ZMod.Basic
import Mathlib.Algebra.Order.Ring.GeomSum
/-!
# The coefficients of a rate, from sums of signs

The event is `Z = 0 ∧ g(Y)`, where `Z` are `r` parities of the outputs and `Y` are `s` other ones.  Such an event is a sum of signs over all sets `χ` of these parities (`event_sum`), and for one set the mean of
the sign is a product over the places (`char_sum`).  At each place the sign changes for no error, or for errors with the same total `c` for all sets `χ` where it changes: 8 of 15 for
`DEPOLARIZE2`, 10 of 15 for `DEPOLARIZE1`, and all for a flipped result.  So the product is

    (1 + S·x)^(n − i − j − k) · (1 + S·x − 2c₀·x)^i · (1 + S·x − 2c₁·x)^j · (1 + S·x − 2c₂·x)^k

and the kernel only counts `i`, `j`, `k`, for all `χ` at once: one large number has a lane for each `χ` (`gather`).  Then it puts a large number `B` in the place of `x` and adds up (`blocks`).
The digits of the sum are the coefficients (`Digits.digit`).
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Signs
open Finset Characters
open LerProof (force force_eq Factors.Test Factors.read Factors.read_zero Factors.read_xor Factors.read_lt)

/-! ## Signs -/
section signs
variable (R : Type*) [CommRing R]

/-- `(−1)^(χ·v)` -/
def sgn (N χ v : ℕ) : R := if oddIn N χ v then -1 else 1

variable {R}
theorem sgn_xor (N χ a b : ℕ) : sgn R N χ (a ^^^ b) = sgn R N χ a * sgn R N χ b := by
  unfold sgn; rw [oddIn_xor]; cases oddIn N χ a <;> cases oddIn N χ b <;> simp
theorem sgn_zero (N χ : ℕ) : sgn R N χ 0 = 1 := by simp [sgn, oddIn_zero]

theorem sum_sgn (N v : ℕ) : ∑ χ ∈ range (2 ^ N), sgn R N χ v = if v % 2 ^ N = 0 then 2 ^ N else 0 := by
  have ints : ∑ χ ∈ range (2 ^ N), sgn ℤ N χ v = if v % 2 ^ N = 0 then 2 ^ N else 0 := by
    have e : ∀ χ, ((sgn ℤ N χ v : ℤ) : ℝ) = Characters.sign N χ v := fun χ => by unfold sgn Characters.sign; split_ifs <;> simp
    have := sum_sign v N
    simp only [← e] at this
    split_ifs at this ⊢ <;> exact_mod_cast this
  have e : ∀ χ, ((sgn ℤ N χ v : ℤ) : R) = sgn R N χ v := fun χ => by unfold sgn; split_ifs <;> simp
  have := congrArg (Int.cast : ℤ → R) ints
  rw [Int.cast_sum] at this
  simp only [e] at this
  rw [this]; split_ifs <;> simp

/-- The mean of a sign is a product over the places. -/
theorem char_sum {N : ℕ} {f : ℕ → R} (one : f 0 = 1) (mul : ∀ a b, f (a ^^^ b) = f a * f b) {T : List (R × List (ℕ × R))} (small : ∀ r ∈ T, ∀ a ∈ r.2, a.1 < 2 ^ N) {v : ℕ} (hv : v < 2 ^ N) :
    ∑ w ∈ range (2 ^ N), f w * weight T (w ^^^ v) = f v * (T.map fun r => r.1 + (r.2.map fun a => a.2 * f a.1).sum).prod := by
  induction T generalizing v with
  | nil =>
    have zero : ∀ w : ℕ, w ^^^ v = 0 ↔ w = v := fun w =>
      ⟨fun h => by rw [← Nat.xor_zero w, ← Nat.xor_self v, ← Nat.xor_assoc, h, Nat.zero_xor], fun h => by rw [h, Nat.xor_self]⟩
    simp only [weight, zero, mul_ite, mul_one, mul_zero, List.map_nil, List.prod_nil]
    rw [sum_ite_eq' _ _ f, if_pos (mem_range.2 hv)]
  | cons r T ih =>
    replace ih := fun {v : ℕ} (hv : v < 2 ^ N) => ih (List.forall_mem_cons.1 small).2 hv
    replace small := (List.forall_mem_cons.1 small).1
    obtain ⟨q, l⟩ := r
    have parts : ∑ w ∈ range (2 ^ N), f w * (l.map fun a => a.2 * weight T (w ^^^ v ^^^ a.1)).sum = f v * (l.map fun a => a.2 * f a.1).sum * (T.map fun r => r.1 + (r.2.map fun a => a.2 * f a.1).sum).prod := by
      induction l with
      | nil => simp
      | cons a l ih' =>
        simp only [List.mem_cons, forall_eq_or_imp] at small
        simp only [List.map_cons, List.sum_cons, mul_add, sum_add_distrib, ih' small.2, add_mul]
        congr 1
        have : ∀ w, f w * (a.2 * weight T (w ^^^ v ^^^ a.1)) = a.2 * (f w * weight T (w ^^^ (v ^^^ a.1))) := fun w => by rw [Nat.xor_assoc]; ring
        simp only [this]
        rw [← mul_sum, ih (Nat.xor_lt_two_pow hv small.1), mul]; ring
    simp only [weight, mul_add, sum_add_distrib, List.map_cons, List.prod_cons, parts]
    have : ∀ w, f w * (q * weight T (w ^^^ v)) = q * (f w * weight T (w ^^^ v)) := fun w => by ring
    simp only [this]
    rw [← mul_sum, ih hv]; ring

theorem oddIn_join {r z : ℕ} (hz : z < 2 ^ r) (y u : ℕ) : ∀ s, oddIn (r + s) (z + 2 ^ r * y) u = (oddIn r z u ^^ oddIn s y (u / 2 ^ r))
  | 0 => by
    rw [Nat.add_zero, oddIn, Bool.xor_false]
    exact oddIn_congr fun i hi => by rw [Nat.add_comm, Nat.testBit_two_pow_mul_add _ hz, if_pos hi]
  | s + 1 => by
    rw [← Nat.add_assoc, oddIn, oddIn, oddIn_join hz y u s, Nat.add_comm z, Nat.testBit_two_pow_mul_add _ hz, if_neg (by omega), Nat.add_sub_cancel_left, Nat.testBit_div_two_pow, Nat.add_comm s r]
    cases y.testBit s <;> cases u.testBit (r + s) <;> cases oddIn r z u <;> cases oddIn s y (u / 2 ^ r) <;> rfl

/-- **An event is a sum of signs**: the first `r` bits of `u` are 0, and `g` holds for the others. -/
theorem event_sum (r s : ℕ) (g : ℕ → Bool) {u : ℕ} (hu : u / 2 ^ r < 2 ^ s) :
    ∑ y ∈ range (2 ^ s), (∑ w ∈ range (2 ^ s), if g w then sgn R s y w else 0) * ∑ z ∈ range (2 ^ r), sgn R (r + s) (z + 2 ^ r * y) u =
      2 ^ (r + s) * if u % 2 ^ r = 0 ∧ g (u / 2 ^ r) = true then 1 else 0 := by
  have join : ∀ y, ∑ z ∈ range (2 ^ r), sgn R (r + s) (z + 2 ^ r * y) u = (if u % 2 ^ r = 0 then 2 ^ r else 0) * sgn R s y (u / 2 ^ r) := fun y => by
    rw [← sum_sgn, sum_mul]
    refine sum_congr rfl fun z hz => ?_
    unfold sgn; rw [oddIn_join (mem_range.1 hz)]
    cases oddIn r z u <;> cases oddIn s y (u / 2 ^ r) <;> simp
  have move : ∀ y, (∑ w ∈ range (2 ^ s), if g w then sgn R s y w else 0) * ((if u % 2 ^ r = 0 then 2 ^ r else 0) * sgn R s y (u / 2 ^ r)) =
      (if u % 2 ^ r = 0 then 2 ^ r else 0) * ∑ w ∈ range (2 ^ s), if g w then sgn R s y (w ^^^ (u / 2 ^ r)) else 0 := fun y => by
    rw [sum_mul, mul_sum]
    refine sum_congr rfl fun w _ => ?_
    rw [sgn_xor]; split_ifs <;> ring
  have only : ∑ y ∈ range (2 ^ s), ∑ w ∈ range (2 ^ s), (if g w then sgn R s y (w ^^^ (u / 2 ^ r)) else 0) = if g (u / 2 ^ r) then 2 ^ s else 0 := by
    rw [sum_comm, sum_eq_single_of_mem _ (mem_range.2 hu)]
    · split_ifs with h
      · rw [sum_sgn, Nat.xor_self, Nat.zero_mod, if_pos rfl]
      · simp
    · intro w hw ne
      split_ifs with h
      · rw [sum_sgn, if_neg]
        rw [Nat.mod_eq_of_lt (Nat.xor_lt_two_pow (mem_range.1 hw) hu)]
        exact fun e => ne (by rw [← Nat.xor_zero w, ← Nat.xor_self (u / 2 ^ r), ← Nat.xor_assoc, e, Nat.zero_xor])
      · simp
  simp only [join, move]
  rw [← mul_sum, only, pow_add]
  by_cases h : u % 2 ^ r = 0 <;> by_cases h' : g (u / 2 ^ r) = true <;> simp [h, h']
end signs

/-! ## Lanes: one number for each set `χ` -/

/-- One large number with the lane `f χ` for each of the `2^N` sets `χ` -/
def lanes (L : ℕ) (f : ℕ → ℕ) (N : ℕ) : ℕ := ∑ χ ∈ range (2 ^ N), f χ * L ^ χ

section lanes
variable {L : ℕ}
theorem lanes_succ (f : ℕ → ℕ) (N : ℕ) : lanes L f (N + 1) = lanes L f N + L ^ 2 ^ N * lanes L (fun χ => f (2 ^ N + χ)) N := by
  rw [lanes, pow_succ, mul_two, sum_range_add, lanes, lanes, mul_sum]
  congr 1
  exact sum_congr rfl fun χ _ => by rw [pow_add]; ring
theorem lanes_congr {f g : ℕ → ℕ} {N : ℕ} (h : ∀ χ < 2 ^ N, f χ = g χ) : lanes L f N = lanes L g N := sum_congr rfl fun χ hχ => by rw [h χ (mem_range.1 hχ)]
theorem lanes_add (f g : ℕ → ℕ) (N : ℕ) : lanes L (fun χ => f χ + g χ) N = lanes L f N + lanes L g N := by simp only [lanes, add_mul, sum_add_distrib]
theorem lanes_mul (c : ℕ) (f : ℕ → ℕ) (N : ℕ) : lanes L (fun χ => c * f χ) N = c * lanes L f N := by simp only [lanes, mul_sum, mul_assoc]
theorem half (f : ℕ → ℕ) {N : ℕ} (h : ∀ χ < 2 ^ (N + 1), f χ < L) : (∀ χ < 2 ^ N, f χ < L) ∧ ∀ χ < 2 ^ N, f (2 ^ N + χ) < L :=
  ⟨fun χ hχ => h χ (by rw [pow_succ]; omega), fun χ hχ => h _ (by rw [pow_succ]; omega)⟩
theorem lanes_lt : ∀ {N : ℕ} {f : ℕ → ℕ}, (∀ χ < 2 ^ N, f χ < L) → lanes L f N < L ^ 2 ^ N
  | 0, f, h => by simpa [lanes] using h 0 (by simp)
  | N + 1, f, h => by
    obtain ⟨h1, h2⟩ := half f h
    have a := lanes_lt h1; have b := lanes_lt h2
    rw [lanes_succ, pow_succ, pow_mul, pow_two]
    calc _ < L ^ 2 ^ N + L ^ 2 ^ N * lanes L (fun χ => f (2 ^ N + χ)) N := Nat.add_lt_add_right a _
      _ = L ^ 2 ^ N * (lanes L (fun χ => f (2 ^ N + χ)) N + 1) := by ring
      _ ≤ _ := Nat.mul_le_mul_left _ b
theorem lanes_low {f : ℕ → ℕ} {N : ℕ} (h : ∀ χ < 2 ^ N, f χ < L) : lanes L f (N + 1) % L ^ 2 ^ N = lanes L f N := by
  rw [lanes_succ, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (lanes_lt h)]
theorem lanes_high {f : ℕ → ℕ} {N : ℕ} (hL : 0 < L) (h : ∀ χ < 2 ^ N, f χ < L) : lanes L f (N + 1) / L ^ 2 ^ N = lanes L (fun χ => f (2 ^ N + χ)) N := by
  rw [lanes_succ, Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt (lanes_lt h), Nat.zero_add]
theorem lanes_inj (hL : 0 < L) : ∀ {N : ℕ} {f g : ℕ → ℕ}, (∀ χ < 2 ^ N, f χ < L) → (∀ χ < 2 ^ N, g χ < L) → lanes L f N = lanes L g N → ∀ χ < 2 ^ N, f χ = g χ
  | 0, f, g, _, _, e, χ, hχ => by
    obtain rfl : χ = 0 := by simpa using hχ
    simpa [lanes] using e
  | N + 1, f, g, hf, hg, e, χ, hχ => by
    obtain ⟨f1, f2⟩ := half f hf; obtain ⟨g1, g2⟩ := half g hg
    have low := lanes_low f1 ▸ lanes_low g1 ▸ congrArg (· % L ^ 2 ^ N) e
    have high := lanes_high hL f1 ▸ lanes_high hL g1 ▸ congrArg (· / L ^ 2 ^ N) e
    by_cases h : χ < 2 ^ N
    · exact lanes_inj hL f1 g1 low χ h
    · have := lanes_inj hL f2 g2 high (χ - 2 ^ N) (by rw [pow_succ] at hχ; omega)
      rwa [show 2 ^ N + (χ - 2 ^ N) = χ by omega] at this

/-- A 1 in each lane -/
def ones (L N : ℕ) : ℕ := (L ^ 2 ^ N - 1) / (L - 1)
theorem ones_eq (hL : 2 ≤ L) (N : ℕ) : ones L N = lanes L (fun _ => 1) N := by
  rw [ones, lanes, ← Nat.geomSum_eq hL]; simp

/-- **Lanes with 0 and 1**, if nothing is left without the lowest bits -/
theorem lanes_bits {w : ℕ} (hw : 0 < w) : ∀ {N b : ℕ}, b &&& lanes (2 ^ w) (fun _ => 1) N = b → ∃ β : ℕ → ℕ, (∀ χ, β χ ≤ 1) ∧ b = lanes (2 ^ w) β N
  | 0, b, h => by
    have : b % 2 = b := by simpa [lanes, Nat.and_one_is_mod] using h
    exact ⟨fun _ => b, fun _ => by dsimp only; omega, by simp [lanes]⟩
  | N + 1, b, h => by
    have hL : 1 < 2 ^ w := Nat.one_lt_two_pow hw.ne'
    have one : ∀ χ < 2 ^ N, (fun _ => 1 : ℕ → ℕ) χ < 2 ^ w := fun _ _ => hL
    have e : (2 ^ w) ^ 2 ^ N = 2 ^ (w * 2 ^ N) := by rw [← pow_mul]
    have low := congrArg (· % 2 ^ (w * 2 ^ N)) h
    have high := congrArg (· / 2 ^ (w * 2 ^ N)) h
    simp only [Nat.and_mod_two_pow, Nat.and_div_two_pow] at low high
    rw [← e, lanes_low one] at low
    rw [← e, lanes_high (by positivity) one] at high
    obtain ⟨β, h1, e1⟩ := lanes_bits hw low
    obtain ⟨γ, h2, e2⟩ := lanes_bits hw high
    refine ⟨fun χ => if χ < 2 ^ N then β χ else γ (χ - 2 ^ N), fun χ => by dsimp only; split_ifs; exacts [h1 _, h2 _], ?_⟩
    rw [lanes_succ, lanes_congr (g := β) fun χ hχ => if_pos hχ, lanes_congr (f := fun χ => if 2 ^ N + χ < 2 ^ N then _ else _) (g := γ) fun χ _ => by
      dsimp only; rw [if_neg (by omega), Nat.add_sub_cancel_left], ← e1, ← e2, Nat.mod_add_div]
end lanes

/-! ## What the kernel does -/

/-! These functions are written with the recursors of `ℕ` and `List`, because the kernel is faster with them than with equations.  The equations stand after each of them. -/

/-- The lanes with 1 where `χ` and `v` have an odd number of common bits -/
noncomputable def par (L v : ℕ) : ℕ → ℕ :=
  Nat.rec 0 fun N before => force before fun a => Nat.add a (Nat.mul (Nat.pow L (Nat.pow 2 N)) (cond (v.testBit N) (Nat.sub (ones L N) a) a))
theorem par_zero (L v : ℕ) : par L v 0 = 0 := rfl
theorem par_succ (L v N : ℕ) : par L v (N + 1) = force (par L v N) fun a => Nat.add a (Nat.mul (Nat.pow L (Nat.pow 2 N)) (bif v.testBit N then Nat.sub (ones L N) a else a)) := rfl

/-- The shares of the errors in `l` whose sign changes, for each `χ` -/
noncomputable def shares (L N : ℕ) : List (ℕ × ℕ) → ℕ := List.rec 0 fun a _ rest => force a.1 fun v => Nat.add (Nat.mul a.2 (par L v N)) rest
theorem shares_nil (L N : ℕ) : shares L N [] = 0 := rfl
theorem shares_cons (L N : ℕ) (a : ℕ × ℕ) (l : List (ℕ × ℕ)) : shares L N (a :: l) = force a.1 fun v => Nat.add (Nat.mul a.2 (par L v N)) (shares L N l) := rfl

/-- One more error, with the other ones for the same parities -/
noncomputable def put (v s : ℕ) : List (ℕ × ℕ) → (List (ℕ × ℕ) → Bool) → Bool :=
  List.rec (fun k => k [(v, s)]) fun a l rest k => cond (Nat.beq a.1 v) (force (Nat.add a.2 s) fun t => k ((v, t) :: l)) (rest fun l => k (a :: l))
theorem put_nil (v s : ℕ) (k : List (ℕ × ℕ) → Bool) : put v s [] k = k [(v, s)] := rfl
theorem put_cons (v s : ℕ) (a : ℕ × ℕ) (l : List (ℕ × ℕ)) (k : List (ℕ × ℕ) → Bool) :
    put v s (a :: l) k = bif Nat.beq a.1 v then force (Nat.add a.2 s) fun t => k ((v, t) :: l) else put v s l fun l => k (a :: l) := rfl

/-- The errors of a place with their parities, for those that change one.  Errors that change the same are one error. -/
noncomputable def look (φ : List (List ℕ)) : List (ℕ × ℕ) → List (ℕ × ℕ) → (List (ℕ × ℕ) → Bool) → Bool :=
  List.rec (fun K k => k K) fun a _ rest K k => force a.1 fun u => force (Factors.read φ u) fun v => cond (Nat.beq v 0) (rest K k) (force a.2 fun s => put v s K fun K => rest K k)
theorem look_nil (φ : List (List ℕ)) (K : List (ℕ × ℕ)) (k : List (ℕ × ℕ) → Bool) : look φ [] K k = k K := rfl
theorem look_cons (φ : List (List ℕ)) (a : ℕ × ℕ) (l K : List (ℕ × ℕ)) (k : List (ℕ × ℕ) → Bool) :
    look φ (a :: l) K k = force a.1 fun u => force (Factors.read φ u) fun v => bif Nat.beq v 0 then look φ l K k else force a.2 fun s => put v s K fun K => look φ l K k := rfl

/-- One place after the other: `cls l = i` says that the signs of the errors in `l` change for the shares 0 or `c`, and `c` is number `i` of the three numbers in `C`.  Then the lanes of `A` where they
change get 1, 512 or 512². -/
noncomputable def gather (φ : List (List ℕ)) (L N o : ℕ) (C : ℕ × ℕ × ℕ) (cls : List (ℕ × ℕ) → ℕ) : Shares → ℕ → (ℕ → Bool) → Bool :=
  List.rec (fun A k => k A) fun l _ rest A k => look φ l [] fun K => force (shares L N K) fun R => force (match cls l with | 0 => C.1 | 1 => C.2.1 | _ => C.2.2) fun c => force (Nat.div R c) fun b =>
    and (Nat.beq (Nat.mul c b) R) (and (Nat.beq (Nat.land b o) b) (force (Nat.add A (Nat.mul (match cls l with | 0 => 1 | 1 => 512 | _ => 262144) b)) fun A => rest A k))
theorem gather_nil (φ : List (List ℕ)) (L N o : ℕ) (C : ℕ × ℕ × ℕ) (cls : List (ℕ × ℕ) → ℕ) (A : ℕ) (k : ℕ → Bool) : gather φ L N o C cls [] A k = k A := rfl
theorem gather_cons (φ : List (List ℕ)) (L N o : ℕ) (C : ℕ × ℕ × ℕ) (cls : List (ℕ × ℕ) → ℕ) (l : List (ℕ × ℕ)) (U : Shares) (A : ℕ) (k : ℕ → Bool) : gather φ L N o C cls (l :: U) A k =
    look φ l [] fun K => force (shares L N K) fun R => force (match cls l with | 0 => C.1 | 1 => C.2.1 | _ => C.2.2) fun c => force (Nat.div R c) fun b =>
      Nat.beq (Nat.mul c b) R && (Nat.beq (Nat.land b o) b && force (Nat.add A (Nat.mul (match cls l with | 0 => 1 | 1 => 512 | _ => 262144) b)) fun A => gather φ L N o C cls U A k) := rfl

/-- The sum of `f` over all lanes.  The kernel remembers `f A` for each number `A`, if it stands in a sum. -/
noncomputable def collect (L : ℕ) (f : ℕ → ℕ) : ℕ → ℕ → ℕ :=
  Nat.rec (fun A => Nat.add (f A) 0) fun N half A => force (Nat.pow L (Nat.pow 2 N)) fun P => Nat.add (force (Nat.mod A P) half) (force (Nat.div A P) half)
theorem collect_zero (L : ℕ) (f : ℕ → ℕ) (A : ℕ) : collect L f 0 A = f A := rfl
theorem collect_succ (L : ℕ) (f : ℕ → ℕ) (N A : ℕ) :
    collect L f (N + 1) A = force (Nat.pow L (Nat.pow 2 N)) fun P => Nat.add (force (Nat.mod A P) (collect L f N)) (force (Nat.div A P) (collect L f N)) := rfl

/-- For each of the `2^s` parts of `A` a coefficient from the lanes of `D` -/
noncomputable def blocks (L L' : ℕ) (f coef : ℕ → ℕ) (r : ℕ) : ℕ → ℕ → ℕ → ℕ :=
  Nat.rec (fun D A => force (coef D) fun c => cond (Nat.beq c 0) 0 (Nat.mul c (collect L f r A))) fun s half D A =>
    force (Nat.pow L (Nat.pow 2 (Nat.add r s))) fun P => force (Nat.pow L' (Nat.pow 2 s)) fun P' =>
      Nat.add (force (Nat.mod D P') fun D => force (Nat.mod A P) (half D)) (force (Nat.div D P') fun D => force (Nat.div A P) (half D))
theorem blocks_zero (L L' : ℕ) (f coef : ℕ → ℕ) (r D A : ℕ) : blocks L L' f coef r 0 D A = force (coef D) fun c => bif Nat.beq c 0 then 0 else Nat.mul c (collect L f r A) := rfl
theorem blocks_succ (L L' : ℕ) (f coef : ℕ → ℕ) (r s D A : ℕ) : blocks L L' f coef r (s + 1) D A =
    force (Nat.pow L (Nat.pow 2 (Nat.add r s))) fun P => force (Nat.pow L' (Nat.pow 2 s)) fun P' =>
      Nat.add (force (Nat.mod D P') fun D => force (Nat.mod A P) (blocks L L' f coef r s D)) (force (Nat.div D P') fun D => force (Nat.div A P) (blocks L L' f coef r s D)) := rfl

/-- The product for one `χ`: `A` says how many factors are `b₁`, `b₂` and `b₃`, and the other ones of all `n` are `b₀`. -/
noncomputable def term (Q n b₀ b₁ b₂ b₃ A : ℕ) : ℕ :=
  force (Nat.mod A 512) fun i => force (Nat.mod (Nat.div A 512) 512) fun j => force (Nat.div A 262144) fun k =>
    Nat.mod (Nat.mul (Nat.pow b₀ (Nat.sub n (Nat.add i (Nat.add j k)))) (Nat.mul (Nat.pow b₁ i) (Nat.mul (Nat.pow b₂ j) (Nat.pow b₃ k)))) Q

section right
variable {L : ℕ}
theorem par_eq (hL : 2 ≤ L) (v : ℕ) : ∀ N, par L v N = lanes L (fun χ => if oddIn N χ v then 1 else 0) N
  | 0 => by simp [par_zero, lanes, oddIn]
  | N + 1 => by
    have low : ∀ χ < 2 ^ N, (if oddIn (N + 1) χ v then 1 else 0 : ℕ) = if oddIn N χ v then 1 else 0 := fun χ h => by
      rw [oddIn, Nat.testBit_lt_two_pow h]; simp
    have high : ∀ χ < 2 ^ N, (if oddIn (N + 1) (2 ^ N + χ) v then 1 else 0 : ℕ) = if v.testBit N then 1 - (if oddIn N χ v then 1 else 0) else if oddIn N χ v then 1 else 0 := fun χ h => by
      rw [oddIn, Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow h, oddIn_congr (χ' := χ) fun i hi => Nat.testBit_two_pow_add_gt hi χ]
      cases v.testBit N <;> cases oddIn N χ v <;> simp
    rw [par_succ, force_eq, par_eq hL v N, lanes_succ, lanes_congr low, lanes_congr high]
    show lanes L _ N + L ^ 2 ^ N * (bif v.testBit N then ones L N - lanes L _ N else lanes L _ N) = _
    congr 2
    cases v.testBit N
    · simp
    · simp only [cond_true, if_true]
      have : lanes L (fun _ => 1) N = lanes L (fun χ => 1 - if oddIn N χ v then 1 else 0) N + lanes L (fun χ => if oddIn N χ v then 1 else 0) N := by
        rw [← lanes_add]; exact lanes_congr fun χ _ => by split_ifs <;> rfl
      rw [ones_eq hL, this, Nat.add_sub_cancel]

/-- The share of the errors in `l` whose sign changes for `χ` -/
def oddOf (N χ : ℕ) (l : List (ℕ × ℕ)) : ℕ := (l.map fun a => a.2 * if oddIn N χ a.1 then 1 else 0).sum
theorem oddOf_le (N χ : ℕ) (l : List (ℕ × ℕ)) : oddOf N χ l ≤ (l.map (·.2)).sum := by
  refine List.sum_le_sum fun a _ => ?_
  split_ifs <;> simp
theorem oddOf_cons (N χ : ℕ) (a : ℕ × ℕ) (l : List (ℕ × ℕ)) : oddOf N χ (a :: l) = a.2 * (if oddIn N χ a.1 then 1 else 0) + oddOf N χ l := by simp [oddOf]
theorem shares_eq (hL : 2 ≤ L) (N : ℕ) : ∀ l, shares L N l = lanes L (fun χ => oddOf N χ l) N
  | [] => by simp [shares_nil, oddOf, lanes]
  | a :: l => by
    rw [shares_cons, force_eq]
    show a.2 * par L a.1 N + shares L N l = _
    rw [shares_eq hL N l, par_eq hL, ← lanes_mul, ← lanes_add]
    simp [oddOf]

theorem put_is (v s : ℕ) : ∀ l, ∃ l', (∀ k, put v s l k = k l') ∧ (∀ N χ, oddOf N χ l' = s * (if oddIn N χ v then 1 else 0) + oddOf N χ l) ∧ (l'.map (·.2)).sum = s + (l.map (·.2)).sum
  | [] => ⟨[(v, s)], fun _ => rfl, fun N χ => oddOf_cons .., by simp⟩
  | a :: l => by
    obtain ⟨l', h1, h2, h3⟩ := put_is v s l
    cases e : Nat.beq a.1 v with
    | true =>
      obtain rfl := Nat.eq_of_beq_eq_true e
      refine ⟨(a.1, a.2 + s) :: l, fun k => ?_, fun N χ => ?_, ?_⟩
      · rw [put_cons, e, cond_true, force_eq]; rfl
      · rw [oddOf_cons, oddOf_cons]; ring
      · simp only [List.map_cons, List.sum_cons]; ring
    | false =>
      refine ⟨a :: l', fun k => ?_, fun N χ => ?_, ?_⟩
      · rw [put_cons, e, cond_false, h1]
      · rw [oddOf_cons, oddOf_cons, h2]; ring
      · simp only [List.map_cons, List.sum_cons, h3]; ring
theorem look_is (φ : List (List ℕ)) : ∀ l K, ∃ l', (∀ k, look φ l K k = k l') ∧ (∀ N χ, oddOf N χ l' = oddOf N χ K + oddOf N χ (l.map fun a => (Factors.read φ a.1, a.2))) ∧
    (l'.map (·.2)).sum ≤ (K.map (·.2)).sum + (l.map (·.2)).sum
  | [], K => ⟨K, fun _ => rfl, fun N χ => by simp [oddOf], by simp⟩
  | a :: l, K => by
    cases e : Nat.beq (Factors.read φ a.1) 0 with
    | true =>
      obtain ⟨l', h1, h2, h3⟩ := look_is φ l K
      refine ⟨l', fun k => ?_, fun N χ => ?_, ?_⟩
      · rw [look_cons, force_eq, force_eq, e, cond_true, h1]
      · rw [h2, List.map_cons, oddOf_cons, Nat.eq_of_beq_eq_true e, oddIn_zero]; simp
      · simp only [List.map_cons, List.sum_cons]; omega
    | false =>
      obtain ⟨K', p1, p2, p3⟩ := put_is (Factors.read φ a.1) a.2 K
      obtain ⟨l', h1, h2, h3⟩ := look_is φ l K'
      refine ⟨l', fun k => ?_, fun N χ => ?_, ?_⟩
      · rw [look_cons, force_eq, force_eq, e, cond_false, force_eq, p1, h1]
      · rw [h2, p2, List.map_cons, oddOf_cons]; ring
      · rw [p3] at h3; simp only [List.map_cons, List.sum_cons]; omega

/-- The rows of `U` with the parities in the place of the outputs -/
abbrev seen (φ : List (List ℕ)) (U : Shares) : Shares := U.map (·.map fun a => (Factors.read φ a.1, a.2))

/-- What `gather` has found about the places `U`: the lanes count the places where the sign changes, and for each function `F` of these shares the product over the places is a product of powers. -/
structure Counted (L N : ℕ) (C : ℕ × ℕ × ℕ) (U : Shares) (A : ℕ) (i j k : ℕ → ℕ) : Prop where
  lanes : A = lanes L (fun χ => i χ + 512 * j χ + 262144 * k χ) N
  few : ∀ χ, i χ + (j χ + k χ) ≤ U.length
  prod : ∀ {R : Type} [CommRing R] (F : ℕ → R), ∀ χ < 2 ^ N, (U.map fun l => F (oddOf N χ l)).prod = F 0 ^ (U.length - (i χ + (j χ + k χ))) * (F C.1 ^ i χ * (F C.2.1 ^ j χ * F C.2.2 ^ k χ))

theorem gather_right {φ : List (List ℕ)} {w N S : ℕ} (hw : 0 < w) {C : ℕ × ℕ × ℕ} (hC : C.1 < 2 ^ w ∧ C.2.1 < 2 ^ w ∧ C.2.2 < 2 ^ w) (hS : S < 2 ^ w) {cls : List (ℕ × ℕ) → ℕ} {k : ℕ → Bool} :
    ∀ {U done : Shares} {A : ℕ} {f g h : ℕ → ℕ}, (∀ l ∈ U, (l.map (·.2)).sum ≤ S) → Counted (2 ^ w) N C done A f g h → gather φ (2 ^ w) N (ones (2 ^ w) N) C cls U A k = true →
      ∃ A f g h, Counted (2 ^ w) N C (done ++ seen φ U) A f g h ∧ k A = true
  | [], done, A, f, g, h, _, c, ok => ⟨A, f, g, h, by rwa [seen, List.map_nil, List.append_nil], ok⟩
  | l₀ :: U, done, A, f, g, h, full, c, ok => by
    have hL : 2 ≤ 2 ^ w := by calc 2 = 2 ^ 1 := rfl
      _ ≤ _ := Nat.pow_le_pow_right two_pos hw
    obtain ⟨fl, full⟩ := List.forall_mem_cons.1 full
    rw [gather_cons] at ok
    obtain ⟨l₁, h1, h2, h3⟩ := look_is φ l₀ []
    rw [h1] at ok
    simp only [force_eq, Bool.and_eq_true] at ok
    obtain ⟨l, is⟩ : ∃ l, l = l₀.map fun a => (Factors.read φ a.1, a.2) := ⟨_, rfl⟩
    have h2 : ∀ N χ, oddOf N χ l₁ = oddOf N χ l := fun N χ => by rw [h2, is]; simp [oddOf]
    have fl : (l₁.map (·.2)).sum ≤ S := h3.trans (by simpa using fl)
    obtain ⟨ok1, ok2, ok⟩ := ok
    have ok1 := Nat.eq_of_beq_eq_true ok1
    have ok2 := Nat.eq_of_beq_eq_true ok2
    generalize Nat.div _ _ = b at ok ok1 ok2
    rw [ones_eq hL] at ok2
    obtain ⟨β, small, rfl⟩ := lanes_bits hw ok2
    rw [show done ++ seen φ (l₀ :: U) = (done ++ [l]) ++ seen φ U by simp [seen, is]]
    -- the shares of the place are `c` times the lanes of `β`
    have one (c' : ℕ) (hc : c' < 2 ^ w) (e : c' * lanes (2 ^ w) β N = shares (2 ^ w) N l₁) : ∀ χ < 2 ^ N, oddOf N χ l = c' * β χ := by
      simp only [← h2]
      rw [shares_eq hL, ← lanes_mul] at e
      refine fun χ hχ => (lanes_inj (by omega) (fun χ _ => ?_) (fun χ _ => ((oddOf_le N χ l₁).trans fl).trans_lt hS) e χ hχ).symm
      exact (Nat.mul_le_mul_left c' (small χ)).trans_lt (by rwa [mul_one])
    have len : (done ++ [l]).length = done.length + 1 := by simp
    have step {R : Type} [CommRing R] (F : ℕ → R) (χ : ℕ) : ((done ++ [l]).map fun l => F (oddOf N χ l)).prod = (done.map fun l => F (oddOf N χ l)).prod * F (oddOf N χ l) := by simp
    have each (c' χ : ℕ) {R : Type} [CommRing R] (F : ℕ → R) (b0 : β χ = 0 ∨ β χ = 1) : F (c' * β χ) = F 0 ^ (1 - β χ) * F c' ^ β χ := by
      rcases b0 with e | e <;> simp [e]
    have two (χ : ℕ) : β χ = 0 ∨ β χ = 1 := by have := small χ; omega
    generalize cls l₀ = q at ok ok1
    match q, ok, ok1 with
    | 0, ok, ok1 =>
      refine gather_right hw hC hS full (f := fun χ => f χ + β χ) (g := g) (h := h) ⟨?_, fun χ => ?_, fun F χ hχ => ?_⟩ ok
      · rw [c.lanes]; show lanes _ _ _ + 1 * lanes _ _ _ = _
        rw [one_mul, ← lanes_add]; exact lanes_congr fun χ _ => by ring
      · have := c.few χ; have := small χ; rw [len]; omega
      · have few := c.few χ
        rw [step, c.prod F χ hχ, one _ hC.1 ok1 χ hχ, each _ _ F (two χ), len]
        rcases two χ with e | e <;> simp only [e]
        · rw [show done.length + 1 - (f χ + 0 + (g χ + h χ)) = done.length - (f χ + (g χ + h χ)) + 1 by omega]; ring
        · rw [show done.length + 1 - (f χ + 1 + (g χ + h χ)) = done.length - (f χ + (g χ + h χ)) by omega]; ring
    | 1, ok, ok1 =>
      refine gather_right hw hC hS full (f := f) (g := fun χ => g χ + β χ) (h := h) ⟨?_, fun χ => ?_, fun F χ hχ => ?_⟩ ok
      · rw [c.lanes]; show lanes _ _ _ + 512 * lanes _ _ _ = _
        rw [← lanes_mul, ← lanes_add]; exact lanes_congr fun χ _ => by ring
      · have := c.few χ; have := small χ; rw [len]; omega
      · have few := c.few χ
        rw [step, c.prod F χ hχ, one _ hC.2.1 ok1 χ hχ, each _ _ F (two χ), len]
        rcases two χ with e | e <;> simp only [e]
        · rw [show done.length + 1 - (f χ + (g χ + 0 + h χ)) = done.length - (f χ + (g χ + h χ)) + 1 by omega]; ring
        · rw [show done.length + 1 - (f χ + (g χ + 1 + h χ)) = done.length - (f χ + (g χ + h χ)) by omega]; ring
    | _ + 2, ok, ok1 =>
      refine gather_right hw hC hS full (f := f) (g := g) (h := fun χ => h χ + β χ) ⟨?_, fun χ => ?_, fun F χ hχ => ?_⟩ ok
      · rw [c.lanes]; show lanes _ _ _ + 262144 * lanes _ _ _ = _
        rw [← lanes_mul, ← lanes_add]; exact lanes_congr fun χ _ => by ring
      · have := c.few χ; have := small χ; rw [len]; omega
      · have few := c.few χ
        rw [step, c.prod F χ hχ, one _ hC.2.2 ok1 χ hχ, each _ _ F (two χ), len]
        rcases two χ with e | e <;> simp only [e]
        · rw [show done.length + 1 - (f χ + (g χ + (h χ + 0))) = done.length - (f χ + (g χ + h χ)) + 1 by omega]; ring
        · rw [show done.length + 1 - (f χ + (g χ + (h χ + 1))) = done.length - (f χ + (g χ + h χ)) by omega]; ring

theorem collect_eq (hL : 0 < L) (f : ℕ → ℕ) : ∀ {N : ℕ} {g : ℕ → ℕ}, (∀ χ < 2 ^ N, g χ < L) → collect L f N (lanes L g N) = ∑ χ ∈ range (2 ^ N), f (g χ)
  | 0, g, _ => by simp [collect_zero, lanes]
  | N + 1, g, h => by
    obtain ⟨h1, h2⟩ := half g h
    rw [collect_succ, force_eq, force_eq, force_eq]
    show collect L f N (lanes L g (N + 1) % L ^ 2 ^ N) + collect L f N (lanes L g (N + 1) / L ^ 2 ^ N) = _
    rw [lanes_low h1, lanes_high hL h1, collect_eq hL f h1, collect_eq hL f h2, pow_succ, mul_two, sum_range_add]

theorem blocks_eq {L' : ℕ} (hL : 0 < L) (hL' : 0 < L') (f coef : ℕ → ℕ) (r : ℕ) : ∀ {s : ℕ} {d g : ℕ → ℕ}, (∀ y < 2 ^ s, d y < L') → (∀ χ < 2 ^ (r + s), g χ < L) →
    blocks L L' f coef r s (lanes L' d s) (lanes L g (r + s)) = ∑ y ∈ range (2 ^ s), coef (d y) * ∑ z ∈ range (2 ^ r), f (g (z + 2 ^ r * y))
  | 0, d, g, _, h => by
    have leaf : blocks L L' f coef r 0 (lanes L' d 0) (lanes L g r) = coef (lanes L' d 0) * collect L f r (lanes L g r) := by
      rw [blocks_zero, force_eq]
      cases e : Nat.beq (coef (lanes L' d 0)) 0
      · rfl
      · rw [Nat.eq_of_beq_eq_true e]; simp
    rw [Nat.add_zero, leaf, collect_eq hL f (N := r) h]; simp [lanes]
  | s + 1, d, g, h', h => by
    obtain ⟨h1, h2⟩ := half g (N := r + s) h
    obtain ⟨h3, h4⟩ := half d h'
    rw [blocks_succ]
    simp only [force_eq]
    show blocks L L' f coef r s (lanes L' d (s + 1) % L' ^ 2 ^ s) (lanes L g (r + s + 1) % L ^ 2 ^ (r + s)) + blocks L L' f coef r s (lanes L' d (s + 1) / L' ^ 2 ^ s) (lanes L g (r + s + 1) / L ^ 2 ^ (r + s)) = _
    rw [lanes_low h1, lanes_high hL h1, lanes_low h3, lanes_high hL' h3, blocks_eq hL hL' f coef r h3 h1, blocks_eq hL hL' f coef r h4 h2, pow_succ, mul_two, sum_range_add]
    congr 1
    refine sum_congr rfl fun y _ => ?_
    congr 1
    refine sum_congr rfl fun z _ => ?_
    congr 2; rw [pow_add]; ring
end right

/-! ## The coefficients of an event -/

/-- For each `y`: how many of the numbers `w < m` with `g w` have an odd number of common bits with `y` -/
noncomputable def weigh (L s : ℕ) (g : ℕ → Bool) : ℕ → ℕ
  | 0 => 0
  | m + 1 => Nat.add (weigh L s g m) (bif g m then par L m s else 0)
/-- How many numbers `w < m` have `g w` -/
def many (g : ℕ → Bool) : ℕ → ℕ
  | 0 => 0
  | m + 1 => Nat.add (many g m) (bif g m then 1 else 0)

/-- **The check of the kernel.**  The places are `U`, and together the errors at each of them have the share `S`.  The event says that the parities `Z` are 0 and that `g` holds for the parities `Y`.
`Ns` are its coefficients up to `M`, found with `2^b` in the place of `x`. -/
noncomputable def counts (U : Shares) (Z Y : List (List ℕ)) (g : Factors.Test) (S : ℕ) (C : ℕ × ℕ × ℕ) (cls : List (ℕ × ℕ) → ℕ) (b M : ℕ) (Ns : List ℕ) : Bool :=
  let φ := Z ++ Y; let r := Z.length; let s := Y.length; let n := U.length
  (U.all fun l => (l.map (·.2)).sum = S) && decide (n < 512 ∧ S < 2 ^ 27 ∧ (C.1 < 2 ^ 27 ∧ C.2.1 < 2 ^ 27 ∧ C.2.2 < 2 ^ 27) ∧ 0 < n * S ∧ 2 ^ (r + s) * (n * S) ^ M < 2 ^ b) &&
    gather φ (2 ^ 27) (r + s) (ones (2 ^ 27) (r + s)) C cls U 0 fun A =>
      force (2 ^ b) fun B => force (B ^ (M + 1)) fun Q => force (weigh (2 ^ (s + 1)) s g.at_ (2 ^ s)) fun D => force (many g.at_ (2 ^ s)) fun T =>
      force ((1 + S * B) % Q) fun b₀ => force ((1 + S * B + 2 * C.1 * (Q - B)) % Q) fun b₁ => force ((1 + S * B + 2 * C.2.1 * (Q - B)) % Q) fun b₂ => force ((1 + S * B + 2 * C.2.2 * (Q - B)) % Q) fun b₃ =>
      force (blocks (2 ^ 27) (2 ^ (s + 1)) (term Q n b₀ b₁ b₂ b₃) (fun d => Nat.mod (Nat.add T (Nat.mul (2 * (Q - 1)) d)) Q) r s D A) fun K =>
        (List.range (M + 1)).all fun k => Digits.digitOf B K k = 2 ^ (r + s) * Ns.getD k 0

section sound
theorem weigh_eq {L : ℕ} (hL : 2 ≤ L) (s : ℕ) (g : ℕ → Bool) : ∀ m, weigh L s g m = lanes L (fun y => ∑ w ∈ range m, if g w then (if oddIn s y w then 1 else 0) else 0) s
  | 0 => by simp [weigh, lanes]
  | m + 1 => by
    show weigh L s g m + (bif g m then par L m s else 0) = _
    simp only [sum_range_succ, lanes_add]
    rw [weigh_eq hL s g m, par_eq hL]
    cases g m <;> simp [lanes]
theorem many_eq (g : ℕ → Bool) : ∀ m, many g m = ∑ w ∈ range m, if g w then 1 else 0
  | 0 => rfl
  | m + 1 => by
    show many g m + (bif g m then 1 else 0) = _
    rw [sum_range_succ, many_eq g m]; cases g m <;> simp

theorem read_append (Z Y : List (List ℕ)) (v : ℕ) : Factors.read (Z ++ Y) v = Factors.read Z v + 2 ^ Z.length * Factors.read Y v := by
  induction Z with
  | nil => simp [Factors.read]
  | cons φ Z ih => simp only [List.cons_append, Factors.read, ih, List.length_cons, pow_succ]; ring

theorem swap_sums {R : Type} [CommRing R] (A B C : Finset ℕ) (c : ℕ → R) (f : ℕ → ℕ → ℕ → R) (w : ℕ → R) :
    ∑ y ∈ A, c y * ∑ z ∈ B, ∑ v ∈ C, f y z v * w v = ∑ v ∈ C, (∑ y ∈ A, c y * ∑ z ∈ B, f y z v) * w v := by
  simp only [sum_mul]
  rw [sum_comm (s := C)]
  refine sum_congr rfl fun y _ => ?_
  rw [sum_comm (s := B), mul_sum]
  exact sum_congr rfl fun v _ => by rw [← sum_mul, mul_assoc]

/-- The outputs `v < 2^N` for which the event happens -/
def event (N : ℕ) (Z Y : List (List ℕ)) (g : Factors.Test) : Finset ℕ := (range (2 ^ N)).filter fun v => Factors.read Z v = 0 ∧ g.at_ (Factors.read Y v) = true
/-- The table for `Digits`: at each place the errors have all shares together. -/
abbrev whole (U : Shares) : List (ℕ × List (ℕ × ℕ)) := U.map fun l => (0, l)

/-- **What `blocks` adds up**, in a ring where `Q` is 0: the event with `B` in the place of `x` -/
theorem blocks_right {R : Type} [CommRing R] {U : Shares} {Z Y : List (List ℕ)} {g : Factors.Test} {S B Q : ℕ} {C : ℕ × ℕ × ℕ} (full : ∀ l ∈ U, (l.map (·.2)).sum = S) (few : U.length < 512)
    (Q0 : 0 < Q) (BQ : B ≤ Q) (zero : ((Q : ℕ) : R) = 0) {A : ℕ} {i j k : ℕ → ℕ} (c : Counted (2 ^ 27) (Z.length + Y.length) C (seen (Z ++ Y) U) A i j k) {N : ℕ} (small : ∀ l ∈ U, ∀ a ∈ l, a.1 < 2 ^ N) :
    ((blocks (2 ^ 27) (2 ^ (Y.length + 1)) (term Q U.length ((1 + S * B) % Q) ((1 + S * B + 2 * C.1 * (Q - B)) % Q) ((1 + S * B + 2 * C.2.1 * (Q - B)) % Q) ((1 + S * B + 2 * C.2.2 * (Q - B)) % Q))
        (fun d => Nat.mod (Nat.add (many g.at_ (2 ^ Y.length)) (Nat.mul (2 * (Q - 1)) d)) Q) Z.length Y.length (weigh (2 ^ (Y.length + 1)) Y.length g.at_ (2 ^ Y.length)) A : ℕ) : R) =
      ((2 ^ (Z.length + Y.length) * ∑ v ∈ event N Z Y g, weight (Digits.rowsAt B (whole U)) v : ℕ) : R) := by
  set r := Z.length with hr
  set s := Y.length with hs
  set n := U.length with hn
  have len : (seen (Z ++ Y) U).length = n := by simp [hn]
  have code (χ : ℕ) : i χ < 512 ∧ j χ < 512 ∧ k χ < 512 := by have := c.few χ; rw [len] at this; omega
  set f := term Q n ((1 + S * B) % Q) ((1 + S * B + 2 * C.1 * (Q - B)) % Q) ((1 + S * B + 2 * C.2.1 * (Q - B)) % Q) ((1 + S * B + 2 * C.2.2 * (Q - B)) % Q) with hf
  -- the number of the kernel, as a sum
  rw [c.lanes, weigh_eq (Nat.pow_le_pow_right two_pos (Nat.succ_pos s) : 2 ^ 1 ≤ 2 ^ (s + 1)), blocks_eq (by positivity) (by positivity)]
  rotate_left
  · intro y _
    refine lt_of_le_of_lt (sum_le_sum (g := fun _ => 1) fun w _ => ?_) (by simp [pow_succ])
    split_ifs <;> simp
  · intro χ _; have := code χ; omega
  -- in the ring
  have cast_mod (a : ℕ) : ((a % Q : ℕ) : R) = a := by
    conv_rhs => rw [← Nat.mod_add_div a Q, Nat.cast_add, Nat.cast_mul, zero, zero_mul, add_zero]
  obtain ⟨x, hx⟩ : ∃ x : R, x = (B : R) := ⟨_, rfl⟩
  obtain ⟨F, hF⟩ : ∃ F : ℕ → R, ∀ t, F t = 1 + S * x - 2 * t * x := ⟨_, fun _ => rfl⟩
  have base (t : ℕ) : (((1 + S * B + 2 * t * (Q - B)) % Q : ℕ) : R) = F t := by
    rw [cast_mod, hF, hx]; push_cast [Nat.cast_sub BQ]; rw [zero]; ring
  have base₀ : (((1 + S * B) % Q : ℕ) : R) = F 0 := by rw [cast_mod, hF, hx]; push_cast; ring
  have term_is (χ : ℕ) (hχ : χ < 2 ^ (r + s)) : ((f (i χ + 512 * j χ + 262144 * k χ) : ℕ) : R) = (U.map fun l => F (oddOf (r + s) χ (l.map fun a => (Factors.read (Z ++ Y) a.1, a.2)))).prod := by
    obtain ⟨c1, c2, c3⟩ := code χ
    have := c.prod F χ hχ
    rw [List.map_map, len] at this
    refine Eq.trans ?_ this.symm
    rw [hf, term]
    simp only [force_eq]
    have e1 : Nat.mod (i χ + 512 * j χ + 262144 * k χ) 512 = i χ := by change (i χ + 512 * j χ + 262144 * k χ) % 512 = _; omega
    have e2 : Nat.mod (Nat.div (i χ + 512 * j χ + 262144 * k χ) 512) 512 = j χ := by change (i χ + 512 * j χ + 262144 * k χ) / 512 % 512 = _; omega
    have e3 : Nat.div (i χ + 512 * j χ + 262144 * k χ) 262144 = k χ := by change (i χ + 512 * j χ + 262144 * k χ) / 262144 = _; omega
    rw [e1, e2, e3]
    change ((((1 + S * B) % Q) ^ (n - (i χ + (j χ + k χ))) * (((1 + S * B + 2 * C.1 * (Q - B)) % Q) ^ i χ * (((1 + S * B + 2 * C.2.1 * (Q - B)) % Q) ^ j χ * ((1 + S * B + 2 * C.2.2 * (Q - B)) % Q) ^ k χ)) % Q : ℕ) : R) = _
    rw [cast_mod, Nat.cast_mul, Nat.cast_mul, Nat.cast_mul, Nat.cast_pow, Nat.cast_pow, Nat.cast_pow, Nat.cast_pow, base, base, base, base₀]
  have sums : ∀ χ, (U.map fun l => F (oddOf (r + s) χ (l.map fun a => (Factors.read (Z ++ Y) a.1, a.2)))).prod =
      ∑ v ∈ range (2 ^ N), sgn R (r + s) χ (Factors.read (Z ++ Y) v) * weight (Digits.rowsAt x (whole U)) v := fun χ => by
    have := char_sum (R := R) (N := N) (f := fun v => sgn R (r + s) χ (Factors.read (Z ++ Y) v)) (T := Digits.rowsAt x (whole U)) (by simp only [Factors.read_zero, sgn_zero])
      (fun a b => by simp only [Factors.read_xor, sgn_xor]) (by
        intro r' hr' a ha
        simp only [Digits.rowsAt, whole, List.map_map, List.mem_map] at hr'
        obtain ⟨l, hl, rfl⟩ := hr'
        obtain ⟨a', ha', rfl⟩ := List.mem_map.1 ha
        exact small l hl a' ha') (Nat.two_pow_pos N)
    simp only [Nat.xor_zero, Factors.read_zero, sgn_zero, one_mul] at this
    rw [this]
    simp only [Digits.rowsAt, whole, List.map_map]
    refine congrArg List.prod (List.map_congr_left fun l hl => ?_)
    have all := full l hl
    have parts : (((l.map (·.2)).sum : ℕ) : R) * x - 2 * ((oddOf (r + s) χ (l.map fun a => (Factors.read (Z ++ Y) a.1, a.2)) : ℕ) : R) * x =
        ((l.map fun a => (a.1, (a.2 : R) * x)).map fun a => a.2 * sgn R (r + s) χ (Factors.read (Z ++ Y) a.1)).sum := by
      clear all hl
      induction l with
      | nil => simp [oddOf]
      | cons a l ih =>
        simp only [List.map_cons, List.sum_cons, ← ih, oddOf_cons, Nat.cast_add, Nat.cast_mul]
        unfold sgn
        split_ifs <;> simp only [Nat.cast_one, Nat.cast_zero] <;> ring
    simp only [Function.comp_apply]
    rw [← parts, all, hF]; push_cast; ring
  have T : ((many g.at_ (2 ^ s) : ℕ) : R) = ∑ w ∈ range (2 ^ s), if g.at_ w then 1 else 0 := by rw [many_eq]; push_cast; rfl
  have coef (y : ℕ) : ((many g.at_ (2 ^ s) + 2 * (Q - 1) * (∑ w ∈ range (2 ^ s), if g.at_ w then (if oddIn s y w then 1 else 0) else 0) : ℕ) : R) = ∑ w ∈ range (2 ^ s), if g.at_ w then sgn R s y w else 0 := by
    push_cast [Nat.cast_sub (Nat.one_le_iff_ne_zero.2 Q0.ne' : 1 ≤ Q)]
    rw [T, zero, mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun w _ => ?_
    unfold sgn; split_ifs <;> ring
  have cast (v : ℕ) : ((weight (Digits.rowsAt B (whole U)) v : ℕ) : R) = weight (Digits.rowsAt x (whole U)) v := by
    have := Digits.weight_map (Nat.castRingHom R) (Digits.rowsAt B (whole U)) v
    simpa [Digits.rowsAt, List.map_map, Function.comp_def, hx] using this
  have each (v : ℕ) : ∑ y ∈ range (2 ^ s), (∑ w ∈ range (2 ^ s), if g.at_ w then sgn R s y w else 0) * ∑ z ∈ range (2 ^ r), sgn R (r + s) (z + 2 ^ r * y) (Factors.read (Z ++ Y) v) =
      2 ^ (r + s) * if Factors.read Z v = 0 ∧ g.at_ (Factors.read Y v) = true then 1 else 0 := by
    have lt : Factors.read Z v < 2 ^ r := Factors.read_lt Z v
    have low : Factors.read (Z ++ Y) v % 2 ^ r = Factors.read Z v := by rw [read_append, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lt]
    have high : Factors.read (Z ++ Y) v / 2 ^ r = Factors.read Y v := by rw [read_append, Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt lt, Nat.zero_add]
    rw [event_sum r s g.at_ (by rw [high]; exact Factors.read_lt Y v), low, high]
  calc _ = ∑ y ∈ range (2 ^ s), (∑ w ∈ range (2 ^ s), if g.at_ w then sgn R s y w else 0) *
        ∑ z ∈ range (2 ^ r), ∑ v ∈ range (2 ^ N), sgn R (r + s) (z + 2 ^ r * y) (Factors.read (Z ++ Y) v) * weight (Digits.rowsAt x (whole U)) v := by
        rw [Nat.cast_sum]
        refine sum_congr rfl fun y hy => ?_
        rw [Nat.cast_mul]
        change (((many g.at_ (2 ^ s) + 2 * (Q - 1) * (∑ w ∈ range (2 ^ s), if g.at_ w then (if oddIn s y w then 1 else 0) else 0)) % Q : ℕ) : R) * _ = _
        rw [cast_mod, coef, Nat.cast_sum]
        refine congrArg _ (sum_congr rfl fun z hz => ?_)
        have hχ : z + 2 ^ r * y < 2 ^ (r + s) := by
          have a := mem_range.1 hz; have b := mem_range.1 hy
          calc _ < 2 ^ r + 2 ^ r * y := Nat.add_lt_add_right a _
            _ = 2 ^ r * (y + 1) := by ring
            _ ≤ _ := by rw [pow_add]; exact Nat.mul_le_mul_left _ b
        rw [term_is _ hχ, sums]
    _ = ∑ v ∈ range (2 ^ N), (∑ y ∈ range (2 ^ s), (∑ w ∈ range (2 ^ s), if g.at_ w then sgn R s y w else 0) *
        ∑ z ∈ range (2 ^ r), sgn R (r + s) (z + 2 ^ r * y) (Factors.read (Z ++ Y) v)) * weight (Digits.rowsAt x (whole U)) v := by
        exact swap_sums ..
    _ = _ := by
        simp only [each]
        rw [Nat.cast_mul, Nat.cast_sum, event, Finset.sum_filter, mul_sum]
        refine sum_congr rfl fun v _ => ?_
        rw [Nat.cast_pow, Nat.cast_ofNat]
        split_ifs
        · rw [cast]; ring
        · ring

/-- **From the check to the coefficients** -/
theorem counts_right {U : Shares} {Z Y : List (List ℕ)} {g : Factors.Test} {S : ℕ} {C : ℕ × ℕ × ℕ} {cls : List (ℕ × ℕ) → ℕ} {b M : ℕ} {Ns : List ℕ} (h : counts U Z Y g S C cls b M Ns = true)
    {N : ℕ} (small : ∀ l ∈ U, ∀ a ∈ l, a.1 < 2 ^ N) : ∀ k ≤ M, (Digits.polyOf (whole U) (event N Z Y g)).coeff k = Ns.getD k 0 := by
  unfold counts at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true (l := U)] at h
  obtain ⟨⟨full, few, hS, hC, pos, wide⟩, h⟩ := h
  obtain ⟨A, i, j, k, c, h⟩ := gather_right (by decide) hC hS (done := []) (f := fun _ => 0) (g := fun _ => 0) (h := fun _ => 0) (fun l hl => (full l hl).le) ⟨by simp [lanes], by simp, by simp⟩ h
  rw [List.nil_append] at c
  simp only [force_eq, List.all_eq_true, decide_eq_true_eq, List.mem_range] at h
  have B0 : 0 < 2 ^ b := by positivity
  have BQ : 2 ^ b ≤ (2 ^ b) ^ (M + 1) := by rw [pow_succ]; exact Nat.le_mul_of_pos_left _ (by positivity)
  have value := blocks_right (R := ZMod ((2 ^ b) ^ (M + 1))) (g := g) (B := 2 ^ b) full few (by positivity) BQ (ZMod.natCast_self _) c small
  rw [ZMod.natCast_eq_natCast_iff'] at value
  intro k hk
  -- all coefficients are small
  have coeffs (k : ℕ) (hk : k ≤ M) : 2 ^ (Z.length + Y.length) * (Digits.polyOf (whole U) (event N Z Y g)).coeff k < 2 ^ b := by
    have under := (Digits.polyOf_under (W := whole U) (m := S) (by simpa [whole] using full) (event N Z Y g)).coeff_le k
    rw [show (whole U).length = U.length by simp] at under
    refine (Nat.mul_le_mul_left _ (under.trans ?_)).trans_lt wide
    calc _ ≤ U.length ^ k * S ^ k := Nat.mul_le_mul_right _ (Nat.choose_le_pow _ _)
      _ = (U.length * S) ^ k := (mul_pow ..).symm
      _ ≤ _ := Nat.pow_le_pow_right pos hk
  have scale (k : ℕ) : ((2 ^ (Z.length + Y.length) : Polynomial ℕ) * Digits.polyOf (whole U) (event N Z Y g)).coeff k = 2 ^ (Z.length + Y.length) * (Digits.polyOf (whole U) (event N Z Y g)).coeff k := by
    rw [show (2 ^ (Z.length + Y.length) : Polynomial ℕ) = Polynomial.C (2 ^ (Z.length + Y.length)) by simp, Polynomial.coeff_C_mul]
  have := Digits.digit (P := (2 ^ (Z.length + Y.length) : Polynomial ℕ) * Digits.polyOf (whole U) (event N Z Y g)) (B := 2 ^ b) (M := M) (fun k hk => by rw [scale]; exact coeffs k hk) (value.trans (by
    rw [Polynomial.eval_mul, Digits.polyOf_eval]; simp)) hk
  rw [h k (by omega), scale] at this
  exact (Nat.eq_of_mul_eq_mul_left (by positivity) this).symm
end sound
end LogicalQ.Noise.Signs
