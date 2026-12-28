import LerProof.Sampled
/-!
# Tails of the binomial distribution, from a few terms

`tailOk` proves limits for `atMost f n k` with sums over all terms from `k` down to zero, and it computes with numbers that
are as long as the smallest term is small.  That is quick for few failures.  For many draws, most of which count, it is not.

Here the terms near `k` are enough.  Let `t i` be the probability of exactly `i` failures.  Below `k` the terms fall at least
like a geometric series, so they add up to at most `L * t k`, with a number `L` that is easy to compute.  The next terms
above `k` add up to at least `H * t k`.  And all terms together are one.  So

    atMost f n k ≤ L * t k   and   1 - atMost f n k ≥ H * t k,   which gives   atMost f n k ≤ L / (L + H).

No power and no binomial coefficient occurs.  A few multiples of `√n` terms on both sides of `k` are enough.
-/
namespace LerProof
open DecoderProof

/-- At most all shots fail. -/
theorem atMost_le_one {f : Rat} (h₀ : 0 ≤ f) (h₁ : f ≤ 1) (n k : Nat) : atMost f n k ≤ 1 := by
  induction n generalizing k with
  | zero => exact Rat.le_refl
  | succ n ih =>
    have good := Rat.mul_le_mul_of_nonneg_left (ih k) (show 0 ≤ 1 - f by grind)
    cases k with
    | zero => simp only [atMost]; grind
    | succ k => have bad := Rat.mul_le_mul_of_nonneg_left (ih k) h₀; simp only [atMost]; grind

namespace Tail

/-- From the sum of the terms up to `i` to the one up to `i + steps`, for `f = a / (a + b)`.  If the first one is at most
`g / one * t i`, then the second one is at most `below n a b one steps i g / one * t (i + steps)`. -/
def below (n a b one steps : Nat) : Nat → Nat → Nat :=
  Nat.rec (fun _ g => g) (fun _ ih i g =>
    force (Nat.add one (divUp (Nat.mul g (Nat.mul (Nat.succ i) b)) (Nat.mul (Nat.sub n i) a))) fun g =>
    force (Nat.succ i) fun i => ih i g) steps

/-- The sum of the terms after `k`, down from the term `k + steps`.  If the terms after `k + steps` add up to at least
`g / one * t (k + steps)`, then those after `k` add up to at least `above n a b one k steps g / one * t k`. -/
def above (n a b one k steps : Nat) : Nat → Nat :=
  Nat.rec (fun g => g) (fun j ih g =>
    force (Nat.div (Nat.mul (Nat.add one g) (Nat.mul (Nat.sub n (Nat.add k j)) a)) (Nat.mul (Nat.succ (Nat.add k j)) b)) ih)
    steps

end Tail

open Tail in
/-- `atMost (u₁ / u₂) n k ≤ d₁ / d₂`, from `down` terms below `k` and `up` terms above.  The terms below `i = k - down` are
compared with a geometric series: `t (i - 1) / t i = y / x`. -/
def nearOk (n k u₁ u₂ d₁ d₂ down up : Nat) : Bool :=
  let one := Nat.pow 2 100
  let b := Nat.sub u₂ u₁
  let i := Nat.sub k down
  let x := Nat.mul (Nat.succ (Nat.sub n i)) u₁
  let y := Nat.mul i b
  Nat.blt u₁ u₂ && Nat.ble k n && Nat.blt 0 d₂ && Nat.blt y x &&
  force (below n u₁ b one (Nat.sub k i) i (divUp (Nat.mul one x) (Nat.sub x y))) fun L =>
  force (above n u₁ b one k up 0) fun H =>
  Nat.ble (Nat.mul L d₂) (Nat.mul d₁ (Nat.add L H))

namespace Tail
variable {n a b : Nat} {u : Rat} (h₀ : 0 ≤ u) (h₁ : u ≤ 1) (hu : u * (a + b) = a)
include hu

/-- Each term from the one before, without divisions. -/
private theorem step (i : Nat) (hi : i ≤ n) :
    (((i + 1) * b : Nat) : Rat) * exactly u n (i + 1) = (((n - i) * a : Nat) : Rat) * exactly u n i := by
  have next := exactly_succ u n i
  have sub : ((n - i : Nat) : Rat) = n - i := by
    have : ((n - i : Nat) : Rat) + i = n := by exact_mod_cast Nat.sub_add_cancel hi
    grind
  have : ((i : Rat) + 1) * ((1 - u) * (a + b)) * exactly u n (i + 1) = (n - i) * (u * (a + b)) * exactly u n i := by grind
  rw [show (1 - u) * ((a : Rat) + b) = b by grind, hu] at this
  rw [Rat.natCast_mul, Rat.natCast_mul, sub, Rat.natCast_add]
  exact this

include h₀ h₁

/-- The first terms fall at least like a geometric series. -/
private theorem first_terms {i x y : Nat} (hi : i ≤ n) (hx : x = (n - i + 1) * a) (hy : y = i * b) (less : y < x) :
    ((x - y : Nat) : Rat) * atMost u n i ≤ x * exactly u n i := by
  have diff : ((x - y : Nat) : Rat) = x - y := by
    have : ((x - y : Nat) : Rat) + y = x := by exact_mod_cast Nat.sub_add_cancel (Nat.le_of_lt less)
    grind
  rw [diff]
  suffices all : ∀ j ≤ i, ((x : Rat) - y) * atMost u n j ≤ x * exactly u n j from all i (Nat.le_refl i)
  intro j hj
  induction j with
  | zero =>
    have same : ∀ m, atMost u m 0 = exactly u m 0 := fun m => by
      induction m with
      | zero => rfl
      | succ m ih => simp only [atMost, exactly, ih]
    have := Rat.mul_nonneg (Rat.natCast_nonneg (a := y)) (exactly_nonneg h₀ h₁ n 0)
    rw [same]; grind
  | succ j ih =>
    have ih := ih (by omega)
    have next := step (n := n) (b := b) hu j (by omega)
    have wide : (x : Rat) ≤ ((n - j) * a : Nat) := by
      have : n - i + 1 ≤ n - j := by omega
      exact Rat.natCast_le_natCast.2 (hx ▸ Nat.mul_le_mul_right a this)
    have small : (((j + 1) * b : Nat) : Rat) ≤ y := Rat.natCast_le_natCast.2 (hy ▸ Nat.mul_le_mul_right b hj)
    have wide := Rat.mul_le_mul_of_nonneg_right wide (exactly_nonneg h₀ h₁ n j)
    have small := Rat.mul_le_mul_of_nonneg_right small (exactly_nonneg h₀ h₁ n (j + 1))
    rw [atMost_succ]
    grind

variable {one : Nat}

private theorem below_sound (ha : 0 < a) (steps i g : Nat) (hn : i + steps ≤ n)
    (h : one * atMost u n i ≤ g * exactly u n i) :
    one * atMost u n (i + steps) ≤ (below n a b one steps i g : Nat) * exactly u n (i + steps) := by
  induction steps generalizing i g with
  | zero => exact h
  | succ steps ih =>
    have go : below n a b one (steps + 1) i g =
        below n a b one steps (i + 1) (one + divUp (g * ((i + 1) * b)) ((n - i) * a)) := by
      show force (one + divUp (g * ((i + 1) * b)) ((n - i) * a))
        (fun g => force (i + 1) fun i => below n a b one steps i g) = _
      rw [force_eq, force_eq]
    rw [go, show i + (steps + 1) = i + 1 + steps by omega]
    refine ih _ _ (by omega) ?_
    have wide : 0 < n - i := by omega
    have pos : 0 < (n - i) * a := Nat.mul_pos wide ha
    have up := Rat.mul_le_mul_of_nonneg_right (le_divUp (g * ((i + 1) * b)) pos) (exactly_nonneg h₀ h₁ n (i + 1))
    have next := step (n := n) (b := b) hu i (by omega)
    generalize divUp (g * ((i + 1) * b)) ((n - i) * a) = g' at up ⊢
    rw [atMost_succ, Rat.natCast_add]
    suffices (g : Rat) * exactly u n i ≤ g' * exactly u n (i + 1) by grind
    refine Rat.le_of_mul_le_mul_left ?_ (Rat.natCast_pos.2 pos)
    rw [Rat.natCast_mul g] at up
    clear ih go
    generalize (((i + 1) * b : Nat) : Rat) = P at *
    generalize (((n - i) * a : Nat) : Rat) = Q at *
    rw [show Q * (g * exactly u n i) = g * (Q * exactly u n i) by grind, ← next]
    grind

private theorem above_sound (hb : 0 < b) (k steps g : Nat)
    (h : g * exactly u n (k + steps) ≤ one * (1 - atMost u n (k + steps))) :
    (above n a b one k steps g : Nat) * exactly u n k ≤ one * (1 - atMost u n k) := by
  induction steps generalizing g with
  | zero => exact h
  | succ j ih =>
    have go : above n a b one k (j + 1) g =
        above n a b one k j ((one + g) * ((n - (k + j)) * a) / ((k + j + 1) * b)) := by
      show force ((one + g) * ((n - (k + j)) * a) / ((k + j + 1) * b)) (above n a b one k j) = _
      rw [force_eq]
    rw [go]
    refine ih _ ?_
    have pos : 0 < (k + j + 1) * b := Nat.mul_pos (Nat.succ_pos _) hb
    have down : (((one + g) * ((n - (k + j)) * a) / ((k + j + 1) * b) : Nat) : Rat) * ((k + j + 1) * b : Nat) ≤
        ((one + g : Nat) : Rat) * ((n - (k + j)) * a : Nat) := by exact_mod_cast Nat.div_mul_le_self _ _
    have next : (((n - (k + j)) * a : Nat) : Rat) * exactly u n (k + j) ≤
        ((k + j + 1) * b : Nat) * exactly u n (k + j + 1) := by
      by_cases hk : k + j ≤ n
      · rw [step hu _ hk]; exact Rat.le_refl
      · rw [show n - (k + j) = 0 by omega, Nat.zero_mul]
        have := Rat.mul_nonneg (Rat.natCast_nonneg (a := (k + j + 1) * b)) (exactly_nonneg h₀ h₁ n (k + j + 1))
        simpa using this
    have down := Rat.mul_le_mul_of_nonneg_right down (exactly_nonneg h₀ h₁ n (k + j))
    have next := Rat.mul_le_mul_of_nonneg_left next (Rat.natCast_nonneg (a := one + g))
    rw [← Nat.add_assoc, atMost_succ] at h
    have h := Rat.mul_le_mul_of_nonneg_left h (Rat.natCast_nonneg (a := (k + j + 1) * b))
    refine Rat.le_of_mul_le_mul_left ?_ (Rat.natCast_pos.2 pos)
    rw [Rat.natCast_add one g] at down next
    generalize (one + g) * ((n - (k + j)) * a) / ((k + j + 1) * b) = g' at *
    generalize (((k + j + 1) * b : Nat) : Rat) = P at *
    generalize (((n - (k + j)) * a : Nat) : Rat) = Q at *
    generalize exactly u n (k + j) = E at *
    generalize exactly u n (k + j + 1) = F at *
    grind

end Tail

open Tail in
/-- **The computation is right.** -/
theorem nearOk_sound {n k u₁ u₂ d₁ d₂ down up : Nat} (h : nearOk n k u₁ u₂ d₁ d₂ down up = true) :
    atMost ((u₁ : Rat) / u₂) n k ≤ (d₁ : Rat) / d₂ := by
  simp only [nearOk, force_eq, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at h
  obtain ⟨⟨⟨⟨less, hk⟩, hd⟩, hxy⟩, h⟩ := h
  obtain ⟨b, rfl⟩ : ∃ b, u₂ = u₁ + b := ⟨u₂ - u₁, by omega⟩
  have hb : 0 < b := by omega
  have cancel : (u₁ + b).sub u₁ = b := Nat.add_sub_cancel_left u₁ b
  rw [cancel] at hxy h
  have ha : 0 < u₁ := by
    refine Nat.pos_of_ne_zero fun e => ?_
    rw [e] at hxy; exact absurd hxy (by simp)
  have all : 0 < u₁ + b := by omega
  obtain ⟨h₀, h₁⟩ := ratio_unit all (Nat.le_of_lt less)
  have hu : (u₁ : Rat) / (u₁ + b : Nat) * (u₁ + b) = u₁ := by
    rw [← Rat.natCast_add]; exact Rat.div_mul_cancel (Rat.ne_of_gt (Rat.natCast_pos.2 all))
  generalize (u₁ : Rat) / (u₁ + b : Nat) = u at *
  have pos : 0 < Nat.pow 2 100 := by decide
  generalize Nat.pow 2 100 = one at *
  obtain ⟨i, hi⟩ : ∃ i, i = k.sub down := ⟨_, rfl⟩
  rw [← hi] at hxy h
  have hi : i ≤ k := hi ▸ Nat.sub_le k down
  obtain ⟨x, hx⟩ : ∃ x, x = (n.sub i).succ.mul u₁ := ⟨_, rfl⟩
  obtain ⟨y, hy⟩ : ∃ y, y = i.mul b := ⟨_, rfl⟩
  rw [← hx, ← hy] at hxy h
  -- the sum up to `i`
  have first := first_terms h₀ h₁ hu (Nat.le_trans hi hk) hx hy hxy
  have start : one * atMost u n i ≤ (divUp (one.mul x) (x.sub y) : Nat) * exactly u n i := by
    have wide : 0 < x - y := by omega
    have up := Rat.mul_le_mul_of_nonneg_right (le_divUp (one.mul x) wide) (exactly_nonneg h₀ h₁ n i)
    have first := Rat.mul_le_mul_of_nonneg_left first (Rat.natCast_nonneg (a := one))
    refine Rat.le_of_mul_le_mul_left ?_ (Rat.natCast_pos.2 wide)
    rw [show one.mul x = one * x from rfl, Rat.natCast_mul] at up
    show _ ≤ ((x - y : Nat) : Rat) * ((divUp (one * x) (x - y) : Nat) * _)
    generalize divUp (one * x) (x - y) = g at *
    have up : ((one : Rat) * x) * exactly u n i ≤ ((x - y : Nat) : Rat) * g * exactly u n i := up
    grind
  have low := below_sound h₀ h₁ hu ha (k - i) i _ (by omega) start
  rw [show i + (k - i) = k by omega] at low
  -- the sum after `k`
  have high := above_sound (one := one) h₀ h₁ hu hb k up 0 (by
    have := Rat.mul_nonneg (Rat.natCast_nonneg (a := one)) (show 0 ≤ 1 - atMost u n (k + up) by
      have := atMost_le_one h₀ h₁ n (k + up); grind)
    simpa using this)
  -- both together
  have h : below n u₁ b one (k - i) i (divUp (one.mul x) (x.sub y)) * d₂ ≤
    d₁ * (below n u₁ b one (k - i) i (divUp (one.mul x) (x.sub y)) + above n u₁ b one k up 0) := h
  generalize below n u₁ b one (k - i) i (divUp (one.mul x) (x.sub y)) = L at *
  generalize above n u₁ b one k up 0 = H at *
  have hT := exactly_nonneg h₀ h₁ n k
  have hA := atMost_nonneg h₀ h₁ n k
  generalize atMost u n k = A at *
  generalize exactly u n k = T at *
  clear first start hu h₀ h₁
  have one₀ : (0 : Rat) < one := Rat.natCast_pos.2 pos
  have d₀ : (0 : Rat) < d₂ := Rat.natCast_pos.2 hd
  have small : A * (L + H) ≤ L := by
    have p := Rat.mul_le_mul_of_nonneg_right low (Rat.natCast_nonneg (a := H))
    have q := Rat.mul_le_mul_of_nonneg_left high (Rat.natCast_nonneg (a := L))
    refine Rat.le_of_mul_le_mul_left ?_ one₀
    grind
  have h : (L : Rat) * d₂ ≤ d₁ * (L + H) := by exact_mod_cast h
  rcases Nat.eq_zero_or_pos (L + H) with none | some
  · have none : (L : Rat) = 0 := by exact_mod_cast (show L = 0 by omega)
    rw [none, Rat.zero_mul] at low
    have : A ≤ 0 := Rat.le_of_mul_le_mul_left (by rwa [Rat.mul_zero]) one₀
    exact Rat.le_trans this (ratio_nonneg d₁ d₂)
  · have some : (0 : Rat) < L + H := by exact_mod_cast some
    refine Rat.le_of_mul_le_mul_right ?_ (Rat.mul_pos d₀ some)
    rw [← Rat.mul_assoc (_ / _), Rat.div_mul_cancel (Rat.ne_of_gt d₀)]
    have := Rat.mul_le_mul_of_nonneg_right small (Rat.le_of_lt d₀)
    grind

/-- An error rate above the limit makes few failures unlikely. -/
theorem atMost_of_nearOk {n k u₁ u₂ d₁ d₂ down up : Nat} (ok : nearOk n k u₁ u₂ d₁ d₂ down up = true) {f : Rat}
    (h : (u₁ : Rat) / u₂ < f) (h₁ : f ≤ 1) : atMost f n k ≤ (d₁ : Rat) / d₂ :=
  Rat.le_trans (atMost_anti (ratio_nonneg u₁ u₂) (Rat.le_of_lt h) h₁ n k) (nearOk_sound ok)

end LerProof
