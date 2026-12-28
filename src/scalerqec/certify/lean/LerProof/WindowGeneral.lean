import LerProof.WindowCircuit
import LerProof.SoundExtract
import LerProof.Program
/-!
# Windows of a circuit, in general

This file states the bound from below for any circuit, any windows and any lists of outcomes.  It uses nothing but the
exact law of the circuit: a draw tells the outcome of every noisy operation, `C.mean` is the expected value over draws, and
`C.sight o` is what is seen in the run with the draw `o`: the detectors, and above them the observables.

* `Circuit.ler_mean`: the logical error rate is the probability of the draws on which the decoder fails.
* `Circuit.floor`: for windows that share no operation, every decoder fails at least with the probability
  `Σ_t f_t Π_{t' ≠ t} (1 - W_t')`, and `Circuit.floor_simple` gives the smaller `(Σ_t f_t) (1 - Σ_t W_t)`,
  `Circuit.floor_pairs` the bound `Σ_t f_t - Σ_{t < t'} W_t W_t'` of inclusion and exclusion.
* `Circuit.window`: any list of joint outcomes of any operations `Γ` is a window.  Its floor is
  `Σ_σ min (W₀ σ) (W₁ σ)`, where `W₀ σ` is the probability of the listed outcomes that flip the detectors `σ` and no
  observable, and `W₁ σ` that of the listed outcomes that flip the detectors `σ` and the first observable.

The checked floors of `SoundLines` are an instance with a faster check.
-/
namespace LerProof
open DecoderProof

open Tables (odd odd_xor parities_cons parities_lt)

/-- Parities add up. -/
theorem parities_xor (m m' : Nat → Bool) (sets : List (List Nat)) :
    parities (fun i => m i ^^ m' i) sets = parities m sets ^^^ parities m' sets := by
  induction sets with
  | nil => simp [parities]
  | cons l sets ih =>
    have : (if (odd m l ^^ odd m' l) then 1 else 0) = (if odd m l then 1 else 0) ^^^ if odd m' l then 1 else 0 := by
      cases odd m l <;> cases odd m' l <;> rfl
    rw [parities_cons, parities_cons, parities_cons, odd_xor, ih, this, Nat.shiftLeft_xor_distrib]; ac_rfl

theorem parities_join (m : Nat → Bool) (a b : List (List Nat)) :
    parities m (a ++ b) = parities m a + 2 ^ a.length * parities m b := by
  induction a with
  | nil => simp [parities]
  | cons l a ih =>
    simp only [List.cons_append, parities, ih, List.length_cons, Nat.pow_succ, Nat.mul_add]
    rw [Nat.add_assoc, Nat.mul_comm (2 ^ a.length) 2, Nat.mul_assoc]

namespace Circuit
variable (C : Circuit)

/-- What is seen at the end: bit `d` for detector `d`, and above them the observables. -/
def seen (m : Nat → Bool) : Nat := parities m (C.detectors ++ C.observables)

/-- The decoder `D` fails on what is seen. -/
def Fails (D : Nat → Nat) (v : Nat) : Prop := D (v % 2 ^ C.detectors.length) ≠ v / 2 ^ C.detectors.length

/-- The expected value over the draws of the circuit. -/
def mean (F : Draw → Rat) : Rat := Draw.expect C.den (Draw.nums C.ops) F Draw.zero

/-- The probability that the noisy operation `j`, counted from the end, has the outcome `k`: no fault for `k = 0`, and
its fault number `k - 1` otherwise. -/
def chance : Nat → Nat → Rat := Draw.chance C.den (Draw.nums C.ops)

/-- What is seen in the run with the draw `o`. -/
def sight (o : Draw) : Nat := Draw.sight C.seen C.ops o

/-- What the outcomes `a` of the operations `Γ` flip together. -/
def shift (a : Draw) (Γ : List Nat) : Nat := Draw.effects C.seen C.ops a Γ

/-- What inverting the result `i` flips. -/
def turns (i : Nat) : Nat := C.seen fun k => decide (k = i)

theorem seen_views : Track.Views C.turns C.seen := fun m i => by
  have : invert m [i] = fun k => m k ^^ decide (k = i) := funext fun k => by
    simp only [invert]; by_cases e : k = i <;> simp [e]
  rw [this]; exact parities_xor _ _ _

theorem seen_none : C.seen (fun _ => false) = 0 := by
  have := parities_xor (fun _ => false) (fun _ => false) (C.detectors ++ C.observables)
  rw [Nat.xor_self] at this
  exact this

/-- **The law of the circuit.**  The logical error rate of a decoder is the probability of the draws on which it fails. -/
theorem ler_mean (D : Nat → Nat) : C.ler D = C.mean fun o => ind (C.Fails D (C.sight o)) := by
  show _ = Draw.expect C.den (Draw.nums C.ops) (fun o => ind (C.Fails D (Draw.sight C.seen C.ops o))) Draw.zero
  rw [← Draw.law C.seen_views C.seen_none C.den (fun v => ind (C.Fails D v)) C.ops]
  show outcome C.den _ C.ops .none = outcome C.den _ C.ops .none
  congr 1; funext s
  have lt := parities_lt s.m C.detectors
  show _ = ind (D (parities s.m (C.detectors ++ C.observables) % _) ≠ parities s.m (C.detectors ++ C.observables) / _)
  rw [parities_join, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lt, Nat.add_mul_div_left _ _ (Nat.two_pow_pos _),
    Nat.div_eq_of_lt lt, Nat.zero_add]
  by_cases h : D (parities s.m C.detectors) = parities s.m C.observables
  · rw [if_pos h, ind_false (not_not_intro h)]
  · rw [if_neg h, ind_true h]

variable {C}

/-- The noisy operations are independent. -/
theorem draws (hC : C.Proper) : Draws C.mean C.chance :=
  Draw.expect_draws hC.1 (Draw.nums_proper hC.2)

/-- **Windows that share no operation.**  Every decoder fails at least with the probability
`Σ_t f_t Π_{t' ≠ t} (1 - W_t')`. -/
theorem floor (hC : C.Proper) (D : Nat → Nat) {ws : List Window}
    (ok : ∀ w ∈ ws, w.Ok C.mean fun o => C.Fails D (C.sight o)) (apart : Window.Apart ws) : Window.gain ws ≤ C.ler D := by
  rw [C.ler_mean]; exact (draws hC).floor_once ok apart

/-- The simpler bound `(Σ_t f_t) (1 - Σ_t W_t)`. -/
theorem floor_simple (hC : C.Proper) (D : Nat → Nat) {ws : List Window}
    (ok : ∀ w ∈ ws, w.Ok C.mean fun o => C.Fails D (C.sight o)) (apart : Window.Apart ws) :
    Window.floors ws * (1 - Window.masses ws) ≤ C.ler D :=
  Rat.le_trans ((draws hC).gain_ge ok).1 (floor hC D ok apart)

/-- Inclusion and exclusion: `Σ_t f_t - Σ_{t < t'} W_t W_t'`. -/
theorem floor_pairs (hC : C.Proper) (D : Nat → Nat) {ws : List Window}
    (ok : ∀ w ∈ ws, w.Ok C.mean fun o => C.Fails D (C.sight o)) (apart : Window.Apart ws) :
    Window.floors ws - Window.pairs ws ≤ C.ler D := by
  rw [C.ler_mean]; exact (draws hC).floor_pairs ok apart

/-- What the outcomes of `Γ` flip only depends on these outcomes. -/
private theorem effects_over (view : (Nat → Bool) → Nat) (ops : List Op) (u a : Draw) (Γ Δ : List Nat) (sub : ∀ j ∈ Δ, j ∈ Γ) :
    Draw.effects view ops (u.over Γ a) Δ = Draw.effects view ops a Δ := by
  induction Δ with
  | nil => rfl
  | cons j Δ ih =>
    have here : (u.over Γ a) j = a j := by simp [Draw.over, sub j List.mem_cons_self]
    simp only [Draw.effects, here, ih fun i hi => sub i (List.mem_cons_of_mem _ hi)]

/-- With the outcomes `a` in `Γ`, what is seen is what would be seen without faults in `Γ`, and what `a` flips. -/
theorem sight_over (u a : Draw) {Γ : List Nat} (nodup : Γ.Nodup) :
    C.sight (u.over Γ a) = C.sight (u.clear Γ) ^^^ C.shift a Γ := by
  have same : (u.over Γ a).clear Γ = u.clear Γ := funext fun i => by
    simp only [Draw.clear, Draw.over]; split <;> rfl
  rw [sight, Draw.sight_clear C.ops _ nodup, same, effects_over _ _ _ _ _ _ fun _ h => h]; rfl

/-- The probability of the listed outcomes that flip exactly `v`. -/
noncomputable def share (C : Circuit) (𝓐 : List Draw) (Γ : List Nat) (v : Nat) : Rat :=
  rsum 𝓐 fun a => if C.shift a Γ = v then weight C.chance a Γ else 0

private theorem weight_nonneg {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} (h : Draws E π) (a : Draw) (Γ : List Nat) :
    0 ≤ weight π a Γ := by
  induction Γ with
  | nil => show (0 : Rat) ≤ 1; decide
  | cons j Γ ih => exact Rat.mul_nonneg (h.prob_nonneg _ _) ih

/-- A sum over a list without repetitions, in which at most one entry counts. -/
private theorem rsum_once {l : List Nat} (nodup : l.Nodup) {P : Nat → Prop} [DecidablePred P] (one : ∀ a ∈ l, ∀ b ∈ l, P a → P b → a = b)
    {t : Rat} (t₀ : 0 ≤ t) : rsum l (fun a => if P a then t else 0) ≤ t := by
  induction l with
  | nil => exact t₀
  | cons a l ih =>
    obtain ⟨ha, nodup⟩ := List.nodup_cons.1 nodup
    have rest := ih nodup fun x hx y hy => one x (List.mem_cons_of_mem _ hx) y (List.mem_cons_of_mem _ hy)
    rw [rsum_cons]
    by_cases p : P a
    · have none : rsum l (fun b => if P b then t else 0) = rsum l fun _ => 0 := rsum_congr fun b hb => by
        rw [if_neg fun q => ha (one a List.mem_cons_self b (List.mem_cons_of_mem _ hb) p q ▸ hb)]
      rw [if_pos p, none, rsum_zero, Rat.add_zero]; exact Rat.le_refl
    · rw [if_neg p, Rat.zero_add]; exact rest

/-- **A window from any list of joint outcomes.**  `Γ` is any list of noisy operations, and `𝓐` any list of draws that differ
from each other in `Γ`.  For each syndrome `σ` of the list `σs`, either the listed outcomes that flip the detectors `σ` and
no observable make the decoder fail, or those that flip `σ` and the first observable.  So the floor of the window is the
sum of the smaller of the two probabilities. -/
theorem window (hC : C.Proper) (D : Nat → Nat) {Γ : List Nat} (nodup : Γ.Nodup) {𝓐 : List Draw}
    (differ : 𝓐.Pairwise fun a b => ∃ j ∈ Γ, a j ≠ b j) {σs : List Nat} (hσ : σs.Nodup)
    (small : ∀ σ ∈ σs, σ < 2 ^ C.detectors.length) :
    Floor C.mean (fun o => C.Fails D (C.sight o)) Γ (fun o => rsum 𝓐 fun a => agrees a Γ o)
      (rsum σs fun σ => min (C.share 𝓐 Γ σ) (C.share 𝓐 Γ (σ + 2 ^ C.detectors.length)))
      (rsum 𝓐 fun a => weight C.chance a Γ) := by
  refine Floor.ofList (draws hC) nodup differ fun u => ?_
  generalize hn : C.detectors.length = n at small ⊢
  let c := C.sight (u.clear Γ)
  let w (a : Draw) : Rat := weight C.chance a Γ
  have w₀ (a : Draw) : 0 ≤ w a := weight_nonneg (draws hC) a Γ
  let bad (v : Nat) : Rat := ind (D (v % 2 ^ n) ≠ v / 2 ^ n)
  have form : (rsum 𝓐 fun a => weight C.chance a Γ * ind (C.Fails D (C.sight (u.over Γ a))))
      = rsum 𝓐 fun a => w a * bad (c ^^^ C.shift a Γ) := rsum_congr fun a _ => by
    rw [sight_over u a nodup]; simp only [Fails, hn]; rfl
  rw [form]
  -- each listed outcome counts for at most one syndrome
  let hit (σ : Nat) (a : Draw) : Prop := C.shift a Γ = σ ∨ C.shift a Γ = σ + 2 ^ n
  have each (a : Draw) : rsum σs (fun σ => if hit σ a then w a * bad (c ^^^ C.shift a Γ) else 0) ≤ w a * bad (c ^^^ C.shift a Γ) := by
    classical
    refine rsum_once hσ (fun σ hs τ ht p q => ?_) (Rat.mul_nonneg (w₀ a) (ind_nonneg _))
    have s := small σ hs
    have t := small τ ht
    have key (x : Nat) (hx : x < 2 ^ n) (p : hit x a) : C.shift a Γ % 2 ^ n = x := by
      cases p with
      | inl e => rw [e, Nat.mod_eq_of_lt hx]
      | inr e => rw [e, Nat.add_mod_right, Nat.mod_eq_of_lt hx]
    exact (key σ s p).symm.trans (key τ t q)
  have swap : (rsum σs fun σ => rsum 𝓐 fun a => if hit σ a then w a * bad (c ^^^ C.shift a Γ) else 0)
      ≤ rsum 𝓐 fun a => w a * bad (c ^^^ C.shift a Γ) := by
    rw [rsum_comm]; exact rsum_le fun a _ => each a
  refine Rat.le_trans (rsum_le fun σ hs => ?_) swap
  -- for one syndrome, the decoder fails on one of the two values of the observable
  have s := small σ hs
  have pos : 0 < 2 ^ n := Nat.two_pow_pos n
  have ne : σ ≠ σ + 2 ^ n := by omega
  have split : (rsum 𝓐 fun a => if hit σ a then w a * bad (c ^^^ C.shift a Γ) else 0)
      = C.share 𝓐 Γ σ * bad (c ^^^ σ) + C.share 𝓐 Γ (σ + 2 ^ n) * bad (c ^^^ (σ + 2 ^ n)) := by
    rw [share, share, Rat.mul_comm, Rat.mul_comm (rsum _ _), ← rsum_mul, ← rsum_mul, ← rsum_add]
    refine rsum_congr fun a _ => ?_
    by_cases e₀ : C.shift a Γ = σ
    · rw [if_pos (Or.inl e₀), if_pos e₀, if_neg (fun e => ne (e₀.symm.trans e)), e₀]; show _ = bad _ * w a + bad _ * 0; grind
    · by_cases e₁ : C.shift a Γ = σ + 2 ^ n
      · rw [if_pos (Or.inr e₁), if_neg e₀, if_pos e₁, e₁]; show _ = bad _ * 0 + bad _ * w a; grind
      · rw [if_neg (fun h => h.elim e₀ e₁), if_neg e₀, if_neg e₁]; grind
  rw [split]
  have one : 1 ≤ bad (c ^^^ σ) + bad (c ^^^ (σ + 2 ^ n)) := by
    have m₀ : (c ^^^ σ) % 2 ^ n = (c ^^^ (σ + 2 ^ n)) % 2 ^ n := by
      rw [Nat.xor_mod_two_pow, Nat.xor_mod_two_pow, Nat.add_mod_right]
    have d₀ : (c ^^^ σ) / 2 ^ n = c / 2 ^ n := by
      rw [← Nat.shiftRight_eq_div_pow, Nat.shiftRight_xor_distrib, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow,
        Nat.div_eq_of_lt s, Nat.xor_zero]
    have d₁ : (c ^^^ (σ + 2 ^ n)) / 2 ^ n = c / 2 ^ n ^^^ 1 := by
      rw [← Nat.shiftRight_eq_div_pow, Nat.shiftRight_xor_distrib, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow,
        Nat.add_div_right _ pos, Nat.div_eq_of_lt s]
    by_cases b : D ((c ^^^ σ) % 2 ^ n) ≠ (c ^^^ σ) / 2 ^ n
    · have := ind_nonneg (D ((c ^^^ (σ + 2 ^ n)) % 2 ^ n) ≠ (c ^^^ (σ + 2 ^ n)) / 2 ^ n)
      show 1 ≤ ind _ + ind _
      rw [ind_true b]; grind
    · have e : D ((c ^^^ σ) % 2 ^ n) = (c ^^^ σ) / 2 ^ n := Classical.not_not.1 b
      have b' : D ((c ^^^ (σ + 2 ^ n)) % 2 ^ n) ≠ (c ^^^ (σ + 2 ^ n)) / 2 ^ n := by
        rw [← m₀, e, d₀, d₁]
        intro same
        have : c / 2 ^ n ^^^ (c / 2 ^ n ^^^ 1) = c / 2 ^ n ^^^ (c / 2 ^ n) := congrArg (c / 2 ^ n ^^^ ·) same.symm
        rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor] at this
        exact absurd this (by decide)
      have := ind_nonneg (D ((c ^^^ σ) % 2 ^ n) ≠ (c ^^^ σ) / 2 ^ n)
      show 1 ≤ ind _ + ind _
      rw [ind_true b']; grind
  have a₀ : 0 ≤ C.share 𝓐 Γ σ := rsum_nonneg fun a _ => by split; exact w₀ a; exact Rat.le_refl
  have a₁ : 0 ≤ C.share 𝓐 Γ (σ + 2 ^ n) := rsum_nonneg fun a _ => by split; exact w₀ a; exact Rat.le_refl
  have b₀ : 0 ≤ bad (c ^^^ σ) := ind_nonneg _
  have b₁ : 0 ≤ bad (c ^^^ (σ + 2 ^ n)) := ind_nonneg _
  generalize bad (c ^^^ σ) = x at one b₀
  generalize bad (c ^^^ (σ + 2 ^ n)) = y at one b₁
  generalize C.share 𝓐 Γ σ = p at a₀
  generalize C.share 𝓐 Γ (σ + 2 ^ n) = q at a₁
  rcases (Rat.le_total : p ≤ q ∨ q ≤ p) with le | le
  · rw [Rat.min_def, if_pos le]
    have := Rat.mul_le_mul_of_nonneg_left (show 1 - x ≤ y by grind) a₀
    have := Rat.mul_le_mul_of_nonneg_right le b₁
    grind
  · have m : min p q = q := by
      rw [Rat.min_def]; split
      · exact Rat.le_antisymm ‹p ≤ q› le
      · rfl
    rw [m]
    have := Rat.mul_le_mul_of_nonneg_left (show 1 - y ≤ x by grind) a₁
    have := Rat.mul_le_mul_of_nonneg_right le b₀
    grind

end Circuit
end LerProof
