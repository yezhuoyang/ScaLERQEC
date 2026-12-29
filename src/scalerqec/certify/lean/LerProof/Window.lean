import LerProof.Prob
/-!
# Windows: a bound from below for every decoder

The bounds from above only need that faults are at most as likely as their prices.  A bound from below needs the law itself.
The noisy operations of a circuit are independent, and each of them has one of several outcomes: no fault, or one of its
faults.  A *draw* tells the outcome of every noisy operation, and `Draws E π` says that `E` is the expected value over draws
in which operation `j` has the outcome `k` with probability `π j k`, independently of the other operations.

A *window* is a set `Γ` of noisy operations together with a quantity `L` that only looks at `Γ`, with values between `0` and
`1`: the indicator of a list of joint outcomes of `Γ`.  `Floor E bad Γ L f W` says two things about it.  Whatever happens
outside of `Γ`, the draws that are counted by `L` and on which the decoder fails have at least the probability `f`; and the
draws counted by `L` have at most the probability `W`.  Both hold next to any quantity `G` that does not look at `Γ`.

* `Draws.floor_once`: for windows that do not share an operation, every failure in which exactly one window shows a listed
  outcome counts once, so the failures have at least the probability `Σ_t f_t Π_{t' ≠ t} (1 - W_t')`.
* `Draws.gain_ge`: this is at least `(Σ_t f_t) (1 - Σ_t W_t)`.
* `Draws.floor_pairs`: the bound of inclusion and exclusion, `Σ_t f_t - Σ_{t < t'} W_t W_t'`.
* `Floor.ofList`: a window from any list of different joint outcomes, with their exact probabilities.

Nothing is assumed about the decoder: `bad` is any set of draws.
-/
namespace LerProof
open DecoderProof

/-- The outcome of every noisy operation: `0` for no fault, `k + 1` for fault number `k`. -/
abbrev Draw := Nat → Nat

namespace Draw

/-- Operation `j` gets the outcome `k`. -/
def set (o : Draw) (j k : Nat) : Draw := fun i => if i = j then k else o i

/-- No fault in the operations of `Γ`. -/
def clear (o : Draw) (Γ : List Nat) : Draw := fun i => if i ∈ Γ then 0 else o i

/-- The outcomes of `a` in the operations of `Γ`, and those of `o` elsewhere. -/
def over (o : Draw) (Γ : List Nat) (a : Draw) : Draw := fun i => if i ∈ Γ then a i else o i

theorem set_set (o : Draw) (j k l : Nat) : (o.set j k).set j l = o.set j l := by
  funext i; simp only [set]; split <;> rfl

theorem set_self (o : Draw) (j : Nat) : o.set j (o j) = o := by
  funext i; by_cases e : i = j <;> simp [set, e]

theorem set_at (o : Draw) (j k : Nat) : o.set j k j = k := by simp [set]

theorem set_other (o : Draw) {i j : Nat} (ne : i ≠ j) (k : Nat) : o.set j k i = o i := by simp [set, ne]

theorem clear_set (o : Draw) {Γ : List Nat} {j : Nat} (hj : j ∈ Γ) (k : Nat) : (o.set j k).clear Γ = o.clear Γ := by
  funext i; simp only [clear, set]
  by_cases hi : i ∈ Γ
  · rw [if_pos hi, if_pos hi]
  · rw [if_neg hi, if_neg hi, if_neg fun e : i = j => hi (by rw [e]; exact hj)]

theorem clear_cons (o : Draw) (j : Nat) (Γ : List Nat) : o.clear (j :: Γ) = (o.clear Γ).set j 0 := by
  funext i; simp only [clear, set, List.mem_cons]
  by_cases e : i = j <;> simp [e]

theorem over_cons (o : Draw) (j : Nat) (Γ : List Nat) (a : Draw) : o.over (j :: Γ) a = (o.over Γ a).set j (a j) := by
  funext i; simp only [over, set, List.mem_cons]
  by_cases e : i = j <;> simp [e]

end Draw

/-- The quantity `F` does not look at operation `j`. -/
def Skips (F : Draw → Rat) (j : Nat) : Prop := ∀ o k, F (o.set j k) = F o

theorem Skips.mul {F G : Draw → Rat} {j : Nat} (hF : Skips F j) (hG : Skips G j) : Skips (fun o => F o * G o) j :=
  fun o k => by show F (o.set j k) * G (o.set j k) = F o * G o; rw [hF, hG]

theorem Skips.add {F G : Draw → Rat} {j : Nat} (hF : Skips F j) (hG : Skips G j) : Skips (fun o => F o + G o) j :=
  fun o k => by show F (o.set j k) + G (o.set j k) = F o + G o; rw [hF, hG]

theorem Skips.const (c : Rat) (j : Nat) : Skips (fun _ => c) j := fun _ _ => rfl

/-- `1` if operation `i` has the outcome `k`. -/
def shows (i k : Nat) (o : Draw) : Rat := if o i = k then 1 else 0

theorem shows_nonneg (i k : Nat) (o : Draw) : 0 ≤ shows i k o := by unfold shows; split <;> decide

theorem shows_le_one (i k : Nat) (o : Draw) : shows i k o ≤ 1 := by unfold shows; split <;> decide

theorem shows_skips {i j : Nat} (ne : i ≠ j) (k : Nat) : Skips (shows i k) j := fun o v => by
  rw [shows, shows, Draw.set_other o ne]

/-- `E` is the expected value over draws in which each operation has its outcome independently of the others, operation `j`
the outcome `k` with probability `π j k`: it is monotone and linear, and a quantity `G` that does not look at operation `j`
is independent of its outcome. -/
structure Draws (E : (Draw → Rat) → Rat) (π : Nat → Nat → Rat) : Prop where
  mono : ∀ {F G : Draw → Rat}, (∀ o, F o ≤ G o) → E F ≤ E G
  add : ∀ F G : Draw → Rat, E (fun o => F o + G o) = E F + E G
  mul : ∀ (c : Rat) (F : Draw → Rat), E (fun o => c * F o) = c * E F
  one : E (fun _ => 1) = 1
  indep : ∀ (j k : Nat) (G : Draw → Rat), Skips G j → E (fun o => shows j k o * G o) = π j k * E G

namespace Draws
variable {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} (h : Draws E π)
include h

theorem const (c : Rat) : E (fun _ => c) = c := by
  have := h.mul c fun _ => 1
  rw [h.one] at this
  simpa only [Rat.mul_one] using this

theorem zero : E (fun _ => 0) = 0 := h.const 0

theorem nonneg {F : Draw → Rat} (hF : ∀ o, 0 ≤ F o) : 0 ≤ E F := h.zero ▸ h.mono hF

theorem sub (F G : Draw → Rat) : E (fun o => F o - G o) = E F - E G := by
  have := h.add (fun o => F o - G o) G
  rw [show (fun o => F o - G o + G o) = F from funext fun o => by grind] at this
  grind

theorem sum {α : Type} (l : List α) (F : α → Draw → Rat) :
    E (fun o => rsum l fun a => F a o) = rsum l fun a => E (F a) := by
  induction l with
  | nil => exact h.zero
  | cons a l ih => simp only [rsum_cons, h.add, ih]

/-- The probability of an outcome is not negative. -/
theorem prob_nonneg (j k : Nat) : 0 ≤ π j k := by
  have := h.indep j k (fun _ => 1) (Skips.const 1 j)
  rw [h.one, Rat.mul_one] at this
  rw [← this]
  exact h.nonneg fun o => by rw [Rat.mul_one]; exact shows_nonneg j k o

/-- The probability of an outcome is at most one. -/
theorem prob_le_one (j k : Nat) : π j k ≤ 1 := by
  have := h.indep j k (fun _ => 1) (Skips.const 1 j)
  rw [h.one, Rat.mul_one] at this
  have le := h.mono (F := fun o => shows j k o * 1) (G := fun _ => 1) fun o => by
    show shows j k o * 1 ≤ 1
    rw [Rat.mul_one]; exact shows_le_one j k o
  rwa [this, h.one] at le

/-- **Operation `j` has the outcome `k`.**  The rest is as if this outcome had been put there. -/
theorem hit (j k : Nat) (F : Draw → Rat) : E (fun o => shows j k o * F o) = π j k * E fun o => F (o.set j k) := by
  have same : (fun o : Draw => shows j k o * F o) = fun o => shows j k o * F (o.set j k) := funext fun o => by
    unfold shows; split
    · next e => rw [← e, Draw.set_self]
    · rw [Rat.zero_mul, Rat.zero_mul]
  rw [same]
  exact h.indep j k _ fun o v => by rw [Draw.set_set]

end Draws

/-! ## Windows -/

/-- **A window.**  `L` counts the draws that show one of the listed outcomes in the operations `Γ`.  Next to any quantity `G`
that does not look at `Γ`, the counted draws in `bad` have at least the probability `f`, and all counted draws have at most
the probability `W`. -/
structure Floor (E : (Draw → Rat) → Rat) (bad : Draw → Prop) (Γ : List Nat) (L : Draw → Rat) (f W : Rat) : Prop where
  nonneg : ∀ o, 0 ≤ L o
  le_one : ∀ o, L o ≤ 1
  inside : ∀ j, j ∉ Γ → Skips L j
  floor : ∀ G : Draw → Rat, (∀ o, 0 ≤ G o) → (∀ j ∈ Γ, Skips G j) → f * E G ≤ E fun o => ind (bad o) * (L o * G o)
  mass : ∀ G : Draw → Rat, (∀ o, 0 ≤ G o) → (∀ j ∈ Γ, Skips G j) → E (fun o => L o * G o) ≤ W * E G

/-- A window with its numbers. -/
structure Window where
  Γ : List Nat
  L : Draw → Rat
  f : Rat
  W : Rat

/-- The window is what it says, and its numbers are in the right range. -/
structure Window.Ok (E : (Draw → Rat) → Rat) (bad : Draw → Prop) (w : Window) : Prop where
  floor : Floor E bad w.Γ w.L w.f w.W
  f_nonneg : 0 ≤ w.f
  W_le : w.W ≤ 1

/-- No two windows share an operation. -/
def Window.Apart (ws : List Window) : Prop := ws.Pairwise fun a b => ∀ j ∈ a.Γ, j ∉ b.Γ

/-- No window shows a listed outcome. -/
def Window.none : List Window → Draw → Rat
  | [], _ => 1
  | w :: ws, o => (1 - w.L o) * Window.none ws o

/-- Exactly one window shows a listed outcome. -/
def Window.once : List Window → Draw → Rat
  | [], _ => 0
  | w :: ws, o => w.L o * Window.none ws o + (1 - w.L o) * Window.once ws o

/-- The product of `1 - W` over the windows. -/
def Window.miss : List Window → Rat
  | [] => 1
  | w :: ws => (1 - w.W) * Window.miss ws

/-- `Σ_t f_t Π_{t' ≠ t} (1 - W_t')`. -/
def Window.gain : List Window → Rat
  | [] => 0
  | w :: ws => w.f * Window.miss ws + (1 - w.W) * Window.gain ws

/-- `Σ_t f_t`. -/
def Window.floors : List Window → Rat
  | [] => 0
  | w :: ws => w.f + Window.floors ws

/-- `Σ_t W_t`. -/
def Window.masses : List Window → Rat
  | [] => 0
  | w :: ws => w.W + Window.masses ws

/-- `Σ_{t < t'} W_t W_t'`. -/
def Window.pairs : List Window → Rat
  | [] => 0
  | w :: ws => w.W * Window.masses ws + Window.pairs ws

/-- `Σ_t L_t`. -/
def Window.count : List Window → Draw → Rat
  | [], _ => 0
  | w :: ws, o => w.L o + Window.count ws o

/-- `Σ_{t < t'} L_t L_t'`. -/
def Window.twice : List Window → Draw → Rat
  | [], _ => 0
  | w :: ws, o => w.L o * Window.count ws o + Window.twice ws o

section
variable {E : (Draw → Rat) → Rat} {bad : Draw → Prop}

private theorem none_once {ws : List Window} (ok : ∀ w ∈ ws, w.Ok E bad) (o : Draw) :
    0 ≤ Window.none ws o ∧ 0 ≤ Window.once ws o ∧ Window.none ws o + Window.once ws o ≤ 1 := by
  induction ws with
  | nil => simp only [Window.none, Window.once]; grind
  | cons w ws ih =>
    obtain ⟨a, b, c⟩ := ih fun v hv => ok v (List.mem_cons_of_mem _ hv)
    have l₀ := (ok w List.mem_cons_self).floor.nonneg o
    have l₁ := (ok w List.mem_cons_self).floor.le_one o
    have l₂ : 0 ≤ 1 - w.L o := by grind
    simp only [Window.none, Window.once]
    refine ⟨Rat.mul_nonneg l₂ a, Rat.add_nonneg (Rat.mul_nonneg l₀ a) (Rat.mul_nonneg l₂ b), ?_⟩
    have := Rat.mul_le_mul_of_nonneg_left c l₂
    have := Rat.mul_le_mul_of_nonneg_left (show Window.none ws o ≤ 1 by grind) l₀
    grind

private theorem skips_tail {ws : List Window} (ok : ∀ w ∈ ws, w.Ok E bad) {j : Nat} (hj : ∀ w ∈ ws, j ∉ w.Γ) :
    Skips (Window.none ws) j ∧ Skips (Window.once ws) j ∧ Skips (Window.count ws) j := by
  induction ws with
  | nil => exact ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl⟩
  | cons w ws ih =>
    obtain ⟨a, b, c⟩ := ih (fun v hv => ok v (List.mem_cons_of_mem _ hv)) fun v hv => hj v (List.mem_cons_of_mem _ hv)
    have l := (ok w List.mem_cons_self).floor.inside j (hj w List.mem_cons_self)
    exact ⟨fun o k => by simp only [Window.none, l o k, a o k], fun o k => by simp only [Window.once, l o k, a o k, b o k],
      fun o k => by simp only [Window.count, l o k, c o k]⟩

private theorem miss_gain {ws : List Window} (ok : ∀ w ∈ ws, w.Ok E bad) : 0 ≤ Window.miss ws ∧ 0 ≤ Window.gain ws := by
  induction ws with
  | nil => simp only [Window.miss, Window.gain]; grind
  | cons w ws ih =>
    obtain ⟨a, b⟩ := ih fun v hv => ok v (List.mem_cons_of_mem _ hv)
    have w₁ : 0 ≤ 1 - w.W := by have := (ok w List.mem_cons_self).W_le; grind
    exact ⟨Rat.mul_nonneg w₁ a, Rat.add_nonneg (Rat.mul_nonneg (ok w List.mem_cons_self).f_nonneg a) (Rat.mul_nonneg w₁ b)⟩

end

namespace Draws
variable {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} (h : Draws E π) {bad : Draw → Prop}
include h

/-- Next to a quantity `G` that does not look at the windows: the failures in which exactly one window shows a listed
outcome, and the draws in which none does. -/
private theorem once_le {ws : List Window} (ok : ∀ w ∈ ws, w.Ok E bad) (apart : Window.Apart ws) (G : Draw → Rat)
    (hG : ∀ o, 0 ≤ G o) (skips : ∀ w ∈ ws, ∀ j ∈ w.Γ, Skips G j) :
    Window.gain ws * E G ≤ E (fun o => ind (bad o) * (Window.once ws o * G o)) ∧
      Window.miss ws * E G ≤ E (fun o => Window.none ws o * G o) := by
  induction ws generalizing G with
  | nil =>
    have zero : (fun o => ind (bad o) * (Window.once [] o * G o)) = fun _ => 0 :=
      funext fun o => by simp only [Window.once]; grind
    have same : (fun o => Window.none [] o * G o) = G := funext fun o => by simp only [Window.none]; grind
    rw [zero, same, h.zero]
    simp only [Window.gain, Window.miss]
    constructor <;> grind
  | cons w ws ih =>
    have okw := ok w List.mem_cons_self
    have oks : ∀ v ∈ ws, v.Ok E bad := fun v hv => ok v (List.mem_cons_of_mem _ hv)
    obtain ⟨far, aparts⟩ := List.pairwise_cons.1 apart
    obtain ⟨m₀, g₀⟩ := miss_gain oks
    have f₀ := okw.f_nonneg
    have w₁ : 0 ≤ 1 - w.W := by have := okw.W_le; grind
    have EG := h.nonneg hG
    -- the quantity `(1 - L) * G` does not look at the other windows
    have G' : ∀ o, 0 ≤ (1 - w.L o) * G o := fun o =>
      Rat.mul_nonneg (by have := okw.floor.le_one o; grind) (hG o)
    have skips' : ∀ v ∈ ws, ∀ j ∈ v.Γ, Skips (fun o => (1 - w.L o) * G o) j := fun v hv j hj =>
      Skips.mul (fun o k => by rw [okw.floor.inside j (fun inw => far v hv j inw hj) o k])
        (skips v (List.mem_cons_of_mem _ hv) j hj)
    obtain ⟨one, none⟩ := ih oks aparts _ G' skips'
    -- the other windows do not look at this one
    have tail (j : Nat) (hj : j ∈ w.Γ) := skips_tail oks (j := j) fun v hv => far v hv j hj
    have N : ∀ o, 0 ≤ Window.none ws o * G o := fun o => Rat.mul_nonneg (none_once oks o).1 (hG o)
    have skipsN : ∀ j ∈ w.Γ, Skips (fun o => Window.none ws o * G o) j := fun j hj =>
      Skips.mul (tail j hj).1 (skips w List.mem_cons_self j hj)
    have here := okw.floor.floor _ N skipsN
    obtain ⟨-, rest⟩ := ih oks aparts G hG fun v hv => skips v (List.mem_cons_of_mem _ hv)
    -- the mass of this window
    have mass := okw.floor.mass G hG (skips w List.mem_cons_self)
    have split : E (fun o => (1 - w.L o) * G o) = E G - E fun o => w.L o * G o := by
      rw [← h.sub]; congr 1; funext o; grind
    constructor
    · have sum : (fun o => ind (bad o) * (Window.once (w :: ws) o * G o)) = fun o =>
          ind (bad o) * (w.L o * (Window.none ws o * G o)) + ind (bad o) * (Window.once ws o * ((1 - w.L o) * G o)) :=
        funext fun o => by simp only [Window.once]; grind
      rw [sum, h.add]
      have a := Rat.mul_le_mul_of_nonneg_left rest f₀
      have b := Rat.mul_le_mul_of_nonneg_left (show (1 - w.W) * E G ≤ E fun o => (1 - w.L o) * G o by grind) g₀
      simp only [Window.gain]
      grind
    · have same : (fun o => Window.none (w :: ws) o * G o) = fun o => Window.none ws o * ((1 - w.L o) * G o) :=
        funext fun o => by simp only [Window.none]; grind
      rw [same]
      have b := Rat.mul_le_mul_of_nonneg_left (show (1 - w.W) * E G ≤ E fun o => (1 - w.L o) * G o by grind) m₀
      simp only [Window.miss]
      grind

/-- **Windows that do not share an operation.**  Every decoder fails at least with the probability
`Σ_t f_t Π_{t' ≠ t} (1 - W_t')`: the failures in which exactly one window shows a listed outcome. -/
theorem floor_once {ws : List Window} (ok : ∀ w ∈ ws, w.Ok E bad) (apart : Window.Apart ws) :
    Window.gain ws ≤ E fun o => ind (bad o) := by
  have := (h.once_le ok apart (fun _ => 1) (fun _ => (by decide : (0 : Rat) ≤ 1)) fun _ _ _ _ => Skips.const 1 _).1
  rw [h.one, Rat.mul_one] at this
  refine Rat.le_trans this (h.mono fun o => ?_)
  obtain ⟨a, b, c⟩ := none_once ok o
  have := Rat.mul_le_mul_of_nonneg_left (show Window.once ws o ≤ 1 by grind) (ind_nonneg (bad o))
  grind

/-- The simpler bound `(Σ_t f_t) (1 - Σ_t W_t)`. -/
theorem gain_ge {ws : List Window} (ok : ∀ w ∈ ws, w.Ok E bad) :
    Window.floors ws * (1 - Window.masses ws) ≤ Window.gain ws ∧ 1 - Window.masses ws ≤ Window.miss ws ∧
      0 ≤ Window.floors ws ∧ 0 ≤ Window.masses ws := by
  induction ws with
  | nil => simp only [Window.floors, Window.masses, Window.gain, Window.miss]; grind
  | cons w ws ih =>
    have okw := ok w List.mem_cons_self
    have oks : ∀ v ∈ ws, v.Ok E bad := fun v hv => ok v (List.mem_cons_of_mem _ hv)
    obtain ⟨a, b, c, d⟩ := ih oks
    obtain ⟨m₀, g₀⟩ := miss_gain oks
    have f₀ := okw.f_nonneg
    have w₁ : 0 ≤ 1 - w.W := by have := okw.W_le; grind
    have W₀ : 0 ≤ w.W := by
      have m := okw.floor.mass (fun _ => 1) (fun _ => (by decide : (0 : Rat) ≤ 1)) fun _ _ => Skips.const 1 _
      have n := h.nonneg (F := fun o => w.L o * 1) fun o => by show 0 ≤ w.L o * 1; rw [Rat.mul_one]; exact okw.floor.nonneg o
      rw [h.one, Rat.mul_one] at m
      exact Rat.le_trans n m
    simp only [Window.floors, Window.masses, Window.gain, Window.miss]
    have x := Rat.mul_le_mul_of_nonneg_left b f₀
    have y := Rat.mul_le_mul_of_nonneg_left a w₁
    have z := Rat.mul_le_mul_of_nonneg_left b w₁
    have u := Rat.mul_nonneg f₀ W₀
    have v := Rat.mul_nonneg (Rat.mul_nonneg c W₀) d
    have t := Rat.mul_nonneg W₀ d
    refine ⟨?_, ?_, Rat.add_nonneg f₀ c, Rat.add_nonneg W₀ d⟩ <;> grind

omit h in
/-- However many windows show a listed outcome, their number minus the number of pairs among them is at most one. -/
private theorem count_twice {ws : List Window} (ok : ∀ w ∈ ws, w.Ok E bad) (o : Draw) :
    0 ≤ Window.count ws o ∧ 0 ≤ Window.twice ws o ∧ Window.count ws o - Window.twice ws o ≤ 1 := by
  induction ws with
  | nil => simp only [Window.count, Window.twice]; grind
  | cons w ws ih =>
    obtain ⟨c₀, t₀, le⟩ := ih fun v hv => ok v (List.mem_cons_of_mem _ hv)
    have l₀ := (ok w List.mem_cons_self).floor.nonneg o
    have l₁ := (ok w List.mem_cons_self).floor.le_one o
    have p := Rat.mul_nonneg l₀ c₀
    simp only [Window.count, Window.twice]
    refine ⟨Rat.add_nonneg l₀ c₀, Rat.add_nonneg p t₀, ?_⟩
    rcases (Rat.le_total : Window.count ws o ≤ 1 ∨ 1 ≤ Window.count ws o) with c | c
    · have := Rat.mul_le_mul_of_nonneg_right l₁ (show 0 ≤ 1 - Window.count ws o by grind); grind
    · have := Rat.mul_nonneg l₀ (show 0 ≤ Window.count ws o - 1 by grind); grind

private theorem pairs_le {ws : List Window} (ok : ∀ w ∈ ws, w.Ok E bad) (apart : Window.Apart ws) :
    E (Window.count ws) ≤ Window.masses ws ∧ E (Window.twice ws) ≤ Window.pairs ws ∧
      Window.floors ws ≤ E fun o => ind (bad o) * Window.count ws o := by
  induction ws with
  | nil =>
    simp only [Window.masses, Window.pairs, Window.floors]
    have z : E (Window.count []) = 0 := h.zero
    have z' : E (Window.twice []) = 0 := h.zero
    have z'' : (E fun o => ind (bad o) * Window.count [] o) = 0 := by
      have : (fun o => ind (bad o) * Window.count [] o) = fun _ => 0 := funext fun o => Rat.mul_zero _
      rw [this]; exact h.zero
    rw [z, z', z'']; exact ⟨Rat.le_refl, Rat.le_refl, Rat.le_refl⟩
  | cons w ws ih =>
    obtain ⟨hw, apart⟩ := List.pairwise_cons.1 apart
    have okw := ok w List.mem_cons_self
    have oks : ∀ v ∈ ws, v.Ok E bad := fun v hv => ok v (List.mem_cons_of_mem _ hv)
    obtain ⟨c, t, f⟩ := ih oks apart
    have one := okw.floor.mass (fun _ => 1) (fun _ => (by decide : (0 : Rat) ≤ 1)) fun _ _ => Skips.const 1 _
    have own : E w.L ≤ w.W := by
      have same : (fun o => w.L o * 1) = w.L := funext fun o => Rat.mul_one _
      rwa [same, h.one, Rat.mul_one] at one
    have W₀ : 0 ≤ w.W := Rat.le_trans (h.nonneg okw.floor.nonneg) own
    have both := okw.floor.mass (Window.count ws) (fun o => (count_twice oks o).1)
      fun j hj => (skips_tail oks fun v hv => hw v hv j hj).2.2
    have fl := okw.floor.floor (fun _ => 1) (fun _ => (by decide : (0 : Rat) ≤ 1)) fun _ _ => Skips.const 1 _
    have fl' : w.f ≤ E fun o => ind (bad o) * w.L o := by
      have same : (fun o => ind (bad o) * (w.L o * 1)) = fun o => ind (bad o) * w.L o := funext fun o => by rw [Rat.mul_one]
      rwa [same, h.one, Rat.mul_one] at fl
    have e₁ : E (Window.count (w :: ws)) = E w.L + E (Window.count ws) := h.add _ _
    have e₂ : E (Window.twice (w :: ws)) = E (fun o => w.L o * Window.count ws o) + E (Window.twice ws) := h.add _ _
    have e₃ : (E fun o => ind (bad o) * Window.count (w :: ws) o)
        = (E fun o => ind (bad o) * w.L o) + E fun o => ind (bad o) * Window.count ws o := by
      rw [← h.add]; congr 1; funext o; simp only [Window.count]; grind
    have m := Rat.mul_le_mul_of_nonneg_left c W₀
    simp only [Window.masses, Window.pairs, Window.floors]
    rw [e₁, e₂, e₃]
    refine ⟨?_, ?_, ?_⟩ <;> grind

/-- **Inclusion and exclusion.**  For windows that do not share an operation, every decoder fails at least with the
probability `Σ_t f_t - Σ_{t < t'} W_t W_t'`. -/
theorem floor_pairs {ws : List Window} (ok : ∀ w ∈ ws, w.Ok E bad) (apart : Window.Apart ws) :
    Window.floors ws - Window.pairs ws ≤ E fun o => ind (bad o) := by
  obtain ⟨_, t, f⟩ := h.pairs_le ok apart
  have point := h.mono (F := fun o => ind (bad o) * Window.count ws o - Window.twice ws o) (G := fun o => ind (bad o))
    fun o => by
      obtain ⟨c₀, t₀, le⟩ := count_twice ok o
      show ind (bad o) * Window.count ws o - Window.twice ws o ≤ ind (bad o)
      by_cases b : bad o
      · rw [ind_true b]; grind
      · rw [ind_false b]; grind
  rw [h.sub] at point
  grind

end Draws

/-! ## A window from a list of joint outcomes -/

/-- The probability that the operations of `Γ` have the outcomes of `a`. -/
def weight (π : Nat → Nat → Rat) (a : Draw) : List Nat → Rat
  | [] => 1
  | j :: Γ => π j (a j) * weight π a Γ

/-- `1` if the operations of `Γ` have the outcomes of `a`. -/
def agrees (a : Draw) : List Nat → Draw → Rat
  | [], _ => 1
  | j :: Γ, o => shows j (a j) o * agrees a Γ o

theorem agrees_eq (a : Draw) (Γ : List Nat) (o : Draw) : agrees a Γ o = ind (∀ j ∈ Γ, o j = a j) := by
  induction Γ with
  | nil => rw [agrees, ind_true (by simp)]
  | cons j Γ ih =>
    rw [agrees, ih, shows]
    by_cases e : o j = a j
    · rw [if_pos e, Rat.one_mul]
      by_cases all : ∀ i ∈ Γ, o i = a i
      · rw [ind_true all, ind_true (by simpa [e] using all)]
      · rw [ind_false all, ind_false (fun both => all fun i hi => both i (List.mem_cons_of_mem _ hi))]
    · rw [if_neg e, Rat.zero_mul, ind_false fun both => e (both j List.mem_cons_self)]

theorem agrees_skips (a : Draw) {Γ : List Nat} {j : Nat} (hj : j ∉ Γ) : Skips (agrees a Γ) j := by
  induction Γ with
  | nil => exact fun _ _ => rfl
  | cons i Γ ih =>
    have ne : i ≠ j := fun e => hj (e ▸ List.mem_cons_self)
    exact Skips.mul (shows_skips ne _) (ih fun m => hj (List.mem_cons_of_mem _ m))

/-- A quantity that does not look at `Γ` does not change if the outcomes there are replaced. -/
theorem over_skips {G : Draw → Rat} {Γ : List Nat} (hG : ∀ j ∈ Γ, Skips G j) (o a : Draw) : G (o.over Γ a) = G o := by
  induction Γ with
  | nil => rfl
  | cons j Γ ih =>
    rw [Draw.over_cons, hG j List.mem_cons_self]
    exact ih fun i hi => hG i (List.mem_cons_of_mem _ hi)

/-- The same for the draw without faults in `Γ`. -/
theorem clear_skips {G : Draw → Rat} {Γ : List Nat} (hG : ∀ j ∈ Γ, Skips G j) (o : Draw) : G (o.clear Γ) = G o :=
  over_skips hG o fun _ => 0

/-- **The operations of `Γ` have the outcomes of `a`.**  This has the product of the probabilities of these outcomes, and
the rest is as if they had been put there. -/
theorem Draws.exactly {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} (h : Draws E π) {Γ : List Nat} (nodup : Γ.Nodup)
    (a : Draw) (F : Draw → Rat) :
    E (fun o => agrees a Γ o * F o) = weight π a Γ * E fun o => F (o.over Γ a) := by
  induction Γ generalizing F with
  | nil =>
    have : (fun o : Draw => agrees a [] o * F o) = F := funext fun o => by rw [agrees, Rat.one_mul]
    rw [this, weight, Rat.one_mul]; rfl
  | cons j Γ ih =>
    obtain ⟨hj, nodup⟩ := List.nodup_cons.1 nodup
    have first : (fun o : Draw => agrees a (j :: Γ) o * F o) = fun o => shows j (a j) o * (agrees a Γ o * F o) :=
      funext fun o => by rw [agrees, Rat.mul_assoc]
    have second : (fun o : Draw => agrees a Γ (o.set j (a j)) * F (o.set j (a j)))
        = fun o => agrees a Γ o * F (o.set j (a j)) := funext fun o => by rw [agrees_skips a hj]
    rw [first, h.hit, second, ih nodup, weight, Rat.mul_assoc]
    simp only [Draw.over_cons]

/-- At most one of several different joint outcomes is there. -/
theorem agrees_sum_le {Γ : List Nat} {𝓐 : List Draw} (differ : 𝓐.Pairwise fun a b => ∃ j ∈ Γ, a j ≠ b j) (o : Draw) :
    rsum 𝓐 (fun a => agrees a Γ o) ≤ 1 := by
  induction 𝓐 with
  | nil => rw [rsum_nil]; decide
  | cons a 𝓐 ih =>
    obtain ⟨far, differ⟩ := List.pairwise_cons.1 differ
    rw [rsum_cons, agrees_eq]
    by_cases all : ∀ j ∈ Γ, o j = a j
    · have none : rsum 𝓐 (fun b => agrees b Γ o) = rsum 𝓐 fun _ => 0 := rsum_congr fun b hb => by
        obtain ⟨j, hj, ne⟩ := far b hb
        rw [agrees_eq, ind_false fun same => ne ((all j hj).symm.trans (same j hj))]
      rw [none, rsum_zero, ind_true all, Rat.add_zero]; exact Rat.le_refl
    · rw [ind_false all, Rat.zero_add]; exact ih differ

/-- **A window from any list of joint outcomes.**  The listed draws differ from each other in `Γ`.  If, whatever happens
outside of `Γ`, the listed outcomes that make a failure have at least the probability `f`, then `f` is the floor of the
window, and its mass is the probability of the list. -/
theorem Floor.ofList {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} (h : Draws E π) {bad : Draw → Prop}
    {Γ : List Nat} (nodup : Γ.Nodup) {𝓐 : List Draw} (differ : 𝓐.Pairwise fun a b => ∃ j ∈ Γ, a j ≠ b j) {f : Rat}
    (loss : ∀ u : Draw, f ≤ rsum 𝓐 fun a => weight π a Γ * ind (bad (u.over Γ a))) :
    Floor E bad Γ (fun o => rsum 𝓐 fun a => agrees a Γ o) f (rsum 𝓐 fun a => weight π a Γ) where
  nonneg o := rsum_nonneg fun a _ => by rw [agrees_eq]; exact ind_nonneg _
  le_one o := agrees_sum_le differ o
  inside j hj o k := rsum_congr fun a _ => agrees_skips a hj o k
  floor G hG skips := by
    have left : (fun o => ind (bad o) * ((rsum 𝓐 fun a => agrees a Γ o) * G o))
        = fun o => rsum 𝓐 fun a => agrees a Γ o * (ind (bad o) * G o) := funext fun o => by
      rw [← Rat.mul_assoc, Rat.mul_comm (ind (bad o)), Rat.mul_assoc, Rat.mul_comm, ← rsum_mul]
      exact rsum_congr fun a _ => Rat.mul_comm _ _
    have each (a : Draw) : E (fun o => agrees a Γ o * (ind (bad o) * G o))
        = E fun o => weight π a Γ * ind (bad (o.over Γ a)) * G o := by
      rw [h.exactly nodup, ← h.mul]
      congr 1; funext o; rw [over_skips skips, Rat.mul_assoc]
    rw [left, h.sum, rsum_congr fun a _ => each a, ← h.sum]
    have : f * E G = E fun o => f * G o := (h.mul f G).symm
    rw [this]
    refine h.mono fun o => ?_
    have swap : (rsum 𝓐 fun a => weight π a Γ * ind (bad (o.over Γ a)) * G o)
        = G o * rsum 𝓐 fun a => weight π a Γ * ind (bad (o.over Γ a)) := by
      rw [← rsum_mul]; exact rsum_congr fun a _ => Rat.mul_comm _ _
    rw [swap, Rat.mul_comm f]
    exact Rat.mul_le_mul_of_nonneg_left (loss o) (hG o)
  mass G hG skips := by
    have left : (fun o => (rsum 𝓐 fun a => agrees a Γ o) * G o) = fun o => rsum 𝓐 fun a => agrees a Γ o * G o :=
      funext fun o => by
        rw [Rat.mul_comm, ← rsum_mul]; exact rsum_congr fun a _ => Rat.mul_comm _ _
    have each (a : Draw) : E (fun o => agrees a Γ o * G o) = weight π a Γ * E G := by
      rw [h.exactly nodup]; congr 2; funext o; exact over_skips skips o a
    rw [left, h.sum, rsum_congr fun a _ => each a]
    have : (rsum 𝓐 fun a => weight π a Γ * E G) = (rsum 𝓐 fun a => weight π a Γ) * E G := by
      rw [Rat.mul_comm, ← rsum_mul]; exact rsum_congr fun a _ => Rat.mul_comm _ _
    rw [this]; exact Rat.le_refl

end LerProof
