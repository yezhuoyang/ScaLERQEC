import LerProof.EverySteps
import LerProof.Eval
import LerProof.Price
/-!
# The upper end as a count, for a decoder with weights

`every_gap` takes the condition "the free steps weigh at most as much as the errors" by a factor for each error and each free step.  Here the
condition is counted.  The decoder has a weight for each kind of steps (`Weights`).  A gap from one place to another weighs at least
`Weights.gap`, the largest one of a few linear functions of the displacement.

`ride` adds up all ways on from a place with `n` more errors.  Each way counts the product of the prices of its errors, times `f` of its *load*: what
its gaps weigh, and for each error what it weighs less than the heaviest step.  So the free steps weigh at most as much as the `n` errors if
the load is at most `n · top`.  Time has no ends in it, so the sum is the same for each layer (`starts_ride`).
-/
namespace LerProof
open DecoderProof

/-- The sum of `f` over a list. -/
def nsum {α : Type} (l : List α) (f : α → Nat) : Nat := (l.map f).sum

section
variable {α β : Type}
@[simp] theorem nsum_nil (f : α → Nat) : nsum [] f = 0 := rfl
@[simp] theorem nsum_cons (a : α) (l : List α) (f : α → Nat) : nsum (a :: l) f = f a + nsum l f := rfl
theorem nsum_append (l k : List α) (f : α → Nat) : nsum (l ++ k) f = nsum l f + nsum k f := by simp [nsum]
theorem nsum_cast (l : List α) (f : α → Nat) : ((nsum l f : Nat) : Rat) = rsum l fun a => (f a : Rat) := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [nsum_cons, rsum_cons, Rat.natCast_add, ih]
theorem nsum_congr {l : List α} {f g : α → Nat} (h : ∀ a ∈ l, f a = g a) : nsum l f = nsum l g := by
  rw [nsum, nsum, List.map_congr_left h]
theorem nsum_mul (c : Nat) (l : List α) (f : α → Nat) : nsum l (fun a => c * f a) = c * nsum l f := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [nsum_cons, nsum_cons, ih, Nat.mul_add]
theorem nsum_zero {l : List α} {f : α → Nat} (h : ∀ a ∈ l, f a = 0) : nsum l f = 0 := by
  rw [nsum_congr h]; induction l <;> simp_all [nsum]
end

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

private theorem all_zero {α : Type} {l : List α} {f : α → Rat} (h : ∀ a ∈ l, f a = 0) : rsum l f = 0 := by
  rw [rsum_congr h, rsum_zero]


/-- All layers of a place, seen from another place. -/
theorem times_sum {A J b₀ : Nat} (hA : A ≤ J + 1) (hb : b₀ ≤ J) {h : Int → Rat} (h₀ : ∀ z, 0 ≤ h z) :
    rsum (List.range A) (fun b : Nat => h (b - b₀)) ≤ rsum (List.range (2 * J + 1)) fun j : Nat => h (j - J) := by
  have := rsum_le_range (l := (List.range A).map fun b => b + (J - b₀)) (n := 2 * J + 1) (f := fun j : Nat => h (j - J))
    (nodup_map List.nodup_range fun b _ b' _ h => by omega)
    (fun a ha => by obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha; have := List.mem_range.1 hb; omega) fun _ _ => h₀ _
  rw [rsum_map] at this
  refine Rat.le_trans (le_of_same (rsum_congr fun b _ => congrArg h ?_)) this
  omega

namespace Memory

/-! ## The weights of a decoder -/

/-- The largest value of a few linear functions of `(x, y)`, and zero. -/
def highest (l : List (Int × Int)) (x y : Int) : Int := l.foldr (fun c m => max (c.1 * x + c.2 * y) m) 0

theorem highest_le {l : List (Int × Int)} {x y B : Int} (h₀ : 0 ≤ B) (h : ∀ c ∈ l, c.1 * x + c.2 * y ≤ B) : highest l x y ≤ B := by
  induction l with
  | nil => exact h₀
  | cons c l ih =>
    have := h c List.mem_cons_self
    have := ih fun c hc => h c (List.mem_cons_of_mem _ hc)
    simp only [highest, List.foldr_cons] at this ⊢; omega

theorem highest_nonneg (l : List (Int × Int)) (x y : Int) : 0 ≤ highest l x y := by
  induction l with
  | nil => exact Int.le_refl _
  | cons c l ih => simp only [highest, List.foldr_cons] at ih ⊢; omega

theorem le_highest {l : List (Int × Int)} {c : Int × Int} (hc : c ∈ l) (x y : Int) : c.1 * x + c.2 * y ≤ highest l x y := by
  induction l with
  | nil => cases hc
  | cons c' l ih =>
    simp only [highest, List.foldr_cons] at ih ⊢
    rcases List.mem_cons.1 hc with rfl | hc
    · omega
    · have := ih hc; omega

/-- **The weights of a decoder**: `mid` for the six kinds of steps, in the order of `kinds`, and `side` for each step at one of the two sides.

The other numbers say what a walk weighs at least that goes `x` levels, `y` columns and `z` layers on: `level · |x|`, `|α x + β y|` for each pair
`(α, β)` in `flat`, and `|α x + β y + time · z|` for each pair in `main` (`Weights.gap`). -/
structure Weights where
  mid : List Nat
  side : Nat
  level : Nat
  time : Nat
  main : List (Int × Int)
  flat : List (Int × Int)

namespace Weights
variable (W : Weights)

/-- What a step of the kind `δ` weighs, not at a side. -/
def kind (δ : Point) : Nat := W.mid.getD (kinds.idxOf δ) 0

/-- What the heaviest step weighs. -/
def top : Nat := W.mid.foldr max W.side

def lines : List (Nat × List (Int × Int)) := [(W.time, W.main), (0, W.flat)]

/-- What a walk weighs at least that goes `x` levels, `y` columns and `z` layers on. -/
def gap (x y z : Int) : Nat := W.lines.foldr
  (fun s m => max (max (highest s.2 x y + s.1 * z).toNat (highest s.2 (-x) (-y) - s.1 * z).toNat) m) (W.level * x.natAbs)

/-- The linear functions are never more than the weight of a step. -/
def Good : Prop := 0 < W.side ∧ ∀ δ ∈ kinds, 0 < W.kind δ ∧ W.level * δ.1 ≤ W.kind δ ∧
  ∀ s ∈ W.lines, ∀ c ∈ ((0, 0) : Int × Int) :: s.2, (c.1 * δ.1 + c.2 * δ.2.1 + s.1 * δ.2.2).natAbs ≤ W.kind δ

instance : Decidable W.Good := by unfold Good; infer_instance

variable {W}

theorem side_le_top : W.side ≤ W.top := by
  unfold top
  induction W.mid with
  | nil => exact Nat.le_refl _
  | cons a l ih => rw [List.foldr_cons]; omega

theorem kind_le_top (δ : Point) : W.kind δ ≤ W.top := by
  unfold kind top
  generalize kinds.idxOf δ = i
  induction W.mid generalizing i with
  | nil => rw [List.getD_nil]; exact Nat.zero_le _
  | cons a l ih =>
    rw [List.foldr_cons]
    cases i with
    | zero => rw [List.getD_cons_zero]; omega
    | succ i => rw [List.getD_cons_succ]; have := ih i; omega

theorem gap_le {x y z : Int} {B : Nat} : W.gap x y z ≤ B ↔ W.level * x.natAbs ≤ B ∧
    ∀ s ∈ W.lines, highest s.2 x y + s.1 * z ≤ B ∧ highest s.2 (-x) (-y) - s.1 * z ≤ B := by
  unfold gap
  induction W.lines with
  | nil => simp
  | cons s l ih =>
    rw [List.foldr_cons, Nat.max_le, Nat.max_le, ih, List.forall_mem_cons, Int.toNat_le, Int.toNat_le]
    exact ⟨fun h => ⟨h.2.1, h.1, h.2.2⟩, fun h => ⟨h.2.1, h.1, h.2.2⟩⟩

theorem level_gap (x y z : Int) : W.level * x.natAbs ≤ W.gap x y z := (gap_le.1 (Nat.le_refl _)).1

theorem time_gap (x y z : Int) : W.time * z.natAbs ≤ W.gap x y z := by
  have h := (gap_le.1 (Nat.le_refl (W.gap x y z))).2 _ List.mem_cons_self
  generalize W.gap x y z = B at *
  have := highest_nonneg W.main x y
  have := highest_nonneg W.main (-x) (-y)
  simp only at h
  rcases Int.natAbs_eq z with e | e <;> rw [e] at h
  · have : ((W.time * z.natAbs : Nat) : Int) = W.time * (z.natAbs : Int) := Int.natCast_mul ..
    omega
  · have : ((W.time * z.natAbs : Nat) : Int) = W.time * (z.natAbs : Int) := Int.natCast_mul ..
    have : (W.time : Int) * -(z.natAbs : Int) = -(W.time * (z.natAbs : Int)) := Int.mul_neg ..
    omega

theorem gap_zero : W.gap 0 0 0 = 0 := by
  refine Nat.le_zero.1 (gap_le.2 ⟨by simp, fun s _ => ?_⟩)
  have : highest s.2 0 0 ≤ 0 := highest_le (Int.le_refl _) fun c _ => by simp
  have h' : highest s.2 (-0) (-0) ≤ 0 := highest_le (Int.le_refl _) fun c _ => by simp
  constructor <;> simp only [Int.mul_zero] <;> omega

/-- One more step, forward or back. -/
theorem gap_step (good : W.Good) {δ : Point} (hδ : δ ∈ kinds) (x y z : Int) :
    W.gap (x + δ.1) (y + δ.2.1) (z + δ.2.2) ≤ W.gap x y z + W.kind δ ∧ W.gap (x - δ.1) (y - δ.2.1) (z - δ.2.2) ≤ W.gap x y z + W.kind δ := by
  obtain ⟨-, level, lines⟩ := good.2 δ hδ
  obtain ⟨h₁, h₂⟩ := gap_le.1 (Nat.le_refl (W.gap x y z))
  have lev : ∀ a : Nat, W.level * (x.natAbs + a) = W.level * x.natAbs + W.level * a := fun a => Nat.mul_add ..
  have up : ∀ {a : Nat}, a ≤ x.natAbs + δ.1 → W.level * a ≤ W.gap x y z + W.kind δ := fun h =>
    Nat.le_trans (Nat.mul_le_mul_left _ h) (by rw [lev]; omega)
  constructor
  · refine gap_le.2 ⟨up (by omega), fun s hs => ?_⟩
    have hl := lines s hs
    have h := h₂ s hs
    have zero := hl (0, 0) List.mem_cons_self
    have m : (s.1 : Int) * (z + δ.2.2) = s.1 * z + s.1 * δ.2.2 := Int.mul_add ..
    have n₁ := highest_nonneg s.2 x y
    have n₂ := highest_nonneg s.2 (-x) (-y)
    simp only [Int.zero_mul, Int.zero_add] at zero
    constructor
    · have : highest s.2 (x + δ.1) (y + δ.2.1) ≤ W.gap x y z + W.kind δ - s.1 * (z + δ.2.2) := highest_le (by omega) fun c hc => by
        have a := hl c (List.mem_cons_of_mem _ hc)
        have b := le_highest hc x y
        rw [Int.mul_add, Int.mul_add]; omega
      push_cast; omega
    · have : highest s.2 (-(x + δ.1)) (-(y + δ.2.1)) ≤ W.gap x y z + W.kind δ + s.1 * (z + δ.2.2) := highest_le (by omega) fun c hc => by
        have a := hl c (List.mem_cons_of_mem _ hc)
        have b := le_highest hc (-x) (-y)
        rw [Int.mul_neg, Int.mul_neg] at b
        rw [Int.mul_neg, Int.mul_neg, Int.mul_add, Int.mul_add]; omega
      push_cast; omega
  · refine gap_le.2 ⟨up (by omega), fun s hs => ?_⟩
    have hl := lines s hs
    have h := h₂ s hs
    have zero := hl (0, 0) List.mem_cons_self
    have m : (s.1 : Int) * (z - δ.2.2) = s.1 * z - s.1 * δ.2.2 := Int.mul_sub ..
    have n₁ := highest_nonneg s.2 x y
    have n₂ := highest_nonneg s.2 (-x) (-y)
    simp only [Int.zero_mul, Int.zero_add] at zero
    constructor
    · have : highest s.2 (x - δ.1) (y - δ.2.1) ≤ W.gap x y z + W.kind δ - s.1 * (z - δ.2.2) := highest_le (by omega) fun c hc => by
        have a := hl c (List.mem_cons_of_mem _ hc)
        have b := le_highest hc x y
        rw [Int.mul_sub, Int.mul_sub]; omega
      push_cast; omega
    · have : highest s.2 (-(x - δ.1)) (-(y - δ.2.1)) ≤ W.gap x y z + W.kind δ + s.1 * (z - δ.2.2) := highest_le (by omega) fun c hc => by
        have a := hl c (List.mem_cons_of_mem _ hc)
        have b := le_highest hc (-x) (-y)
        rw [Int.mul_neg, Int.mul_neg] at b
        rw [Int.mul_neg, Int.mul_neg, Int.mul_sub, Int.mul_sub]; omega
      push_cast; omega

end Weights

/-! ## The graph with these weights -/

variable (W : Weights) (d r : Nat)

/-- The weight of a step. -/
def Weights.weight (e : Point × Point) : Nat :=
  if e.1.1 = 0 ∨ e.2.1 = d then W.side else W.kind (e.2.1 - e.1.1, e.2.2.1 - e.1.2.1, e.2.2.2 - e.1.2.2)

/-- The weight of a step of the kind `δ` from level `l`. -/
def Weights.heft (l : Nat) (δ : Point) : Nat := if l = 0 ∨ l + δ.1 = d then W.side else W.kind δ

/-- **The graph of the memory with the weights of the decoder.** -/
def heavy : Net := { net d r with w := fun i => W.weight d ((steps d r).getD i default) }

variable {W d r}

theorem weight_shift (P δ : Point) : W.weight d (P, shift P δ) = W.heft d P.1 δ := by
  simp only [Weights.weight, Weights.heft, shift, Nat.add_sub_cancel_left]

theorem heft_le (l : Nat) (δ : Point) : W.heft d l δ ≤ W.top := by
  unfold Weights.heft; split
  · exact Weights.side_le_top
  · exact Weights.kind_le_top _

theorem weight_le (e : Point × Point) : W.weight d e ≤ W.top := by
  unfold Weights.weight; split
  · exact Weights.side_le_top
  · exact Weights.kind_le_top _

theorem heavy_w {e : Point × Point} (h : e ∈ steps d r) : (heavy W d r).w (index d r e) = W.weight d e :=
  congrArg (W.weight d) (steps_index h)

theorem heavy_ok (good : W.Good) (odd : d % 2 = 1) (hd : 2 ≤ d) : (heavy W d r).Ok where
  u_le := (net_ok odd hd).u_le
  v_le := (net_ok odd hd).v_le
  loopless := (net_ok odd hd).loopless
  pos i hi := by
    obtain ⟨e, he, rfl⟩ := edge_step (d := d) (r := r) hi
    obtain ⟨δ, hδ, h, _⟩ := (mem_steps odd).1 he
    rw [heavy_w he, show e = (e.1, shift e.1 δ) from Prod.ext rfl h, weight_shift, Weights.heft]
    split
    · exact good.1
    · exact (good.2 δ hδ).1

/-- What the way from the near side to level `l` weighs at least. -/
def Weights.near (W : Weights) (l : Nat) : Nat := W.side + W.level * (l - 1)
/-- What the way from level `l` to the far side weighs at least. -/
def Weights.far (W : Weights) (d l : Nat) : Nat := W.side + W.level * (d - 1 - l)

/-- A step between two checks, forward or back. -/
private theorem inner_step (odd : d % 2 = 1) (hd : 2 ≤ d) {i a c : Nat} (ha : a < (net d r).n) (hc : c < (net d r).n) (joins : (net d r).joins i a c = true) :
    ∃ δ ∈ kinds, (heavy W d r).w i = W.kind δ ∧ (place d r c = shift (place d r a) δ ∨ place d r a = shift (place d r c) δ) := by
  obtain ⟨e, he, rfl, h⟩ := joins_step joins
  obtain ⟨pos, _, _, k₁, less, _, _, k₂⟩ := ends_cases (r := r) odd hd he
  obtain ⟨δ, hδ, e₂, _⟩ := (mem_steps odd).1 he
  have w : ∀ {a c : Nat}, number d r e.1 = a → number d r e.2 = c → a < (net d r).n → c < (net d r).n → (heavy W d r).w (index d r e) = W.kind δ :=
    fun h₁ h₂ ha hc => by
      have p := pos.1 (h₁ ▸ ha)
      have l := less.1 (h₂ ▸ hc)
      rw [heavy_w he, show e = (e.1, shift e.1 δ) from Prod.ext rfl e₂, weight_shift, Weights.heft, if_neg]
      have : e.2.1 = e.1.1 + δ.1 := congrArg Prod.fst e₂
      omega
  rcases h with ⟨h₁, h₂⟩ | ⟨h₁, h₂⟩
  · exact ⟨δ, hδ, w h₁ h₂ ha hc, .inl (by subst h₁ h₂; rw [k₁ ha, k₂ hc]; exact e₂)⟩
  · exact ⟨δ, hδ, w h₂ h₁ hc ha, .inr (by subst h₁ h₂; rw [k₁ hc, k₂ ha]; exact e₂)⟩

private def plain (odd : d % 2 = 1) (hd : 3 ≤ d) := (spaced d r odd hd (μ := 1) (ν := 1) (by grind) (by grind) (by grind)).ways

private theorem side_gap (odd : d % 2 = 1) (hd : 3 ≤ d) (P : Point) {i a : Nat} (joins : (net d r).joins i a (net d r).far = true) :
    W.far d P.1 ≤ W.gap (((place d r a).1 : Int) - P.1) (((place d r a).2.1 : Int) - P.2.1) (((place d r a).2.2 : Int) - P.2.2) +
      (heavy W d r).w i := by
  obtain ⟨e, he, rfl, h⟩ := joins_step joins
  obtain ⟨pos, side, _, k₁, _, _, last, _⟩ := ends_cases (r := r) odd (by omega) he
  rcases h with ⟨rfl, h⟩ | ⟨_, h⟩
  · have far := last.1 h
    have low := (step_ends odd he).2.2.1
    rw [heavy_w he, Weights.weight, if_pos (.inr far), k₁ (pos.2 (by omega))]
    have := Weights.level_gap (W := W) ((e.1.1 : Int) - P.1) ((e.1.2.1 : Int) - P.2.1) ((e.1.2.2 : Int) - P.2.2)
    have m := Nat.mul_le_mul_left W.level (show d - 1 - P.1 ≤ ((e.1.1 : Int) - P.1).natAbs by omega)
    simp only [Weights.far]; omega
  · exact absurd h side

private theorem first_near (odd : d % 2 = 1) (hd : 3 ≤ d) {i c : Nat} (joins : (net d r).joins i (net d r).near c = true) :
    W.near (place d r c).1 ≤ (heavy W d r).w i := by
  obtain ⟨e, he, rfl, h⟩ := joins_step joins
  obtain ⟨_, _, zero, _, less, side, _, k₂⟩ := ends_cases (r := r) odd (by omega) he
  rcases h with ⟨h, rfl⟩ | ⟨h, _⟩
  · have z := zero.1 h
    have low := (step_ends odd he).1
    have one : e.2.1 = 1 := by omega
    rw [heavy_w he, Weights.weight, if_pos (.inl z), k₂ (less.2 (by omega)), one]
    exact Nat.le_refl _
  · exact absurd h side

private theorem next_near (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {i a c : Nat} (ha : a < (net d r).n) (hc : c < (net d r).n)
    (joins : (net d r).joins i a c = true) : W.near (place d r c).1 ≤ W.near (place d r a).1 + (heavy W d r).w i := by
  obtain ⟨δ, hδ, w, e⟩ := inner_step (W := W) odd (by omega) ha hc joins
  have level := (good.2 δ hδ).2.1
  have : (place d r c).1 - 1 ≤ (place d r a).1 - 1 + δ.1 := by
    have pos := ((mem_places odd).1 (place_mem ha)).2.1
    rcases e with e | e <;> have e := congrArg Prod.fst e <;> simp only [shift] at e <;> omega
  have := Nat.mul_le_mul_left W.level this
  rw [Nat.mul_add] at this
  rw [w]; simp only [Weights.near]; omega

private theorem next_gap (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) (P : Point) {i a c : Nat} (ha : a < (net d r).n) (hc : c < (net d r).n)
    (joins : (net d r).joins i a c = true) :
    W.gap (((place d r c).1 : Int) - P.1) (((place d r c).2.1 : Int) - P.2.1) (((place d r c).2.2 : Int) - P.2.2) ≤
      W.gap (((place d r a).1 : Int) - P.1) (((place d r a).2.1 : Int) - P.2.1) (((place d r a).2.2 : Int) - P.2.2) + (heavy W d r).w i := by
  obtain ⟨δ, hδ, w, e⟩ := inner_step (W := W) odd (by omega) ha hc joins
  rw [w]
  have := Weights.gap_step good hδ (((place d r a).1 : Int) - P.1) (((place d r a).2.1 : Int) - P.2.1) (((place d r a).2.2 : Int) - P.2.2)
  rcases e with e | e
  · refine Nat.le_trans (Nat.le_of_eq ?_) this.1
    rw [e]; simp only [shift]; congr 1 <;> omega
  · refine Nat.le_trans (Nat.le_of_eq ?_) this.2
    rw [e]; simp only [shift]; congr 1 <;> omega

variable (W d r) in
/-- **The ways through this graph**, with the weight of a gap as `Weights.gap` says. -/
def sides (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) : Ways (heavy W d r) Point where
  spot := place d r
  board := box d (d + 1) (d + r + 1)
  row := (List.range d).flatMap fun l => grid d r (l + 1) 1
  steps := around d r
  first := first d r
  gap P Q := W.gap ((Q.1 : Int) - P.1) ((Q.2.1 : Int) - P.2.1) ((Q.2.2 : Int) - P.2.2)
  near P := W.near P.1
  far P := W.far d P.1
  on_board := (plain odd hd).on_board
  on_row := (plain odd hd).on_row
  first_all := (plain odd hd).first_all
  last_all := (plain odd hd).last_all
  all := (plain odd hd).all
  gap_self P := by simp only [Int.sub_self]; exact Weights.gap_zero
  gap_step P _ _ ha _ hc joins := next_gap good odd hd P ha hc joins
  gap_far P _ _ _ joins := side_gap odd hd P joins
  near_first _ _ joins := first_near odd hd joins
  near_step _ _ ha _ hc joins := next_near good odd hd ha hc joins

/-! ## The errors at a check -/

/-- A check without its layer: the level `l` and the number `a`. -/
abbrev Check := Nat × Nat

variable (W d)

/-- The patch has this column on this level. -/
def Column (d l a : Nat) : Prop := l ≤ d ∧ l ≤ 2 * a ∧ 2 * a ≤ l + d

instance (d l a : Nat) : Decidable (Column d l a) := by unfold Column; infer_instance

/-- The checks of one layer. -/
def checks : List Check :=
  ((List.range d).flatMap fun l => (List.range (d + 1)).map fun a => (l, a)).filter fun Q => decide (1 ≤ Q.1 ∧ Column d Q.1 Q.2)

/-- The price of a step that begins at the check `Q`, in units of `p / 15`. -/
def fee (Q : Check) (δ : Point) : Nat := fifteenths d ((Q.1, Q.2, 0), shift (Q.1, Q.2, 0) δ)

/-- **The errors at a check**: for each one its price, what it weighs less than the heaviest step, and the check where it ends, or `none` for
the far side. -/
def errors (Q : Check) : List (Nat × Nat × Option Check) := kinds.flatMap fun δ =>
  (if Column d (Q.1 + δ.1) (Q.2 + δ.2.1) then
    [(fee d Q δ, W.top - W.heft d Q.1 δ, if Q.1 + δ.1 = d then none else some (Q.1 + δ.1, Q.2 + δ.2.1))] else []) ++
  if δ.1 < Q.1 ∧ δ.2.1 ≤ Q.2 ∧ Column d (Q.1 - δ.1) (Q.2 - δ.2.1) then
    [(fee d (Q.1 - δ.1, Q.2 - δ.2.1) δ, W.top - W.heft d (Q.1 - δ.1) δ, some (Q.1 - δ.1, Q.2 - δ.2.1))] else []

/-- The errors at the near side: for each one its price, what it weighs less than the heaviest step, and the check where it ends. -/
def nearErrors : List (Nat × Nat × Check) := (List.range (d / 2 + 1)).flatMap fun j => kinds.flatMap fun δ =>
  if δ.1 = 1 ∧ δ.2.1 ≤ j + 1 ∧ Column d 0 (j + 1 - δ.2.1) then [(fee d (0, j + 1 - δ.2.1) δ, W.top - W.side, (1, j + 1))] else []

variable {W d}

/-- A place without its layer. -/
def flat (P : Point) : Check := (P.1, P.2.1)

theorem fee_shift (P δ : Point) : fifteenths d (P, shift P δ) = fee d (flat P) δ := by
  simp only [fee, fifteenths, shift, flat]; grind

/-- The price of an edge in units of `p / 15`. -/
def units (d r i : Nat) : Rat := 15 * price d r i

theorem units_index {e : Point × Point} (h : e ∈ steps d r) : units d r (index d r e) = (fifteenths d e : Nat) := by
  rw [units, price_index h]; grind

theorem units_nonneg (i : Nat) : 0 ≤ units d r i := Rat.mul_nonneg (by decide) (fifteenth_nonneg _)

/-- What an edge weighs less than the heaviest one. -/
def spare (W : Weights) (d r i : Nat) : Nat := W.top - (heavy W d r).w i

theorem spare_index {P δ : Point} (h : (P, shift P δ) ∈ steps d r) : spare W d r (index d r (P, shift P δ)) = W.top - W.heft d P.1 δ := by
  rw [spare, heavy_w h, weight_shift]

theorem mem_checks {Q : Check} : Q ∈ checks d ↔ 1 ≤ Q.1 ∧ Q.1 < d ∧ Column d Q.1 Q.2 := by
  obtain ⟨l, a⟩ := Q
  rw [checks, List.mem_filter, decide_eq_true_eq]
  simp only [List.mem_flatMap, List.mem_map, List.mem_range, Prod.mk.injEq, Column]
  constructor
  · rintro ⟨⟨l', hl, a', ha, rfl, rfl⟩, h⟩; omega
  · intro h; exact ⟨⟨l, by omega, a, by omega, rfl, rfl⟩, by omega⟩

private theorem option_sum {α β : Type} {A B : Prop} [Decidable A] [Decidable B] {x : α} {y : β} {f : α → Rat} {g : β → Rat} (h : A → B ∧ f x = g y)
    (h₀ : 0 ≤ g y) : rsum (if A then [x] else []) f ≤ rsum (if B then [y] else []) g := by
  by_cases a : A
  · rw [if_pos a, if_pos (h a).1, rsum_cons, rsum_cons, (h a).2]; exact Rat.le_refl
  · rw [if_neg a, rsum_nil]; split
    · rw [rsum_cons, rsum_nil, Rat.add_zero]; exact h₀
    · exact Rat.le_refl

/-- The errors at a place are those at its check. -/
theorem around_errors (odd : d % 2 = 1) (P : Point) {F : Nat → Option Check → Rat} (F₀ : ∀ g o, 0 ≤ F g o) :
    rsum (around d r P) (fun s => units d r s.1 * F (spare W d r s.1) (s.2.map flat)) ≤
      if flat P ∈ checks d then rsum (errors W d (flat P)) fun e => (e.1 : Rat) * F e.2.1 e.2.2 else 0 := by
  have pos : ∀ (c g : Nat) o, 0 ≤ (c : Rat) * F g o := fun c g o => Rat.mul_nonneg Rat.natCast_nonneg (F₀ g o)
  split
  · next hP =>
    rw [around, errors, rsum_flatMap, rsum_flatMap]
    refine rsum_le fun δ hδ => ?_
    rw [rsum_append, rsum_append]
    refine add_le (option_sum (fun h => ?_) (pos _ _ _)) (option_sum (fun h => ?_) (pos _ _ _))
    · obtain ⟨δ', hδ', e, h₁, h₂, h₃, _⟩ := (mem_steps odd).1 h.1
      refine ⟨by simp only [Here, shift, Column, flat] at h₂ ⊢; omega, ?_⟩
      simp only [units_index h.1, fee_shift, spare_index h.1]
      have : Option.map flat (if (shift P δ).1 = d then none else some (shift P δ)) =
          if (flat P).1 + δ.1 = d then none else some ((flat P).1 + δ.1, (flat P).2 + δ.2.1) := by
        by_cases far : P.1 + δ.1 = d
        · rw [if_pos (show (shift P δ).1 = d from far), if_pos (show (flat P).1 + δ.1 = d from far)]; rfl
        · rw [if_neg (show ¬ (shift P δ).1 = d from far), if_neg (show ¬ (flat P).1 + δ.1 = d from far)]; rfl
      rw [this]; rfl
    · have back := shift_before odd hδ h.1 (.inl h.2.1)
      obtain ⟨δ', hδ', e, h₁, h₂, h₃, _⟩ := (mem_steps odd).1 h.1
      refine ⟨?_, ?_⟩
      · obtain ⟨P₁, P₂, P₃⟩ := P
        simp only [Here, shift, before, Column, flat, Prod.mk.injEq] at *; omega
      · have fees := fee_shift (d := d) (before P δ) δ
        have spares := spare_index (W := W) (d := d) (r := r) (P := before P δ) (δ := δ) (by rw [back]; exact h.1)
        rw [back] at fees spares
        simp only [units_index h.1, fees, spares]; rfl
  · next hP =>
    refine le_of_same (all_zero fun s hs => absurd ?_ hP)
    obtain ⟨δ, _, hs⟩ := List.mem_flatMap.1 hs
    rcases List.mem_append.1 hs with hs | hs <;> split at hs
    · next h =>
      obtain ⟨δ', _, _, h₁, h₂, h₃, _⟩ := (mem_steps odd).1 h.1
      exact mem_checks.2 (by simp only [Here, Column, flat] at *; omega)
    · cases hs
    · next h =>
      obtain ⟨δ', _, _, h₁, h₂, h₃, _⟩ := (mem_steps odd).1 h.1
      refine mem_checks.2 ?_
      have := h.2; simp only [Here, Column, flat, before] at *; omega
    · cases hs

/-- The sum over a list of all levels and columns, if only the checks count. -/
private theorem board_sum (F : Check → Rat) :
    rsum ((List.range d).flatMap fun l => (List.range (d + 1)).map fun a => ((l, a) : Check)) (fun Q => if Q ∈ checks d then F Q else 0) ≤
      rsum (checks d) F := by
  have : ∀ l : List Check, (∀ Q ∈ l, Q ∈ checks d ↔ 1 ≤ Q.1 ∧ Column d Q.1 Q.2) → rsum l (fun Q => if Q ∈ checks d then F Q else 0) =
      rsum (l.filter fun Q => decide (1 ≤ Q.1 ∧ Column d Q.1 Q.2)) F := by
    intro l h
    induction l with
    | nil => rfl
    | cons Q l ih =>
      have := h Q List.mem_cons_self
      rw [rsum_cons, ih fun Q hQ => h Q (List.mem_cons_of_mem _ hQ), List.filter_cons]
      by_cases c : 1 ≤ Q.1 ∧ Column d Q.1 Q.2
      · simp only [this.2 c, c, and_self, decide_true, if_true, rsum_cons]
      · rw [if_neg fun x => c (this.1 x), if_neg (by simpa using c), Rat.zero_add]
  rw [this _ fun Q hQ => ?_]
  · exact Rat.le_refl
  · simp only [List.mem_flatMap, List.mem_map, List.mem_range] at hQ
    obtain ⟨l, hl, a, _, rfl⟩ := hQ
    exact mem_checks.trans ⟨fun h => ⟨h.1, h.2.2⟩, fun h => ⟨h.1, hl, h.2⟩⟩

/-! ## All ways on -/

section
variable (W d) (J : Nat) (f : Nat → Rat)

/-- **All ways on** from a check to the far side with `n` more errors, if the load is `g` up to here.  First come free steps to some check `Q`, up to
`J` layers away, then an error. -/
def ride : Nat → Nat → Option Check → Rat
  | 0, g, none => f g
  | 0, g, some P => f (g + W.far d P.1)
  | _ + 1, _, none => 0
  | n + 1, g, some P => rsum (checks d) fun Q => rsum (errors W d Q) fun e => e.1 * rsum (List.range (2 * J + 1)) fun j : Nat =>
      ride n (g + W.gap ((Q.1 : Int) - P.1) ((Q.2 : Int) - P.2) (j - J) + e.2.1) e.2.2

/-- **All ways from side to side** with `n + 1` errors, that start in one given layer. -/
def crossing (n : Nat) : Rat :=
  rsum (nearErrors W d) (fun e => e.1 * ride W d J f n e.2.1 (some e.2.2)) +
    rsum (checks d) fun Q => rsum (errors W d Q) fun e => e.1 * ride W d J f n (W.near Q.1 + e.2.1) e.2.2
end

section
variable {J : Nat} {f : Nat → Rat} (f₀ : ∀ g, 0 ≤ f g)
include f₀

theorem ride_nonneg (n : Nat) : ∀ g o, 0 ≤ ride W d J f n g o := by
  induction n with
  | zero => intro g o; cases o <;> exact f₀ _
  | succ n ih =>
    intro g o
    cases o with
    | none => exact Rat.le_refl
    | some P => exact rsum_nonneg fun Q _ => rsum_nonneg fun e _ => Rat.mul_nonneg Rat.natCast_nonneg (rsum_nonneg fun _ _ => ih _ _)

omit f₀ in
variable (W d r f) in
/-- What a list of `n` errors with its gaps counts, if the load is `g` before it. -/
def carries (n g : Nat) (w : List Nat × Nat) : Rat :=
  if w.1.length = n then wgt (units d r) w.1 * f (g + (w.2 + nsum w.1 (spare W d r))) else 0

theorem carries_nonneg (n g : Nat) (w : List Nat × Nat) : 0 ≤ carries W d r f n g w := by
  unfold carries; split
  · exact Rat.mul_nonneg (wgt_nonneg units_nonneg _) (f₀ _)
  · exact Rat.le_refl

omit f₀ in
theorem carries_cons (n g i h : Nat) (w : List Nat × Nat) :
    carries W d r f (n + 1) g (i :: w.1, h + w.2) = units d r i * carries W d r f n (g + h + spare W d r i) w := by
  simp only [carries, List.length_cons, Nat.add_right_cancel_iff, wgt, nsum_cons]
  split
  · rw [Rat.mul_assoc]; congr 3; omega
  · rw [Rat.mul_zero]

omit f₀ in
theorem carries_error (g i h : Nat) (w : List Nat × Nat) : carries W d r f 0 g (i :: w.1, h + w.2) = 0 := by simp [carries]

variable (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d)

omit f₀ in
/-- An error ends in one of the layers. -/
private theorem around_layer (odd : d % 2 = 1) {Q P : Point} {s : Nat × Option Point} (hs : s ∈ around d r Q) (h : s.2 = some P) : P.2.2 ≤ d + r := by
  obtain ⟨δ, _, hs⟩ := List.mem_flatMap.1 hs
  rcases List.mem_append.1 hs with hs | hs <;> split at hs
  · next c =>
    obtain ⟨_, _, _, _, h₂, _⟩ := (mem_steps odd).1 c.1
    cases List.mem_singleton.1 hs
    simp only at h
    split at h
    · cases h
    · cases h; simp only [Here] at h₂; omega
  · cases hs
  · next c =>
    obtain ⟨_, _, _, h₁, _⟩ := (mem_steps odd).1 c.1
    cases List.mem_singleton.1 hs
    cases h; simp only [Here] at h₁; omega
  · cases hs

/-- One error at `Q` after a gap that weighs `h`, and what follows. -/
private theorem error_ride {n g h N : Nat} {Q : Point}
    (ih : ∀ g (o : Option Point), (∀ P, o = some P → P.2.2 ≤ J) → rsum ((sides W d r good odd hd).legs N o) (carries W d r f n g) ≤ ride W d J f n g (o.map flat))
    (hJ : d + r ≤ J) :
    rsum ((around d r Q).flatMap fun s => ((sides W d r good odd hd).legs N s.2).map fun w => (s.1 :: w.1, h + w.2)) (carries W d r f (n + 1) g) ≤
      if flat Q ∈ checks d then rsum (errors W d (flat Q)) fun e => (e.1 : Rat) * ride W d J f n (g + h + e.2.1) e.2.2 else 0 := by
  rw [rsum_flatMap]
  refine Rat.le_trans (rsum_le fun s hs => ?_) (around_errors odd Q (F := fun i o => ride W d J f n (g + h + i) o) fun _ _ => ride_nonneg f₀ ..)
  rw [rsum_map, rsum_congr fun w _ => carries_cons n g s.1 h w, rsum_mul]
  exact Rat.mul_le_mul_of_nonneg_left (ih _ _ fun P hP => Nat.le_trans (around_layer odd hs hP) hJ) (units_nonneg _)

/-- **What may follow after an error is counted by `ride`.** -/
theorem legs_ride (hJ : d + r ≤ J) (n : Nat) : ∀ N g (o : Option Point), (∀ P, o = some P → P.2.2 ≤ J) →
    rsum ((sides W d r good odd hd).legs N o) (carries W d r f n g) ≤ ride W d J f n g (o.map flat) := by
  induction n with
  | zero =>
    intro N g o ho
    match N, o with
    | _, none => rw [Ways.legs_none, rsum_cons, rsum_nil, Rat.add_zero]; simp [carries, ride, wgt]
    | 0, some P => exact f₀ _
    | N + 1, some P =>
      rw [Ways.legs, rsum_cons, all_zero, Rat.add_zero]
      · simp [carries, ride, flat, wgt, sides]
      · intro w hw
        obtain ⟨Q, _, hw⟩ := List.mem_flatMap.1 hw
        obtain ⟨s, _, hw⟩ := List.mem_flatMap.1 hw
        obtain ⟨w', _, rfl⟩ := List.mem_map.1 hw
        exact carries_error ..
  | succ n ih =>
    intro N g o ho
    match N, o with
    | _, none => rw [Ways.legs_none, rsum_cons, rsum_nil, Rat.add_zero]; simp [carries, ride]
    | 0, some P => exact ride_nonneg f₀ ..
    | N + 1, some P =>
      rw [Ways.legs, rsum_cons, show carries W d r f (n + 1) g ([], (sides W d r good odd hd).far P) = 0 by simp [carries], Rat.zero_add, rsum_flatMap]
      let gap (l a : Nat) (z : Int) : Nat := W.gap ((l : Int) - P.1) ((a : Int) - P.2.1) z
      refine Rat.le_trans (rsum_le fun Q _ => error_ride f₀ good odd hd (Q := Q) (h := (sides W d r good odd hd).gap P Q) (ih N) hJ) ?_
      -- the sum over the layers of each check
      show rsum (box d (d + 1) (d + r + 1)) _ ≤ _
      rw [box, rsum_flatMap]
      have split : ∀ l a, rsum ((List.range (d + r + 1)).map fun b => ((l, a, b) : Point)) (fun Q => if flat Q ∈ checks d then
          rsum (errors W d (flat Q)) fun e => (e.1 : Rat) * ride W d J f n (g + (sides W d r good odd hd).gap P Q + e.2.1) e.2.2 else 0) ≤
          if ((l, a) : Check) ∈ checks d then rsum (errors W d (l, a)) fun e => (e.1 : Rat) * rsum (List.range (2 * J + 1)) fun j : Nat =>
            ride W d J f n (g + gap l a (j - J) + e.2.1) e.2.2 else 0 := fun l a => by
        rw [rsum_map]
        simp only [flat]
        by_cases hQ : ((l, a) : Check) ∈ checks d
        · simp only [hQ, if_true]
          rw [rsum_comm]
          refine rsum_le fun e _ => ?_
          rw [rsum_mul]
          exact Rat.mul_le_mul_of_nonneg_left (times_sum (A := d + r + 1) (J := J) (b₀ := P.2.2) (by omega) (ho P rfl)
            (h := fun z => ride W d J f n (g + gap l a z + e.2.1) e.2.2) fun _ => ride_nonneg f₀ ..) Rat.natCast_nonneg
        · simp only [hQ, if_false]
          rw [rsum_zero]; exact Rat.le_refl
      have all := board_sum (d := d) (fun Q => rsum (errors W d Q) fun e => (e.1 : Rat) * rsum (List.range (2 * J + 1)) fun j : Nat =>
        ride W d J f n (g + gap Q.1 Q.2 (j - J) + e.2.1) e.2.2)
      rw [rsum_flatMap] at all
      rw [Option.map_some, ride]
      refine Rat.le_trans (rsum_le fun l _ => ?_) all
      rw [rsum_flatMap, rsum_map]
      exact rsum_le fun a _ => split l a

omit f₀ in
/-- The errors at the near side, in all layers. -/
theorem first_errors (odd : d % 2 = 1) {F : Nat → Check → Rat} (F₀ : ∀ g Q, 0 ≤ F g Q) :
    rsum (first d r) (fun s => units d r s.1 * F (spare W d r s.1) (flat s.2)) ≤ (r + 1) * rsum (nearErrors W d) fun e => (e.1 : Rat) * F e.2.1 e.2.2 := by
  have pos : ∀ (c g : Nat) Q, 0 ≤ (c : Rat) * F g Q := fun c g Q => Rat.mul_nonneg Rat.natCast_nonneg (F₀ g Q)
  rw [first, grid, List.flatMap_assoc, rsum_flatMap]
  refine Rat.le_trans (rsum_le_length (B := rsum (nearErrors W d) fun e => (e.1 : Rat) * F e.2.1 e.2.2) fun t _ => ?_) ?_
  · rw [show List.range 1 = [0] from rfl, List.flatMap_cons, List.flatMap_nil, List.append_nil, nearErrors, rsum_flatMap, rsum_flatMap, rsum_map]
    refine rsum_le fun j hj => ?_
    rw [rsum_flatMap, rsum_flatMap]
    refine rsum_le fun δ hδ => option_sum (fun h => ?_) (pos _ _ _)
    have back := shift_before odd hδ h.1 (.inr (by simp [spot]))
    obtain ⟨δ', _, _, h₁, h₂, _, _⟩ := (mem_steps odd).1 h.1
    refine ⟨?_, ?_⟩
    · have := List.mem_range.1 hj
      have := h.2
      simp only [Here, shift, before, spot, Column, Prod.mk.injEq] at *; omega
    · have fees := fee_shift (d := d) (before (spot t (1 + 0) j) δ) δ
      have spares := spare_index (W := W) (d := d) (r := r) (P := before (spot t (1 + 0) j) δ) (δ := δ) (by rw [back]; exact h.1)
      rw [Weights.heft, if_pos (.inl h.2)] at spares
      rw [back] at fees spares
      simp only [units_index h.1, fees, spares, flat, h.2]; rfl
  · rw [List.length_range, Rat.natCast_add]; exact Rat.le_refl

omit f₀ in
/-- All checks on one level, in all layers. -/
theorem row_checks (odd : d % 2 = 1) {l : Nat} (hl : l ≤ d) {F : Check → Rat} (F₀ : ∀ Q, 0 ≤ F Q) :
    rsum (grid d r l 1) (fun Q => if flat Q ∈ checks d then F (flat Q) else 0) ≤
      (r + 1) * rsum (List.range (d + 1)) fun a => if ((l, a) : Check) ∈ checks d then F (l, a) else 0 := by
  rw [grid, rsum_flatMap]
  refine Rat.le_trans (rsum_le_length (B := rsum (List.range (d + 1)) fun a => if ((l, a) : Check) ∈ checks d then F (l, a) else 0) fun t _ => ?_) ?_
  · rw [show List.range 1 = [0] from rfl, List.flatMap_cons, List.flatMap_nil, List.append_nil, rsum_map]
    have := rsum_le_range (l := (List.range (d / 2 + 1)).map fun j => j + (l + 1) / 2) (n := d + 1)
      (f := fun a => if ((l, a) : Check) ∈ checks d then F (l, a) else 0) (nodup_map List.nodup_range fun j _ j' _ h => by omega)
      (fun a ha => by obtain ⟨j, hj, rfl⟩ := List.mem_map.1 ha; have := List.mem_range.1 hj; omega)
      fun a _ => by
        show 0 ≤ if (l, a) ∈ checks d then F (l, a) else 0
        split
        · exact F₀ _
        · exact Rat.le_refl
    rw [rsum_map] at this
    exact this
  · rw [List.length_range, Rat.natCast_add]; exact Rat.le_refl

/-- **All lists of errors from side to side are counted by `crossing`**, once for each of the `r + 1` layers. -/
theorem starts_ride (hJ : d + r ≤ J) (n N : Nat) :
    rsum ((sides W d r good odd hd).starts N) (carries W d r f (n + 1) 0) ≤ (r + 1) * crossing W d J f n := by
  have legs := legs_ride f₀ good odd hd hJ n
  rw [Ways.starts, rsum_append, crossing, Rat.mul_add]
  refine add_le ?_ ?_
  · rw [rsum_flatMap]
    refine Rat.le_trans (rsum_le fun s hs => ?_) (first_errors odd (F := fun i Q => ride W d J f n i (some Q)) fun _ _ => ride_nonneg f₀ ..)
    rw [rsum_map, rsum_congr (g := fun w => units d r s.1 * carries W d r f n (spare W d r s.1) w) fun w _ => ?_, rsum_mul]
    · refine Rat.mul_le_mul_of_nonneg_left (legs N _ (some s.2) fun P hP => ?_) (units_nonneg _)
      cases hP
      obtain ⟨Q, hQ, hs⟩ := List.mem_flatMap.1 hs
      obtain ⟨δ, _, hs⟩ := List.mem_flatMap.1 hs
      have := ((mem_grid odd (by omega)).1 hQ).1
      split at hs
      · cases List.mem_singleton.1 hs; simp only [Here] at this ⊢; omega
      · cases hs
    · have := carries_cons (W := W) (d := d) (r := r) (f := f) n 0 s.1 0 w
      simpa only [Nat.zero_add] using this
  · let F (Q : Check) : Rat := rsum (errors W d Q) fun e => (e.1 : Rat) * ride W d J f n (W.near Q.1 + e.2.1) e.2.2
    have F₀ : ∀ Q, 0 ≤ F Q := fun Q => rsum_nonneg fun e _ => Rat.mul_nonneg Rat.natCast_nonneg (ride_nonneg f₀ ..)
    let g (l : Nat) : Rat := rsum (List.range (d + 1)) fun a => if ((l, a) : Check) ∈ checks d then F (l, a) else 0
    have all := board_sum (d := d) F
    rw [rsum_flatMap] at all
    have move : rsum (List.range d) (fun l => g (l + 1)) = rsum (List.range d) g := by
      have zero : ∀ l, l = 0 ∨ l = d → g l = 0 := fun l hl => all_zero fun a _ => if_neg fun h => by
        have := mem_checks.1 h; simp only at this; omega
      have a : rsum (List.range (d + 1)) g = rsum (List.range d) g := by
        rw [List.range_succ, rsum_append, rsum_cons, rsum_nil, zero d (.inr rfl)]; grind
      have b : rsum (List.range (d + 1)) g = rsum (List.range d) fun l => g (l + 1) := by
        rw [List.range_succ_eq_map, rsum_cons, rsum_map, zero 0 (.inl rfl)]; grind
      rw [← a, b]
    show rsum (((List.range d).flatMap fun l => grid d r (l + 1) 1).flatMap _) _ ≤ (r + 1) * rsum (checks d) F
    rw [rsum_flatMap, rsum_flatMap]
    have r₀ : (0 : Rat) ≤ r + 1 := by have := Rat.natCast_nonneg (a := r); grind
    refine Rat.le_trans (rsum_le (g := fun l => (r + 1) * g (l + 1)) fun l hl => ?_) ?_
    · have hl := List.mem_range.1 hl
      refine Rat.le_trans (rsum_le fun Q hQ => ?_) (row_checks odd hl F₀)
      have := error_ride f₀ good odd hd (n := n) (g := 0) (h := W.near Q.1) (N := N) (Q := Q) (legs N) hJ
      simp only [Nat.zero_add] at this
      exact this
    · rw [rsum_mul, move]
      refine Rat.mul_le_mul_of_nonneg_left (Rat.le_trans (le_of_same (rsum_congr fun l _ => ?_)) all) r₀
      rw [rsum_map]
end

/-! ## Only a few layers count -/

/-- Loads above `m` do not count, so a way that has a larger load already does not. -/
theorem ride_far {J m : Nat} {f : Nat → Rat} (h : ∀ g, m < g → f g = 0) (n : Nat) : ∀ g o, m < g → ride W d J f n g o = 0 := by
  induction n with
  | zero => intro g o hg; cases o <;> exact h _ (by omega)
  | succ n ih =>
    intro g o hg
    cases o with
    | none => rfl
    | some P => exact all_zero fun Q _ => all_zero fun e _ => by rw [all_zero fun j _ => ih _ _ (by omega), Rat.mul_zero]

/-- A sum over the layers up to `J`, if only those up to `T` count. -/
theorem layers_cut {J T : Nat} {h : Int → Rat} (h₀ : ∀ z, 0 ≤ h z) (out : ∀ z : Int, T < z.natAbs → h z = 0) :
    rsum (List.range (2 * J + 1)) (fun j : Nat => h (j - J)) ≤ rsum (List.range (2 * T + 1)) fun j : Nat => h (j - T) := by
  have cut : rsum (List.range (2 * J + 1)) (fun j : Nat => h (j - J)) =
      rsum ((List.range (2 * J + 1)).filter fun j : Nat => decide (((j : Int) - J).natAbs ≤ T)) fun j : Nat => h (j - J) := by
    induction List.range (2 * J + 1) with
    | nil => rfl
    | cons j l ih =>
      rw [List.filter_cons, rsum_cons, ih]
      split
      · rw [rsum_cons]
      · next c => rw [out _ (by simpa using c), Rat.zero_add]
  have := rsum_le_range (l := ((List.range (2 * J + 1)).filter fun j : Nat => decide (((j : Int) - J).natAbs ≤ T)).map fun j => j + T - J)
    (n := 2 * T + 1) (f := fun j : Nat => h (j - T))
    (nodup_map (List.nodup_range.filter _) fun j hj j' hj' e => by
      have := of_decide_eq_true (List.mem_filter.1 hj).2; have := of_decide_eq_true (List.mem_filter.1 hj').2; omega)
    (fun a ha => by
      obtain ⟨j, hj, rfl⟩ := List.mem_map.1 ha
      have := of_decide_eq_true (List.mem_filter.1 hj).2; omega) fun _ _ => h₀ _
  rw [rsum_map] at this
  rw [cut]
  refine Rat.le_trans (le_of_same (rsum_congr fun j hj => congrArg h ?_)) this
  have := of_decide_eq_true (List.mem_filter.1 hj).2; omega

/-- **Loads up to `m` need only `T` layers**, if a gap of more layers weighs more than `m`. -/
theorem ride_cut {J T m : Nat} {f : Nat → Rat} (f₀ : ∀ g, 0 ≤ f g) (h : ∀ g, m < g → f g = 0) (wide : m < W.time * (T + 1)) (n : Nat) :
    ∀ g o, ride W d J f n g o ≤ ride W d T f n g o := by
  induction n with
  | zero => intro g o; cases o <;> exact Rat.le_refl
  | succ n ih =>
    intro g o
    cases o with
    | none => exact Rat.le_refl
    | some P =>
      refine rsum_le fun Q _ => rsum_le fun e _ => Rat.mul_le_mul_of_nonneg_left ?_ Rat.natCast_nonneg
      refine Rat.le_trans (rsum_le fun j _ => ih _ _) (layers_cut (h := fun z => ride W d T f n
        (g + W.gap ((Q.1 : Int) - P.1) ((Q.2 : Int) - P.2) z + e.2.1) e.2.2) (fun _ => ride_nonneg f₀ ..) fun z hz => ride_far h _ _ _ ?_)
      have := Weights.time_gap (W := W) ((Q.1 : Int) - P.1) ((Q.2 : Int) - P.2) z
      have := Nat.mul_le_mul_left W.time (show T + 1 ≤ z.natAbs by omega)
      omega

theorem crossing_cut {J T m : Nat} {f : Nat → Rat} (f₀ : ∀ g, 0 ≤ f g) (h : ∀ g, m < g → f g = 0) (wide : m < W.time * (T + 1)) (n : Nat) :
    crossing W d J f n ≤ crossing W d T f n :=
  add_le (rsum_le fun _ _ => Rat.mul_le_mul_of_nonneg_left (ride_cut f₀ h wide n _ _) Rat.natCast_nonneg)
    (rsum_le fun _ _ => rsum_le fun _ _ => Rat.mul_le_mul_of_nonneg_left (ride_cut f₀ h wide n _ _) Rat.natCast_nonneg)

theorem ride_mono {J : Nat} {f f' : Nat → Rat} (h : ∀ g, f g ≤ f' g) (n : Nat) : ∀ g o, ride W d J f n g o ≤ ride W d J f' n g o := by
  induction n with
  | zero => intro g o; cases o <;> exact h _
  | succ n ih =>
    intro g o
    cases o with
    | none => exact Rat.le_refl
    | some P => exact rsum_le fun Q _ => rsum_le fun e _ => Rat.mul_le_mul_of_nonneg_left (rsum_le fun _ _ => ih _ _) Rat.natCast_nonneg

theorem crossing_mono {J : Nat} {f f' : Nat → Rat} (h : ∀ g, f g ≤ f' g) (n : Nat) : crossing W d J f n ≤ crossing W d J f' n :=
  add_le (rsum_le fun _ _ => Rat.mul_le_mul_of_nonneg_left (ride_mono h n _ _) Rat.natCast_nonneg)
    (rsum_le fun _ _ => rsum_le fun _ _ => Rat.mul_le_mul_of_nonneg_left (ride_mono h n _ _) Rat.natCast_nonneg)

/-! ## The end on the graph -/

/-- One for a load of at most `m`, else zero. -/
def upto (m g : Nat) : Rat := if g ≤ m then 1 else 0

theorem upto_nonneg (m g : Nat) : 0 ≤ upto m g := by
  unfold upto; split
  · decide
  · exact Rat.le_refl

/-- The free steps weigh at most as much as the errors if the load is at most as much as if all errors were heaviest. -/
private theorem load_le {F : List Nat} {g : Nat} (h : g ≤ (heavy W d r).len F) : g + nsum F (spare W d r) ≤ F.length * W.top := by
  refine Nat.le_trans (Nat.add_le_add_right h _) (Nat.le_of_eq ?_)
  clear h
  induction F with
  | nil => simp [Net.len]
  | cons i F ih =>
    have : (heavy W d r).w i ≤ W.top := weight_le _
    rw [Net.len, nsum_cons, List.length_cons, Nat.add_mul, Nat.one_mul, ← ih, spare]; omega

theorem crossing_nonneg {J : Nat} {f : Nat → Rat} (f₀ : ∀ g, 0 ≤ f g) (n : Nat) : 0 ≤ crossing W d J f n :=
  Rat.add_nonneg (rsum_nonneg fun _ _ => Rat.mul_nonneg Rat.natCast_nonneg (ride_nonneg f₀ ..))
    (rsum_nonneg fun _ _ => rsum_nonneg fun _ _ => Rat.mul_nonneg Rat.natCast_nonneg (ride_nonneg f₀ ..))

/-- **The upper end as a sum over lists of errors**: if any set of steps is hit with probability at most the product of their prices times `p`, a lightest
set with the same ends differs from the errors at the near side with probability at most the sum over the listed ways from side to side, in which the free
steps weigh at most as much as the errors. -/
theorem net_lists (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {p : Rat} (p₀ : 0 ≤ p)
    {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) :
    ∃ K, Pr ((heavy W d r).Bad 0) ≤ rsum (List.range K) fun n => (p / 15) ^ (n + 1) *
      rsum ((sides W d r good odd hd).starts (heavy W d r).m) (carries W d r (upto ((n + 1) * W.top)) (n + 1) 0) := by
  let S := sides W d r good odd hd
  let l := S.starts (heavy W d r).m
  let fine (w : List Nat × Nat) : Bool := decide (w.1 ≠ [] ∧ w.2 ≤ (heavy W d r).len w.1)
  obtain ⟨K, hK⟩ : ∃ K, ∀ w ∈ l, w.1.length ≤ K := by
    induction l with
    | nil => exact ⟨0, nofun⟩
    | cons w l ih =>
      obtain ⟨K, h⟩ := ih
      exact ⟨K + w.1.length, fun w' hw => by
        rcases List.mem_cons.1 hw with rfl | hw
        · omega
        · have := h w' hw; omega⟩
  have q₀ : 0 ≤ p / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg p₀ (by decide +kernel)
  have scaled : ∀ F, wgt (fun i => p * price d r i) F = (p / 15) ^ F.length * wgt (units d r) F := fun F => by
    rw [← wgt_scaled]; congr 1; funext i; rw [units, Rat.div_def]; grind
  let term (w : List Nat × Nat) (n : Nat) : Rat := (p / 15) ^ (n + 1) * carries W d r (upto ((n + 1) * W.top)) (n + 1) 0 w
  have term₀ : ∀ w n, 0 ≤ term w n := fun w n => Rat.mul_nonneg (Rat.pow_nonneg q₀) (carries_nonneg (upto_nonneg _) ..)
  refine ⟨K, Rat.le_trans (cover ((l.filter fine).map (·.1)) fun e he => ?_) ?_⟩
  · obtain ⟨w, hw, some_error, h, nodup, all, _⟩ := S.bad_listed (heavy_ok good odd (by omega)) he
    exact ⟨w.1, List.mem_map.2 ⟨w, List.mem_filter.2 ⟨hw, decide_eq_true ⟨some_error, h⟩⟩, rfl⟩, nodup, all⟩
  · rw [rsum_map]
    refine Rat.le_trans (b := rsum l fun w => rsum (List.range K) (term w)) ?_ ?_
    · clear_value l
      induction l with
      | nil => exact Rat.le_refl
      | cons w l ih =>
        have := ih fun w' hw => hK w' (List.mem_cons_of_mem _ hw)
        have pos : 0 ≤ rsum (List.range K) (term w) := rsum_nonneg fun n _ => term₀ w n
        rw [List.filter_cons, rsum_cons]
        split
        · next c =>
          obtain ⟨some_error, h⟩ := of_decide_eq_true c
          have len : w.1.length = w.1.length - 1 + 1 := by
            have := List.length_pos_iff.2 some_error; omega
          have mem : w.1.length - 1 ∈ List.range K := List.mem_range.2 (by have := hK w List.mem_cons_self; omega)
          obtain ⟨a, b, e⟩ := List.append_of_mem mem
          have rest : ∀ l : List Nat, 0 ≤ rsum l (term w) := fun l => rsum_nonneg fun n _ => term₀ w n
          have one : wgt (fun i => p * price d r i) w.1 = term w (w.1.length - 1) := by
            simp only [term, carries]
            rw [if_pos len, upto, if_pos (by rw [← len, Nat.zero_add]; exact load_le h), Rat.mul_one, scaled, ← len]
          have := rest a; have := rest b
          rw [rsum_cons, e, rsum_append, rsum_cons, one]
          grind
        · grind
    · rw [rsum_comm]
      exact le_of_same (rsum_congr fun n _ => rsum_mul ..)

/-- **The upper end as a count, for every odd distance and every number of rounds**: if any set of steps is hit with probability at most the product of
their prices times `p`, a lightest set with the same ends differs from the errors at the near side with probability at most

    (r + 1) · Σ (p/15)^n · (the ways with `n` errors, in which the free steps weigh at most as much as the errors). -/
theorem net_ways (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {p : Rat} (p₀ : 0 ≤ p)
    {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) :
    ∃ K, Pr ((heavy W d r).Bad 0) ≤ (r + 1) * rsum (List.range K) fun n => (p / 15) ^ (n + 1) * crossing W d (d + r) (upto ((n + 1) * W.top)) n := by
  obtain ⟨K, h⟩ := net_lists (r := r) good odd hd p₀ cover
  have q₀ : 0 ≤ p / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg p₀ (by decide +kernel)
  refine ⟨K, Rat.le_trans h ?_⟩
  rw [← rsum_mul]
  refine rsum_le fun n _ => ?_
  have := Rat.mul_le_mul_of_nonneg_left (starts_ride (r := r) (upto_nonneg ((n + 1) * W.top)) good odd hd (Nat.le_refl _) n (heavy W d r).m)
    (Rat.pow_nonneg (n := n + 1) q₀)
  refine Rat.le_trans this (le_of_same ?_)
  grind

end Memory
end LerProof
