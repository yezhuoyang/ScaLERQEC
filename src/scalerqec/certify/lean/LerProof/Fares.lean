import LerProof.Levels
/-!
# The price of each window

`Meter` adds up all windows of a part if each single step is paid.  Here is the meter for a grid.  A window that has just been opened
knows its first gap.  Behind its first own arc it is either a window from the near side with a number of points
(`Open.side`), or one from an inner place, where only the points and a weight remain (`Open.many`): what such a window costs grows
at most by the factor `r` with each level, so the weight is a power of `r`.

Each window has a price for the rivals with two or more arcs, or for all rivals if it has two or more own arcs.  The single rivals of
a window with one own arc are not estimated: `Grid.single` is the sum over the arcs that win there.
-/
namespace LerProof
open DecoderProof

namespace Grid
variable {𝓖 : Grid}

/-- What the price of a window needs to know of its first gap. -/
structure Class where
  near : Bool
  /-- The number of levels. -/
  lev : Nat
  /-- The number of sideways arcs. -/
  f : Nat
  /-- How many places it can start from. -/
  starts : Nat
deriving DecidableEq, Repr

/-- The states of an open window. -/
inductive Open
  | first (g : Gap)
  | many (b : Nat)
  | side (b : Nat)
deriving DecidableEq, Repr

/-- The numbers behind the prices. -/
structure Fares where
  /-- What all rivals with `k` arcs or more cost in a window that has `b` points: does it start at the near side, does it stop at the far
  side, and how many levels are there between its ends? -/
  window : Bool → Bool → Nat → Nat → Int → Rat
  /-- The factor for each level. -/
  r : Rat
  /-- Limits for a rival with some number of points inside, and up to the far side, without the powers of `r`. -/
  inner : Int → Rat
  outer : Int → Rat
  /-- A smaller number of points that is a state. -/
  floor : Nat → Nat

/-- What the numbers have to satisfy. -/
structure Fares.Ok (𝓟 : Fares) (𝓖 : Grid) (π : Nat → Rat) : Prop where
  grid : 𝓖.Ok
  levels : 1 ≤ 𝓖.top ∧ 𝓖.top ≤ 100000
  nonneg : ∀ i, 0 ≤ π i
  window_nonneg : ∀ near far k J b, 0 ≤ 𝓟.window near far k J b
  cost : ∀ h z, h = 𝓖.near ∨ h < 𝓖.n → z ≤ 𝓖.n → 𝓖.level h ≤ 𝓖.level z → ∀ b : Int, -12 < b → ∀ k, 1 ≤ k → k ≤ 2 →
    Cost π (𝓖.Between h z b k) (𝓟.window (decide (h = 𝓖.near)) (decide (z = 𝓖.far)) k (𝓖.level z - 𝓖.level h) b)
  r : 1 ≤ 𝓟.r
  inner : ∀ (b : Int), 1 ≤ b → ∀ j ≤ 𝓖.top, 𝓟.window false false 1 j b ≤ 𝓟.inner b * 𝓟.r ^ j
  outer : ∀ (b : Int), 1 ≤ b → ∀ j ≤ 𝓖.top, 𝓟.window false true 1 j b ≤ 𝓟.outer b * 𝓟.r ^ j
  inner_nonneg : ∀ b, 0 ≤ 𝓟.inner b
  outer_nonneg : ∀ b, 0 ≤ 𝓟.outer b
  floor : ∀ b, 1 ≤ b → 1 ≤ 𝓟.floor b ∧ 𝓟.floor b ≤ b

variable {𝓟 : Fares} {π : Nat → Rat}

theorem Fares.Ok.top_pos (ok : 𝓟.Ok 𝓖 π) : 1 ≤ 𝓖.top := by have := ok.levels; omega

/-- An inner place, or the near side, or the far side for the empty gap behind the last arc. -/
def From (𝓖 : Grid) (x : Nat) : Prop := x = 𝓖.near ∨ x = 𝓖.far ∨ x < 𝓖.n
/-- An inner place, or the far side, or the near side for the empty gap before the first arc. -/
def To (𝓖 : Grid) (x : Nat) : Prop := x = 𝓖.near ∨ x = 𝓖.far ∨ x < 𝓖.n

theorem near_ne_far : 𝓖.near ≠ 𝓖.far := by simp only [near, far]; omega

/-- **The limit of a window between any two ends.** -/
theorem Fares.Ok.window_cost (ok : 𝓟.Ok 𝓖 π) {h z : Nat} (hh : 𝓖.From h) (hz : 𝓖.To z) (le : 𝓖.level h ≤ 𝓖.level z) {b : Int}
    (low : -12 < b)
    {k : Nat} (hk : 1 ≤ k ∧ k ≤ 2) : Cost π (𝓖.Between h z b k)
      (𝓟.window (decide (h = 𝓖.near)) (decide (z = 𝓖.far)) k (𝓖.level z - 𝓖.level h) b) := by
  have nf := near_ne_far (𝓖 := 𝓖)
  rcases hz with rfl | hz
  · -- no arc fits between the near side and itself
    rcases hh with rfl | rfl | hh
    · refine (Cost.none fun G p => ?_).mono (fun _ p => p) ?_
      · obtain ⟨s, bounds, _, len⟩ := p
        cases G with
        | nil => simp at len; omega
        | cons g G =>
          have hg := s.1 g (by simp)
          have := (bounds g (by simp)).2
          rw [level_near] at this
          have r := ok.grid.ranks hg
          rcases (ok.grid.arc hg).1 with ⟨t, h, l⟩ | ⟨t, h, l⟩ | ⟨t, h, s⟩ | ⟨t, h, s, _⟩
          · rw [rank, t, level_near, level_inner h, l] at this; omega
          all_goals have := ok.grid.level _ t; rw [← level_inner t] at this; simp only [rank] at *; omega
      · exact ok.window_nonneg _ _ _ _ _
    · have := ok.top_pos
      rw [level_near, level_far] at le; omega
    · have := (ok.grid.level h hh).1
      rw [level_near, level_inner hh] at le; omega
  by_cases hf : h = 𝓖.far
  · -- and none between the far side and itself
    subst hf
    have hz : z = 𝓖.far := by
      rcases hz with h | h
      · exact h
      · have := (ok.grid.level z h).2
        rw [level_far, level_inner h] at le; omega
    subst hz
    refine (Cost.none fun G p => ?_).mono (fun _ p => p) ?_
    · obtain ⟨s, bounds, _, len⟩ := p
      cases G with
      | nil => simp at len; omega
      | cons g G =>
        have hg := s.1 g (by simp)
        have := (bounds g (by simp)).1
        rw [level_far] at this
        have ends := ok.grid.ends_le hg
        have h1 := ok.grid.level_le_top ends.2
        have r := ok.grid.ranks hg
        have := ok.top_pos
        have t := ok.grid.tail_inner hg (by omega)
        have := (ok.grid.level _ t).2
        rw [← level_inner t] at this
        simp only [rank] at *; omega
    · exact ok.window_nonneg _ _ _ _ _
  replace hh : h = 𝓖.near ∨ h < 𝓖.n := hh.imp_right fun h' => h'.resolve_left hf
  exact ok.cost h z hh (by rcases hz with rfl | hz; exact Nat.le_refl _; omega) le b low k hk.1 hk.2

/-! ## The meter -/

/-- The points of an arc. -/
def pts (𝓖 : Grid) (e : Arc) : Int := if 𝓖.rises e then 8 else 1
/-- The levels that an arc rises. -/
def lift (𝓖 : Grid) (e : Arc) : Nat := if 𝓖.rises e then 1 else 0

def gapLev (𝓖 : Grid) (g : Gap) : Nat := 𝓖.level g.stop - 𝓖.level g.start
def gapNeed (𝓖 : Grid) (g : Gap) : Nat := 𝓖.need g.start g.stop

def cls (𝓖 : Grid) (g : Gap) : Class := ⟨decide (g.start = 𝓖.near), 𝓖.gapLev g, 𝓖.gapNeed g, g.starts.length⟩

/-! ### Single rivals of a window with one own arc -/

/-- How many sideways arcs are needed at least from the start of a gap to an arc, and from the arc to the end of a gap. -/
def toTail (𝓖 : Grid) (g : Gap) (a : Arc) : Nat := min (𝓖.need g.start a.tail) (𝓖.need g.back a.tail)
def fromHead (𝓖 : Grid) (g : Gap) (a : Arc) : Nat := min (𝓖.need a.head g.stop) (𝓖.need a.head g.ahead)

/-- The arc is not one of those that the gap keeps quiet. -/
def free (𝓖 : Grid) (g : Gap) (a : Arc) : Bool := decide (𝓖.gapNeed g + 𝓖.lift a < 𝓖.toTail g a + 𝓖.fromHead g a)
/-- The same for the gap that the arc `e` fills. -/
def spare (𝓖 : Grid) (e a : Arc) : Bool :=
  decide (𝓖.need e.tail e.head + 𝓖.lift a < 𝓖.need e.tail a.tail + 𝓖.need a.head e.head)

/-- The arc `a` can stand in for `e` if the gaps need `t` sideways arcs with `a`, and `m` with `e`. -/
def takes (𝓖 : Grid) (e a : Arc) (m t : Nat) : Bool :=
  if 𝓖.rises e then 𝓖.rises a && (decide (t < m) || decide (t = m) && decide (𝓖.key e.edge ≤ 𝓖.key a.edge))
  else if 𝓖.rises a then decide (t ≤ m + 1) else decide (t ≤ m)

/-- The arcs that win in a window with the own arc `e` between the gaps `g` and `g'`. -/
def winners (𝓖 : Grid) (g : Gap) (e : Arc) (g' : Gap) : List Arc := 𝓖.arcs.filter fun a =>
  𝓖.free g a && 𝓖.spare e a && 𝓖.free g' a && 𝓖.takes e a (𝓖.gapNeed g + 𝓖.gapNeed g') (𝓖.toTail g a + 𝓖.fromHead g' a)

def single (𝓖 : Grid) (π : Nat → Rat) (g : Gap) (e : Arc) (g' : Gap) : Rat := rsum (𝓖.winners g e g') fun a => π a.edge

/-- Prices and states of a part, by the first gap, the points and the present step. -/
def Fares.meter (𝓟 : Fares) (𝓖 : Grid) (π : Nat → Rat) : Meter Open where
  alone g := g.starts.length * g.stops.length *
    𝓟.window (decide (g.start = 𝓖.near)) (decide (g.stop = 𝓖.far)) 2 (𝓖.gapLev g) (-6 * 𝓖.gapNeed g)
  opens g := [(.first g, 1)]
  close s e g := match s with
    | .first h =>
      let c := 𝓖.cls h
      𝓖.single π h e g + c.starts * g.stops.length *
        𝓟.window c.near (decide (g.stop = 𝓖.far)) 2 (c.lev + 𝓖.lift e + 𝓖.gapLev g) (𝓖.pts e - 6 * (c.f + 𝓖.gapNeed g))
    | .many b => g.stops.length * ((if g.stop = 𝓖.far then 𝓟.outer (b + 𝓖.pts e - 6 * 𝓖.gapNeed g)
        else 𝓟.inner (b + 𝓖.pts e - 6 * 𝓖.gapNeed g)) * 𝓟.r ^ (𝓖.lift e + 𝓖.gapLev g))
    | .side b => g.stops.length *
        𝓟.window true (decide (g.stop = 𝓖.far)) 1 (𝓖.level g.stop) (b + 𝓖.pts e - 6 * 𝓖.gapNeed g)
  next s e g := if g.stop = 𝓖.far then [] else match s with
    | .first h =>
      let c := 𝓖.cls h
      let b := 𝓟.floor (𝓖.pts e - 6 * (c.f + 𝓖.gapNeed g)).toNat
      if c.near then [(.side b, 1)] else [(.many b, c.starts * 𝓟.r ^ (c.lev + 𝓖.lift e + 𝓖.gapLev g))]
    | .many b => [(.many (𝓟.floor (b + 𝓖.pts e - 6 * 𝓖.gapNeed g).toNat), 𝓟.r ^ (𝓖.lift e + 𝓖.gapLev g))]
    | .side b => [(.side (𝓟.floor (b + 𝓖.pts e - 6 * 𝓖.gapNeed g).toNat), 1)]

/-- What a gap has to satisfy, if the edges of `B` have no mark: single arcs that are as good as the gap have no mark. -/
structure GoodGap (𝓖 : Grid) (B : List Nat) (g : Gap) : Prop where
  start : g.start = 𝓖.near ∧ g.back = 𝓖.near ∨ g.start = 𝓖.far ∧ g.back = 𝓖.far ∨
    g.start < 𝓖.n ∧ g.back < 𝓖.n ∧ 𝓖.level g.back = 𝓖.level g.start
  stop : g.stop = 𝓖.near ∧ g.ahead = 𝓖.near ∨ g.stop = 𝓖.far ∧ g.ahead = 𝓖.far ∨
    g.stop < 𝓖.n ∧ g.ahead < 𝓖.n ∧ 𝓖.level g.ahead = 𝓖.level g.stop
  up : 𝓖.level g.start ≤ 𝓖.level g.stop
  need : 𝓖.gapNeed g ≤ 1
  /-- To pass the arcs beside the gap the other way round does not help. -/
  turn : ∀ h ∈ g.starts, ∀ z ∈ g.stops, 𝓖.gapNeed g ≤ 𝓖.need h z
  quiet : ∀ h ∈ g.starts, ∀ z ∈ g.stops, ∀ a ∈ 𝓖.arcs, 𝓖.need h a.tail + 𝓖.need a.head z ≤ 𝓖.gapNeed g + 𝓖.lift a → a.edge ∈ B

/-- A step of a part: an own arc and the gap behind it. -/
structure GoodStep (𝓖 : Grid) (B : List Nat) (g : Gap) (e : Arc) (g' : Gap) : Prop where
  arc : e ∈ 𝓖.arcs
  own : e.edge ∈ B
  tail : g.stop = e.tail
  head : g'.start = e.head
  next : 𝓖.GoodGap B g'
  points : 𝓖.rises e = true ∧ 𝓖.gapNeed g + 𝓖.gapNeed g' ≤ 1 ∨ 𝓖.rises e = false ∧ 𝓖.gapNeed g = 0 ∧ 𝓖.gapNeed g' = 0
  quiet : ∀ a ∈ 𝓖.arcs, 𝓖.need e.tail a.tail + 𝓖.need a.head e.head ≤ 𝓖.need e.tail e.head + 𝓖.lift a → a.edge ∈ B

/-- The rivals that avoid the edges `B`. -/
def Avoids (𝓖 : Grid) (B : List Nat) (G : List Arc) : Prop := 𝓖.rule.Seq G ∧ G ≠ [] ∧ ∀ a ∈ G, a.edge ∉ B

theorem gapLoss_eq (g : Gap) : 𝓖.rule.gapLoss g = unit * (6 * 𝓖.gapNeed g) := by
  show 6 * unit * _ = _; rw [gapNeed]; grind

theorem gain_ge (e : Arc) : unit * 𝓖.pts e ≤ 𝓖.rule.gain e := by
  show _ ≤ if 𝓖.rises e then 8 * unit + (𝓖.key e.edge : Int) else unit
  rw [pts]; split <;> omega

/-- **The single rivals of a window with one own arc.** -/
theorem Ok.single_cost (ok : 𝓖.Ok) (nonneg : ∀ i, 0 ≤ π i) {B : List Nat} {g g' : Gap} {e : Arc} (good : 𝓖.GoodGap B g)
    (step : 𝓖.GoodStep B g e g') : Cost π (fun G => 𝓖.Avoids B G ∧ G.length = 1 ∧ ∃ h ∈ g.starts, ∃ z ∈ g'.stops,
      -𝓖.rule.gapLoss g + 𝓖.rule.gain e - 𝓖.rule.gapLoss g' ≤ 𝓖.rule.span h G z) (𝓖.single π g e g') := by
  -- the two ends that need least
  have least (f : Nat → Nat) (a b : Nat) : ∃ x ∈ Gap.ends a b, f x = min (f a) (f b) := by
    by_cases c : f a ≤ f b
    · exact ⟨a, Gap.mem_ends.2 (Or.inl rfl), by omega⟩
    · exact ⟨b, Gap.mem_ends.2 (Or.inr rfl), by omega⟩
  have below (f : Nat → Nat) {a b x : Nat} (h : x ∈ Gap.ends a b) : min (f a) (f b) ≤ f x := by
    rcases Gap.mem_ends.1 h with rfl | rfl <;> omega
  have quiet {g : Gap} (good : 𝓖.GoodGap B g) {a : Arc} (ha : a ∈ 𝓖.arcs) (out : a.edge ∉ B) : 𝓖.free g a = true := by
    refine decide_eq_true (Nat.lt_of_not_le fun le => out ?_)
    obtain ⟨h, hh, eh⟩ := least (𝓖.need · a.tail) g.start g.back
    obtain ⟨z, hz, ez⟩ := least (𝓖.need a.head ·) g.stop g.ahead
    exact good.quiet h hh z hz a ha (by rw [eh, ez]; exact le)
  refine Cost.single nonneg fun G p => ?_
  obtain ⟨⟨s, _, avoid⟩, len, h, hh, z, hz, le⟩ := p
  obtain ⟨a, rfl⟩ := List.length_eq_one_iff.1 len
  have ha : a ∈ 𝓖.arcs := s.1 a (by simp)
  have out := avoid a (by simp)
  refine ⟨a, List.mem_filter.2 ⟨ha, ?_⟩, rfl⟩
  have sp : 𝓖.spare e a = true := decide_eq_true (Nat.lt_of_not_le fun le => out (step.quiet a ha le))
  rw [quiet good ha out, sp, quiet step.next ha out, Bool.true_and, Bool.true_and, Bool.true_and]
  have t1 : 𝓖.toTail g a ≤ 𝓖.need h a.tail := below (𝓖.need · a.tail) hh
  have t2 : 𝓖.fromHead g' a ≤ 𝓖.need a.head z := below (𝓖.need a.head ·) hz
  have m1 : 𝓖.gapNeed g + 𝓖.gapNeed g' ≤ 1 := by rcases step.points with ⟨_, h⟩ | ⟨_, h, h'⟩ <;> omega
  have k1 := ok.key e.edge
  have k2 := ok.key a.edge
  have u : (unit : Int) = 1152921504606846976 := by decide
  have small (i : Nat) : (𝓖.key i : Int) < unit := by
    have := ok.key i
    refine Int.lt_of_le_of_lt ?_ this
    exact Int.le_trans (by omega) (Int.mul_le_mul_of_nonneg_left (show (1 : Int) ≤ 2 * 𝓖.top + 2 by omega) (by omega))
  have k1 := small e.edge
  have k2 := small a.edge
  rw [gapLoss_eq, gapLoss_eq] at le
  simp only [Rule.span, rule] at le
  rw [takes]
  cases re : 𝓖.rises e <;> cases ra : 𝓖.rises a <;> simp [re, ra] at le ⊢ <;> simp only [u] at le k1 k2 <;> omega

/-- The places where a rival starts and stops are of the same kind and on the same level. -/
theorem GoodGap.mem_starts {B : List Nat} {g : Gap} (good : 𝓖.GoodGap B g) {h : Nat} (hh : h ∈ g.starts) :
    𝓖.From h ∧ 𝓖.level h = 𝓖.level g.start ∧ decide (h = 𝓖.near) = decide (g.start = 𝓖.near) := by
  rcases Gap.mem_ends.1 hh with e | e <;> rcases good.start with ⟨a, b⟩ | ⟨a, b⟩ | ⟨a, b, c⟩
  · rw [e, a]; exact ⟨Or.inl rfl, rfl, rfl⟩
  · rw [e, a]; exact ⟨Or.inr (Or.inl rfl), rfl, rfl⟩
  · rw [e]; exact ⟨Or.inr (Or.inr a), rfl, rfl⟩
  · rw [e, a, b]; exact ⟨Or.inl rfl, rfl, rfl⟩
  · rw [e, a, b]; exact ⟨Or.inr (Or.inl rfl), rfl, rfl⟩
  · rw [e]; refine ⟨Or.inr (Or.inr b), c, ?_⟩
    rw [decide_eq_false (by simp only [near]; omega), decide_eq_false (by simp only [near]; omega)]

theorem GoodGap.mem_stops {B : List Nat} {g : Gap} (good : 𝓖.GoodGap B g) {z : Nat} (hz : z ∈ g.stops) :
    𝓖.To z ∧ 𝓖.level z = 𝓖.level g.stop ∧ decide (z = 𝓖.far) = decide (g.stop = 𝓖.far) := by
  rcases Gap.mem_ends.1 hz with e | e <;> rcases good.stop with ⟨a, b⟩ | ⟨a, b⟩ | ⟨a, b, c⟩
  · rw [e, a]; exact ⟨Or.inl rfl, rfl, rfl⟩
  · rw [e, a]; exact ⟨Or.inr (Or.inl rfl), rfl, rfl⟩
  · rw [e]; exact ⟨Or.inr (Or.inr a), rfl, rfl⟩
  · rw [e, a, b]; exact ⟨Or.inl rfl, rfl, rfl⟩
  · rw [e, a, b]; exact ⟨Or.inr (Or.inl rfl), rfl, rfl⟩
  · rw [e]; refine ⟨Or.inr (Or.inr b), c, ?_⟩
    rw [decide_eq_false (by simp only [far]; omega), decide_eq_false (by simp only [far]; omega)]

theorem From.le {x : Nat} (h : 𝓖.From x) : x ≤ 𝓖.near := by rcases h with rfl | rfl | h <;> simp only [near, far] at * <;> omega
theorem To.le {x : Nat} (h : 𝓖.To x) : x ≤ 𝓖.near := by rcases h with rfl | rfl | h <;> simp only [near, far] at * <;> omega

/-- All rivals with `k` arcs or more in the windows from the starts of a gap to the stops of another one. -/
theorem Fares.Ok.ends_cost (ok : 𝓟.Ok 𝓖 π) {B : List Nat} {g g' : Gap} (good : 𝓖.GoodGap B g) (good' : 𝓖.GoodGap B g')
    (le : 𝓖.level g.start ≤ 𝓖.level g'.stop) {b : Int} (low : -12 < b) {k : Nat} (hk : 1 ≤ k ∧ k ≤ 2) :
    Cost π (fun G => 𝓖.rule.Seq G ∧ k ≤ G.length ∧ ∃ h ∈ g.starts, ∃ z ∈ g'.stops, unit * b ≤ 𝓖.rule.span h G z)
      (g.starts.length * g'.stops.length * 𝓟.window (decide (g.start = 𝓖.near)) (decide (g'.stop = 𝓖.far)) k
        (𝓖.level g'.stop - 𝓖.level g.start) b) := by
  have top := ok.levels
  have sum (l : List Nat) (c : Rat) : rsum l (fun _ => c) = l.length * c := by
    induction l with
    | nil => simp
    | cons x l ih => rw [rsum_cons, ih, List.length_cons]; push_cast; grind
  refine (Cost.any (l := g.starts) (x := fun _ => g'.stops.length * 𝓟.window (decide (g.start = 𝓖.near)) (decide (g'.stop = 𝓖.far)) k
    (𝓖.level g'.stop - 𝓖.level g.start) b) (Φ := fun h G => ∃ z ∈ g'.stops, 𝓖.Between h z b k G) fun h hh => ?_).mono ?_ ?_
  · refine (Cost.any (l := g'.stops) (Φ := fun z G => 𝓖.Between h z b k G) fun z hz => ?_).mono (fun _ p => p)
      (by rw [sum]; exact Rat.le_refl)
    obtain ⟨fh, lh, nh⟩ := good.mem_starts hh
    obtain ⟨tz, lz, nz⟩ := good'.mem_stops hz
    have := ok.window_cost fh tz (by rw [lh, lz]; exact le) low hk
    rwa [lh, lz, nh, nz] at this
  · rintro G ⟨s, len, h, hh, z, hz, pts⟩
    obtain ⟨fh, _⟩ := good.mem_starts hh
    obtain ⟨tz, _⟩ := good'.mem_stops hz
    exact ⟨h, hh, z, hz, ok.grid.between s fh.le tz.le (by omega) (ok.grid.points s pts) len⟩
  · rw [sum]; grind

/-- What the states of an open window stand for: it has started in the gap `g₀`, the part has the score `v` since then, and `g` is the
present gap. -/
def Fares.Held (𝓟 : Fares) (𝓖 : Grid) (B : List Nat) (g₀ : Gap) (v : Int) (g : Gap) (l : List (Open × Rat)) : Prop :=
  g.stop = 𝓖.far ∨ 𝓖.GoodGap B g₀ ∧ 𝓖.level g₀.start ≤ 𝓖.level g.stop ∧
    (g = g₀ ∧ v = -𝓖.rule.gapLoss g₀ ∧ l = [(.first g₀, 1)] ∨
    (∃ (b : Nat) (ω : Rat), l = [(.many b, ω)] ∧ 1 ≤ b ∧ unit * b ≤ v ∧ g₀.start ≠ 𝓖.near ∧
      g₀.starts.length * 𝓟.r ^ (𝓖.level g.stop - 𝓖.level g₀.start) ≤ ω) ∨
    (∃ b : Nat, l = [(.side b, 1)] ∧ 1 ≤ b ∧ unit * b ≤ v ∧ g₀.start = 𝓖.near))

theorem GoodStep.levels {B : List Nat} {g g' : Gap} {e : Arc} (ok : 𝓖.Ok) (s : 𝓖.GoodStep B g e g') :
    𝓖.level g'.start = 𝓖.level g.stop + 𝓖.lift e ∧ 𝓖.level g'.start ≤ 𝓖.level g'.stop ∧ g.stop ≠ 𝓖.far := by
  refine ⟨?_, s.next.up, ?_⟩
  · rw [s.tail, s.head, lift]
    rcases ok.levels s.arc with ⟨r, l⟩ | ⟨r, l⟩ <;> rw [r, l] <;> rfl
  · rw [s.tail]
    rcases mem_places.1 (ok.arc s.arc).2.1 with h | h
    · rw [h]; exact near_ne_far
    · simp only [far]; omega

theorem pow_split (r : Rat) (i j : Nat) : r ^ (i + j) = r ^ i * r ^ j := by
  induction j with
  | zero => rw [Nat.add_zero, Rat.pow_zero, Rat.mul_one]
  | succ j ih => rw [← Nat.add_assoc, Rat.pow_succ, Rat.pow_succ, ih, Rat.mul_assoc]

theorem GoodGap.stop_top {B : List Nat} {g : Gap} (ok : 𝓖.Ok) (good : 𝓖.GoodGap B g) : 𝓖.level g.stop ≤ 𝓖.top :=
  ok.level_le_top (good.mem_stops (Gap.mem_ends.2 (Or.inl rfl))).1.le

/-- **The meter pays for each step.** -/
theorem Fares.Ok.pays (ok : 𝓟.Ok 𝓖 π) (B : List Nat) :
    (𝓟.meter 𝓖 π).Pays 𝓖.rule π (𝓖.Avoids B) (𝓖.GoodGap B) (𝓖.GoodStep B) (𝓟.Held 𝓖 B) where
  alone g good := by
    have f1 := good.need
    refine (ok.ends_cost good good good.up (b := -6 * 𝓖.gapNeed g) (by omega) (k := 2) (by decide)).mono (fun G p => ?_) Rat.le_refl
    obtain ⟨⟨s, some, avoid⟩, h, hh, z, hz, le⟩ := p
    rw [gapLoss_eq, show -(unit * (6 * (𝓖.gapNeed g : Int))) = unit * (-6 * 𝓖.gapNeed g) by grind] at le
    refine ⟨s, ?_, h, hh, z, hz, le⟩
    cases G with
    | nil => exact absurd rfl some
    | cons a G =>
      cases G with
      | cons b G => simp
      | nil =>
        have p := ok.grid.points s le
        simp only [Rule.span, plain_loss, plain_gain] at p
        refine absurd (good.quiet h hh z hz a (s.1 a (by simp)) ?_) (avoid a (by simp))
        rw [lift]
        split at p <;> rename_i r <;> simp [r] <;> omega
  opens g good := Or.inr ⟨good, good.up, Or.inl ⟨rfl, rfl, rfl⟩⟩
  close g₀ v g l e g' held step := by
    obtain ⟨l1, l2, nf⟩ := step.levels ok.grid
    have f1 := step.next.need
    have gl := gapLoss_eq (𝓖 := 𝓖) g'
    have ge := gain_ge (𝓖 := 𝓖) e
    have pe : 1 ≤ 𝓖.pts e ∧ 𝓖.pts e ≤ 8 := by rw [pts]; split <;> omega
    have u : (0 : Int) < unit := by decide
    have pp := step.points
    have pr : 𝓖.rises e = true → 𝓖.pts e = 8 := fun h => by rw [pts, if_pos h]
    rcases held with far | ⟨good₀, up₀, ⟨rfl, rfl, rfl⟩ | ⟨b, ω, rfl, b1, bv, inner, weight⟩ | ⟨b, rfl, b1, bv, near⟩⟩
    · exact absurd far nf
    · -- the first own arc
      have g0 := gapLoss_eq (𝓖 := 𝓖) g
      have f0 := good₀.need
      refine ((ok.grid.single_cost ok.nonneg good₀ step).or (ok.ends_cost good₀ step.next (by omega)
        (b := 𝓖.pts e - 6 * (𝓖.gapNeed g + 𝓖.gapNeed g')) (by omega) (k := 2) (by decide))).mono (fun G p => ?_) ?_
      · obtain ⟨av, h, hh, z, hz, le⟩ := p
        by_cases len : G.length = 1
        · exact Or.inl ⟨av, len, h, hh, z, hz, le⟩
        · refine Or.inr ⟨av.1, ?_, h, hh, z, hz, ?_⟩
          · have := List.length_pos_iff.2 av.2.1; omega
          · rw [g0, gl] at le
            rw [Int.mul_sub, Int.mul_left_comm unit 6, Int.mul_add]
            grind
      · have lev : 𝓖.level g'.stop - 𝓖.level g.start = 𝓖.gapLev g + 𝓖.lift e + 𝓖.gapLev g' := by
          have := good₀.up; simp only [gapLev]; omega
        rw [rsum_cons, rsum_nil, lev]
        simp only [Fares.meter, cls]; grind
    · -- a window that starts inside, with some own arcs
      have b' : 1 ≤ (b : Int) + 𝓖.pts e - 6 * 𝓖.gapNeed g' := by
        rcases pp with ⟨r, h⟩ | ⟨_, _, h⟩
        · have := pr r; omega
        · omega
      refine (ok.ends_cost good₀ step.next (by omega) (b := b + 𝓖.pts e - 6 * 𝓖.gapNeed g') (by omega) (k := 1) (by decide)).mono
        (fun G p => ?_) ?_
      · obtain ⟨av, h, hh, z, hz, le⟩ := p
        refine ⟨av.1, List.length_pos_iff.2 av.2.1, h, hh, z, hz, ?_⟩
        rw [gl] at le
        rw [Int.mul_sub, Int.mul_add]; omega
      · let j := 𝓖.lift e + 𝓖.gapLev g'
        have lev : 𝓖.level g'.stop - 𝓖.level g₀.start = (𝓖.level g.stop - 𝓖.level g₀.start) + j := by simp only [j, gapLev]; omega
        have top : 𝓖.level g'.stop - 𝓖.level g₀.start ≤ 𝓖.top := Nat.le_trans (Nat.sub_le _ _) (step.next.stop_top ok.grid)
        rw [rsum_cons, rsum_nil, Rat.add_zero, decide_eq_false inner]
        let c : Rat := if g'.stop = 𝓖.far then 𝓟.outer (b + 𝓖.pts e - 6 * 𝓖.gapNeed g')
          else 𝓟.inner (b + 𝓖.pts e - 6 * 𝓖.gapNeed g')
        have c0 : 0 ≤ c := by simp only [c]; split; exact ok.outer_nonneg _; exact ok.inner_nonneg _
        have price : 𝓟.window false (decide (g'.stop = 𝓖.far)) 1 (𝓖.level g'.stop - 𝓖.level g₀.start)
            (b + 𝓖.pts e - 6 * 𝓖.gapNeed g') ≤ c * (𝓟.r ^ (𝓖.level g.stop - 𝓖.level g₀.start) * 𝓟.r ^ j) := by
          rw [← pow_split, ← lev]
          by_cases f : g'.stop = 𝓖.far
          · simp only [f, c, decide_true, if_true] at *
            exact ok.outer _ b' _ top
          · simp only [f, c, decide_false, if_false] at *
            exact ok.inner _ b' _ top
        have r0 : 0 ≤ 𝓟.r ^ j := Rat.pow_nonneg (Rat.le_trans (by decide) ok.r)
        have s0 : (0 : Rat) ≤ g'.stops.length := Rat.natCast_nonneg
        have h0 : (0 : Rat) ≤ g₀.starts.length := Rat.natCast_nonneg
        have h1 := Rat.mul_le_mul_of_nonneg_left price (Rat.mul_nonneg h0 s0)
        have h2 := Rat.mul_le_mul_of_nonneg_right weight (Rat.mul_nonneg s0 (Rat.mul_nonneg c0 r0))
        show _ ≤ ω * (g'.stops.length * (c * 𝓟.r ^ j))
        refine Rat.le_trans h1 (Rat.le_trans ?_ h2)
        have : (g₀.starts.length : Rat) * g'.stops.length * (c * (𝓟.r ^ (𝓖.level g.stop - 𝓖.level g₀.start) * 𝓟.r ^ j))
            = g₀.starts.length * 𝓟.r ^ (𝓖.level g.stop - 𝓖.level g₀.start) * (g'.stops.length * (c * 𝓟.r ^ j)) := by grind
        rw [this]; exact Rat.le_refl
    · -- a window from the near side, with some own arcs
      have b' : 1 ≤ (b : Int) + 𝓖.pts e - 6 * 𝓖.gapNeed g' := by
        rcases pp with ⟨r, h⟩ | ⟨_, _, h⟩
        · have := pr r; omega
        · omega
      refine (ok.ends_cost good₀ step.next (by omega) (b := b + 𝓖.pts e - 6 * 𝓖.gapNeed g') (by omega) (k := 1) (by decide)).mono
        (fun G p => ?_) ?_
      · obtain ⟨av, h, hh, z, hz, le⟩ := p
        refine ⟨av.1, List.length_pos_iff.2 av.2.1, h, hh, z, hz, ?_⟩
        rw [gl] at le
        rw [Int.mul_sub, Int.mul_add]; omega
      · have back : g₀.back = 𝓖.near := by
          rcases good₀.start with ⟨_, h⟩ | ⟨h, _⟩ | ⟨h, _⟩
          · exact h
          · exact absurd (near.symm.trans h) near_ne_far
          · rw [near] at h; simp only [Grid.near] at h; omega
        have single : g₀.starts.length = 1 := by simp [Gap.starts, Gap.ends, near, back]
        rw [rsum_cons, rsum_nil, Rat.add_zero, near, level_near, Nat.sub_zero, single]
        simp only [Fares.meter, decide_true]; grind
  next g₀ v g l e g' held step := by
    obtain ⟨l1, l2, nf⟩ := step.levels ok.grid
    have gl := gapLoss_eq (𝓖 := 𝓖) g'
    have ge := gain_ge (𝓖 := 𝓖) e
    have pe : 1 ≤ 𝓖.pts e ∧ 𝓖.pts e ≤ 8 := by rw [pts]; split <;> omega
    have pp := step.points
    have pr : 𝓖.rises e = true → 𝓖.pts e = 8 := fun h => by rw [pts, if_pos h]
    by_cases f : g'.stop = 𝓖.far
    · exact Or.inl f
    refine Or.inr ?_
    -- the points of a state are not more than those of the part
    have keep {c : Int} (c1 : 1 ≤ c) (hc : unit * c ≤ v + 𝓖.rule.gain e - 𝓖.rule.gapLoss g') :
        1 ≤ 𝓟.floor c.toNat ∧ unit * (𝓟.floor c.toNat : Int) ≤ v + 𝓖.rule.gain e - 𝓖.rule.gapLoss g' := by
      obtain ⟨x, y⟩ := ok.floor c.toNat (by omega)
      refine ⟨x, Int.le_trans (Int.mul_le_mul_of_nonneg_left (by omega) (by decide)) hc⟩
    rcases held with far | ⟨good₀, up₀, ⟨rfl, rfl, rfl⟩ | ⟨b, ω, rfl, b1, bv, inner, weight⟩ | ⟨b, rfl, b1, bv, near⟩⟩
    · exact absurd far nf
    · have g0 := gapLoss_eq (𝓖 := 𝓖) g
      have c1 : 1 ≤ 𝓖.pts e - 6 * ((𝓖.gapNeed g : Int) + 𝓖.gapNeed g') := by
        rcases pp with ⟨r, h⟩ | ⟨_, h, h'⟩
        · have := pr r; omega
        · omega
      obtain ⟨x, y⟩ := keep c1 (by rw [g0, gl, Int.mul_sub, Int.mul_left_comm unit 6, Int.mul_add,
        Int.mul_left_comm unit 6 (𝓖.gapNeed g : Int), Int.mul_left_comm unit 6 (𝓖.gapNeed g' : Int)]; omega)
      have lev : 𝓖.level g'.stop - 𝓖.level g.start = 𝓖.gapLev g + 𝓖.lift e + 𝓖.gapLev g' := by
        have := good₀.up; simp only [gapLev]; omega
      refine ⟨good₀, by omega, Or.inr ?_⟩
      by_cases n : g.start = 𝓖.near
      · right
        refine ⟨_, ?_, x, y, n⟩
        simp [Meter.move, Fares.meter, f, cls, n]
      · left
        refine ⟨_, g.starts.length * 𝓟.r ^ (𝓖.gapLev g + 𝓖.lift e + 𝓖.gapLev g'), ?_, x, y, n, by rw [lev]; exact Rat.le_refl⟩
        simp [Meter.move, Fares.meter, f, cls, n]
    · have c1 : 1 ≤ (b : Int) + 𝓖.pts e - 6 * 𝓖.gapNeed g' := by
        rcases pp with ⟨r, h⟩ | ⟨_, _, h⟩
        · have := pr r; omega
        · omega
      obtain ⟨x, y⟩ := keep c1 (by rw [gl, Int.mul_sub, Int.mul_add]; omega)
      refine ⟨good₀, by omega, Or.inr (Or.inl ⟨_, ω * 𝓟.r ^ (𝓖.lift e + 𝓖.gapLev g'), ?_, x, y, inner, ?_⟩)⟩
      · simp [Meter.move, Fares.meter, f]
      · have lev : 𝓖.level g'.stop - 𝓖.level g₀.start = (𝓖.level g.stop - 𝓖.level g₀.start) + (𝓖.lift e + 𝓖.gapLev g') := by
          simp only [gapLev]; omega
        rw [lev, pow_split, ← Rat.mul_assoc]
        exact Rat.mul_le_mul_of_nonneg_right weight (Rat.pow_nonneg (Rat.le_trans (by decide) ok.r))
    · have c1 : 1 ≤ (b : Int) + 𝓖.pts e - 6 * 𝓖.gapNeed g' := by
        rcases pp with ⟨r, h⟩ | ⟨_, _, h⟩
        · have := pr r; omega
        · omega
      obtain ⟨x, y⟩ := keep c1 (by rw [gl, Int.mul_sub, Int.mul_add]; omega)
      refine ⟨good₀, by omega, Or.inr (Or.inr ⟨_, ?_, x, y, near⟩)⟩
      simp [Meter.move, Fares.meter, f]

end Grid
end LerProof
