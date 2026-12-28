import LerProof.Meter
/-!
# The rule on a strip that is a grid

The inner places of the strip have a level and two coordinates.  An arc leads to the next level, where each coordinate stays or
grows by one, or it goes sideways to a neighbour on the same level.  So the number of sideways arcs that a gap needs is a
formula (`Pos.need`), and the rule for the reading does not search for paths.

A sequence gains 8 for an arc up and 1 for a sideways one, and it loses 6 for each sideways arc that a gap needs.  A key for each
edge decides between sequences with the same score.  It is too small to change anything else.
-/
namespace LerProof
open DecoderProof

/-- Level and coordinates of a place. -/
structure Pos where
  l : Nat
  a : Nat
  b : Nat
deriving DecidableEq, Repr

namespace Pos

/-- How many sideways arcs a gap needs at least.  To go back a level is as good as impossible. -/
def need (p q : Pos) : Nat :=
  1000000 * (p.l - q.l) + ((p.a - q.a) + (q.a + p.l - (p.a + q.l))) + ((p.b - q.b) + (q.b + p.l - (p.b + q.l)))

theorem need_self (p : Pos) : p.need p = 0 := by simp [need]

theorem need_triangle (p q r : Pos) : p.need r ≤ p.need q + q.need r := by
  have one (x y z : Nat) : x - z ≤ (x - y) + (y - z) := by omega
  have two (a l b m c n : Nat) : c + l - (a + n) ≤ (b + l - (a + m)) + (c + m - (b + n)) := by omega
  have := one p.l q.l r.l
  have := one p.a q.a r.a
  have := one p.b q.b r.b
  have := two p.a p.l q.a q.l r.a r.l
  have := two p.b p.l q.b q.l r.b r.l
  simp only [need]; omega

/-- A gap that needs few sideways arcs does not go back. -/
theorem level_le {p q : Pos} (h : p.need q < 1000000) : p.l ≤ q.l := by
  simp only [need] at h; omega

/-- An arc to the next level. -/
def Up (p q : Pos) : Prop := q.l = p.l + 1 ∧ (q.a = p.a ∨ q.a = p.a + 1) ∧ (q.b = p.b ∨ q.b = p.b + 1)

/-- A sideways arc. -/
def Side (p q : Pos) : Prop :=
  q.l = p.l ∧ (q.a = p.a ∧ (q.b = p.b + 1 ∨ p.b = q.b + 1) ∨ q.b = p.b ∧ (q.a = p.a + 1 ∨ p.a = q.a + 1))

theorem Up.need {p q : Pos} (h : Up p q) : p.need q = 0 := by
  obtain ⟨l, a, b⟩ := h
  simp only [Pos.need]; omega

theorem Side.need {p q : Pos} (h : Side p q) : p.need q = 1 := by
  obtain ⟨l, h⟩ := h
  simp only [Pos.need]; omega

end Pos

/-- A strip whose inner places `0 … n-1` have positions.  The far side is the place `n`, the near side is `n + 1`, and `top` is the
level of the far side. -/
structure Grid where
  n : Nat
  top : Nat
  pos : Nat → Pos
  /-- The arcs that leave a place. -/
  outs : Nat → List Arc
  /-- The two ends of an edge. -/
  ends : Nat → Nat × Nat
  /-- The order of the edges. -/
  key : Nat → Nat

namespace Grid
variable (𝓖 : Grid)

def far : Nat := 𝓖.n
def near : Nat := 𝓖.n + 1

/-- The places that arcs leave. -/
def places : List Nat := 𝓖.near :: List.range 𝓖.n

def arcs : List Arc := 𝓖.places.flatMap 𝓖.outs

def level (x : Nat) : Nat := if x = 𝓖.near then 0 else if x = 𝓖.far then 𝓖.top else (𝓖.pos x).l

def need (x y : Nat) : Nat :=
  if x = 𝓖.near ∨ y = 𝓖.far then 0 else if x = 𝓖.far ∨ y = 𝓖.near then 1000000 else (𝓖.pos x).need (𝓖.pos y)

/-- Does the arc lead to another level? -/
def rises (a : Arc) : Bool := 𝓖.level a.tail != 𝓖.level a.head

/-- What one unit of the score is worth. -/
def unit : Int := 2 ^ 60

/-- The rule on the grid. -/
def rule : Rule where
  near := 𝓖.near
  far := 𝓖.far
  arcs := 𝓖.arcs
  rank a := 𝓖.level a.tail + 𝓖.level a.head
  gain a := (if 𝓖.rises a then 8 * unit + 𝓖.key a.edge else unit)
  loss x y := 6 * unit * 𝓖.need x y

/-- What an arc of the grid is. -/
inductive Leads (𝓖 : Grid) (a : Arc) : Prop
  | start (tail : a.tail = 𝓖.near) (head : a.head < 𝓖.n) (level : (𝓖.pos a.head).l = 1)
  | finish (tail : a.tail < 𝓖.n) (head : a.head = 𝓖.far) (level : (𝓖.pos a.tail).l + 1 = 𝓖.top)
  | up (tail : a.tail < 𝓖.n) (head : a.head < 𝓖.n) (step : Pos.Up (𝓖.pos a.tail) (𝓖.pos a.head))
  | side (tail : a.tail < 𝓖.n) (head : a.head < 𝓖.n) (step : Pos.Side (𝓖.pos a.tail) (𝓖.pos a.head)) (turn : a.turn ∈ 𝓖.arcs)

/-- What the grid has to satisfy. -/
structure Ok : Prop where
  tail : ∀ x ∈ 𝓖.places, ∀ a ∈ 𝓖.outs x, a.tail = x
  leads : ∀ x ∈ 𝓖.places, ∀ a ∈ 𝓖.outs x, 𝓖.Leads a
  ends : ∀ x ∈ 𝓖.places, ∀ a ∈ 𝓖.outs x, 𝓖.ends a.edge = (a.tail, a.head) ∨ 𝓖.ends a.edge = (a.head, a.tail)
  level : ∀ x < 𝓖.n, 1 ≤ (𝓖.pos x).l ∧ (𝓖.pos x).l < 𝓖.top
  apart : ((List.range 𝓖.n).map 𝓖.pos).Nodup
  key : ∀ i, (𝓖.key i : Int) * (2 * 𝓖.top + 2) < unit

variable {𝓖}

theorem mem_places {x : Nat} : x ∈ 𝓖.places ↔ x = 𝓖.near ∨ x < 𝓖.n := by simp [places]

theorem level_near : 𝓖.level 𝓖.near = 0 := by simp [level]
theorem level_far : 𝓖.level 𝓖.far = 𝓖.top := by simp [level, near, far]
theorem level_inner {x : Nat} (h : x < 𝓖.n) : 𝓖.level x = (𝓖.pos x).l := by
  rw [level, if_neg (by simp only [near]; omega), if_neg (by simp only [far]; omega)]

theorem need_near (y : Nat) : 𝓖.need 𝓖.near y = 0 := by simp [need]
theorem need_far (x : Nat) : 𝓖.need x 𝓖.far = 0 := by simp [need]
theorem need_inner {x y : Nat} (hx : x < 𝓖.n) (hy : y < 𝓖.n) : 𝓖.need x y = (𝓖.pos x).need (𝓖.pos y) := by
  rw [need, if_neg (by simp only [near, far]; omega), if_neg (by simp only [near, far]; omega)]

theorem rises_turn (a : Arc) : 𝓖.rises a.turn = 𝓖.rises a := bne_comm

namespace Ok
variable (ok : 𝓖.Ok)
include ok

theorem arc {a : Arc} (h : a ∈ 𝓖.arcs) : 𝓖.Leads a ∧ a.tail ∈ 𝓖.places ∧ a ∈ 𝓖.outs a.tail := by
  obtain ⟨x, hx, ha⟩ := List.mem_flatMap.1 h
  have := ok.tail x hx a ha
  exact ⟨ok.leads x hx a ha, this ▸ hx, this ▸ ha⟩

/-- Places with the same position are equal. -/
theorem inj {x y : Nat} (hx : x < 𝓖.n) (hy : y < 𝓖.n) (h : 𝓖.pos x = 𝓖.pos y) : x = y := by
  have := List.pairwise_iff_getElem.1 (List.nodup_iff_pairwise_ne.1 ok.apart)
  simp only [List.length_map, List.length_range, List.getElem_map, List.getElem_range] at this
  rcases Nat.lt_trichotomy x y with lt | e | gt
  · exact absurd h (this x y hx hy lt)
  · exact e
  · exact absurd h.symm (this y x hy hx gt)

/-- An arc rises by one level or stays on its level. -/
theorem levels {a : Arc} (h : a ∈ 𝓖.arcs) :
    (𝓖.rises a = true ∧ 𝓖.level a.head = 𝓖.level a.tail + 1) ∨ (𝓖.rises a = false ∧ 𝓖.level a.head = 𝓖.level a.tail) := by
  have key : 𝓖.level a.head = 𝓖.level a.tail + 1 ∨ 𝓖.level a.head = 𝓖.level a.tail := by
    rcases (ok.arc h).1 with ⟨t, h, l⟩ | ⟨t, h, l⟩ | ⟨t, h, s⟩ | ⟨t, h, s, _⟩
    · left; rw [t, level_near, level_inner h, l]
    · left; rw [h, level_far, level_inner t, l]
    · left; rw [level_inner t, level_inner h, s.1]
    · right; rw [level_inner t, level_inner h, s.1]
  rcases key with k | k
  · left; exact ⟨by simp [rises, k], k⟩
  · right; exact ⟨by simp [rises, k], k⟩

/-- An arc that can be passed in both directions is a sideways one. -/
theorem turn {a : Arc} (h : a ∈ 𝓖.arcs) (t : a.turn ∈ 𝓖.arcs) : 𝓖.rises a = false := by
  rcases ok.levels h with ⟨r, l⟩ | ⟨r, _⟩
  · rcases ok.levels t with ⟨_, l'⟩ | ⟨_, l'⟩ <;> simp only [Arc.turn] at l' <;> omega
  · exact r

/-- The rule is sound. -/
theorem sound : 𝓖.rule.Sound where
  same a ha b hb e := by
    obtain ⟨_, pa, oa⟩ := ok.arc ha
    obtain ⟨_, pb, ob⟩ := ok.arc hb
    have ea := ok.ends _ pa a oa
    have eb := ok.ends _ pb b ob
    rw [← e] at eb
    obtain ⟨i, t, h⟩ := a
    obtain ⟨j, t', h'⟩ := b
    simp only at e ea eb
    subst e
    rcases ea with ea | ea <;> rcases eb with eb | eb <;> rw [ea] at eb <;>
      simp only [Prod.mk.injEq] at eb <;> obtain ⟨rfl, rfl⟩ := eb <;> simp [Arc.turn]
  gain a := by
    show (if 𝓖.rises a.turn then _ else _) = _
    rw [rises_turn]; rfl
  rank a := by simp only [rule, Arc.turn]; omega

/-- A sequence is short, because it goes forward. -/
theorem length_le {G : List Arc} (s : 𝓖.rule.Seq G) : G.length ≤ 2 * 𝓖.top := by
  -- the ranks are different numbers between 1 and 2 * top - 1
  have bound : ∀ g ∈ G, 1 ≤ 𝓖.rule.rank g ∧ 𝓖.rule.rank g ≤ 2 * 𝓖.top := by
    intro g hg
    have h := s.1 g hg
    show 1 ≤ 𝓖.level g.tail + 𝓖.level g.head ∧ 𝓖.level g.tail + 𝓖.level g.head ≤ 2 * 𝓖.top
    rcases (ok.arc h).1 with ⟨t, h, l⟩ | ⟨t, h, l⟩ | ⟨t, h, s⟩ | ⟨t, h, s, _⟩
    · have := ok.level _ h; rw [t, level_near, level_inner h]; omega
    · have := ok.level _ t; rw [h, level_far, level_inner t]; omega
    · have := ok.level _ h; have := ok.level _ t; rw [level_inner t, level_inner h]; omega
    · have := ok.level _ h; have := ok.level _ t; rw [level_inner t, level_inner h]; omega
  have grow : ∀ (G : List Arc) (m : Nat), G.Pairwise (fun s t => 𝓖.rule.rank s < 𝓖.rule.rank t) →
      (∀ g ∈ G, m < 𝓖.rule.rank g ∧ 𝓖.rule.rank g ≤ 2 * 𝓖.top) → m ≤ 2 * 𝓖.top → G.length + m ≤ 2 * 𝓖.top := by
    intro G
    induction G with
    | nil => intro m _ _ h; simpa using h
    | cons g G ih =>
      intro m p b _
      obtain ⟨lo, hi⟩ := b g (by simp)
      have p := List.pairwise_cons.1 p
      have := ih (𝓖.rule.rank g) p.2 (fun x hx => ⟨p.1 x hx, (b x (by simp [hx])).2⟩) hi
      simp only [List.length_cons]; omega
  exact grow G 0 s.2 (fun g hg => ⟨(bound g hg).1, (bound g hg).2⟩) (Nat.zero_le _)

end Ok
end Grid
end LerProof
