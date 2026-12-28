import LerProof.Fares
/-!
# The ways of the lower end

A way crosses the strip in *runs* of one, two or three arcs that belong to the two parts in turn.  A run of one part is a gap of the
other.  A *door* is a place between two runs: where the way is, from where the gap behind it may start instead (`back`), where the gap
before it may stop instead (`ahead`), and for how many runs no sideways arc is allowed (`hold`).  A plan lists the runs that leave each
door.  Its walks are the ways.

This file shows that the two parts of a walk are what the prices need: their gaps fit to their arcs, and each gap and each step is a
good one, where the quiet edges are those of the runs (`Plan.between_steps`, `Plan.along_steps`).
-/
namespace LerProof
open DecoderProof

/-- Some arcs of one part, and the door behind them. -/
structure Leg where
  arcs : List Arc
  next : Nat
  /-- The odds of the run are divided by this number in the share of the other part, for which the run is a gap … -/
  gapNorm : Rat
  /-- … and by this one in the share of its own part, for the empty gaps inside. -/
  ownNorm : Rat
  /-- At most the probability that the arcs have marks and that the other arcs which could spoil the gap have none. -/
  rate : Rat
  /-- The run takes a walk from one lane to two others, `shift` and `shift + 1` further, with these weights (`Plan.lane`). -/
  shift : Int
  lo : Rat
  hi : Rat

structure Door where
  place : Nat
  back : Nat
  ahead : Nat
  hold : Nat
  runs : List Leg

abbrev Plan := Nat → Door

namespace Grid
variable {𝓖 : Grid}

/-- The number of arcs up, and of sideways ones. -/
def ups (𝓖 : Grid) (G : List Arc) : Nat := G.countP fun g => 𝓖.rises g
def flats (𝓖 : Grid) (G : List Arc) : Nat := G.countP fun g => !𝓖.rises g

theorem ups_flats (G : List Arc) : 𝓖.ups G + 𝓖.flats G = G.length := by
  induction G with
  | nil => rfl
  | cons g G ih =>
    simp only [ups, flats, List.countP_cons, List.length_cons] at *
    cases 𝓖.rises g <;> simp <;> omega

/-- The arcs lead from `x` to `z`. -/
def Path (𝓖 : Grid) : Nat → List Arc → Nat → Prop
  | x, [], z => x = z
  | x, a :: l, z => a ∈ 𝓖.arcs ∧ a.tail = x ∧ Path 𝓖 a.head l z

/-- Where the gap behind an arc may start instead, and where the gap before it may stop instead. -/
def rear (𝓖 : Grid) (a : Arc) : Nat := if 𝓖.rises a then a.head else a.tail
def front' (𝓖 : Grid) (a : Arc) : Nat := if 𝓖.rises a then a.tail else a.head

/-- The empty gap between two arcs of a run. -/
def mid (𝓖 : Grid) (a b : Arc) : Gap := ⟨a.head, 𝓖.rear a, b.tail, 𝓖.front' b⟩

/-- The arcs of a run with the gaps behind them; `g` is the gap behind the run. -/
def joint (𝓖 : Grid) : List Arc → Gap → Rest → Rest
  | [], _, rest => rest
  | [e], g, rest => (e, g) :: rest
  | e :: e' :: l, g, rest => (e, 𝓖.mid e e') :: joint 𝓖 (e' :: l) g rest

/-- What a run from the door `s` to the door `t` has to satisfy. -/
structure LegOk (𝓖 : Grid) (s : Door) (l : List Arc) (t : Door) : Prop where
  some : l ≠ []
  path : 𝓖.Path s.place l t.place
  /-- There is no shorter way. -/
  need : 𝓖.need s.place t.place = 𝓖.flats l
  hold : 𝓖.flats l = 0 ∧ s.hold ≤ t.hold + 1 ∨ 𝓖.flats l = 1 ∧ s.hold = 0 ∧ t.hold = 2
  back : ∀ e, l.getLast? = Option.some e → t.back = 𝓖.rear e
  ahead : ∀ e, l.head? = Option.some e → s.ahead = 𝓖.front' e

/-- What a door has to satisfy. -/
structure DoorOk (𝓖 : Grid) (D : Plan) (s : Door) : Prop where
  back : s.place = 𝓖.near ∧ s.back = 𝓖.near ∨ s.place = 𝓖.far ∧ s.back = 𝓖.far ∨
    s.place < 𝓖.n ∧ s.back < 𝓖.n ∧ 𝓖.level s.back = 𝓖.level s.place
  ahead : s.place = 𝓖.near ∧ s.ahead = 𝓖.near ∨ s.place = 𝓖.far ∧ s.ahead = 𝓖.far ∨
    s.place < 𝓖.n ∧ s.ahead < 𝓖.n ∧ 𝓖.level s.ahead = 𝓖.level s.place
  still : s.back = s.place ∨ s.hold = 2
  calm : s.ahead = s.place ∨ s.hold = 0
  runs : ∀ r ∈ s.runs, 𝓖.LegOk s r.arcs (D r.next)

end Grid

namespace Plan
variable (D : Plan)

/-- The runs `w` lead from the door `s` to the far side `z`. -/
def Goes (z : Nat) : Nat → List Leg → Prop
  | s, [] => (D s).place = z
  | s, r :: w => r ∈ (D s).runs ∧ Goes z r.next w

/-- The gap that the run between two doors is for the other part. -/
def gap (s t : Nat) : Gap := ⟨(D s).place, (D s).back, (D t).place, (D t).ahead⟩

mutual
/-- The part to which the first run belongs. -/
def own : List Leg → List Arc
  | [] => []
  | r :: w => r.arcs ++ other w
/-- The other part. -/
def other : List Leg → List Arc
  | [] => []
  | _ :: w => own w
end

mutual
/-- The gaps and arcs of the part for which the first run is a gap. -/
def between (𝓖 : Grid) : Nat → List Leg → Gap × Rest
  | s, [] => (⟨(D s).place, (D s).back, 𝓖.far, 𝓖.far⟩, [])
  | s, r :: w => (D.gap s r.next, along 𝓖 r.next w)
/-- The arcs of the part to which the first run belongs, each with the gap behind it. -/
def along (𝓖 : Grid) : Nat → List Leg → Rest
  | _, [] => []
  | _, r :: w => 𝓖.joint r.arcs (between 𝓖 r.next w).1 (between 𝓖 r.next w).2
end

/-- The edges that the runs of a walk keep quiet are in `B`. -/
def Quiet (𝓖 : Grid) (B : List Nat) : Nat → List Leg → Prop
  | _, [] => True
  | s, r :: w => (∀ a ∈ 𝓖.arcs, 𝓖.free (D.gap s r.next) a = false → a.edge ∈ B) ∧ Quiet 𝓖 B r.next w

end Plan

namespace Grid
variable {𝓖 : Grid} {D : Plan}

theorem joint_fst (l : List Arc) (g : Gap) (rest : Rest) : (𝓖.joint l g rest).map Prod.fst = l ++ rest.map Prod.fst := by
  induction l with
  | nil => rfl
  | cons e l ih =>
    cases l with
    | nil => rfl
    | cons e' l => rw [joint, List.map_cons, ih]; rfl

mutual
theorem along_fst (s : Nat) (w : List Leg) : (D.along 𝓖 s w).map Prod.fst = Plan.own w := by
  cases w with
  | nil => rfl
  | cons r w => rw [Plan.along, joint_fst, between_fst, Plan.own]
theorem between_fst (s : Nat) (w : List Leg) : (D.between 𝓖 s w).2.map Prod.fst = Plan.other w := by
  cases w with
  | nil => rfl
  | cons r w => rw [Plan.between, along_fst, Plan.other]
end

/-! ## Distances along a run -/

theorem need_self (x : Nat) : 𝓖.need x x = 0 := by
  rw [need]
  by_cases h : x = 𝓖.near
  · rw [if_pos (Or.inl h)]
  · by_cases h' : x = 𝓖.far
    · rw [if_pos (Or.inr h')]
    · rw [if_neg (by simp [h, h']), if_neg (by simp [h, h']), Pos.need_self]

/-- The triangle inequality, if the way passes a side only at its ends. -/
theorem need_via {x y z : Nat} (hn : y = 𝓖.near → x = 𝓖.near) (hf : y = 𝓖.far → z = 𝓖.far) :
    𝓖.need x z ≤ 𝓖.need x y + 𝓖.need y z := by
  have t := Pos.need_triangle (𝓖.pos x) (𝓖.pos y) (𝓖.pos z)
  have nf := near_ne_far (𝓖 := 𝓖)
  simp only [need]
  by_cases a : x = 𝓖.near <;> by_cases b : z = 𝓖.far <;> by_cases c : x = 𝓖.far <;> by_cases d : z = 𝓖.near <;>
    by_cases e : y = 𝓖.near <;> by_cases f : y = 𝓖.far <;> simp_all <;> omega

namespace Ok
variable (ok : 𝓖.Ok)
include ok

theorem ends_ne {a : Arc} (h : a ∈ 𝓖.arcs) : a.tail ≠ 𝓖.far ∧ a.head ≠ 𝓖.near := by
  rcases (ok.arc h).1 with ⟨t, h, _⟩ | ⟨t, h, _⟩ | ⟨t, h, _⟩ | ⟨t, h, _, _⟩ <;> simp only [near, far] at * <;> omega

theorem need_arc {g : Arc} (hg : g ∈ 𝓖.arcs) (ht : g.tail < 𝓖.n) (hh : g.head < 𝓖.n) :
    (𝓖.pos g.tail).need (𝓖.pos g.head) = if 𝓖.rises g then 0 else 1 := by
  have l : 𝓖.rises g = !decide ((𝓖.pos g.tail).l = (𝓖.pos g.head).l) := by
    rw [rises, level_inner ht, level_inner hh]; rfl
  rcases (ok.arc hg).1 with ⟨t, _, _⟩ | ⟨_, t, _⟩ | ⟨_, _, s⟩ | ⟨_, _, s, _⟩
  · simp only [near] at t; omega
  · simp only [far] at t; omega
  · rw [if_pos (by rw [l]; simp [s.1])]; exact s.need
  · rw [if_neg (by rw [l]; simp [s.1])]; exact s.need

theorem need_one {a : Arc} (h : a ∈ 𝓖.arcs) : 𝓖.need a.tail a.head = 𝓖.flats [a] := by
  have e : 𝓖.flats [a] = if 𝓖.rises a then 0 else 1 := by cases r : 𝓖.rises a <;> simp [flats, r]
  rw [e]
  rcases (ok.arc h).1 with ⟨t, hd, l⟩ | ⟨t, hd, l⟩ | ⟨t, hd, s⟩ | ⟨t, hd, s, _⟩
  · rcases ok.levels h with ⟨r, _⟩ | ⟨_, r⟩
    · rw [r, t, need_near]; rfl
    · rw [t, level_near, level_inner hd] at r; omega
  · rcases ok.levels h with ⟨r, _⟩ | ⟨_, r⟩
    · rw [r, hd, need_far]; rfl
    · rw [hd, level_far, level_inner t] at r; omega
  · rw [need_inner t hd, ok.need_arc h t hd]
  · rw [need_inner t hd, ok.need_arc h t hd]

omit ok in
theorem flats_cons (a : Arc) (l : List Arc) : 𝓖.flats (a :: l) = 𝓖.flats [a] + 𝓖.flats l := by
  simp only [flats, List.countP_cons, List.countP_nil]; omega

omit ok in
theorem flats_append (l m : List Arc) : 𝓖.flats (l ++ m) = 𝓖.flats l + 𝓖.flats m := by simp [flats]

omit ok in
theorem path_append {l m : List Arc} {x z : Nat} : 𝓖.Path x (l ++ m) z ↔ ∃ y, 𝓖.Path x l y ∧ 𝓖.Path y m z := by
  induction l generalizing x with
  | nil => simp [Path]
  | cons a l ih => simp only [List.cons_append, Path, ih]; grind

/-- The end of a path is no side, unless the path is empty or the last arc leads there. -/
theorem path_ends {l : List Arc} {x z : Nat} (p : 𝓖.Path x l z) : (z = 𝓖.near → l = [] ∧ x = z) ∧ (x = 𝓖.far → l = [] ∧ x = z) := by
  induction l generalizing x with
  | nil => exact ⟨fun _ => ⟨rfl, p⟩, fun _ => ⟨rfl, p⟩⟩
  | cons a l ih =>
    obtain ⟨ha, t, p⟩ := p
    have e := ok.ends_ne ha
    refine ⟨fun h => ?_, fun h => absurd (t.trans h) e.1⟩
    have := (ih p).1 h
    exact absurd (this.2.trans h) e.2

/-- A path has a sideways arc for each one that is needed. -/
theorem path_need {l : List Arc} {x z : Nat} (p : 𝓖.Path x l z) : 𝓖.need x z ≤ 𝓖.flats l := by
  induction l generalizing x with
  | nil => rw [show x = z from p, need_self]; exact Nat.zero_le _
  | cons a l ih =>
    obtain ⟨ha, rfl, p⟩ := p
    have e := ok.ends_ne ha
    have := ih p
    have := ok.need_one ha
    have := need_via (𝓖 := 𝓖) (x := a.tail) (y := a.head) (z := z) (fun h => absurd h e.2) (fun h => by
      have := (ok.path_ends p).2 h; exact this.2.symm.trans h)
    rw [flats_cons]; omega

/-- **What is close to a part of a run is close to the run.** -/
theorem close {x z x' z' p q c : Nat} {l m : List Arc} (hp : 𝓖.Path x l p) (hq : 𝓖.Path q m z) (hc : c ≤ 1)
    (few : 𝓖.flats l + 𝓖.flats m + c ≤ 𝓖.need x z) {a : Arc} (ha : a ∈ 𝓖.arcs)
    (le : 𝓖.need p a.tail + 𝓖.need a.head q ≤ c + 𝓖.lift a) : 𝓖.free ⟨x, x', z, z'⟩ a = false := by
  have e := ok.ends_ne ha
  have la : 𝓖.lift a ≤ 1 := by rw [lift]; split <;> omega
  have pf : p ≠ 𝓖.far := by
    rintro rfl
    have : 𝓖.need 𝓖.far a.tail = 1000000 := by
      rw [Grid.need, if_neg (by simp [near_ne_far.symm, e.1]), if_pos (Or.inl rfl)]
    omega
  have qn : q ≠ 𝓖.near := by
    rintro rfl
    have : 𝓖.need a.head 𝓖.near = 1000000 := by
      rw [Grid.need, if_neg (by simp [near_ne_far, e.2]), if_pos (Or.inr rfl)]
    omega
  have one := need_via (𝓖 := 𝓖) (x := x) (y := p) (z := a.tail) (fun h => by
    have := (ok.path_ends hp).1 h; exact this.2.trans h) (fun h => absurd h pf)
  have two := need_via (𝓖 := 𝓖) (x := a.head) (y := q) (z := z) (fun h => absurd h qn) (fun h => by
    have := (ok.path_ends hq).2 h; exact this.2.symm.trans h)
  have := ok.path_need hp
  have := ok.path_need hq
  refine decide_eq_false (Nat.not_lt.2 ?_)
  simp only [gapNeed, toTail, fromHead]
  omega

/-! ## The gaps and steps of a walk -/

theorem level_step {a : Arc} (h : a ∈ 𝓖.arcs) : 𝓖.level a.tail ≤ 𝓖.level a.head := by
  rcases ok.levels h with ⟨_, l⟩ | ⟨_, l⟩ <;> omega

theorem path_level {l : List Arc} {x z : Nat} (p : 𝓖.Path x l z) : 𝓖.level x ≤ 𝓖.level z := by
  induction l generalizing x with
  | nil => rw [show x = z from p]; exact Nat.le_refl _
  | cons a l ih => obtain ⟨ha, rfl, p⟩ := p; exact Nat.le_trans (ok.level_step ha) (ih p)

theorem rear_front {a : Arc} (h : a ∈ 𝓖.arcs) :
    𝓖.level (𝓖.rear a) = 𝓖.level a.head ∧ 𝓖.level (𝓖.front' a) = 𝓖.level a.tail := by
  rw [rear, front']
  rcases ok.levels h with ⟨r, l⟩ | ⟨r, l⟩ <;> simp [r, l]

/-- The empty gap between two arcs of a run is a good one. -/
theorem mid_good {B : List Nat} {x z x' z' : Nat} {l m : List Arc} {a b : Arc} (pa : 𝓖.Path x (l ++ [a]) b.tail)
    (pb : 𝓖.Path b.tail (b :: m) z) (few : 𝓖.flats (l ++ [a]) + 𝓖.flats (b :: m) = 𝓖.need x z)
    (quiet : ∀ c ∈ 𝓖.arcs, 𝓖.free ⟨x, x', z, z'⟩ c = false → c.edge ∈ B) : 𝓖.GoodGap B (𝓖.mid a b) := by
  obtain ⟨y, pl, ha, rfl, e⟩ := path_append.1 pa
  have hb := pb.1
  have join : a.head = b.tail := e
  have ea := ok.ends_ne ha
  have eb := ok.ends_ne hb
  have inner : b.tail < 𝓖.n := by
    rcases mem_places.1 (ok.arc hb).2.1 with h | h
    · exact absurd (join.trans h) ea.2
    · exact h
  have la := ok.rear_front ha
  have lb := ok.rear_front hb
  have ra : 𝓖.rear a < 𝓖.n := by
    rw [rear]
    split
    · omega
    · rename_i r
      rcases (ok.arc ha).1 with ⟨t, h, l⟩ | ⟨t, h, l⟩ | ⟨t, h, s⟩ | ⟨t, h, s, _⟩
      · refine absurd ?_ r; rw [rises, t, level_near, level_inner h, l]; rfl
      all_goals exact t
  have rb : 𝓖.front' b < 𝓖.n := by
    rw [front']
    split
    · omega
    · rename_i r
      rcases (ok.arc hb).1 with ⟨t, h, l⟩ | ⟨t, h, l⟩ | ⟨t, h, s⟩ | ⟨t, h, s, _⟩
      · omega
      · refine absurd ?_ r; rw [rises, h, level_far, level_inner t]; simp; omega
      all_goals exact h
  refine ⟨Or.inr (Or.inr ⟨by show a.head < _; omega, ra, la.1⟩), Or.inr (Or.inr ⟨inner, rb, lb.2⟩), ?_, ?_, ?_, ?_⟩
  · show 𝓖.level a.head ≤ 𝓖.level b.tail; rw [join]; exact Nat.le_refl _
  · show 𝓖.need a.head b.tail ≤ 1; rw [join, need_self]; omega
  · intro _ _ _ _; show 𝓖.need a.head b.tail ≤ _; rw [join, need_self]; exact Nat.zero_le _
  · intro p hp q hq c hc le
    have n0 : 𝓖.gapNeed (𝓖.mid a b) = 0 := by show 𝓖.need a.head b.tail = 0; rw [join, need_self]
    rw [n0] at le
    -- the two ends of the gap are places of the run
    have hp : ∃ l', 𝓖.Path x l' p ∧ 𝓖.flats l' ≤ 𝓖.flats (l ++ [a]) := by
      rcases Gap.mem_ends.1 hp with h | h
      · exact ⟨_, h.trans join ▸ pa, Nat.le_refl _⟩
      · simp only [mid, rear] at h
        split at h
        · exact ⟨_, h.trans join ▸ pa, Nat.le_refl _⟩
        · exact ⟨l, h ▸ pl, by rw [flats_append]; omega⟩
    have hq : ∃ m', 𝓖.Path q m' z ∧ 𝓖.flats m' ≤ 𝓖.flats (b :: m) := by
      rcases Gap.mem_ends.1 hq with h | h
      · exact ⟨_, h ▸ pb, Nat.le_refl _⟩
      · simp only [mid, front'] at h
        split at h
        · exact ⟨_, h ▸ pb, Nat.le_refl _⟩
        · exact ⟨m, h ▸ pb.2.2, by rw [flats_cons b m]; omega⟩
    obtain ⟨l', pl', fl⟩ := hp
    obtain ⟨m', pm', fm⟩ := hq
    exact quiet c hc (ok.close pl' pm' (Nat.zero_le _) (by omega) hc le)

omit ok in
/-- The points of a step are enough if the run and the gaps beside it have at most one sideways arc together. -/
theorem points_of {f f' : Nat} {e : Arc} (few : f + 𝓖.flats [e] + f' ≤ 1) :
    𝓖.rises e = true ∧ f + f' ≤ 1 ∨ 𝓖.rises e = false ∧ f = 0 ∧ f' = 0 := by
  have : 𝓖.flats [e] = if 𝓖.rises e then 0 else 1 := by cases r : 𝓖.rises e <;> simp [flats, r]
  cases r : 𝓖.rises e <;> simp [r] at this ⊢ <;> omega

/-- **The steps of a run**: `l` is the rest of the run behind the arcs `pre`, `g` is the gap behind the run. -/
theorem joint_steps {B : List Nat} {x z x' z' : Nat} (quiet : ∀ c ∈ 𝓖.arcs, 𝓖.free ⟨x, x', z, z'⟩ c = false → c.edge ∈ B)
    {g : Gap} {rest : Rest} (steps : Meter.Steps (𝓖.GoodGap B) (𝓖.GoodStep B) g rest) (start : g.start = z) {l pre : List Arc}
    {y : Nat} {g₀ : Gap} (some : l ≠ []) (pp : 𝓖.Path x pre y) (pl : 𝓖.Path y l z) (few : 𝓖.flats pre + 𝓖.flats l = 𝓖.need x z)
    (good : 𝓖.GoodGap B g₀) (stop : g₀.stop = y) (one : 𝓖.gapNeed g₀ + 𝓖.flats l + 𝓖.gapNeed g ≤ 1) :
    Meter.Steps (𝓖.GoodGap B) (𝓖.GoodStep B) g₀ (𝓖.joint l g rest) := by
  induction l generalizing pre y g₀ with
  | nil => exact absurd rfl some
  | cons e l ih =>
    obtain ⟨he, rfl, pl⟩ := pl
    have fc := flats_cons (𝓖 := 𝓖) e l
    have ne := ok.need_one he
    have f1 : 𝓖.flats [e] ≤ 1 := by omega
    have pe : 𝓖.Path x (pre ++ [e]) e.head := path_append.2 ⟨_, pp, he, rfl, rfl⟩
    have near (c : Arc) (hc : c ∈ 𝓖.arcs) (le : 𝓖.need e.tail c.tail + 𝓖.need c.head e.head ≤ 𝓖.need e.tail e.head + 𝓖.lift c) :
        c.edge ∈ B := quiet c hc (ok.close pp pl (c := 𝓖.flats [e]) f1 (by omega) hc (by omega))
    have own : e.edge ∈ B := near e he (by rw [need_self, need_self]; omega)
    cases l with
    | nil =>
      have h : e.head = z := pl
      have good' : 𝓖.GoodGap B g := by cases rest with | nil => exact steps | cons s rest => exact steps.1
      exact ⟨good, ⟨he, own, stop, start.trans h.symm, good', points_of (by omega), near⟩, steps⟩
    | cons e' l =>
      have t : e'.tail = e.head := pl.2.1
      have fm : 𝓖.gapNeed (𝓖.mid e e') = 0 := by show 𝓖.need e.head e'.tail = 0; rw [t, need_self]
      have fa := flats_append (𝓖 := 𝓖) pre [e]
      have m := ok.mid_good (t ▸ pe) (t.symm ▸ pl) (by omega) quiet
      exact ⟨good, ⟨he, own, stop, rfl, m, points_of (by omega), near⟩,
        ih (by simp) pe pl (by omega) m t (by omega)⟩

theorem side_quiet {B : List Nat} {g : Gap} {x : Nat} (hx : x = 𝓖.near ∨ x = 𝓖.far) (h : g = ⟨x, x, x, x⟩) : 𝓖.GoodGap B g := by
  subst h
  refine ⟨?_, ?_, Nat.le_refl _, by simp [gapNeed, need_self], fun _ _ _ _ => by simp [gapNeed, need_self], fun p hp q hq a ha le => ?_⟩
  · rcases hx with rfl | rfl <;> simp
  · rcases hx with rfl | rfl <;> simp
  · have hp : p = x := by simpa [Gap.starts, Gap.ends] using hp
    have hq : q = x := by simpa [Gap.stops, Gap.ends] using hq
    have e := ok.ends_ne ha
    have la : 𝓖.lift a ≤ 1 := by rw [lift]; split <;> omega
    rw [show 𝓖.gapNeed ⟨x, x, x, x⟩ = 0 from need_self _, hp, hq] at le
    rcases hx with rfl | rfl
    · have : 𝓖.need a.head 𝓖.near = 1000000 := by
        rw [Grid.need, if_neg (by simp [near_ne_far, e.2]), if_pos (Or.inr rfl)]
      omega
    · have : 𝓖.need 𝓖.far a.tail = 1000000 := by
        rw [Grid.need, if_neg (by simp [near_ne_far.symm, e.1]), if_pos (Or.inl rfl)]
      omega

/-- The gap that a run is for the other part is a good one. -/
theorem gap_good {B : List Nat} {s t : Nat} (ds : 𝓖.DoorOk D (D s)) (dt : 𝓖.DoorOk D (D t)) {l : List Arc}
    (r : 𝓖.LegOk (D s) l (D t)) (quiet : ∀ a ∈ 𝓖.arcs, 𝓖.free (D.gap s t) a = false → a.edge ∈ B) : 𝓖.GoodGap B (D.gap s t) where
  start := ds.back
  stop := dt.ahead
  up := ok.path_level r.path
  need := by show 𝓖.need (D s).place (D t).place ≤ 1; rw [r.need]; rcases r.hold with h | h <;> omega
  turn p hp q hq := by
    show 𝓖.need (D s).place (D t).place ≤ _
    rcases r.hold with ⟨h, _⟩ | ⟨h, hs, ht⟩
    · rw [r.need, h]; exact Nat.zero_le _
    · have a : p = (D s).place := by
        rcases Gap.mem_ends.1 hp with h | h
        · exact h
        · rcases ds.still with e | e
          · exact h.trans e
          · omega
      have b : q = (D t).place := by
        rcases Gap.mem_ends.1 hq with h | h
        · exact h
        · rcases dt.calm with e | e
          · exact h.trans e
          · omega
      rw [a, b]; exact Nat.le_refl _
  quiet p hp q hq a ha le := by
    refine quiet a ha (decide_eq_false (Nat.not_lt.2 (Nat.le_trans (Nat.add_le_add ?_ ?_) le)))
    · rcases Gap.mem_ends.1 hp with rfl | rfl
      · exact Nat.min_le_left _ _
      · exact Nat.min_le_right _ _
    · rcases Gap.mem_ends.1 hq with rfl | rfl
      · exact Nat.min_le_left _ _
      · exact Nat.min_le_right _ _

omit ok in
/-- The next gap needs a sideways arc only behind a door that allows one. -/
theorem _root_.LerProof.Grid.next_need (doors : ∀ s, 𝓖.DoorOk D (D s)) {s : Nat} {w : List Leg} (go : D.Goes 𝓖.far s w) :
    𝓖.gapNeed (D.between 𝓖 s w).1 = 0 ∨ (D s).hold = 0 ∧ 𝓖.gapNeed (D.between 𝓖 s w).1 = 1 := by
  cases w with
  | nil => left; exact need_far _
  | cons r w =>
    have h := (doors s).runs r go.1
    have n : 𝓖.gapNeed (D.gap s r.next) = 𝓖.flats r.arcs := h.need
    show 𝓖.gapNeed (D.gap s r.next) = 0 ∨ _ ∧ 𝓖.gapNeed (D.gap s r.next) = 1
    rcases h.hold with ⟨a, _⟩ | ⟨a, b, _⟩
    · left; omega
    · right; exact ⟨b, by omega⟩

mutual
/-- **The gaps and steps of the part for which the first run is a gap.** -/
theorem between_steps (doors : ∀ s, 𝓖.DoorOk D (D s)) {B : List Nat} {s : Nat} {w : List Leg} (go : D.Goes 𝓖.far s w)
    (quiet : D.Quiet 𝓖 B s w) :
    Meter.Steps (𝓖.GoodGap B) (𝓖.GoodStep B) (D.between 𝓖 s w).1 (D.between 𝓖 s w).2 := by
  cases w with
  | nil =>
    have p : (D s).place = 𝓖.far := go
    refine ok.side_quiet (Or.inr rfl) ?_
    rcases (doors s).back with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩
    · exact absurd (h.symm.trans p) near_ne_far
    · simp [Plan.between, p, h]
    · rw [p] at h; simp only [far] at h; omega
  | cons r w =>
    have h := (doors s).runs r go.1
    exact along_steps doors go.2 (ok.gap_good (doors s) (doors _) h quiet.1) rfl (by
      have n : 𝓖.gapNeed (D.gap s r.next) = 𝓖.flats r.arcs := h.need
      show 𝓖.gapNeed (D.gap s r.next) = 0 ∨ _ ∧ 𝓖.gapNeed (D.gap s r.next) = 1
      rcases h.hold with ⟨a, _⟩ | ⟨a, _, b⟩
      · left; omega
      · right; exact ⟨b, by omega⟩) quiet.2
/-- **The gaps and steps of the part to which the first run belongs**, behind the gap `g₀`. -/
theorem along_steps (doors : ∀ s, 𝓖.DoorOk D (D s)) {B : List Nat} {s : Nat} {w : List Leg} (go : D.Goes 𝓖.far s w) {g₀ : Gap}
    (good : 𝓖.GoodGap B g₀) (stop : g₀.stop = (D s).place)
    (hold : 𝓖.gapNeed g₀ = 0 ∨ (D s).hold = 2 ∧ 𝓖.gapNeed g₀ = 1) (quiet : D.Quiet 𝓖 B s w) :
    Meter.Steps (𝓖.GoodGap B) (𝓖.GoodStep B) g₀ (D.along 𝓖 s w) := by
  cases w with
  | nil => exact good
  | cons r w =>
    have h := (doors s).runs r go.1
    have next := next_need doors go.2
    have start : (D.between 𝓖 r.next w).1.start = (D r.next).place := by cases w <;> rfl
    exact ok.joint_steps quiet.1 (between_steps doors go.2 quiet.2) start h.some (pre := []) rfl h.path (by
      rw [h.need]; simp [flats]) good stop (by rcases h.hold with ⟨a, b⟩ | ⟨a, b, c⟩ <;> omega)
end
/-! ## The parts are what the rule needs -/

omit ok in
theorem joint_fits {l : List Arc} {y z : Nat} {g₀ g : Gap} {rest : Rest} (some : l ≠ []) (pl : 𝓖.Path y l z) (stop : g₀.stop = y)
    (ahead : ∀ e, l.head? = Option.some e → g₀.ahead = 𝓖.front' e) (start : g.start = z)
    (back : ∀ e, l.getLast? = Option.some e → g.back = 𝓖.rear e) (flat : ∀ e ∈ l, e.turn ∈ 𝓖.arcs → 𝓖.rises e = false)
    (fits : 𝓖.rule.Fits g rest) : 𝓖.rule.Fits g₀ (𝓖.joint l g rest) := by
  induction l generalizing y g₀ with
  | nil => exact absurd rfl some
  | cons e l ih =>
    obtain ⟨he, t, pl⟩ := pl
    have f (h : e.turn ∈ 𝓖.rule.arcs) : 𝓖.front' e = e.head ∧ 𝓖.rear e = e.tail := by
      have := flat e (by simp) h
      rw [front', rear, this]; exact ⟨rfl, rfl⟩
    have first : g₀.stop = e.tail ∧ (e.turn ∈ 𝓖.rule.arcs → g₀.ahead = e.head) :=
      ⟨stop.trans t.symm, fun h => (ahead e rfl).trans (f h).1⟩
    cases l with
    | nil => exact ⟨first, ⟨start.trans (show e.head = z from pl).symm, fun h => (back e rfl).trans (f h).2⟩, fits⟩
    | cons e' l =>
      refine ⟨first, ⟨rfl, fun h => (f h).2⟩, ih (by simp) pl pl.2.1 (fun a h => ?_) (fun a h => back a ?_) fun a h => flat a (by simp [h])⟩
      · rw [List.head?_cons, Option.some.injEq] at h; rw [← h]; rfl
      · rw [List.getLast?_cons_cons]; exact h

omit ok in
theorem path_arcs {l : List Arc} {x z : Nat} (p : 𝓖.Path x l z) : ∀ a ∈ l, a ∈ 𝓖.arcs := by
  induction l generalizing x with
  | nil => simp
  | cons a l ih => intro b hb; rcases List.mem_cons.1 hb with rfl | hb; exact p.1; exact ih p.2.2 b hb

set_option linter.unusedSectionVars false in
mutual
theorem between_fits (doors : ∀ s, 𝓖.DoorOk D (D s)) {s : Nat} {w : List Leg} (go : D.Goes 𝓖.far s w) :
    𝓖.rule.Fits (D.between 𝓖 s w).1 (D.between 𝓖 s w).2 := by
  cases w with
  | nil => exact ⟨rfl, rfl⟩
  | cons r w => exact along_fits doors go.2 rfl rfl
theorem along_fits (doors : ∀ s, 𝓖.DoorOk D (D s)) {s : Nat} {w : List Leg} (go : D.Goes 𝓖.far s w) {g₀ : Gap}
    (stop : g₀.stop = (D s).place) (ahead : g₀.ahead = (D s).ahead) : 𝓖.rule.Fits g₀ (D.along 𝓖 s w) := by
  cases w with
  | nil =>
    have p : (D s).place = 𝓖.far := go
    refine ⟨stop.trans p, ahead.trans ?_⟩
    rcases (doors s).ahead with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩
    · exact absurd (h.symm.trans p) near_ne_far
    · exact h
    · rw [p] at h; simp only [far] at h; omega
  | cons r w =>
    have h := (doors s).runs r go.1
    have start : (D.between 𝓖 r.next w).1.start = (D r.next).place := by cases w <;> rfl
    have back : (D.between 𝓖 r.next w).1.back = (D r.next).back := by cases w <;> rfl
    exact joint_fits h.some h.path stop (fun e he => ahead.trans (h.ahead e he)) start (fun e he => back.trans (h.back e he))
      (fun e he t => ok.turn (path_arcs h.path e he) t) (between_fits doors go.2)
end

omit ok in
/-- **To leave arcs of a part out gains nothing.** -/
theorem tight {B : List Nat} {g : Gap} {rest : Rest} (fits : 𝓖.rule.Fits g rest) (from_near : g.start = 𝓖.near)
    (steps : Meter.Steps (𝓖.GoodGap B) (𝓖.GoodStep B) g rest) : 𝓖.rule.Tight (rest.map Prod.fst) := by
  have u : (0 : Int) < unit := by decide
  -- the gap where a window starts
  have go (h : Nat) (R' : List Arc) : ∀ (P P₀ : List Arc) (g : Gap) (rest : Rest), 𝓖.rule.Fits g rest →
      Meter.Steps (𝓖.GoodGap B) (𝓖.GoodStep B) g rest → rest.map Prod.fst = P ++ R' → 𝓖.rule.Outs 𝓖.near (P₀ ++ P) h →
      (P = [] → h ∈ g.starts ∧ Rule.out 𝓖.near P₀ = g.start) → ∃ g' rest', 𝓖.rule.Fits g' rest' ∧
        Meter.Steps (𝓖.GoodGap B) (𝓖.GoodStep B) g' rest' ∧ rest'.map Prod.fst = R' ∧ h ∈ g'.starts ∧
        Rule.out 𝓖.near (P₀ ++ P) = g'.start := by
    intro P
    induction P with
    | nil => intro P₀ g rest fits steps e _ s; exact ⟨g, rest, fits, steps, e, (s rfl).1, by rw [List.append_nil]; exact (s rfl).2⟩
    | cons a P ih =>
      intro P₀ g rest fits steps e outs _
      cases rest with
      | nil => simp at e
      | cons s rest =>
        obtain ⟨e', g'⟩ := s
        obtain ⟨_, ⟨h', b'⟩, fits'⟩ := fits
        simp only [List.map_cons, List.cons_append, List.cons.injEq] at e
        obtain ⟨rfl, e⟩ := e
        obtain ⟨g'', rest'', x⟩ := ih (P₀ ++ [e']) g' rest fits' steps.2.2 e (by simpa using outs) fun p => by
          subst p
          have o : Rule.out 𝓖.near (P₀ ++ [e']) = e'.head := Rule.out_snoc _ _ _
          refine ⟨?_, o.trans h'.symm⟩
          rcases outs with e | ⟨b, hb, turn, e⟩
          · exact Gap.mem_ends.2 (Or.inl (by rw [e, o, h']))
          · simp only [List.getLast?_append, List.getLast?_singleton, Option.some_or, Option.some.injEq] at hb
            subst hb
            exact Gap.mem_ends.2 (Or.inr (by rw [e, b' turn]))
        exact ⟨g'', rest'', by simpa using x⟩
  have start (P R' : List Arc) (h : Nat) (e : rest.map Prod.fst = P ++ R') (outs : 𝓖.rule.Outs 𝓖.near P h) :
      ∃ g' rest', 𝓖.rule.Fits g' rest' ∧ Meter.Steps (𝓖.GoodGap B) (𝓖.GoodStep B) g' rest' ∧ rest'.map Prod.fst = R' ∧
        h ∈ g'.starts ∧ Rule.out 𝓖.near P = g'.start := by
    refine go h R' P [] g rest fits steps e outs fun p => ⟨?_, from_near.symm⟩
    subst p
    rcases outs with e | ⟨a, ha, _⟩
    · exact Gap.mem_ends.2 (Or.inl (by rw [e, from_near]; rfl))
    · simp at ha
  have enough {e : Arc} {f f' : Nat} {p x t : Int} (points : 𝓖.rises e = true ∧ f + f' ≤ 1 ∨ 𝓖.rises e = false ∧ f = 0 ∧ f' = 0)
      (hp : p = if 𝓖.rises e then 8 else 1) (hx : unit * p ≤ x) (ht : -(unit * (6 * (f' : Int))) ≤ t) :
      unit ≤ x - unit * (6 * (f : Int)) + t := by
    have c (f : Nat) (h : f ≤ 1) : unit * (6 * (f : Int)) = if f = 0 then 0 else 6 * unit := by
      rcases (show f = 0 ∨ f = 1 by omega) with rfl | rfl <;> simp <;> omega
    rcases points with ⟨r, h⟩ | ⟨r, rfl, rfl⟩ <;> rw [hp, r] at hx
    · rw [c f' (by omega)] at ht
      rw [c f (by omega)]
      simp at hx
      split at ht <;> split <;> omega
    · simp at hx ht ⊢; omega
  have good {g : Gap} {rest : Rest} (steps : Meter.Steps (𝓖.GoodGap B) (𝓖.GoodStep B) g rest) : 𝓖.GoodGap B g := by
    cases rest with | nil => exact steps | cons s rest => exact steps.1
  constructor
  · intro P M Q e some h z outs ins
    rw [List.append_assoc] at e
    obtain ⟨g', rest', fits', steps', e', _, o⟩ := start P (M ++ Q) h e outs
    have positive : ∀ (M : List Arc) (g : Gap) (rest : Rest), M ≠ [] → 𝓖.rule.Fits g rest →
        Meter.Steps (𝓖.GoodGap B) (𝓖.GoodStep B) g rest → rest.map Prod.fst = M ++ Q →
        unit ≤ 𝓖.rule.span g.start M (Rule.into 𝓖.far Q) := by
      intro M
      induction M with
      | nil => intro _ _ h; exact absurd rfl h
      | cons a M ih =>
        intro g rest _ fits steps e
        cases rest with
        | nil => simp at e
        | cons s rest =>
          obtain ⟨a', g'⟩ := s
          obtain ⟨⟨t, _⟩, ⟨h', _⟩, fits'⟩ := fits
          simp only [List.map_cons, List.cons_append, List.cons.injEq] at e
          obtain ⟨rfl, e⟩ := e
          have st := steps.2.1
          have gg := gain_ge (𝓖 := 𝓖) a'
          have l1 : 𝓖.rule.loss g.start a'.tail = unit * (6 * 𝓖.gapNeed g) := by rw [← gapLoss_eq, Rule.gapLoss, t]
          have p1 : 𝓖.pts a' = if 𝓖.rises a' then 8 else 1 := rfl
          simp only [Rule.span, l1]
          by_cases m : M = []
          · subst m
            obtain ⟨_, into⟩ := Rule.into_fits fits' (Or.inl rfl)
            rw [e, List.nil_append] at into
            have l2 : 𝓖.rule.loss a'.head (Rule.into 𝓖.far Q) = unit * (6 * 𝓖.gapNeed g') := by
              rw [← gapLoss_eq, Rule.gapLoss, h']; exact congrArg _ into
            simp only [Rule.span, l2]
            exact enough st.points p1 gg (by omega)
          · have := ih g' rest m fits' steps.2.2 e
            rw [h'] at this
            have := enough st.points p1 gg (t := 𝓖.rule.span a'.head M (Rule.into 𝓖.far Q) - unit) (by
              have : 0 ≤ unit * (6 * (𝓖.gapNeed g' : Int)) := Int.mul_nonneg (by decide) (by omega)
              omega)
            omega
    have p := positive M g' rest' some fits' steps' e'
    show -(6 * unit * (𝓖.need h z : Int)) < 𝓖.rule.span (Rule.out 𝓖.near P) M (Rule.into 𝓖.far Q)
    rw [o]
    have : 0 ≤ 6 * unit * (𝓖.need h z : Int) := Int.mul_nonneg (by decide) (by omega)
    omega
  · intro P Q e h z outs ins
    obtain ⟨g', rest', fits', steps', e', hh, o⟩ := start P Q h e outs
    obtain ⟨hz, i⟩ := Rule.into_fits fits' (z := z) (by rw [e']; exact ins)
    rw [e'] at i
    show 𝓖.rule.loss (Rule.out 𝓖.near P) (Rule.into 𝓖.rule.far Q) ≤ 6 * unit * _
    rw [o, i]
    exact Int.mul_le_mul_of_nonneg_left (by have := (good steps').turn h hh z hz; simp only [gapNeed] at this; omega) (by decide)
/-! ## The order of the arcs -/

theorem path_up {l : List Arc} {x z : Nat} (p : 𝓖.Path x l z) : 𝓖.level z = 𝓖.level x + 𝓖.ups l := by
  induction l generalizing x with
  | nil => rw [show x = z from p]; rfl
  | cons a l ih =>
    obtain ⟨ha, rfl, p⟩ := p
    have := ih p
    rcases ok.levels ha with ⟨r, l⟩ | ⟨r, l⟩ <;> simp [ups, r] at * <;> omega

/-- The arcs of a path with at most one sideways arc are in order. -/
theorem path_order {l : List Arc} {x z : Nat} (p : 𝓖.Path x l z) (few : 𝓖.flats l ≤ 1) :
    l.Pairwise (fun a b => 𝓖.rule.rank a < 𝓖.rule.rank b) ∧
      ∀ a ∈ l, 2 * 𝓖.level x + 1 ≤ 𝓖.rule.rank a + 𝓖.flats l ∧ 𝓖.rule.rank a + 1 ≤ 2 * 𝓖.level z + 𝓖.flats l := by
  induction l generalizing x with
  | nil => simp
  | cons e l ih =>
    obtain ⟨he, rfl, p⟩ := p
    have fc := flats_cons (𝓖 := 𝓖) e l
    have fe : 𝓖.flats [e] = if 𝓖.rises e then 0 else 1 := by cases r : 𝓖.rises e <;> simp [flats, r]
    obtain ⟨order, bounds⟩ := ih p (by omega)
    have up := ok.path_level p
    have re : 𝓖.rule.rank e = 𝓖.level e.tail + 𝓖.level e.head := rfl
    have le := ok.levels he
    refine ⟨List.pairwise_cons.2 ⟨fun b hb => ?_, order⟩, fun a ha => ?_⟩
    · have := bounds b hb
      rcases le with ⟨r, l⟩ | ⟨r, l⟩ <;> rw [r] at fe <;> simp at fe <;> omega
    · rcases List.mem_cons.1 ha with rfl | ha
      · rcases le with ⟨r, l⟩ | ⟨r, l⟩ <;> rw [r] at fe <;> simp at fe <;> omega
      · have := bounds a ha
        rcases le with ⟨r, l⟩ | ⟨r, l⟩ <;> rw [r] at fe <;> simp at fe <;> omega

/-- **The arcs of a walk go forward.** -/
theorem walk_order (doors : ∀ s, 𝓖.DoorOk D (D s)) {s : Nat} {w : List Leg} (go : D.Goes 𝓖.far s w) :
    𝓖.rule.Seq (w.flatMap Leg.arcs) ∧
      ∀ a ∈ w.flatMap Leg.arcs, 2 * 𝓖.level (D s).place + (if (D s).hold = 0 then 0 else 1) ≤ 𝓖.rule.rank a := by
  induction w generalizing s with
  | nil => exact ⟨⟨by simp, by simp⟩, by simp⟩
  | cons r w ih =>
    have h := (doors s).runs r go.1
    obtain ⟨⟨mem, order⟩, low⟩ := ih go.2
    have f1 : 𝓖.flats r.arcs ≤ 1 := by rcases h.hold with ⟨a, _⟩ | ⟨a, _⟩ <;> omega
    obtain ⟨o, b⟩ := ok.path_order h.path f1
    have up := ok.path_up h.path
    have uf := ups_flats (𝓖 := 𝓖) r.arcs
    have len := List.length_pos_iff.2 h.some
    rw [List.flatMap_cons]
    refine ⟨⟨fun a ha => ?_, List.pairwise_append.2 ⟨o, order, fun a ha c hc => ?_⟩⟩, fun a ha => ?_⟩
    · rcases List.mem_append.1 ha with ha | ha
      · exact path_arcs h.path a ha
      · exact mem a ha
    · have := b a ha
      have := low c hc
      rcases h.hold with ⟨x, y⟩ | ⟨x, y, z⟩
      · omega
      · rw [z] at this; simp at this; omega
    · rcases List.mem_append.1 ha with ha | ha
      · have := b a ha
        rcases h.hold with ⟨x, y⟩ | ⟨x, y, z⟩
        · split <;> omega
        · rw [if_pos y]; omega
      · have := low a ha
        rcases h.hold with ⟨x, y⟩ | ⟨x, y, z⟩
        · split <;> omega
        · rw [if_pos y]; omega

omit ok in
mutual
theorem own_sub (w : List Leg) : (Plan.own w).Sublist (w.flatMap Leg.arcs) := by
  cases w with
  | nil => exact List.Sublist.slnil
  | cons r w => rw [Plan.own, List.flatMap_cons]; exact (List.Sublist.refl _).append (other_sub w)
theorem other_sub (w : List Leg) : (Plan.other w).Sublist (w.flatMap Leg.arcs) := by
  cases w with
  | nil => exact List.Sublist.slnil
  | cons r w => rw [Plan.other, List.flatMap_cons]; exact (own_sub w).trans (List.sublist_append_right _ _)
end

omit ok in
theorem parts_perm (w : List Leg) : (Plan.own w ++ Plan.other w).Perm (w.flatMap Leg.arcs) := by
  induction w with
  | nil => exact List.Perm.refl _
  | cons r w ih =>
    rw [Plan.own, Plan.other, List.flatMap_cons, List.append_assoc]
    exact List.Perm.append_left _ (List.perm_append_comm.trans ih)

/-- **Both parts of a walk are sequences of the rule, and no edge occurs twice.** -/
theorem parts_seq (doors : ∀ s, 𝓖.DoorOk D (D s)) {s : Nat} {w : List Leg} (go : D.Goes 𝓖.far s w) :
    𝓖.rule.Seq (Plan.own w) ∧ 𝓖.rule.Seq (Plan.other w) ∧ (edgesOf (Plan.own w) ++ edgesOf (Plan.other w)).Nodup := by
  obtain ⟨⟨mem, order⟩, _⟩ := ok.walk_order doors go
  refine ⟨⟨fun a ha => mem a ((own_sub w).subset ha), order.sublist (own_sub w)⟩,
    ⟨fun a ha => mem a ((other_sub w).subset ha), order.sublist (other_sub w)⟩, ?_⟩
  have := Rule.Seq.nodup ok.sound (G := w.flatMap Leg.arcs) ⟨mem, order⟩
  rw [← List.map_append]
  exact ((parts_perm w).map Arc.edge).nodup_iff.2 this

end Ok
end Grid
end LerProof
