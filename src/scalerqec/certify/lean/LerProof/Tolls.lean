import LerProof.Ledger
/-!
# The price of a walk, run by run

`Fares.meter` adds up the prices of all windows of a part.  A window that is open knows its first gap there.  Here it only knows if this
gap needs a sideways arc and if it starts at the near side: the rest is a factor (`Grid.after_first`).  What is lost is little, and only a
few numbers are left for each rest of a walk.  Single rivals keep their own numbers: the gaps that end at a door and those that start at
one are put into classes, and `Fees` has a price for each own run between two classes.

`Grid.ledger` is the table of these numbers, and `Grid.ledger_ok` says that they follow from each other as `Ledger.bound` needs it.
-/
namespace LerProof
open DecoderProof
namespace Grid
variable {𝓖 : Grid}

/-- The states of an open window: before its first own arc, where the first gap needs `f` sideways arcs; or with some points. -/
inductive Op
  | fresh (near : Bool) (f : Nat)
  | many (b : Nat)
  | side (b : Nat)
deriving DecidableEq, Repr

/-- Limits for two or more rivals, up to an inner place and up to the far side, without the powers of `r`. -/
structure Coarse where
  inner : Int → Rat
  outer : Int → Rat

structure Coarse.Ok (𝓒 : Coarse) (𝓟 : Fares) (𝓖 : Grid) : Prop where
  inner : ∀ b : Int, 1 ≤ b → ∀ j ≤ 𝓖.top, 𝓟.window false false 2 j b ≤ 𝓒.inner b * 𝓟.r ^ j
  outer : ∀ b : Int, 1 ≤ b → ∀ j ≤ 𝓖.top, 𝓟.window false true 2 j b ≤ 𝓒.outer b * 𝓟.r ^ j

/-- The points and the levels of an own arc. -/
def pt (up : Bool) : Int := if up then 8 else 1
def rise (up : Bool) : Nat := if up then 1 else 0

/-- What a state pays for the windows that stop in the gap `g` behind an own arc. -/
def Fares.shut (𝓟 : Fares) (𝓒 : Coarse) (𝓖 : Grid) (σ : Op) (up : Bool) (g : Gap) : Rat :=
  g.stops.length * match σ with
  | .fresh false f => (if g.stop = 𝓖.far then 𝓒.outer (pt up - 6 * (f + 𝓖.gapNeed g)) else 𝓒.inner (pt up - 6 * (f + 𝓖.gapNeed g)))
      * 𝓟.r ^ (rise up + 𝓖.gapLev g)
  | .fresh true f => 𝓟.window true (decide (g.stop = 𝓖.far)) 2 (𝓖.level g.stop) (pt up - 6 * (f + 𝓖.gapNeed g))
  | .many b => (if g.stop = 𝓖.far then 𝓟.outer (b + pt up - 6 * 𝓖.gapNeed g) else 𝓟.inner (b + pt up - 6 * 𝓖.gapNeed g))
      * 𝓟.r ^ (rise up + 𝓖.gapLev g)
  | .side b => 𝓟.window true (decide (g.stop = 𝓖.far)) 1 (𝓖.level g.stop) (b + pt up - 6 * 𝓖.gapNeed g)

/-- The states behind an own arc and the gap `g`. -/
def Fares.go (𝓟 : Fares) (𝓖 : Grid) (σ : Op) (up : Bool) (g : Gap) : List (Op × Rat) :=
  if g.stop = 𝓖.far then [] else match σ with
  | .fresh false f => [(.many (𝓟.floor (pt up - 6 * (f + 𝓖.gapNeed g)).toNat), 𝓟.r ^ (rise up + 𝓖.gapLev g))]
  | .fresh true f => [(.side (𝓟.floor (pt up - 6 * (f + 𝓖.gapNeed g)).toNat), 1)]
  | .many b => [(.many (𝓟.floor (b + pt up - 6 * 𝓖.gapNeed g).toNat), 𝓟.r ^ (rise up + 𝓖.gapLev g))]
  | .side b => [(.side (𝓟.floor (b + pt up - 6 * 𝓖.gapNeed g).toNat), 1)]

/-- What a state costs along the rest of a part. -/
def Fares.along (𝓟 : Fares) (𝓒 : Coarse) (𝓖 : Grid) : Rest → Op → Rat
  | [], _ => 0
  | (e, g) :: rest, σ => 𝓟.shut 𝓒 𝓖 σ (𝓖.rises e) g + rsum (𝓟.go 𝓖 σ (𝓖.rises e) g) fun t => t.2 * Fares.along 𝓟 𝓒 𝓖 rest t.1

/-- The factor of the first gap of a window. -/
def Fares.weight (𝓟 : Fares) (𝓖 : Grid) (g : Gap) : Rat := if g.start = 𝓖.near then 1 else g.starts.length * 𝓟.r ^ 𝓖.gapLev g

/-- What single rivals cost beside the next own arc. -/
def headFee (𝓖 : Grid) (π : Nat → Rat) (g : Gap) : Rest → Rat
  | [] => 0
  | (e, g') :: _ => 𝓖.single π g e g'

def startOp (𝓖 : Grid) (g : Gap) : Op := .fresh (decide (g.start = 𝓖.near)) (𝓖.gapNeed g)

/-- The windows that start behind the first arc. -/
def spent (𝓜 : Meter Open) : Rest → Rat
  | [] => 0
  | (_, g) :: rest => 𝓜.total g rest

variable {𝓟 : Fares} {𝓒 : Coarse} {π : Nat → Rat}

theorem total_eq (g : Gap) (rest : Rest) : (𝓟.meter 𝓖 π).total g rest =
    (𝓟.meter 𝓖 π).alone g + (𝓟.meter 𝓖 π).after rest (.first g) + spent (𝓟.meter 𝓖 π) rest := by
  cases rest with
  | nil => rw [Meter.total, Meter.after, spent, Rat.add_zero, Rat.add_zero]
  | cons s rest =>
    obtain ⟨e, g'⟩ := s
    rw [Meter.total, Meter.pay, show (𝓟.meter 𝓖 π).opens g = [(.first g, 1)] from rfl, rsum_cons, rsum_nil, Rat.one_mul, Rat.add_zero]
    rfl

/-- Behind the first own arc nothing is lost. -/
theorem after_more (rest : Rest) (b : Nat) : (𝓟.meter 𝓖 π).after rest (.many b) = 𝓟.along 𝓒 𝓖 rest (.many b) ∧
    (𝓟.meter 𝓖 π).after rest (.side b) = 𝓟.along 𝓒 𝓖 rest (.side b) := by
  induction rest generalizing b with
  | nil => exact ⟨rfl, rfl⟩
  | cons s rest ih =>
    obtain ⟨e, g⟩ := s
    refine ⟨?_, ?_⟩ <;> rw [Meter.after, Fares.along] <;> congr 1
    · rw [show (𝓟.meter 𝓖 π).next (.many b) e g = if g.stop = 𝓖.far then [] else
        [(.many (𝓟.floor (b + 𝓖.pts e - 6 * 𝓖.gapNeed g).toNat), 𝓟.r ^ (𝓖.lift e + 𝓖.gapLev g))] from rfl, Fares.go]
      split
      · rfl
      · rw [rsum_cons, rsum_cons, rsum_nil, rsum_nil, (ih _).1]; rfl
    · rw [show (𝓟.meter 𝓖 π).next (.side b) e g = if g.stop = 𝓖.far then [] else
        [(.side (𝓟.floor (b + 𝓖.pts e - 6 * 𝓖.gapNeed g).toNat), 1)] from rfl, Fares.go]
      split
      · rfl
      · rw [rsum_cons, rsum_cons, rsum_nil, rsum_nil, (ih _).2]; rfl

/-- **An open window needs to know little about its first gap.** -/
theorem after_first (ok : 𝓟.Ok 𝓖 π) (coarse : 𝓒.Ok 𝓟 𝓖) {B : List Nat} {g : Gap} {rest : Rest}
    (steps : Meter.Steps (𝓖.GoodGap B) (𝓖.GoodStep B) g rest) :
    (𝓟.meter 𝓖 π).after rest (.first g) ≤ 𝓖.headFee π g rest + 𝓟.weight 𝓖 g * 𝓟.along 𝓒 𝓖 rest (𝓖.startOp g) := by
  cases rest with
  | nil => simp only [Meter.after, headFee, Fares.along, Rat.mul_zero, Rat.add_zero]; exact Rat.le_refl
  | cons s rest =>
    obtain ⟨e, g'⟩ := s
    obtain ⟨good, step, steps⟩ := steps
    have next : 𝓖.GoodGap B g' := step.next
    obtain ⟨l1, l2, nf⟩ := step.levels ok.grid
    have up := good.up
    have r0 : 0 ≤ 𝓟.r := Rat.le_trans (by decide) ok.r
    have b1 : 1 ≤ 𝓖.pts e - 6 * ((𝓖.gapNeed g : Int) + 𝓖.gapNeed g') := by
      rcases step.points with ⟨r, h⟩ | ⟨r, h, h'⟩
      · rw [pts, if_pos r]; omega
      · rw [pts, if_neg (by simp [r])]; omega
    have lev : 𝓖.gapLev g + 𝓖.lift e + 𝓖.gapLev g' = 𝓖.level g'.stop - 𝓖.level g.start := by simp only [gapLev]; omega
    have top : 𝓖.gapLev g + (𝓖.lift e + 𝓖.gapLev g') ≤ 𝓖.top := by
      rw [← Nat.add_assoc, lev]; exact Nat.le_trans (Nat.sub_le _ _) (next.stop_top ok.grid)
    have go := after_more (𝓟 := 𝓟) (𝓒 := 𝓒) (𝓖 := 𝓖) (π := π) rest
    have single (near : g.start = 𝓖.near) : g.starts.length = 1 := by
      have back : g.back = 𝓖.near := by
        rcases good.start with ⟨_, h⟩ | ⟨h, _⟩ | ⟨h, _⟩
        · exact h
        · exact absurd (near.symm.trans h) near_ne_far
        · rw [near] at h; simp only [Grid.near] at h; omega
      simp [Gap.starts, Gap.ends, near, back]
    rw [Meter.after, Fares.along, headFee]
    -- the windows that stop in the next gap
    have shut : (𝓟.meter 𝓖 π).close (.first g) e g' ≤
        𝓖.single π g e g' + 𝓟.weight 𝓖 g * 𝓟.shut 𝓒 𝓖 (𝓖.startOp g) (𝓖.rises e) g' := by
      show 𝓖.single π g e g' + g.starts.length * g'.stops.length * 𝓟.window (decide (g.start = 𝓖.near)) (decide (g'.stop = 𝓖.far)) 2
        (𝓖.gapLev g + 𝓖.lift e + 𝓖.gapLev g') (𝓖.pts e - 6 * (𝓖.gapNeed g + 𝓖.gapNeed g')) ≤ _
      by_cases near : g.start = 𝓖.near
      · rw [Fares.weight, if_pos near, startOp, decide_eq_true near, Rat.one_mul, single near, lev, near, level_near, Nat.sub_zero]
        show _ + _ ≤ 𝓖.single π g e g' + g'.stops.length * 𝓟.window true (decide (g'.stop = 𝓖.far)) 2 (𝓖.level g'.stop)
          (𝓖.pts e - 6 * (𝓖.gapNeed g + 𝓖.gapNeed g'))
        rw [show ((1 : Nat) : Rat) = 1 from rfl, Rat.one_mul]; exact Rat.le_refl
      · rw [Fares.weight, if_neg near, startOp, decide_eq_false near]
        show _ + _ ≤ 𝓖.single π g e g' + g.starts.length * 𝓟.r ^ 𝓖.gapLev g * (g'.stops.length *
          ((if g'.stop = 𝓖.far then 𝓒.outer (𝓖.pts e - 6 * (𝓖.gapNeed g + 𝓖.gapNeed g')) else
            𝓒.inner (𝓖.pts e - 6 * (𝓖.gapNeed g + 𝓖.gapNeed g'))) * 𝓟.r ^ (𝓖.lift e + 𝓖.gapLev g')))
        have price : 𝓟.window false (decide (g'.stop = 𝓖.far)) 2 (𝓖.gapLev g + 𝓖.lift e + 𝓖.gapLev g')
            (𝓖.pts e - 6 * (𝓖.gapNeed g + 𝓖.gapNeed g')) ≤ (if g'.stop = 𝓖.far then 𝓒.outer (𝓖.pts e - 6 * (𝓖.gapNeed g + 𝓖.gapNeed g')) else
            𝓒.inner (𝓖.pts e - 6 * (𝓖.gapNeed g + 𝓖.gapNeed g'))) * (𝓟.r ^ 𝓖.gapLev g * 𝓟.r ^ (𝓖.lift e + 𝓖.gapLev g')) := by
          rw [← pow_split, Nat.add_assoc]
          by_cases f : g'.stop = 𝓖.far
          · simp only [f, decide_true, if_true] at *
            exact coarse.outer _ b1 _ top
          · simp only [f, decide_false, if_false] at *
            exact coarse.inner _ b1 _ top
        have := Rat.mul_le_mul_of_nonneg_left price (Rat.mul_nonneg (Rat.natCast_nonneg (a := g.starts.length))
          (Rat.natCast_nonneg (a := g'.stops.length)))
        grind
    have rest' : rsum ((𝓟.meter 𝓖 π).next (.first g) e g') (fun t => t.2 * (𝓟.meter 𝓖 π).after rest t.1) =
        𝓟.weight 𝓖 g * rsum (𝓟.go 𝓖 (𝓖.startOp g) (𝓖.rises e) g') fun t => t.2 * 𝓟.along 𝓒 𝓖 rest t.1 := by
      rw [show (𝓟.meter 𝓖 π).next (.first g) e g' = if g'.stop = 𝓖.far then [] else
        if decide (g.start = 𝓖.near) = true then [(.side (𝓟.floor (𝓖.pts e - 6 * (𝓖.gapNeed g + 𝓖.gapNeed g')).toNat), 1)]
        else [(.many (𝓟.floor (𝓖.pts e - 6 * (𝓖.gapNeed g + 𝓖.gapNeed g')).toNat),
          g.starts.length * 𝓟.r ^ (𝓖.gapLev g + 𝓖.lift e + 𝓖.gapLev g'))] from rfl, Fares.go.eq_def]
      by_cases f : g'.stop = 𝓖.far
      · rw [if_pos f, if_pos f, rsum_nil, rsum_nil, Rat.mul_zero]
      · rw [if_neg f, if_neg f, Fares.weight, startOp]
        by_cases near : g.start = 𝓖.near
        · rw [decide_eq_true near, if_pos rfl, if_pos near]
          simp only [rsum_cons, rsum_nil, (go _).2, Rat.one_mul, Rat.add_zero]; rfl
        · rw [decide_eq_false near, if_neg (by decide), if_neg near]
          simp only [rsum_cons, rsum_nil, (go _).1, Rat.add_zero]
          rw [Nat.add_assoc, pow_split _ (𝓖.gapLev g)]
          show _ = g.starts.length * 𝓟.r ^ 𝓖.gapLev g * (𝓟.r ^ (𝓖.lift e + 𝓖.gapLev g') *
            𝓟.along 𝓒 𝓖 rest (.many (𝓟.floor (𝓖.pts e - 6 * (𝓖.gapNeed g + 𝓖.gapNeed g')).toNat)))
          grind
    rw [rest']
    grind

/-! ## The numbers of a rest of a walk -/

/-- What the numbers of a rest of a walk are about.  Each of them looks at one of the two parts: the one to which the first run belongs
(`Key.isOwn`), or the one for which it is a gap.  Behind the first run it is the other way round. -/
inductive Key
  /-- One: the entry of the table is the weight of the walks. -/
  | one (own : Bool)
  /-- The windows of the part that start in a gap of the rest. -/
  | tot (own : Bool)
  /-- One if the first gap is in this class. -/
  | mass (k : Nat)
  /-- Single rivals of the first own arc, if the gap before it is in this class. -/
  | sing (γ : Nat)
  /-- An open window before an own run … -/
  | own (σ : Op)
  /-- … and before the gap behind an own arc. -/
  | gap (σ : Op) (up : Bool)
deriving DecidableEq, Repr

def Key.isOwn : Key → Bool
  | .one o => o
  | .tot o => o
  | .mass _ => false
  | .sing _ => true
  | .own _ => true
  | .gap _ _ => false

/-- Classes of gaps, and prices for single rivals. -/
structure Fees where
  /-- The classes of a run's gap: among the gaps that end at the next door, and among those that start at this one. -/
  kin : Nat → Leg → Nat
  kout : Nat → Leg → Nat
  /-- The classes of the gaps that start at a door. -/
  classes : Nat → List Nat
  /-- An own run of one arc, between two classes. -/
  alone : Nat → Nat → Leg → Nat → Rat
  /-- The first arc of a longer run, and its last arc. -/
  first : Nat → Nat → Leg → Rat
  last : Nat → Leg → Nat → Rat

/-- The class of the first gap of a walk.  The empty gap at the far side has the class 0. -/
def Fees.head (𝓕 : Fees) (t : Nat) : List Leg → Nat
  | [] => 0
  | r :: _ => 𝓕.kout t r

/-- `t` times some terms. -/
def scale (c : Rat) (l : List (Key × Rat)) : List (Key × Rat) := l.map fun t => (t.1, c * t.2)

/-- An open window along the arcs of an own run. -/
def Fares.terms (𝓟 : Fares) (𝓒 : Coarse) (𝓖 : Grid) (σ : Op) : List Arc → List (Key × Rat)
  | [] => []
  | [e] => [(.gap σ (𝓖.rises e), 1)]
  | e :: e' :: l => (.one false, 𝓟.shut 𝓒 𝓖 σ (𝓖.rises e) (𝓖.mid e e')) ::
      (𝓟.go 𝓖 σ (𝓖.rises e) (𝓖.mid e e')).flatMap fun t => scale t.2 (Fares.terms 𝓟 𝓒 𝓖 t.1 (e' :: l))

/-- The single rivals of the second one of two arcs of a run, where `l` are the arcs behind them. -/
def Fees.beside (𝓕 : Fees) (𝓖 : Grid) (π : Nat → Rat) (s : Nat) (r : Leg) (e e' : Arc) : List Arc → List (Key × Rat)
  | [] => (𝓕.classes r.next).map fun k => (.mass k, 𝓕.last s r k)
  | e'' :: _ => [(.one false, 𝓖.single π (𝓖.mid e e') e' (𝓖.mid e' e''))]

/-- The windows that start between two arcs of an own run. -/
def midTerms (𝓟 : Fares) (𝓒 : Coarse) (𝓕 : Fees) (𝓖 : Grid) (π : Nat → Rat) (s : Nat) (r : Leg) : List Arc → List (Key × Rat)
  | [] => []
  | [_] => []
  | e :: e' :: l => (.one false, (𝓟.meter 𝓖 π).alone (𝓖.mid e e')) :: (𝓕.beside 𝓖 π s r e e' l ++
      (scale (𝓟.weight 𝓖 (𝓖.mid e e')) (𝓟.terms 𝓒 𝓖 (𝓖.startOp (𝓖.mid e e')) (e' :: l)) ++ midTerms 𝓟 𝓒 𝓕 𝓖 π s r (e' :: l)))

/-- The gap at the far side. -/
def last (𝓖 : Grid) : Gap := ⟨𝓖.far, 𝓖.far, 𝓖.far, 𝓖.far⟩

/-- The numbers of the rests of the walks. -/
noncomputable def ledger (𝓟 : Fares) (𝓒 : Coarse) (𝓕 : Fees) (𝓖 : Grid) (D : Plan) (π : Nat → Rat) : Ledger Key where
  value k s w := match k with
    | .one _ => 1
    | .tot false => (𝓟.meter 𝓖 π).total (D.between 𝓖 s w).1 (D.between 𝓖 s w).2
    | .tot true => spent (𝓟.meter 𝓖 π) (D.along 𝓖 s w)
    | .mass k => ind (𝓕.head s w = k)
    | .sing γ => match w with
        | [] => 0
        | r :: w => match r.arcs with
          | [_] => 𝓕.alone s γ r (𝓕.head r.next w)
          | _ => 𝓕.first s γ r
    | .own σ => 𝓟.along 𝓒 𝓖 (D.along 𝓖 s w) σ
    | .gap σ up => 𝓟.shut 𝓒 𝓖 σ up (D.between 𝓖 s w).1 +
        rsum (𝓟.go 𝓖 σ up (D.between 𝓖 s w).1) fun t => t.2 * 𝓟.along 𝓒 𝓖 (D.between 𝓖 s w).2 t.1
  stop
    | .one _ => 1
    | .tot false => (𝓟.meter 𝓖 π).alone 𝓖.last
    | .tot true => 0
    | .mass k => if k = 0 then 1 else 0
    | .sing _ => 0
    | .own _ => 0
    | .gap σ up => 𝓟.shut 𝓒 𝓖 σ up 𝓖.last
  next k s r := match k with
    | .one o => [(.one (!o), 1)]
    | .tot false => [(.one true, (𝓟.meter 𝓖 π).alone (D.gap s r.next)), (.sing (𝓕.kin s r), 1),
        (.own (𝓖.startOp (D.gap s r.next)), 𝓟.weight 𝓖 (D.gap s r.next)), (.tot true, 1)]
    | .tot true => (.tot false, 1) :: midTerms 𝓟 𝓒 𝓕 𝓖 π s r r.arcs
    | .mass k => if 𝓕.kout s r = k then [(.one true, 1)] else []
    | .sing γ => match r.arcs with
        | [_] => (𝓕.classes r.next).map fun k => (.mass k, 𝓕.alone s γ r k)
        | _ => [(.one false, 𝓕.first s γ r)]
    | .own σ => 𝓟.terms 𝓒 𝓖 σ r.arcs
    | .gap σ up => (.one true, 𝓟.shut 𝓒 𝓖 σ up (D.gap s r.next)) ::
        (𝓟.go 𝓖 σ up (D.gap s r.next)).map fun t => (.own t.1, t.2)

/-- What the prices for single rivals have to satisfy.  `ends s γ g` says that the gap `g`, which ends at the door `s`, is in the class
`γ` there. -/
structure Fees.Ok (𝓕 : Fees) (𝓖 : Grid) (D : Plan) (π : Nat → Rat) (ends : Nat → Nat → Gap → Prop) : Prop where
  enter : ∀ s, ∀ r ∈ (D s).runs, ends r.next (𝓕.kin s r) (D.gap s r.next)
  classes : ∀ s, (∀ r ∈ (D s).runs, 𝓕.kout s r ∈ 𝓕.classes s) ∧ ((D s).place = 𝓖.far → 0 ∈ 𝓕.classes s)
  alone : ∀ s γ g r e w, ends s γ g → D.Goes 𝓖.far s (r :: w) → r.arcs = [e] →
    𝓖.single π g e (D.between 𝓖 r.next w).1 ≤ 𝓕.alone s γ r (𝓕.head r.next w)
  first : ∀ s γ g, ends s γ g → ∀ r ∈ (D s).runs, ∀ e e' l, r.arcs = e :: e' :: l → 𝓖.single π g e (𝓖.mid e e') ≤ 𝓕.first s γ r
  last : ∀ s r w pre e e', D.Goes 𝓖.far s (r :: w) → r.arcs = pre ++ [e, e'] →
    𝓖.single π (𝓖.mid e e') e' (D.between 𝓖 r.next w).1 ≤ 𝓕.last s r (𝓕.head r.next w)
  nonneg : ∀ s γ r k, 0 ≤ 𝓕.alone s γ r k ∧ 0 ≤ 𝓕.first s γ r ∧ 0 ≤ 𝓕.last s r k

variable {𝓕 : Fees} {D : Plan} {ends : Nat → Nat → Gap → Prop}

/-- The sum over some terms. -/
noncomputable def owed (𝓥 : Ledger Key) (s : Nat) (w : List Leg) (l : List (Key × Rat)) : Rat := rsum l fun t => t.2 * 𝓥.value t.1 s w

theorem owed_scale (𝓥 : Ledger Key) (s : Nat) (w : List Leg) (c : Rat) (l : List (Key × Rat)) :
    owed 𝓥 s w (scale c l) = c * owed 𝓥 s w l := by
  rw [owed, scale, rsum_map, owed, ← rsum_mul]
  exact rsum_congr fun t _ => by grind

/-- An open window along an own run. -/
theorem along_joint (l : List Arc) (some : l ≠ []) (t : Nat) (w : List Leg) (σ : Op) :
    𝓟.along 𝓒 𝓖 (𝓖.joint l (D.between 𝓖 t w).1 (D.between 𝓖 t w).2) σ = owed (𝓖.ledger 𝓟 𝓒 𝓕 D π) t w (𝓟.terms 𝓒 𝓖 σ l) := by
  induction l generalizing σ with
  | nil => exact absurd rfl some
  | cons e l ih =>
    cases l with
    | nil =>
      rw [Fares.terms, owed, rsum_cons, rsum_nil, Rat.one_mul, Rat.add_zero]; rfl
    | cons e' l =>
      rw [Fares.terms, owed, rsum_cons, rsum_flatMap]
      show 𝓟.shut 𝓒 𝓖 σ (𝓖.rises e) (𝓖.mid e e') + _ = 𝓟.shut 𝓒 𝓖 σ (𝓖.rises e) (𝓖.mid e e') * 1 + _
      rw [Rat.mul_one]
      congr 1
      refine rsum_congr fun x _ => ?_
      rw [show rsum (scale x.2 (𝓟.terms 𝓒 𝓖 x.1 (e' :: l))) (fun t_1 => t_1.2 * (𝓖.ledger 𝓟 𝓒 𝓕 D π).value t_1.1 t w)
        = owed (𝓖.ledger 𝓟 𝓒 𝓕 D π) t w (scale x.2 (𝓟.terms 𝓒 𝓖 x.1 (e' :: l))) from rfl, owed_scale]
      congr 1
      exact ih (by simp) x.1

theorem Fees.Ok.head_mem (fees : 𝓕.Ok 𝓖 D π ends) {t : Nat} {w : List Leg} (go : D.Goes 𝓖.far t w) : 𝓕.head t w ∈ 𝓕.classes t := by
  cases w with
  | nil => exact (fees.classes t).2 go
  | cons r w => exact (fees.classes t).1 r go.1

/-- A price for each class is at least the one for the class of the walk. -/
theorem Fees.Ok.by_class (fees : 𝓕.Ok 𝓖 D π ends) {t : Nat} {w : List Leg} (go : D.Goes 𝓖.far t w) {f : Nat → Rat}
    (nonneg : ∀ k, 0 ≤ f k) : f (𝓕.head t w) ≤ owed (𝓖.ledger 𝓟 𝓒 𝓕 D π) t w ((𝓕.classes t).map fun k => (.mass k, f k)) := by
  rw [owed, rsum_map]
  have := le_rsum (f := fun k => f k * ind (𝓕.head t w = k)) (fun k _ => Rat.mul_nonneg (nonneg k) (ind_nonneg _)) (fees.head_mem go)
  simp only [ind_true, Rat.mul_one] at this
  exact this

/-- The windows that start between two arcs of a run, and those behind it. -/
theorem spent_joint (ok : 𝓟.Ok 𝓖 π) (coarse : 𝓒.Ok 𝓟 𝓖) (fees : 𝓕.Ok 𝓖 D π ends) {B : List Nat} {s : Nat} {r : Leg} {w : List Leg}
    (go : D.Goes 𝓖.far s (r :: w)) (l : List Arc) (some : l ≠ []) (pre : List Arc) (split : r.arcs = pre ++ l) {g₀ : Gap}
    (steps : Meter.Steps (𝓖.GoodGap B) (𝓖.GoodStep B) g₀ (𝓖.joint l (D.between 𝓖 r.next w).1 (D.between 𝓖 r.next w).2)) :
    spent (𝓟.meter 𝓖 π) (𝓖.joint l (D.between 𝓖 r.next w).1 (D.between 𝓖 r.next w).2) ≤
      owed (𝓖.ledger 𝓟 𝓒 𝓕 D π) r.next w (midTerms 𝓟 𝓒 𝓕 𝓖 π s r l) +
        (𝓟.meter 𝓖 π).total (D.between 𝓖 r.next w).1 (D.between 𝓖 r.next w).2 := by
  induction l generalizing pre g₀ with
  | nil => exact absurd rfl some
  | cons e l ih =>
    cases l with
    | nil => rw [midTerms, owed, rsum_nil, Rat.zero_add]; exact Rat.le_refl
    | cons e' l =>
      have ih := ih (by simp) (pre ++ [e]) (by rw [split]; simp) steps.2.2
      have open' := after_first (π := π) ok coarse steps.2.2
      rw [along_joint (𝓕 := 𝓕) (D := D) (π := π) (e' :: l) (by simp)] at open'
      have head : 𝓖.headFee π (𝓖.mid e e') (𝓖.joint (e' :: l) (D.between 𝓖 r.next w).1 (D.between 𝓖 r.next w).2) ≤
          owed (𝓖.ledger 𝓟 𝓒 𝓕 D π) r.next w (𝓕.beside 𝓖 π s r e e' l) := by
        cases l with
        | nil => exact Rat.le_trans (fees.last s r w pre e e' go split) (fees.by_class go.2 fun k => (fees.nonneg s 0 r k).2.2)
        | cons e'' l =>
          rw [Fees.beside, owed, rsum_cons, rsum_nil, Rat.add_zero]
          show 𝓖.single π (𝓖.mid e e') e' (𝓖.mid e' e'') ≤ 𝓖.single π (𝓖.mid e e') e' (𝓖.mid e' e'') * 1
          rw [Rat.mul_one]; exact Rat.le_refl
      show (𝓟.meter 𝓖 π).total (𝓖.mid e e') (𝓖.joint (e' :: l) (D.between 𝓖 r.next w).1 (D.between 𝓖 r.next w).2) ≤ _
      rw [total_eq, midTerms, owed, rsum_cons, rsum_append, rsum_append]
      have e1 := owed_scale (𝓖.ledger 𝓟 𝓒 𝓕 D π) r.next w (𝓟.weight 𝓖 (𝓖.mid e e'))
        (𝓟.terms 𝓒 𝓖 (𝓖.startOp (𝓖.mid e e')) (e' :: l))
      simp only [owed] at *
      show _ ≤ (𝓟.meter 𝓖 π).alone (𝓖.mid e e') * 1 + _ + _
      grind

/-- The single rivals beside the first own arc of a walk. -/
theorem head_le (doors : ∀ s, 𝓖.DoorOk D (D s)) (fees : 𝓕.Ok 𝓖 D π ends) {s γ : Nat} {g : Gap} (enter : ends s γ g) {w : List Leg}
    (go : D.Goes 𝓖.far s w) : 𝓖.headFee π g (D.along 𝓖 s w) ≤ (𝓖.ledger 𝓟 𝓒 𝓕 D π).value (.sing γ) s w := by
  cases w with
  | nil => exact Rat.le_refl
  | cons r w =>
    have some := ((doors s).runs r go.1).some
    show 𝓖.headFee π g (𝓖.joint r.arcs (D.between 𝓖 r.next w).1 (D.between 𝓖 r.next w).2) ≤ (match r.arcs with
      | [_] => 𝓕.alone s γ r (𝓕.head r.next w)
      | _ => 𝓕.first s γ r)
    cases e : r.arcs with
    | nil => exact absurd e some
    | cons a l =>
      cases l with
      | nil => exact fees.alone s _ _ r a w enter go e
      | cons b l => exact fees.first s _ _ enter r go.1 a b l e

/-- All edges together are quiet enough for the shape of the gaps. -/
theorem quiet_all (D : Plan) (s : Nat) (w : List Leg) : D.Quiet 𝓖 (edgesOf 𝓖.arcs) s w := by
  induction w generalizing s with
  | nil => trivial
  | cons r w ih => exact ⟨fun a ha _ => List.mem_map.2 ⟨a, ha, rfl⟩, ih r.next⟩

/-- **The numbers of the rests of the walks follow from each other.** -/
theorem ledger_ok (ok : 𝓟.Ok 𝓖 π) (coarse : 𝓒.Ok 𝓟 𝓖) (doors : ∀ s, 𝓖.DoorOk D (D s)) (fees : 𝓕.Ok 𝓖 D π ends) {live : Key → Nat → Prop}
    (closed : ∀ k s, live k s → ∀ r ∈ (D s).runs, ∀ t ∈ (𝓖.ledger 𝓟 𝓒 𝓕 D π).next k s r, 0 ≤ t.2 ∧ live t.1 r.next) :
    (𝓖.ledger 𝓟 𝓒 𝓕 D π).Ok D 𝓖.far live where
  live := closed
  stop k s _ far := by
    have back : (D s).back = 𝓖.far := by
      rcases (doors s).back with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩
      · exact absurd (h.symm.trans far) near_ne_far
      · exact h
      · rw [far] at h; simp only [Grid.far] at h; omega
    have gap : (D.between 𝓖 s []).1 = 𝓖.last := by simp only [Plan.between, far, back]; rfl
    cases k with
    | one => exact Rat.le_refl
    | tot o =>
      cases o with
      | false =>
        show (𝓟.meter 𝓖 π).alone (D.between 𝓖 s []).1 ≤ _
        rw [gap]; exact Rat.le_refl
      | true => exact Rat.le_refl
    | mass k =>
      show ind (0 = k) ≤ if k = 0 then 1 else 0
      by_cases h : k = 0
      · rw [if_pos h]; exact ind_le_one _
      · rw [if_neg h, ind_false fun e => h e.symm]; exact Rat.le_refl
    | sing γ => exact Rat.le_refl
    | own σ => exact Rat.le_refl
    | gap σ up =>
      show 𝓟.shut 𝓒 𝓖 σ up (D.between 𝓖 s []).1 + rsum (𝓟.go 𝓖 σ up (D.between 𝓖 s []).1) (fun t => t.2 * 0) ≤ _
      rw [gap, rsum_congr (g := fun _ => 0) fun t _ => Rat.mul_zero _, rsum_zero, Rat.add_zero]; exact Rat.le_refl
  next k s r w _ go := by
    have h := (doors s).runs r go.1
    show _ ≤ owed (𝓖.ledger 𝓟 𝓒 𝓕 D π) r.next w ((𝓖.ledger 𝓟 𝓒 𝓕 D π).next k s r)
    cases k with
    | one o =>
      show 1 ≤ owed _ _ _ [(Key.one (!o), 1)]
      rw [owed, rsum_cons, rsum_nil, Rat.add_zero, Rat.one_mul]; exact Rat.le_refl
    | mass k =>
      show ind (𝓕.kout s r = k) ≤ owed _ _ _ (if 𝓕.kout s r = k then [(Key.one true, 1)] else [])
      by_cases c : 𝓕.kout s r = k
      · rw [if_pos c, ind_true c, owed, rsum_cons, rsum_nil, Rat.add_zero, Rat.one_mul]; exact Rat.le_refl
      · rw [if_neg c, ind_false c, owed, rsum_nil]; exact Rat.le_refl
    | sing γ =>
      show (match r.arcs with
        | [_] => 𝓕.alone s γ r (𝓕.head r.next w)
        | _ => 𝓕.first s γ r) ≤ owed _ _ _ (match r.arcs with
        | [_] => (𝓕.classes r.next).map fun k => (Key.mass k, 𝓕.alone s γ r k)
        | _ => [(Key.one false, 𝓕.first s γ r)])
      split
      · exact fees.by_class go.2 fun k => (fees.nonneg s γ r k).1
      · rw [owed, rsum_cons, rsum_nil, Rat.add_zero]
        show _ ≤ 𝓕.first s γ r * 1
        rw [Rat.mul_one]; exact Rat.le_refl
    | own σ =>
      show 𝓟.along 𝓒 𝓖 (𝓖.joint r.arcs (D.between 𝓖 r.next w).1 (D.between 𝓖 r.next w).2) σ ≤ owed _ _ _ (𝓟.terms 𝓒 𝓖 σ r.arcs)
      rw [along_joint (𝓕 := 𝓕) (D := D) (π := π) r.arcs h.some]; exact Rat.le_refl
    | gap σ up =>
      show 𝓟.shut 𝓒 𝓖 σ up (D.gap s r.next) + _ ≤ owed _ _ _ ((Key.one true, 𝓟.shut 𝓒 𝓖 σ up (D.gap s r.next)) ::
        (𝓟.go 𝓖 σ up (D.gap s r.next)).map fun t => (Key.own t.1, t.2))
      rw [owed, rsum_cons, rsum_map]
      show _ ≤ 𝓟.shut 𝓒 𝓖 σ up (D.gap s r.next) * 1 + _
      rw [Rat.mul_one]; exact Rat.le_refl
    | tot o => cases o with
      | true =>
      let B := edgesOf 𝓖.arcs
      let g₀ : Gap := ⟨(D s).place, (D s).place, (D s).place, (D s).ahead⟩
      have good : 𝓖.GoodGap B g₀ := by
        have none : 𝓖.gapNeed g₀ = 0 := need_self _
        refine ⟨?_, (doors s).ahead, Nat.le_refl _, by omega, fun _ _ _ _ => by omega, fun _ _ _ _ a ha _ => List.mem_map.2 ⟨a, ha, rfl⟩⟩
        rcases (doors s).ahead with ⟨x, _⟩ | ⟨x, _⟩ | ⟨x, _⟩
        · exact Or.inl ⟨x, x⟩
        · exact Or.inr (Or.inl ⟨x, x⟩)
        · exact Or.inr (Or.inr ⟨x, x, rfl⟩)
      have steps' := ok.grid.along_steps doors go good rfl (Or.inl (need_self _)) (quiet_all D s (r :: w))
      have mids := spent_joint ok coarse fees go r.arcs h.some [] rfl steps'
      show spent (𝓟.meter 𝓖 π) (𝓖.joint r.arcs (D.between 𝓖 r.next w).1 (D.between 𝓖 r.next w).2) ≤
        owed _ _ _ ((Key.tot false, 1) :: midTerms 𝓟 𝓒 𝓕 𝓖 π s r r.arcs)
      rw [owed, rsum_cons, Rat.add_comm]
      refine Rat.le_trans mids ?_
      show _ ≤ owed _ _ _ _ + 1 * (𝓟.meter 𝓖 π).total (D.between 𝓖 r.next w).1 (D.between 𝓖 r.next w).2
      rw [Rat.one_mul]; exact Rat.le_refl
      | false =>
      have steps := ok.grid.between_steps doors go (quiet_all D s (r :: w))
      have open' := after_first (π := π) ok coarse steps
      have head := head_le (𝓟 := 𝓟) (𝓒 := 𝓒) doors fees (fees.enter s r go.1) go.2
      show (𝓟.meter 𝓖 π).total (D.gap s r.next) (D.along 𝓖 r.next w) ≤
        owed _ _ _ [(Key.one true, (𝓟.meter 𝓖 π).alone (D.gap s r.next)), (.sing (𝓕.kin s r), 1),
          (.own (𝓖.startOp (D.gap s r.next)), 𝓟.weight 𝓖 (D.gap s r.next)), (.tot true, 1)]
      rw [total_eq, owed, rsum_cons, rsum_cons, rsum_cons, rsum_cons, rsum_nil]
      show _ ≤ (𝓟.meter 𝓖 π).alone (D.gap s r.next) * 1 + (1 * _ + (𝓟.weight 𝓖 (D.gap s r.next) *
        𝓟.along 𝓒 𝓖 (D.along 𝓖 r.next w) (𝓖.startOp (D.gap s r.next)) + (1 * spent (𝓟.meter 𝓖 π) (D.along 𝓖 r.next w) + 0)))
      have b : (D.between 𝓖 s (r :: w)).2 = D.along 𝓖 r.next w := rfl
      have b' : (D.between 𝓖 s (r :: w)).1 = D.gap s r.next := rfl
      rw [b, b'] at open'
      grind

/-- The price of a walk from the near side. -/
theorem toll_le (ok : 𝓟.Ok 𝓖 π) (coarse : 𝓒.Ok 𝓟 𝓖) (doors : ∀ s, 𝓖.DoorOk D (D s)) (fees : 𝓕.Ok 𝓖 D π ends) {s γ : Nat}
    (near : (D s).place = 𝓖.near) (enter : ends s γ 𝓖.side) {w : List Leg} (go : D.Goes 𝓖.far s w) :
    𝓖.toll D (𝓟.meter 𝓖 π) s w ≤ (𝓟.meter 𝓖 π).alone 𝓖.side + ((𝓖.ledger 𝓟 𝓒 𝓕 D π).value (.sing γ) s w +
      ((𝓖.ledger 𝓟 𝓒 𝓕 D π).value (.own (𝓖.startOp 𝓖.side)) s w + ((𝓖.ledger 𝓟 𝓒 𝓕 D π).value (.tot true) s w +
        (𝓖.ledger 𝓟 𝓒 𝓕 D π).value (.tot false) s w))) := by
  have good := ok.grid.side_quiet (B := edgesOf 𝓖.arcs) (g := 𝓖.side) (Or.inl rfl) rfl
  have steps := ok.grid.along_steps doors go good near.symm (Or.inl (need_self _)) (quiet_all D s w)
  have open' := after_first (π := π) ok coarse steps
  have head := head_le (𝓟 := 𝓟) (𝓒 := 𝓒) doors fees enter go
  rw [Fares.weight, if_pos (show 𝓖.side.start = 𝓖.near from rfl)] at open'
  rw [toll, total_eq]
  show _ ≤ _ + (_ + (𝓟.along 𝓒 𝓖 (D.along 𝓖 s w) (𝓖.startOp 𝓖.side) + (spent (𝓟.meter 𝓖 π) (D.along 𝓖 s w) +
    (𝓟.meter 𝓖 π).total (D.between 𝓖 s w).1 (D.between 𝓖 s w).2)))
  grind

/-- **The weights and the prices of all walks together.**  What the walks give is at least what is left of their weight `M` when the
prices are paid, and the prices are the rows of a table. -/
theorem table_le {Λ : Lanes} (lanes : Λ.Ok) (weights : ∀ s, ∀ r ∈ (D s).runs, 0 ≤ r.lo ∧ 0 ≤ r.hi)
    (ok : 𝓟.Ok 𝓖 π) (coarse : 𝓒.Ok 𝓟 𝓖) (doors : ∀ s, 𝓖.DoorOk D (D s)) (fees : 𝓕.Ok 𝓖 D π ends) {s γ : Nat}
    (near : (D s).place = 𝓖.near) (enter : ends s γ 𝓖.side)
    {live : Key → Nat → Prop}
    (closed : ∀ k s, live k s → ∀ r ∈ (D s).runs, ∀ t ∈ (𝓖.ledger 𝓟 𝓒 𝓕 D π).next k s r, 0 ≤ t.2 ∧ live t.1 r.next)
    {X : Key → Nat → Int → Rat} (holds : ∀ k s, live k s → (𝓖.ledger 𝓟 𝓒 𝓕 D π).Holds D Λ 𝓖.far X k s)
    (keys : live (.one true) s ∧ live (.tot true) s ∧ live (.tot false) s ∧ live (.sing γ) s ∧ live (.own (𝓖.startOp 𝓖.side)) s)
    {n : Nat} {M : Rat}
    (mass : M ≤ rsum (D.walks 𝓖.far (n + 1) s) fun w => Plan.lane Λ w 0) :
    M - ((𝓟.meter 𝓖 π).alone 𝓖.side * X (.one true) s 0 + (X (.sing γ) s 0 + (X (.own (𝓖.startOp 𝓖.side)) s 0 +
      (X (.tot true) s 0 + X (.tot false) s 0)))) ≤
        rsum (D.walks 𝓖.far (n + 1) s) fun w => Plan.lane Λ w 0 * (1 - 𝓖.toll D (𝓟.meter 𝓖 π) s w) := by
  have led := ledger_ok ok coarse doors fees closed
  have lim {k : Key} (h : live k s) := Ledger.bound led lanes weights holds (n + 1) h 0
  have a := lim keys.1
  have b := lim keys.2.1
  have c := lim keys.2.2.1
  have d := lim keys.2.2.2.1
  have e := lim keys.2.2.2.2
  let V (k : Key) (w : List Leg) := Plan.lane Λ w 0 * (𝓖.ledger 𝓟 𝓒 𝓕 D π).value k s w
  let all (w : List Leg) := (𝓟.meter 𝓖 π).alone 𝓖.side * V (.one true) w + (V (.sing γ) w + (V (.own (𝓖.startOp 𝓖.side)) w +
    (V (.tot true) w + V (.tot false) w)))
  have alone : 0 ≤ (𝓟.meter 𝓖 π).alone 𝓖.side := by
    show 0 ≤ (𝓖.side.starts.length : Rat) * 𝓖.side.stops.length * 𝓟.window (decide (𝓖.near = 𝓖.near)) (decide (𝓖.near = 𝓖.far)) 2 _ _
    exact Rat.mul_nonneg (Rat.mul_nonneg Rat.natCast_nonneg Rat.natCast_nonneg) (ok.window_nonneg _ _ _ _ _)
  have each : ∀ w ∈ D.walks 𝓖.far (n + 1) s, Plan.lane Λ w 0 - all w ≤ Plan.lane Λ w 0 * (1 - 𝓖.toll D (𝓟.meter 𝓖 π) s w) :=
    fun w hw => by
    have go := Plan.walks_go hw
    have t := toll_le (π := π) ok coarse doors fees near enter go
    have l := Plan.lane_nonneg lanes (Plan.goes_mem weights go) 0
    have := Rat.mul_le_mul_of_nonneg_left t l
    have one : V (.one true) w = Plan.lane Λ w 0 := Rat.mul_one _
    simp only [all, one]
    simp only [V]
    grind
  have sum := rsum_le each
  have split (W : List (List Leg)) : rsum W (fun w => Plan.lane Λ w 0 - all w) = rsum W (fun w => Plan.lane Λ w 0) -
      ((𝓟.meter 𝓖 π).alone 𝓖.side * rsum W (V (.one true)) + (rsum W (V (.sing γ)) + (rsum W (V (.own (𝓖.startOp 𝓖.side))) +
        (rsum W (V (.tot true)) + rsum W (V (.tot false)))))) := by
    induction W with
    | nil => simp only [rsum_nil]; grind
    | cons w W ih => simp only [rsum_cons, ih, all]; grind
  rw [split] at sum
  have := Rat.mul_le_mul_of_nonneg_left a alone
  grind

end Grid
end LerProof
