import LerProof.Rows
/-!
# The forms of gaps and runs

What a window pays at a gap or along a run depends on a few numbers only: `Form` for a gap, the levels of the arcs for a run.  A
certificate has a table with one entry for each form that occurs, computed from its `Book`, and the runs of all doors refer to it.  Each
entry is a list of factors for the rows of the next door, in units of `2 ^ -fine`.
-/
namespace LerProof
open DecoderProof
namespace Grid

/-- What the prices need to know of a gap. -/
structure Form where
  near : Bool
  far : Bool
  /-- The number of places where a window can start and stop there. -/
  starts : Nat
  stops : Nat
  need : Nat
  /-- The levels that the gap rises, and the level where it stops. -/
  lev : Nat
  top : Nat
deriving DecidableEq

def form (𝓖 : Grid) (g : Gap) : Form :=
  ⟨decide (g.start = 𝓖.near), decide (g.stop = 𝓖.far), g.starts.length, g.stops.length, 𝓖.gapNeed g, 𝓖.gapLev g, 𝓖.level g.stop⟩

namespace Op

/-- Does the window start at the near side? -/
def near : Op → Bool
  | .fresh n _ => n
  | .many _ => false
  | .side _ => true

/-- The points so far, and the missing arcs. -/
def pts : Op → Nat
  | .fresh _ _ => 0
  | .many b => b
  | .side b => b
def miss : Op → Nat
  | .fresh _ f => f
  | .many _ => 0
  | .side _ => 0

/-- The least number of rivals that are not counted on their own. -/
def least : Op → Nat
  | .fresh _ _ => 2
  | .many _ => 1
  | .side _ => 1

/-- The state with `b` points. -/
def carry (σ : Op) (b : Nat) : Op := bif σ.near then .side b else .many b

end Op

namespace Book
variable (B : Book)

/-- The column for `b` points and `m` missing arcs, and the check that there is one. -/
def spot (b m : Nat) : Nat := b + spare - 6 * m
def spotOk (b m : Nat) : Bool := Nat.blt (6 * m) (b + spare) && Nat.blt (spot b m) B.C.cols

def ptN (up : Bool) : Nat := bif up then 8 else 1

/-- `Fares.shut` in units of `2 ^ -κ`. -/
noncomputable def shutN (σ : Op) (up : Bool) (φ : Form) : Nat :=
  let i := spot (σ.pts + ptN up) (σ.miss + φ.need)
  φ.stops * bif σ.near then B.window true φ.far σ.least φ.top i
    else B.C.look σ.least (bif φ.far then 1 else 0) i * B.r ^ (rise up + φ.lev)

/-- The state behind an own arc and a gap, and its factor. -/
def nextN (σ : Op) (up : Bool) (φ : Form) : Op := σ.carry (B.floor (σ.pts + ptN up - 6 * (σ.miss + φ.need)))
def factor (σ : Op) (up : Bool) (φ : Form) : Nat := bif σ.near then 1 else B.r ^ (rise up + φ.lev)

/-- The checks for these numbers. -/
def stepOk (top : Nat) (σ : Op) (up : Bool) (φ : Form) : Bool := B.spotOk (σ.pts + ptN up) (σ.miss + φ.need) && Nat.ble φ.top top

noncomputable def aloneN (φ : Form) : Nat := φ.starts * φ.stops * B.window φ.near φ.far 2 φ.lev (spot 0 φ.need)
def aloneOk (top : Nat) (φ : Form) : Bool := B.spotOk 0 φ.need && Nat.ble φ.lev top

def weightN (φ : Form) : Nat := bif φ.near then 1 else φ.starts * B.r ^ φ.lev

variable {B} {𝓖 : Grid} {top : Nat}

theorem spot_eq {b m : Nat} (h : B.spotOk b m = true) :
    spot b m < B.C.cols ∧ ((spot b m : Nat) : Int) - spare = b - 6 * m := by
  simp only [spotOk, Bool.and_eq_true, Nat.blt_eq] at h
  refine ⟨h.2, ?_⟩; rw [spot]; omega

theorem price_le (near far : Bool) (k J i : Nat) :
    (B.fares 𝓖).window near far k J ((i : Int) - spare) ≤ B.window near far k J i * unitOf B.κ := by
  rw [show (B.fares 𝓖).window = B.price from rfl, price_eq]; exact Rat.le_refl

theorem pt_eq (up : Bool) : pt up = ptN up := by cases up <;> rfl

/-- What a state pays is one formula for all kinds of states. -/
theorem shut_eq (𝓟 : Fares) (𝓒 : Coarse) (σ : Op) (up : Bool) (g : Gap) : 𝓟.shut 𝓒 𝓖 σ up g = g.stops.length *
    (let b : Int := (σ.pts + ptN up : Nat) - 6 * (σ.miss + 𝓖.gapNeed g : Nat)
      if σ.near then 𝓟.window true (decide (g.stop = 𝓖.far)) σ.least (𝓖.level g.stop) b
      else (if σ.least = 2 then if g.stop = 𝓖.far then 𝓒.outer b else 𝓒.inner b else if g.stop = 𝓖.far then 𝓟.outer b else 𝓟.inner b) *
        𝓟.r ^ (rise up + 𝓖.gapLev g)) := by
  rw [Fares.shut.eq_def]
  congr 1
  cases σ with
  | fresh n f =>
    have e : ((Op.fresh n f).pts + ptN up : Nat) - 6 * (((Op.fresh n f).miss + 𝓖.gapNeed g : Nat) : Int) = pt up - 6 * (f +
        𝓖.gapNeed g) := by
      rw [pt_eq]; simp only [Op.pts, Op.miss]; push_cast; omega
    cases n <;> simp only [e, Op.near, Op.least] <;> simp
  | many b =>
    have e : ((Op.many b).pts + ptN up : Nat) - 6 * (((Op.many b).miss + 𝓖.gapNeed g : Nat) : Int) = b + pt up - 6 * 𝓖.gapNeed g := by
      rw [pt_eq]; simp only [Op.pts, Op.miss]; push_cast; omega
    simp only [e, Op.near, Op.least]; simp
  | side b =>
    have e : ((Op.side b).pts + ptN up : Nat) - 6 * (((Op.side b).miss + 𝓖.gapNeed g : Nat) : Int) = b + pt up - 6 * 𝓖.gapNeed g := by
      rw [pt_eq]; simp only [Op.pts, Op.miss]; push_cast; omega
    simp only [e, Op.near, Op.least]; simp

section
variable (ok : B.Ok top) (htop : 𝓖.top = top)
include ok htop

theorem Ok.shut_le {σ : Op} {up : Bool} {g : Gap} (h : B.stepOk top σ up (𝓖.form g) = true) :
    (B.fares 𝓖).shut (B.coarse 𝓖) 𝓖 σ up g ≤ B.shutN σ up (𝓖.form g) * unitOf B.κ := by
  simp only [stepOk, Bool.and_eq_true, Nat.ble_eq] at h
  obtain ⟨place, level⟩ := h
  obtain ⟨cols, e⟩ := spot_eq place
  rw [shut_eq, shutN, Rat.natCast_mul, Rat.mul_assoc]
  show ((𝓖.form g).stops : Rat) * _ ≤ _
  refine Rat.mul_le_mul_of_nonneg_left ?_ Rat.natCast_nonneg
  have least : 1 ≤ σ.least ∧ σ.least ≤ 2 := by cases σ <;> simp [Op.least]
  have e : ((spot (σ.pts + ptN up) (σ.miss + (𝓖.form g).need) : Nat) : Int) - spare =
    (σ.pts + ptN up : Nat) - 6 * (σ.miss + 𝓖.gapNeed g : Nat) := e
  show (if σ.near = true then _ else _) ≤ _
  generalize spot (σ.pts + ptN up) (σ.miss + (𝓖.form g).need) = i at *
  rw [← e]
  cases near : σ.near with
  | true => rw [if_pos rfl, cond_true]; exact price_le _ _ _ _ _
  | false =>
    rw [if_neg (by decide), cond_false, Rat.natCast_mul, Rat.mul_assoc, Rat.mul_comm (_ ^ _ : Nat) (unitOf _), ← Rat.mul_assoc]
    have pow : ((B.r ^ (rise up + (𝓖.form g).lev) : Nat) : Rat) = (B.fares 𝓖).r ^ (rise up + 𝓖.gapLev g) := by push_cast; rfl
    rw [pow]
    refine Rat.mul_le_mul_of_nonneg_right ?_ (Rat.pow_nonneg (show (0 : Rat) ≤ B.r from Rat.natCast_nonneg))
    have two := ok.perLevel_le (k := 2) (by omega) cols
    have one := ok.perLevel_le (k := 1) (by omega) cols
    subst htop
    have far : (𝓖.form g).far = decide (g.stop = 𝓖.far) := rfl
    rw [far]
    by_cases l : σ.least = 2
    · rw [if_pos l, l]
      by_cases f : g.stop = 𝓖.far
      · rw [if_pos f, decide_eq_true f]; exact two true
      · rw [if_neg f, decide_eq_false f]; exact two false
    · rw [if_neg l, show σ.least = 1 by omega]
      by_cases f : g.stop = 𝓖.far
      · rw [if_pos f, decide_eq_true f]; exact one true
      · rw [if_neg f, decide_eq_false f]; exact one false

end

theorem alone_le {π : Nat → Rat} {g : Gap} (h : B.aloneOk top (𝓖.form g) = true) :
    ((B.fares 𝓖).meter 𝓖 π).alone g ≤ B.aloneN (𝓖.form g) * unitOf B.κ := by
  simp only [aloneOk, Bool.and_eq_true, Nat.ble_eq] at h
  obtain ⟨_, e⟩ := spot_eq h.1
  rw [aloneN, Rat.natCast_mul, Rat.natCast_mul, Rat.mul_assoc]
  refine Rat.mul_le_mul_of_nonneg_left ?_ (Rat.mul_nonneg Rat.natCast_nonneg Rat.natCast_nonneg)
  rw [show -6 * (𝓖.gapNeed g : Int) = ((spot 0 (𝓖.form g).need : Nat) : Int) - spare by
    rw [e]; show _ = _ - 6 * (𝓖.gapNeed g : Int); omega]
  exact price_le _ _ _ _ _

theorem weight_eq (g : Gap) : (B.fares 𝓖).weight 𝓖 g = B.weightN (𝓖.form g) := by
  rw [Fares.weight, weightN]
  show _ = (((bif decide (g.start = 𝓖.near) then 1 else _) : Nat) : Rat)
  by_cases h : g.start = 𝓖.near
  · rw [if_pos h, decide_eq_true h]; rfl
  · rw [if_neg h, decide_eq_false h, cond_false]
    push_cast; rfl

theorem go_eq (σ : Op) (up : Bool) (g : Gap) : (B.fares 𝓖).go 𝓖 σ up g =
    if (𝓖.form g).far then [] else [(B.nextN σ up (𝓖.form g), ((B.factor σ up (𝓖.form g) : Nat) : Rat))] := by
  rw [Fares.go.eq_def, show (𝓖.form g).far = decide (g.stop = 𝓖.far) from rfl]
  by_cases h : g.stop = 𝓖.far
  · rw [if_pos h, if_pos (decide_eq_true h)]
  · rw [if_neg h, if_neg (by simp [h])]
    have pow : ((B.r ^ (rise up + (𝓖.form g).lev) : Nat) : Rat) = (B.fares 𝓖).r ^ (rise up + 𝓖.gapLev g) := by push_cast; rfl
    have pos (b : Nat) (m : Nat) : ((b : Int) + pt up - 6 * m).toNat = b + ptN up - 6 * m := by rw [pt_eq]; omega
    cases σ with
    | fresh n f =>
      have e := pos 0 (f + 𝓖.gapNeed g)
      rw [show ((0 : Nat) : Int) + pt up - 6 * ((f + 𝓖.gapNeed g : Nat) : Int) = pt up - 6 * (f + 𝓖.gapNeed g) by push_cast; omega] at e
      cases n with
      | false => simp only [nextN, factor, Op.carry, Op.near, cond_false, pow, e]; rfl
      | true => simp only [nextN, factor, Op.carry, Op.near, cond_true, e]; rfl
    | many b =>
      have e := pos b (𝓖.gapNeed g)
      simp only [nextN, factor, Op.carry, Op.near, cond_false, pow, e, Op.pts, Op.miss, Nat.zero_add]; rfl
    | side b =>
      have e := pos b (𝓖.gapNeed g)
      simp only [nextN, factor, Op.carry, Op.near, cond_true, e, Op.pts, Op.miss, Nat.zero_add]; rfl

end Book

/-! ## Runs -/

/-- Where a number is among the rows of a door, for the parts to which the first run belongs and for those for which it is a gap. -/
def rowOf (ops : List Op) : Key → Nat
  | .one _ => 0
  | .tot _ => 1
  | .own σ => 2 + ops.idxOf σ
  | .gap σ up => 2 + 2 * ops.idxOf σ + (bif up then 1 else 0)
  | .sing γ => 2 + ops.length + γ
  | .mass k => 2 + 2 * ops.length + k

/-- Some terms with the values `G` of the rows. -/
def worth (ops : List Op) (G : Nat → Rat) (l : List (Key × Rat)) : Rat := rsum l fun t => t.2 * G (rowOf ops t.1)
def worthN (G : Nat → Rat) (l : List (Nat × Nat)) : Rat := rsum l fun t => (t.2 : Rat) * G t.1

theorem worth_scale (ops : List Op) (G : Nat → Rat) (c : Rat) (l : List (Key × Rat)) : worth ops G (scale c l) = c * worth ops G l := by
  rw [worth, scale, rsum_map, worth, ← rsum_mul]
  exact rsum_congr fun t _ => by grind

/-- The gap between two arcs of a run at the level `lev`. -/
def midForm (up up' : Bool) (lev : Nat) : Form := ⟨false, false, bif up then 1 else 2, bif up' then 1 else 2, 0, 0, lev⟩

/-- The arcs of a run rise as `ups` says, and the gap behind the first one is at the level `lev`. -/
def Climbs (𝓖 : Grid) : List Arc → List Bool → Nat → Prop
  | [], _, _ => False
  | _ :: _, [], _ => False
  | [e], [u], _ => 𝓖.rises e = u
  | [_], _ :: _ :: _, _ => False
  | _ :: _ :: _, [_], _ => False
  | e :: e' :: l, u :: u' :: us, lev => 𝓖.rises e = u ∧ 𝓖.form (𝓖.mid e e') = midForm u u' lev ∧ 𝓖.Climbs (e' :: l) (u' :: us) (lev +
      rise u')

namespace Book
variable (B : Book)

/-- An open window along a run: what it costs with each walk behind the run, and the state in which it is left. -/
structure Track where
  one : Nat
  op : Op
  up : Bool
  mul : Nat

noncomputable def track (σ : Op) : List Bool → Nat → Track
  | [], _ => ⟨0, σ, false, 0⟩
  | [u], _ => ⟨0, σ, u, 1⟩
  | u :: u' :: l, lev =>
    let φ := midForm u u' lev
    let T := track (B.nextN σ u φ) (u' :: l) (lev + rise u')
    ⟨B.shutN σ u φ + B.factor σ u φ * T.one, T.op, T.up, B.factor σ u φ * T.mul⟩

def trackOk (ops : List Op) (top : Nat) (σ : Op) : List Bool → Nat → Bool
  | [], _ => false
  | [_], _ => ops.contains σ
  | u :: u' :: l, lev =>
    let φ := midForm u u' lev
    B.stepOk top σ u φ && trackOk ops top (B.nextN σ u φ) (u' :: l) (lev + rise u')

/-- The terms of an open window, in units of `2 ^ -κ`. -/
def Track.terms (ops : List Op) (T : Track) (c : Nat) : List (Nat × Nat) :=
  [(0, c * T.one), (rowOf ops (.gap T.op T.up), c * T.mul * 2 ^ B.κ)]

/-- The windows that start inside a run. -/
noncomputable def midsN (ops : List Op) : List Bool → Nat → List (Nat × Nat)
  | [], _ => []
  | [_], _ => []
  | u :: u' :: l, lev =>
    let φ := midForm u u' lev
    (0, B.aloneN φ) :: (B.track (.fresh false 0) (u' :: l) (lev + rise u')).terms B ops (B.weightN φ) ++ midsN ops (u' :: l) (lev + rise u')

def midsOk (ops : List Op) (top : Nat) : List Bool → Nat → Bool
  | [], _ => true
  | [_], _ => true
  | u :: u' :: l, lev =>
    B.aloneOk top (midForm u u' lev) && B.trackOk ops top (.fresh false 0) (u' :: l) (lev + rise u') &&
      midsOk ops top (u' :: l) (lev + rise u')

variable {B} {𝓖 : Grid} {top : Nat} {ops : List Op}

theorem worthN_track (G : Nat → Rat) (T : Track) (c : Nat) : worthN G (T.terms B ops c) * unitOf B.κ =
    c * (T.one * unitOf B.κ * G 0 + T.mul * G (rowOf ops (.gap T.op T.up))) := by
  have one := unitOf_mul B.κ
  rw [worthN, Track.terms, rsum_cons, rsum_cons, rsum_nil]
  push_cast at one ⊢
  generalize G 0 = x
  generalize G (rowOf ops (.gap T.op T.up)) = y
  generalize (2 : Rat) ^ B.κ = z at *
  generalize unitOf B.κ = u at *
  have : (c : Rat) * T.mul * z * y * u = c * T.mul * y * (z * u) := by grind
  grind

section
variable (ok : B.Ok top) (htop : 𝓖.top = top)
include ok htop

/-- An open window along a run costs at most what its track says. -/
theorem Ok.track_le {G : Nat → Rat} (hG : ∀ i, 0 ≤ G i) : ∀ {l : List Arc} {us : List Bool} {lev : Nat} {σ : Op}, 𝓖.Climbs l us lev →
    B.trackOk ops top σ us lev = true → worth ops G ((B.fares 𝓖).terms (B.coarse 𝓖) 𝓖 σ l) ≤
      (B.track σ us lev).one * unitOf B.κ * G 0 +
          (B.track σ us lev).mul * G (rowOf ops (.gap (B.track σ us lev).op (B.track σ us lev).up))
  | [], _, _, _, c, _ => c.elim
  | _ :: _, [], _, _, c, _ => by simp [Climbs] at c
  | [e], [u], _, σ, c, _ => by
    have c : 𝓖.rises e = u := c
    rw [Fares.terms, worth, rsum_cons, rsum_nil, c]
    show 1 * _ + 0 ≤ ((0 : Nat) : Rat) * _ * _ + ((1 : Nat) : Rat) * _
    rw [show ((0 : Nat) : Rat) = 0 from rfl, show ((1 : Nat) : Rat) = 1 from rfl]
    simp only [Rat.zero_mul, Rat.add_zero, Rat.zero_add]; exact Rat.le_refl
  | [_], _ :: _ :: _, _, _, c, _ => c.elim
  | _ :: _ :: _, [_], _, _, c, _ => c.elim
  | e :: e' :: l, u :: u' :: us, lev, σ, c, h => by
    obtain ⟨r, f, c⟩ := c
    simp only [trackOk, Bool.and_eq_true] at h
    have ih := track_le hG c h.2
    have shut := ok.shut_le htop (σ := σ) (up := u) (g := 𝓖.mid e e') (by rw [f]; exact h.1)
    rw [Fares.terms, worth, rsum_cons, go_eq, r, f, if_neg (by simp [midForm]), List.flatMap_cons, List.flatMap_nil, List.append_nil]
    rw [f] at shut
    show _ * G 0 + worth ops G (scale _ _) ≤ ((_ + _ * _ : Nat) : Rat) * _ * G 0 + ((_ * _ : Nat) : Rat) * _
    rw [worth_scale]
    have a := Rat.mul_le_mul_of_nonneg_right shut (hG 0)
    have b := Rat.mul_le_mul_of_nonneg_left ih (Rat.natCast_nonneg (a := B.factor σ u (midForm u u' lev)))
    push_cast at a b ⊢
    generalize worth ops G _ = x at *
    generalize (B.fares 𝓖).shut _ _ _ _ _ = s at *
    refine Rat.le_trans (add_le_add a b) ?_
    show _ ≤ (_ + _ * ((B.track _ _ _).one : Rat)) * _ * _ + _ * ((B.track _ _ _).mul : Rat) * _
    generalize G 0 = y
    generalize unitOf B.κ = v
    simp only [track]
    grind

end
end Book

/-! ## Signs, and which rows are used -/

/-- The number `k` is one of those that a door has, with `ins` gaps that end there and `outs` that start there. -/
def Key.In (ops : List Op) (ins outs : Nat) : Key → Prop
  | .one _ => True
  | .tot _ => True
  | .own σ => σ ∈ ops
  | .gap σ _ => σ ∈ ops
  | .sing γ => γ < ins
  | .mass k => k < outs

/-- A term with a factor that is not negative, for a number of the other kind. -/
def Term (ops : List Op) (ins outs : Nat) (own : Bool) (t : Key × Rat) : Prop := 0 ≤ t.2 ∧ t.1.isOwn = own ∧ t.1.In ops ins outs

theorem Term.scale {ops : List Op} {ins outs : Nat} {own : Bool} {c : Rat} (hc : 0 ≤ c) {l : List (Key × Rat)}
    (h : ∀ t ∈ l, Term ops ins outs own t) : ∀ t ∈ Grid.scale c l, Term ops ins outs own t := fun t ht => by
  obtain ⟨x, hx, rfl⟩ := List.mem_map.1 ht
  obtain ⟨a, b, c'⟩ := h x hx
  exact ⟨Rat.mul_nonneg hc a, b, c'⟩

/-- The parts of `midTerms` that depend on the gaps outside of the run. -/
def outer (𝓕 : Fees) (𝓖 : Grid) (π : Nat → Rat) (s : Nat) (r : Leg) : List Arc → List (Key × Rat)
  | [] => []
  | [_] => []
  | e :: e' :: l => 𝓕.beside 𝓖 π s r e e' l ++ outer 𝓕 𝓖 π s r (e' :: l)

namespace Book
variable {B : Book} {𝓖 : Grid} {π : Nat → Rat} {top : Nat} {ops : List Op}

section
variable (ok : (B.fares 𝓖).Ok 𝓖 π)
include ok

theorem shut_nonneg (σ : Op) (up : Bool) (g : Gap) : 0 ≤ (B.fares 𝓖).shut (B.coarse 𝓖) 𝓖 σ up g := by
  rw [shut_eq]
  refine Rat.mul_nonneg Rat.natCast_nonneg ?_
  dsimp only
  split
  · exact ok.window_nonneg _ _ _ _ _
  · refine Rat.mul_nonneg ?_ (Rat.pow_nonneg (show (0 : Rat) ≤ B.r from Rat.natCast_nonneg))
    split
    · split <;> exact peak_nonneg _ _
    · split
      · exact ok.outer_nonneg _
      · exact ok.inner_nonneg _

theorem alone_nonneg (g : Gap) : 0 ≤ ((B.fares 𝓖).meter 𝓖 π).alone g :=
  Rat.mul_nonneg (Rat.mul_nonneg Rat.natCast_nonneg Rat.natCast_nonneg) (ok.window_nonneg _ _ _ _ _)

theorem terms_good {ins outs : Nat} : ∀ {l : List Arc} {us : List Bool} {lev : Nat} {σ : Op}, 𝓖.Climbs l us lev →
    B.trackOk ops top σ us lev = true → ∀ t ∈ (B.fares 𝓖).terms (B.coarse 𝓖) 𝓖 σ l, Term ops ins outs false t
  | [], _, _, _, c, _ => c.elim
  | _ :: _, [], _, _, c, _ => by simp [Climbs] at c
  | [e], [u], _, σ, _, h => fun t ht => by
    rcases List.mem_singleton.1 ht with rfl
    exact ⟨show (0 : Rat) ≤ 1 by decide, rfl, List.contains_iff_mem.1 h⟩
  | [_], _ :: _ :: _, _, _, c, _ => c.elim
  | _ :: _ :: _, [_], _, _, c, _ => c.elim
  | e :: e' :: l, u :: u' :: us, lev, σ, c, h => by
    obtain ⟨r, f, c⟩ := c
    simp only [trackOk, Bool.and_eq_true] at h
    have ih := terms_good (ins := ins) (outs := outs) c h.2
    rw [Fares.terms, go_eq, r, f, if_neg (by simp [midForm]), List.flatMap_cons, List.flatMap_nil, List.append_nil]
    exact List.forall_mem_cons.2 ⟨⟨shut_nonneg ok _ _ _, rfl, trivial⟩, Term.scale Rat.natCast_nonneg ih⟩

end

theorem start_mid {e e' : Arc} {u u' : Bool} {lev : Nat} (h : 𝓖.form (𝓖.mid e e') = midForm u u' lev) :
    𝓖.startOp (𝓖.mid e e') = .fresh false 0 := by
  have a : decide ((𝓖.mid e e').start = 𝓖.near) = false := congrArg Form.near h
  have b : 𝓖.gapNeed (𝓖.mid e e') = 0 := congrArg Form.need h
  rw [startOp, a, b]

theorem mids_good (ok : (B.fares 𝓖).Ok 𝓖 π) {𝓕 : Fees} {s : Nat} {r : Leg} {ins outs : Nat} :
    ∀ {l : List Arc} {us : List Bool} {lev : Nat}, 𝓖.Climbs l us lev → B.midsOk ops top us lev = true →
      (∀ t ∈ outer 𝓕 𝓖 π s r l, Term ops ins outs false t) →
        ∀ t ∈ midTerms (B.fares 𝓖) (B.coarse 𝓖) 𝓕 𝓖 π s r l, Term ops ins outs false t
  | [], _, _, _, _, _ => fun _ h => absurd h List.not_mem_nil
  | [_], _, _, _, _, _ => fun _ h => absurd h List.not_mem_nil
  | _ :: _ :: _, [], _, c, _, _ => c.elim
  | _ :: _ :: _, [_], _, c, _, _ => c.elim
  | e :: e' :: l, u :: u' :: us, lev, c, h, out => by
    obtain ⟨_, f, c⟩ := c
    simp only [midsOk, Bool.and_eq_true] at h
    obtain ⟨o1, o2⟩ := List.forall_mem_append.1 out
    have ih := mids_good ok c h.2 o2
    have run := terms_good ok (ins := ins) (outs := outs) c h.1.2
    rw [midTerms, start_mid f, weight_eq]
    refine List.forall_mem_cons.2 ⟨⟨alone_nonneg ok _, rfl, trivial⟩, List.forall_mem_append.2 ⟨o1, List.forall_mem_append.2 ⟨?_, ih⟩⟩⟩
    exact Term.scale Rat.natCast_nonneg run

/-- The windows that start inside a run, without the single rivals beside its last arc. -/
theorem Ok.mids_le (ok : B.Ok top) (htop : 𝓖.top = top) {G : Nat → Rat} (hG : ∀ i, 0 ≤ G i) {𝓕 : Fees} {s : Nat} {r : Leg} :
    ∀ {l : List Arc} {us : List Bool} {lev : Nat}, 𝓖.Climbs l us lev → B.midsOk ops top us lev = true →
      worth ops G (midTerms (B.fares 𝓖) (B.coarse 𝓖) 𝓕 𝓖 π s r l) ≤
        worthN G (B.midsN ops us lev) * unitOf B.κ + worth ops G (outer 𝓕 𝓖 π s r l)
  | [], _, _, c, _ => c.elim
  | [_], [], _, c, _ => c.elim
  | [_], [_], _, _, _ => by
    simp only [midTerms, outer, midsN, worth, worthN, rsum_nil, Rat.zero_mul, Rat.add_zero]; exact Rat.le_refl
  | [_], _ :: _ :: _, _, c, _ => c.elim
  | _ :: _ :: _, [], _, c, _ => c.elim
  | _ :: _ :: _, [_], _, c, _ => c.elim
  | e :: e' :: l, u :: u' :: us, lev, c, h => by
    obtain ⟨_, f, c⟩ := c
    simp only [midsOk, Bool.and_eq_true] at h
    have ih := Ok.mids_le ok htop hG (𝓕 := 𝓕) (s := s) (r := r) c h.2
    have run := ok.track_le htop hG c h.1.2
    have alone := alone_le (π := π) (g := 𝓖.mid e e') (by rw [f]; exact h.1.1)
    have key := worthN_track (B := B) (ops := ops) G (B.track (.fresh false 0) (u' :: us) (lev + rise u')) (B.weightN (midForm u u' lev))
    rw [midTerms, start_mid f, weight_eq, outer, midsN]
    rw [f] at alone ⊢
    have app (a b : List (Key × Rat)) : worth ops G (a ++ b) = worth ops G a + worth ops G b := rsum_append ..
    have app' (a b : List (Nat × Nat)) : worthN G (a ++ b) = worthN G a + worthN G b := rsum_append ..
    have cons (k : Key) (c : Rat) (b : List (Key × Rat)) : worth ops G ((k, c) :: b) = c * G (rowOf ops k) + worth ops G b := rsum_cons ..
    have cons' (k c : Nat) (b : List (Nat × Nat)) : worthN G ((k, c) :: b) = (c : Rat) * G k + worthN G b := rsum_cons ..
    rw [cons, app, app, app, worth_scale, List.cons_append, cons', app', Rat.add_mul, Rat.add_mul, key]
    have a := Rat.mul_le_mul_of_nonneg_right alone (hG 0)
    have b := Rat.mul_le_mul_of_nonneg_left run (Rat.natCast_nonneg (a := B.weightN (midForm u u' lev)))
    show _ * G 0 + _ ≤ _
    grind

end Book

/-! ## The table -/

/-- The entries for a form of gaps, in units of `2 ^ -fine`. -/
structure GapRow where
  form : Form
  /-- `Fares.meter.alone`, `Fares.weight`, and the row of the state in which a window starts there. -/
  alone : Nat
  weight : Nat
  start : Nat
  /-- The terms for each state behind an own arc: two lists for each state, for a sideways arc and for one that rises. -/
  steps : List (List (Nat × Nat))
instance : Inhabited GapRow := ⟨⟨⟨false, false, 0, 0, 0, 0, 0⟩, 0, 0, 0, []⟩⟩

/-- The entries for a form of runs: the terms of the windows that start inside, and those for each state before the run. -/
structure RunRow where
  ups : List Bool
  lev : Nat
  mids : List (Nat × Nat)
  steps : List (List (Nat × Nat))
instance : Inhabited RunRow := ⟨⟨[], 0, [], []⟩⟩

structure Forms where
  ops : List Op
  gaps : Tree GapRow
  gapCount : Nat
  runs : Tree RunRow
  runCount : Nat

/-- The terms `t` in units of `2 ^ -fine` are at least the terms `c` in units of `2 ^ -κ`, where `e = κ - fine`. -/
def covers (e : Nat) : List (Nat × Nat) → List (Nat × Nat) → Bool
  | [], [] => true
  | (i, c) :: l, (i', t) :: l' => Nat.beq i i' && Nat.ble c (t * 2 ^ e) && covers e l l'
  | _, _ => false

namespace Forms
variable (T : Forms) (B : Book) (fine top : Nat)

/-- What an open window pays at a gap behind an own arc, and how it goes on. -/
noncomputable def gapTerms (σ : Op) (up : Bool) (φ : Form) : List (Nat × Nat) :=
  (0, B.shutN σ up φ) :: bif φ.far then [] else [(rowOf T.ops (.own (B.nextN σ up φ)), B.factor σ up φ * 2 ^ B.κ)]

noncomputable def gapOk (_ : Nat) (P : GapRow) : Bool :=
  let e := B.κ - fine
  B.aloneOk top P.form && Nat.ble (B.aloneN P.form) (P.alone * 2 ^ e) && Nat.ble (B.weightN P.form * 2 ^ fine) P.weight &&
    T.ops.contains (.fresh P.form.near P.form.need) && Nat.beq P.start (rowOf T.ops (.own (.fresh P.form.near P.form.need))) &&
      (List.range T.ops.length).all fun i => [false, true].all fun up => match T.ops[i]? with
        | some σ => B.stepOk top σ up P.form && T.ops.contains (B.nextN σ up P.form) &&
            covers e (T.gapTerms B σ up P.form) (P.steps.getD (2 * i + bif up then 1 else 0) [])
        | none => false

noncomputable def runOk (_ : Nat) (P : RunRow) : Bool :=
  let e := B.κ - fine
  B.midsOk T.ops top P.ups P.lev && covers e (B.midsN T.ops P.ups P.lev) P.mids &&
    (List.range T.ops.length).all fun i => match T.ops[i]? with
      | some σ => B.trackOk T.ops top σ P.ups P.lev &&
          covers e ((B.track σ P.ups P.lev).terms B T.ops 1) (P.steps.getD i [])
      | none => false

/-- The checks of the table. -/
noncomputable def ok : Bool :=
  Nat.ble fine B.κ && T.gaps.fills 0 T.gapCount && T.runs.fills 0 T.runCount && T.gaps.all (T.gapOk B fine top) &&
    T.runs.all (T.runOk B fine top)

noncomputable def gap (i : Nat) : GapRow := T.gaps.get i
noncomputable def run (i : Nat) : RunRow := T.runs.get i

variable {T B fine top}

/-- What the check of a form of gaps says. -/
structure GapFacts (T : Forms) (B : Book) (fine top : Nat) (P : GapRow) : Prop where
  aloneOk : B.aloneOk top P.form = true
  alone : B.aloneN P.form ≤ P.alone * 2 ^ (B.κ - fine)
  weight : B.weightN P.form * 2 ^ fine ≤ P.weight
  start : .fresh P.form.near P.form.need ∈ T.ops ∧ P.start = rowOf T.ops (.own (.fresh P.form.near P.form.need))
  steps : ∀ σ ∈ T.ops, ∀ up : Bool, B.stepOk top σ up P.form = true ∧ B.nextN σ up P.form ∈ T.ops ∧
    covers (B.κ - fine) (T.gapTerms B σ up P.form) (P.steps.getD (2 * T.ops.idxOf σ + bif up then 1 else 0) []) = true

structure RunFacts (T : Forms) (B : Book) (fine top : Nat) (P : RunRow) : Prop where
  midsOk : B.midsOk T.ops top P.ups P.lev = true
  mids : covers (B.κ - fine) (B.midsN T.ops P.ups P.lev) P.mids = true
  steps : ∀ σ ∈ T.ops, B.trackOk T.ops top σ P.ups P.lev = true ∧
    covers (B.κ - fine) ((B.track σ P.ups P.lev).terms B T.ops 1) (P.steps.getD (T.ops.idxOf σ) []) = true

structure Facts (T : Forms) (B : Book) (fine top : Nat) : Prop where
  small : fine ≤ B.κ
  gaps : ∀ i < T.gapCount, GapFacts T B fine top (T.gap i)
  runs : ∀ i < T.runCount, RunFacts T B fine top (T.run i)

private theorem at_idx {ops : List Op} {σ : Op} (h : σ ∈ ops) : ops.idxOf σ < ops.length ∧ ops[ops.idxOf σ]? = some σ := by
  refine ⟨List.idxOf_lt_length_iff.2 h, ?_⟩
  induction ops with
  | nil => cases h
  | cons a ops ih =>
    cases e : a == σ with
    | true => simp [List.idxOf_cons, eq_of_beq e]
    | false =>
      rcases List.mem_cons.1 h with rfl | h
      · simp at e
      · simpa [List.idxOf_cons, e] using ih h

/-- The converse of `Tree.all_get`. -/
private theorem all_of_get {α : Type} [Inhabited α] {t : Tree α} {p : Nat → α → Bool} {lo hi : Nat} (h : t.fills lo hi = true)
    (hp : ∀ i, lo ≤ i → i < hi → p i (t.get i) = true) : t.all p = true := by
  induction t generalizing lo hi with
  | leaf => rfl
  | node l k a r il ir =>
    simp only [Tree.fills_node, Bool.and_eq_true] at h
    have low := Tree.fills_le h.1
    have high := Tree.fills_le h.2
    rw [Tree.all_node, Bool.and_eq_true, Bool.and_eq_true]
    refine ⟨⟨il h.1 fun i a b => ?_, ?_⟩, ir h.2 fun i a b => ?_⟩
    · have := hp i a (by omega); rwa [Tree.get_node, if_neg (by omega), if_pos b] at this
    · have := hp k low (by omega); rwa [Tree.get_node, if_pos rfl] at this
    · have := hp i (by omega) b; rwa [Tree.get_node, if_neg (by omega), if_neg (by omega)] at this

/-- The checks of the table, one form at a time.  For large distances the kernel cannot keep the numbers of all forms at once. -/
theorem ok_parts (shape : (Nat.ble fine B.κ && T.gaps.fills 0 T.gapCount && T.runs.fills 0 T.runCount) = true)
    (gaps : ∀ i < T.gapCount, T.gapOk B fine top i (T.gap i) = true) (runs : ∀ i < T.runCount, T.runOk B fine top i (T.run i) = true) :
    T.ok B fine top = true := by
  have s := shape
  simp only [Bool.and_eq_true] at s
  rw [ok, shape, all_of_get s.1.2 fun i _ h => gaps i h, all_of_get s.2 fun i _ h => runs i h]; rfl

theorem facts (h : T.ok B fine top = true) : T.Facts B fine top := by
  simp only [ok, Bool.and_eq_true, Nat.ble_eq] at h
  obtain ⟨⟨⟨⟨le, fg⟩, fr⟩, g⟩, r⟩ := h
  refine ⟨le, fun i hi => ?_, fun i hi => ?_⟩
  · have := Tree.all_get fg g i (Nat.zero_le _) hi
    simp only [gapOk, Bool.and_eq_true, Nat.ble_eq, Nat.beq_eq, List.all_eq_true] at this
    obtain ⟨⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e⟩, f⟩ := this
    refine ⟨a, b, c, ⟨List.contains_iff_mem.1 d, e⟩, fun σ hσ up => ?_⟩
    obtain ⟨lt, eq⟩ := at_idx hσ
    have := f _ (List.mem_range.2 lt) up (by cases up <;> simp)
    rw [eq] at this
    simp only [Bool.and_eq_true] at this
    exact ⟨this.1.1, List.contains_iff_mem.1 this.1.2, this.2⟩
  · have := Tree.all_get fr r i (Nat.zero_le _) hi
    simp only [runOk, Bool.and_eq_true, List.all_eq_true] at this
    obtain ⟨⟨a, b⟩, f⟩ := this
    refine ⟨a, b, fun σ hσ => ?_⟩
    obtain ⟨lt, eq⟩ := at_idx hσ
    have := f _ (List.mem_range.2 lt)
    rw [eq] at this
    simp only [Bool.and_eq_true] at this
    exact this

theorem scale_le {κ c t : Nat} (le : fine ≤ κ) (h : c ≤ t * 2 ^ (κ - fine)) : (c : Rat) * unitOf κ ≤ t * unitOf fine := by
  have u0 := Rat.le_of_lt (unitOf_pos κ)
  have a := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 h) u0
  have e : κ = (κ - fine) + fine := by omega
  have s : unitOf κ = unitOf (κ - fine) * unitOf fine := by rw [← Route.unit_mul]; exact congrArg unitOf e
  have one := unitOf_mul (κ - fine)
  rw [Rat.natCast_mul] at a
  refine Rat.le_trans a ?_
  rw [s]
  generalize unitOf (κ - fine) = u at *
  generalize ((2 ^ (κ - fine) : Nat) : Rat) = z at *
  have : (t : Rat) * z * (u * unitOf fine) = t * (z * u) * unitOf fine := by grind
  rw [this, one, Rat.mul_one]; exact Rat.le_refl

theorem covers_le {κ : Nat} (le : fine ≤ κ) {G : Nat → Rat} (hG : ∀ i, 0 ≤ G i) {c t : List (Nat × Nat)} (h :
    covers (κ - fine) c t = true) :
    worthN G c * unitOf κ ≤ worthN G t * unitOf fine := by
  induction c generalizing t with
  | nil =>
    cases t with
    | nil => simp only [worthN, rsum_nil, Rat.zero_mul]; exact Rat.le_refl
    | cons => simp [covers] at h
  | cons x c ih =>
    cases t with
    | nil => simp [covers] at h
    | cons y t =>
      obtain ⟨i, c0⟩ := x
      obtain ⟨j, t0⟩ := y
      simp only [covers, Bool.and_eq_true, Nat.beq_eq, Nat.ble_eq] at h
      obtain ⟨⟨rfl, a⟩, b⟩ := h
      have := ih b
      have := Rat.mul_le_mul_of_nonneg_right (scale_le le a) (hG i)
      simp only [worthN, rsum_cons, Rat.add_mul] at *
      grind

end Forms

namespace Forms
variable {T : Forms} {B : Book} {𝓖 : Grid} {fine top : Nat} {π : Nat → Rat}

theorem worth_cons (ops : List Op) (G : Nat → Rat) (k : Key) (c : Rat) (l : List (Key × Rat)) :
    worth ops G ((k, c) :: l) = c * G (rowOf ops k) + worth ops G l := rsum_cons ..
theorem worthN_cons (G : Nat → Rat) (k c : Nat) (l : List (Nat × Nat)) : worthN G ((k, c) :: l) = (c : Rat) * G k + worthN G l :=
    rsum_cons ..

section
variable (F : T.Facts B fine top) (ok : B.Ok top) (htop : 𝓖.top = top) (fares : (B.fares 𝓖).Ok 𝓖 π)
include F ok htop fares

/-- **What the row of a gap says.** -/
theorem Facts.gap_ok {i : Nat} (hi : i < T.gapCount) {g : Gap} (h : 𝓖.form g = (T.gap i).form) {G : Nat → Rat} (hG : ∀ i, 0 ≤ G i) :
    ((B.fares 𝓖).meter 𝓖 π).alone g ≤ (T.gap i).alone * unitOf fine ∧ (B.fares 𝓖).weight 𝓖 g ≤ (T.gap i).weight * unitOf fine ∧
      𝓖.startOp g ∈ T.ops ∧ (T.gap i).start = rowOf T.ops (.own (𝓖.startOp g)) ∧
        ∀ σ ∈ T.ops, ∀ up : Bool,
          let terms := (Key.one true, (B.fares 𝓖).shut (B.coarse 𝓖) 𝓖 σ up g) :: ((B.fares 𝓖).go 𝓖 σ up g).map fun t => (Key.own t.1, t.2)
          worth T.ops G terms ≤ worthN G ((T.gap i).steps.getD (2 * T.ops.idxOf σ + bif up then 1 else 0) []) * unitOf fine ∧
            ∀ ins outs, ∀ t ∈ terms, Term T.ops ins outs true t := by
  have P := F.gaps i hi
  have one := unitOf_mul B.κ
  have start : 𝓖.startOp g = .fresh (T.gap i).form.near (T.gap i).form.need := by rw [← h]; rfl
  refine ⟨?_, ?_, start ▸ P.start.1, start ▸ P.start.2, fun σ hσ up => ?_⟩
  · refine Rat.le_trans (Book.alone_le (by rw [h]; exact P.aloneOk)) ?_
    rw [h]; exact scale_le F.small P.alone
  · have u := unitOf_mul fine
    have a := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 P.weight) (Rat.le_of_lt (unitOf_pos fine))
    rw [Book.weight_eq, h]
    rwa [Rat.natCast_mul, Rat.mul_assoc, u, Rat.mul_one] at a
  · obtain ⟨step, mem, cov⟩ := P.steps σ hσ up
    have shut := ok.shut_le htop (σ := σ) (up := up) (g := g) (by rw [h]; exact step)
    have cov := covers_le F.small hG cov
    rw [h] at shut
    have nonneg := Book.shut_nonneg fares σ up g
    dsimp only
    rw [Book.go_eq, h]
    refine ⟨Rat.le_trans ?_ cov, fun ins outs t ht => ?_⟩
    · rw [gapTerms, worth_cons, worthN_cons, Rat.add_mul]
      have a := Rat.mul_le_mul_of_nonneg_right shut (hG 0)
      refine add_le_add (by show _ * G 0 ≤ _ * G 0 * _; grind) ?_
      cases far : (T.gap i).form.far with
      | true => simp only [if_true, cond_true, List.map_nil, worth, worthN, rsum_nil, Rat.zero_mul]; exact Rat.le_refl
      | false =>
        rw [if_neg (by decide), cond_false, List.map_cons, List.map_nil, worth_cons, worthN_cons]
        simp only [worth, worthN, rsum_nil, Rat.add_zero]
        generalize G (rowOf T.ops _) = y
        rw [Rat.natCast_mul]
        generalize ((B.factor σ up (T.gap i).form : Nat) : Rat) = f
        generalize ((2 ^ B.κ : Nat) : Rat) = z at *
        rw [show f * z * y * unitOf B.κ = f * y * (z * unitOf B.κ) by grind, one, Rat.mul_one]; exact Rat.le_refl
    · rcases List.mem_cons.1 ht with rfl | ht
      · exact ⟨nonneg, rfl, trivial⟩
      · cases far : (T.gap i).form.far with
        | true => rw [far, if_pos rfl, List.map_nil] at ht; exact absurd ht List.not_mem_nil
        | false =>
          rw [far, if_neg (by decide), List.map_cons, List.map_nil] at ht
          rcases List.mem_singleton.1 ht with rfl
          exact ⟨Rat.natCast_nonneg, rfl, mem⟩

/-- **What the row of a run says.** -/
theorem Facts.run_ok {i : Nat} (hi : i < T.runCount) {l : List Arc} (c : 𝓖.Climbs l (T.run i).ups (T.run i).lev) {G : Nat → Rat}
    (hG : ∀ i, 0 ≤ G i) :
    (∀ σ ∈ T.ops, worth T.ops G ((B.fares 𝓖).terms (B.coarse 𝓖) 𝓖 σ l) ≤ worthN G ((T.run i).steps.getD (T.ops.idxOf σ) []) * unitOf fine ∧
      ∀ ins outs, ∀ t ∈ (B.fares 𝓖).terms (B.coarse 𝓖) 𝓖 σ l, Term T.ops ins outs false t) ∧
    ∀ 𝓕 s r, worth T.ops G (midTerms (B.fares 𝓖) (B.coarse 𝓖) 𝓕 𝓖 π s r l) ≤
        worthN G (T.run i).mids * unitOf fine + worth T.ops G (outer 𝓕 𝓖 π s r l) ∧
      ∀ ins outs, (∀ t ∈ outer 𝓕 𝓖 π s r l, Term T.ops ins outs false t) →
        ∀ t ∈ midTerms (B.fares 𝓖) (B.coarse 𝓖) 𝓕 𝓖 π s r l, Term T.ops ins outs false t := by
  have P := F.runs i hi
  refine ⟨fun σ hσ => ?_, fun 𝓕 s r => ⟨?_, fun ins outs => Book.mids_good fares c P.midsOk⟩⟩
  · obtain ⟨good, cov⟩ := P.steps σ hσ
    refine ⟨Rat.le_trans (ok.track_le htop hG c good) (Rat.le_trans ?_ (covers_le F.small hG cov)),
        fun ins outs => Book.terms_good fares c good⟩
    rw [Book.worthN_track, show ((1 : Nat) : Rat) = 1 from rfl, Rat.one_mul]; exact Rat.le_refl
  · exact Rat.le_trans (Book.Ok.mids_le ok htop hG c P.midsOk) (add_le_add (covers_le F.small hG P.mids) Rat.le_refl)

end
end Forms

end Grid
end LerProof
