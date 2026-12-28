import LerProof.Forms
/-!
# The table of a certificate

`Account` has the rows for all numbers of `Grid.ledger` at each door, and the checks here say that they satisfy
`Ledger.Holds`.  The rows of a door are one number, with `span` lanes for each row.  For the numbers of the parts to which
the first run belongs the lanes are in the opposite order, so that all sums over the runs are sums of shifted rows.  The two
kinds of rows take turns: the row `i` of the first kind is followed by the row `i` of the second one.
-/
namespace LerProof
open DecoderProof
namespace Grid
open Tables (cut)

structure Account where
  route : Route
  forms : Forms
  /-- The bits of a lane, and those of each value. -/
  width : Nat
  bits : Nat
  /-- The rows of each door, for the parts to which the first run belongs and for those for which it is a gap in turn. -/
  pages : Tree Nat
  /-- The form of the empty gap at the far side. -/
  last : Nat

namespace Account
variable (A : Account)

abbrev ops : List Op := A.forms.ops
abbrev fine : Nat := A.route.ruler.fine

/-- The number of lanes. -/
def span : Nat := 2 * A.route.mid + 1

/-- The largest value of a lane. -/
def cap : Nat := 2 ^ A.bits - 1

noncomputable def page (s : Nat) : Nat := A.pages.get (bif Nat.blt s A.route.count then s else 0)

noncomputable def row (own : Bool) (s i : Nat) : Nat := cut (A.width * A.span) (A.page s) (2 * i + bif own then 0 else 1)

/-- A limit for the number of rows of each kind. -/
noncomputable def rows (s : Nat) : Nat :=
  2 + 2 * A.ops.length + (A.route.stop s).ins.length + (A.route.stop s).outs.length + (A.route.stop s).tailCount

/-- The two copies of a row of the next door that a run needs. -/
def copies (own : Bool) (l : Lot) : Nat :=
  let m := A.route.mid
  bif own then l.lo * 2 ^ (A.width * l.turn) + l.hi * 2 ^ (A.width * (l.turn + 1))
  else l.lo * 2 ^ (A.width * (2 * m - l.turn + 1)) + l.hi * 2 ^ (A.width * (2 * m - l.turn))

/-- The sum over all runs from a door, and a limit for its lanes. -/
noncomputable def sums (own : Bool) (s : Nat) (ts : Fan → Lot → List (Nat × Nat)) : Nat :=
  ((A.route.stop s).fans.map fun f => (f.lots.map fun l => A.copies own l * dot (A.row (!own) f.next) (ts f l)).sum).sum
noncomputable def caps (s : Nat) (ts : Fan → Lot → List (Nat × Nat)) : Nat :=
  ((A.route.stop s).fans.map fun f => (f.lots.map fun l => (l.lo + l.hi) * dot (fun _ => A.cap) (ts f l)).sum).sum

/-- The rows of a door are small enough. -/
noncomputable def pageOk (s : Nat) : Bool :=
  let n := A.span * (2 * A.rows s)
  let u := ones A.width n
  Tables.fits A.width n (2 ^ (A.width - 1) * u) (A.page s) (A.cap * u)

/-- The value of a row in the lane `j`. -/
noncomputable def val (own : Bool) (s i : Nat) (j : Int) : Nat :=
  if j.natAbs ≤ A.route.mid then lane A.width (A.row own s i) (if own then A.route.mid - j else A.route.mid + j).toNat else 0

theorem val_zero (own : Bool) (s i : Nat) : A.val own s i 0 = cut A.width (A.row own s i) A.route.mid := by
  have e : (if own = true then (A.route.mid : Int) - 0 else A.route.mid + 0).toNat = A.route.mid := by cases own <;> simp
  rw [val, if_pos (show (0 : Int).natAbs ≤ A.route.mid from Nat.zero_le _), e]; rfl

/-- The table for `Ledger.bound`. -/
noncomputable def X (k : Key) (s : Nat) (j : Int) : Rat := A.val k.isOwn s (rowOf A.ops k) j * unitOf (A.route.stop s).exp

/-- The two values that a run needs in the lane `j`. -/
noncomputable def pair (own : Bool) (j : Int) (f : Fan) (l : Lot) (i : Nat) : Nat :=
  let shift : Int := (l.turn : Int) - A.route.mid
  l.lo * A.val (!own) f.next i (-(j + shift)) + l.hi * A.val (!own) f.next i (-(j + shift + 1))

variable {A}

/-- The widths fit together. -/
def Wide (A : Account) : Prop := 0 < A.width ∧ A.bits + A.route.base + A.fine < A.width

theorem page_lane (wide : A.Wide) {s : Nat} (h : A.pageOk s = true) (q : Nat) : lane A.width (A.page s) q ≤ A.cap := by
  have w0 := wide.1
  have c : A.cap < 2 ^ A.width := by
    have := Nat.pow_lt_pow_right (show 1 < 2 by decide) (show A.bits < A.width by have := wide.2; omega)
    have := Nat.two_pow_pos A.width
    rw [cap]; omega
  rw [pageOk, ones_eq w0, fill_times, fill_times] at h
  obtain ⟨lt, le⟩ := Tables.fits_sound w0 (Nat.le_refl _) h
  by_cases hq : q < A.span * (2 * A.rows s)
  · have := le _ hq
    rwa [lane_fill c, if_pos hq] at this
  · rw [lane_eq_zero lt (by omega)]; exact Nat.zero_le _

theorem page_le (wide : A.Wide) {own : Bool} {s : Nat} (h : A.pageOk s = true) (i q : Nat) : lane A.width (A.row own s i) q ≤
    A.cap := by
  show lane A.width (A.page s >>> (A.width * A.span * (2 * i + bif own then 0 else 1)) % 2 ^ (A.width * A.span)) q ≤ _
  rw [lane_mod]; split
  · rw [Nat.mul_assoc, lane_shiftRight]; exact page_lane wide h _
  · exact Nat.zero_le _

/-- Above its lanes a row is empty. -/
theorem row_over (own : Bool) (s i : Nat) {q : Nat} (h : A.span ≤ q) : lane A.width (A.row own s i) q = 0 := by
  show lane A.width (A.page s >>> (A.width * A.span * (2 * i + bif own then 0 else 1)) % 2 ^ (A.width * A.span)) q = 0
  rw [lane_mod, if_neg (by omega)]

/-- What the lanes of the two copies are. -/
theorem copies_lane {own : Bool} {j : Int} (hj : j.natAbs ≤ A.route.mid) {f : Fan} {l : Lot} (turn : l.turn + 1 ≤ 2 * A.route.mid) (i :
    Nat) :
    let q := (if own then A.route.mid - j else A.route.mid + j).toNat + bif own then A.route.mid else A.route.mid + 1
    let x := lane A.width (A.row (!own) f.next i)
    (l.lo * Fits.up x (bif own then l.turn else 2 * A.route.mid - l.turn + 1) q +
      l.hi * Fits.up x (bif own then l.turn + 1 else 2 * A.route.mid - l.turn) q) = A.pair own j f l i := by
  have one (a q : Nat) (z : Int) (hz : own = true ∧ (q : Int) - a = A.route.mid + z ∨ own = false ∧ (q : Int) - a = A.route.mid - z) :
      Fits.up (lane A.width (A.row (!own) f.next i)) a q = A.val (!own) f.next i z := by
    rw [Fits.up, val]
    rcases hz with ⟨rfl, hz⟩ | ⟨rfl, hz⟩
    · by_cases hq : q < a
      · rw [if_pos hq, if_neg (by omega)]
      · rw [if_neg hq]
        by_cases h : z.natAbs ≤ A.route.mid
        · rw [if_pos h]; simp only [Bool.not_true, Bool.false_eq_true, if_false]; congr 1; omega
        · rw [if_neg h]; exact row_over _ _ _ (by rw [span]; omega)
    · by_cases hq : q < a
      · rw [if_pos hq, if_neg (by omega)]
      · rw [if_neg hq]
        by_cases h : z.natAbs ≤ A.route.mid
        · rw [if_pos h]; simp only [Bool.not_false, if_true]; congr 1; omega
        · rw [if_neg h]; exact row_over _ _ _ (by rw [span]; omega)
  dsimp only
  rw [pair]
  cases own with
  | true =>
    simp only [cond_true, if_true]
    rw [one _ _ (-(j + ((l.turn : Int) - A.route.mid))) (Or.inl ⟨rfl, by omega⟩),
      one _ _ (-(j + ((l.turn : Int) - A.route.mid) + 1)) (Or.inl ⟨rfl, by omega⟩)]
  | false =>
    simp only [cond_false, Bool.false_eq_true, if_false]
    rw [one _ _ (-(j + ((l.turn : Int) - A.route.mid))) (Or.inr ⟨rfl, by omega⟩),
      one _ _ (-(j + ((l.turn : Int) - A.route.mid) + 1)) (Or.inr ⟨rfl, by omega⟩)]

/-- Where the lane `j` of a row is. -/
def spot (A : Account) (own : Bool) (j : Int) : Nat := (if own then A.route.mid - j else A.route.mid + j).toNat

theorem sums_fits (wide : A.Wide) {own : Bool} {s : Nat} {ts : Fan → Lot → List (Nat × Nat)}
    (pages : ∀ f ∈ (A.route.stop s).fans, A.pageOk f.next = true) :
    Fits A.width (A.sums own s ts) (fun q => ((A.route.stop s).fans.map fun f => (f.lots.map fun l => dot (fun i =>
      l.lo * Fits.up (lane A.width (A.row (!own) f.next i)) (bif own then l.turn else 2 * A.route.mid - l.turn + 1) q +
        l.hi * Fits.up (lane A.width (A.row (!own) f.next i)) (bif own then l.turn + 1 else 2 * A.route.mid - l.turn) q)
          (ts f l)).sum).sum) (A.caps s ts) := by
    refine Fits.sum fun f hf => Fits.sum fun l _ => ?_
    have := (Fits.dot (page_le (own := !own) wide (pages f hf)) (ts f l)).two l.lo l.hi
      (bif own then l.turn else 2 * A.route.mid - l.turn + 1)
      (bif own then l.turn + 1 else 2 * A.route.mid - l.turn)
    have e : A.copies own l = l.lo * 2 ^ (A.width * bif own then l.turn else 2 * A.route.mid - l.turn + 1) +
        l.hi * 2 ^ (A.width * bif own then l.turn + 1 else 2 * A.route.mid - l.turn) := by cases own <;> rfl
    rw [e]
    refine ⟨fun q => ?_, fun lt q => ?_⟩
    · have := this.le q; rwa [up_dot, up_dot, dot_two] at this
    · have := this.lanes lt q; rwa [up_dot, up_dot, dot_two] at this

/-- **The lanes of the sum over the runs.** -/
theorem sums_lane (wide : A.Wide) {own : Bool} {s : Nat} {ts : Fan → Lot → List (Nat × Nat)} (small : A.caps s ts < 2 ^ A.width)
    (pages : ∀ f ∈ (A.route.stop s).fans, A.pageOk f.next = true)
    (turns : ∀ f ∈ (A.route.stop s).fans, ∀ l ∈ f.lots, l.turn + 1 ≤ 2 * A.route.mid) {j : Int} (hj : j.natAbs ≤ A.route.mid) :
    lane A.width (A.sums own s ts >>> (A.width * bif own then A.route.mid else A.route.mid + 1)) (A.spot own j) =
      ((A.route.stop s).fans.map fun f => (f.lots.map fun l => dot (A.pair own j f l) (ts f l)).sum).sum := by
  rw [lane_shiftRight, (sums_fits wide pages).lanes small]
  refine congrArg List.sum (List.map_congr_left fun f hf => congrArg List.sum (List.map_congr_left fun l hl => ?_))
  show dot _ (ts f l) = _
  congr 1
  funext i
  exact copies_lane hj (turns f hf l hl) i

/-- The lanes of a row with a power of two as factor. -/
theorem row_lane (wide : A.Wide) {own : Bool} {s i e : Nat} (page : A.pageOk s = true) (small : e ≤ A.route.base + A.fine)
    {j : Int} (hj : j.natAbs ≤ A.route.mid) : lane A.width (A.row own s i * 2 ^ e) (A.spot own j) = A.val own s i j * 2 ^ e := by
  have cap := page_le (own := own) wide page i
  have b : 2 ^ e * A.cap < 2 ^ A.width := by
    have := wide.2
    have c : A.cap < 2 ^ A.bits := by have := Nat.two_pow_pos A.bits; rw [Account.cap]; omega
    refine Nat.lt_of_lt_of_le ((Nat.mul_lt_mul_left (Nat.two_pow_pos e)).2 c) ?_
    rw [← Nat.pow_add]; exact Nat.pow_le_pow_right (by decide) (by omega)
  rw [Nat.mul_comm, lane_mul fun q => Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ (cap q)) b, val, if_pos hj, Nat.mul_comm]; rfl

theorem spot_lt {own : Bool} {j : Int} (hj : j.natAbs ≤ A.route.mid) : A.spot own j < A.span := by rw [spot, span]; split <;> omega

/-- The row `i` of the door `s` is at least the sum over the runs. -/
def RowOk (A : Account) (own : Bool) (s i : Nat) (ts : Fan → Lot → List (Nat × Nat)) : Prop := ∀ j : Int, j.natAbs ≤ A.route.mid →
  ((A.route.stop s).fans.map fun f => (f.lots.map fun l => dot (A.pair own j f l) (ts f l)).sum).sum ≤
    A.val own s i j * 2 ^ (A.route.base + A.fine)

/-- **A comparison of lanes says that a row is a limit of the sum over the runs.** -/
theorem row_ok (wide : A.Wide) {own : Bool} {s i : Nat} {ts : Fan → Lot → List (Nat × Nat)} (small : A.caps s ts < 2 ^ A.width)
    (le : ∀ q < A.span, lane A.width (A.sums own s ts >>> (A.width * bif own then A.route.mid else A.route.mid + 1)) q ≤
      lane A.width (A.row own s i * 2 ^ (A.route.base + A.fine)) q)
    (pages : ∀ f ∈ (A.route.stop s).fans, A.pageOk f.next = true) (page : A.pageOk s = true)
    (turns : ∀ f ∈ (A.route.stop s).fans, ∀ l ∈ f.lots, l.turn + 1 ≤ 2 * A.route.mid) : A.RowOk own s i ts := fun j hj => by
  have key := le _ (spot_lt (own := own) hj)
  rwa [sums_lane wide small pages turns hj, row_lane wide page (Nat.le_refl _) hj] at key

end Account

namespace Account
variable {A : Account} {calm : Nat → Fan → Lot → Nat}

theorem X_nonneg (k : Key) (s : Nat) (j : Int) : 0 ≤ A.X k s j := Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (unitOf_pos _))

/-- **A checked row is what the ledger needs**, if the terms of the check are at least those of the ledger. -/
theorem holds_of (F : A.route.Facts) {𝓥 : Ledger Key} {k : Key} {s : Nat}
    {ts : Fan → Lot → List (Nat × Nat)} (h : A.RowOk k.isOwn s (rowOf A.ops k) ts)
    (inner : (A.route.stop s).place ≠ A.route.sheet.n)
    (le : ∀ f ∈ (A.route.stop s).fans, ∀ l ∈ f.lots, ∀ G : Nat → Rat, (∀ i, 0 ≤ G i) →
      worth A.ops G (𝓥.next k s (A.route.leg calm s f l)) ≤ worthN G (ts f l) * unitOf A.fine)
    (kind : ∀ f ∈ (A.route.stop s).fans, ∀ l ∈ f.lots, ∀ t ∈ 𝓥.next k s (A.route.leg calm s f l), t.1.isOwn = !k.isOwn) :
    𝓥.Holds (A.route.plan calm) A.route.lanes A.route.sheet.n A.X k s := fun j => by
  refine ⟨X_nonneg _ _ _, fun hj => ?_⟩
  have hj : j.natAbs ≤ A.route.mid := hj
  have row := h j hj
  rw [if_neg (show ¬ (A.route.plan calm s).place = A.route.sheet.n from inner), Rat.zero_add]
  let u := unitOf (A.route.base + (A.route.stop s).exp) * unitOf A.fine
  have u0 : 0 ≤ u := Rat.le_of_lt (Rat.mul_pos (unitOf_pos _) (unitOf_pos _))
  have top : A.X k s j = (A.val k.isOwn s (rowOf A.ops k) j * 2 ^ (A.route.base + A.fine) : Nat) * u := by
    have one := unitOf_mul (A.route.base + A.fine)
    rw [X, Rat.natCast_mul, show u = unitOf (A.route.base + A.fine) * unitOf (A.route.stop s).exp by
      simp only [u, Route.unit_mul]; grind, Rat.mul_assoc, ← Rat.mul_assoc _ (unitOf (A.route.base + A.fine)), one, Rat.one_mul]
  rw [top]
  refine Rat.le_trans ?_ (Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 row) u0)
  rw [show (A.route.plan calm s).runs = (A.route.stop s).fans.flatMap fun f => f.lots.map (A.route.leg calm s f) from rfl, rsum_flatMap]
  refine rsum_le_sum fun f hf => ?_
  rw [rsum_map]
  refine rsum_le_sum fun l hl => ?_
  have small := ((F.stop s).fans f hf).exp
  let r := A.route.leg calm s f l
  let V (i : Nat) (z : Int) : Rat := A.val (!k.isOwn) f.next i z * unitOf (A.route.stop f.next).exp
  have V0 (i : Nat) (z : Int) : 0 ≤ V i z := Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (unitOf_pos _))
  let G (i : Nat) : Rat := r.lo * V i (-(j + r.shift)) + r.hi * V i (-(j + r.shift + 1))
  have G0 (i : Nat) : 0 ≤ G i := by
    have pos (x : Nat) (e : Nat) : 0 ≤ (x : Rat) * unitOf e := Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (unitOf_pos _))
    exact Rat.add_nonneg (Rat.mul_nonneg (pos l.lo _) (V0 _ _)) (Rat.mul_nonneg (pos l.hi _) (V0 _ _))
  have a := le f hf l hl G G0
  refine Rat.le_trans ?_ (Rat.le_trans a ?_)
  · rw [worth]
    refine rsum_le fun t ht => ?_
    have := kind f hf l hl t ht
    show t.2 * (r.lo * (A.val t.1.isOwn f.next _ _ * _) + r.hi * (A.val t.1.isOwn f.next _ _ * _)) ≤ _
    rw [this]; exact Rat.le_refl
  · have split : unitOf (A.route.base + (A.route.stop s).exp - (A.route.stop f.next).exp) * unitOf (A.route.stop f.next).exp =
        unitOf (A.route.base + (A.route.stop s).exp) := by rw [← Route.unit_mul]; congr 1; omega
    have each (i : Nat) : G i = (A.pair k.isOwn j f l i : Nat) * unitOf (A.route.base + (A.route.stop s).exp) := by
      show (l.lo : Rat) * _ * _ + (l.hi : Rat) * _ * _ = _
      rw [pair, Rat.natCast_add, Rat.natCast_mul, Rat.natCast_mul, ← split]
      show _ = ((l.lo : Rat) * (A.val _ _ _ (-(j + r.shift)) : Nat) + (l.hi : Rat) * (A.val _ _ _ (-(j + r.shift + 1)) : Nat)) * _
      simp only [V]
      grind
    have sum (l' : List (Nat × Nat)) : worthN G l' = (dot (A.pair k.isOwn j f l) l' : Nat) * unitOf (A.route.base +
        (A.route.stop s).exp) := by
      induction l' with
      | nil => simp [worthN, dot]
      | cons t l' ih =>
        simp only [worthN, dot, rsum_cons, List.map_cons, List.sum_cons] at *
        rw [ih, each, Rat.natCast_add, Rat.natCast_mul]; grind
    rw [sum, Rat.mul_assoc]; exact Rat.le_refl

end Account

/-! ## The terms of each number -/

namespace Account
variable (A : Account)

/-- The level of a place. -/
def levelN (x : Nat) : Nat :=
  let S := A.route.sheet
  bif Nat.beq x (S.n + 1) then 0 else bif Nat.beq x S.n then S.top else (S.pos x).l

/-- The gap between two doors has the form of its row. -/
noncomputable def gapFormOk (S : Stop) (f : Fan) : Bool :=
  let t := A.route.stop f.next
  let φ := (A.forms.gap f.form).form
  Nat.blt f.form A.forms.gapCount && (φ.near == Nat.beq S.place (A.route.sheet.n + 1)) && (φ.far == Nat.beq t.place A.route.sheet.n) &&
    Nat.beq φ.starts (bif Nat.beq S.place S.back then 1 else 2) && Nat.beq φ.stops (bif Nat.beq t.place t.ahead then 1 else 2) &&
      Nat.beq φ.need f.flat && Nat.beq φ.lev (A.levelN t.place - A.levelN S.place) && Nat.beq φ.top (A.levelN t.place)

/-- The arcs rise as `us` says. -/
def sameUps : List Arc → List Bool → Bool
  | [], [] => true
  | a :: l, u :: us => (A.route.goesUp a == u) && sameUps l us
  | _, _ => false

noncomputable def runFormOk (f : Fan) (l : Lot) : Bool :=
  let P := A.forms.run f.run
  Nat.blt f.run A.forms.runCount && A.sameUps l.arcs P.ups && match l.arcs with
    | a :: _ :: _ => Nat.beq (A.levelN a.head) P.lev
    | _ => true

/-- The row of a class of gaps that start at a door. -/
def massRow (k : Nat) : Nat := 2 + 2 * A.ops.length + k

/-- One for each class, with a price. -/
noncomputable def byClass (t : Nat) (price : Nat → Nat) : List (Nat × Nat) :=
  (List.range (A.route.stop t).outs.length).map fun k => (A.massRow k, price k)

/-- `outer`: the single rivals of the later arcs of a run. -/
noncomputable def outerN (t : Nat) (l : List Arc) : List (Nat × Nat) := match l with
  | [_, _] => A.byClass t fun k => A.route.lastN' t k l
  | [e, e', e''] =>
    (0, A.route.cost (A.route.ruler.early (A.route.midGap e e')) e' (A.route.ruler.late (A.route.midGap e' e''))) ::
      A.byClass t fun k => A.route.lastN' t k l
  | _ => []

noncomputable def oneTs (_ : Fan) (_ : Lot) : List (Nat × Nat) := [(0, 2 ^ A.fine)]
noncomputable def totOwnTs (f : Fan) (l : Lot) : List (Nat × Nat) :=
  (1, 2 ^ A.fine) :: ((A.forms.run f.run).mids ++ A.outerN f.next l.arcs)
noncomputable def ownTs (i : Nat) (f : Fan) (_ : Lot) : List (Nat × Nat) := (A.forms.run f.run).steps.getD i []
noncomputable def singTs (s γ : Nat) (f : Fan) (l : Lot) : List (Nat × Nat) := match l.arcs with
  | [_] => A.byClass f.next fun k => A.route.aloneN s γ f.next k l.arcs
  | _ => [(0, A.route.firstN s γ l.arcs)]
noncomputable def totGapTs (f : Fan) (_ : Lot) : List (Nat × Nat) :=
  let P := A.forms.gap f.form
  [(0, P.alone), (2 + A.ops.length + f.kin, 2 ^ A.fine), (P.start, P.weight), (1, 2 ^ A.fine)]
noncomputable def gapTs (i : Nat) (f : Fan) (_ : Lot) : List (Nat × Nat) := (A.forms.gap f.form).steps.getD i []
noncomputable def massTs (k : Nat) (f : Fan) (_ : Lot) : List (Nat × Nat) := bif Nat.beq f.kout k then [(0, 2 ^ A.fine)] else []

/-- All rows of a door that is not at the far side. -/
structure DoorFacts (s : Nat) : Prop where
  inner : (A.route.stop s).place ≠ A.route.sheet.n
  page : A.pageOk s = true
  gapForm : ∀ f ∈ (A.route.stop s).fans, A.gapFormOk (A.route.stop s) f = true
  runForm : ∀ f ∈ (A.route.stop s).fans, ∀ l ∈ f.lots, A.runFormOk f l = true
  one : ∀ own, A.RowOk own s 0 A.oneTs
  totOwn : A.RowOk true s 1 A.totOwnTs
  own : ∀ i < A.ops.length, A.RowOk true s (2 + i) (A.ownTs i)
  sing : ∀ γ < (A.route.stop s).ins.length, A.RowOk true s (2 + A.ops.length + γ) (A.singTs s γ)
  totGap : A.RowOk false s 1 A.totGapTs
  gap : ∀ i < 2 * A.ops.length, A.RowOk false s (2 + i) (A.gapTs i)
  mass : ∀ k < (A.route.stop s).outs.length, A.RowOk false s (A.massRow k) (A.massTs k)

variable {A} {calm : Nat → Fan → Lot → Nat}

theorem level_eq (x : Nat) : A.levelN x = A.route.sheet.grid.level x := by
  show cond (Nat.beq x (A.route.sheet.n + 1)) 0 (cond (Nat.beq x A.route.sheet.n) A.route.sheet.top _) =
    if x = A.route.sheet.n + 1 then 0 else if x = A.route.sheet.n then A.route.sheet.top else _
  cases h : Nat.beq x (A.route.sheet.n + 1) with
  | true => rw [if_pos (Nat.eq_of_beq_eq_true h)]; rfl
  | false =>
    rw [if_neg (Sheet.beq_false h), cond_false]
    cases h : Nat.beq x A.route.sheet.n with
    | true => rw [if_pos (Nat.eq_of_beq_eq_true h)]; rfl
    | false => rw [if_neg (Sheet.beq_false h)]; rfl

private theorem ends_length (a b : Nat) : (Gap.ends a b).length = bif Nat.beq a b then 1 else 2 := by
  rw [Gap.ends]
  cases h : Nat.beq a b with
  | true => rw [if_pos (Nat.eq_of_beq_eq_true h)]; rfl
  | false => rw [if_neg (Sheet.beq_false h)]; rfl

private theorem beq_decide (a b : Nat) : Nat.beq a b = decide (a = b) := by rw [Bool.eq_iff_iff]; simp

theorem gap_form (F : A.route.Facts) {s : Nat} {f : Fan} (hf : f ∈ (A.route.stop s).fans) (h : A.gapFormOk (A.route.stop s) f = true) :
    f.form < A.forms.gapCount ∧ A.route.sheet.grid.form (Route.gap (A.route.stop s) (A.route.stop f.next)) = (A.forms.gap f.form).form := by
  simp only [gapFormOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨lt, near⟩, far⟩, starts⟩, stops⟩, need⟩, lev⟩, top⟩ := h
  refine ⟨lt, ?_⟩
  have G := ((F.stop s).fans f hf).need
  generalize (A.forms.gap f.form).form = φ at *
  obtain ⟨a, b, c, d, e, g, i⟩ := φ
  simp only at near far starts stops need lev top
  subst near far starts stops need lev top
  rw [level_eq, level_eq, beq_decide, beq_decide, ← ends_length, ← ends_length, ← G]
  rfl

/-- An arc has two ends. -/
theorem arc_ends {𝓖 : Grid} (ok : 𝓖.Ok) {a : Arc} (h : a ∈ 𝓖.arcs) : a.head ≠ a.tail := fun e => by
  have l : 𝓖.level a.head = 𝓖.level a.tail := congrArg _ e
  rcases (ok.arc h).1 with ⟨t, h', _⟩ | ⟨t, h', _⟩ | ⟨t, h', s⟩ | ⟨t, h', s, _⟩
  · rw [t] at e; simp only [Grid.near] at e; omega
  · rw [h'] at e; simp only [Grid.far] at e; omega
  · have := s.1; rw [level_inner t, level_inner h'] at l; omega
  · have := s.2; rw [e] at this; omega

theorem run_climbs (ok : A.route.sheet.grid.Ok) {z : Nat} : ∀ {l : List Arc} {us : List Bool} {x lev : Nat}, l ≠ [] →
    A.route.sheet.grid.Path x l z → (∀ a ∈ l, A.route.sheet.grid.rises a = A.route.goesUp a) → A.sameUps l us = true →
      (∀ a b k, l = a :: b :: k → A.route.sheet.grid.level a.head = lev) → A.route.sheet.grid.Climbs l us lev
  | [], _, _, _, h, _, _, _, _ => absurd rfl h
  | _ :: _, [], _, _, _, _, _, h, _ => by simp [sameUps] at h
  | [a], [u], _, _, _, _, up, h, _ => by
    simp only [sameUps, Bool.and_true, beq_iff_eq] at h
    exact (up a (by simp)).trans h
  | [_], _ :: _ :: _, _, _, _, _, _, h, _ => by simp [sameUps] at h
  | _ :: _ :: _, [_], _, _, _, _, _, h, _ => by simp [sameUps] at h
  | a :: b :: l, u :: v :: us, x, lev, _, path, up, h, start => by
    have hl := start a b l rfl
    obtain ⟨ma, _, path⟩ := path
    obtain ⟨mb, link, rest⟩ := path
    have ea := ok.ends_ne ma
    have eb := ok.ends_ne mb
    simp only [sameUps, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨hu, hv, h⟩ := h
    have ua := (up a (by simp)).trans hu
    have ub := (up b (by simp)).trans hv
    refine ⟨ua, ?_, run_climbs ok (by simp) ⟨mb, rfl, rest⟩ (fun c hc => up c (by simp [hc])) (by simp [sameUps, hv,
        h]) fun a' b' k e => ?_⟩
    · have near : ¬ a.head = A.route.sheet.grid.near := ea.2
      have far : ¬ b.tail = A.route.sheet.grid.far := eb.1
      have starts : (Gap.ends a.head (A.route.sheet.grid.rear a)).length = bif u then 1 else 2 := by
        rw [rear, ua]
        cases u with
        | true => simp [Gap.ends]
        | false => rw [if_neg (by decide), Gap.ends, if_neg (arc_ends ok ma)]; rfl
      have stops : (Gap.ends b.tail (A.route.sheet.grid.front' b)).length = bif v then 1 else 2 := by
        rw [front', ub]
        cases v with
        | true => simp [Gap.ends]
        | false => rw [if_neg (by decide), Gap.ends, if_neg (Ne.symm (arc_ends ok mb))]; rfl
      show Form.mk (decide (a.head = A.route.sheet.grid.near)) (decide (b.tail = A.route.sheet.grid.far))
        (Gap.ends a.head (A.route.sheet.grid.rear a)).length (Gap.ends b.tail (A.route.sheet.grid.front' b)).length
          (A.route.sheet.grid.need a.head b.tail) (A.route.sheet.grid.level b.tail - A.route.sheet.grid.level a.head)
          (A.route.sheet.grid.level b.tail) = _
      rw [decide_eq_false near, decide_eq_false far, starts, stops, link, need_self, Nat.sub_self, hl]; rfl
    · obtain ⟨rfl, rfl⟩ := List.cons.inj e
      have : A.route.sheet.grid.level b.tail = lev := by rw [link, hl]
      rcases ok.levels mb with ⟨r, l⟩ | ⟨r, l⟩ <;> rw [r] at ub <;> rw [l, this, ← ub] <;> rfl

theorem run_form (F : A.route.Facts) (f : A.route.sheet.Facts) {s : Nat} {g : Fan} (hg : g ∈ (A.route.stop s).fans) {l : Lot}
    (hl : l ∈ g.lots) (h : A.runFormOk g l = true) :
    g.run < A.forms.runCount ∧ A.route.sheet.grid.Climbs l.arcs (A.forms.run g.run).ups (A.forms.run g.run).lev := by
  simp only [runFormOk, Bool.and_eq_true, Nat.blt_eq] at h
  obtain ⟨⟨lt, same⟩, lev⟩ := h
  obtain ⟨some, path, _, _, _, up, _⟩ := Route.path_ok f (((F.stop s).fans g hg).lots l hl).1
  refine ⟨lt, run_climbs f.grid_ok some path up same fun a b k e => ?_⟩
  rw [e] at lev
  rw [← level_eq]; exact Nat.eq_of_beq_eq_true lev

end Account

/-! ## All rows -/

namespace Account
variable (A : Account)

/-- What an open window pays at the far side. -/
noncomputable def lastCost (i : Nat) : Nat := dot (fun k => bif Nat.beq k 0 then 1 else 0) ((A.forms.gap A.last).steps.getD i [])

/-- The rows of a door at the far side. -/
noncomputable def lastOk (s : Nat) : Bool :=
  let P := A.forms.gap A.last
  let n := A.ops.length
  let at_ (own : Bool) (i p : Nat) : Nat := cut A.width (A.row own s i) p
  Nat.beq (A.route.stop s).place A.route.sheet.n && Nat.beq (A.route.stop s).exp (A.route.stop 0).exp &&
    (A.route.stop s).fans.isEmpty && A.pageOk s && Nat.blt A.last A.forms.gapCount &&
    decide (P.form = ⟨false, true, 1, 1, 0, 0, A.route.sheet.top⟩) && (List.range A.span).all fun p =>
      let v := A.route.lastN p
      Nat.ble v (at_ true 0 (2 * A.route.mid - p)) && Nat.ble v (at_ false 0 p) && Nat.ble v (at_ false (A.massRow 0) p) &&
        Nat.ble (v * P.alone) (at_ false 1 p * 2 ^ A.fine) &&
          (List.range (2 * n)).all fun i => Nat.ble (v * A.lastCost i) (at_ false (2 + i) p * 2 ^ A.fine)

/-- What the checks of the table say. -/
structure Facts : Prop where
  route : A.route.Facts
  sheet : A.route.sheet.Facts
  ruler : A.route.ruler.Facts
  covers : A.route.sheet.book.Covers A.route.sheet.grid A.route.sheet.π
  book : A.route.sheet.book.Ok A.route.sheet.top
  forms : A.forms.Facts A.route.sheet.book A.fine A.route.sheet.top
  gaps : ∀ s, A.route.gapsOk s (A.route.stop s) = true
  start : 0 < A.route.count
  wide : A.Wide
  doors : ∀ s < A.route.count, A.DoorFacts s ∨ A.lastOk s = true

noncomputable abbrev grid : Grid := A.route.sheet.grid
noncomputable abbrev plan : Plan := A.route.plan A.route.calm
noncomputable def ledger : Ledger Key :=
  A.grid.ledger (A.route.sheet.book.fares A.grid) (A.route.sheet.book.coarse A.grid) A.route.fees A.plan A.route.sheet.π

/-- The numbers of a door. -/
def Live (k : Key) (s : Nat) : Prop := k.In A.ops (A.route.stop s).ins.length (A.route.stop s).outs.length

variable {A}

theorem stop_over {s : Nat} (h : A.route.count ≤ s) : A.route.stop s = A.route.stop 0 := by
  have a : Nat.blt s A.route.count = false := by rw [Bool.eq_false_iff]; intro c; rw [Nat.blt_eq] at c; omega
  rw [Route.stop, a, cond_false, Route.stop]; cases Nat.blt 0 A.route.count <;> rfl

theorem page_over {s : Nat} (h : A.route.count ≤ s) : A.page s = A.page 0 := by
  have a : Nat.blt s A.route.count = false := by rw [Bool.eq_false_iff]; intro c; rw [Nat.blt_eq] at c; omega
  rw [page, a, cond_false, page]; cases Nat.blt 0 A.route.count <;> rfl

section
variable (F : A.Facts)
include F

/-- Each door has checked rows, or it is one at the far side. -/
theorem Facts.door (s : Nat) : A.DoorFacts s ∨ A.lastOk s = true := by
  rcases Nat.lt_or_ge s A.route.count with h | h
  · exact F.doors s h
  · have first : A.lastOk 0 = true := (F.doors 0 F.start).resolve_left fun door => door.inner F.route.far
    have same : A.lastOk s = A.lastOk 0 := by
      have pages : A.pageOk s = A.pageOk 0 := by rw [pageOk, page_over h, rows, stop_over h]; rfl
      have rows (own : Bool) (i : Nat) : A.row own s i = A.row own 0 i := by rw [row, page_over h]; rfl
      simp only [lastOk, pages, rows, stop_over h]
    rw [same]; exact Or.inr first

theorem Facts.pages (s : Nat) : A.pageOk s = true := by
  rcases F.door s with h | h
  · exact h.page
  · simp only [lastOk, Bool.and_eq_true] at h
    exact h.1.1.1.2

theorem Facts.fares_ok : (A.route.sheet.book.fares A.grid).Ok A.grid A.route.sheet.π :=
  F.book.fares_ok F.sheet.grid_ok F.sheet.top (fun i => (F.sheet.prob i).1) F.covers

end

theorem worthN_one (G : Nat → Rat) (i : Nat) : worthN G [(i, 2 ^ A.fine)] * unitOf A.fine = G i := by
  have one := unitOf_mul A.fine
  rw [worthN, rsum_cons, rsum_nil, Rat.add_zero]
  generalize ((2 ^ A.fine : Nat) : Rat) = z at *
  generalize unitOf A.fine = u at *
  dsimp only
  rw [show z * G i * u = G i * (z * u) by grind, one, Rat.mul_one]

theorem worthN_append (G : Nat → Rat) (a b : List (Nat × Nat)) : worthN G (a ++ b) = worthN G a + worthN G b := rsum_append ..
theorem worth_append (ops : List Op) (G : Nat → Rat) (a b : List (Key × Rat)) : worth ops G (a ++ b) = worth ops G a + worth ops G b :=
  rsum_append ..

/-- Prices for each class. -/
theorem worth_class (G : Nat → Rat) (t : Nat) (f : Nat → Nat) :
    worth A.ops G ((List.range (A.route.stop t).outs.length).map fun k => (.mass k, (f k : Rat) * unitOf A.fine)) =
      worthN G (A.byClass t f) * unitOf A.fine := by
  rw [worth, worthN, byClass, rsum_map, rsum_map, Rat.mul_comm, ← rsum_mul]
  exact rsum_congr fun k _ => by show _ * G (A.massRow k) = _; grind

section
variable (F : A.Facts) {s : Nat} {f : Fan} (hf : f ∈ (A.route.stop s).fans) {l : Lot} (hl : l ∈ f.lots) {G : Nat → Rat} (hG : ∀ i, 0 ≤ G i)
include F hf hl

omit F in
theorem leg_mem : A.route.leg A.route.calm s f l ∈ (A.plan s).runs :=
  List.mem_flatMap.2 ⟨f, hf, List.mem_map.2 ⟨l, hl, rfl⟩⟩

theorem Facts.few : l.arcs ≠ [] ∧ l.arcs.length ≤ 3 := (((F.route.stop s).fans f hf).lots l hl).2.1

include hG in
/-- The single rivals of the later arcs of a run. -/
theorem Facts.outer_ok :
    worth A.ops G (outer A.route.fees A.grid A.route.sheet.π s (A.route.leg A.route.calm s f l) l.arcs) ≤
        worthN G (A.outerN f.next l.arcs) * unitOf A.fine ∧
      ∀ ins, ∀ t ∈ outer A.route.fees A.grid A.route.sheet.π s (A.route.leg A.route.calm s f l) l.arcs,
        Term A.ops ins (A.route.stop f.next).outs.length false t := by
  obtain ⟨some, few⟩ := F.few hf hl
  have mem := leg_mem (A := A) hf hl
  have mids {pre k : List Arc} {e e' : Arc} (h : l.arcs = pre ++ e :: e' :: k) := F.route.mid_fine F.sheet mem h
  have cls (arcs : List Arc) (h : l.arcs = arcs) (e e' : Arc) :
      A.route.fees.beside A.grid A.route.sheet.π s (A.route.leg A.route.calm s f l) e e' [] =
      (List.range (A.route.stop f.next).outs.length).map fun k => (.mass k, (A.route.lastN' f.next k arcs : Rat) * unitOf A.fine) := by
    rw [← h]; rfl
  have good (ins : Nat) (g : Nat → Nat) : ∀ t ∈ (List.range (A.route.stop f.next).outs.length).map fun k => (Key.mass k, (g k :
      Rat) * unitOf A.fine),
      Term A.ops ins (A.route.stop f.next).outs.length false t := fun t ht => by
    obtain ⟨k, hk, rfl⟩ := List.mem_map.1 ht
    exact ⟨Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (unitOf_pos _)), rfl, List.mem_range.1 hk⟩
  match h : l.arcs, some, few with
  | [_], _, _ =>
    refine ⟨?_, fun _ _ h => absurd h List.not_mem_nil⟩
    simp only [outer, outerN, worth, worthN, rsum_nil, Rat.zero_mul]; exact Rat.le_refl
  | [e, e'], _, _ =>
    rw [outer, outer, List.append_nil, cls _ h, outerN]
    exact ⟨by rw [worth_class]; exact Rat.le_refl, fun ins => good ins _⟩
  | [e, e', e''], _, _ =>
    rw [outer, outer, outer, List.append_nil, cls _ h, outerN, worth_append, worth_class, Forms.worthN_cons, Rat.add_mul]
    obtain ⟨eq, fine, _, mem'⟩ := mids (pre := []) h
    obtain ⟨eq', fine', _⟩ := mids (pre := [e]) h
    have le := F.ruler.single_le F.sheet fine mem' fine'
    rw [eq, eq'] at le
    refine ⟨add_le_add ?_ Rat.le_refl, fun ins => List.forall_mem_append.2 ⟨fun t ht => ?_, good ins _⟩⟩
    · rw [Fees.beside, Forms.worth_cons]
      simp only [worth, rsum_nil, Rat.add_zero]
      have := Rat.mul_le_mul_of_nonneg_right le (hG 0)
      rw [Route.cost, eq, eq']
      show _ * G 0 ≤ _ * G 0 * _
      grind
    · rcases List.mem_singleton.1 ht with rfl
      refine ⟨?_, rfl, trivial⟩
      exact rsum_nonneg fun a _ => (F.sheet.prob _).1
  | _ :: _ :: _ :: _ :: _, _, few => simp at few

end
end Account

namespace Account
variable {A : Account}

section
variable (F : A.Facts) {s : Nat} (door : A.DoorFacts s) {f : Fan} (hf : f ∈ (A.route.stop s).fans) {l : Lot} (hl : l ∈ f.lots)
include F door hf

theorem Facts.gap_row : f.form < A.forms.gapCount ∧
    A.grid.form (Route.gap (A.route.stop s) (A.route.stop f.next)) = (A.forms.gap f.form).form := by
  exact gap_form F.route hf (door.gapForm f hf)

include hl

theorem Facts.run_row :
    f.run < A.forms.runCount ∧ A.grid.Climbs l.arcs (A.forms.run f.run).ups (A.forms.run f.run).lev := by
  exact run_form F.route F.sheet hf hl (door.runForm f hf l hl)

/-- The terms of a row that belongs to a number of the ledger. -/
def Row (A : Account) (k : Key) (s : Nat) (f : Fan) (l : Lot) (ts : List (Nat × Nat)) : Prop :=
  (∀ G : Nat → Rat, (∀ i, 0 ≤ G i) → worth A.ops G (A.ledger.next k s (A.route.leg A.route.calm s f l)) ≤ worthN G ts * unitOf A.fine) ∧
    ∀ t ∈ A.ledger.next k s (A.route.leg A.route.calm s f l),
      Term A.ops (A.route.stop f.next).ins.length (A.route.stop f.next).outs.length (!k.isOwn) t

omit F door hf hl in
theorem row_one (o : Bool) : Row A (.one o) s f l (A.oneTs f l) := by
  refine ⟨fun G _ => ?_, fun t ht => ?_⟩
  · rw [oneTs, worthN_one]
    show worth A.ops G [(.one (!o), 1)] ≤ G 0
    rw [Forms.worth_cons, Rat.one_mul]
    simp only [worth, rsum_nil, Rat.add_zero]; exact Rat.le_refl
  · rcases List.mem_singleton.1 ht with rfl
    exact ⟨show (0 : Rat) ≤ 1 by decide, rfl, trivial⟩

theorem Facts.row_own {σ : Op} (h : σ ∈ A.ops) : Row A (.own σ) s f l (A.ownTs (A.ops.idxOf σ) f l) := by
  obtain ⟨lt, form⟩ := F.run_row door hf hl
  have row {G : Nat → Rat} (hG : ∀ i, 0 ≤ G i) := (F.forms.run_ok F.book rfl F.fares_ok lt form hG).1 σ h
  exact ⟨fun _ hG => (row hG).1, (row (G := fun _ => 0) fun _ => Rat.le_refl).2 _ _⟩

omit hl in
theorem Facts.row_gap {σ : Op} (h : σ ∈ A.ops) (up : Bool) :
    Row A (.gap σ up) s f l (A.gapTs (2 * A.ops.idxOf σ + bif up then 1 else 0) f l) := by
  obtain ⟨lt, form⟩ := F.gap_row door hf
  have row {G : Nat → Rat} (hG : ∀ i, 0 ≤ G i) := (F.forms.gap_ok F.book rfl F.fares_ok lt form hG).2.2.2.2 σ h up
  exact ⟨fun _ hG => (row hG).1, (row (G := fun _ => 0) fun _ => Rat.le_refl).2 _ _⟩

theorem Facts.row_tot_own : Row A (.tot true) s f l (A.totOwnTs f l) := by
  obtain ⟨lt, form⟩ := F.run_row door hf hl
  have row {G : Nat → Rat} (hG : ∀ i, 0 ≤ G i) :=
    (F.forms.run_ok F.book rfl F.fares_ok lt form hG).2 A.route.fees s (A.route.leg A.route.calm s f l)
  refine ⟨fun G hG => ?_, ?_⟩
  · have a := (row hG).1
    have b := (F.outer_ok hf hl hG).1
    have one := worthN_one (A := A) G 1
    show worth A.ops G ((Key.tot false, 1) :: midTerms (A.route.sheet.book.fares A.grid)
        (A.route.sheet.book.coarse A.grid) A.route.fees A.grid
      A.route.sheet.π s (A.route.leg A.route.calm s f l) l.arcs) ≤ _
    rw [totOwnTs, Forms.worth_cons, show ∀ (x : Nat × Nat) (y : List (Nat × Nat)), x :: y = [x] ++ y from fun _ _ => rfl, worthN_append,
        worthN_append,
      Rat.add_mul, Rat.add_mul, one, Rat.one_mul]
    exact add_le_add Rat.le_refl (Rat.le_trans a (add_le_add Rat.le_refl b))
  · have b := (F.outer_ok hf hl (G := fun _ => 0) fun _ => Rat.le_refl).2 (A.route.stop f.next).ins.length
    exact List.forall_mem_cons.2 ⟨⟨show (0 : Rat) ≤ 1 by decide, rfl, trivial⟩, (row (G := fun _ => 0) fun _ => Rat.le_refl).2 _ _ b⟩

omit door hl in
theorem Facts.kin_eq : A.route.fees.kin s (A.route.leg A.route.calm s f l) = f.kin ∧ f.kin < (A.route.stop f.next).ins.length ∧
    A.route.fees.kout s (A.route.leg A.route.calm s f l) = f.kout := by
  have e : (A.route.stop s).fan f.next = f := F.route.fan_eq hf
  exact ⟨congrArg Fan.kin e, (Route.gap_ids F.gaps hf).1, congrArg Fan.kout e⟩

omit hl in
theorem Facts.row_tot_gap : Row A (.tot false) s f l (A.totGapTs f l) := by
  obtain ⟨kin, lt, _⟩ := F.kin_eq hf (l := l)
  obtain ⟨some, form⟩ := F.gap_row door hf
  have next : A.ledger.next (.tot false) s (A.route.leg A.route.calm s f l) =
      [(.one true, ((A.route.sheet.book.fares A.grid).meter A.grid A.route.sheet.π).alone (Route.gap (A.route.stop s)
          (A.route.stop f.next))),
        (.sing f.kin, 1), (.own (A.grid.startOp (Route.gap (A.route.stop s) (A.route.stop f.next))),
          (A.route.sheet.book.fares A.grid).weight A.grid (Route.gap (A.route.stop s) (A.route.stop f.next))), (.tot true, 1)] := by
    rw [← kin]; rfl
  rw [Row, next]
  refine ⟨fun G hG => ?_, ?_⟩
  · obtain ⟨a, b, _, start, _⟩ := F.forms.gap_ok F.book rfl F.fares_ok some form hG
    have one := unitOf_mul A.fine
    rw [totGapTs, start]
    simp only [worth, worthN, rsum_cons, rsum_nil, Rat.one_mul, Rat.add_zero]
    have x := Rat.mul_le_mul_of_nonneg_right a (hG 0)
    have y := Rat.mul_le_mul_of_nonneg_right b (hG (rowOf A.ops (.own (A.grid.startOp (Route.gap (A.route.stop s) (A.route.stop f.next))))))
    refine Rat.le_trans (add_le_add x (add_le_add Rat.le_refl (add_le_add y Rat.le_refl))) ?_
    generalize G (rowOf A.ops (.own _)) = g
    generalize ((2 ^ A.fine : Nat) : Rat) = z at *
    generalize unitOf A.fine = u at *
    show _ + (G (2 + A.ops.length + f.kin) + (_ + G 1)) ≤ _
    have e (g : Rat) : z * g * u = g := by rw [show z * g * u = g * (z * u) by grind, one, Rat.mul_one]
    have a := e (G 1)
    have b := e (G (2 + A.ops.length + f.kin))
    grind
  · obtain ⟨_, _, mem, _, _⟩ := F.forms.gap_ok F.book rfl F.fares_ok some form (G := fun _ => 0) fun _ => Rat.le_refl
    have pos : (0 : Rat) ≤ 1 := by decide
    simp only [List.forall_mem_cons]
    refine ⟨⟨Book.alone_nonneg F.fares_ok _, rfl, trivial⟩, ⟨pos, rfl, lt⟩, ⟨?_, rfl, mem⟩, ⟨pos, rfl, trivial⟩,
        fun _ h => absurd h List.not_mem_nil⟩
    rw [Book.weight_eq]; exact Rat.natCast_nonneg

omit door hl in
theorem Facts.row_mass (k : Nat) : Row A (.mass k) s f l (A.massTs k f l) := by
  have next : A.ledger.next (.mass k) s (A.route.leg A.route.calm s f l) = if f.kout = k then [(Key.one true, 1)] else [] := by
    rw [← (F.kin_eq hf (l := l)).2.2]; rfl
  rw [Row, next, massTs]
  by_cases h : f.kout = k
  · rw [if_pos h, h, Nat.beq_refl, cond_true]
    refine ⟨fun G _ => ?_, fun t ht => ?_⟩
    · rw [worthN_one, Forms.worth_cons]
      simp only [worth, rsum_nil, Rat.one_mul, Rat.add_zero]; exact Rat.le_refl
    · rcases List.mem_singleton.1 ht with rfl
      exact ⟨show (0 : Rat) ≤ 1 by decide, rfl, trivial⟩
  · have ne : Nat.beq f.kout k = false := by rw [Bool.eq_false_iff]; exact fun c => h (Nat.eq_of_beq_eq_true c)
    rw [if_neg h, ne, cond_false]
    refine ⟨fun G _ => ?_, fun _ h => absurd h List.not_mem_nil⟩
    simp only [worth, worthN, rsum_nil, Rat.zero_mul]; exact Rat.le_refl

omit F door hf hl in
theorem row_sing (γ : Nat) : Row A (.sing γ) s f l (A.singTs s γ f l) := by
  have pos (n : Nat) : 0 ≤ (n : Rat) * unitOf A.fine := Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (unitOf_pos _))
  have next : A.ledger.next (.sing γ) s (A.route.leg A.route.calm s f l) = match l.arcs with
      | [_] => (List.range (A.route.stop f.next).outs.length).map fun k => (Key.mass k, (A.route.aloneN s γ f.next k l.arcs :
          Rat) * unitOf A.fine)
      | _ => [(Key.one false, (A.route.firstN s γ l.arcs : Rat) * unitOf A.fine)] := rfl
  rw [Row, next, singTs]
  split
  · refine ⟨fun G _ => ?_, fun t ht => ?_⟩
    · rw [worth_class]; exact Rat.le_refl
    · obtain ⟨k, hk, rfl⟩ := List.mem_map.1 ht
      exact ⟨pos _, rfl, List.mem_range.1 hk⟩
  · refine ⟨fun G _ => ?_, fun t ht => ?_⟩
    · rw [Forms.worth_cons, Forms.worthN_cons]
      simp only [worth, worthN, rsum_nil, Rat.add_zero]
      show _ * _ * G 0 ≤ _
      grind
    · rcases List.mem_singleton.1 ht with rfl
      exact ⟨pos _, rfl, trivial⟩

end
end Account

namespace Account
variable {A : Account}

section
variable (F : A.Facts)
include F

omit F in
theorem far_stop {s : Nat} (h : A.lastOk s = true) :
    (A.route.stop s).place = A.route.sheet.n ∧ (A.route.stop s).fans = [] ∧ (A.route.stop s).exp = (A.route.stop 0).exp := by
  simp only [lastOk, Bool.and_eq_true, Nat.beq_eq] at h
  exact ⟨h.1.1.1.1.1.1, List.isEmpty_iff.1 h.1.1.1.1.2, h.1.1.1.1.1.2⟩

omit F in
theorem last_row {j : Int} (hj : j.natAbs ≤ A.route.mid) {s : Nat} (h : A.lastOk s = true) :
    let v := A.route.lastN (j + A.route.mid).toNat
    v ≤ A.val true s 0 j ∧ v ≤ A.val false s 0 j ∧ v ≤ A.val false s (A.massRow 0) j ∧
      v * (A.forms.gap A.last).alone ≤ A.val false s 1 j * 2 ^ A.fine ∧
        ∀ i < 2 * A.ops.length, v * A.lastCost i ≤ A.val false s (2 + i) j * 2 ^ A.fine := by
  simp only [lastOk, Bool.and_eq_true, List.all_eq_true, Nat.ble_eq, List.mem_range] at h
  obtain ⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e⟩ := h.2 (j + A.route.mid).toNat (by rw [span]; omega)
  have up (i : Nat) : A.val false s i j = cut A.width (A.row false s i) (j + A.route.mid).toNat := by
    rw [val, if_pos hj]
    show lane A.width _ _ = lane A.width _ _
    congr 1; simp only [Bool.false_eq_true, if_false]; omega
  have down (i : Nat) : A.val true s i j = cut A.width (A.row true s i) (2 * A.route.mid - (j + A.route.mid).toNat) := by
    rw [val, if_pos hj]
    show lane A.width _ _ = lane A.width _ _
    congr 1; simp only [if_true]; omega
  simp only [up, down]
  exact ⟨a, b, c, d, e⟩

omit F in
theorem last_gap {s : Nat} (h : A.lastOk s = true) : A.last < A.forms.gapCount ∧ A.grid.form A.grid.last = (A.forms.gap A.last).form := by
  simp only [lastOk, Bool.and_eq_true, Nat.blt_eq, decide_eq_true_eq] at h
  refine ⟨h.1.1.2, ?_⟩
  rw [h.1.2]
  show Form.mk (decide (A.grid.far = A.grid.near)) (decide (A.grid.far = A.grid.far)) (Gap.ends A.grid.far A.grid.far).length
    (Gap.ends A.grid.far A.grid.far).length (A.grid.need A.grid.far A.grid.far) (A.grid.level A.grid.far - A.grid.level A.grid.far)
      (A.grid.level A.grid.far) = _
  rw [need_self, Nat.sub_self, level_far, decide_eq_false (fun h => near_ne_far h.symm), decide_eq_true rfl]
  simp only [Gap.ends, if_true]; rfl

/-- **What the ledger needs at the far side.** -/
theorem Facts.holds_far {k : Key} {s : Nat} (live : A.Live k s) (h : A.lastOk s = true) :
    A.ledger.Holds A.plan A.route.lanes A.route.sheet.n A.X k s := fun j => by
  refine ⟨X_nonneg _ _ _, fun hj => ?_⟩
  have hj : j.natAbs ≤ A.route.mid := hj
  obtain ⟨place, fans, exp⟩ := far_stop h
  rw [if_pos (show (A.plan s).place = A.route.sheet.n from place), show (A.plan s).runs = [] by
    show (A.route.stop s).fans.flatMap _ = []; rw [fans]; rfl, rsum_nil, Rat.add_zero]
  have last : A.route.lanes.last j = A.route.lastN (j + A.route.mid).toNat * unitOf (A.route.stop 0).exp := if_pos hj
  rw [last, X, exp]
  obtain ⟨a, b, c, d, e⟩ := last_row hj h
  obtain ⟨lt, form⟩ := last_gap h
  have u0 := Rat.le_of_lt (unitOf_pos (A.route.stop 0).exp)
  have one := unitOf_mul A.fine
  generalize A.route.lastN (j + A.route.mid).toNat = v at *
  have none : (v : Rat) * unitOf (A.route.stop 0).exp * 0 ≤ (A.val k.isOwn s (rowOf A.ops k) j : Nat) * unitOf (A.route.stop 0).exp := by
    rw [Rat.mul_zero]; exact Rat.mul_nonneg Rat.natCast_nonneg u0
  have full {x : Nat} (h : v ≤ x) : (v : Rat) * unitOf (A.route.stop 0).exp * 1 ≤ x * unitOf (A.route.stop 0).exp := by
    rw [Rat.mul_one]; exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 h) u0
  have cost {x c : Nat} {y : Rat} (hy : y ≤ c * unitOf A.fine) (h : v * c ≤ x * 2 ^ A.fine) :
      (v : Rat) * unitOf (A.route.stop 0).exp * y ≤ x * unitOf (A.route.stop 0).exp := by
    have p := Rat.mul_le_mul_of_nonneg_left hy (Rat.mul_nonneg (Rat.natCast_nonneg (a := v)) u0)
    have q := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 h) (Rat.mul_nonneg (Rat.le_of_lt (unitOf_pos A.fine)) u0)
    rw [Rat.natCast_mul, Rat.natCast_mul] at q
    refine Rat.le_trans p ?_
    generalize ((2 ^ A.fine : Nat) : Rat) = z at *
    generalize unitOf A.fine = w at *
    generalize unitOf (A.route.stop 0).exp = u at *
    rw [show (x : Rat) * z * (w * u) = x * u * (z * w) by grind, one, Rat.mul_one] at q
    grind
  have gap {G : Nat → Rat} (hG : ∀ i, 0 ≤ G i) := F.forms.gap_ok F.book rfl F.fares_ok (g := A.grid.last) lt form hG
  cases k with
  | one o => cases o; exact full b; exact full a
  | tot o =>
    cases o with
    | true => exact none
    | false => exact cost (gap (G := fun _ => 0) fun _ => Rat.le_refl).1 d
  | sing γ => exact none
  | own σ => exact none
  | mass k =>
    show _ * _ * (if k = 0 then 1 else 0) ≤ _
    by_cases h : k = 0
    · rw [if_pos h, h]; exact full c
    · rw [if_neg h]; exact none
  | gap σ up =>
    have mem : σ ∈ A.ops := live
    let G (k : Nat) : Rat := ((bif Nat.beq k 0 then 1 else 0 : Nat) : Rat)
    have sum (l : List (Nat × Nat)) : worthN G l = (dot (fun k => bif Nat.beq k 0 then 1 else 0) l : Nat) := by
      induction l with
      | nil => rfl
      | cons t l ih =>
        rw [worthN, rsum_cons, dot, List.map_cons, List.sum_cons, Rat.natCast_add, Rat.natCast_mul]
        exact congrArg _ ih
    have shut := ((gap (G := G) fun _ => Rat.natCast_nonneg).2.2.2.2 σ mem up).1
    have stop : A.grid.last.stop = A.grid.far := rfl
    rw [Fares.go.eq_def, if_pos stop, List.map_nil, Forms.worth_cons, sum] at shut
    simp only [worth, rsum_nil, Rat.add_zero] at shut
    rw [show G (rowOf A.forms.ops (.one true)) = 1 from rfl, Rat.mul_one] at shut
    have lt := List.idxOf_lt_length_iff.2 mem
    have := e (2 * A.ops.idxOf σ + bif up then 1 else 0) (by cases up <;> simp only [cond_true, cond_false] <;> omega)
    rw [← Nat.add_assoc] at this
    exact cost shut this

end
end Account

namespace Account
variable {A : Account}

section
variable (F : A.Facts)
include F

/-- **All rows are what the ledger needs.** -/
theorem Facts.holds (k : Key) (s : Nat) (live : A.Live k s) : A.ledger.Holds A.plan A.route.lanes A.route.sheet.n A.X k s := by
  rcases F.door s with door | h
  · have key {ts : Fan → Lot → List (Nat × Nat)} (h : A.RowOk k.isOwn s (rowOf A.ops k) ts)
        (row : ∀ f ∈ (A.route.stop s).fans, ∀ l ∈ f.lots, Row A k s f l (ts f l)) :=
      holds_of F.route (𝓥 := A.ledger) h door.inner (fun f hf l hl => (row f hf l hl).1)
        fun f hf l hl t ht => ((row f hf l hl).2 t ht).2.1
    cases k with
    | one o => exact key (door.one o) fun f _ l _ => row_one _
    | tot o =>
      cases o with
      | true => exact key door.totOwn fun f hf l hl => F.row_tot_own door hf hl
      | false => exact key door.totGap fun f hf l _ => F.row_tot_gap door hf
    | mass k => exact key (door.mass k live) fun f hf l _ => F.row_mass hf k
    | sing γ => exact key (door.sing γ live) fun f _ l _ => row_sing γ
    | own σ => exact key (door.own _ (List.idxOf_lt_length_iff.2 live)) fun f hf l hl => F.row_own door hf hl live
    | gap σ up =>
      have lt := List.idxOf_lt_length_iff.2 live
      refine key (ts := A.gapTs (2 * A.ops.idxOf σ + bif up then 1 else 0)) ?_ fun f hf l _ => F.row_gap door hf live up
      have := door.gap (2 * A.ops.idxOf σ + bif up then 1 else 0) (by cases up <;> simp only [cond_true, cond_false] <;> omega)
      rwa [← Nat.add_assoc] at this
  · exact F.holds_far live h

/-- The numbers that a door needs from the next ones are among their numbers. -/
theorem Facts.closed (k : Key) (s : Nat) (live : A.Live k s) : ∀ r ∈ (A.plan s).runs, ∀ t ∈ A.ledger.next k s r, 0 ≤ t.2 ∧
    A.Live t.1 r.next := by
  intro r hr t ht
  obtain ⟨f, hf, l, hl, rfl⟩ := Route.mem_legs hr
  have use {ts : List (Nat × Nat)} (row : Row A k s f l ts) : 0 ≤ t.2 ∧ A.Live t.1 f.next := ⟨(row.2 t ht).1, (row.2 t ht).2.2⟩
  rcases F.door s with door | h
  · cases k with
    | one o => exact use (row_one o)
    | tot o =>
      cases o with
      | true => exact use (F.row_tot_own door hf hl)
      | false => exact use (F.row_tot_gap door hf)
    | mass k => exact use (F.row_mass hf k)
    | sing γ => exact use (row_sing γ)
    | own σ => exact use (F.row_own door hf hl live)
    | gap σ up => exact use (F.row_gap door hf live up)
  · rw [(far_stop h).2.1] at hf; exact absurd hf List.not_mem_nil

end
end Account

end Grid
end LerProof
