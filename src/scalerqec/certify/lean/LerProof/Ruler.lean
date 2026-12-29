import LerProof.Sheet
import LerProof.Packed
import LerProof.Product
import LerProof.Bare
import LerProof.Sums
/-!
# Prices of single rivals, all arcs at once

A row has one lane for each arc: first the edges in their direction, then the sideways edges in the other one.  `Ruler` has the rows of a
certificate: how many sideways arcs each place needs to each arc and from each arc, the prices, and the order of the edges.  With a few
operations on rows, `Ruler.wins` adds up the prices of all arcs that win beside an own arc (`Ruler.Facts.single_le`), and
`Ruler.quiet` those of the edges that a gap keeps quiet (`Ruler.Facts.quiet_le`).
-/
namespace LerProof
open DecoderProof

/-- A sum of whole numbers. -/
theorem rsum_natCast {α : Type} (l : List α) (f : α → Nat) : rsum l (fun a => (f a : Rat)) = ((l.map f).sum : Nat) := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [rsum_cons, ih, List.map_cons, List.sum_cons, Rat.natCast_add]

/-- The difference in each lane, or zero where it is negative. -/
def lanesOver (w n H x y : Nat) : Nat :=
  let c := lanesCmp w n H y x
  (x &&& (2 ^ w - 1) * c) - (y &&& (2 ^ w - 1) * c)

/-- The smaller value in each lane. -/
def lanesMin (w n H one x y : Nat) : Nat :=
  let c := lanesCmp w n H x y
  (x &&& (2 ^ w - 1) * c) + (y &&& (2 ^ w - 1) * (one - c))

theorem fill_times (w c n : Nat) : c * fill w 1 n = fill w c n := by
  induction n with
  | zero => simp [fill]
  | succ n ih => rw [fill, fill, ← ih, Nat.mul_add, Nat.mul_one, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.mul_assoc]

namespace Packs
variable {w n x y : Nat} {f g : Nat → Nat}

theorem over (hw : 0 < w) (hx : Packs w n x f) (hy : Packs w n y g) (lx : ∀ j < n, f j < 2 ^ (w - 1)) (ly : ∀ j < n, g j < 2 ^ (w - 1)) :
    Packs w n (lanesOver w n (2 ^ (w - 1) * fill w 1 n) x y) fun j => f j - g j := by
  rw [fill_times]
  have hc := cmp hw hy hx ly lx
  have one : ∀ j < n, (if g j ≤ f j then 1 else 0) ≤ 1 := fun j _ => by split <;> omega
  refine (sub (keep hx hc one) (keep hy hc one) fun j _ => ?_).congr fun j _ => ?_
  · by_cases h : g j ≤ f j <;> simp [h]
  · by_cases h : g j ≤ f j
    · simp [h]
    · simp [h]; omega

theorem low (hw : 0 < w) (hx : Packs w n x f) (hy : Packs w n y g) (lx : ∀ j < n, f j < 2 ^ (w - 1)) (ly : ∀ j < n, g j < 2 ^ (w - 1)) :
    Packs w n (lanesMin w n (2 ^ (w - 1) * fill w 1 n) (fill w 1 n) x y) fun j => min (f j) (g j) := by
  rw [fill_times]; exact least hw hx hy lx ly

theorem test (hw : 0 < w) (hx : Packs w n x f) (hy : Packs w n y g) (lx : ∀ j < n, f j < 2 ^ (w - 1)) (ly : ∀ j < n, g j < 2 ^ (w - 1)) :
    Packs w n (lanesCmp w n (2 ^ (w - 1) * fill w 1 n) x y) fun j => if f j ≤ g j then 1 else 0 := by
  rw [fill_times]; exact cmp hw hx hy lx ly

theorem all {c : Nat} (h : c < 2 ^ w) : Packs w n (c * fill w 1 n) fun _ => c := by rw [fill_times]; exact const h

theorem zero' {h : Nat → Nat} (e : ∀ j < n, 0 = h j) : Packs w n 0 h := zero.congr e

/-- A number is known by its lanes. -/
theorem of_cut {x : Nat} (small : x < 2 ^ (w * n)) (h : ∀ j < n, lane w x j = f j) : Packs w n x f := fun j => by
  split
  · exact h j ‹_›
  · exact lane_eq_zero small (by omega)

end Packs

namespace Grid
open Tables (cut)

/-- The rows of a certificate, with lanes of `wide` bits. -/
structure Ruler where
  sheet : Sheet
  wide : Nat
  /-- One in each lane. -/
  ones : Nat
  /-- One for an arc up. -/
  lifts : Nat
  keys : Nat
  /-- The prices in units of `2 ^ -fine`. -/
  fine : Nat
  cost : Nat
  /-- Level and coordinates of the tails and of the heads. -/
  tl : Nat
  ta : Nat
  tb : Nat
  hl : Nat
  ha : Nat
  hb : Nat
  /-- The sideways arcs from each place to the tails, and from the heads to each place, up to 8. -/
  froms : Tree Nat
  tos : Tree Nat

namespace Ruler
variable (Q : Ruler)

def size : Nat := Q.sheet.m + Q.sheet.flats

/-- The arc of a lane. -/
def arc (i : Nat) : Arc :=
  bif Nat.blt i Q.sheet.m then ⟨i, Q.sheet.one i, Q.sheet.two i⟩
  else ⟨i - Q.sheet.m, Q.sheet.two (i - Q.sheet.m), Q.sheet.one (i - Q.sheet.m)⟩

/-- The position of a tail; the near side is in front of all places. -/
def tailPos (i : Nat) : Pos := bif Nat.beq (Q.arc i).tail (Q.sheet.n + 1) then ⟨0, 0, 0⟩ else Q.sheet.pos (Q.arc i).tail
/-- The position of a head; the far side is behind all places. -/
def headPos (i : Nat) : Pos := bif Nat.beq (Q.arc i).head Q.sheet.n then ⟨Q.sheet.top, 0, 0⟩ else Q.sheet.pos (Q.arc i).head

def cmp (x y : Nat) : Nat := lanesCmp Q.wide Q.size (2 ^ (Q.wide - 1) * Q.ones) x y
def over (x y : Nat) : Nat := lanesOver Q.wide Q.size (2 ^ (Q.wide - 1) * Q.ones) x y
def low (x y : Nat) : Nat := lanesMin Q.wide Q.size (2 ^ (Q.wide - 1) * Q.ones) Q.ones x y

def fromRow (p : Pos) : Nat := Q.low (8 * Q.ones) (8 * Q.over (p.l * Q.ones) Q.tl +
  (Q.over (p.a * Q.ones) Q.ta + Q.over (Q.ta + p.l * Q.ones) (Q.tl + p.a * Q.ones)) +
  (Q.over (p.b * Q.ones) Q.tb + Q.over (Q.tb + p.l * Q.ones) (Q.tl + p.b * Q.ones)))
def toRow (q : Pos) : Nat := Q.low (8 * Q.ones) (8 * Q.over Q.hl (q.l * Q.ones) +
  (Q.over Q.ha (q.a * Q.ones) + Q.over (q.a * Q.ones + Q.hl) (Q.ha + q.l * Q.ones)) +
  (Q.over Q.hb (q.b * Q.ones) + Q.over (q.b * Q.ones + Q.hl) (Q.hb + q.l * Q.ones)))

/-! ### The checks -/

noncomputable def laneOk (i : Nat) : Bool :=
  let p := Q.tailPos i
  let q := Q.headPos i
  Nat.beq (cut Q.wide Q.tl i) p.l && Nat.beq (cut Q.wide Q.ta i) p.a && Nat.beq (cut Q.wide Q.tb i) p.b &&
    Nat.beq (cut Q.wide Q.hl i) q.l && Nat.beq (cut Q.wide Q.ha i) q.a && Nat.beq (cut Q.wide Q.hb i) q.b &&
      Nat.ble p.l 1000 && Nat.ble p.a 1000 && Nat.ble p.b 1000 && Nat.ble q.l 1000 && Nat.ble q.a 1000 && Nat.ble q.b 1000 &&
        Nat.beq (cut Q.wide Q.lifts i) (bif Nat.ble Q.sheet.flats i && Nat.blt i Q.sheet.m then 1 else 0) &&
          Nat.beq (cut Q.wide Q.keys i) (Q.sheet.grid.key (Q.arc i).edge) && Nat.blt (cut Q.wide Q.keys i) (2 ^ (Q.wide - 1)) &&
            Nat.ble (Q.sheet.price (Q.arc i).edge * 2 ^ Q.fine) (cut Q.wide Q.cost i * 2 ^ Q.sheet.κ)

noncomputable def placeOk (x : Nat) : Bool :=
  bif Nat.blt x Q.sheet.n then
    Nat.ble (Q.sheet.pos x).l 1000 && Nat.ble (Q.sheet.pos x).a 1000 && Nat.ble (Q.sheet.pos x).b 1000 &&
      Nat.beq (Q.froms.get x) (Q.fromRow (Q.sheet.pos x)) && Nat.beq (Q.tos.get x) (Q.toRow (Q.sheet.pos x))
  else bif Nat.beq x Q.sheet.n then Nat.beq (Q.froms.get x) (8 * Q.ones) && Nat.beq (Q.tos.get x) 0
  else Nat.beq (Q.froms.get x) 0 && Nat.beq (Q.tos.get x) (8 * Q.ones)

def shapeOk : Bool :=
  Nat.ble 16 Q.wide && Nat.beq (Q.ones * (2 ^ Q.wide - 1)) (2 ^ (Q.wide * Q.size) - 1) &&
    [Q.lifts, Q.keys, Q.cost, Q.tl, Q.ta, Q.tb, Q.hl, Q.ha, Q.hb].all (fun x => Nat.blt x (2 ^ (Q.wide * Q.size))) &&
      Nat.blt (tot Q.size fun i => cut Q.wide Q.cost i) (2 ^ Q.wide - 1) && Nat.ble Q.fine Q.sheet.κ

/-- All prices together. -/
def total : Nat := Q.cost % (2 ^ Q.wide - 1)

noncomputable def allOk : Bool :=
  Q.shapeOk && (List.range Q.size).all Q.laneOk && (List.range (Q.sheet.n + 2)).all Q.placeOk

/-! ### The sums -/

/-- The sideways arcs from the start of a gap to each arc, and from each arc to the end of a gap. -/
noncomputable def tails (g : Gap) : Nat := Q.low (Q.froms.get g.start) (Q.froms.get g.back)
noncomputable def heads (g : Gap) : Nat := Q.low (Q.tos.get g.stop) (Q.tos.get g.ahead)

/-- One for each arc that a gap keeps quiet. -/
noncomputable def shut (g : Gap) : Nat := Q.cmp (Q.tails g + Q.heads g) (Q.sheet.grid.gapNeed g * Q.ones + Q.lifts)

/-- The first and the second gap of a window.  Lanes that cannot win have at least 8. -/
noncomputable def early (g : Gap) : Nat := Q.tails g + (2 - Q.sheet.grid.gapNeed g) * Q.ones + 8 * Q.shut g
noncomputable def late (g : Gap) : Nat := Q.heads g + (1 - Q.sheet.grid.gapNeed g) * Q.ones + 8 * Q.shut g

/-- An arc wins beside `e` where the sum of the two gaps is not larger than this. -/
noncomputable def limit (e : Arc) : Nat :=
  let near := Q.cmp (Q.froms.get e.tail + Q.tos.get e.head) (Q.sheet.grid.need e.tail e.head * Q.ones + Q.lifts)
  (bif Nat.ble Q.sheet.flats e.edge then
    (2 * Q.ones + Q.cmp (Q.sheet.grid.key e.edge * Q.ones) Q.keys) &&& (2 ^ Q.wide - 1) * Q.lifts
  else 3 * Q.ones + Q.lifts) &&& (2 ^ Q.wide - 1) * (Q.ones - near)

/-- The prices of the lanes where `x ≤ y`. -/
def wins (x y : Nat) : Nat := (Q.cost &&& (2 ^ Q.wide - 1) * Q.cmp x y) % (2 ^ Q.wide - 1)

/-- The prices of the edges that a gap keeps quiet, in one direction or in both. -/
noncomputable def quiet (g : Gap) : Nat :=
  let s := Q.shut g
  (Q.cost &&& (2 ^ Q.wide - 1) * (s % 2 ^ (Q.wide * Q.sheet.m) ||| s >>> (Q.wide * Q.sheet.m))) % (2 ^ Q.wide - 1)

/-! ### What the checks say -/

structure Facts : Prop where
  wide : 16 ≤ Q.wide
  ones : Q.ones = fill Q.wide 1 Q.size
  small : ∀ x ∈ [Q.lifts, Q.keys, Q.cost, Q.tl, Q.ta, Q.tb, Q.hl, Q.ha, Q.hb], x < 2 ^ (Q.wide * Q.size)
  sum : (tot Q.size fun i => lane Q.wide Q.cost i) < 2 ^ Q.wide - 1
  fine : Q.fine ≤ Q.sheet.κ
  lane : ∀ i < Q.size, Q.laneOk i = true
  place : ∀ x < Q.sheet.n + 2, Q.placeOk x = true

variable {Q}

theorem facts (h : Q.allOk = true) : Q.Facts := by
  simp only [allOk, shapeOk, Bool.and_eq_true, Nat.ble_eq, Nat.beq_eq, Nat.blt_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨w, o⟩, s⟩, t⟩, f⟩, l⟩, p⟩ := h
  refine ⟨w, eq_fill (by omega) (by rw [Nat.one_mul]; exact o), fun x hx => ?_, t, f,
    fun i hi => List.all_eq_true.1 l i (List.mem_range.2 hi), fun x hx => List.all_eq_true.1 p x (List.mem_range.2 hx)⟩
  have := List.all_eq_true.1 s x hx
  simpa using this

/-- What the check of a lane says. -/
structure LaneFacts (Q : Ruler) (i : Nat) : Prop where
  tail : LerProof.lane Q.wide Q.tl i = (Q.tailPos i).l ∧ LerProof.lane Q.wide Q.ta i = (Q.tailPos i).a ∧
    LerProof.lane Q.wide Q.tb i = (Q.tailPos i).b
  head : LerProof.lane Q.wide Q.hl i = (Q.headPos i).l ∧ LerProof.lane Q.wide Q.ha i = (Q.headPos i).a ∧
    LerProof.lane Q.wide Q.hb i = (Q.headPos i).b
  tail_le : (Q.tailPos i).l ≤ 1000 ∧ (Q.tailPos i).a ≤ 1000 ∧ (Q.tailPos i).b ≤ 1000
  head_le : (Q.headPos i).l ≤ 1000 ∧ (Q.headPos i).a ≤ 1000 ∧ (Q.headPos i).b ≤ 1000
  lift : LerProof.lane Q.wide Q.lifts i = if Q.sheet.flats ≤ i ∧ i < Q.sheet.m then 1 else 0
  key : LerProof.lane Q.wide Q.keys i = Q.sheet.grid.key (Q.arc i).edge ∧ LerProof.lane Q.wide Q.keys i < 2 ^ (Q.wide - 1)
  cost : Q.sheet.price (Q.arc i).edge * 2 ^ Q.fine ≤ LerProof.lane Q.wide Q.cost i * 2 ^ Q.sheet.κ

theorem Facts.at (F : Q.Facts) {i : Nat} (hi : i < Q.size) : LaneFacts Q i := by
  have h := F.lane i hi
  simp only [laneOk, Bool.and_eq_true, Nat.ble_eq, Nat.beq_eq, Nat.blt_eq, Tables.cut_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e⟩, f⟩, a'⟩, b'⟩, c'⟩, d'⟩, e'⟩, f'⟩, up⟩, key⟩, key'⟩, cost⟩ := h
  refine ⟨⟨a, b, c⟩, ⟨d, e, f⟩, ⟨a', b', c'⟩, ⟨d', e', f'⟩, ?_, ⟨key, key'⟩, cost⟩
  rw [up]
  cases x : Nat.ble Q.sheet.flats i && Nat.blt i Q.sheet.m with
  | true =>
    simp only [Bool.and_eq_true, Nat.ble_eq, Nat.blt_eq] at x
    rw [if_pos x]; rfl
  | false =>
    rw [if_neg fun y => ?_]; · rfl
    have : (Nat.ble Q.sheet.flats i && Nat.blt i Q.sheet.m) = true := by simpa using y
    rw [x] at this; exact absurd this (by decide)

section
variable (F : Q.Facts)
include F

theorem Facts.pow : 32768 ≤ 2 ^ (Q.wide - 1) ∧ 2 ^ Q.wide = 2 * 2 ^ (Q.wide - 1) := by
  have w := F.wide
  refine ⟨Nat.le_trans (by decide : 32768 ≤ 2 ^ 15) (Nat.pow_le_pow_right (by decide) (by omega)), ?_⟩
  rw [← Nat.pow_succ']; congr 1; omega

theorem Facts.packs {x : Nat} (hx : x ∈ [Q.lifts, Q.keys, Q.cost, Q.tl, Q.ta, Q.tb, Q.hl, Q.ha, Q.hb]) {f : Nat → Nat}
    (h : ∀ i < Q.size, LerProof.lane Q.wide x i = f i) : Packs Q.wide Q.size x f := .of_cut (F.small x hx) h

theorem Facts.all {c : Nat} (h : c < 2 ^ Q.wide) : Packs Q.wide Q.size (c * Q.ones) fun _ => c := by
  rw [F.ones]; exact .all h

theorem Facts.over {x y : Nat} {f g : Nat → Nat} (hx : Packs Q.wide Q.size x f) (hy : Packs Q.wide Q.size y g)
    (lx : ∀ j < Q.size, f j < 32768) (ly : ∀ j < Q.size, g j < 32768) : Packs Q.wide Q.size (Q.over x y) fun j => f j - g j := by
  have p := F.pow
  have w := F.wide
  rw [Ruler.over, F.ones]
  exact .over (by omega) hx hy (fun j hj => by have := lx j hj; omega) fun j hj => by have := ly j hj; omega

theorem Facts.low {x y : Nat} {f g : Nat → Nat} (hx : Packs Q.wide Q.size x f) (hy : Packs Q.wide Q.size y g)
    (lx : ∀ j < Q.size, f j < 32768) (ly : ∀ j < Q.size, g j < 32768) : Packs Q.wide Q.size (Q.low x y) fun j => min (f j) (g j) := by
  have p := F.pow
  have w := F.wide
  rw [Ruler.low, F.ones]
  exact .low (by omega) hx hy (fun j hj => by have := lx j hj; omega) fun j hj => by have := ly j hj; omega

theorem Facts.cmp {x y : Nat} {f g : Nat → Nat} (hx : Packs Q.wide Q.size x f) (hy : Packs Q.wide Q.size y g)
    (lx : ∀ j < Q.size, f j < 2 ^ (Q.wide - 1)) (ly : ∀ j < Q.size, g j < 2 ^ (Q.wide - 1)) :
    Packs Q.wide Q.size (Q.cmp x y) fun j => if f j ≤ g j then 1 else 0 := by
  have w := F.wide
  rw [Ruler.cmp, F.ones]
  exact .test (by omega) hx hy lx ly

theorem Facts.fromRow {p : Pos} (hp : p.l ≤ 1000 ∧ p.a ≤ 1000 ∧ p.b ≤ 1000) :
    Packs Q.wide Q.size (Q.fromRow p) fun i => min 8 (p.need (Q.tailPos i)) := by
  obtain ⟨pw, pw'⟩ := F.pow
  have L := F.packs (x := Q.tl) (by simp) fun i hi => (F.at hi).tail.1
  have A := F.packs (x := Q.ta) (by simp) fun i hi => (F.at hi).tail.2.1
  have B := F.packs (x := Q.tb) (by simp) fun i hi => (F.at hi).tail.2.2
  have le (i : Nat) (hi : i < Q.size) := (F.at hi).tail_le
  have cl := F.all (c := p.l) (by omega)
  have ca := F.all (c := p.a) (by omega)
  have cb := F.all (c := p.b) (by omega)
  have side {x : Nat} {f : Nat → Nat} (X : Packs Q.wide Q.size x f) (c : Nat) (hc : c ≤ 1000) (hf : ∀ i < Q.size, f i ≤ 1000) :=
    (F.over (F.all (c := c) (by omega)) X (fun _ _ => by omega) fun i hi => by have := hf i hi; omega).add
      (F.over (X.add cl fun i hi => by have := hf i hi; omega) (L.add (F.all (c := c) (by omega)) fun i hi => by have := le i hi; omega)
        (fun i hi => by have := hf i hi; omega) fun i hi => by have := le i hi; omega)
      fun i hi => by have := hf i hi; have := le i hi; omega
  have a := side A p.a hp.2.1 fun i hi => (le i hi).2.1
  have b := side B p.b hp.2.2 fun i hi => (le i hi).2.2
  have l := (F.over cl L (fun _ _ => by omega) fun i hi => by have := le i hi; omega).mul (c := 8) fun i hi => by omega
  have all := (l.add a fun i hi => by have := le i hi; omega).add b fun i hi => by have := le i hi; omega
  refine (F.low (F.all (c := 8) (by omega)) all (fun _ _ => by omega) fun i hi => by have := le i hi; omega).congr fun i hi => ?_
  simp only [Pos.need]; omega

theorem Facts.toRow {q : Pos} (hq : q.l ≤ 1000 ∧ q.a ≤ 1000 ∧ q.b ≤ 1000) :
    Packs Q.wide Q.size (Q.toRow q) fun i => min 8 ((Q.headPos i).need q) := by
  obtain ⟨pw, pw'⟩ := F.pow
  have L := F.packs (x := Q.hl) (by simp) fun i hi => (F.at hi).head.1
  have A := F.packs (x := Q.ha) (by simp) fun i hi => (F.at hi).head.2.1
  have B := F.packs (x := Q.hb) (by simp) fun i hi => (F.at hi).head.2.2
  have le (i : Nat) (hi : i < Q.size) := (F.at hi).head_le
  have cl := F.all (c := q.l) (by omega)
  have side {x : Nat} {f : Nat → Nat} (X : Packs Q.wide Q.size x f) (c : Nat) (hc : c ≤ 1000) (hf : ∀ i < Q.size, f i ≤ 1000) :=
    (F.over X (F.all (c := c) (by omega)) (fun i hi => by have := hf i hi; omega) fun _ _ => by omega).add
      (F.over ((F.all (c := c) (by omega)).add L fun i hi => by have := le i hi; omega) (X.add cl fun i hi => by have := hf i hi; omega)
        (fun i hi => by have := le i hi; omega) fun i hi => by have := hf i hi; omega)
      fun i hi => by have := hf i hi; have := le i hi; omega
  have a := side A q.a hq.2.1 fun i hi => (le i hi).2.1
  have b := side B q.b hq.2.2 fun i hi => (le i hi).2.2
  have l := (F.over L cl (fun i hi => by have := le i hi; omega) fun _ _ => by omega).mul (c := 8) fun i hi => by have := le i hi; omega
  have all := (l.add a fun i hi => by have := le i hi; omega).add b fun i hi => by have := le i hi; omega
  refine (F.low (F.all (c := 8) (by omega)) all (fun _ _ => by omega) fun i hi => by have := le i hi; omega).congr fun i hi => ?_
  simp only [Pos.need]; omega

end

/-! ### What the rows are -/

theorem _root_.LerProof.Grid.need_to_near {𝓖 : Grid} {x : Nat} (h : x ≠ 𝓖.near) : 𝓖.need x 𝓖.near = 1000000 := by
  rw [Grid.need, if_neg fun c => ?_, if_pos (Or.inr rfl)]
  exact c.elim h near_ne_far

theorem _root_.LerProof.Grid.need_from_far {𝓖 : Grid} {y : Nat} (h : y ≠ 𝓖.far) : 𝓖.need 𝓖.far y = 1000000 := by
  rw [Grid.need, if_neg fun c => ?_, if_pos (Or.inl rfl)]
  exact c.elim (fun e => near_ne_far e.symm) h

section
variable (F : Q.Facts) (f : Q.sheet.Facts)
include f

theorem arc_mem {i : Nat} (hi : i < Q.size) : Q.arc i ∈ Q.sheet.grid.arcs ∧ (Q.arc i).edge < Q.sheet.m ∧
    Q.sheet.grid.rises (Q.arc i) = decide (Q.sheet.flats ≤ i ∧ i < Q.sheet.m) := by
  rw [size] at hi
  have fm := f.flats
  rw [arc]
  cases c : Nat.blt i Q.sheet.m with
  | true =>
    have lt : i < Q.sheet.m := by simpa using c
    rw [cond_true]
    obtain ⟨a, b⟩ := f.known (a := ⟨i, Q.sheet.one i, Q.sheet.two i⟩) lt (by simp [Sheet.known])
    refine ⟨a, lt, b.trans ?_⟩
    simp [lt]
  | false =>
    have ge : Q.sheet.m ≤ i := by
      rcases Nat.lt_or_ge i Q.sheet.m with h | h
      · rw [show Nat.blt i Q.sheet.m = true by simpa using h] at c; exact absurd c (by decide)
      · exact h
    rw [cond_false]
    obtain ⟨a, b⟩ := f.known (a := ⟨i - Q.sheet.m, Q.sheet.two (i - Q.sheet.m), Q.sheet.one (i - Q.sheet.m)⟩)
      (show i - Q.sheet.m < Q.sheet.m by omega) (by
        rw [Sheet.known]
        cases d : Nat.beq (Q.sheet.one (i - Q.sheet.m)) (Q.sheet.two (i - Q.sheet.m)) with
        | true => rw [cond_true]; simpa using (Nat.eq_of_beq_eq_true d).symm
        | false => simp; omega)
    refine ⟨a, (by omega : i - Q.sheet.m < Q.sheet.m), b.trans ?_⟩
    rw [Bool.eq_iff_iff]; simp only [decide_eq_true_eq]; omega

/-- The lane of an arc. -/
def lane (Q : Ruler) (a : Arc) : Nat := if Q.sheet.one a.edge = a.tail ∧ Q.sheet.two a.edge = a.head then a.edge else Q.sheet.m + a.edge

theorem lane_ok {a : Arc} (ha : a ∈ Q.sheet.grid.arcs) : Q.lane a < Q.size ∧ Q.arc (Q.lane a) = a := by
  obtain ⟨x, hx, ha⟩ := List.mem_flatMap.1 ha
  have A := f.arc hx ha
  have e := A.edge
  rw [lane, size]
  split
  · rename_i h
    refine ⟨by omega, ?_⟩
    rw [arc, show Nat.blt a.edge Q.sheet.m = true by simpa using e, cond_true, h.1, h.2]
  · rename_i h
    rcases Sheet.known_ends A.known with h' | ⟨lt, h1, h2⟩
    · exact absurd h' h
    · refine ⟨by omega, ?_⟩
      have : Nat.blt (Q.sheet.m + a.edge) Q.sheet.m = false := by
        cases c : Nat.blt (Q.sheet.m + a.edge) Q.sheet.m with
        | false => rfl
        | true => have := (show Q.sheet.m + a.edge < Q.sheet.m by simpa using c); omega
      rw [arc, this, cond_false, Nat.add_sub_cancel_left, h1, h2]

theorem arc_ends {a : Arc} (ha : a ∈ Q.sheet.grid.arcs) :
    (a.tail = Q.sheet.n + 1 ∨ a.tail < Q.sheet.n) ∧ (a.head = Q.sheet.n ∨ a.head < Q.sheet.n) := by
  rcases (f.grid_ok.arc ha).1 with ⟨t, h, _⟩ | ⟨t, h, _⟩ | ⟨t, h, _⟩ | ⟨t, h, _, _⟩
  · exact ⟨Or.inl t, Or.inr h⟩
  · exact ⟨Or.inr t, Or.inl h⟩
  · exact ⟨Or.inr t, Or.inr h⟩
  · exact ⟨Or.inr t, Or.inr h⟩

include F

theorem Facts.from_ok {x : Nat} (hx : x ≤ Q.sheet.n + 1) :
    Packs Q.wide Q.size (Q.froms.get x) fun i => min 8 (Q.sheet.grid.need x (Q.arc i).tail) := by
  have pw := F.pow
  have p := F.place x (by omega)
  have ends {i : Nat} (hi : i < Q.size) := (arc_ends f (arc_mem f hi).1).1
  rw [placeOk] at p
  cases c : Nat.blt x Q.sheet.n with
  | true =>
    have lt : x < Q.sheet.n := by simpa using c
    simp only [c, cond_true, Bool.and_eq_true, Nat.ble_eq, Nat.beq_eq] at p
    obtain ⟨⟨⟨⟨l, a⟩, b⟩, e⟩, _⟩ := p
    rw [e]
    refine (F.fromRow ⟨l, a, b⟩).congr fun i hi => ?_
    have one := (f.grid_ok.level x lt).1
    rw [tailPos]
    rcases ends hi with h | h
    · rw [h, Nat.beq_refl, cond_true]
      have : Q.sheet.grid.need x (Q.sheet.n + 1) = 1000000 := need_to_near (show x ≠ Q.sheet.n + 1 by omega)
      rw [this]
      have : 1 ≤ (Q.sheet.pos x).l := one
      simp only [Pos.need]; omega
    · have ne : Nat.beq (Q.arc i).tail (Q.sheet.n + 1) = false := by
        cases d : Nat.beq (Q.arc i).tail (Q.sheet.n + 1) with
        | false => rfl
        | true => have := Nat.eq_of_beq_eq_true d; omega
      rw [ne, cond_false, need_inner (show x < Q.sheet.grid.n from lt) (show _ < Q.sheet.grid.n from h)]; rfl
  | false =>
    have ge : ¬ x < Q.sheet.n := fun h => by rw [show Nat.blt x Q.sheet.n = true by simpa using h] at c; exact absurd c (by decide)
    rw [c, cond_false] at p
    cases d : Nat.beq x Q.sheet.n with
    | true =>
      have e := Nat.eq_of_beq_eq_true d
      simp only [d, cond_true, Bool.and_eq_true, Nat.beq_eq] at p
      rw [p.1]
      refine (F.all (c := 8) (by omega)).congr fun i hi => ?_
      have := ends hi
      rw [e, show Q.sheet.grid.need Q.sheet.n (Q.arc i).tail = 1000000 from need_from_far (show (Q.arc i).tail ≠ Q.sheet.n by omega)]; rfl
    | false =>
      have e : x = Q.sheet.n + 1 := by have := Sheet.beq_false d; omega
      simp only [d, cond_false, Bool.and_eq_true, Nat.beq_eq] at p
      rw [p.1]
      refine Packs.zero' fun i _ => ?_
      rw [e, show Q.sheet.grid.need (Q.sheet.n + 1) (Q.arc i).tail = 0 from need_near _]; rfl

theorem Facts.to_ok {z : Nat} (hz : z ≤ Q.sheet.n + 1) :
    Packs Q.wide Q.size (Q.tos.get z) fun i => min 8 (Q.sheet.grid.need (Q.arc i).head z) := by
  have pw := F.pow
  have p := F.place z (by omega)
  have ends {i : Nat} (hi : i < Q.size) := (arc_ends f (arc_mem f hi).1).2
  rw [placeOk] at p
  cases c : Nat.blt z Q.sheet.n with
  | true =>
    have lt : z < Q.sheet.n := by simpa using c
    simp only [c, cond_true, Bool.and_eq_true, Nat.ble_eq, Nat.beq_eq] at p
    obtain ⟨⟨⟨⟨l, a⟩, b⟩, _⟩, e⟩ := p
    rw [e]
    refine (F.toRow ⟨l, a, b⟩).congr fun i hi => ?_
    have one := (f.grid_ok.level z lt).2
    rw [headPos]
    rcases ends hi with h | h
    · rw [h, Nat.beq_refl, cond_true]
      have : Q.sheet.grid.need Q.sheet.n z = 1000000 := need_from_far (show z ≠ Q.sheet.n by omega)
      rw [this]
      have : (Q.sheet.pos z).l < Q.sheet.top := one
      simp only [Pos.need]; omega
    · have ne : Nat.beq (Q.arc i).head Q.sheet.n = false := by
        cases d : Nat.beq (Q.arc i).head Q.sheet.n with
        | false => rfl
        | true => have := Nat.eq_of_beq_eq_true d; omega
      rw [ne, cond_false, need_inner (show _ < Q.sheet.grid.n from h) (show z < Q.sheet.grid.n from lt)]; rfl
  | false =>
    have ge : ¬ z < Q.sheet.n := fun h => by rw [show Nat.blt z Q.sheet.n = true by simpa using h] at c; exact absurd c (by decide)
    rw [c, cond_false] at p
    cases d : Nat.beq z Q.sheet.n with
    | true =>
      have e := Nat.eq_of_beq_eq_true d
      simp only [d, cond_true, Bool.and_eq_true, Nat.beq_eq] at p
      rw [p.2]
      refine Packs.zero' fun i _ => ?_
      rw [e, show Q.sheet.grid.need (Q.arc i).head Q.sheet.n = 0 from need_far _]; rfl
    | false =>
      have e : z = Q.sheet.n + 1 := by have := Sheet.beq_false d; omega
      simp only [d, cond_false, Bool.and_eq_true, Nat.beq_eq] at p
      rw [p.2]
      refine (F.all (c := 8) (by omega)).congr fun i hi => ?_
      have := ends hi
      rw [e, show Q.sheet.grid.need (Q.arc i).head (Q.sheet.n + 1) = 1000000 from
        need_to_near (show (Q.arc i).head ≠ Q.sheet.n + 1 by omega)]; rfl

end

/-! ### Winners -/

/-- The places of a gap are places, and it needs at most one sideways arc. -/
structure Fine (Q : Ruler) (g : Gap) : Prop where
  start : g.start ≤ Q.sheet.n + 1
  back : g.back ≤ Q.sheet.n + 1
  stop : g.stop ≤ Q.sheet.n + 1
  ahead : g.ahead ≤ Q.sheet.n + 1
  need : Q.sheet.grid.gapNeed g ≤ 1

theorem lift_le {𝓖 : Grid} (a : Arc) : 𝓖.lift a ≤ 1 := by rw [lift]; split <;> omega

theorem flag_le (A : Prop) [Decidable A] : (if A then 1 else 0) ≤ 1 := by split <;> omega

/-- What `Q.limit` is. -/
noncomputable def bar (Q : Ruler) (e a : Arc) : Nat :=
  if Q.sheet.grid.spare e a then
    if Q.sheet.grid.rises e then
      if Q.sheet.grid.rises a then 2 + (if Q.sheet.grid.key e.edge ≤ Q.sheet.grid.key a.edge then 1 else 0) else 0
    else 3 + Q.sheet.grid.lift a
  else 0

/-- Prices of some lanes, together. -/
theorem Facts.cost_sum (F : Q.Facts) {y : Nat} {g : Nat → Nat} (hy : Packs Q.wide Q.size y g) (one : ∀ i < Q.size, g i ≤ 1) :
    (Q.cost &&& (2 ^ Q.wide - 1) * y) % (2 ^ Q.wide - 1) = tot Q.size fun i => if g i = 1 then LerProof.lane Q.wide Q.cost i else 0 := by
  have w := F.wide
  refine Packs.sum (by omega) ((F.packs (x := Q.cost) (by simp) fun _ _ => rfl).keep hy one) (Nat.lt_of_le_of_lt ?_ F.sum)
  exact tot_mono fun i _ => by split <;> omega

section
variable (F : Q.Facts) (f : Q.sheet.Facts)
include F f

theorem Facts.lifts_ok : Packs Q.wide Q.size Q.lifts fun i => Q.sheet.grid.lift (Q.arc i) :=
  F.packs (by simp) fun i hi => by
    rw [(F.at hi).lift, lift, (arc_mem f hi).2.2]
    by_cases c : Q.sheet.flats ≤ i ∧ i < Q.sheet.m
    · rw [if_pos c, if_pos (by simpa using c)]
    · rw [if_neg c, if_neg (by simpa using c)]

theorem Facts.tails_ok {g : Gap} (h : Q.Fine g) : Packs Q.wide Q.size (Q.tails g) fun i => min 8 (Q.sheet.grid.toTail g (Q.arc i)) :=
  (F.low (F.from_ok f h.start) (F.from_ok f h.back) (fun _ _ => by omega) fun _ _ => by omega).congr fun i _ => by
    simp only [toTail]; omega

theorem Facts.heads_ok {g : Gap} (h : Q.Fine g) : Packs Q.wide Q.size (Q.heads g) fun i => min 8 (Q.sheet.grid.fromHead g (Q.arc i)) :=
  (F.low (F.to_ok f h.stop) (F.to_ok f h.ahead) (fun _ _ => by omega) fun _ _ => by omega).congr fun i _ => by
    simp only [fromHead]; omega

theorem Facts.shut_ok {g : Gap} (h : Q.Fine g) :
    Packs Q.wide Q.size (Q.shut g) fun i => if Q.sheet.grid.free g (Q.arc i) then 0 else 1 := by
  have pw := F.pow
  have n := h.need
  have up (i : Nat) := lift_le (𝓖 := Q.sheet.grid) (Q.arc i)
  refine (F.cmp ((F.tails_ok f h).add (F.heads_ok f h) fun _ _ => by omega)
    ((F.all (c := Q.sheet.grid.gapNeed g) (by omega)).add (F.lifts_ok f) fun i _ => by have := up i; omega)
    (fun _ _ => by omega) fun i _ => by have := up i; omega).congr fun i _ => ?_
  have := up i
  by_cases c : Q.sheet.grid.free g (Q.arc i) = true
  · rw [if_pos c]
    simp only [free, decide_eq_true_eq] at c
    rw [if_neg (by omega)]
  · rw [if_neg c]
    simp only [free, decide_eq_true_eq] at c
    rw [if_pos (by omega)]

theorem Facts.early_ok {g : Gap} (h : Q.Fine g) : Packs Q.wide Q.size (Q.early g) fun i =>
    min 8 (Q.sheet.grid.toTail g (Q.arc i)) + (2 - Q.sheet.grid.gapNeed g) + 8 * if Q.sheet.grid.free g (Q.arc i) then 0 else 1 := by
  have pw := F.pow
  exact ((F.tails_ok f h).add (F.all (by omega)) fun _ _ => by omega).add ((F.shut_ok f h).mul fun i _ => by split <;> omega)
    fun i _ => by split <;> omega

theorem Facts.late_ok {g : Gap} (h : Q.Fine g) : Packs Q.wide Q.size (Q.late g) fun i =>
    min 8 (Q.sheet.grid.fromHead g (Q.arc i)) + (1 - Q.sheet.grid.gapNeed g) + 8 * if Q.sheet.grid.free g (Q.arc i) then 0 else 1 := by
  have pw := F.pow
  exact ((F.heads_ok f h).add (F.all (by omega)) fun _ _ => by omega).add ((F.shut_ok f h).mul fun i _ => by split <;> omega)
    fun i _ => by split <;> omega

theorem Facts.limit_ok {e : Arc} (he : e ∈ Q.sheet.grid.arcs) : Packs Q.wide Q.size (Q.limit e) fun i => Q.bar e (Q.arc i) := by
  obtain ⟨pw, pw'⟩ := F.pow
  have up (i : Nat) := lift_le (𝓖 := Q.sheet.grid) (Q.arc i)
  obtain ⟨li, eq⟩ := lane_ok f he
  have ends := arc_ends f he
  have own := (F.at li).key
  rw [own.1, eq] at own
  have rise : Q.sheet.grid.rises e = decide (Q.sheet.flats ≤ e.edge) := by
    obtain ⟨x, hx, he⟩ := List.mem_flatMap.1 he
    exact (f.known (f.arc hx he).edge (f.arc hx he).known).2
  have one : Q.sheet.grid.need e.tail e.head ≤ 1 := by
    rw [f.grid_ok.need_one he, flats, List.countP_cons, List.countP_nil]; split <;> omega
  have keys : Packs Q.wide Q.size Q.keys fun i => Q.sheet.grid.key (Q.arc i).edge := F.packs (by simp) fun i hi => (F.at hi).key.1
  have near := F.cmp ((F.from_ok f (x := e.tail) (by omega)).add (F.to_ok f (z := e.head) (by omega)) fun _ _ => by omega)
    ((F.all (c := Q.sheet.grid.need e.tail e.head) (by omega)).add (F.lifts_ok f) fun i _ => by have := up i; omega)
    (fun _ _ => by omega) fun i _ => by have := up i; omega
  have far := (F.all (c := 1) (by omega)).sub near fun _ _ => flag_le _
  rw [Nat.one_mul] at far
  have key := (F.cmp (F.all (c := Q.sheet.grid.key e.edge) (by omega)) keys (fun _ _ => own.2) fun i hi => by
    have := (F.at hi).key; rw [this.1] at this; exact this.2)
  have both {y : Nat} {g : Nat → Nat} (hy : Packs Q.wide Q.size y g) (e' : ∀ i < Q.size, (if Q.sheet.grid.rises e then
      if Q.sheet.grid.rises (Q.arc i) then 2 + (if Q.sheet.grid.key e.edge ≤ Q.sheet.grid.key (Q.arc i).edge then 1 else 0) else 0
      else 3 + Q.sheet.grid.lift (Q.arc i)) = g i) :=
      (hy.keep far fun _ _ => Nat.sub_le _ _).congr (g := fun i => Q.bar e (Q.arc i)) fun i hi => by
    have := up i
    show _ = Q.bar e (Q.arc i)
    rw [bar, e' i hi]
    by_cases c : Q.sheet.grid.spare e (Q.arc i) = true
    · rw [if_pos c]
      simp only [spare, decide_eq_true_eq] at c
      rw [if_pos (by rw [if_neg (by omega)])]
    · rw [if_neg c]
      simp only [spare, decide_eq_true_eq] at c
      rw [if_neg (by rw [if_pos (by omega)]; decide)]
  rw [limit]
  cases c : Nat.ble Q.sheet.flats e.edge with
  | true =>
    have r : Q.sheet.grid.rises e = true := by rw [rise]; simpa using c
    rw [cond_true]
    refine both (((F.all (c := 2) (by omega)).add key fun i _ => by
      have := flag_le (Q.sheet.grid.key e.edge ≤ Q.sheet.grid.key (Q.arc i).edge); omega).keep (F.lifts_ok f) fun i _ => up i) fun i _ => ?_
    rw [if_pos r, lift]
    cases Q.sheet.grid.rises (Q.arc i) <;> simp
  | false =>
    have r : Q.sheet.grid.rises e = false := by
      rw [rise]; refine decide_eq_false fun h => ?_
      rw [show Nat.ble Q.sheet.flats e.edge = true by simpa using h] at c; exact absurd c (by decide)
    rw [cond_false]
    exact both ((F.all (c := 3) (by omega)).add (F.lifts_ok f) fun i _ => by have := up i; omega) fun i _ => by rw [r]; rfl

/-- **The arcs that win beside an own arc.** -/
theorem Facts.single_le {g g' : Gap} {e : Arc} (hg : Q.Fine g) (he : e ∈ Q.sheet.grid.arcs) (hg' : Q.Fine g') :
    Q.sheet.grid.single Q.sheet.π g e g' ≤ Q.wins (Q.early g + Q.late g') (Q.limit e) * unitOf Q.fine := by
  obtain ⟨pw, pw'⟩ := F.pow
  have up (i : Nat) := lift_le (𝓖 := Q.sheet.grid) (Q.arc i)
  have flag (A : Prop) [Decidable A] := flag_le A
  have n := hg.need
  have n' := hg'.need
  have row := F.cmp ((F.early_ok f hg).add (F.late_ok f hg') fun i _ => by split <;> split <;> omega) (F.limit_ok f he)
    (fun i _ => by split <;> split <;> omega) fun i _ => by
      have := up i
      rw [bar]; split
      · split
        · split
          · split <;> omega
          · omega
        · omega
      · omega
  rw [wins, F.cost_sum row fun _ _ => flag_le _, single, ← rsum_tot, Rat.mul_comm, ← rsum_mul]
  let u := unitOf Q.sheet.κ
  have e0 := Rat.le_of_lt (unitOf_pos Q.fine)
  -- each winner is in its lane
  have nodup : ((Q.sheet.grid.winners g e g').map Q.lane).Nodup := by
    rw [List.nodup_iff_pairwise_ne, List.pairwise_map]
    have all : Q.sheet.grid.arcs.Nodup := List.nodup_iff_pairwise_ne.2
      ((List.pairwise_map.1 (List.nodup_iff_pairwise_ne.1 f.apart)).imp fun ne e => ne (by rw [e]))
    refine List.Pairwise.imp_of_mem (fun {a b} ha hb ne e => ne ?_) (List.nodup_iff_pairwise_ne.1 (all.filter _))
    rw [← (lane_ok f (List.mem_filter.1 ha).1).2, e, (lane_ok f (List.mem_filter.1 hb).1).2]
  let h (i : Nat) : Rat := unitOf Q.fine * ((if (if min 8 (Q.sheet.grid.toTail g (Q.arc i)) + (2 - Q.sheet.grid.gapNeed g) +
    (8 * if Q.sheet.grid.free g (Q.arc i) then 0 else 1) + (min 8 (Q.sheet.grid.fromHead g' (Q.arc i)) + (1 - Q.sheet.grid.gapNeed g') +
      8 * if Q.sheet.grid.free g' (Q.arc i) then 0 else 1) ≤ Q.bar e (Q.arc i) then 1 else 0) = 1
        then LerProof.lane Q.wide Q.cost i else 0 : Nat) : Rat)
  have h0 (i : Nat) : 0 ≤ h i := Rat.mul_nonneg e0 Rat.natCast_nonneg
  refine Rat.le_trans ?_ (rsum_image Q.lane (m := List.range Q.size) (f := h) h0 nodup fun a ha =>
    Or.inr (List.mem_range.2 (lane_ok f (List.mem_filter.1 ha).1).1))
  refine rsum_le fun a ha => ?_
  obtain ⟨mem, win⟩ := List.mem_filter.1 ha
  obtain ⟨la, eq⟩ := lane_ok f mem
  simp only [Bool.and_eq_true] at win
  obtain ⟨⟨⟨fr, sp⟩, fr'⟩, tk⟩ := win
  simp only [h, eq, if_pos fr, if_pos fr', bar, if_pos sp]
  have good : min 8 (Q.sheet.grid.toTail g a) + (2 - Q.sheet.grid.gapNeed g) + 8 * 0 + (min 8 (Q.sheet.grid.fromHead g' a) +
      (1 - Q.sheet.grid.gapNeed g') + 8 * 0) ≤ if Q.sheet.grid.rises e then
        if Q.sheet.grid.rises a then 2 + (if Q.sheet.grid.key e.edge ≤ Q.sheet.grid.key a.edge then 1 else 0) else 0
        else 3 + Q.sheet.grid.lift a := by
    rw [takes] at tk
    rw [lift]
    cases r : Q.sheet.grid.rises e <;> cases r' : Q.sheet.grid.rises a <;> simp [r, r'] at tk ⊢
    · omega
    · omega
    · by_cases k : Q.sheet.grid.key e.edge ≤ Q.sheet.grid.key a.edge
      · rw [if_pos k]; omega
      · rw [if_neg k]; omega
  rw [if_pos good, if_pos rfl]
  -- the price in the units of the row
  have price := (F.at la).cost
  rw [eq] at price
  have one := unitOf_mul Q.fine
  have one' := unitOf_mul Q.sheet.κ
  have u0 := Rat.le_of_lt (unitOf_pos Q.sheet.κ)
  have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 price) (Rat.mul_nonneg e0 u0)
  rw [Rat.natCast_mul, Rat.natCast_mul] at this
  show (Q.sheet.price a.edge : Rat) * unitOf Q.sheet.κ ≤ _
  generalize ((2 ^ Q.fine : Nat) : Rat) = s at *
  generalize ((2 ^ Q.sheet.κ : Nat) : Rat) = t at *
  generalize unitOf Q.fine = x at *
  generalize unitOf Q.sheet.κ = y at *
  have a1 : (Q.sheet.price a.edge : Rat) * s * (x * y) = Q.sheet.price a.edge * y * (s * x) := by grind
  have a2 : (LerProof.lane Q.wide Q.cost (Q.lane a) : Rat) * t * (x * y) = x * LerProof.lane Q.wide Q.cost (Q.lane a) * (t * y) := by grind
  rwa [a1, a2, one, one', Rat.mul_one, Rat.mul_one] at this

end

/-! ### Quiet edges -/

/-- The arcs of a shortest path are not free. -/
theorem path_shut {𝓖 : Grid} (ok : 𝓖.Ok) {g : Gap} {l : List Arc} (p : 𝓖.Path g.start l g.stop) (few : 𝓖.gapNeed g = 𝓖.flats l) :
    ∀ a ∈ l, 𝓖.free g a = false := fun a ha => by
  obtain ⟨l₁, l₂, rfl⟩ := List.append_of_mem ha
  obtain ⟨y, p₁, _, rfl, p₂⟩ := Ok.path_append.1 p
  have a₁ := ok.path_need p₁
  have a₂ := ok.path_need p₂
  rw [Ok.flats_append, Ok.flats_cons] at few
  refine decide_eq_false fun h => ?_
  simp only [toTail, fromHead] at h
  omega

/-- The edges of a path with at most one sideways arc are different. -/
theorem path_nodup {𝓖 : Grid} (ok : 𝓖.Ok) {l : List Arc} {x z : Nat} (p : 𝓖.Path x l z) (few : 𝓖.flats l ≤ 1) : (edgesOf l).Nodup := by
  rw [List.nodup_iff_pairwise_ne, List.pairwise_map]
  refine List.Pairwise.imp_of_mem (fun {a b} ha hb lt e => ?_) (ok.path_order p few).1
  rcases ok.sound.same a (Ok.path_arcs p a ha) b (Ok.path_arcs p b hb) e with h | h
  · rw [h] at lt; exact Nat.lt_irrefl _ lt
  · rw [h, ok.sound.rank] at lt; exact Nat.lt_irrefl _ lt

theorem tot_more (m k : Nat) (f : Nat → Nat) : tot m f ≤ tot (m + k) f := by
  induction k with
  | zero => exact Nat.le_refl _
  | succ k ih => rw [← Nat.add_assoc, tot]; omega

/-- **The edges that a gap keeps quiet, without those of a run through it.** -/
theorem Facts.quiet_le (F : Q.Facts) (f : Q.sheet.Facts) {g : Gap} (hg : Q.Fine g) {l : List Arc}
    (p : Q.sheet.grid.Path g.start l g.stop) (few : Q.sheet.grid.gapNeed g = Q.sheet.grid.flats l) : ∃ q : List Nat,
      (∀ a ∈ Q.sheet.grid.arcs, Q.sheet.grid.free g a = false → a.edge ∈ q ∨ a.edge ∈ edgesOf l) ∧
        (q.map Q.sheet.price).sum + ((edgesOf l).map Q.sheet.price).sum ≤ Q.quiet g * 2 ^ (Q.sheet.κ - Q.fine) := by
  have w := F.wide
  let σ (i : Nat) : Nat := if Q.sheet.grid.free g (Q.arc i) then 0 else 1
  let ρ (i : Nat) : Nat := (if i < Q.sheet.m then σ i else 0) ||| (if i < Q.sheet.flats then σ (Q.sheet.m + i) else 0)
  have bit (i : Nat) : σ i = 0 ∨ σ i = 1 := by simp only [σ]; split <;> simp
  have ones (i : Nat) : ρ i ≤ 1 := by
    simp only [ρ]
    rcases bit i with h | h <;> rcases bit (Q.sheet.m + i) with h' | h' <;> rw [h, h'] <;> split <;> split <;> decide
  have fm := f.flats
  have sz : Q.size = Q.sheet.m + Q.sheet.flats := rfl
  have shut := F.shut_ok f hg
  have row : Packs Q.wide Q.size (Q.shut g % 2 ^ (Q.wide * Q.sheet.m) ||| Q.shut g >>> (Q.wide * Q.sheet.m)) ρ := fun j => by
    rw [lane_or, lane_mod, lane_shiftRight, shut j, shut (j + Q.sheet.m)]
    show _ = if j < Q.size then ρ j else 0
    simp only [ρ, σ]
    by_cases a : j < Q.sheet.m
    · rw [if_pos a, if_pos (by omega : j < Q.size), if_pos (by omega : j < Q.size), if_pos a]
      by_cases b : j < Q.sheet.flats
      · rw [if_pos b, if_pos (by omega : j + Q.sheet.m < Q.size), Nat.add_comm j]
      · rw [if_neg b, if_neg (by omega : ¬ j + Q.sheet.m < Q.size)]
    · rw [if_neg a, if_neg (by omega : ¬ j + Q.sheet.m < Q.size)]
      by_cases b : j < Q.size
      · rw [if_pos b, if_neg a, if_neg (by omega)]
      · rw [if_neg b]; rfl
  -- an edge in one of the two lanes of an arc that is not free
  have hit : ∀ a ∈ Q.sheet.grid.arcs, Q.sheet.grid.free g a = false → a.edge < Q.sheet.m ∧ ρ a.edge = 1 := fun a ha no => by
    obtain ⟨la, eq⟩ := lane_ok f ha
    have edge : a.edge < Q.sheet.m := by rw [← eq]; exact (arc_mem f la).2.1
    have one : σ (Q.lane a) = 1 := by simp only [σ, eq, no]; rfl
    refine ⟨edge, ?_⟩
    simp only [ρ]
    by_cases h : Q.sheet.one a.edge = a.tail ∧ Q.sheet.two a.edge = a.head
    · rw [Ruler.lane, if_pos h] at one
      rw [if_pos edge, one]
      split
      · rcases bit (Q.sheet.m + a.edge) with h | h <;> rw [h] <;> decide
      · decide
    · rw [Ruler.lane, if_neg h] at one la
      rw [if_pos (by omega : a.edge < Q.sheet.flats), one, if_pos edge]
      rcases bit a.edge with h | h <;> rw [h] <;> decide
  let q := (List.range Q.sheet.m).filter fun i => decide (ρ i = 1 ∧ i ∉ edgesOf l)
  have own : ∀ i ∈ edgesOf l, i < Q.sheet.m ∧ ρ i = 1 := fun i hi => by
    obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hi
    exact hit a (Ok.path_arcs p a ha) (path_shut f.grid_ok p few a ha)
  refine ⟨q, fun a ha no => ?_, ?_⟩
  · obtain ⟨lt, one⟩ := hit a ha no
    by_cases c : a.edge ∈ edgesOf l
    · exact Or.inr c
    · exact Or.inl (List.mem_filter.2 ⟨List.mem_range.2 lt, by simpa using ⟨one, by simpa using c⟩⟩)
  · -- all of these edges together
    have nodup : (q ++ edgesOf l).Nodup := by
      refine List.nodup_append.2 ⟨List.nodup_range.filter _, path_nodup f.grid_ok p (few ▸ hg.need), fun a ha b hb e => ?_⟩
      have := (of_decide_eq_true (List.mem_filter.1 ha).2).2
      exact this (e ▸ hb)
    have mem : ∀ i ∈ q ++ edgesOf l, i < Q.sheet.m ∧ ρ i = 1 := fun i hi => by
      rcases List.mem_append.1 hi with h | h
      · obtain ⟨a, b⟩ := List.mem_filter.1 h
        exact ⟨List.mem_range.1 a, (of_decide_eq_true b).1⟩
      · exact own i h
    let price (i : Nat) : Nat := if ρ i = 1 then Q.sheet.price i else 0
    have sum := rsum_le_range (f := fun i => (price i : Rat)) nodup (fun i hi => (mem i hi).1) fun _ _ => Rat.natCast_nonneg
    rw [rsum_congr (g := fun i => (Q.sheet.price i : Rat)) fun i hi => by rw [show price i = _ from if_pos (mem i hi).2],
      rsum_natCast, rsum_tot, List.map_append, List.sum_append] at sum
    have sum : (q.map Q.sheet.price).sum + ((edgesOf l).map Q.sheet.price).sum ≤ tot Q.sheet.m price := by exact_mod_cast sum
    refine Nat.le_trans sum ?_
    rw [quiet, F.cost_sum row fun i _ => ones i]
    refine Nat.le_trans ?_ (Nat.mul_le_mul_right _ (tot_more Q.sheet.m Q.sheet.flats _))
    have scale (n : Nat) (h : ∀ i < n, price i * 2 ^ Q.fine ≤ (if ρ i = 1 then LerProof.lane Q.wide Q.cost i else 0) * 2 ^ Q.sheet.κ) :
        tot n price * 2 ^ Q.fine ≤ (tot n fun i => if ρ i = 1 then LerProof.lane Q.wide Q.cost i else 0) * 2 ^ Q.sheet.κ := by
      induction n with
      | zero => simp [tot]
      | succ n ih =>
        have := ih fun i hi => h i (by omega)
        have := h n (by omega)
        rw [tot, tot, Nat.add_mul, Nat.add_mul]; omega
    have all := scale Q.sheet.m fun i hi => by
      simp only [price]
      by_cases c : ρ i = 1
      · rw [if_pos c, if_pos c]
        have := (F.at (i := i) (by omega)).cost
        rwa [arc, show Nat.blt i Q.sheet.m = true by simpa using hi, cond_true] at this
      · rw [if_neg c, if_neg c]; simp
    have fine := F.fine
    rw [show 2 ^ Q.sheet.κ = 2 ^ (Q.sheet.κ - Q.fine) * 2 ^ Q.fine by rw [← Nat.pow_add]; congr 1; omega, ← Nat.mul_assoc] at all
    exact Nat.le_of_mul_le_mul_right all (Nat.two_pow_pos _)

end Ruler
end Grid
end LerProof
