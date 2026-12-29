import LerProof.Rows
import LerProof.Reach
/-!
# The table for all rivals between two places

`Blocks` has the numbers of `Sums` for all starts at once.  Each number is for one place where the sequences stop, and has a *block* of
lanes for each place where they start, with one lane for each number of missing points.  A gap or an arc changes the missing points in
the same way for all starts, so it is one shift of the whole number.  A mask takes away the lanes that would come into the next block.

The checks here say that the numbers follow from each other as `Sums.Ok` needs it, and that the limits of the `Book` are not
smaller.
-/
namespace LerProof
open DecoderProof
namespace Grid
open Tables (cut)

/-- Places by the points that are lost between them and a stop. -/
abbrev Groups := List (Nat × List Nat)

structure Blocks where
  sheet : Sheet
  /-- The prices of the edges are multiples of `2 ^ -shift` here. -/
  shift : Nat
  /-- No number is above `2 ^ deep`, and those for the last arcs are not above `2 ^ thin`. -/
  deep : Nat
  thin : Nat
  lanes : Nat
  ones : Nat
  /-- The first lane of each start, 24 bits each. -/
  firsts : Nat
  /-- `masks s` has the lanes that stay in their block if they move by `s`. -/
  masks : Tree Nat
  /-- One, in each lane of a block. -/
  units : Tree Nat
  /-- The arcs that lead to a place. -/
  sides : Tree (List Arc)
  ups : Tree (List Arc)
  /-- For each stop the places on lower levels, the places on its level, and those that are too far away. -/
  under : Tree Groups
  beside : Tree Groups
  rest : Tree (List Nat)
  /-- The numbers of `Sums`. -/
  low : Tree Nat
  all : Tree Nat
  empty : Tree Nat
  last : Tree Nat
  twice : Tree Nat
  rising : Tree Nat
  /-- For each level the largest numbers of its places, for one arc or more and for two or more. -/
  bars : Tree Nat

namespace Blocks
variable (T : Blocks)

def wide : Nat := T.sheet.book.wide
def level (x : Nat) : Nat :=
  bif Nat.beq x T.sheet.n then T.sheet.top else bif Nat.beq x (Nat.succ T.sheet.n) then 0 else cut 16 T.sheet.spots (Nat.mul 3 x)
def first (x : Nat) : Nat := cut 24 T.firsts x
def size (x : Nat) : Nat := Nat.add (Nat.mul 9 (Nat.sub T.sheet.top (T.level x))) 13
/-- No start has more lanes. -/
def count : Nat := Nat.add (Nat.mul 9 T.sheet.top) 14

/-- `Grid.lost`. -/
def lostN (z h : Nat) : Nat := Nat.add (Nat.mul 6 (bif Nat.beq h T.sheet.n then 0 else bif Nat.beq z T.sheet.n then 1000000 else
  (T.sheet.pos z).need (T.sheet.pos h))) (Nat.mul 9 (Nat.sub (T.level h) (T.level z)))

/-- The price of an edge, rounded up. -/
def rate (i : Nat) : Nat := Nat.succ (Nat.shiftRight (T.sheet.price i) (Nat.sub T.sheet.κ T.shift))

noncomputable def move (s N : Nat) : Nat := Nat.shiftLeft (Nat.land N (T.masks.get s)) (Nat.mul T.wide s)
noncomputable def gather (F : Tree Nat) (less : Nat) (gs : Groups) : Nat :=
  (gs.map fun g => T.move (Nat.sub g.1 less) (g.2.map F.get).sum).sum
noncomputable def push (F : Tree Nat) (l : List Arc) : Nat := (l.map fun a => Nat.mul (T.rate a.edge) (F.get a.tail)).sum
def crowd (gs : Groups) : Nat := (gs.map fun g => g.2.length).sum
def rates (l : List Arc) : Nat := (l.map fun a => T.rate a.edge).sum

/-- Each lane of the first number is at most the one of the second number. -/
def leOk (x y : Nat) : Bool := lanesLe T.wide T.lanes (Nat.mul (Nat.pow 2 (Nat.sub T.wide 1)) T.ones) x y
/-- The lanes of a number are not above `2 ^ b`. -/
def smallOk (b x : Nat) : Bool := Nat.blt x (Nat.pow 2 (Nat.mul T.wide T.lanes)) && T.leOk x (Nat.mul (Nat.pow 2 b) T.ones)

noncomputable def starts : List Nat := Nat.succ T.sheet.n :: List.range T.sheet.n

/-- The block of a start in a number. -/
def block (N x : Nat) : Nat := Nat.mod (Nat.shiftRight N (Nat.mul T.wide (T.first x))) (Nat.pow 2 (Nat.mul T.wide (T.size x)))

/-- The start `x` has its lanes, and the unit has a one there. -/
noncomputable def startOk (x : Nat) : Bool :=
  Nat.ble (Nat.add (T.first x) (T.size x)) T.lanes &&
    Nat.beq (T.block (T.units.get x) x) (Nat.mul (Nat.pow 2 T.sheet.κ) (Nat.mod T.ones (Nat.pow 2 (Nat.mul T.wide (T.size x))))) &&
      Nat.beq (Nat.succ (T.block (T.masks.get 0) x)) (Nat.pow 2 (Nat.mul T.wide (T.size x)))

noncomputable def maskOk (s : Nat) : Bool :=
  Nat.beq (T.masks.get (Nat.succ s)) (Nat.land (T.masks.get s) (Nat.shiftRight (T.masks.get s) T.wide))

noncomputable def shapeOk : Bool :=
  Nat.blt 0 T.wide && Nat.ble T.shift T.sheet.κ &&
    Nat.ble T.thin T.deep && Nat.blt T.deep T.wide && Nat.blt (Nat.add T.shift T.thin) T.wide &&
    Nat.beq (Nat.mul T.ones (Nat.sub (Nat.pow 2 T.wide) 1)) (Nat.sub (Nat.pow 2 (Nat.mul T.wide T.lanes)) 1) &&
      T.leOk (T.units.get (Nat.succ T.sheet.n)) (T.empty.get (Nat.succ T.sheet.n))

/-- Each arc from `x` is in the list of the place to which it leads. -/
noncomputable def outsOk (x : Nat) : Bool := (T.sheet.outs.get x).all fun a =>
  ((bif Nat.blt a.edge T.sheet.flats then T.sides else T.ups).get a.head).any fun b =>
    Nat.beq b.edge a.edge && Nat.beq b.tail a.tail && Nat.beq b.head a.head

/-- The places of a list, as bits. -/
noncomputable def bits (l : List Nat) : Nat := List.rec 0 (fun z _ ih => Nat.lor (Nat.shiftLeft 1 z) ih) l
noncomputable def allBits (gs : Groups) : Nat := List.rec 0 (fun g _ ih => Nat.lor (bits g.2) ih) gs

/-- Each place is in a group with its own number of points, or it is far away. -/
noncomputable def groupsOk (h : Nat) : Bool :=
  let l := T.level h
  (T.under.get h).all (fun g => Nat.blt g.1 T.count &&
      g.2.all fun z => Nat.ble z T.sheet.n && Nat.beq (T.lostN z h) g.1 && Nat.blt (T.level z) l) &&
    (T.beside.get h).all (fun g => Nat.blt g.1 T.count &&
        g.2.all fun z => Nat.ble z T.sheet.n && Nat.beq (T.lostN z h) g.1 && Nat.beq (T.level z) l) &&
      (T.rest.get h).all (fun z => Nat.ble T.count (T.lostN z h)) &&
        Nat.beq (Nat.lor (allBits (T.under.get h)) (Nat.lor (allBits (T.beside.get h)) (bits (T.rest.get h))))
          (Nat.sub (Nat.pow 2 (Nat.succ T.sheet.n)) 1) &&
          Nat.blt (Nat.mul (Nat.add (Nat.add (crowd (T.under.get h)) (crowd (T.beside.get h))) 1) (Nat.pow 2 T.deep)) (Nat.pow 2 T.wide)

noncomputable def bar (l k : Nat) : Nat := T.bars.get (Nat.add (Nat.mul 2 l) (Nat.sub k 1))

/-- The numbers for the stop `h`. -/
noncomputable def stopOk (h : Nat) : Bool :=
  T.leOk (Nat.add (T.gather T.last 1 (T.under.get h)) (T.gather T.rising 0 (T.beside.get h))) (T.low.get h) &&
    T.leOk (Nat.add (T.gather T.last 0 (T.under.get h)) (T.gather T.last 0 (T.beside.get h))) (T.all.get h) &&
      T.leOk (Nat.add (T.gather T.twice 0 (T.under.get h)) (T.gather T.twice 0 (T.beside.get h))) (T.bar (T.level h) 2) &&
        T.leOk (T.all.get h) (T.bar (T.level h) 1) &&
          T.leOk (Nat.add (Nat.add (T.gather T.units 0 (T.under.get h)) (T.gather T.units 0 (T.beside.get h)))
            (T.move (Nat.mul 9 (T.level h)) (T.units.get (Nat.succ T.sheet.n)))) (T.empty.get h)

/-- The numbers for the arcs that lead to `z`. -/
noncomputable def arcsOk (z : Nat) : Bool :=
  let sides := T.sides.get z
  let ups := T.ups.get z
  let more := Nat.add (T.push T.low sides) (T.move 1 (T.push T.all ups))
  T.leOk (Nat.add (T.push T.all ups) (T.move 1 (T.push T.empty ups))) (Nat.shiftLeft (T.rising.get z) T.shift) &&
    T.leOk more (Nat.shiftLeft (T.twice.get z) T.shift) &&
      T.leOk (Nat.add more (Nat.add (T.push T.empty sides) (T.move 2 (T.push T.empty ups)))) (Nat.shiftLeft (T.last.get z) T.shift) &&
        Nat.blt (Nat.mul (Nat.mul 2 (Nat.add (T.rates sides) (T.rates ups))) (Nat.pow 2 T.deep)) (Nat.pow 2 T.wide) &&
          sides.all (fun a => Nat.blt a.tail (Nat.add T.sheet.n 2)) && ups.all fun a => Nat.blt a.tail (Nat.add T.sheet.n 2)

/-- All numbers of a place are small enough. -/
noncomputable def roomOk (z : Nat) : Bool :=
  T.smallOk T.deep (T.low.get z) && T.smallOk T.deep (T.all.get z) && T.smallOk T.deep (T.empty.get z) &&
    T.smallOk T.deep (T.units.get z) &&
    T.smallOk T.thin (T.last.get z) && T.smallOk T.thin (T.twice.get z) && T.smallOk T.thin (T.rising.get z)

noncomputable def placeOk (z : Nat) : Bool := T.groupsOk z && T.stopOk z && T.arcsOk z

/-- The blocks for a level are the rows of the book. -/
noncomputable def barOk (l : Nat) : Bool := [1, 2].all fun k => T.starts.all fun x =>
  Nat.blt l (T.level x) || Nat.beq (T.block (T.bar l k) x)
    (Nat.mod (T.sheet.book.row (Nat.beq x (Nat.succ T.sheet.n)) (Nat.beq l T.sheet.top) k (Nat.sub l (T.level x)))
      (Nat.pow 2 (Nat.mul T.wide (T.size x))))

/-- All checks. -/
structure Facts : Prop where
  grid : T.sheet.gridOk = true
  shape : T.shapeOk = true
  starts : T.starts.all T.startOk = true
  masks : (List.range (T.count - 1)).all T.maskOk = true
  outs : (List.range (T.sheet.n + 2)).all T.outsOk = true
  room : ∀ z < T.sheet.n + 2, T.roomOk z = true
  place : ∀ z < T.sheet.n + 1, T.placeOk z = true
  bars : ∀ l < T.sheet.top + 1, T.barOk l = true

/-! ## Sums of moved numbers -/

/-- A function, some steps later. -/
def _root_.LerProof.Grid.lateN (f : Nat → Nat) (k j : Nat) : Nat := if k ≤ j then f (j - k) else 0

theorem late_cast (f : Nat → Nat) (c : Rat) (k j : Nat) : late (fun j => (f j : Rat) * c) k j = lateN f k j * c := by
  rw [late, lateN]; split
  · rfl
  · exact (Rat.zero_mul c).symm

theorem lateN_sum {α : Type} (l : List α) (f : α → Nat → Nat) (k j : Nat) :
    lateN (fun j => (l.map fun a => f a j).sum) k j = (l.map fun a => lateN (f a) k j).sum := by
  simp only [lateN]; split
  · rfl
  · induction l with
    | nil => rfl
    | cons a l ih => simp [← ih]

/-- The lanes of `N` from `a` on are not below the values of `f`, and no lane is above `b`, as long as `b` fits into a lane. -/
structure Over (w a m N : Nat) (f : Nat → Nat) (b : Nat) : Prop where
  small : b < 2 ^ w → ∀ q, lane w N q ≤ b
  over : b < 2 ^ w → ∀ j < m, f j ≤ lane w N (a + j)

namespace Over
variable {w a m N M b c : Nat} {f g : Nat → Nat}

theorem self (h : ∀ q, lane w N q ≤ b) : Over w a m N (fun j => lane w N (a + j)) b := ⟨fun _ => h, fun _ _ _ => Nat.le_refl _⟩

theorem zero : Over w a m 0 (fun _ => 0) 0 := ⟨fun _ q => by simp [lane], fun _ _ _ => Nat.zero_le _⟩

theorem add (x : Over w a m N f b) (y : Over w a m M g c) : Over w a m (N + M) (fun j => f j + g j) (b + c) := by
  have e (h : b + c < 2 ^ w) (q : Nat) : lane w (N + M) q = lane w N q + lane w M q :=
    lane_add (fun q => Nat.lt_of_le_of_lt (Nat.add_le_add (x.small (by omega) q) (y.small (by omega) q)) h) q
  exact ⟨fun h q => by rw [e h]; exact Nat.add_le_add (x.small (by omega) q) (y.small (by omega) q),
    fun h j hj => by rw [e h]; exact Nat.add_le_add (x.over (by omega) j hj) (y.over (by omega) j hj)⟩

theorem mul (x : Over w a m N f b) (n : Nat) : Over w a m (n * N) (fun j => n * f j) (n * b) := by
  induction n with
  | zero => simpa using zero
  | succ n ih => simpa only [Nat.succ_mul] using ih.add x

theorem sum {α : Type} {l : List α} {N : α → Nat} {f : α → Nat → Nat} {b : α → Nat} (h : ∀ i ∈ l, Over w a m (N i) (f i) (b i)) :
    Over w a m (l.map N).sum (fun j => (l.map fun i => f i j).sum) (l.map b).sum := by
  induction l with
  | nil => exact zero
  | cons i l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h i (by simp)).add (ih fun i hi => h i (by simp [hi]))

end Over

theorem sum_const {α : Type} (l : List α) (c : Nat) : (l.map fun _ => c).sum = l.length * c := by
  induction l with
  | nil => simp
  | cons a l ih => rw [List.map_cons, List.sum_cons, ih, List.length_cons, Nat.succ_mul]; omega

theorem sum_times {α : Type} (l : List α) (f : α → Nat) (c : Nat) : (l.map fun a => f a * c).sum = (l.map f).sum * c := by
  induction l with
  | nil => simp
  | cons a l ih => rw [List.map_cons, List.sum_cons, ih, List.map_cons, List.sum_cons, Nat.add_mul]

theorem le_sum {α : Type} {l : List α} {a : α} (h : a ∈ l) (f : α → Nat) : f a ≤ (l.map f).sum := by
  induction l with
  | nil => simp at h
  | cons b l ih =>
    rw [List.map_cons, List.sum_cons]
    rcases List.mem_cons.1 h with rfl | h
    · exact Nat.le_add_right _ _
    · exact Nat.le_trans (ih h) (Nat.le_add_left _ _)

theorem mem_bits {l : List Nat} {z : Nat} (h : (bits l).testBit z = true) : z ∈ l := by
  induction l with
  | nil => simp [bits] at h
  | cons y l ih =>
    rw [show bits (y :: l) = (1 <<< y ||| bits l) from rfl, Nat.testBit_or, Bool.or_eq_true] at h
    rcases h with h | h
    · rw [Nat.testBit_shiftLeft, Bool.and_eq_true, decide_eq_true_eq] at h
      have : z - y = 0 := by
        rcases Nat.eq_zero_or_pos (z - y) with e | e
        · exact e
        · rw [Nat.testBit_lt_two_pow (Nat.one_lt_two_pow (by omega))] at h; exact absurd h.2 (by decide)
      exact List.mem_cons.2 (Or.inl (by omega))
    · exact List.mem_cons_of_mem _ (ih h)

theorem mem_allBits {gs : Groups} {z : Nat} (h : (allBits gs).testBit z = true) : ∃ g ∈ gs, z ∈ g.2 := by
  induction gs with
  | nil => simp [allBits] at h
  | cons g gs ih =>
    rw [show allBits (g :: gs) = (bits g.2 ||| allBits gs) from rfl, Nat.testBit_or, Bool.or_eq_true] at h
    rcases h with h | h
    · exact ⟨g, by simp, mem_bits h⟩
    · obtain ⟨g', a, b⟩ := ih h; exact ⟨g', by simp [a], b⟩

theorem rsum_flatMap {α β : Type} (l : List α) (g : α → List β) (f : β → Rat) : rsum (l.flatMap g) f = rsum l fun a => rsum (g a) f := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.flatMap_cons, rsum_append, ih, rsum_cons]

/-! ## What the checks say -/

variable {T}

theorem level_eq (x : Nat) : T.level x = T.sheet.grid.level x := by
  rw [level, Grid.level]
  cases a : Nat.beq x T.sheet.n with
  | true =>
    have : x = T.sheet.n := Nat.eq_of_beq_eq_true a
    rw [cond_true, if_neg (by rw [this]; exact Nat.ne_of_lt (Nat.lt_succ_self _)), if_pos (show x = T.sheet.grid.far from this)]; rfl
  | false =>
    have na : x ≠ T.sheet.grid.far := Sheet.beq_false a
    cases b : Nat.beq x (Nat.succ T.sheet.n) with
    | true => rw [cond_false, cond_true, if_pos (show x = T.sheet.grid.near from Nat.eq_of_beq_eq_true b)]
    | false => rw [cond_false, cond_false, if_neg (show x ≠ T.sheet.grid.near from Sheet.beq_false b), if_neg na]; rfl

theorem lost_eq {z h : Nat} (hz : z ≤ T.sheet.n) (hh : h ≤ T.sheet.n) : T.lostN z h = T.sheet.grid.lost z h := by
  have nz : z ≠ T.sheet.grid.near := Nat.ne_of_lt (Nat.lt_succ_of_le hz)
  have nh : h ≠ T.sheet.grid.near := Nat.ne_of_lt (Nat.lt_succ_of_le hh)
  rw [lostN, Grid.lost, level_eq, level_eq, Grid.need]
  show 6 * _ + 9 * _ = _
  congr 2
  cases a : Nat.beq h T.sheet.n with
  | true => rw [cond_true, if_pos (Or.inr (show h = T.sheet.grid.far from Nat.eq_of_beq_eq_true a))]
  | false =>
    have na : h ≠ T.sheet.grid.far := Sheet.beq_false a
    rw [cond_false, if_neg (by simp [nz, na])]
    cases b : Nat.beq z T.sheet.n with
    | true => rw [cond_true, if_pos (Or.inl (show z = T.sheet.grid.far from Nat.eq_of_beq_eq_true b))]
    | false => rw [cond_false, if_neg (by simp only [not_or]; exact ⟨Sheet.beq_false b, nh⟩)]; rfl

/-- A place where a window can start. -/
def Start (T : Blocks) (x : Nat) : Prop := x = Nat.succ T.sheet.n ∨ x < T.sheet.n

theorem mem_starts {x : Nat} : x ∈ T.starts ↔ T.Start x := by rw [starts, List.mem_cons, List.mem_range, Start]

/-- The lanes of a start in a number. -/
def at' (T : Blocks) (x N j : Nat) : Nat := lane T.wide N (T.first x + j)

/-- A number for the start `x` as a price. -/
def val (T : Blocks) (x N j : Nat) : Rat := T.at' x N j * unitOf T.sheet.κ

noncomputable def sums (T : Blocks) (x : Nat) : Sums where
  some f h := T.val x (if f = 0 then T.low.get h else T.all.get h)
  empty h := T.val x (T.empty.get h)
  last h := T.val x (T.last.get h)
  twice h := T.val x (T.twice.get h)
  rising h := T.val x (T.rising.get h)

theorem val_nonneg (x N j : Nat) : 0 ≤ T.val x N j := Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (unitOf_pos _))

/-- The numbers of `push` for the start `x`. -/
noncomputable def pushN (T : Blocks) (x : Nat) (F : Tree Nat) (l : List Arc) (j : Nat) : Nat :=
  (l.map fun a => T.rate a.edge * T.at' x (F.get a.tail) j).sum
noncomputable def gatherN (T : Blocks) (x : Nat) (F : Tree Nat) (less : Nat) (gs : Groups) (j : Nat) : Nat :=
  (gs.map fun g => (g.2.map fun z => lateN (T.at' x (F.get z)) (g.1 - less) j).sum).sum

/-- No lane of a table is above `2 ^ deep`. -/
def Small (T : Blocks) (F : Tree Nat) : Prop := ∀ z < T.sheet.n + 2, ∀ q, lane T.wide (F.get z) q ≤ 2 ^ T.deep
def Thin (T : Blocks) (F : Tree Nat) : Prop := ∀ z < T.sheet.n + 2, ∀ q, lane T.wide (F.get z) q ≤ 2 ^ T.thin

section
variable (F : T.Facts)
include F

theorem Facts.sheet_facts : T.sheet.Facts := Sheet.facts F.grid

theorem Facts.shapes : 0 < T.wide ∧ T.shift ≤ T.sheet.κ ∧ (T.thin ≤ T.deep ∧ T.deep < T.wide ∧ T.shift + T.thin < T.wide) ∧
    T.ones = fill T.wide 1 T.lanes ∧ T.leOk (T.units.get (T.sheet.n + 1)) (T.empty.get (T.sheet.n + 1)) = true := by
  have h := F.shape
  simp only [shapeOk, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, Nat.beq_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨a, b⟩, c⟩, c'⟩, c''⟩, d⟩, e⟩ := h
  exact ⟨a, b, ⟨c, c', c''⟩, eq_fill a (by rw [Nat.one_mul]; exact d), e⟩

theorem Facts.le {x y : Nat} (h : T.leOk x y = true) : ∀ q < T.lanes, lane T.wide x q ≤ lane T.wide y q := by
  obtain ⟨w0, _, _, ones, _⟩ := F.shapes
  rw [leOk, ones, show Nat.mul _ (fill T.wide 1 T.lanes) = _ from fill_times _ _ _] at h
  exact lanesLe_sound w0 h

theorem Facts.small {b x : Nat} (hb : b < T.wide) (h : T.smallOk b x = true) (q : Nat) : lane T.wide x q ≤ 2 ^ b := by
  obtain ⟨w0, _, _, ones, _⟩ := F.shapes
  simp only [smallOk, Bool.and_eq_true, Nat.blt_eq] at h
  by_cases hq : q < T.lanes
  · have := F.le h.2 q hq
    rw [ones, show Nat.mul (Nat.pow 2 b) (fill T.wide 1 T.lanes) = fill T.wide (2 ^ b) T.lanes from fill_times _ _ _,
      lane_fill (Nat.pow_lt_pow_right (by decide) hb), if_pos hq] at this
    exact this
  · rw [lane_eq_zero h.1 (by omega)]; exact Nat.zero_le _

theorem Facts.rooms : (T.Small T.low ∧ T.Small T.all ∧ T.Small T.empty ∧ T.Small T.units) ∧
    (T.Small T.last ∧ T.Small T.twice ∧ T.Small T.rising) ∧ T.Thin T.last ∧ T.Thin T.twice ∧ T.Thin T.rising := by
  obtain ⟨le, d, t⟩ := F.shapes.2.2.1
  have t : T.thin < T.wide := by omega
  have h (z : Nat) (hz : z < T.sheet.n + 2) := F.room z hz
  simp only [roomOk, Bool.and_eq_true] at h
  have up {A : Tree Nat} (h : T.Thin A) : T.Small A := fun z hz q => Nat.le_trans (h z hz q) (Nat.pow_le_pow_right (by decide) le)
  have last : T.Thin T.last := fun z hz => F.small t (h z hz).1.1.2
  have twice : T.Thin T.twice := fun z hz => F.small t (h z hz).1.2
  have rising : T.Thin T.rising := fun z hz => F.small t (h z hz).2
  exact ⟨⟨fun z hz => F.small d (h z hz).1.1.1.1.1.1, fun z hz => F.small d (h z hz).1.1.1.1.1.2, fun z hz => F.small d (h z hz).1.1.1.1.2,
    fun z hz => F.small d (h z hz).1.1.1.2⟩, ⟨up last, up twice, up rising⟩, last, twice, rising⟩

variable {x : Nat} (hx : T.Start x)
include hx

theorem Facts.start_facts : T.first x + T.size x ≤ T.lanes ∧ (∀ j < T.size x, T.at' x (T.units.get x) j = 2 ^ T.sheet.κ) ∧
    ∀ j < T.size x, T.at' x (T.masks.get 0) j = 2 ^ T.wide - 1 := by
  obtain ⟨w0, _, _, ones, _⟩ := F.shapes
  have h := List.all_eq_true.1 F.starts x (mem_starts.2 hx)
  simp only [startOk, Bool.and_eq_true, Nat.ble_eq, Nat.beq_eq] at h
  obtain ⟨⟨a, b⟩, c⟩ := h
  have part (N j : Nat) (hj : j < T.size x) : lane T.wide (T.block N x) j = T.at' x N j := by
    show lane T.wide (N >>> (T.wide * T.first x) % 2 ^ (T.wide * T.size x)) j = _
    rw [lane_mod, if_pos hj, lane_shiftRight, Nat.add_comm]; rfl
  refine ⟨a, fun j hj => ?_, fun j hj => ?_⟩
  · have le : T.size x ≤ T.lanes := Nat.le_trans (Nat.le_add_left _ _) a
    have κ : 2 ^ T.sheet.κ < 2 ^ T.wide := by
      -- the unit is a lane of a small number
      have w := F.rooms.1.2.2.2 x (by rcases hx with rfl | hx; exact Nat.lt_succ_self _; omega)
      rcases Nat.lt_or_ge (2 ^ T.sheet.κ) (2 ^ T.wide) with lt | ge
      · exact lt
      · exfalso
        have e : T.block (T.units.get x) x < 2 ^ (T.wide * T.size x) := Nat.mod_lt _ (Nat.two_pow_pos _)
        rw [b] at e
        have one : fill T.wide 1 T.lanes % 2 ^ (T.wide * T.size x) = fill T.wide 1 (T.size x) :=
          fill_mod w0 (Nat.one_lt_two_pow (by omega)) le
        have e : 2 ^ T.sheet.κ * (T.ones % 2 ^ (T.wide * T.size x)) < 2 ^ (T.wide * T.size x) := e
        rw [ones, one] at e
        have p : 1 ≤ T.size x := Nat.le_trans (by decide) (Nat.le_add_left 13 _)
        obtain ⟨s, hs⟩ : ∃ s, T.size x = s + 1 := ⟨T.size x - 1, by omega⟩
        rw [hs] at e
        have top : 2 ^ (T.wide * s) ≤ fill T.wide 1 (s + 1) := by
          refine Nat.le_trans ?_ (le_of_lane_le w0 (y := fill T.wide 1 (s + 1)) (x := 1 <<< (T.wide * s)) fun j => ?_)
          · rw [Nat.shiftLeft_eq, Nat.one_mul]; exact Nat.le_refl _
          · have one : 1 < 2 ^ T.wide := Nat.one_lt_two_pow (by omega)
            rw [lane_single one, lane_fill one]; split
            · rw [if_pos (by omega)]; exact Nat.le_refl _
            · exact Nat.zero_le _
        have := Nat.mul_le_mul ge top
        rw [← Nat.pow_add, show T.wide + T.wide * s = T.wide * (s + 1) by rw [Nat.mul_succ, Nat.add_comm]] at this
        omega
    rw [← part _ _ hj, b, ones]
    show lane T.wide (2 ^ T.sheet.κ * (fill T.wide 1 T.lanes % 2 ^ (T.wide * T.size x))) j = _
    rw [fill_mod w0 (Nat.one_lt_two_pow (by omega)) le, fill_times, lane_fill κ, if_pos hj]
  · have e : T.block (T.masks.get 0) x = fill T.wide (2 ^ T.wide - 1) (T.size x) := by
      refine eq_fill w0 ?_
      rw [Nat.mul_comm]; congr 1
      have : T.block (T.masks.get 0) x + 1 = 2 ^ (T.wide * T.size x) := c
      omega
    rw [← part _ _ hj, e, lane_fill (Nat.sub_lt (Nat.two_pow_pos _) (by decide)), if_pos hj]

theorem Facts.mask {s : Nat} (hs : s < T.count) : ∀ j, j + s < T.size x → T.at' x (T.masks.get s) j = 2 ^ T.wide - 1 := by
  induction s with
  | zero => exact fun j hj => (F.start_facts hx).2.2 j hj
  | succ s ih =>
    intro j hj
    have h := List.all_eq_true.1 F.masks s (List.mem_range.2 (by omega))
    rw [maskOk] at h
    have e : T.masks.get (s + 1) = T.masks.get s &&& T.masks.get s >>> (T.wide * 1) := by rw [Nat.mul_one]; exact Nat.eq_of_beq_eq_true h
    have a := ih (by omega) j (by omega)
    have b := ih (by omega) (j + 1) (by omega)
    rw [at'] at a b ⊢
    rw [e, lane_and, lane_shiftRight, a, Nat.add_assoc, b, Nat.and_self]

theorem Facts.over_move {s N b : Nat} {f : Nat → Nat} (hs : s < T.count) (o : Over T.wide (T.first x) (T.size x) N f b) :
    Over T.wide (T.first x) (T.size x) (T.move s N) (lateN f s) b := by
  have e (q : Nat) : lane T.wide (T.move s N) q = if q < s then 0 else lane T.wide N (q - s) &&& lane T.wide (T.masks.get s) (q - s) := by
    show lane T.wide ((N &&& T.masks.get s) <<< (T.wide * s)) q = _
    rw [lane_shiftLeft, lane_and]
  refine ⟨fun h q => ?_, fun h j hj => ?_⟩
  · rw [e]; split
    · exact Nat.zero_le _
    · exact Nat.le_trans Nat.and_le_left (o.small h _)
  · rw [lateN]; split
    · rename_i le
      have m := F.mask hx hs (j - s) (by omega)
      rw [at'] at m
      rw [e, if_neg (by omega), show T.first x + j - s = T.first x + (j - s) by omega, m, Nat.and_two_pow_sub_one_eq_mod,
        Nat.mod_eq_of_lt (lane_lt _ _ _)]
      exact o.over h _ (by omega)
    · exact Nat.zero_le _

theorem Facts.over_gather {A : Tree Nat} (small : T.Small A) {gs : Groups} {less : Nat}
    (hg : ∀ g ∈ gs, g.1 < T.count ∧ ∀ z ∈ g.2, z ≤ T.sheet.n) :
    Over T.wide (T.first x) (T.size x) (T.gather A less gs) (T.gatherN x A less gs) (crowd gs * 2 ^ T.deep) := by
  rw [crowd, ← sum_times]
  refine Over.sum (f := fun (g : Nat × List Nat) j => (g.2.map fun z => lateN (T.at' x (A.get z)) (g.1 - less) j).sum) fun g h => ?_
  have hs : g.1 - less < T.count := Nat.lt_of_le_of_lt (Nat.sub_le _ _) (hg g h).1
  have := F.over_move hx hs (Over.sum (l := g.2) (N := A.get) (f := fun z => T.at' x (A.get z)) (b := fun _ => 2 ^ T.deep) fun z hz =>
    Over.self (small z (Nat.lt_succ_of_le (Nat.le_succ_of_le ((hg g h).2 z hz)))))
  rw [sum_const] at this
  rwa [show lateN (fun j => (g.2.map fun z => T.at' x (A.get z) j).sum) (g.1 - less) =
    fun j => (g.2.map fun z => lateN (T.at' x (A.get z)) (g.1 - less) j).sum from funext fun j => lateN_sum _ _ _ _] at this

omit F hx in
theorem over_push {A : Tree Nat} (small : T.Small A) {l : List Arc} (hl : ∀ a ∈ l, a.tail < T.sheet.n + 2) :
    Over T.wide (T.first x) (T.size x) (T.push A l) (T.pushN x A l) (T.rates l * 2 ^ T.deep) := by
  rw [rates, ← sum_times]
  exact Over.sum (f := fun (a : Arc) j => T.rate a.edge * T.at' x (A.get a.tail) j) fun a h => (Over.self (small _ (hl a h))).mul _

/-- What a comparison says for the lanes of a start. -/
theorem Facts.over_le {N M b : Nat} {f : Nat → Nat} (o : Over T.wide (T.first x) (T.size x) N f b) (hb : b < 2 ^ T.wide)
    (h : T.leOk N M = true) {j : Nat} (hj : j < T.size x) : f j ≤ T.at' x M j :=
  Nat.le_trans (o.over hb j hj) (F.le h _ (by have := (F.start_facts hx).1; omega))

end

/-! ## The numbers follow from each other -/

theorem size_eq (x : Nat) : T.size x = 9 * (T.sheet.top - T.sheet.grid.level x) + 13 := by rw [size, level_eq]; rfl

theorem size_lt (x : Nat) : T.size x < T.count := by
  show 9 * (T.sheet.top - T.level x) + 13 < 9 * T.sheet.top + 14
  omega

theorem rate_le (i : Nat) (h : T.shift ≤ T.sheet.κ) : T.sheet.π i ≤ T.rate i * unitOf T.shift := by
  have p : T.sheet.price i ≤ T.rate i * 2 ^ (T.sheet.κ - T.shift) := by
    show _ ≤ (T.sheet.price i >>> (T.sheet.κ - T.shift) + 1) * _
    have := Nat.div_add_mod (T.sheet.price i) (2 ^ (T.sheet.κ - T.shift))
    have := Nat.mod_lt (T.sheet.price i) (Nat.two_pow_pos (T.sheet.κ - T.shift))
    rw [Nat.shiftRight_eq_div_pow, Nat.succ_mul, Nat.mul_comm]; omega
  have e : ((2 ^ (T.sheet.κ - T.shift) : Nat) : Rat) * unitOf T.sheet.κ = unitOf T.shift := by
    have a := unitOf_mul T.sheet.κ
    have b := unitOf_mul T.shift
    rw [show T.sheet.κ = T.shift + (T.sheet.κ - T.shift) by omega, Nat.pow_add, Rat.natCast_mul] at a
    rw [show T.shift + (T.sheet.κ - T.shift) = T.sheet.κ by omega] at a
    grind
  have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 p) (Rat.le_of_lt (unitOf_pos T.sheet.κ))
  rwa [Rat.natCast_mul, Rat.mul_assoc, e] at this

section
variable (F : T.Facts)
include F

/-- What the check of the groups says. -/
theorem Facts.groups {h : Nat} (hh : h ≤ T.sheet.n) :
    (∀ g ∈ T.under.get h, g.1 < T.count ∧ ∀ z ∈ g.2, z ≤ T.sheet.n) ∧ (∀ g ∈ T.beside.get h, g.1 < T.count ∧ ∀ z ∈ g.2, z ≤ T.sheet.n) ∧
    (∀ z ∈ T.sheet.grid.under h, (∃ g ∈ T.under.get h, z ∈ g.2 ∧ T.sheet.grid.lost z h = g.1) ∨ T.count ≤ T.sheet.grid.lost z h) ∧
    (∀ z ∈ T.sheet.grid.beside h, (∃ g ∈ T.beside.get h, z ∈ g.2 ∧ T.sheet.grid.lost z h = g.1) ∨ T.count ≤ T.sheet.grid.lost z h) ∧
    (crowd (T.under.get h) + crowd (T.beside.get h) + 1) * 2 ^ T.deep < 2 ^ T.wide := by
  have c := F.place h (Nat.lt_succ_of_le hh)
  simp only [placeOk, Bool.and_eq_true] at c
  replace c := c.1.1
  simp only [groupsOk, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq, Nat.ble_eq, Nat.beq_eq] at c
  obtain ⟨⟨⟨⟨a, b⟩, r⟩, all⟩, room⟩ := c
  have found (z : Nat) (hz : z ≤ T.sheet.n) :
      (∃ g ∈ T.under.get h, z ∈ g.2) ∨ (∃ g ∈ T.beside.get h, z ∈ g.2) ∨ z ∈ T.rest.get h := by
    have t : (2 ^ (T.sheet.n + 1) - 1).testBit z = true := by rw [Nat.testBit_two_pow_sub_one]; simpa using Nat.lt_succ_of_le hz
    rw [show 2 ^ (T.sheet.n + 1) - 1 = allBits (T.under.get h) ||| (allBits (T.beside.get h) ||| bits (T.rest.get h)) from all.symm,
      Nat.testBit_or, Nat.testBit_or, Bool.or_eq_true, Bool.or_eq_true] at t
    exact t.imp mem_allBits (Or.imp mem_allBits mem_bits)
  refine ⟨fun g hg => ⟨(a g hg).1, fun z hz => ((a g hg).2 z hz).1.1⟩, fun g hg => ⟨(b g hg).1, fun z hz => ((b g hg).2 z hz).1.1⟩,
    fun z hz => ?_, fun z hz => ?_, room⟩
  · have hz := List.mem_filter.1 hz
    simp only [List.mem_range, decide_eq_true_eq] at hz
    have hn : z ≤ T.sheet.n := Nat.le_of_lt_succ hz.1
    rcases found z hn with ⟨g, hg, m⟩ | ⟨g, hg, m⟩ | m
    · exact Or.inl ⟨g, hg, m, by rw [← lost_eq hn hh]; exact ((a g hg).2 z m).1.2⟩
    · have := ((b g hg).2 z m).2
      rw [level_eq, level_eq] at this; omega
    · exact Or.inr (by rw [← lost_eq hn hh]; exact r z m)
  · have hz := List.mem_filter.1 hz
    simp only [List.mem_range, decide_eq_true_eq] at hz
    have hn : z ≤ T.sheet.n := Nat.le_of_lt_succ hz.1
    rcases found z hn with ⟨g, hg, m⟩ | ⟨g, hg, m⟩ | m
    · have := ((a g hg).2 z m).2
      rw [level_eq, level_eq] at this; omega
    · exact Or.inl ⟨g, hg, m, by rw [← lost_eq hn hh]; exact ((b g hg).2 z m).1.2⟩
    · exact Or.inr (by rw [← lost_eq hn hh]; exact r z m)

omit F in
/-- A sum over places is a sum over groups. -/
theorem gather_le {x h : Nat} (hx : T.size x < T.count) {A : Tree Nat} {gs : Groups} {l : List Nat} (nodup : l.Nodup)
    (cover : ∀ z ∈ l, (∃ g ∈ gs, z ∈ g.2 ∧ T.sheet.grid.lost z h = g.1) ∨ T.count ≤ T.sheet.grid.lost z h)
    {less : Nat} (hl : less ≤ 1) {j : Nat} (hj : j < T.size x) :
    rsum l (fun z => late (T.val x (A.get z)) (T.sheet.grid.lost z h - less) j) ≤ T.gatherN x A less gs j * unitOf T.sheet.κ := by
  have u0 := Rat.le_of_lt (unitOf_pos T.sheet.κ)
  -- each place with its own number of points is in one of the groups
  let f (p : Nat × Nat) : Rat := late (T.val x (A.get p.2)) (p.1 - less) j
  have f0 : ∀ p, 0 ≤ f p := fun p => late_nonneg (val_nonneg _ _) _ _
  have one := rsum_image (fun z => (T.sheet.grid.lost z h, z)) (l := l) (m := gs.flatMap fun g => g.2.map fun z => (g.1, z)) f0
    (by rw [List.nodup_iff_pairwise_ne, List.pairwise_map]
        exact (List.nodup_iff_pairwise_ne.1 nodup).imp fun ne e => ne (Prod.mk.inj e).2) fun z hz => by
      rcases cover z hz with ⟨g, hg, m, e⟩ | far
      · exact Or.inr (List.mem_flatMap.2 ⟨g, hg, List.mem_map.2 ⟨z, m, by show (g.1, z) = (T.sheet.grid.lost z h, z); rw [e]⟩⟩)
      · exact Or.inl (by simp only [f]; rw [late, if_neg (by omega)])
  refine Rat.le_trans one ?_
  rw [rsum_flatMap, gatherN]
  refine rsum_le_sum fun g _ => ?_
  rw [rsum_map]
  refine rsum_le_sum fun z _ => ?_
  show late (fun j => (T.at' x (A.get z) j : Rat) * unitOf T.sheet.κ) (g.1 - less) j ≤ _
  rw [late_cast]; exact Rat.le_refl

omit F in
theorem nodups (h : Nat) : (T.sheet.grid.under h).Nodup ∧ (T.sheet.grid.beside h).Nodup :=
  ⟨List.nodup_range.sublist List.filter_sublist, List.nodup_range.sublist List.filter_sublist⟩

/-- A sum over the arcs that lead to a place is a sum over a list of the table. -/
theorem Facts.push_le {x : Nat} {A : Tree Nat} {l m : List Arc} (nodup : l.Nodup) (sub : ∀ a ∈ l, a ∈ m) (k j : Nat) :
    rsum l (fun g => T.sheet.π g.edge * late (T.val x (A.get g.tail)) k j) ≤
      lateN (T.pushN x A m) k j * (unitOf T.shift * unitOf T.sheet.κ) := by
  have u0 := Rat.le_of_lt (unitOf_pos T.sheet.κ)
  have p0 : ∀ i, 0 ≤ T.sheet.π i := fun i => (F.sheet_facts.prob i).1
  have f0 : ∀ g : Arc, 0 ≤ T.sheet.π g.edge * late (T.val x (A.get g.tail)) k j :=
    fun g => Rat.mul_nonneg (p0 _) (late_nonneg (val_nonneg _ _) _ _)
  refine Rat.le_trans (rsum_image id (m := m) f0 (by rwa [List.map_id]) fun a h => Or.inr (sub a h)) ?_
  rw [show lateN (T.pushN x A m) k j = (m.map fun a => lateN (fun j => T.rate a.edge * T.at' x (A.get a.tail) j) k j).sum from
    lateN_sum _ _ _ _]
  refine rsum_le_sum fun g _ => ?_
  show _ * late (fun j => (T.at' x (A.get g.tail) j : Rat) * unitOf T.sheet.κ) k j ≤ _
  rw [late_cast, show lateN (fun j => T.rate g.edge * T.at' x (A.get g.tail) j) k j = T.rate g.edge * lateN (T.at' x (A.get g.tail)) k j by
    simp only [lateN]; split <;> simp, Rat.natCast_mul]
  have := Rat.mul_le_mul_of_nonneg_right (rate_le g.edge F.shapes.2.1)
    (Rat.mul_nonneg (Rat.natCast_nonneg (a := lateN (T.at' x (A.get g.tail)) k j)) u0)
  grind

/-- The arcs that lead to a place are in the lists of the table. -/
theorem Facts.lists (z : Nat) : (∀ a ∈ T.sheet.grid.sidesTo z, a ∈ T.sides.get z) ∧ ∀ a ∈ T.sheet.grid.upsTo z, a ∈ T.ups.get z := by
  have f := F.sheet_facts
  have h {a : Arc} (ha : a ∈ T.sheet.grid.arcs) : a ∈ (bif T.sheet.grid.rises a then T.ups else T.sides).get a.head := by
    obtain ⟨x, hx, m⟩ := List.mem_flatMap.1 ha
    have arc := f.arc hx m
    have c := List.all_eq_true.1 (List.all_eq_true.1 F.outs x (List.mem_range.2 (Sheet.mem_places hx))) a m
    obtain ⟨b, hb, e⟩ := List.any_eq_true.1 c
    simp only [Bool.and_eq_true, Nat.beq_eq] at e
    have : b = a := by cases a; cases b; simp only [Arc.mk.injEq] at *; exact ⟨e.1.1, e.1.2, e.2⟩
    rw [this] at hb
    rw [(f.known arc.edge arc.known).2]
    by_cases lt : a.edge < T.sheet.flats
    · rw [show Nat.blt a.edge T.sheet.flats = true by simpa using lt] at hb
      rwa [decide_eq_false (by omega)]
    · rw [show Nat.blt a.edge T.sheet.flats = false by rw [Bool.eq_false_iff]; simpa using lt] at hb
      rwa [decide_eq_true (by omega)]
  refine ⟨fun a ha => ?_, fun a ha => ?_⟩
  · obtain ⟨m, e⟩ := List.mem_filter.1 ha
    simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true'] at e
    have := h m
    rwa [e.2, e.1] at this
  · obtain ⟨m, e⟩ := List.mem_filter.1 ha
    simp only [Bool.and_eq_true, decide_eq_true_eq] at e
    have := h m
    rwa [e.2, e.1] at this

/-- The arcs in the lists start at places. -/
theorem Facts.tails {z : Nat} (hz : z ≤ T.sheet.n) :
    (∀ a ∈ T.sides.get z, a.tail < T.sheet.n + 2) ∧ ∀ a ∈ T.ups.get z, a.tail < T.sheet.n + 2 := by
  have c := F.place z (Nat.lt_succ_of_le hz)
  simp only [placeOk, Bool.and_eq_true] at c
  replace c := c.2
  simp only [arcsOk, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq] at c
  exact ⟨c.1.2, c.2⟩

theorem Facts.arcs_nodup (z : Nat) : (T.sheet.grid.sidesTo z).Nodup ∧ (T.sheet.grid.upsTo z).Nodup := by
  have : T.sheet.grid.arcs.Nodup := by
    have := F.sheet_facts.apart
    rw [List.nodup_iff_pairwise_ne, List.pairwise_map] at this
    exact List.nodup_iff_pairwise_ne.2 (this.imp fun ne e => ne (by rw [e]))
  exact ⟨this.sublist List.filter_sublist, this.sublist List.filter_sublist⟩

end

theorem late_zero (f : Nat → Rat) (j : Nat) : late f 0 j = f j := by rw [late, if_pos (Nat.zero_le _), Nat.sub_zero]
theorem lateN_zero (f : Nat → Nat) (j : Nat) : lateN f 0 j = f j := by rw [lateN, if_pos (Nat.zero_le _), Nat.sub_zero]

theorem one_le {κ N : Nat} (h : 2 ^ κ ≤ N) : 1 ≤ (N : Rat) * unitOf κ := by
  rw [← unitOf_mul κ]
  exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 h) (Rat.le_of_lt (unitOf_pos κ))

section
variable (F : T.Facts) {x : Nat} (hx : T.Start x)
include F hx

/-- The numbers for the last arcs are in units of `2 ^ -shift` more. -/
theorem Facts.arcs_le {N M b : Nat} {f : Nat → Nat} (o : Over T.wide (T.first x) (T.size x) N f b) (hb : b < 2 ^ T.wide)
    (small : ∀ q, lane T.wide M q ≤ 2 ^ T.thin) (h : T.leOk N (Nat.shiftLeft M T.shift) = true) {j : Nat} (hj : j < T.size x) :
    f j * (unitOf T.shift * unitOf T.sheet.κ) ≤ T.val x M j := by
  have le := F.over_le hx o hb h hj
  have room : 2 ^ T.shift * 2 ^ T.thin < 2 ^ T.wide := by rw [← Nat.pow_add]; exact Nat.pow_lt_pow_right (by decide) F.shapes.2.2.1.2.2
  rw [at', show Nat.shiftLeft M T.shift = 2 ^ T.shift * M from (Nat.shiftLeft_eq _ _).trans (Nat.mul_comm _ _),
    lane_mul fun j => Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ (small j)) room] at le
  have u0 := Rat.le_of_lt (unitOf_pos T.sheet.κ)
  have s0 := Rat.le_of_lt (unitOf_pos T.shift)
  have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 le) (Rat.mul_nonneg s0 u0)
  rw [Rat.natCast_mul] at this
  have e : ((2 ^ T.shift : Nat) : Rat) * lane T.wide M (T.first x + j) * (unitOf T.shift * unitOf T.sheet.κ) =
      (2 ^ T.shift : Nat) * unitOf T.shift * (lane T.wide M (T.first x + j) * unitOf T.sheet.κ) := by
    generalize ((2 ^ T.shift : Nat) : Rat) = a; grind
  rwa [e, unitOf_mul, Rat.one_mul] at this

theorem Facts.arcs_ok {z : Nat} (hz : z ≤ T.sheet.n) {j : Nat} (hj : j < T.size x) :
    rsum (T.sheet.grid.upsTo z) (fun g => T.sheet.π g.edge * (T.val x (T.all.get g.tail) j + late (T.val x (T.empty.get g.tail)) 1 j)) ≤
      T.val x (T.rising.get z) j ∧
    rsum (T.sheet.grid.sidesTo z) (fun g => T.sheet.π g.edge * (T.val x (T.low.get g.tail) j + T.val x (T.empty.get g.tail) j)) +
      rsum (T.sheet.grid.upsTo z) (fun g => T.sheet.π g.edge *
        (late (T.val x (T.all.get g.tail)) 1 j + late (T.val x (T.empty.get g.tail)) 2 j)) ≤ T.val x (T.last.get z) j ∧
    rsum (T.sheet.grid.sidesTo z) (fun g => T.sheet.π g.edge * T.val x (T.low.get g.tail) j) +
      rsum (T.sheet.grid.upsTo z) (fun g => T.sheet.π g.edge * late (T.val x (T.all.get g.tail)) 1 j) ≤ T.val x (T.twice.get z) j := by
  have c := F.place z (Nat.lt_succ_of_le hz)
  simp only [placeOk, Bool.and_eq_true] at c
  replace c := c.2
  simp only [arcsOk, Bool.and_eq_true, Nat.blt_eq] at c
  obtain ⟨⟨⟨⟨⟨rise, more⟩, once⟩, room⟩, _⟩, _⟩ := c
  obtain ⟨⟨sLow, sAll, sEmpty, _⟩, _, sLast, sTwice, sRising⟩ := F.rooms
  have hz2 : z < T.sheet.n + 2 := by omega
  have room : 2 * (T.rates (T.sides.get z) + T.rates (T.ups.get z)) * 2 ^ T.deep < 2 ^ T.wide := room
  rw [Nat.mul_assoc, Nat.add_mul] at room
  obtain ⟨subSides, subUps⟩ := F.lists z
  obtain ⟨nodupSides, nodupUps⟩ := F.arcs_nodup z
  obtain ⟨inSides, inUps⟩ := F.tails hz
  have c1 : 1 < T.count := by show 1 < 9 * T.sheet.top + 14; omega
  have c2 : 2 < T.count := by show 2 < 9 * T.sheet.top + 14; omega
  have low := over_push (x := x) sLow inSides
  have all := over_push (x := x) sAll inUps
  have up := over_push (x := x) sEmpty inUps
  have side := over_push (x := x) sEmpty inSides
  have m := low.add (F.over_move hx c1 all)
  have a := F.arcs_le hx (all.add (F.over_move hx c1 up)) (by omega) (sRising z hz2) rise hj
  have b := F.arcs_le hx (m.add (side.add (F.over_move hx c2 up))) (by omega) (sLast z hz2) once hj
  have c := F.arcs_le hx m (by omega) (sTwice z hz2) more hj
  have pLow := F.push_le (x := x) (A := T.low) nodupSides subSides 0 j
  have pSide := F.push_le (x := x) (A := T.empty) nodupSides subSides 0 j
  have pAll := F.push_le (x := x) (A := T.all) nodupUps subUps 0 j
  have pAll1 := F.push_le (x := x) (A := T.all) nodupUps subUps 1 j
  have pUp1 := F.push_le (x := x) (A := T.empty) nodupUps subUps 1 j
  have pUp2 := F.push_le (x := x) (A := T.empty) nodupUps subUps 2 j
  simp only [late_zero, lateN_zero] at pLow pSide pAll
  simp only [Rat.natCast_add, Rat.add_mul] at a b c
  simp only [Rat.mul_add, rsum_add]
  exact ⟨by grind, by grind, by grind⟩

theorem Facts.stops_ok {h : Nat} (hh : h ≤ T.sheet.n) {j : Nat} (hj : j < T.size x) :
    rsum (T.sheet.grid.under h) (fun z => late (T.val x (T.last.get z)) (T.sheet.grid.lost z h - 1) j) +
      rsum (T.sheet.grid.beside h) (fun z => late (T.val x (T.rising.get z)) (T.sheet.grid.lost z h) j) ≤ T.val x (T.low.get h) j ∧
    rsum (T.sheet.grid.under h ++ T.sheet.grid.beside h) (fun z => late (T.val x (T.last.get z)) (T.sheet.grid.lost z h) j) ≤
      T.val x (T.all.get h) j ∧
    rsum (T.sheet.grid.under h ++ T.sheet.grid.beside h) (fun z => late (T.val x (T.twice.get z)) (T.sheet.grid.lost z h) j) ≤
      T.val x (T.bar (T.sheet.grid.level h) 2) j ∧
    T.val x (T.all.get h) j ≤ T.val x (T.bar (T.sheet.grid.level h) 1) j ∧
    (T.sheet.grid.level x ≤ T.sheet.grid.level h → T.sheet.grid.lost x h ≤ j → 1 ≤ T.val x (T.empty.get h) j) := by
  have c := F.place h (Nat.lt_succ_of_le hh)
  simp only [placeOk, Bool.and_eq_true] at c
  replace c := c.1.2
  simp only [stopOk, Bool.and_eq_true, level_eq] at c
  obtain ⟨⟨⟨⟨low, all⟩, two⟩, one⟩, empty⟩ := c
  obtain ⟨⟨sLow, sAll, sEmpty, sUnits⟩, ⟨sLast, sTwice, sRising⟩, _⟩ := F.rooms
  obtain ⟨inUnder, inBeside, under, beside, room⟩ := F.groups hh
  rw [Nat.add_mul, Nat.add_mul, Nat.one_mul] at room
  have lt := size_lt (T := T) x
  have pos := Nat.two_pow_pos T.deep
  have u0 := Rat.le_of_lt (unitOf_pos T.sheet.κ)
  obtain ⟨nodupUnder, nodupBeside⟩ := nodups (T := T) h
  have sum {A B : Tree Nat} (sA : T.Small A) (sB : T.Small B) (less : Nat) (hl : less ≤ 1) {M : Nat}
      (le : T.leOk (T.gather A less (T.under.get h) + T.gather B 0 (T.beside.get h)) M = true) :
      rsum (T.sheet.grid.under h) (fun z => late (T.val x (A.get z)) (T.sheet.grid.lost z h - less) j) +
        rsum (T.sheet.grid.beside h) (fun z => late (T.val x (B.get z)) (T.sheet.grid.lost z h) j) ≤ T.val x M j := by
    have a := gather_le (A := A) lt nodupUnder under hl hj
    have b := gather_le (A := B) lt nodupBeside beside (Nat.zero_le _) hj
    have o := F.over_le hx ((F.over_gather hx sA (less := less) inUnder).add (F.over_gather hx sB (less := 0) inBeside)) (by omega) le hj
    have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 o) u0
    rw [Rat.natCast_add, Rat.add_mul] at this
    rw [val]
    exact Rat.le_trans (add_le_add a b) this
  have both {A : Tree Nat} (sA : T.Small A) {M : Nat}
      (le : T.leOk (T.gather A 0 (T.under.get h) + T.gather A 0 (T.beside.get h)) M = true) :
      rsum (T.sheet.grid.under h ++ T.sheet.grid.beside h) (fun z => late (T.val x (A.get z)) (T.sheet.grid.lost z h) j) ≤ T.val x M j := by
    rw [rsum_append]; exact sum sA sA 0 (Nat.zero_le _) le
  refine ⟨sum sLast sRising 1 (Nat.le_refl _) low, both sLast all, both sTwice two, ?_, fun le lost => ?_⟩
  · exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2
      (F.over_le hx (Over.self (sAll h (by omega))) (Nat.pow_lt_pow_right (by decide) F.shapes.2.2.1.2.1) one hj)) u0
  · have grid := F.sheet_facts.grid_ok
    have top := F.sheet_facts.top.1
    have lh := grid.level_le_top (Nat.le_succ_of_le hh)
    have sNear : ∀ q, lane T.wide (T.units.get (Nat.succ T.sheet.n)) q ≤ 2 ^ T.deep := sUnits _ (Nat.lt_succ_self _)
    have o := F.over_le hx (((F.over_gather hx sUnits (less := 0) inUnder).add (F.over_gather hx sUnits (less := 0) inBeside)).add
      (F.over_move hx (s := 9 * T.sheet.grid.level h)
        (by show _ < 9 * T.sheet.top + 14; have : T.sheet.grid.top = T.sheet.top := rfl; omega)
        (Over.self sNear))) (by omega) empty hj
    refine one_le (Nat.le_trans ?_ o)
    have unit := (F.start_facts hx).2.1
    rcases hx with e | hx
    · -- from the near side
      have near : T.sheet.grid.lost x h = 9 * T.sheet.grid.level h := by
        rw [show x = T.sheet.grid.near from e, Grid.lost, need_near, level_near]; omega
      rw [near] at lost
      refine Nat.le_trans ?_ (Nat.le_add_left _ _)
      rw [lateN, if_pos lost]
      have := unit (j - 9 * T.sheet.grid.level h) (by omega)
      rw [e] at this ⊢; exact Nat.le_of_eq this.symm
    · -- from another place, which is in one of the groups
      refine Nat.le_trans ?_ (Nat.le_add_right _ _)
      have term {gs : Groups} (found : (∃ g ∈ gs, x ∈ g.2 ∧ T.sheet.grid.lost x h = g.1) ∨ T.count ≤ T.sheet.grid.lost x h) :
          2 ^ T.sheet.κ ≤ T.gatherN x T.units 0 gs j := by
        rcases found with ⟨g, hg, m, e⟩ | far
        · refine Nat.le_trans ?_ (le_sum hg fun g => (g.2.map fun z => lateN (T.at' x (T.units.get z)) (g.1 - 0) j).sum)
          refine Nat.le_trans ?_ (le_sum m fun z => lateN (T.at' x (T.units.get z)) (g.1 - 0) j)
          show _ ≤ lateN _ (g.1 - 0) j
          rw [lateN, if_pos (by omega), unit _ (by omega)]; exact Nat.le_refl _
        · omega
      have mem : x ∈ List.range (T.sheet.grid.n + 1) := List.mem_range.2 (Nat.lt_succ_of_lt hx)
      rcases Nat.lt_or_ge (T.sheet.grid.level x) (T.sheet.grid.level h) with l | l
      · exact Nat.le_trans (term (under x (List.mem_filter.2 ⟨mem, by simpa using l⟩))) (Nat.le_add_right _ _)
      · exact Nat.le_trans (term (beside x (List.mem_filter.2 ⟨mem, by simpa using Nat.le_antisymm le l⟩))) (Nat.le_add_left _ _)

theorem Facts.sums_ok : (T.sums x).Ok T.sheet.grid T.sheet.π x (T.size x) where
  some_nonneg _ _ _ := val_nonneg _ _ _
  empty_nonneg _ _ := val_nonneg _ _ _
  last_nonneg _ _ := val_nonneg _ _ _
  twice_nonneg _ _ := val_nonneg _ _ _
  rising_nonneg _ _ := val_nonneg _ _ _
  start h hh le j hj lost := by
    rcases Nat.lt_or_ge T.sheet.n h with lt | hn
    · have e : h = T.sheet.n + 1 := by
        have : h ≤ T.sheet.n + 1 := hh
        omega
      have near : x = T.sheet.n + 1 := by
        rcases hx with e | hx
        · exact e
        · have := F.sheet_facts.grid_ok.level_pos F.sheet_facts.top.1 (Nat.le_of_lt hx)
          rw [show h = T.sheet.grid.near from e, level_near] at le; omega
      show 1 ≤ (T.at' x (T.empty.get h) j : Rat) * _
      refine one_le (Nat.le_trans (Nat.le_of_eq ((F.start_facts hx).2.1 j hj).symm) ?_)
      rw [e, near]
      exact F.le F.shapes.2.2.2.2 _ (by have := (F.start_facts hx).1; rw [near] at this hj; omega)
    · exact (F.stops_ok hx hn hj).2.2.2.2 le lost
  rise z hz _ j hj := (F.arcs_ok hx hz hj).1
  once z hz _ j hj := (F.arcs_ok hx hz hj).2.1
  more z hz _ j hj := (F.arcs_ok hx hz hj).2.2
  low h hh _ j hj := (F.stops_ok hx hh hj).1
  all h hh _ j hj := (F.stops_ok hx hh hj).2.1

end

/-- **The prices of the book are limits for all rivals between two places.** -/
theorem Facts.covers (F : T.Facts) : T.sheet.book.Covers T.sheet.grid T.sheet.π := by
  intro h z hh hz le b low k k1 k2
  have facts := F.sheet_facts
  have grid := facts.grid_ok
  have nonneg : ∀ i, 0 ≤ T.sheet.π i := fun i => (facts.prob i).1
  have hh : T.Start h := hh
  have lz : T.sheet.grid.level z ≤ T.sheet.top := grid.level_le_top (Nat.le_succ_of_le hz)
  obtain ⟨J, hJ⟩ : ∃ J, J = T.sheet.grid.level z - T.sheet.grid.level h := ⟨_, rfl⟩
  rw [← hJ]
  by_cases big : 9 * (J : Int) + 1 < b
  · -- no rival has so many points
    refine (Cost.none fun G u => ?_).mono (fun _ p => p) (Book.price_nonneg _ _ _ _ _)
    have := grid.upto_most le (Nat.le_refl 1) (b := b) (k := k) (G := G)
      ⟨u.1, fun g hg => ⟨(u.2.1 g hg).1, Nat.lt_succ_of_le (u.2.1 g hg).2⟩, u.2.2.1, u.2.2.2⟩
    omega
  · obtain ⟨j, hj⟩ : ∃ j : Nat, b = 9 * ((T.sheet.grid.level z : Int) - T.sheet.grid.level h) + 1 - j :=
      ⟨(9 * (J : Int) + 1 - b).toNat, by omega⟩
    have small : j < 9 * J + 13 := by omega
    have size : j < T.size h := by rw [size_eq]; omega
    have w0 := F.shapes.1
    -- the lane of the book is the one of the bar
    have price : T.sheet.book.price (decide (h = T.sheet.grid.near)) (decide (z = T.sheet.grid.far)) k J b =
        T.val h (T.bar (T.sheet.grid.level z) k) j := by
      have c := List.all_eq_true.1 (List.all_eq_true.1 (F.bars (T.sheet.grid.level z) (Nat.lt_succ_of_le lz)) k
        (by rw [List.mem_cons, List.mem_singleton]; omega)) h (mem_starts.2 hh)
      simp only [Bool.or_eq_true, Nat.blt_eq, Nat.beq_eq, level_eq] at c
      replace c := c.resolve_left (by omega)
      rw [show Nat.sub (T.sheet.grid.level z) (T.sheet.grid.level h) = J from hJ.symm] at c
      have far : decide (z = T.sheet.grid.far) = Nat.beq (T.sheet.grid.level z) T.sheet.top := by
        rw [Bool.eq_iff_iff, decide_eq_true_eq, Nat.beq_eq]
        refine ⟨fun e => by rw [e, level_far]; rfl, fun e => ?_⟩
        rcases Nat.lt_or_ge z T.sheet.n with lt | ge
        · have := facts.spot z (by omega)
          simp only [Sheet.spotOk, Bool.and_eq_true, Bool.or_eq_true, Nat.ble_eq, Nat.blt_eq] at this
          have := (this.2.resolve_left (by omega)).1.2
          rw [level_inner (show z < T.sheet.grid.n from lt)] at e
          exact absurd e (Nat.ne_of_lt this)
        · exact Nat.le_antisymm hz ge
      have near : decide (h = T.sheet.grid.near) = Nat.beq h (Nat.succ T.sheet.n) := by
        rw [Bool.eq_iff_iff, decide_eq_true_eq, Nat.beq_eq]; exact Iff.rfl
      have e : (b + 12).toNat = 9 * J + 13 - j := by omega
      rw [Book.price, Book.window, val, far, near, e]
      congr 2
      show (bif Nat.ble (9 * J + 13 - j) (9 * J + 13) then cut T.wide _ (9 * J + 13 - (9 * J + 13 - j)) else 0) = _
      rw [show Nat.ble (9 * J + 13 - j) (9 * J + 13) = true by simp, cond_true, show 9 * J + 13 - (9 * J + 13 - j) = j by omega]
      have a : lane T.wide (T.block (T.bar (T.sheet.grid.level z) k) h) j = T.at' h (T.bar (T.sheet.grid.level z) k) j := by
        show lane T.wide (_ >>> (T.wide * T.first h) % 2 ^ (T.wide * T.size h)) j = _
        rw [lane_mod, if_pos size, lane_shiftRight, Nat.add_comm]; rfl
      rw [← a, c]
      show _ = lane T.wide (_ % 2 ^ (T.wide * T.size h)) j
      rw [lane_mod, if_pos size]; rfl
    rw [price, hj]
    have sums := F.sums_ok hh
    have stop := F.stops_ok hh hz size
    rcases (show k = 1 ∨ k = 2 by omega) with rfl | rfl
    · exact (sums.one grid facts.top.1 nonneg hz le size).mono (fun _ p => p) stop.2.2.2.1
    · exact (sums.two grid facts.top.1 nonneg size).mono (fun _ p => p) stop.2.2.1

end Blocks
end Grid
end LerProof
