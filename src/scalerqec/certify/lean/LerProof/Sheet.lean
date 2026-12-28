import LerProof.Bounds
/-!
# The strip of a certificate

`Sheet` has the strip as data: the positions of the places, the arcs, and the prices of the edges, as whole numbers.  `Sheet.gridOk` checks
them, and `Sheet.Facts` says what follows.
-/
namespace LerProof
open DecoderProof
namespace Grid
open Tables (cut)

/-- A strip in numbers.  Places are in the order of their positions; the far side is the place `n`, the near side `n + 1`. -/
structure Sheet where
  n : Nat
  top : Nat
  /-- The number of edges.  The sideways ones come first. -/
  m : Nat
  flats : Nat
  /-- Level and coordinates of each place, 16 bits each. -/
  spots : Nat
  /-- The arcs that leave a place, by their heads. -/
  outs : Tree (List Arc)
  /-- The two ends of each edge, 20 bits each. -/
  pairs : Nat
  /-- The order of the edges, 40 bits each. -/
  keys : Nat
  /-- The probability of a mark and its odds, in units of `2 ^ -κ` and with `κ + 1` bits each. -/
  prices : Nat
  odds : Nat
  book : Book

namespace Sheet
variable (S : Sheet)

def pos (x : Nat) : Pos := ⟨cut 16 S.spots (3 * x), cut 16 S.spots (3 * x + 1), cut 16 S.spots (3 * x + 2)⟩
noncomputable def grid : Grid where
  n := S.n
  top := S.top
  pos := S.pos
  outs := S.outs.get
  ends i := (cut 20 S.pairs (2 * i), cut 20 S.pairs (2 * i + 1))
  key i := cut 40 S.keys i

def κ : Nat := S.book.κ
def price (i : Nat) : Nat := cut (S.κ + 1) S.prices i
/-- The probabilities of the marks. -/
def π (i : Nat) : Rat := S.price i * unitOf S.κ
def odd (i : Nat) : Nat := cut (S.κ + 1) S.odds i
/-- The odds of the marks. -/
def o (i : Nat) : Rat := S.odd i * unitOf S.κ

/-- An arc between two inner places. -/
def step (p q : Pos) (turn : Bool) : Bool :=
  bif Nat.beq q.l (p.l + 1) then
    (Nat.beq q.a p.a || Nat.beq q.a (p.a + 1)) && (Nat.beq q.b p.b || Nat.beq q.b (p.b + 1))
  else Nat.beq q.l p.l && turn && (Nat.beq q.a p.a && (Nat.beq q.b (p.b + 1) || Nat.beq p.b (q.b + 1)) ||
    Nat.beq q.b p.b && (Nat.beq q.a (p.a + 1) || Nat.beq p.a (q.a + 1)))

/-- The two ends of an edge. -/
def one (i : Nat) : Nat := cut 20 S.pairs (2 * i)
def two (i : Nat) : Nat := cut 20 S.pairs (2 * i + 1)

/-- The arc is an edge in its direction, or a sideways edge in the other one. -/
def known (a : Arc) : Bool :=
  bif Nat.beq (S.one a.edge) a.tail then Nat.beq (S.two a.edge) a.head
  else Nat.blt a.edge S.flats && (Nat.beq (S.one a.edge) a.head && Nat.beq (S.two a.edge) a.tail)

/-- The check of an arc that leaves the place `x`. -/
noncomputable def arcOk (x : Nat) (a : Arc) : Bool :=
  Nat.beq a.tail x && Nat.blt a.edge S.m &&
  S.known a &&
  bif Nat.beq x (S.n + 1) then Nat.blt a.head S.n && Nat.beq (S.pos a.head).l 1 else
  bif Nat.beq a.head S.n then Nat.beq ((S.pos x).l + 1) S.top else
    Nat.blt a.head S.n && step (S.pos x) (S.pos a.head)
      ((S.outs.get a.head).any fun b => Nat.beq b.edge a.edge && Nat.beq b.tail a.head && Nat.beq b.head x)

/-- The heads are in order. -/
def rising : List Arc → Bool
  | [] => true
  | [_] => true
  | a :: b :: l => Nat.blt a.head b.head && rising (b :: l)

/-- A number for a position, in their order. -/
def code (p : Pos) : Nat := (p.l * 65536 + p.a) * 65536 + p.b

noncomputable def spotOk (x : Nat) (l : List Arc) : Bool :=
  l.all (S.arcOk x) && rising l && (Nat.ble S.n x || Nat.ble 1 (S.pos x).l && Nat.blt (S.pos x).l S.top &&
    (Nat.beq (x + 1) S.n || Nat.blt (code (S.pos x)) (code (S.pos (x + 1)))))

def edgeOk (i : Nat) : Bool :=
  Nat.ble (S.price i) (2 ^ S.κ) && Nat.ble (S.price i * 2 ^ S.κ) (S.odd i * (2 ^ S.κ - S.price i)) &&
    Nat.blt (cut 40 S.keys i * (2 * S.top + 2)) (2 ^ 60)

/-- An edge is an arc of its first end, and also one of its second end if it is a sideways one. -/
noncomputable def linkOk (i : Nat) : Bool :=
  let u := S.one i
  let v := S.two i
  (S.outs.get u).any (fun a => Nat.beq a.edge i && Nat.beq a.head v) && Nat.beq u (S.n + 1) != Nat.blt u S.n &&
    bif Nat.blt i S.flats then Nat.beq (S.pos u).l (S.pos v).l && Nat.blt u S.n && Nat.blt v S.n &&
      (S.outs.get v).any (fun a => Nat.beq a.edge i && Nat.beq a.head u)
    else Nat.beq u (S.n + 1) || Nat.beq v S.n || !Nat.beq (S.pos u).l (S.pos v).l

/-- All checks of the strip. -/
noncomputable def gridOk : Bool :=
  S.outs.fills 0 (S.n + 2) && S.outs.all S.spotOk && (List.range (S.m + 1)).all S.edgeOk && (List.range S.m).all S.linkOk &&
    Nat.ble S.flats S.m && Nat.ble 1 S.top && Nat.ble S.top 100000 && Nat.beq (S.keys >>> (40 * S.m)) 0 &&
      Nat.beq (S.prices >>> ((S.κ + 1) * S.m)) 0 && Nat.beq (S.odds >>> ((S.κ + 1) * S.m)) 0

/-! ### What the checks say -/

structure Facts : Prop where
  fills : S.outs.fills 0 (S.n + 2) = true
  spot : ∀ x < S.n + 2, S.spotOk x (S.outs.get x) = true
  edge : ∀ i, S.edgeOk i = true
  link : ∀ i < S.m, S.linkOk i = true
  flats : S.flats ≤ S.m
  top : 1 ≤ S.top ∧ S.top ≤ 100000
  outside : ∀ i, S.m ≤ i → S.price i = 0

variable {S}

theorem cut_zero {k x i m : Nat} (h : x >>> (k * m) = 0) (hi : m ≤ i) : cut k x i = 0 := by
  show x >>> (k * i) % 2 ^ k = 0
  obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le hi
  rw [Nat.mul_add, Nat.shiftRight_add, h, Nat.zero_shiftRight, Nat.zero_mod]

theorem facts (h : S.gridOk = true) : S.Facts := by
  simp only [gridOk, Bool.and_eq_true, Nat.ble_eq, Nat.beq_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨f, s⟩, e⟩, j⟩, c⟩, t⟩, t'⟩, k⟩, p⟩, _⟩ := h
  refine ⟨f, fun x hx => Tree.all_get f s x (Nat.zero_le _) hx, fun i => ?_, fun i hi =>
    List.all_eq_true.1 j i (List.mem_range.2 hi), c, ⟨t, t'⟩, fun i hi => cut_zero p hi⟩
  by_cases hi : i < S.m + 1
  · exact List.all_eq_true.1 e i (List.mem_range.2 hi)
  · have a : S.price i = 0 := cut_zero p (by omega)
    have b : cut 40 S.keys i = 0 := cut_zero k (by omega)
    rw [edgeOk, a, b]; simp

theorem step_sound {p q : Pos} {turn : Bool} (h : step p q turn = true) : Pos.Up p q ∨ Pos.Side p q ∧ turn = true := by
  rw [step] at h
  cases c : Nat.beq q.l (p.l + 1) with
  | true =>
    simp only [c, cond_true, Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq] at h
    exact Or.inl ⟨Nat.eq_of_beq_eq_true c, h.1, h.2⟩
  | false =>
    simp only [c, cond_false, Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq] at h
    exact Or.inr ⟨⟨h.1.1, h.2⟩, h.1.2⟩

/-- What the check of an arc says. -/
structure ArcFacts (S : Sheet) (x : Nat) (a : Arc) : Prop where
  tail : a.tail = x
  edge : a.edge < S.m
  known : S.known a = true
  ends : S.grid.ends a.edge = (a.tail, a.head) ∨ S.grid.ends a.edge = (a.head, a.tail)
  leads : x = S.n + 1 ∧ a.head < S.n ∧ (S.pos a.head).l = 1 ∨
    x ≠ S.n + 1 ∧ a.head = S.n ∧ (S.pos x).l + 1 = S.top ∨
    x ≠ S.n + 1 ∧ a.head < S.n ∧ (Pos.Up (S.pos x) (S.pos a.head) ∨ Pos.Side (S.pos x) (S.pos a.head) ∧ a.turn ∈ S.outs.get a.head)

theorem beq_false {a b : Nat} (h : Nat.beq a b = false) : a ≠ b := fun e => by rw [e, Nat.beq_refl] at h; exact absurd h (by decide)

theorem known_ends {a : Arc} (h : S.known a = true) :
    S.one a.edge = a.tail ∧ S.two a.edge = a.head ∨ a.edge < S.flats ∧ S.one a.edge = a.head ∧ S.two a.edge = a.tail := by
  rw [known] at h
  cases c : Nat.beq (S.one a.edge) a.tail with
  | true => rw [c, cond_true] at h; exact Or.inl ⟨Nat.eq_of_beq_eq_true c, Nat.eq_of_beq_eq_true h⟩
  | false =>
    simp only [c, cond_false, Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq] at h
    exact Or.inr h

theorem arc_facts {x : Nat} {a : Arc} (h : S.arcOk x a = true) : S.ArcFacts x a := by
  simp only [arcOk, Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq] at h
  obtain ⟨⟨⟨t, e⟩, pair⟩, h⟩ := h
  refine ⟨t, e, pair, (known_ends pair).imp (fun p => Prod.ext p.1 p.2) fun p => Prod.ext p.2.1 p.2.2, ?_⟩
  cases c : Nat.beq x (S.n + 1) with
  | true =>
    simp only [c, cond_true, Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq] at h
    exact Or.inl ⟨Nat.eq_of_beq_eq_true c, h.1, h.2⟩
  | false =>
    rw [c, cond_false] at h
    cases c' : Nat.beq a.head S.n with
    | true =>
      simp only [c', cond_true, Nat.beq_eq] at h
      exact Or.inr (Or.inl ⟨beq_false c, Nat.eq_of_beq_eq_true c', h⟩)
    | false =>
      simp only [c', cond_false, Bool.and_eq_true, Nat.blt_eq] at h
      refine Or.inr (Or.inr ⟨beq_false c, h.1, (step_sound h.2).imp_right fun s => ⟨s.1, ?_⟩⟩)
      obtain ⟨b, hb, eq⟩ := List.any_eq_true.1 s.2
      simp only [Bool.and_eq_true, Nat.beq_eq] at eq
      have : b = a.turn := by
        cases b; simp only [Arc.turn, Arc.mk.injEq] at *; exact ⟨eq.1.1, eq.1.2, eq.2.trans t.symm⟩
      rwa [← this]

theorem rising_heads {l : List Arc} (h : rising l = true) : l.Pairwise fun a b => a.head < b.head := by
  induction l with
  | nil => exact .nil
  | cons a l ih =>
    cases l with
    | nil => simp
    | cons b l =>
      simp only [rising, Bool.and_eq_true, Nat.blt_eq] at h
      have rest := ih h.2
      refine List.pairwise_cons.2 ⟨fun c hc => ?_, rest⟩
      rcases List.mem_cons.1 hc with rfl | hc
      · exact h.1
      · exact Nat.lt_trans h.1 ((List.pairwise_cons.1 rest).1 c hc)

theorem code_inj {p q : Pos} (hp : p.a < 65536 ∧ p.b < 65536) (hq : q.a < 65536 ∧ q.b < 65536) (h : code p = code q) : p = q := by
  cases p; cases q; simp only [code, Pos.mk.injEq] at *; omega

theorem mem_places {x : Nat} (h : x ∈ S.grid.places) : x < S.n + 2 := by
  rcases Grid.mem_places.1 h with h | h
  · rw [h]; exact Nat.lt_succ_self _
  · have : S.grid.n = S.n := rfl
    omega

theorem Facts.arc (f : S.Facts) {x : Nat} (hx : x ∈ S.grid.places) {a : Arc} (ha : a ∈ S.grid.outs x) : S.ArcFacts x a := by
  have := f.spot x (mem_places hx)
  simp only [spotOk, Bool.and_eq_true] at this
  exact arc_facts (List.all_eq_true.1 this.1.1 a ha)

theorem Facts.grid_ok (f : S.Facts) : S.grid.Ok where
  tail x hx a ha := (f.arc hx ha).tail
  leads x hx a ha := by
    have h := f.arc hx ha
    have t := h.tail
    have inner (ne : x ≠ S.n + 1) : x < S.n := (Grid.mem_places.1 hx).resolve_left ne
    rcases h.leads with ⟨e, hh, l⟩ | ⟨ne, hh, l⟩ | ⟨ne, hh, u | ⟨s, r⟩⟩
    · exact .start (t.trans e) hh l
    · exact .finish (t ▸ inner ne) hh (by rw [t]; exact l)
    · exact .up (t ▸ inner ne) hh (by rw [t]; exact u)
    · exact .side (t ▸ inner ne) hh (by rw [t]; exact s)
        (List.mem_flatMap.2 ⟨a.head, Grid.mem_places.2 (Or.inr hh), r⟩)
  ends x hx a ha := (f.arc hx ha).ends
  level x hx := by
    have := f.spot x (Nat.lt_of_lt_of_le hx (Nat.le_add_right _ _))
    have hx : x < S.n := hx
    simp only [spotOk, Bool.and_eq_true, Bool.or_eq_true, Nat.ble_eq, Nat.blt_eq] at this
    exact (this.2.resolve_left (by omega)).1
  apart := by
    have next : ∀ x, x + 1 < S.n → code (S.pos x) < code (S.pos (x + 1)) := fun x hx => by
      have := f.spot x (by omega)
      simp only [spotOk, Bool.and_eq_true, Bool.or_eq_true, Nat.ble_eq, Nat.blt_eq, Nat.beq_eq] at this
      exact (this.2.resolve_left (by omega)).2.resolve_left (by omega)
    have mono : ∀ j x, x + j + 1 < S.n → code (S.pos x) < code (S.pos (x + j + 1)) := fun j => by
      induction j with
      | zero => exact fun x hx => next x hx
      | succ j ih => exact fun x hx => Nat.lt_trans (ih x (by omega)) (next (x + j + 1) (by omega))
    have small (x i : Nat) : cut 16 S.spots (3 * x + i) < 65536 := Nat.mod_lt _ (by decide)
    rw [List.nodup_iff_pairwise_ne, List.pairwise_map]
    refine List.Pairwise.imp_of_mem (fun {x y} hx hy lt e => ?_) (List.pairwise_lt_range (n := S.n))
    have hy : y < S.n := List.mem_range.1 hy
    have := mono (y - x - 1) x (by omega)
    rw [show x + (y - x - 1) + 1 = y by omega, show S.pos x = S.pos y from e] at this
    exact Nat.lt_irrefl _ this
  key i := by
    have := f.edge i
    simp only [edgeOk, Bool.and_eq_true, Nat.blt_eq] at this
    show ((cut 40 S.keys i : Nat) : Int) * (2 * (S.top : Nat) + 2) < 2 ^ 60
    exact_mod_cast this.2

theorem Facts.prob (f : S.Facts) (i : Nat) : 0 ≤ S.π i ∧ S.π i ≤ 1 := by
  have e0 := unitOf_pos S.κ
  have := f.edge i
  simp only [edgeOk, Bool.and_eq_true, Nat.ble_eq] at this
  refine ⟨Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt e0), ?_⟩
  rw [← unitOf_mul S.κ]
  exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 this.1.1) (Rat.le_of_lt e0)

theorem Facts.odds (f : S.Facts) (i : Nat) : 0 ≤ S.o i ∧ S.π i ≤ S.o i * (1 - S.π i) := by
  have e0 := unitOf_pos S.κ
  have one := unitOf_mul S.κ
  have := f.edge i
  simp only [edgeOk, Bool.and_eq_true, Nat.ble_eq] at this
  obtain ⟨⟨p, h⟩, _⟩ := this
  obtain ⟨r, hr⟩ := Nat.exists_eq_add_of_le p
  rw [show 2 ^ S.κ - S.price i = r by omega] at h
  refine ⟨Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt e0), ?_⟩
  have uu := Rat.mul_nonneg (Rat.le_of_lt e0) (Rat.le_of_lt e0)
  have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 h) uu
  have hr : ((2 ^ S.κ : Nat) : Rat) = S.price i + r := by rw [hr, Rat.natCast_add]
  rw [Rat.natCast_mul, Rat.natCast_mul, hr] at this
  rw [hr] at one
  rw [π, o]
  have a : (S.price i : Rat) * unitOf S.κ = S.price i * (S.price i + r) * (unitOf S.κ * unitOf S.κ) := by grind
  have b : (S.odd i : Rat) * unitOf S.κ * (1 - S.price i * unitOf S.κ) = S.odd i * r * (unitOf S.κ * unitOf S.κ) := by grind
  rw [b, a]; exact this

/-- There is at most one arc from a place to another. -/
theorem Facts.apart (f : S.Facts) : (S.grid.arcs.map fun a => (a.tail, a.head)).Nodup := by
  rw [List.nodup_iff_pairwise_ne, List.pairwise_map, Grid.arcs, List.pairwise_flatMap]
  refine ⟨fun x hx => ?_, ?_⟩
  · have := f.spot x (mem_places hx)
    simp only [spotOk, Bool.and_eq_true] at this
    refine List.Pairwise.imp ?_ (rising_heads this.1.2)
    exact fun lt e => Nat.ne_of_lt lt (Prod.mk.inj e).2
  · have : S.grid.places.Nodup := List.nodup_cons.2 ⟨by simp [Grid.near], List.nodup_range⟩
    refine List.Pairwise.imp_of_mem (fun {x y} hx hy ne a ha b hb e => ne ?_) (List.nodup_iff_pairwise_ne.1 this)
    rw [← (f.arc hx ha).tail, ← (f.arc hy hb).tail]; exact (Prod.mk.inj e).1

/-- **An edge in its direction, and a sideways edge in both, is an arc.**  The number of the edge says if it rises. -/
theorem Facts.known (f : S.Facts) {a : Arc} (he : a.edge < S.m) (h : S.known a = true) :
    a ∈ S.grid.arcs ∧ S.grid.rises a = decide (S.flats ≤ a.edge) := by
  have link := f.link a.edge he
  simp only [linkOk, Bool.and_eq_true] at link
  obtain ⟨⟨out, place⟩, kind⟩ := link
  have mem {u v : Nat} (hu : u = S.n + 1 ∨ u < S.n)
      (any : ((S.outs.get u).any fun b => Nat.beq b.edge a.edge && Nat.beq b.head v) = true) : (⟨a.edge, u, v⟩ : Arc) ∈ S.grid.arcs := by
    obtain ⟨b, hb, eq⟩ := List.any_eq_true.1 any
    simp only [Bool.and_eq_true, Nat.beq_eq] at eq
    have hu : u ∈ S.grid.places := Grid.mem_places.2 hu
    have t := (f.arc hu hb).tail
    have : b = ⟨a.edge, u, v⟩ := by cases b; simp only [Arc.mk.injEq] at *; exact ⟨eq.1, t, eq.2⟩
    exact List.mem_flatMap.2 ⟨u, hu, this ▸ hb⟩
  have hu : S.one a.edge = S.n + 1 ∨ S.one a.edge < S.n := by
    cases c : Nat.beq (S.one a.edge) (S.n + 1) with
    | true => exact Or.inl (Nat.eq_of_beq_eq_true c)
    | false => rw [c] at place; exact Or.inr (by simpa using place)
  have first := mem hu out
  cases c : Nat.blt a.edge S.flats with
  | true =>
    have lt : a.edge < S.flats := by simpa using c
    simp only [c, cond_true, Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq] at kind
    obtain ⟨⟨⟨level, iu⟩, iv⟩, back⟩ := kind
    have second := mem (Or.inr iv) back
    have flat (x y : Nat) (hx : x < S.n) (hy : y < S.n) (l : (S.pos x).l = (S.pos y).l) : S.grid.rises ⟨a.edge, x, y⟩ = false := by
      rw [rises, level_inner (show x < S.grid.n from hx), level_inner (show y < S.grid.n from hy)]
      show ((S.pos x).l != (S.pos y).l) = false
      rw [l]; simp
    rw [decide_eq_false (by omega)]
    rcases known_ends h with ⟨t, h⟩ | ⟨_, h, t⟩
    · rw [t, h] at first; rw [t, h] at level; rw [t] at iu; rw [h] at iv
      exact ⟨first, flat _ _ iu iv level⟩
    · rw [t, h] at second; rw [t, h] at level; rw [h] at iu; rw [t] at iv
      exact ⟨second, flat _ _ iv iu level.symm⟩
  | false =>
    have ge : S.flats ≤ a.edge := by
      rcases Nat.lt_or_ge a.edge S.flats with lt | ge
      · exact absurd (show Nat.blt a.edge S.flats = true by simpa using lt) (by rw [c]; decide)
      · exact ge
    rcases known_ends h with ⟨t, h⟩ | ⟨lt, _⟩
    · rw [t, h] at first
      refine ⟨first, ?_⟩
      rw [decide_eq_true ge]
      simp only [c, cond_false, Bool.or_eq_true, Nat.beq_eq, Bool.not_eq_true', t, h] at kind
      cases r : S.grid.rises a with
      | true => rfl
      | false =>
        rcases f.grid_ok.levels first with ⟨r', _⟩ | ⟨_, l⟩
        · rw [r] at r'; exact absurd r' (by decide)
        · rcases (f.grid_ok.arc first).1 with ⟨t', h', l'⟩ | ⟨t', h', l'⟩ | ⟨t', h', s⟩ | ⟨t', h', s, _⟩
          · rw [t', level_near, level_inner h', l'] at l; omega
          · rw [h', level_far, level_inner t'] at l; omega
          · rw [level_inner t', level_inner h', s.1] at l; omega
          · have : (S.pos a.tail).l = (S.pos a.head).l := s.1.symm
            have ht : a.tail < S.n := t'
            have hh : a.head < S.n := h'
            rcases kind with (k | k) | k
            · omega
            · omega
            · exact absurd this (beq_false k)
    · omega

end Sheet
end Grid
end LerProof
