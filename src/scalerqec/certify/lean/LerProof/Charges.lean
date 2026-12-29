import LerProof.Doors
/-!
# The prices of single rivals along a route

Each gap of a door is in a class there (`Stop.ins`, `Stop.outs`), and `Route.fees` are the prices of single rivals between two classes,
computed from the rows of the ruler.  `Route.calm` is the price of the edges that have to be quiet beside a run.
-/
namespace LerProof
open DecoderProof
namespace Grid
namespace Route
variable (R : Route)

/-- The price of the edges that have to be quiet beside a run. -/
noncomputable def calm (s : Nat) (f : Fan) (l : Lot) : Nat :=
  R.ruler.quiet (gap (R.stop s) (R.stop f.next)) * 2 ^ (R.sheet.κ - R.ruler.fine) - ((edgesOf l.arcs).map R.sheet.price).sum

/-- The rows of a gap that stops at a door, and of one that starts there, by its other end. -/
noncomputable def rowIn (S : Stop) (p : Nat × Nat) : Nat := R.ruler.early ⟨p.1, p.2, S.place, S.ahead⟩
noncomputable def rowOut (S : Stop) (p : Nat × Nat) : Nat := R.ruler.late ⟨S.place, S.back, p.1, p.2⟩

/-- The rows of the classes of gaps: in each lane the least number of the gaps of the class. -/
noncomputable def inRow (s γ : Nat) : Nat := R.ruler.least (R.rowIn (R.stop s)) ((R.stop s).ins.getD γ [])
noncomputable def outRow (t k : Nat) : Nat := R.ruler.least (R.rowOut (R.stop t)) ((R.stop t).outs.getD k [])

/-- The empty gap between two arcs of a run. -/
def midGap (a b : Arc) : Gap := ⟨a.head, bif R.goesUp a then a.head else a.tail, b.tail, bif R.goesUp b then b.tail else b.head⟩

/-- The runs from a door to another one. -/
def _root_.LerProof.Grid.Stop.fan (S : Stop) (t : Nat) : Fan := (S.fans.find? fun f => Nat.beq f.next t).getD default

/-- The price of the single rivals of `e` between two gaps with these rows, in units of `2 ^ -fine`. -/
noncomputable def cost (x : Nat) (e : Arc) (y : Nat) : Nat := R.ruler.wins (x + y) (R.ruler.limit e)

noncomputable def aloneN (s γ t k : Nat) : List Arc → Nat
  | [e] => R.cost (R.inRow s γ) e (R.outRow t k)
  | _ => 0
noncomputable def firstN (s γ : Nat) : List Arc → Nat
  | e :: e' :: _ => R.cost (R.inRow s γ) e (R.ruler.late (R.midGap e e'))
  | _ => 0
noncomputable def lastN' (t k : Nat) : List Arc → Nat
  | [e, e'] => R.cost (R.ruler.early (R.midGap e e')) e' (R.outRow t k)
  | [_, e, e'] => R.cost (R.ruler.early (R.midGap e e')) e' (R.outRow t k)
  | _ => 0

noncomputable def fees : Fees where
  kin s r := ((R.stop s).fan r.next).kin
  kout s r := ((R.stop s).fan r.next).kout
  classes t := List.range (R.stop t).outs.length
  alone s γ r k := R.aloneN s γ r.next k r.arcs * unitOf R.ruler.fine
  first s γ r := R.firstN s γ r.arcs * unitOf R.ruler.fine
  last _ r k := R.lastN' r.next k r.arcs * unitOf R.ruler.fine

/-- The gap is in this class of the door. -/
def Ends (s γ : Nat) (g : Gap) : Prop := R.ruler.Fine g ∧ γ < (R.stop s).ins.length ∧ R.ruler.Under (R.inRow s γ) (R.ruler.early g)

/-- The class `i` has the gap with the other end `(x, y)`. -/
def has (L : List (List (Nat × Nat))) (i x y : Nat) : Bool := match L[i]? with
  | some l => l.any fun p => Nat.beq p.1 x && Nat.beq p.2 y
  | none => false

/-- The gaps of the classes can be used for the rows. -/
noncomputable def endsOk (S : Stop) : Bool :=
  let ok (p : Nat × Nat) (need : Nat) : Bool := Nat.ble p.1 (R.sheet.n + 1) && Nat.ble p.2 (R.sheet.n + 1) && Nat.ble need 1
  (S.ins.all fun l => !l.isEmpty && l.all fun p => ok p (R.sheet.grid.need p.1 S.place)) &&
    S.outs.all fun l => !l.isEmpty && l.all fun p => ok p (R.sheet.grid.need S.place p.1)

/-- The numbers of the classes are right. -/
noncomputable def gapsOk (_ : Nat) (S : Stop) : Bool :=
  (S.fans.all fun f =>
    let t := R.stop f.next
    has t.ins f.kin S.place S.back && has S.outs f.kout t.place t.ahead) &&
    (bif Nat.beq S.place R.sheet.n then has S.outs 0 R.sheet.n R.sheet.n else true) && R.endsOk S

variable {R} {calm : Nat → Fan → Lot → Nat}

theorem getD_mem {α : Type} {L : List (List α)} {i : Nat} (h : i < L.length) : L.getD i [] ∈ L := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h]; exact List.getElem_mem h

theorem units_le {a b k : Nat} (h : a ≤ b) : (a : Rat) * unitOf k ≤ b * unitOf k :=
  Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 h) (Rat.le_of_lt (unitOf_pos k))

theorem under_self {Q : Ruler} {x : Nat} (h : ∃ r, Q.Row x r) : Q.Under x x :=
  let ⟨r, a⟩ := h; ⟨r, r, a, a, fun _ _ => Nat.le_refl _⟩

theorem has_mem {L : List (List (Nat × Nat))} {i x y : Nat} (h : has L i x y = true) : i < L.length ∧ (x, y) ∈ L.getD i [] := by
  rw [has] at h
  rw [List.getD_eq_getElem?_getD]
  split at h
  · rename_i l e
    obtain ⟨p, hp, eq⟩ := List.any_eq_true.1 h
    simp only [Bool.and_eq_true, Nat.beq_eq] at eq
    refine ⟨(List.getElem?_eq_some_iff.1 e).1, ?_⟩
    rw [e, ← eq.1, ← eq.2]; exact hp
  · exact absurd h (by decide)

section
variable (F : R.Facts) (f : R.sheet.Facts) (q : R.ruler.Facts)
include F

theorem Facts.ends_le (s : Nat) :
    (R.stop s).place ≤ R.sheet.n + 1 ∧ (R.stop s).back ≤ R.sheet.n + 1 ∧ (R.stop s).ahead ≤ R.sheet.n + 1 := by
  have S := F.stop s
  have := S.place
  have := S.back
  have := S.ahead
  omega

theorem Facts.fan_eq {s : Nat} {g : Fan} (hg : g ∈ (R.stop s).fans) : (R.stop s).fan g.next = g := by
  have ap := (F.stop s).apart
  rw [Stop.fan]
  generalize (R.stop s).fans = l at *
  induction l with
  | nil => exact absurd hg List.not_mem_nil
  | cons a l ih =>
    obtain ⟨h, ap⟩ := List.pairwise_cons.1 ap
    rcases List.mem_cons.1 hg with rfl | hg
    · rw [List.find?_cons, Nat.beq_refl]; rfl
    · have := h g hg
      have ne : Nat.beq a.next g.next = false := by
        cases c : Nat.beq a.next g.next with
        | false => rfl
        | true => have := Nat.eq_of_beq_eq_true c; omega
      rw [List.find?_cons, ne]
      exact ih hg ap

include f

/-- A gap of a run is one for the rows. -/
theorem Facts.gap_fine {s : Nat} {g : Fan} (hg : g ∈ (R.stop s).fans) {l : Lot} (hl : l ∈ g.lots) :
    R.ruler.Fine (gap (R.stop s) (R.stop g.next)) := by
  have a := F.ends_le s
  have b := F.ends_le g.next
  have G := (F.stop s).fans g hg
  obtain ⟨_, _, _, small, _⟩ := path_ok f (G.lots l hl).1
  refine ⟨a.1, a.2.1, b.1, b.2.2, ?_⟩
  show R.sheet.grid.need (R.stop s).place (R.stop g.next).place ≤ 1
  rw [G.need]; exact small

include q

/-- **The quiet edges beside the runs.** -/
theorem Facts.still : R.Still R.calm := fun s g hg l hl => by
  have G := (F.stop s).fans g hg
  obtain ⟨_, path, fl, _⟩ := path_ok f (G.lots l hl).1
  obtain ⟨u, a, b⟩ := q.quiet_le f (F.gap_fine f hg hl) (l := l.arcs) path (G.need.trans fl.symm)
  exact ⟨u, a, Nat.le_sub_of_add_le b⟩

omit q in
/-- The gap between two arcs of a run. -/
theorem Facts.mid_fine {s : Nat} {r : Leg} (hr : r ∈ R.legs calm s) {pre l : List Arc} {e e' : Arc} (h : r.arcs = pre ++ e :: e' :: l) :
    R.midGap e e' = R.sheet.grid.mid e e' ∧ R.ruler.Fine (R.midGap e e') ∧ e ∈ R.sheet.grid.arcs ∧ e' ∈ R.sheet.grid.arcs := by
  obtain ⟨g, hg, l', hl, rfl⟩ := mem_legs hr
  have h : l'.arcs = pre ++ e :: e' :: l := h
  obtain ⟨_, path, _, _, _, ups, _⟩ := path_ok f (((F.stop s).fans g hg).lots l' hl).1
  have me : e ∈ l'.arcs := by rw [h]; simp
  have me' : e' ∈ l'.arcs := by rw [h]; simp
  have ae := Ok.path_arcs path e me
  have ae' := Ok.path_arcs path e' me'
  have eq : R.midGap e e' = R.sheet.grid.mid e e' := by
    rw [midGap, Grid.mid, rear, front', ups e me, ups e' me']
    cases R.goesUp e <;> cases R.goesUp e' <;> rfl
  rw [h] at path
  obtain ⟨_, _, _, _, p⟩ := Ok.path_append.1 path
  have link : e'.tail = e.head := p.2.1
  have a := Ruler.arc_ends f ae
  have b := Ruler.arc_ends f ae'
  refine ⟨eq, ⟨?_, ?_, ?_, ?_, ?_⟩, ae, ae'⟩
  · show e.head ≤ _; omega
  · show (bif R.goesUp e then e.head else e.tail) ≤ _; cases R.goesUp e <;> simp only [cond_true, cond_false] <;> omega
  · show e'.tail ≤ _; omega
  · show (bif R.goesUp e' then e'.tail else e'.head) ≤ _; cases R.goesUp e' <;> simp only [cond_true, cond_false] <;> omega
  · show R.sheet.grid.need e.head e'.tail ≤ 1
    rw [link, need_self]; exact Nat.zero_le _

variable (gaps : ∀ s, R.gapsOk s (R.stop s) = true)
include gaps

omit F f q in
theorem gap_ids {s : Nat} {g : Fan} (hg : g ∈ (R.stop s).fans) : g.kin < (R.stop g.next).ins.length ∧
    ((R.stop s).place, (R.stop s).back) ∈ (R.stop g.next).ins.getD g.kin [] ∧ g.kout < (R.stop s).outs.length ∧
      ((R.stop g.next).place, (R.stop g.next).ahead) ∈ (R.stop s).outs.getD g.kout [] := by
  have := gaps s
  simp only [gapsOk, Bool.and_eq_true] at this
  have := List.all_eq_true.1 this.1.1 g hg
  simp only [Bool.and_eq_true] at this
  exact ⟨(has_mem this.1).1, (has_mem this.1).2, (has_mem this.2).1, (has_mem this.2).2⟩

omit F f q in
/-- At the far side the first class has the empty gap. -/
theorem gap_last {s : Nat} (h : (R.stop s).place = R.sheet.n) :
    0 < (R.stop s).outs.length ∧ (R.sheet.n, R.sheet.n) ∈ (R.stop s).outs.getD 0 [] := by
  have := gaps s
  simp only [gapsOk, Bool.and_eq_true] at this
  have := this.1.2
  rw [h, Nat.beq_refl, cond_true] at this
  exact has_mem this

omit f q in
/-- The gaps of the classes can be used for the rows. -/
theorem Facts.ends_fine (s : Nat) :
    (∀ l ∈ (R.stop s).ins, l ≠ [] ∧ ∀ p ∈ l, R.ruler.Fine ⟨p.1, p.2, (R.stop s).place, (R.stop s).ahead⟩) ∧
      ∀ l ∈ (R.stop s).outs, l ≠ [] ∧ ∀ p ∈ l, R.ruler.Fine ⟨(R.stop s).place, (R.stop s).back, p.1, p.2⟩ := by
  have at_ := F.ends_le s
  have := gaps s
  simp only [gapsOk, endsOk, Bool.and_eq_true, List.all_eq_true, Nat.ble_eq] at this
  refine ⟨fun l hl => ⟨fun e => ?_, fun p hp => ?_⟩, fun l hl => ⟨fun e => ?_, fun p hp => ?_⟩⟩
  · have := (this.2.1 l hl).1; rw [e] at this; exact absurd this (by decide)
  · have := (this.2.1 l hl).2 p hp; exact ⟨this.1.1, this.1.2, at_.1, at_.2.2, this.2⟩
  · have := (this.2.2 l hl).1; rw [e] at this; exact absurd this (by decide)
  · have := (this.2.2 l hl).2 p hp; exact ⟨at_.1, at_.2.1, this.1.1, this.1.2, this.2⟩

/-- The row of a class is at most that of each of its gaps. -/
theorem Facts.in_under {s γ : Nat} (h : γ < (R.stop s).ins.length) {p : Nat × Nat} (hp : p ∈ (R.stop s).ins.getD γ []) :
    R.ruler.Under (R.inRow s γ) (R.rowIn (R.stop s) p) :=
  q.least_ok (fun p hp => q.early_row f (((F.ends_fine gaps s).1 _ (getD_mem h)).2 p hp)) p hp

theorem Facts.out_under {t k : Nat} (h : k < (R.stop t).outs.length) {p : Nat × Nat} (hp : p ∈ (R.stop t).outs.getD k []) :
    R.ruler.Under (R.outRow t k) (R.rowOut (R.stop t) p) :=
  q.least_ok (fun p hp => q.late_row f (((F.ends_fine gaps t).2 _ (getD_mem h)).2 p hp)) p hp

/-- The rows of the classes have small numbers. -/
theorem Facts.in_row {s γ : Nat} (h : γ < (R.stop s).ins.length) : ∃ r, R.ruler.Row (R.inRow s γ) r := by
  obtain ⟨p, hp⟩ := List.exists_mem_of_ne_nil _ ((F.ends_fine gaps s).1 _ (getD_mem h)).1
  exact (F.in_under f q gaps h hp).left

theorem Facts.out_row {t k : Nat} (h : k < (R.stop t).outs.length) : ∃ r, R.ruler.Row (R.outRow t k) r := by
  obtain ⟨p, hp⟩ := List.exists_mem_of_ne_nil _ ((F.ends_fine gaps t).2 _ (getD_mem h)).1
  exact (F.out_under f q gaps h hp).left

/-- The first gap of a rest is in one of the classes that start at the door. -/
theorem Facts.gap_head {t : Nat} {w : List Leg} (go : (R.plan calm).Goes R.sheet.grid.far t w) :
    R.ruler.Fine ((R.plan calm).between R.sheet.grid t w).1 ∧
      R.ruler.Under (R.outRow t (R.fees.head t w)) (R.ruler.late ((R.plan calm).between R.sheet.grid t w).1) := by
  cases w with
  | nil =>
    have h : (R.stop t).place = R.sheet.n := go
    have e := F.ends_le t
    obtain ⟨some, mem⟩ := gap_last gaps h
    have under := F.out_under f q gaps some mem
    show R.ruler.Fine ⟨(R.stop t).place, (R.stop t).back, R.sheet.n, R.sheet.n⟩ ∧
      R.ruler.Under (R.outRow t 0) (R.ruler.late ⟨(R.stop t).place, (R.stop t).back, R.sheet.n, R.sheet.n⟩)
    refine ⟨⟨e.1, e.2.1, Nat.le_succ _, Nat.le_succ _, ?_⟩, under⟩
    show R.sheet.grid.need (R.stop t).place R.sheet.n ≤ 1
    rw [show R.sheet.grid.need (R.stop t).place R.sheet.n = 0 from need_far _]; exact Nat.zero_le _
  | cons r w =>
    obtain ⟨g, hg, l, hl, rfl⟩ := mem_legs go.1
    obtain ⟨_, _, some, mem⟩ := gap_ids gaps hg
    have under := F.out_under f q gaps some mem
    show R.ruler.Fine (gap (R.stop t) (R.stop g.next)) ∧
      R.ruler.Under (R.outRow t (((R.stop t).fan g.next).kout)) (R.ruler.late (gap (R.stop t) (R.stop g.next)))
    rw [F.fan_eq hg]
    exact ⟨F.gap_fine f hg hl, under⟩

set_option maxHeartbeats 2000000 in
/-- **The prices are limits for the single rivals.** -/
theorem Facts.fees_ok : R.fees.Ok R.sheet.grid (R.plan calm) R.sheet.π R.Ends where
  enter s r hr := by
    obtain ⟨g, hg, l, hl, rfl⟩ := mem_legs hr
    obtain ⟨some, mem, _⟩ := gap_ids gaps hg
    show R.Ends g.next (((R.stop s).fan g.next).kin) _
    rw [F.fan_eq hg]
    exact ⟨F.gap_fine f hg hl, some, F.in_under f q gaps some mem⟩
  classes s := by
    refine ⟨fun r hr => ?_, fun h => ?_⟩
    · obtain ⟨g, hg, l, hl, rfl⟩ := mem_legs hr
      show ((R.stop s).fan g.next).kout ∈ List.range (R.stop s).outs.length
      rw [F.fan_eq hg]; exact List.mem_range.2 (gap_ids gaps hg).2.2.1
    · exact List.mem_range.2 (gap_last gaps h).1
  alone s γ g r e w ends go one := by
    obtain ⟨fine, le⟩ := F.gap_head f q gaps go.2
    have mem : e ∈ R.sheet.grid.arcs := Ok.path_arcs ((F.door f s).runs r go.1).path e (by rw [one]; simp)
    show _ ≤ R.aloneN s γ r.next (R.fees.head r.next w) r.arcs * unitOf R.ruler.fine
    rw [one, aloneN]
    exact Rat.le_trans (q.single_le f ends.1 mem fine) (units_le (q.wins_anti f ends.2.2 le mem))
  first s γ g ends r hr e e' l h := by
    obtain ⟨eq, fine, mem, _⟩ := F.mid_fine f hr (pre := []) h
    show _ ≤ R.firstN s γ r.arcs * unitOf R.ruler.fine
    rw [h, firstN, ← eq]
    exact Rat.le_trans (q.single_le f ends.1 mem fine) (units_le (q.wins_anti f ends.2.2 (under_self (q.late_row f fine)) mem))
  last s r w pre e e' go h := by
    obtain ⟨fine', le⟩ := F.gap_head f q gaps go.2
    obtain ⟨eq, fine, _, mem⟩ := F.mid_fine f go.1 h
    have few : r.arcs.length ≤ 3 := by
      obtain ⟨g, hg, l, hl, rfl⟩ := mem_legs go.1
      exact (((F.stop s).fans g hg).lots l hl).2.1.2
    show _ ≤ R.lastN' r.next (R.fees.head r.next w) r.arcs * unitOf R.ruler.fine
    have key : R.lastN' r.next (R.fees.head r.next w) r.arcs = R.cost (R.ruler.early (R.midGap e e')) e'
        (R.outRow r.next (R.fees.head r.next w)) := by
      rw [h] at few ⊢
      match pre, few with
      | [], _ => rfl
      | [_], _ => rfl
      | _ :: _ :: _, few => simp at few
    rw [key, ← eq]
    exact Rat.le_trans (q.single_le f fine mem fine') (units_le (q.wins_anti f (under_self (q.early_row f fine)) le mem))
  nonneg s γ r k := by
    have pos (n : Nat) : 0 ≤ (n : Rat) * unitOf R.ruler.fine := Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (unitOf_pos _))
    exact ⟨pos _, pos _, pos _⟩

end

end Route
end Grid
end LerProof
