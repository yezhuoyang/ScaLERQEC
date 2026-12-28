import LerProof.WindowClass
import LerProof.WindowTrellis
/-!
# Runs and gaps along the shortest logical operators

The slots of a window are the arcs of a graph in layers, and a logical operator is a path from the start to the end, with one
arc in each layer.  If the faults of some of its arcs occur, the detectors that fire are those of the other arcs, and the
observable differs.

A *group* says which layers have a fault, and where the path is at each change: it is a list of blocks `(m, t, v)`.  The next
`t` layers are a *run* (`m = true`: a fault in each) or a *gap* (`m = false`: no fault), and at their end the path is at node
`v`.  All sets of arcs that fill the runs flip the same detectors (`turn`), whatever paths are taken in between, and so do all
sets that fill the gaps.  If `S(u, v)` is the sum over the paths between two nodes, the sets for the runs have the product
of `S` over the runs, and those for the gaps the product over the gaps (`tot_eq`).

* `pick_inj`: a set of arcs fills the runs of one group only, so no set is counted twice.
* `Paths.window`: a floor for a list of groups.
-/
namespace LerProof
open DecoderProof
namespace Paths

open Trellis (Arc)

/-- The next `t` layers have a fault (`true`) or not, and lead to node `v`. -/
abbrev Block := Bool × Nat × Nat

/-- The paths from `u` to `v` through all layers, as lists of slots. -/
def paths : List (List Arc) → Nat → Nat → List (List Nat)
  | [], u, v => if u = v then [[]] else []
  | A :: ls, u, v => A.flatMap fun a => if a.tail = u then (paths ls a.head v).map (a.slot :: ·) else []

/-- The slots of all layers, in their order. -/
def slots (ls : List (List Arc)) : List Nat := ls.flatten.map Arc.slot

/-- The sets of arcs that fill the runs (`b = true`) or the gaps of a group. -/
def pick (b : Bool) : List Block → List (List Arc) → Nat → List (List Nat)
  | [], _, _ => [[]]
  | (m, t, v) :: g, ls, u =>
    if m = b then (paths (ls.take t) u v).flatMap fun p => (pick b g (ls.drop t) v).map (p ++ ·) else pick b g (ls.drop t) v

/-- The group fits the layers: it begins with a block of the kind `m`, the kinds alternate, and it ends at `fin`. -/
def Good (fin : Nat) : Bool → List Block → List (List Arc) → Nat → Prop
  | _, [], ls, u => ls = [] ∧ u = fin
  | m, (m', t, v) :: g, ls, _ => m' = m ∧ 1 ≤ t ∧ t ≤ ls.length ∧ Good fin (!m) g (ls.drop t) v

/-- The number of layers in blocks of the kind `b`. -/
def size (b : Bool) : List Block → Nat
  | [] => 0
  | (m, t, _) :: g => (if m = b then t else 0) + size b g

theorem kind_ne {m b : Bool} (h : m ≠ b) : m = !b := by revert h; cases m <;> cases b <;> decide

/-! ## Paths -/

theorem slots_cons (A : List Arc) (ls : List (List Arc)) : slots (A :: ls) = A.map Arc.slot ++ slots ls := by
  simp [slots]

theorem mem_paths_cons {A : List Arc} {ls : List (List Arc)} {u v : Nat} {p : List Nat} :
    p ∈ paths (A :: ls) u v ↔ ∃ a ∈ A, a.tail = u ∧ ∃ q ∈ paths ls a.head v, p = a.slot :: q := by
  simp only [paths, List.mem_flatMap]
  constructor
  · rintro ⟨a, ha, h⟩
    split at h
    · next e => obtain ⟨q, hq, rfl⟩ := List.mem_map.1 h; exact ⟨a, ha, e, q, hq, rfl⟩
    · cases h
  · rintro ⟨a, ha, e, q, hq, rfl⟩
    exact ⟨a, ha, by rw [if_pos e]; exact List.mem_map.2 ⟨q, hq, rfl⟩⟩

theorem paths_length {ls : List (List Arc)} {u v : Nat} {p : List Nat} (h : p ∈ paths ls u v) : p.length = ls.length := by
  induction ls generalizing u p with
  | nil => simp only [paths] at h; split at h <;> simp_all
  | cons A ls ih => obtain ⟨a, _, _, q, hq, rfl⟩ := mem_paths_cons.1 h; rw [List.length_cons, List.length_cons, ih hq]

theorem paths_sub {ls : List (List Arc)} {u v : Nat} {p : List Nat} (h : p ∈ paths ls u v) : p.Sublist (slots ls) := by
  induction ls generalizing u p with
  | nil => simp only [paths] at h; split at h <;> simp_all
  | cons A ls ih =>
    obtain ⟨a, ha, _, q, hq, rfl⟩ := mem_paths_cons.1 h
    rw [slots_cons]
    exact (List.singleton_sublist.2 (List.mem_map_of_mem ha)).append (ih hq)

/-- The slots of the layers grow, so a slot belongs to one arc. -/
abbrev Inc (ls : List (List Arc)) : Prop := (slots ls).Pairwise (· < ·)

theorem Inc.tail {A : List Arc} {ls : List (List Arc)} (h : Inc (A :: ls)) : Inc ls := by
  rw [Inc, slots_cons] at h; exact (List.pairwise_append.1 h).2.1

theorem Inc.head {A : List Arc} {ls : List (List Arc)} (h : Inc (A :: ls)) : (A.map Arc.slot).Pairwise (· < ·) := by
  rw [Inc, slots_cons] at h; exact (List.pairwise_append.1 h).1

/-- A slot of the first layer is in no other one. -/
theorem Inc.first {A : List Arc} {ls : List (List Arc)} (h : Inc (A :: ls)) {r : Nat} (hA : r ∈ A.map Arc.slot) : r ∉ slots ls :=
  fun hr => by
    rw [Inc, slots_cons] at h
    exact Nat.lt_irrefl r ((List.pairwise_append.1 h).2.2 r hA r hr)

theorem slots_split (ls : List (List Arc)) (t : Nat) : slots (ls.take t) ++ slots (ls.drop t) = slots ls := by
  rw [slots, slots, slots, ← List.map_append, ← List.flatten_append, List.take_append_drop]

theorem Inc.drop {ls : List (List Arc)} (h : Inc ls) (t : Nat) : Inc (ls.drop t) := by
  rw [Inc, ← slots_split ls t] at h; exact (List.pairwise_append.1 h).2.1

theorem Inc.take {ls : List (List Arc)} (h : Inc ls) (t : Nat) : Inc (ls.take t) := by
  rw [Inc, ← slots_split ls t] at h; exact (List.pairwise_append.1 h).1

/-- An arc is known by its slot. -/
theorem arc_eq {A : List Arc} (h : (A.map Arc.slot).Pairwise (· < ·)) {a b : Arc} (ha : a ∈ A) (hb : b ∈ A)
    (e : a.slot = b.slot) : a = b := by
  induction A with
  | nil => cases ha
  | cons c A ih =>
    rw [List.map_cons, List.pairwise_cons] at h
    rcases List.mem_cons.1 ha with ea | ha'
    · rcases List.mem_cons.1 hb with eb | hb'
      · rw [ea, eb]
      · exact absurd (ea ▸ e) (Nat.ne_of_lt (h.1 _ (List.mem_map_of_mem hb')))
    · rcases List.mem_cons.1 hb with eb | hb'
      · exact absurd (eb ▸ e).symm (Nat.ne_of_lt (h.1 _ (List.mem_map_of_mem ha')))
      · exact ih h.2 ha' hb'

/-- The slots of a path tell where it begins and ends. -/
theorem paths_ends {ls : List (List Arc)} (inc : Inc ls) (ne : ls ≠ []) {u v u' v' : Nat} {p : List Nat}
    (h : p ∈ paths ls u v) (h' : p ∈ paths ls u' v') : u = u' ∧ v = v' := by
  induction ls generalizing u u' p with
  | nil => exact absurd rfl ne
  | cons A ls ih =>
    obtain ⟨a, ha, rfl, q, hq, rfl⟩ := mem_paths_cons.1 h
    obtain ⟨b, hb, rfl, q', hq', e⟩ := mem_paths_cons.1 h'
    obtain ⟨es, rfl⟩ := List.cons.inj e
    obtain rfl := arc_eq inc.head ha hb es
    refine ⟨rfl, ?_⟩
    cases ls with
    | nil =>
      simp only [paths] at hq hq'
      split at hq <;> simp_all
    | cons B ls => exact (ih inc.tail (by simp) hq hq').2

theorem nodup_map_cons {l : List (List Nat)} (h : l.Nodup) (p : List Nat) : (l.map (p ++ ·)).Nodup :=
  List.pairwise_map.2 (h.imp fun ne e => ne (List.append_cancel_left e))

theorem paths_nodup {ls : List (List Arc)} (inc : Inc ls) (u v : Nat) : (paths ls u v).Nodup := by
  induction ls generalizing u with
  | nil => simp only [paths]; split <;> simp
  | cons A ls ih =>
    refine List.pairwise_flatMap.2 ⟨fun a _ => ?_, ?_⟩
    · split
      · exact nodup_map_cons (ih inc.tail a.head) [a.slot]
      · exact .nil
    · refine (List.pairwise_map.1 inc.head).imp fun {a b} lt x hx y hy e => ?_
      split at hx
      · split at hy
        · obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx
          obtain ⟨_, _, rfl⟩ := List.mem_map.1 hy
          exact Nat.ne_of_lt lt (List.cons.inj e).1
        · cases hy
      · cases hx

/-! ## Groups -/

variable {fin : Nat} {ls : List (List Arc)}

theorem mem_pick_same {b : Bool} {t v : Nat} {g : List Block} {u : Nat} {A : List Nat} :
    A ∈ pick b ((b, t, v) :: g) ls u ↔ ∃ p ∈ paths (ls.take t) u v, ∃ A' ∈ pick b g (ls.drop t) v, A = p ++ A' := by
  simp only [pick, if_true, List.mem_flatMap, List.mem_map]
  constructor
  · rintro ⟨p, hp, A', hA, rfl⟩; exact ⟨p, hp, A', hA, rfl⟩
  · rintro ⟨p, hp, A', hA, rfl⟩; exact ⟨p, hp, A', hA, rfl⟩

theorem pick_other {b : Bool} {t v : Nat} (g : List Block) (u : Nat) :
    pick b ((!b, t, v) :: g) ls u = pick b g (ls.drop t) v := by
  simp only [pick]; rw [if_neg (by cases b <;> simp)]

theorem pick_sub {b : Bool} {g : List Block} {u : Nat} {A : List Nat} (h : A ∈ pick b g ls u) : A.Sublist (slots ls) := by
  induction g generalizing ls u A with
  | nil => simp only [pick, List.mem_singleton] at h; subst h; exact List.nil_sublist _
  | cons B g ih =>
    obtain ⟨m, t, v⟩ := B
    rw [← slots_split ls t]
    by_cases e : m = b
    · subst e
      obtain ⟨p, hp, A', hA, rfl⟩ := mem_pick_same.1 h
      exact (paths_sub hp).append (ih hA)
    · obtain rfl := kind_ne e
      rw [pick_other] at h
      exact (ih h).trans (List.sublist_append_right _ _)

theorem pick_length {b m : Bool} {g : List Block} {u : Nat} (good : Good fin m g ls u) {A : List Nat} (h : A ∈ pick b g ls u) :
    A.length = size b g := by
  induction g generalizing ls u m A with
  | nil => simp only [pick, List.mem_singleton] at h; subst h; rfl
  | cons B g ih =>
    obtain ⟨m', t, v⟩ := B
    obtain ⟨rfl, _, le, good⟩ := good
    simp only [size]
    by_cases e : m' = b
    · subst e
      obtain ⟨p, hp, A', hA, rfl⟩ := mem_pick_same.1 h
      rw [List.length_append, paths_length hp, ih good hA, if_pos rfl, List.length_take, Nat.min_eq_left le]
    · obtain rfl := kind_ne e
      rw [pick_other] at h
      rw [ih good h, if_neg e, Nat.zero_add]

theorem size_add {m : Bool} {g : List Block} {u : Nat} (good : Good fin m g ls u) : size true g + size false g = ls.length := by
  induction g generalizing ls u m with
  | nil => rw [good.1]; rfl
  | cons B g ih =>
    obtain ⟨m', t, v⟩ := B
    obtain ⟨_, _, le, good⟩ := good
    have := ih good
    rw [List.length_drop] at this
    cases m' <;> simp [size] <;> omega

/-- If a group begins with a block of the kind `b`, the sets for `b` begin with a slot of the first layer. -/
theorem pick_first {b : Bool} {g : List Block} {A₀ : List Arc} {u : Nat} (good : Good fin b g (A₀ :: ls) u) {A : List Nat}
    (h : A ∈ pick b g (A₀ :: ls) u) : ∃ a ∈ A₀, a.tail = u ∧ ∃ A', A = a.slot :: A' := by
  cases g with
  | nil => cases good.1
  | cons B g =>
    obtain ⟨m', t, v⟩ := B
    obtain ⟨rfl, pos, _, _⟩ := good
    obtain ⟨p, hp, A', _, rfl⟩ := mem_pick_same.1 h
    obtain ⟨t, rfl⟩ : ∃ s, t = s + 1 := ⟨t - 1, by omega⟩
    rw [List.take_succ_cons] at hp
    obtain ⟨a, ha, e, q, _, rfl⟩ := mem_paths_cons.1 hp
    exact ⟨a, ha, e, q ++ A', rfl⟩

/-- If it begins with a block of the other kind, no slot of the first layer is in these sets. -/
theorem pick_none (inc : Inc ls) {b : Bool} {g : List Block} {u : Nat} (good : Good fin (!b) g ls u) {A : List Nat}
    (h : A ∈ pick b g ls u) {A₀ : List Arc} {ls' : List (List Arc)} (e : ls = A₀ :: ls') {r : Nat} (hr : r ∈ A₀.map Arc.slot) :
    r ∉ A := by
  subst e
  cases g with
  | nil => cases good.1
  | cons B g =>
    obtain ⟨m', t, v⟩ := B
    obtain ⟨rfl, pos, _, _⟩ := good
    rw [pick_other] at h
    obtain ⟨t, rfl⟩ : ∃ s, t = s + 1 := ⟨t - 1, by omega⟩
    intro hA
    have in_rest : r ∈ slots ls' := by
      have := (pick_sub h).subset hA
      rw [List.drop_succ_cons] at this
      rw [← slots_split ls' t]; exact List.mem_append_right _ this
    exact inc.first hr in_rest

theorem good_length {b : Bool} {g : List Block} {u : Nat} (good : Good fin b g ls u) (h : g = []) : ls = [] := by
  subst h; exact good.1

/-- The first layer behind some layers. -/
theorem drop_cons {t : Nat} (h : t < ls.length) : ∃ A₀ rest, ls.drop t = A₀ :: rest ∧ ls[t]? = some A₀ :=
  ⟨ls[t], ls.drop (t + 1), List.drop_eq_getElem_cons h, List.getElem?_eq_getElem h⟩

/-- A slot is in one layer only. -/
theorem same_layer (inc : Inc ls) {i k r : Nat} {A B : List Arc} (hA : ls[i]? = some A) (hB : ls[k]? = some B)
    (rA : r ∈ A.map Arc.slot) (rB : r ∈ B.map Arc.slot) : i = k := by
  induction ls generalizing i k with
  | nil => simp at hA
  | cons A₀ ls ih =>
    have deep {n : Nat} {C : List Arc} (h : ls[n]? = some C) (hr : r ∈ C.map Arc.slot) : r ∈ slots ls := by
      obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hr
      exact List.mem_map_of_mem (List.mem_flatten_of_mem (List.mem_of_getElem? h) ha)
    cases i with
    | zero =>
      obtain rfl : A₀ = A := by simpa using hA
      cases k with
      | zero => rfl
      | succ k => exact absurd (deep (by simpa using hB) rB) (inc.first rA)
    | succ i =>
      cases k with
      | zero =>
        obtain rfl : A₀ = B := by simpa using hB
        exact absurd (deep (by simpa using hA) rA) (inc.first rB)
      | succ k =>
        have hA' : ls[i]? = some A := by simpa using hA
        have hB' : ls[k]? = some B := by simpa using hB
        exact congrArg (· + 1) (ih inc.tail hA' hB')

/-- The slot number `t` of a path is in layer `t`. -/
theorem paths_getElem {u v : Nat} {p : List Nat} (h : p ∈ paths ls u v) {t : Nat} {A : List Arc} (hA : ls[t]? = some A) :
    ∃ r ∈ A.map Arc.slot, p[t]? = some r := by
  induction ls generalizing u p t with
  | nil => simp at hA
  | cons A₀ ls ih =>
    obtain ⟨a, ha, _, q, hq, rfl⟩ := mem_paths_cons.1 h
    cases t with
    | zero =>
      obtain rfl : A₀ = A := by simpa using hA
      exact ⟨a.slot, List.mem_map_of_mem ha, rfl⟩
    | succ t => simpa using ih hq (by simpa using hA)

/-- One step of `pick_inj`: two groups that begin with a run, the second one with a longer run. -/
private theorem longer (inc : Inc ls) {b : Bool} {t v t' v' : Nat} {g g' : List Block} {u : Nat}
    (good : Good fin b ((b, t, v) :: g) ls u) (good' : Good fin b ((b, t', v') :: g') ls u) {A : List Nat}
    (h : A ∈ pick b ((b, t, v) :: g) ls u) (h' : A ∈ pick b ((b, t', v') :: g') ls u) : ¬ t < t' := by
  intro lt
  obtain ⟨_, _, le, rest⟩ := good
  obtain ⟨_, _, le', _⟩ := good'
  obtain ⟨p, hp, A₁, hA, rfl⟩ := mem_pick_same.1 h
  obtain ⟨p', hp', A₂, _, e⟩ := mem_pick_same.1 h'
  obtain ⟨A₀, more, drop, at_t⟩ := drop_cons (Nat.lt_of_lt_of_le lt le')
  obtain ⟨r, hr, pr⟩ := paths_getElem hp' (t := t) (A := A₀) (by rw [List.getElem?_take, if_pos lt]; exact at_t)
  have none := pick_none (inc.drop t) rest hA drop hr
  have len : p.length = t := by rw [paths_length hp, List.length_take, Nat.min_eq_left le]
  have len' : p'.length = t' := by rw [paths_length hp', List.length_take, Nat.min_eq_left le']
  have : (p ++ A₁)[t]? = some r := by
    rw [e, List.getElem?_append_left (by omega)]; exact pr
  rw [List.getElem?_append_right (by omega), len, Nat.sub_self] at this
  exact none (List.mem_of_getElem? this)

/-- **A set of arcs fills the runs of one group only**, and the gaps of one group only. -/
theorem pick_inj (inc : Inc ls) {b : Bool} {g g' : List Block} {m m' : Bool} {u : Nat} (good : Good fin m g ls u)
    (good' : Good fin m' g' ls u) {A : List Nat} (h : A ∈ pick b g ls u) (h' : A ∈ pick b g' ls u) : g = g' := by
  -- by the number of layers
  generalize hn : ls.length = n
  induction n using Nat.strongRecOn generalizing ls g g' m m' u A with
  | ind n ih =>
  cases g with
  | nil =>
    obtain ⟨rfl, _⟩ := good
    cases g' with
    | nil => rfl
    | cons B g' => obtain ⟨_, _, _⟩ := B; obtain ⟨_, pos, le, _⟩ := good'; simp at le; omega
  | cons B g =>
  obtain ⟨m₁, t, v⟩ := B
  obtain ⟨e₁, pos, le, rest⟩ := id good
  obtain rfl := e₁
  cases g' with
  | nil => obtain ⟨rfl, _⟩ := good'; simp at le; omega
  | cons B' g' =>
  obtain ⟨m₂, t', v'⟩ := B'
  obtain ⟨e₂, pos', le', rest'⟩ := id good'
  obtain rfl := e₂
  obtain ⟨A₀, more, whole, _⟩ := drop_cons (ls := ls) (t := 0) (by omega)
  rw [List.drop_zero] at whole
  -- the kind of the first block
  have kinds {x y : Bool} {s s' w w' : Nat} {k k' : List Block} (gx : Good fin x ((x, s, w) :: k) ls u)
      (gy : Good fin y ((y, s', w') :: k') ls u) (hx : A ∈ pick b ((x, s, w) :: k) ls u) (hy : A ∈ pick b ((y, s', w') :: k') ls u)
      (ex : x = b) : y = b := by
    subst ex
    by_cases ey : y = x
    · exact ey
    · obtain rfl := kind_ne ey
      obtain ⟨a, ha, _, A', rfl⟩ := pick_first (whole ▸ gx) (whole ▸ hx)
      exact absurd List.mem_cons_self (pick_none inc gy hy whole (List.mem_map_of_mem ha))
  by_cases e : m₁ = b
  · obtain rfl := kinds good good' h h' e
    subst e
    obtain rfl : t = t' := by
      have := longer inc good good' h h'
      have := longer inc good' good h' h
      omega
    obtain ⟨p, hp, A₁, hA, rfl⟩ := mem_pick_same.1 h
    obtain ⟨p', hp', A₂, hA', e⟩ := mem_pick_same.1 h'
    obtain ⟨rfl, rfl⟩ := List.append_inj e ((paths_length hp).trans (paths_length hp').symm)
    obtain ⟨_, rfl⟩ := paths_ends (inc.take t) (fun e => by
      have := congrArg List.length e; rw [List.length_take, List.length_nil, Nat.min_eq_left le] at this; omega) hp hp'
    rw [ih _ (by rw [← hn]; have := List.length_drop (i := t) (l := ls); omega) (inc.drop t) rest rest' hA hA' rfl]
  · have e' : m₂ ≠ b := fun e' => e (kinds good' good h' h e')
    obtain rfl := kind_ne e
    obtain rfl := kind_ne e'
    rw [pick_other] at h h'
    rw [Bool.not_not] at rest rest'
    -- the first slot tells where the next run begins
    have begin {s w : Nat} {k : List Block} (hs : s ≤ ls.length) (gk : Good fin b k (ls.drop s) w)
        (hk : A ∈ pick b k (ls.drop s) w) :
        (A = [] ∧ k = [] ∧ s = ls.length ∧ w = fin) ∨
          ∃ B, ls[s]? = some B ∧ ∃ a ∈ B, a.tail = w ∧ ∃ A', A = a.slot :: A' := by
      by_cases lt : s < ls.length
      · obtain ⟨B, r, hB, at_s⟩ := drop_cons lt
        exact .inr ⟨B, at_s, pick_first (hB ▸ gk) (hB ▸ hk)⟩
      · have e : s = ls.length := by omega
        cases k with
        | nil => simp only [pick, List.mem_singleton] at hk; exact .inl ⟨hk, rfl, e, gk.2⟩
        | cons B k => obtain ⟨_, _, _⟩ := B; obtain ⟨_, p, l, _⟩ := gk; rw [List.length_drop] at l; omega
    rcases begin le rest h with ⟨rfl, rfl, rfl, rfl⟩ | ⟨B, hB, a, ha, rfl, A', rfl⟩
    · rcases begin le' rest' h' with ⟨_, rfl, rfl, rfl⟩ | ⟨_, _, _, _, _, _, e⟩
      · rfl
      · cases e
    · rcases begin le' rest' h' with ⟨e, _⟩ | ⟨B', hB', a', ha', rfl, A'', e⟩
      · cases e
      · obtain ⟨es, rfl⟩ := List.cons.inj e
        obtain rfl := same_layer inc hB hB' (List.mem_map_of_mem ha) (es ▸ List.mem_map_of_mem ha')
        obtain rfl : B = B' := by rw [hB] at hB'; exact Option.some.inj hB'
        have incB : (B.map Arc.slot).Pairwise (· < ·) := by
          obtain ⟨C, r, hC, at_t⟩ := drop_cons (ls := ls) (t := t) (by have := (List.getElem?_eq_some_iff.1 hB).1; omega)
          obtain rfl : B = C := by rw [hB] at at_t; exact Option.some.inj at_t
          have := inc.drop t; rw [hC] at this; exact this.head
        obtain rfl := arc_eq incB ha ha' es
        rw [ih _ (by rw [← hn]; have := List.length_drop (i := t) (l := ls); omega) (inc.drop t) rest rest' h h' rfl]

theorem pick_nodup (inc : Inc ls) {b m : Bool} {g : List Block} {u : Nat} (good : Good fin m g ls u) : (pick b g ls u).Nodup := by
  induction g generalizing ls u m with
  | nil => simp [pick]
  | cons B g ih =>
    obtain ⟨m', t, v⟩ := B
    obtain ⟨_, _, le, rest⟩ := good
    have more := ih (inc.drop t) rest
    simp only [pick]
    split
    · refine List.pairwise_flatMap.2 ⟨fun p _ => nodup_map_cons more p, ?_⟩
      refine (paths_nodup (inc.take t) u v).imp_of_mem fun {p q} hp hq ne x hx y hy e => ne ?_
      obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx
      obtain ⟨_, _, rfl⟩ := List.mem_map.1 hy
      exact (List.append_inj e ((paths_length hp).trans (paths_length hq).symm)).1
    · exact more

/-! ## What the sets flip -/

/-- What some slots flip together. -/
def turnOf (name : Nat → Nat) : List Nat → Nat
  | [] => 0
  | r :: A => name r ^^^ turnOf name A

/-- What the sets for the blocks of the kind `b` flip. -/
def turn (pot : Nat → Nat) (b : Bool) : List Block → Nat → Nat
  | [], _ => 0
  | (m, _, v) :: g, u => (if m = b then pot u ^^^ pot v else 0) ^^^ turn pot b g v

theorem turnOf_append (name : Nat → Nat) (A B : List Nat) : turnOf name (A ++ B) = turnOf name A ^^^ turnOf name B := by
  induction A with
  | nil => exact (Nat.zero_xor _).symm
  | cons r A ih => rw [List.cons_append, turnOf, turnOf, ih, Nat.xor_assoc]

theorem paths_turn {name pot : Nat → Nat} (arcs : ∀ A ∈ ls, ∀ a ∈ A, name a.slot = pot a.tail ^^^ pot a.head) {u v : Nat}
    {p : List Nat} (h : p ∈ paths ls u v) : turnOf name p = pot u ^^^ pot v := by
  induction ls generalizing u p with
  | nil =>
    simp only [paths] at h; split at h
    · next e => simp only [List.mem_singleton] at h; subst h; subst e; exact (Nat.xor_self _).symm
    · cases h
  | cons A ls ih =>
    obtain ⟨a, ha, rfl, q, hq, rfl⟩ := mem_paths_cons.1 h
    show name a.slot ^^^ _ = _
    rw [ih (fun B hB => arcs B (List.mem_cons_of_mem _ hB)) hq, arcs A List.mem_cons_self a ha, Trellis.xor_mid]

theorem pick_turn {name pot : Nat → Nat} (arcs : ∀ A ∈ ls, ∀ a ∈ A, name a.slot = pot a.tail ^^^ pot a.head) {b : Bool}
    {g : List Block} {u : Nat} {A : List Nat} (h : A ∈ pick b g ls u) : turnOf name A = turn pot b g u := by
  induction g generalizing ls u A with
  | nil => simp only [pick, List.mem_singleton] at h; subst h; rfl
  | cons B g ih =>
    obtain ⟨m, t, v⟩ := B
    have rest {A' : List Nat} := ih (ls := ls.drop t) (u := v) (A := A') (fun B hB => arcs B (List.mem_of_mem_drop hB))
    by_cases e : m = b
    · subst e
      obtain ⟨p, hp, A', hA, rfl⟩ := mem_pick_same.1 h
      rw [turnOf_append, rest hA, paths_turn (fun B hB => arcs B (List.mem_of_mem_take hB)) hp, turn, if_pos rfl]
    · obtain rfl := kind_ne e
      rw [pick_other] at h
      rw [rest h, turn, if_neg e, Nat.zero_xor]

/-- Together the runs and the gaps flip what the whole path flips. -/
theorem turn_both (pot : Nat → Nat) {g : List Block} {m : Bool} {u : Nat} (good : Good fin m g ls u) :
    turn pot false g u = turn pot true g u ^^^ (pot u ^^^ pot fin) := by
  induction g generalizing ls u m with
  | nil => rw [good.2]; simp [turn]
  | cons B g ih =>
    obtain ⟨m', t, v⟩ := B
    obtain ⟨_, _, _, rest⟩ := good
    simp only [turn, ih rest]
    cases m'
    · simp only [if_true, if_neg (by simp : ¬ (false = true)), Nat.zero_xor]
      rw [← Nat.xor_assoc, Nat.xor_comm _ (turn pot true g v), Nat.xor_assoc, Trellis.xor_mid]
    · simp only [if_true, if_neg (by simp : ¬ (true = false)), Nat.zero_xor]
      have h : (pot u ^^^ pot v) ^^^ turn pot true g v ^^^ (pot u ^^^ pot fin)
          = turn pot true g v ^^^ ((pot v ^^^ pot u) ^^^ (pot u ^^^ pot fin)) := by
        rw [Nat.xor_comm (pot u ^^^ pot v), Nat.xor_assoc, Nat.xor_comm (pot u) (pot v)]
      rw [h, Trellis.xor_mid]

end Paths
end LerProof
