import DecoderProof.Graph
/-!
# Matchings without trees and blossoms

Edmonds' algorithm for matchings of minimum weight, in a form whose proof needs neither alternating trees nor nested blossoms.  There are
`k` nodes.  `c u v` says how far the pair `u, v` is away from being *tight*, and `h u v` is the common height of `u` and `v`: how much the
sets that contain both have been raised.  A *row* is a matching that leaves out some nodes, uses only tight pairs, and leaves no set more than
once.  Each node `u` that has been reached from outside has a row `P u` of its own, which leaves out `u`.

This file is about one step: a tight pair `a, b` between two nodes that have been reached gives rows to the nodes around the odd cycle that it
closes, and each row, old or new, leaves the new blossom exactly once (`Cycle.next`, `Cycle.close`).
-/
namespace DecoderProof.Rows

abbrev Map (k : Nat) := Fin k → Fin k
abbrev Table (k : Nat) := Fin k → Fin k → Nat

variable {k : Nat}

/-- Each node is in the list once.  Lean 4.29 does not have this. -/
theorem nodup_finRange (k : Nat) : (List.finRange k).Nodup := List.pairwise_iff_getElem.2 fun i j _ _ lt e => by
  simp at e; omega

/-! ## Parity -/

theorem even_of_pairs {f : Map k} (ff : ∀ v, f (f v) = v) : ∀ (n : Nat) (l : List (Fin k)), l.length = n → l.Nodup → (∀ v ∈ l, f v ∈ l) →
    (∀ v ∈ l, f v ≠ v) → n % 2 = 0 := by
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    intro l len nodup closed moved
    match l, len with
    | [], len => simp at len; omega
    | x :: t, len =>
      have ⟨new, nd⟩ := List.nodup_cons.1 nodup
      have m : f x ∈ t := by
        rcases List.mem_cons.1 (closed x (.head _)) with e | m
        · exact absurd e (moved x (.head _))
        · exact m
      have l2 := List.length_erase_of_mem m
      have pos := List.length_pos_of_mem m
      simp only [List.length_cons] at len
      have := ih (n - 2) (by omega) (t.erase (f x)) (by omega) (nd.erase _) (fun v i => by
        have i := (nd.mem_erase_iff).1 i
        refine (nd.mem_erase_iff).2 ⟨fun e => ?_, ?_⟩
        · have : v = x := by rw [← ff v, e, ff]
          exact new (this ▸ i.2)
        · rcases List.mem_cons.1 (closed v (.tail _ i.2)) with e | m
          · exact absurd (by rw [← e, ff]) i.1
          · exact m) fun v i => moved v (.tail _ (List.mem_of_mem_erase i))
      omega

/-- A set cannot be matched completely, and also so that just one node is left out. -/
theorem parity {f g : Map k} (ff : ∀ v, f (f v) = v) (gg : ∀ v, g (g v) = v) (Z : Fin k → Prop) (fZ : ∀ v, Z v → Z (f v)) (gZ : ∀ v, Z v → Z (g v))
    (all : ∀ v, Z v → f v ≠ v) {b : Fin k} (hb : Z b) (one : ∀ v, Z v → (g v = v ↔ v = b)) : False := by
  classical
  let l := (List.finRange k).filter fun v => decide (Z v)
  have mem (v : Fin k) : v ∈ l ↔ Z v := by simp [l]
  have nd : l.Nodup := (nodup_finRange k).filter _
  have e := even_of_pairs ff _ l rfl nd (fun v i => (mem _).2 (fZ v ((mem v).1 i))) fun v i => all v ((mem v).1 i)
  have o := even_of_pairs gg _ (l.erase b) rfl (nd.erase _) (fun v i => by
    have i := (nd.mem_erase_iff).1 i
    have z := (mem v).1 i.2
    refine (nd.mem_erase_iff).2 ⟨fun e => i.1 ?_, (mem _).2 (gZ v z)⟩
    have : g b = b := (one b hb).2 rfl
    rw [← gg v, e, this]) fun v i => by
      have i := (nd.mem_erase_iff).1 i
      exact fun e => i.1 ((one v ((mem v).1 i.2)).1 e)
  have m := (mem b).2 hb
  have := List.length_erase_of_mem m
  have := List.length_pos_of_mem m
  omega

/-! ## Heights and rows -/

/-- Heights: two nodes are in one blossom if they have a common height. -/
structure Heights (h : Table k) : Prop where
  sym : ∀ u v, h u v = h v u
  own : ∀ v, 0 < h v v
  ultra : ∀ u v w, u ≠ w → min (h u v) (h v w) ≤ h u w

namespace Heights
variable {h : Table k} (H : Heights h)
include H
theorem comm {u v : Fin k} (a : 0 < h u v) : 0 < h v u := H.sym u v ▸ a
theorem trans {u v w : Fin k} (a : 0 < h u v) (b : 0 < h v w) : 0 < h u w := by
  by_cases e : u = w
  · subst e; exact H.own u
  · have := H.ultra u v w e; omega
end Heights

/-- The height that a node has in common with its partner. -/
def held (h : Table k) (f : Map k) (v : Fin k) : Nat := if f v = v then 0 else h v (f v)

theorem held_congr {h : Table k} {f g : Map k} {x : Fin k} (e : f x = g x) : held h f x = held h g x := by unfold held; rw [e]
theorem held_own {h : Table k} {f : Map k} {x : Fin k} (e : f x = x) : held h f x = 0 := if_pos e

/-- A matching that leaves out the nodes `out`, uses only tight pairs, and leaves each blossom at most once. -/
structure Row (c h : Table k) (f : Map k) (out : Fin k → Prop) : Prop where
  twice : ∀ v, f (f v) = v
  left : ∀ v, f v = v ↔ out v
  tight : ∀ v, c v (f v) = 0
  once : ∀ v w, v ≠ w → h v w ≤ max (held h f v) (held h f w)

/-- The same only inside of the blossom of `v`, where `v` is left out. -/
structure Within (c h : Table k) (f : Map k) (v : Fin k) : Prop where
  own : f v = v
  stays : ∀ x, 0 < h v x → 0 < h v (f x)
  twice : ∀ x, 0 < h v x → f (f x) = x
  moved : ∀ x, 0 < h v x → x ≠ v → f x ≠ x
  tight : ∀ x, 0 < h v x → c x (f x) = 0
  once : ∀ x y, 0 < h v x → 0 < h v y → x ≠ y → h x y ≤ max (held h f x) (held h f y)

theorem Within.congr {c h : Table k} {f g : Map k} {v : Fin k} (H : Heights h) (W : Within c h f v) (e : ∀ x, 0 < h v x → g x = f x) :
    Within c h g v := by
  have stays := W.stays
  refine ⟨(e v (H.own v)).trans W.own, fun x p => by rw [e x p]; exact stays x p, fun x p => by rw [e x p, e _ (stays x p)]; exact W.twice x p,
    fun x p => by rw [e x p]; exact W.moved x p, fun x p => by rw [e x p]; exact W.tight x p, fun x y p q => ?_⟩
  unfold held; rw [e x p, e y q]; exact W.once x y p q

/-! ## Rows from two others -/

/-- **A row from two others.**  `f` leaves out `a`.  In a union `Z` of blossoms, `g` leaves out only `b`.  The pair `a, b` is tight, and `f` leaves
`Z` for the blossom of `e` only.  In this blossom, `p` leaves out only `v`.  Then there is a row that leaves out `v` in place of `a`. -/
theorem glue_row {c h : Table k} (H : Heights h) (sym : ∀ u v, c u v = c v u) {f g p : Map k} {a b e v : Fin k} {F Z : Fin k → Prop} [DecidablePred Z]
    (A : Row c h f fun x => x = a ∨ F x) (aF : ¬ F a) (tight : c a b = 0) (zb : Z b) (za : ¬ Z a) (whole : ∀ x y, Z x → 0 < h x y → Z y) (zF : ∀ x, Z x → ¬ F x)
    (gZ : ∀ x, Z x → Z (g x)) (own : g b = b) (gg : ∀ x, Z x → g (g x) = x) (gm : ∀ x, Z x → x ≠ b → g x ≠ x) (gt : ∀ x, Z x → c x (g x) = 0)
    (gone : ∀ x y, Z x → Z y → x ≠ y → h x y ≤ max (held h g x) (held h g y))
    (o : ¬ Z e) (i : Z (f e)) (only : ∀ x, ¬ Z x → Z (f x) → x = e) (eF : ∀ x, 0 < h e x → ¬ F x) (ea : ¬ 0 < h e a)
    (W : Within c h p v) (hv : 0 < h e v) 
    {n : Map k} (val : ∀ x, n x = if 0 < h e x then p x else if x = a then b else if x = b then a else if Z x then g x else f x) :
    Row c h n fun x => x = v ∨ F x := by
  have to {x : Fin k} (hx : 0 < h e x) : 0 < h v x := H.trans (H.comm hv) hx
  have fr {x : Fin k} (hx : 0 < h v x) : 0 < h e x := H.trans hv hx
  have aa : f a = a := (A.left a).2 (.inl rfl)
  have ins {x : Fin k} (zx : Z x) : ¬ 0 < h e x := fun q => o (whole x e zx (H.comm q))
  have at_e : held h f e = 0 := by
    unfold held; split
    · rfl
    · exact Nat.eq_zero_of_not_pos fun q => ins i q
  -- outside of `Z` and of the blossom of `e`, `f` stays there
  have out {x : Fin k} (zx : ¬ Z x) (ex : ¬ 0 < h e x) : ¬ Z (f x) ∧ ¬ 0 < h e (f x) := by
    refine ⟨fun z => ex (only x zx z ▸ H.own e), fun q => ?_⟩
    have t := A.twice x
    by_cases same : f x = e
    · rw [same] at t; exact zx (t ▸ i)
    · have := A.once e (f x) (Ne.symm same)
      have : held h f (f x) = 0 := by
        unfold held; rw [t]; split
        · rfl
        · exact Nat.eq_zero_of_not_pos fun p => ex (H.trans q p)
      omega
  have nb : ¬ 0 < h e b := ins zb
  have ne : a ≠ b := fun q => za (q ▸ zb)
  refine ⟨fun x => ?_, fun x => ?_, fun x => ?_, fun x y nxy => ?_⟩
  · have := W.stays x; have := W.twice x; have := A.twice x; have := gg x; have := gZ x
    have := @out x
    simp only [val]; grind
  · have := W.moved x; have := W.own; have := A.left x; have := gm x; have := zF x; have := eF x
    simp only [val]; grind
  · have := W.tight x; have := A.tight x; have := gt x; have := sym a b
    simp only [val]; grind
  · by_cases p' : 0 < h x y
    · by_cases q : 0 < h e x
      · have q' := H.trans q p'
        have := W.once x y (to q) (to q') nxy
        rw [held_congr ((val x).trans (if_pos q)), held_congr ((val y).trans (if_pos q'))]; exact this
      · have q' : ¬ 0 < h e y := fun z => q (H.trans z (H.comm p'))
        by_cases z : Z x
        · have z' := whole x y z p'
          have := gone x y z z' nxy
          have mono {x : Fin k} (z : Z x) (q : ¬ 0 < h e x) : held h g x ≤ held h n x := by
            by_cases xb : x = b
            · rw [xb, held_own own]; exact Nat.zero_le _
            · refine Nat.le_of_eq (held_congr ?_)
              rw [val, if_neg q, if_neg fun e : x = a => za (e ▸ z), if_neg xb, if_pos z]
          have := mono z q; have := mono z' q'; omega
        · have z' : ¬ Z y := fun z' => z (whole y x z' (H.comm p'))
          have := A.once x y nxy
          have mono {x : Fin k} (z : ¬ Z x) (q : ¬ 0 < h e x) : held h f x ≤ held h n x := by
            by_cases xa : x = a
            · rw [xa, held_own aa]; exact Nat.zero_le _
            · refine Nat.le_of_eq (held_congr ?_)
              rw [val, if_neg q, if_neg xa, if_neg fun e : x = b => z (e ▸ zb), if_neg z]
          have := mono z q; have := mono z' q'; omega
    · omega

/-- What is known in a search from the free node `r`.  `m v` is 0 if `v` is not reached, 1 for an inner node, and for an outer node the number of
its blossom.  `M` is the matching at the start of the search. -/
structure Stage (c h : Table k) (P : Fin k → Map k) (m : Fin k → Nat) (M : Map k) (r : Fin k) : Prop where
  heights : Heights h
  sym : ∀ u v, c u v = c v u
  mark : ∀ u v, 0 < h u v → m u = m v
  within : ∀ v, Within c h (P v) v
  root : 2 ≤ m r
  free : ∀ v, M v = v → v ≠ r → m v = 0
  alone : ∀ v, M v = v → v ≠ r → ∀ w, 0 < h v w → w = v
  row : ∀ u, 2 ≤ m u → Row c h (P u) fun v => v = u ∨ (v ≠ r ∧ M v = v)
  /-- An outer blossom is left at most once, and not at all if the node that is left out is in it. -/
  leave : ∀ u, 2 ≤ m u → ∀ v w, 2 ≤ m v → m v = m w → v ≠ w → (P u v = v ∨ m (P u v) ≠ m v) → (P u w = w ∨ m (P u w) ≠ m v) → False
  outer : ∀ u, 2 ≤ m u → ∀ v, 2 ≤ m v → m (P u v) = m v ∨ m (P u v) = 1
  inner : ∀ u, 2 ≤ m u → ∀ v, m v = 1 → 0 < h v (P u v) ∨ 2 ≤ m (P u v)
  other : ∀ u, 2 ≤ m u → ∀ v, m v = 0 → P u v = M v
  /-- The partner of an inner blossom is in one of only two outer ones. -/
  two : ∀ a, m a = 1 → ∃ p q, ∀ u, 2 ≤ m u → ∀ x, 0 < h a x → h a (P u x) = 0 → m (P u x) = p ∨ m (P u x) = q

variable {c h : Table k} {P : Fin k → Map k} {m : Fin k → Nat} {M : Map k} {r : Fin k}

namespace Stage
variable (S : Stage c h P m M r)
include S

/-- Each inner blossom has a partner outside. -/
theorem exit {u a : Fin k} (hu : 2 ≤ m u) (ha : m a = 1) : ∃ x, 0 < h a x ∧ h a (P u x) = 0 := by
  refine Classical.byContradiction fun no => ?_
  have R := S.row u hu
  have W := S.within a
  refine parity (f := P u) (g := fun x => if 0 < h a x then P a x else x) R.twice (fun v => ?_) (fun x => 0 < h a x) (fun v hv => ?_) (fun v hv => ?_)
    (fun v hv e => ?_) (b := a) (S.heights.own a) fun v hv => ?_
  · have := W.stays v; have := W.twice v; grind
  · exact Classical.byContradiction fun z => no ⟨v, hv, by omega⟩
  · have := W.stays v; grind
  · have := S.mark a v hv
    rcases (R.left v).1 e with e | e
    · subst e; omega
    · have := S.free v e.2 e.1; omega
  · have := W.moved v hv; have := W.own; grind

/-- Two ways out of an inner blossom are one. -/
theorem exit_one {u a x y : Fin k} (hu : 2 ≤ m u) (hx : 0 < h a x) (hy : 0 < h a y) (ox : h a (P u x) = 0) (oy : h a (P u y) = 0) : x = y := by
  refine Classical.byContradiction fun ne => ?_
  have H := S.heights
  have := (S.row u hu).once x y ne
  have xy := H.trans (H.comm hx) hy
  have e1 : h x (P u x) = 0 := Nat.eq_zero_of_not_pos fun p => by have := H.trans hx p; omega
  have e2 : h y (P u y) = 0 := Nat.eq_zero_of_not_pos fun p => by have := H.trans hy p; omega
  unfold held at this; grind

end Stage


/-! ## The odd cycle that a tight pair closes -/

/-- The row that leaves out a node of the cycle, before the blossom of this node is looked at: the pair `a, b`, inside of `Z` the row of `b`,
and outside that of `a`. -/
def glue (P : Fin k → Map k) (a b : Fin k) (Z : Fin k → Prop) [DecidablePred Z] : Map k := fun x =>
  if x = a then b else if x = b then a else if Z x then P b x else P a x

/-- The rows of the nodes in the blossom of `e`. -/
def spread (h : Table k) (P : Fin k → Map k) (e : Fin k) (g : Map k) : Fin k → Map k := fun v x =>
  if 0 < h e v ∧ ¬ 0 < h e x then g x else P v x

theorem spread_val {h : Table k} {P P' : Fin k → Map k} {a b e v : Fin k} {Z : Fin k → Prop} [DecidablePred Z] (old : P' v = P v) (hv : 0 < h e v) :
    spread h P' e (glue P a b Z) v =
      fun x => if 0 < h e x then P v x else if x = a then b else if x = b then a else if Z x then P b x else P a x := by
  funext x; unfold spread glue; rw [old]; by_cases q : 0 < h e x <;> simp [q, hv]

/-- A row of a node on the cycle.  `Z` is the part of the cycle that is known. -/
structure Fresh (c h : Table k) (M : Map k) (r : Fin k) (f : Map k) (a b : Fin k) (Z : Fin k → Prop) (g : Map k) (v : Fin k) : Prop where
  row : Row c h g fun x => x = v ∨ (x ≠ r ∧ M x = x)
  beyond : ∀ x, ¬ Z x → x ≠ a → g x = f x
  over : g a = b
  inside : ∀ x, Z x → x ≠ v → Z (g x) ∨ g x = a ∨ g x = f x

/-- The pair `a, b` is tight and joins two outer blossoms.  `Z` is the part of the cycle from `b` on that is known, and `P'` are the rows. -/
structure Cycle (c h : Table k) (P : Fin k → Map k) (m : Fin k → Nat) (M : Map k) (r a b : Fin k) (Z : Fin k → Prop) (P' : Fin k → Map k) : Prop where
  first : 2 ≤ m a
  second : 2 ≤ m b
  apart : m a ≠ m b
  tight : c a b = 0
  has : Z b
  reached : ∀ x, Z x → m x ≠ 0
  outer : ∀ x y, Z x → 2 ≤ m x → m x = m y → Z y
  whole : ∀ x y, Z x → 0 < h x y → Z y
  back : ∀ x, Z x → Z (P b x)
  /-- Each row leaves this part at most once. -/
  leave : ∀ u, 2 ≤ m u → ∀ x y, Z x → Z y → x ≠ y → (P u x = x ∨ ¬ Z (P u x)) → (P u y = y ∨ ¬ Z (P u y)) → False
  inner : ∀ u, 2 ≤ m u → ∀ x, Z x → m x = 1 → Z (P u x)
  old : ∀ v, ¬ (Z v ∧ m v = 1) → P' v = P v
  new : ∀ v, Z v → m v = 1 → Fresh c h M r (P a) a b Z (P' v) v
  within : ∀ v, Within c h (P' v) v

namespace Cycle
variable {a b : Fin k} {Z : Fin k → Prop} {P' : Fin k → Map k}

/-- At the start, the part is the blossom of `b`. -/
theorem start (S : Stage c h P m M r) (first : 2 ≤ m a) (second : 2 ≤ m b) (apart : m a ≠ m b) (tight : c a b = 0) :
    Cycle c h P m M r a b (fun x => m x = m b) P := by
  have S' := S.leave
  refine ⟨first, second, apart, tight, rfl, by grind, by grind, fun x y e p => by have := S.mark x y p; grind, fun x e => ?_, ?_, by grind,
    fun _ _ => rfl, by grind, S.within⟩
  · refine Classical.byContradiction fun no => ?_
    have own : P b b = b := ((S.row b second).left b).2 (.inl rfl)
    by_cases x = b
    · grind
    · exact S' b second x b (by omega) e ‹_› (.inr (by omega)) (.inl own)
  · intro u hu x y zx zy ne ex ey
    exact S' u hu x y (by omega) (by omega) ne (by grind) (by grind)

/-- The row of `a` leaves this part. -/
theorem exit (S : Stage c h P m M r) (C : Cycle c h P m M r a b Z P') (lacks : ¬ Z a) : ∃ e, ¬ Z e ∧ Z (P a e) := by
  refine Classical.byContradiction fun no => ?_
  have A := S.row a C.first
  have B := S.row b C.second
  refine parity A.twice B.twice Z (fun v z => ?_) C.back (fun v z e => ?_) C.has fun v z => ?_
  · refine Classical.byContradiction fun n => no ⟨P a v, n, ?_⟩
    rw [A.twice]; exact z
  · rcases (A.left v).1 e with e | e
    · subst e; exact lacks z
    · exact C.reached v z (S.free v e.2 e.1)
  · rw [B.left v]
    refine ⟨fun e => ?_, .inl⟩
    rcases e with e | e
    · exact e
    · exact absurd (S.free v e.2 e.1) (C.reached v z)

theorem exit_one (S : Stage c h P m M r) (C : Cycle c h P m M r a b Z P') {e e' : Fin k} (o : ¬ Z e) (i : Z (P a e)) (o' : ¬ Z e') (i' : Z (P a e')) :
    e = e' := by
  have A := (S.row a C.first).twice
  have := C.leave a C.first (P a e) (P a e') i i'
  grind

/-- It leaves this part for an inner blossom. -/
theorem exit_inner (S : Stage c h P m M r) (C : Cycle c h P m M r a b Z P') {e : Fin k} (o : ¬ Z e) (i : Z (P a e)) : m e = 1 := by
  have A := (S.row a C.first).twice
  have back : P a (P a e) = e := A e
  rcases Nat.lt_or_ge (m (P a e)) 2 with l | l
  · have := C.reached _ i
    have := C.inner a C.first (P a e) i (by omega)
    rw [back] at this; exact absurd this o
  · rcases S.outer a C.first (P a e) l with s | s
    · rw [back] at s; exact absurd (C.outer _ _ i l s.symm) o
    · rwa [back] at s


/-! ### One more pair of blossoms on the cycle -/

section
variable (S : Stage c h P m M r) (C : Cycle c h P m M r a b Z P') {e : Fin k} (o : ¬ Z e) (i : Z (P a e)) (lacks : ¬ Z a)
  {d : Fin k} (od : ¬ (Z d ∨ 0 < h e d)) (id : Z (P b d) ∨ 0 < h e (P b d))
include S C o i

/-- The nodes in the blossom of `e` are not in the part, are inner nodes, and none of them is free. -/
theorem in_blossom {x : Fin k} (hx : 0 < h e x) : ¬ Z x ∧ m x = 1 := by
  have := C.exit_inner S o i
  have := S.mark e x hx
  exact ⟨fun z => o (C.whole x e z (S.heights.comm hx)), by omega⟩

/-- The row of `a` leaves the blossom of `e` only at `e`. -/
theorem at_exit : 2 ≤ m (P a e) ∧ h e (P a e) = 0 := by
  have me := C.exit_inner S o i
  have no : ¬ 0 < h e (P a e) := fun p => (C.in_blossom S o i p).1 i
  rcases S.inner a C.first e me with p | p
  · exact absurd p no
  · exact ⟨p, by omega⟩

include lacks in
/-- **A node in the blossom of `e` has a row now.**  It is tight, and leaves no blossom twice. -/
theorem fresh [DecidablePred Z] {v : Fin k} (hv : 0 < h e v) : Row c h (spread h P' e (glue P a b Z) v) fun x => x = v ∨ (x ≠ r ∧ M x = x) := by
  have B := S.row b C.second
  have In {x : Fin k} (hx : 0 < h e x) := C.in_blossom S o i hx
  have bb : P b b = b := (B.left b).2 (.inl rfl)
  have free {x : Fin k} (hx : m x ≠ 0) (F : x ≠ r ∧ M x = x) : False := hx (S.free x F.2 F.1)
  have a2 := C.first
  exact glue_row S.heights S.sym (S.row a C.first) (free (by omega)) C.tight C.has lacks C.whole (fun x z => free (C.reached x z)) C.back bb (fun x _ => B.twice x)
    (fun x z xb q => ((B.left x).1 q).elim xb (free (C.reached x z))) (fun x _ => B.tight x) (fun x y _ _ => B.once x y) o i
    (fun x zx z => C.exit_one S zx z o i) (fun x hx => free (by have := (In hx).2; omega)) (fun q => by have := (In q).2; omega) (S.within v) hv
    (congrFun (spread_val (C.old v fun q => (In hv).1 q.1) hv))

include od id
/-- And the row of `b` leaves it for the blossom of `d`. -/
theorem at_next : 0 < h e (P b d) ∧ P b (P b d) = d ∧ 2 ≤ m d := by
  have back : P b (P b d) = d := (S.row b C.second).twice d
  have p : 0 < h e (P b d) := by
    rcases id with z | p
    · exact absurd (.inl (back ▸ C.back _ z)) od
    · exact p
  refine ⟨p, back, ?_⟩
  rcases S.inner b C.second (P b d) (C.in_blossom S o i p).2 with q | q
  · rw [back] at q; exact absurd (.inr (S.heights.trans p q)) od
  · rwa [back] at q

/-- The blossom of `e` has all its partners on the cycle. -/
theorem partner {u x : Fin k} (hu : 2 ≤ m u) (hx : 0 < h e x) : Z (P u x) ∨ 0 < h e (P u x) ∨ m (P u x) = m d := by
  obtain ⟨p, q, all⟩ := S.two e (C.exit_inner S o i)
  obtain ⟨x2, x0⟩ := C.at_exit S o i
  obtain ⟨dp, dd, d2⟩ := C.at_next S o i od id
  have one := all a C.first e (S.heights.own e) x0
  have two := all b C.second (P b d) dp (by rw [dd]; omega)
  rw [dd] at two
  have ne : m (P a e) ≠ m d := fun s => od (.inl (C.outer _ _ i x2 s))
  by_cases z : 0 < h e (P u x)
  · exact .inr (.inl z)
  · have := all u hu x hx (by omega)
    have : m (P u x) = m (P a e) ∨ m (P u x) = m d := by omega
    rcases this with s | s
    · exact .inl (C.outer _ _ i x2 s.symm)
    · exact .inr (.inr s)

/-- **Each row leaves the longer part at most once.** -/
theorem leave_next {u : Fin k} (hu : 2 ≤ m u) {x y : Fin k} (hx : Z x ∨ 0 < h e x ∨ m x = m d) (hy : Z y ∨ 0 < h e y ∨ m y = m d) (ne : x ≠ y)
    (ex : P u x = x ∨ ¬ (Z (P u x) ∨ 0 < h e (P u x) ∨ m (P u x) = m d)) (ey : P u y = y ∨ ¬ (Z (P u y) ∨ 0 < h e (P u y) ∨ m (P u y) = m d)) :
    False := by
  have R := S.row u hu
  have d2 := (C.at_next S o i od id).2.2
  have moved {x : Fin k} (hx : 0 < h e x) : P u x ≠ x := fun q => by
    have := (C.in_blossom S o i hx).2
    rcases (R.left x).1 q with q | q
    · subst q; omega
    · have := S.free x q.2 q.1; omega
  have not {x : Fin k} (hx : 0 < h e x) : ¬ (P u x = x ∨ ¬ (Z (P u x) ∨ 0 < h e (P u x) ∨ m (P u x) = m d)) := fun q =>
    q.elim (moved hx) fun q => q (C.partner S o i od id hu hx)
  obtain ⟨t, ht, out⟩ := S.exit hu (C.exit_inner S o i)
  have back : P u (P u t) = t := R.twice t
  have tz := (C.in_blossom S o i ht).1
  have tm := (C.in_blossom S o i ht).2
  have L := C.leave u hu
  have K := S.leave u hu
  -- `x` and `y` are not in the blossom of `e`, whose partner is the only way out of `Z` or out of the blossom of `d`
  have hx : Z x ∨ m x = m d := hx.elim .inl fun q => q.elim (fun q => absurd ex (not q)) .inr
  have hy : Z y ∨ m y = m d := hy.elim .inl fun q => q.elim (fun q => absurd ey (not q)) .inr
  have away {x : Fin k} (ex : P u x = x ∨ ¬ (Z (P u x) ∨ 0 < h e (P u x) ∨ m (P u x) = m d)) : x ≠ P u t ∧ (P u x = x ∨ ¬ Z (P u x)) ∧
      (P u x = x ∨ m (P u x) ≠ m d) := by
    refine ⟨fun q => ?_, ex.imp_right fun q z => q (.inl z), ex.imp_right fun q z => q (.inr (.inr z))⟩
    subst q; rw [back] at ex
    rcases ex with q | q
    · exact moved ht q.symm
    · exact q (.inr (.inl ht))
  have ⟨ax, zx, mx⟩ := away ex
  have ⟨ay, zy, my⟩ := away ey
  have mt : m (P u (P u t)) ≠ m d := by rw [back]; omega
  rcases C.partner S o i od id hu ht with z | z | z
  · have tz' : ¬ Z (P u (P u t)) := by rwa [back]
    rcases hx with hx | hx
    · exact L x (P u t) hx z ax zx (.inr tz')
    · rcases hy with hy | hy
      · exact L y (P u t) hy z ay zy (.inr tz')
      · exact K x y (by omega) (by omega) ne (by rwa [hx]) (by rwa [hx])
  · omega
  · rcases hx with hx | hx
    · rcases hy with hy | hy
      · exact L x y hx hy ne zx zy
      · exact K y (P u t) (by omega) (by omega) ay (by rwa [hy]) (.inr (by rwa [hy]))
    · exact K x (P u t) (by omega) (by omega) ax (by rwa [hx]) (.inr (by rwa [hx]))

include lacks
/-- **The cycle grows** by the blossom of `e` and the one of `d`, and the nodes of the first one get their rows. -/
theorem next [DecidablePred Z] : Cycle c h P m M r a b (fun x => Z x ∨ 0 < h e x ∨ m x = m d) (spread h P' e (glue P a b Z)) := by
  have H := S.heights
  have A := S.row a C.first
  have B := S.row b C.second
  have me := C.exit_inner S o i
  obtain ⟨x2, x0⟩ := C.at_exit S o i
  obtain ⟨dp, dd, d2⟩ := C.at_next S o i od id
  have In {x : Fin k} (hx : 0 < h e x) := C.in_blossom S o i hx
  have a2 := C.first; have b2 := C.second
  refine ⟨C.first, C.second, C.apart, C.tight, .inl C.has, fun x => ?_, fun x y => ?_, fun x y => ?_, fun x => ?_, fun u hu x y => C.leave_next S o i od id hu,
    fun u hu x => ?_, fun v q => ?_, fun v z one => ?_, fun v => ?_⟩
  · have := C.reached x; have := @In x; grind
  · have := C.outer x y; have := @In x; grind
  · have := C.whole x y; have := S.mark x y; have tr := H.trans (u := e) (v := x) (w := y); grind
  · intro z
    rcases z with z | z | z
    · exact .inl (C.back x z)
    · exact C.partner S o i od id b2 z
    · rcases S.outer b b2 x (by omega) with q | q
      · exact .inr (.inr (q.trans z))
      · by_cases xd : x = d
        · subst xd; exact .inr (.inl dp)
        · have db := (In dp).2
          exact (S.leave b b2 x d (by omega) z xd (.inr (by omega)) (.inr (by omega))).elim
  · intro z one
    rcases z with z | z | z
    · exact .inl (C.inner u hu x z one)
    · exact C.partner S o i od id hu z
    · omega
  · have no : ¬ 0 < h e v := fun p => q ⟨.inr (.inl p), (In p).2⟩
    rw [show spread h P' e (glue P a b Z) v = P' v from by funext x; unfold spread; simp [no]]
    exact C.old v fun z => q ⟨.inl z.1, z.2⟩
  · by_cases p : 0 < h e v
    · have W : Within c h (P v) v := S.within v
      have na : ¬ 0 < h e a := fun q => by have := (In q).2; omega
      have val {x : Fin k} : spread h P' e (glue P a b Z) v x =
          if 0 < h e x then P v x else if x = a then b else if x = b then a else if Z x then P b x else P a x :=
        congrFun (spread_val (C.old v fun q => (In p).1 q.1) p) x
      refine ⟨C.fresh S o i lacks p, fun x z xa => ?_, by rw [val, if_neg na, if_pos rfl], fun x z xv => ?_⟩
      · rw [val, if_neg fun q => z (.inr (.inl q)), if_neg xa, if_neg fun q : x = b => z (.inl (q ▸ C.has)), if_neg fun q => z (.inl q)]
      · rw [val]
        split
        · rename_i q
          exact .inl (.inr (.inl (H.trans p (W.stays x (H.trans (H.comm p) q)))))
        · split
          · exact .inl (.inl C.has)
          · split
            · exact .inr (.inl rfl)
            · split
              · exact .inl (.inl (C.back x ‹_›))
              · exact .inr (.inr rfl)
    · rw [show spread h P' e (glue P a b Z) v = P' v from by funext x; unfold spread; simp [p]]
      have z : Z v := by rcases z with z | z | z; exact z; exact absurd z p; omega
      have F := C.new v z one
      refine ⟨F.row, fun x z' => F.beyond x fun q => z' (.inl q), F.over, fun x z' xv => ?_⟩
      by_cases zx : Z x
      · exact (F.inside x zx xv).imp_left .inl
      · by_cases xa : x = a
        · subst xa; exact .inl (.inl (F.over ▸ C.has))
        · exact .inr (.inr (F.beyond x zx xa))
  · by_cases p : 0 < h e v
    · refine (C.within v).congr H fun x q => ?_
      unfold spread; rw [if_neg fun n => n.2 (H.trans p q)]
    · rw [show spread h P' e (glue P a b Z) v = P' v from by funext x; unfold spread; simp [p]]
      exact C.within v
end

/-! ### The cycle is closed -/

/-- The marks after the step: the whole cycle is one outer blossom. -/
def joined (m : Fin k → Nat) (Z : Fin k → Prop) [DecidablePred Z] (q : Nat) : Fin k → Nat := fun x => if Z x then q else m x

/-- **The cycle becomes one outer blossom**, and each row, old or new, leaves it at most once. -/
theorem close [DecidablePred Z] (S : Stage c h P m M r) (C : Cycle c h P m M r a b Z P') (all : Z a) : Stage c h P' (joined m Z (m a)) M r := by
  have H := S.heights
  have A := S.row a C.first
  have a2 := C.first
  have aa : P a a = a := (A.left a).2 (.inl rfl)
  have marks {x : Fin k} : joined m Z (m a) x = if Z x then m a else m x := rfl
  have here {x : Fin k} (z : Z x) : joined m Z (m a) x = m a := if_pos z
  have there {x : Fin k} (z : ¬ Z x) : joined m Z (m a) x = m x := if_neg z
  have outside {x : Fin k} (z : ¬ Z x) : m x ≠ m a := fun q => z (C.outer a x all a2 q.symm)
  -- the rows, old and new, in terms of the old marks
  have rows (u : Fin k) (hu : 2 ≤ joined m Z (m a) u) :
      Row c h (P' u) (fun v => v = u ∨ (v ≠ r ∧ M v = v)) ∧
      (∀ x y, Z x → Z y → x ≠ y → (P' u x = x ∨ ¬ Z (P' u x)) → (P' u y = y ∨ ¬ Z (P' u y)) → False) ∧
      ∃ w, 2 ≤ m w ∧ ∀ x, ¬ Z x → P' u x = P w x := by
    by_cases n : Z u ∧ m u = 1
    · have F := C.new u n.1 n.2
      refine ⟨F.row, fun x y zx zy ne ex ey => ?_, a, a2, fun x z => F.beyond x z fun q => z (q ▸ all)⟩
      -- only `u` itself is left out
      have only {x : Fin k} (zx : Z x) (ex : P' u x = x ∨ ¬ Z (P' u x)) : x = u := by
        refine Classical.byContradiction fun xu => ?_
        have moved : P' u x ≠ x := fun q => by
          rcases (F.row.left x).1 q with q | q
          · exact xu q
          · exact C.reached x zx (S.free x q.2 q.1)
        have nz : ¬ Z (P' u x) := ex.resolve_left moved
        rcases F.inside x zx xu with q | q | q
        · exact nz q
        · exact nz (q ▸ all)
        · by_cases xa : x = a
          · subst xa; exact nz (F.over ▸ C.has)
          · exact C.leave a a2 x a zx all xa (.inr (q ▸ nz)) (.inl aa)
      exact ne ((only zx ex).trans (only zy ey).symm)
    · have hu : 2 ≤ m u := by
        rw [marks] at hu; split at hu
        · have := C.reached u ‹_›; have : m u ≠ 1 := fun q => n ⟨‹_›, q⟩; omega
        · exact hu
      rw [C.old u n]
      exact ⟨S.row u hu, C.leave u hu, u, hu, fun x _ => rfl⟩
  -- a partner of a node that is not on the cycle
  have cross {w x : Fin k} (hw : 2 ≤ m w) (zx : ¬ Z x) (z : Z (P w x)) : m x = 1 ∧ 2 ≤ m (P w x) := by
    have t : P w (P w x) = x := (S.row w hw).twice x
    have n := C.reached _ z
    have : m (P w x) ≠ 1 := fun one => zx (t ▸ C.inner w hw _ z one)
    refine ⟨?_, by omega⟩
    rcases S.outer w hw (P w x) (by omega) with q | q
    · rw [t] at q; exact absurd (C.outer _ x z (by omega) q.symm) zx
    · rwa [t] at q
  refine ⟨H, S.sym, fun u v p => ?_, C.within, ?_, fun v f ne => ?_, S.alone, fun u hu => (rows u hu).1, fun u hu v w hv e ne ex ey => ?_,
    fun u hu v hv => ?_, fun u hu v hv => ?_, fun u hu v hv => ?_, fun q hq => ?_⟩
  · have := C.whole u v; have := C.whole v u; have := S.mark u v p; have := H.comm p
    simp only [marks]; grind
  · have := S.root
    rw [marks]; split
    · exact a2
    · exact this
  · have z := S.free v f ne
    show joined m Z (m a) v = 0
    rw [there fun q => C.reached v q z]; exact z
  · obtain ⟨R, L, w', hw', far⟩ := rows u hu
    by_cases zv : Z v
    · have zw : Z w := Classical.byContradiction fun n => outside n (by rw [here zv, there n] at e; exact e.symm)
      rw [here zv] at ex ey
      exact L v w zv zw ne (ex.imp_right fun q z => q (here z)) (ey.imp_right fun q z => q (here z))
    · have zw : ¬ Z w := fun z => outside zv (by rw [here z, there zv] at e; exact e)
      rw [there zv] at ex ey hv
      rw [there zv, there zw] at e
      rw [far v zv] at ex; rw [far w zw] at ey
      have weak {x : Fin k} (ex : P w' x = x ∨ joined m Z (m a) (P w' x) ≠ m v) : P w' x = x ∨ m (P w' x) ≠ m v := ex.imp_right fun q s => by
        by_cases z : Z (P w' x)
        · exact zv (C.outer _ v z (by omega) s)
        · exact q (by rw [there z]; exact s)
      exact S.leave w' hw' v w hv e ne (weak ex) (weak ey)
  · obtain ⟨R, L, w', hw', far⟩ := rows u hu
    by_cases zv : Z v
    · by_cases z : Z (P' u v)
      · exact .inl (by rw [here z, here zv])
      · refine .inr ?_
        have t := R.twice v
        rw [far _ z] at t
        have := cross hw' z (by rw [t]; exact zv)
        rw [there z]; exact this.1
    · rw [there zv] at hv ⊢
      rw [far v zv]
      by_cases z : Z (P w' v)
      · have := (cross hw' zv z).1; omega
      · rw [there z]; exact S.outer w' hw' v hv
  · obtain ⟨R, L, w', hw', far⟩ := rows u hu
    have zv : ¬ Z v := fun z => by rw [here z] at hv; omega
    rw [there zv] at hv
    rw [far v zv]
    refine (S.inner w' hw' v hv).imp_right fun q => ?_
    rw [marks]; split
    · exact a2
    · exact q
  · obtain ⟨R, L, w', hw', far⟩ := rows u hu
    have zv : ¬ Z v := fun z => by rw [here z] at hv; omega
    rw [there zv] at hv
    rw [far v zv]; exact S.other w' hw' v hv
  · have zq : ¬ Z q := fun z => by rw [here z] at hq; omega
    rw [there zq] at hq
    obtain ⟨s, t, two⟩ := S.two q hq
    have map (n : Nat) (x : Fin k) (e : m x = n) (hx : 2 ≤ m x) : ∃ n', ∀ y, m y = n → joined m Z (m a) y = n' := by
      by_cases z : Z x
      · exact ⟨m a, fun y e' => here (C.outer x y z hx (e.trans e'.symm))⟩
      · exact ⟨n, fun y e' => by rw [there fun z' => z (C.outer y x z' (by omega) (e'.trans e.symm)), e']⟩
    have map (n : Nat) : ∃ n', ∀ y, 2 ≤ m y → m y = n → joined m Z (m a) y = n' := by
      by_cases some : ∃ x, m x = n ∧ 2 ≤ m x
      · obtain ⟨x, e, hx⟩ := some
        exact (map n x e hx).imp fun _ f y _ => f y
      · exact ⟨0, fun y hy e => absurd ⟨y, e, hy⟩ some⟩
    obtain ⟨s', hs⟩ := map s
    obtain ⟨t', ht⟩ := map t
    refine ⟨s', t', fun u hu x hx out => ?_⟩
    obtain ⟨R, L, w', hw', far⟩ := rows u hu
    have mx := S.mark q x hx
    have zx : ¬ Z x := fun z => zq (C.whole x q z (H.comm hx))
    rw [far x zx] at out ⊢
    have two' : 2 ≤ m (P w' x) := (S.inner w' hw' x (by omega)).resolve_left fun p => by have := H.trans hx p; omega
    exact (two w' hw' x hx out).imp (hs _ two') (ht _ two')

end Cycle

/-! ## A tight pair to a node that has not been reached -/

/-- The marks after the step: the blossom of `b` is inner, and the one of its partner `e` is outer and has the number `q`. -/
def grown (h : Table k) (m : Fin k → Nat) (b e : Fin k) (q : Nat) : Fin k → Nat := fun x => if 0 < h e x then q else if 0 < h b x then 1 else m x

namespace Stage
variable {a b : Fin k} (S : Stage c h P m M r) (first : 2 ≤ m a) (zero : m b = 0)
include S first

/-- The partner of a node that is not reached is not reached. -/
theorem partner_zero {x : Fin k} (hx : m x = 0) : m (P a x) = 0 := by
  have t := (S.row a first).twice x
  rcases Nat.lt_or_ge (m (P a x)) 2 with l | l
  · refine Classical.byContradiction fun n => ?_
    rcases S.inner a first (P a x) (by omega) with p | p <;> rw [t] at p
    · have := S.mark _ _ p; omega
    · omega
  · rcases S.outer a first (P a x) l with p | p <;> rw [t] at p <;> omega

include zero in
/-- The row of `a` leaves the blossom of `b` for a blossom that has not been reached, and there is no free node in these two. -/
theorem reach_exit {e : Fin k} (o : ¬ 0 < h b e) (i : 0 < h b (P a e)) : m e = 0 ∧ (∀ x, 0 < h e x → ¬ 0 < h b x) ∧
    (∀ x, ¬ 0 < h b x → 0 < h b (P a x) → x = e) ∧ (∀ x, 0 < h b x → ¬ (x ≠ r ∧ M x = x)) ∧ ∀ x, 0 < h e x → ¬ (x ≠ r ∧ M x = x) := by
  have H := S.heights
  have A := S.row a first
  have t := A.twice e
  have z : m (P a e) = 0 := (S.mark b _ i).symm.trans zero
  have me : m e = 0 := t ▸ S.partner_zero first z
  refine ⟨me, fun x p q => o (H.trans q (H.comm p)), fun x zx ix => ?_, fun x p F => ?_, fun x p F => ?_⟩
  · refine Classical.byContradiction fun ne => ?_
    have := A.once (P a x) (P a e) fun s => ne (by rw [← A.twice x, s, t])
    have p := H.trans (H.comm ix) i
    have h1 : held h (P a) (P a x) = 0 := by
      unfold held; rw [A.twice]; split
      · rfl
      · exact Nat.eq_zero_of_not_pos fun q => zx (H.trans ix q)
    have h2 : held h (P a) (P a e) = 0 := by
      unfold held; rw [t]; split
      · rfl
      · exact Nat.eq_zero_of_not_pos fun q => o (H.trans i q)
    omega
  · have one := S.alone x F.2 F.1
    have : P a e = x := one _ (H.trans (H.comm p) i)
    have fixed : P a x = x := (A.left x).2 (.inr F)
    rw [this, fixed] at t
    exact o (t ▸ p)
  · have one := S.alone x F.2 F.1
    have : e = x := one _ (H.comm p)
    subst this
    exact o (((A.left e).2 (.inr F)) ▸ i)

include zero in
/-- **The search goes on**: the blossom of `b` is inner now, and the one of its partner is outer. -/
theorem grow {e : Fin k} (tight : c a b = 0) (o : ¬ 0 < h b e) (i : 0 < h b (P a e)) {q : Nat} (hq : 2 ≤ q) (new : ∀ x, m x ≠ q) :
    Stage c h (spread h P e (glue P a b fun x => 0 < h b x)) (grown h m b e q) M r := by
  have H := S.heights
  have A := S.row a first
  obtain ⟨me, ins, only, zF, eF⟩ := S.reach_exit first zero o i
  have aa : P a a = a := (A.left a).2 (.inl rfl)
  have W := S.within b
  have za : ¬ 0 < h b a := fun p => by have := S.mark b a p; omega
  have ea : ¬ 0 < h e a := fun p => by have := S.mark e a p; omega
  have eb : ¬ 0 < h e b := fun p => ins b p (H.own b)
  have marks (x : Fin k) : grown h m b e q x = if 0 < h e x then q else if 0 < h b x then 1 else m x := rfl
  have me' {x : Fin k} (p : 0 < h e x) : m x = 0 := (S.mark e x p).symm.trans me
  have mb' {x : Fin k} (p : 0 < h b x) : m x = 0 := (S.mark b x p).symm.trans zero
  have far {x : Fin k} (p : m x ≠ 0) : grown h m b e q x = m x := by rw [marks, if_neg fun q => p (me' q), if_neg fun q => p (mb' q)]
  -- how the rows leave the two blossoms
  have at_e {x : Fin k} (p : 0 < h e x) : 0 < h e (P a x) ∨ x = e := by
    refine Classical.byContradiction fun n => ?_
    have := A.once x e fun s => n (.inr s)
    have h1 : held h (P a) x = 0 := by
      unfold held; split
      · rfl
      · exact Nat.eq_zero_of_not_pos fun q => n (.inl (H.trans p q))
    have h2 : held h (P a) e = 0 := by
      unfold held; split
      · rfl
      · exact Nat.eq_zero_of_not_pos fun q => ins _ q i
    have := H.comm p; omega
  have at_b {x : Fin k} (p : 0 < h b x) : 0 < h b (P a x) ∨ P a x = e := by
    by_cases q : 0 < h b (P a x)
    · exact .inl q
    · exact .inr (only _ q (by rw [A.twice]; exact p))
  have old {u : Fin k} (hu : 2 ≤ m u) {x : Fin k} (hx : m x = 0) : P u x = P a x := (S.other u hu x hx).trans (S.other a first x hx).symm
  have val {v : Fin k} (p : 0 < h e v) (x : Fin k) := congrFun (spread_val (P := P) (P' := P) (a := a) (b := b) (Z := fun x => 0 < h b x) rfl p) x
  have same {v : Fin k} (p : ¬ 0 < h e v) : spread h P e (glue P a b fun x => 0 < h b x) v = P v := by funext x; unfold spread; simp [p]
  have rows {v : Fin k} (p : 0 < h e v) : Row c h (spread h P e (glue P a b fun x => 0 < h b x) v) fun x => x = v ∨ (x ≠ r ∧ M x = x) :=
    glue_row H S.sym A (fun F => by have := S.free a F.2 F.1; omega) tight (H.own b) za (fun x y p q => H.trans p q) zF W.stays W.own W.twice W.moved
      W.tight W.once o i only eF ea (S.within v) p (val p)
  have kind (u : Fin k) (hu : 2 ≤ grown h m b e q u) : 0 < h e u ∨ (2 ≤ m u ∧ ¬ 0 < h e u ∧ ¬ 0 < h b u) := by
    rw [marks] at hu; split at hu
    · exact .inl ‹_›
    · split at hu
      · omega
      · exact .inr ⟨hu, ‹_›, ‹_›⟩
  -- the new row outside of the two blossoms
  have row_far {v x : Fin k} (p : 0 < h e v) (xe : ¬ 0 < h e x) (xb : ¬ 0 < h b x) (xa : x ≠ a) :
      spread h P e (glue P a b fun x => 0 < h b x) v x = P a x := by
    rw [val p, if_neg xe, if_neg xa, if_neg fun s : x = b => xb (s ▸ H.own b), if_neg xb]
  have row_a {v : Fin k} (p : 0 < h e v) : spread h P e (glue P a b fun x => 0 < h b x) v a = b := by rw [val p, if_neg ea, if_pos rfl]
  have mark_b : grown h m b e q b = 1 := by rw [marks, if_neg eb, if_pos (H.own b)]
  -- a partner that is on a row
  have nz {u x : Fin k} (hu : 2 ≤ m u) (hx : 2 ≤ m x) : m (P u x) ≠ 0 := fun n => by
    rcases S.outer u hu x hx with p | p <;> omega
  refine ⟨H, S.sym, fun u v p => ?_, fun v => ?_, ?_, fun v F ne => ?_, S.alone, fun u hu => ?_, fun u hu v w hv s ne ex ey => ?_, fun u hu v hv => ?_,
    fun u hu v hv => ?_, fun u hu v hv => ?_, fun s hs => ?_⟩
  · have e1 : 0 < h e u ↔ 0 < h e v := ⟨fun q => H.trans q p, fun q => H.trans q (H.comm p)⟩
    have e2 : 0 < h b u ↔ 0 < h b v := ⟨fun q => H.trans q p, fun q => H.trans q (H.comm p)⟩
    simp only [marks, e1, e2, S.mark u v p]
  · by_cases p : 0 < h e v
    · refine (S.within v).congr H fun x q => ?_
      rw [val p, if_pos (H.trans p q)]
    · rw [same p]; exact S.within v
  · rw [far (by have := S.root; omega)]; exact S.root
  · rw [marks, if_neg fun p => eF v p ⟨ne, F⟩, if_neg fun p => zF v p ⟨ne, F⟩]; exact S.free v F ne
  · rcases kind u hu with p | ⟨p, n, _⟩
    · exact rows p
    · rw [same n]; exact S.row u p
  · -- each outer blossom is left at most once
    by_cases ev : 0 < h e v
    · have ew : 0 < h e w := by
        refine Classical.byContradiction fun n => ?_
        rw [marks, if_pos ev, marks, if_neg n] at s
        split at s
        · omega
        · exact new w s.symm
      have R : Row c h (spread h P e (glue P a b fun x => 0 < h b x) u) fun x => x = u ∨ (x ≠ r ∧ M x = x) := by
        rcases kind u hu with p | ⟨p, n, _⟩
        · exact rows p
        · rw [same n]; exact S.row u p
      have zero_of {x : Fin k} (p : 0 < h e x) (ex : spread h P e (glue P a b fun x => 0 < h b x) u x = x ∨
          grown h m b e q (spread h P e (glue P a b fun x => 0 < h b x) u x) ≠ grown h m b e q v) :
          held h (spread h P e (glue P a b fun x => 0 < h b x) u) x = 0 := by
        unfold held; split
        · rfl
        · refine Nat.eq_zero_of_not_pos fun s => ex.elim ‹_› fun n => n ?_
          rw [marks, if_pos (H.trans p s), marks, if_pos ev]
      have := R.once v w ne
      rw [zero_of ev ex, zero_of ew ey] at this
      have := H.trans (H.comm ev) ew; omega
    · have hv' : 2 ≤ m v ∧ ¬ 0 < h b v := by
        rw [marks, if_neg ev] at hv; split at hv
        · omega
        · exact ⟨hv, ‹_›⟩
      have mv := far (x := v) (by omega)
      have ew : ¬ 0 < h e w := fun p => by rw [mv, marks, if_pos p] at s; exact new v s
      have bw : ¬ 0 < h b w := fun p => by rw [mv, marks, if_neg ew, if_pos p] at s; omega
      have mw : grown h m b e q w = m w := by rw [marks, if_neg ew, if_neg bw]
      rw [mv, mw] at s
      rw [mv] at ex ey
      have weak {u x : Fin k} (hu : 2 ≤ m u) (hx : m v = m x) (ex : P u x = x ∨ grown h m b e q (P u x) ≠ m v) : P u x = x ∨ m (P u x) ≠ m v :=
        ex.imp_right fun n s => n (by rw [far (nz hu (by omega))]; exact s)
      rcases kind u hu with p | ⟨p, n, _⟩
      · have over {x : Fin k} (hx : m v = m x) (ne : ¬ 0 < h e x) (nb : ¬ 0 < h b x) (ex : spread h P e (glue P a b fun x => 0 < h b x) u x = x ∨
            grown h m b e q (spread h P e (glue P a b fun x => 0 < h b x) u x) ≠ m v) : P a x = x ∨ m (P a x) ≠ m v := by
          by_cases xa : x = a
          · subst xa; exact .inl aa
          · rw [row_far p ne nb xa] at ex; exact weak first hx ex
        exact S.leave a first v w hv'.1 s ne (over rfl ev hv'.2 ex) (over s ew bw ey)
      · rw [same n] at ex ey
        exact S.leave u p v w hv'.1 s ne (weak p rfl ex) (weak p s ey)
  · -- the partner of an outer node
    by_cases ev : 0 < h e v
    · rcases kind u hu with p | ⟨p, n, _⟩
      · rw [val p, if_pos ev, marks, if_pos (H.trans p ((S.within u).stays v (H.trans (H.comm p) ev))), marks, if_pos ev]; exact .inl rfl
      · rw [same n, old p (me' ev)]
        rcases at_e ev with q | q
        · rw [marks, if_pos q, marks, if_pos ev]; exact .inl rfl
        · rw [q, marks, if_neg fun q => ins _ q i, if_pos i]; exact .inr rfl
    · have hv' : 2 ≤ m v ∧ ¬ 0 < h b v := by
        rw [marks, if_neg ev] at hv; split at hv
        · omega
        · exact ⟨hv, ‹_›⟩
      have keep {u : Fin k} (hu : 2 ≤ m u) : grown h m b e q (P u v) = grown h m b e q v ∨ grown h m b e q (P u v) = 1 := by
        rw [far (nz hu hv'.1), far (x := v) (by omega)]; exact S.outer u hu v hv'.1
      rcases kind u hu with p | ⟨p, n, _⟩
      · by_cases va : v = a
        · subst va; rw [row_a p]; exact .inr mark_b
        · rw [row_far p ev hv'.2 va]; exact keep first
      · rw [same n]; exact keep p
  · -- the partner of an inner node
    have ev : ¬ 0 < h e v := fun p => by rw [marks, if_pos p] at hv; omega
    by_cases bv : 0 < h b v
    · rcases kind u hu with p | ⟨p, n, _⟩
      · by_cases vb : v = b
        · subst vb
          rw [val p, if_neg ev, if_neg fun s : v = a => za (s ▸ H.own v), if_pos rfl, far (by omega)]; exact .inr first
        · rw [val p, if_neg ev, if_neg fun s : v = a => za (s ▸ bv), if_neg vb, if_pos bv]
          exact .inl (H.trans (H.comm bv) (W.stays v bv))
      · rw [same n, old p (mb' bv)]
        rcases at_b bv with q | q
        · exact .inl (H.trans (H.comm bv) q)
        · rw [q, marks, if_pos (H.own e)]; exact .inr hq
    · have mv : m v = 1 := by rw [marks, if_neg ev, if_neg bv] at hv; exact hv
      have keep {u : Fin k} (hu : 2 ≤ m u) : 0 < h v (P u v) ∨ 2 ≤ grown h m b e q (P u v) :=
        (S.inner u hu v mv).imp_right fun s => by rw [far (by omega)]; exact s
      rcases kind u hu with p | ⟨p, n, _⟩
      · rw [row_far p ev bv fun s : v = a => by subst s; omega]; exact keep first
      · rw [same n]; exact keep p
  · have ev : ¬ 0 < h e v := fun p => by rw [marks, if_pos p] at hv; omega
    have bv : ¬ 0 < h b v := fun p => by rw [marks, if_neg ev, if_pos p] at hv; omega
    have mv : m v = 0 := by rw [marks, if_neg ev, if_neg bv] at hv; exact hv
    rcases kind u hu with p | ⟨p, n, _⟩
    · rw [row_far p ev bv fun s : v = a => by subst s; omega]; exact S.other a first v mv
    · rw [same n]; exact S.other u p v mv
  · -- the two outer blossoms at an inner one
    have es : ¬ 0 < h e s := fun p => by rw [marks, if_pos p] at hs; omega
    by_cases bs : 0 < h b s
    · refine ⟨q, m a, fun u hu x hx out => ?_⟩
      have bx := H.trans bs hx
      have ex : ¬ 0 < h e x := fun p => ins x p bx
      rcases kind u hu with p | ⟨p, n, _⟩
      · by_cases xb : x = b
        · subst xb
          rw [val p, if_neg ex, if_neg fun s : x = a => za (s ▸ H.own x), if_pos rfl, far (by omega)]; exact .inr rfl
        · rw [val p, if_neg ex, if_neg fun s : x = a => za (s ▸ bx), if_neg xb, if_pos bx] at out
          have := H.trans (H.comm bs) (W.stays x bx); omega
      · rw [same n, old p (mb' bx)] at out ⊢
        rcases at_b bx with q | q
        · have := H.trans (H.comm bs) q; omega
        · rw [q, marks, if_pos (H.own e)]; exact .inl rfl
    · have ms : m s = 1 := by rw [marks, if_neg es, if_neg bs] at hs; exact hs
      obtain ⟨t, t', two⟩ := S.two s ms
      refine ⟨t, t', fun u hu x hx out => ?_⟩
      have ex : ¬ 0 < h e x := fun p => es (H.trans p (H.comm hx))
      have bx : ¬ 0 < h b x := fun p => bs (H.trans p (H.comm hx))
      have mx := (S.mark s x hx).symm.trans ms
      have keep {u : Fin k} (hu : 2 ≤ m u) (out : h s (P u x) = 0) : grown h m b e q (P u x) = t ∨ grown h m b e q (P u x) = t' := by
        have : m (P u x) ≠ 0 := fun n => by
          rcases S.inner u hu x mx with p | p
          · have := H.trans hx p; omega
          · omega
        rw [far this]; exact two u hu x hx out
      rcases kind u hu with p | ⟨p, n, _⟩
      · rw [row_far p ex bx fun s : x = a => by subst s; omega] at out ⊢; exact keep first out
      · rw [same n] at out ⊢; exact keep p out

include zero in
/-- **Two more nodes have a partner**: if the row of `a` does not leave the blossom of `b`, then `b` is a free node. -/
theorem augment (tight : c a b = 0) (none : ∀ x, ¬ 0 < h b x → ¬ 0 < h b (P a x)) :
    b ≠ r ∧ M b = b ∧ (∀ x, 0 < h b x → x = b) ∧
    Row c h (glue P a b fun x => 0 < h b x) fun x => x ≠ r ∧ x ≠ b ∧ M x = x := by
  have H := S.heights
  have A := S.row a first
  have aa : P a a = a := (A.left a).2 (.inl rfl)
  have W := S.within b
  have br : b ≠ r := fun s => by have := S.root; rw [← s] at this; omega
  have za : ¬ 0 < h b a := fun p => by have := S.mark b a p; omega
  have ab : a ≠ b := fun s => za (s ▸ H.own b)
  -- if there were no free node in the blossom of `b`, it would be even and odd
  have free : M b = b := by
    refine Classical.byContradiction fun nb => ?_
    refine parity (f := P a) (g := fun x => if 0 < h b x then P b x else x) A.twice (fun v => ?_) (fun x => 0 < h b x) (fun v hv => ?_) (fun v hv => ?_)
      (fun v hv e => ?_) (b := b) (H.own b) fun v hv => ?_
    · have := W.stays v; have := W.twice v; grind
    · exact Classical.byContradiction fun z => none _ z (by rw [A.twice]; exact hv)
    · have := W.stays v; grind
    · rcases (A.left v).1 e with e | e
      · subst e; exact za hv
      · have := S.alone v e.2 e.1 b (H.comm hv)
        subst this; exact nb e.2
    · have := W.moved v hv; have := W.own; grind
  have one := S.alone b free br
  have own : P a b = b := (A.left b).2 (.inr ⟨br, free⟩)
  refine ⟨br, free, one, ?_⟩
  have val (x : Fin k) : glue P a b (fun x => 0 < h b x) x = if x = a then b else if x = b then a else P a x := by
    unfold glue
    by_cases p : 0 < h b x
    · rw [one x p]; simp
    · simp [p]
  have aF : ¬ (a ≠ r ∧ M a = a) := fun F => by have := S.free a F.2 F.1; omega
  refine ⟨fun x => ?_, fun x => ?_, fun x => ?_, fun x y ne => ?_⟩
  · have := A.twice x; simp only [val]; grind
  · have := A.left x; simp only [val]; grind
  · have := A.tight x; have := S.sym a b; simp only [val]; grind
  · have := A.once x y ne
    have mono (x : Fin k) : held h (P a) x ≤ held h (glue P a b fun x => 0 < h b x) x := by
      by_cases xa : x = a
      · rw [xa, held_own aa]; exact Nat.zero_le _
      · by_cases xb : x = b
        · rw [xb, held_own own]; exact Nat.zero_le _
        · exact Nat.le_of_eq (held_congr ((val x).trans (by rw [if_neg xa, if_neg xb])).symm)
    have := mono x; have := mono y; omega
end Stage

end DecoderProof.Rows
