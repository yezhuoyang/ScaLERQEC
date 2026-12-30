import DecoderProof.OneTurn
/-!
# Why at most one error is outside of the basis

One turn of belief propagation puts the edges in order: those come first that have more fired detectors (`OneTurn.key`).  Elimination in this order
takes some edges into the basis.  An edge `e` that is not in the basis has a silent set: `e`, and edges of the basis that do not come later than `e`.

**The errors come first, because more of their detectors have fired.**  So few errors are never outside of the basis together: at most one of two, if
each edge has three detectors or more and two edges share at most one (`Board.Sparse`), and at most one of three, if the graph is `Board.Thin`, too.
This is `one_outside`.  The proof takes two errors `a` and `b` outside, and looks at one detector of `a`.  The silent set of `a` has another edge there.
If `a` shares this detector with another error, the detector is silent, and no edge there has as many fired detectors as `a`: that is `corner`, `star`
and `lonely`.  If `a` shares none, the proof counts (`alone`): each other edge in the silent set of `a` meets `a` once and `b` once.  But a silent set
meets `b` an even number of times, and `a`, which has three detectors itself, too.

This is about each graph with these facts; no syndrome is looked at.
-/
namespace DecoderProof.IR.Named
open Table BitRows OneTurn

/-- Two edges have a detector in common. -/
def Board.Meet (B : Board) (e f : Nat) : Prop := ∃ d, d ∈ B.ends e ∧ d ∈ B.ends f

/-- **Two errors**: each edge has at least three detectors, and two edges share at most one. -/
structure Board.Sparse (B : Board) : Prop where
  three : ∀ e < B.graph.length, 3 ≤ (B.ends e).length
  once : ∀ e < B.graph.length, ∀ f < B.graph.length, e ≠ f → ∀ u ∈ B.ends e, ∀ v ∈ B.ends e, u ∈ B.ends f → v ∈ B.ends f → u = v

/-- **Three errors**: no edge has two detectors more than another.  And an edge that is not at the detector `x` does not meet three edges there, of which two
have three detectors.  In other words: if three edges form a triangle, no edge joins a corner with a free detector of the opposite side. -/
structure Board.Thin (B : Board) : Prop where
  even : ∀ e < B.graph.length, ∀ f < B.graph.length, (B.ends e).length ≤ (B.ends f).length + 1
  thin : ∀ x, ∀ e < B.graph.length, x ∉ B.ends e → ∀ a < B.graph.length, ∀ b < B.graph.length, ∀ c < B.graph.length, x ∈ B.ends a → x ∈ B.ends b → x ∈ B.ends c →
    a ≠ b → a ≠ c → b ≠ c → (B.ends a).length = 3 → (B.ends b).length = 3 → B.Meet e a → B.Meet e b → B.Meet e c → False

namespace Outside
variable {B : Board} {s : Nat} {o T : Choice} {l : List Nat} {p q r : Nat → Bool}

/-- What elimination leaves: each edge outside (`o`) has a silent set with this edge, and with edges of the basis that do not come later. -/
def Silent (B : Board) (s : Nat) (o : Choice) : Prop := ∀ e < B.graph.length, o e = true →
  ∃ z : Choice, B.graph.syndrome z = 0 ∧ z e = true ∧ ∀ i < B.graph.length, z i = true → i ≠ e → o i = false ∧ key B s i ≤ key B s e

/-! ## How many in a list -/

theorem at_most_one (nodup : l.Nodup) (h : ∀ u ∈ l, ∀ v ∈ l, p u = true → p v = true → u = v) : (l.filter p).length ≤ 1 := by
  match is : l.filter p with
  | [] => exact Nat.zero_le _
  | [_] => exact Nat.le_refl _
  | u :: v :: m =>
    have nodup := is ▸ List.Pairwise.filter p nodup
    have hu := List.mem_filter.1 (is ▸ (.head _ : u ∈ u :: v :: m))
    have hv := List.mem_filter.1 (is ▸ (.tail _ (.head _) : v ∈ u :: v :: m))
    exact absurd (h u hu.1 v hv.1 hu.2 hv.2) (List.rel_of_pairwise_cons nodup (.head _))

theorem at_most_both (h : ∀ d ∈ l, p d = true → q d = true ∨ r d = true) : (l.filter p).length ≤ (l.filter q).length + (l.filter r).length := by
  induction l with
  | nil => exact Nat.zero_le _
  | cons d l ih =>
    have := ih fun d m => h d (.tail _ m)
    have now := h d (.head _)
    simp only [List.filter_cons]
    cases hp : p d <;> cases hq : q d <;> cases hr : r d <;> simp [hp, hq, hr] at now ⊢ <;> omega

theorem some_one (h : 0 < (l.filter p).length) : ∃ d ∈ l, p d = true :=
  have ⟨d, m⟩ := List.exists_mem_of_length_pos h
  ⟨d, List.mem_filter.1 m⟩

theorem none_of (h : ∀ d ∈ l, p d = false) : (l.filter p).length = 0 := by
  rw [List.filter_eq_nil_iff.2 fun d m => by simp [h d m]]; rfl

/-- The detectors of `e` that have not fired. -/
abbrev calm (B : Board) (s e : Nat) : Nat := ((B.ends e).filter fun d => !s.testBit d).length
/-- The detectors of `e` that have. -/
abbrev loud (B : Board) (s e : Nat) : Nat := ((B.ends e).filter s.testBit).length

theorem calm_loud (e : Nat) : calm B s e + loud B s e = (B.ends e).length := by
  unfold calm loud
  induction B.ends e with
  | nil => rfl
  | cons d l ih => cases h : s.testBit d <;> simp [h] <;> omega

/-- An edge that does not come later has as many calm detectors less as loud ones more, or fewer. -/
theorem no_later [B.Good] {i e : Nat} (h : key B s i ≤ key B s e) : calm B s i + loud B s e ≤ calm B s e + loud B s i := by
  have one : ∀ e, key B s e + loud B s e = B.detectors + calm B s e := fun e => by
    have := few_ends (B := B) e
    have := calm_loud (B := B) (s := s) e
    have two : fired s (B.ends e) + OneTurn.quiet s (B.ends e) = _ := either s.testBit (B.ends e)
    have three : fired s (B.ends e) = loud B s e := fired_filter _
    unfold key; omega
  have := one i; have := one e; omega

/-! ## Silent sets -/

variable {z : Choice}

/-- A silent set has another edge at each detector of its edge `e`. -/
theorem partner [good : B.Good] (silent : B.graph.syndrome z = 0) {e d : Nat} (he : e < B.graph.length) (ze : z e = true) (m : d ∈ B.ends e) :
    ∃ i, i < B.graph.length ∧ i ≠ e ∧ z i = true ∧ d ∈ B.ends i := by
  refine Classical.byContradiction fun no => ?_
  have bit := good.syndrome z d
  have only : xorAll (B.near d) (fun i => (z i).toNat) = xorAll (B.near d) fun i => if i = e then 1 else 0 := xorAll_congr fun i mi => by
    by_cases h : i = e
    · subst h; simp [ze]
    · cases zi : z i with
      | false => simp [h]
      | true => exact absurd ⟨i, (Board.mem_near.1 mi).1, h, zi, (Board.mem_near.1 mi).2⟩ no
  rw [only, xorAll_one (Board.nodup_near d), silent] at bit
  simp [Board.mem_near, he, m] at bit

/-- The edges of a silent set meet any list of detectors an even number of times. -/
theorem meets_evenly [good : B.Good] (silent : B.graph.syndrome z = 0) (l : List Nat) :
    (xorAll (between 0 B.graph.length) fun i => xorAll l fun d => has B i d * (z i).toNat) = 0 := by
  rw [xorAll_swap]
  refine xorAll_zero fun d _ => ?_
  rw [← near_sum, ← good.syndrome z d, silent, Nat.zero_testBit]; rfl

theorem meets_none [B.Good] {i : Nat} (h : ∀ d ∈ l, d ∉ B.ends i) (k : Nat) : (xorAll l fun d => has B i d * k) = 0 :=
  xorAll_zero fun d m => by rw [has_eq, if_neg (h d m), Nat.zero_mul]

theorem meets_one [B.Good] {i u : Nat} (nodup : l.Nodup) (mu : u ∈ l) (h : ∀ d ∈ l, d ∈ B.ends i ↔ d = u) : (xorAll l fun d => has B i d * 1) = 1 := by
  rw [xorAll_congr (g := fun d => if d = u then 1 else 0) fun d m => by rw [has_eq, Nat.mul_one]; simp only [h d m], xorAll_one nodup, if_pos mu]

/-! ## Three errors -/

/-- The errors are `a`, `b` and perhaps `c` (if `t`): the detectors that fire, and what elimination leaves. -/
structure Three (B : Board) (s : Nat) (o : Choice) (a b c : Nat) (t : Bool) : Prop where
  la : a < B.graph.length
  lb : b < B.graph.length
  ab : a ≠ b
  oa : o a = true
  ob : o b = true
  third : t = true → c < B.graph.length ∧ a ≠ c ∧ b ≠ c
  fires : ∀ d, s.testBit d = (decide (d ∈ B.ends a) ^^ decide (d ∈ B.ends b) ^^ (t && decide (d ∈ B.ends c)))

variable {a b c : Nat} {t : Bool}

theorem Three.swap (h : Three B s o a b c t) : Three B s o b a c t :=
  ⟨h.lb, h.la, h.ab.symm, h.ob, h.oa, fun y => have ⟨x, y, z⟩ := h.third y; ⟨x, z, y⟩, fun d => by rw [h.fires, Bool.xor_comm (decide (d ∈ B.ends a))]⟩

/-- **Two errors share `x`, and the third is not there.**  Then `a` has three detectors and meets the third error, and so does
another edge at `x`: the one in the silent set of `a`. -/
theorem corner [good : B.Good] (code : B.Sparse) (left : Silent B s o) (h : Three B s o a b c t) {x : Nat} (xa : x ∈ B.ends a) (xb : x ∈ B.ends b)
    (xc : ¬ (t = true ∧ x ∈ B.ends c)) :
    t = true ∧ (B.ends a).length = 3 ∧ B.Meet a c ∧ ∃ e, e < B.graph.length ∧ e ≠ a ∧ e ≠ b ∧ x ∈ B.ends e ∧ B.Meet e c := by
  obtain ⟨la, lb, ab, oa, ob, third, fires⟩ := h
  obtain ⟨z, silent, za, early⟩ := left a la oa
  obtain ⟨e, le, ea, ze, xe⟩ := partner silent la za xa
  have ⟨oe, before⟩ := early e le ze ea
  have eb : e ≠ b := fun h => by rw [h, ob] at oe; exact nomatch oe
  have ec : t = true → e ≠ c := fun y h => xc ⟨y, h ▸ xe⟩
  have before := no_later before
  have ha := calm_loud (B := B) (s := s) a
  have he := calm_loud (B := B) (s := s) e
  have sa := code.three a la
  have se := code.three e le
  -- a loud detector of `e` is one of the third error
  have only : ∀ d ∈ B.ends e, s.testBit d = true → t = true ∧ d ∈ B.ends c := fun d m f => by
    have da : d ∈ B.ends a → d = x := fun n => code.once e le a la ea d m x xe n xa
    have db : d ∈ B.ends b → d = x := fun n => code.once e le b lb eb d m x xe n xb
    rw [fires] at f
    by_cases same : d = x
    · subst same; simp [xa, xb] at f; exact f
    · have na : d ∉ B.ends a := fun n => same (da n)
      have nb : d ∉ B.ends b := fun n => same (db n)
      simp [na, nb] at f; exact f
  have few : loud B s e ≤ 1 := at_most_one (good.nodup_ends e) fun u mu v mv fu fv =>
    have ⟨y, cu⟩ := only u mu fu
    code.once e le c (third y).1 (ec y) u mu v mv cu (only v mv fv).2
  -- a calm detector of `a` is `x`, or one of the third error
  have quiet : ∀ d ∈ B.ends a, (!s.testBit d) = true → d = x ∨ t = true ∧ d ∈ B.ends c := fun d m f => by
    rw [fires] at f
    by_cases n : d ∈ B.ends b
    · exact .inl (code.once a la b lb ab d m x xa n xb)
    · simp [m, n] at f; exact .inr f
  by_cases meet : t = true ∧ B.Meet a c
  · have two : calm B s a ≤ 1 + 1 := by
      refine Nat.le_trans (at_most_both (q := fun d => d = x) (r := fun d => d ∈ B.ends c) fun d m f => ?_) (Nat.add_le_add ?_ ?_)
      · simpa using (quiet d m f).imp_right And.right
      · exact at_most_one (good.nodup_ends a) fun u _ v _ hu hv => by simp at hu hv; rw [hu, hv]
      · exact at_most_one (good.nodup_ends a) fun u mu v mv hu hv =>
          code.once a la c (third meet.1).1 (third meet.1).2.1 u mu v mv (of_decide_eq_true hu) (of_decide_eq_true hv)
    have : 0 < loud B s e := by omega
    obtain ⟨d, m, f⟩ := some_one this
    exact ⟨meet.1, by omega, meet.2, e, le, ea, eb, xe, d, m, (only d m f).2⟩
  · have one : calm B s a ≤ 1 := at_most_one (good.nodup_ends a) fun u mu v mv fu fv => by
      have all : ∀ d ∈ B.ends a, (!s.testBit d) = true → d = x := fun d m f => (quiet d m f).resolve_right fun n => meet ⟨n.1, d, m, n.2⟩
      rw [all u mu fu, all v mv fv]
    exfalso; omega

/-- **All three share `x`.**  All their detectors are loud.  The silent set of `a` has another edge at another detector of `a`.  It meets all
three, and so `a` has three detectors. -/
theorem star [good : B.Good] (code : B.Sparse) (left : Silent B s o) (h : Three B s o a b c t) {x : Nat} (xa : x ∈ B.ends a) (xb : x ∈ B.ends b)
    (yes : t = true) (xc : x ∈ B.ends c) :
    (B.ends a).length = 3 ∧ ∃ e, e < B.graph.length ∧ x ∉ B.ends e ∧ B.Meet e a ∧ B.Meet e b ∧ B.Meet e c := by
  obtain ⟨la, lb, ab, oa, ob, third, fires⟩ := h
  obtain ⟨lc, ac, bc⟩ := third yes
  subst yes
  have sa := code.three a la
  obtain ⟨y, ya, yx⟩ : ∃ y ∈ B.ends a, y ≠ x := by
    refine Classical.byContradiction fun no => ?_
    have := not_longer (good.nodup_ends a) (l₂ := [x]) fun d m => List.mem_singleton.2 (Classical.byContradiction fun n => no ⟨d, m, n⟩)
    simp at this; omega
  obtain ⟨z, silent, za, early⟩ := left a la oa
  obtain ⟨e, le, ea, ze, ye⟩ := partner silent la za ya
  have ⟨oe, before⟩ := early e le ze ea
  have eb : e ≠ b := fun h => by rw [h, ob] at oe; exact nomatch oe
  have ec : e ≠ c := fun h => yx (code.once a la c lc ac y ya x xa (h ▸ ye) xc)
  have xe : x ∉ B.ends e := fun m => yx (code.once a la e le ea.symm y ya x xa ye m)
  have before := no_later before
  have ha := calm_loud (B := B) (s := s) a
  have he := calm_loud (B := B) (s := s) e
  have se := code.three e le
  have all : calm B s a = 0 := none_of fun d m => by
    rw [fires]
    by_cases same : d = x
    · subst same; simp [xa, xb, xc]
    · have nb : d ∉ B.ends b := fun n => same (code.once a la b lb ab d m x xa n xb)
      have nc : d ∉ B.ends c := fun n => same (code.once a la c lc ac d m x xa n xc)
      simp [m, nb, nc]
  have meets : loud B s e ≤ ((B.ends e).filter fun d => d ∈ B.ends a).length + (((B.ends e).filter fun d => d ∈ B.ends b).length + ((B.ends e).filter fun d => d ∈ B.ends c).length) := by
    refine Nat.le_trans (at_most_both (q := fun d => d ∈ B.ends a) (r := fun d => d ∈ B.ends b ∨ d ∈ B.ends c) fun d _ f => ?_) (Nat.add_le_add_left (at_most_both fun d _ f => by simpa using f) _)
    rw [fires] at f
    by_cases da : d ∈ B.ends a <;> by_cases db : d ∈ B.ends b <;> simp_all
  have once : ∀ f < B.graph.length, e ≠ f → ((B.ends e).filter fun d => d ∈ B.ends f).length ≤ 1 := fun f lf ef =>
    at_most_one (good.nodup_ends e) fun u mu v mv hu hv => code.once e le f lf ef u mu v mv (of_decide_eq_true hu) (of_decide_eq_true hv)
  have oa := once a la ea; have ob := once b lb eb; have oc := once c lc ec
  have meet : ∀ f, 0 < ((B.ends e).filter fun d => d ∈ B.ends f).length → B.Meet e f := fun f h =>
    have ⟨d, m, n⟩ := some_one h
    ⟨d, m, of_decide_eq_true n⟩
  exact ⟨by omega, e, le, xe, meet a (by omega), meet b (by omega), meet c (by omega)⟩

/-- **`a` and `b` share nothing.**  If the third error meets `a`, it does not meet `b`. -/
theorem lonely [good : B.Good] (code : B.Sparse) (thin : B.Thin) (left : Silent B s o) (h : Three B s o a b c t) (apart : ¬ B.Meet a b) (yes : t = true) (ma : B.Meet a c) (mb : B.Meet b c) :
    False := by
  obtain ⟨la, lb, ab, oa, ob, third, fires⟩ := h
  obtain ⟨lc, ac, bc⟩ := third yes
  subst yes
  obtain ⟨x, xa, xc⟩ := ma
  obtain ⟨y, yb, yc⟩ := mb
  have xb : x ∉ B.ends b := fun m => apart ⟨x, xa, m⟩
  have ya : y ∉ B.ends a := fun m => apart ⟨y, m, yb⟩
  obtain ⟨z, silent, za, early⟩ := left a la oa
  obtain ⟨e, le, ea, ze, xe⟩ := partner silent la za xa
  have ⟨oe, before⟩ := early e le ze ea
  have eb : e ≠ b := fun h => by rw [h, ob] at oe; exact nomatch oe
  have before := no_later before
  have ha := calm_loud (B := B) (s := s) a
  have he := calm_loud (B := B) (s := s) e
  have sa := code.three a la
  have se := code.three e le
  have one : calm B s a ≤ 1 := by
    have all : ∀ d ∈ B.ends a, (!s.testBit d) = true → d = x := fun d m f => by
      have nb : d ∉ B.ends b := fun n => apart ⟨d, m, n⟩
      rw [fires] at f; simp [m, nb] at f
      exact code.once a la c lc ac d m x xa f xc
    exact at_most_one (good.nodup_ends a) fun u mu v mv fu fv => by rw [all u mu fu, all v mv fv]
  by_cases ec : e = c
  · -- the third error has two calm detectors, and `a` has one
    subst ec
    have size := thin.even e le a la
    have two : 2 ≤ calm B s e := by
      refine not_longer (l₁ := [x, y]) (by simp; exact fun h => ya (h ▸ xa)) fun d m => List.mem_filter.2 ?_
      rw [fires]
      rcases List.mem_cons.1 m with rfl | m
      · simp [xa, xb, xc]
      · obtain rfl := List.mem_singleton.1 m; simp [ya, yb, yc]
    omega
  · have few : loud B s e ≤ 1 := by
      have all : ∀ d ∈ B.ends e, s.testBit d = true → d ∈ B.ends b := fun d m f => by
        refine Classical.byContradiction fun nb => ?_
        have da : d ∈ B.ends a → d = x := fun n => code.once e le a la ea d m x xe n xa
        have dc : d ∈ B.ends c → d = x := fun n => code.once e le c lc ec d m x xe n xc
        rw [fires] at f
        by_cases same : d = x
        · subst same; simp [xa, xb, xc] at f
        · have na : d ∉ B.ends a := fun n => same (da n)
          have nc : d ∉ B.ends c := fun n => same (dc n)
          simp [na, nb, nc] at f
      exact at_most_one (good.nodup_ends e) fun u mu v mv fu fv => code.once e le b lb eb u mu v mv (all u mu fu) (all v mv fv)
    omega

/-- **`a` meets no other error.**  All its detectors are loud, so the other edges of its silent set have three loud detectors and meet `a` once and `b` once.
But a silent set meets `a` an even number of times, `a` itself has three detectors, and it does not meet `b`. -/
theorem alone [good : B.Good] (code : B.Sparse) (thin : t = true → B.Thin) (left : Silent B s o) (h : Three B s o a b c t) (apart : ¬ B.Meet a b) (far : t = true → ¬ B.Meet a c) : False := by
  obtain ⟨la, lb, ab, oa, ob, third, fires⟩ := h
  obtain ⟨z, silent, za, early⟩ := left a la oa
  have ha := calm_loud (B := B) (s := s) a
  have sa := code.three a la
  have nb : ∀ d ∈ B.ends a, d ∉ B.ends b := fun d m n => apart ⟨d, m, n⟩
  have nc : ∀ d ∈ B.ends a, ¬ (t = true ∧ d ∈ B.ends c) := fun d m n => far n.1 ⟨d, m, n.2⟩
  have all : calm B s a = 0 := none_of fun d m => by
    have := nc d m
    rw [fires]; simp [m, nb d m]; exact fun y n => this ⟨y, n⟩
  -- another edge of the silent set is the third error, and it does not meet `b`; or it meets both once, and `a` has three detectors
  have others : ∀ i < B.graph.length, z i = true → i ≠ a → (∀ d ∈ B.ends a, d ∉ B.ends i) ∧ (∀ d ∈ B.ends b, d ∉ B.ends i) ∨
      (B.ends a).length = 3 ∧ (∃ u ∈ B.ends a, ∀ d ∈ B.ends a, d ∈ B.ends i ↔ d = u) ∧ ∃ u ∈ B.ends b, ∀ d ∈ B.ends b, d ∈ B.ends i ↔ d = u := by
    intro i li zi ia
    have ⟨oi, before⟩ := early i li zi ia
    have ib : i ≠ b := fun h => by rw [h, ob] at oi; exact nomatch oi
    have before := no_later before
    have hi := calm_loud (B := B) (s := s) i
    by_cases ic : t = true ∧ i = c
    · obtain ⟨yes, rfl⟩ := ic
      subst yes
      refine .inl ⟨fun d m n => far rfl ⟨d, m, n⟩, fun d m n => ?_⟩
      have size := (thin rfl).even i li a la
      have one : 0 < calm B s i := List.length_pos_of_mem (a := d) (List.mem_filter.2 ⟨n, by
        have na : d ∉ B.ends a := fun k => nb d k m
        rw [fires]; simp [na, m, n]⟩)
      omega
    · have once : ∀ f < B.graph.length, i ≠ f → ((B.ends i).filter fun d => d ∈ B.ends f).length ≤ 1 := fun f lf n =>
        at_most_one (good.nodup_ends i) fun u mu v mv hu hv => code.once i li f lf n u mu v mv (of_decide_eq_true hu) (of_decide_eq_true hv)
      have meets : loud B s i ≤ ((B.ends i).filter fun d => d ∈ B.ends a).length + (((B.ends i).filter fun d => d ∈ B.ends b).length + ((B.ends i).filter fun d => t && decide (d ∈ B.ends c)).length) := by
        refine Nat.le_trans (at_most_both (q := fun d => d ∈ B.ends a) (r := fun d => decide (d ∈ B.ends b) || (t && decide (d ∈ B.ends c))) fun d _ f => ?_)
          (Nat.add_le_add_left (at_most_both fun d _ f => by simpa using f) _)
        rw [fires] at f
        by_cases da : d ∈ B.ends a <;> by_cases db : d ∈ B.ends b <;> simp_all
      have oc : ((B.ends i).filter fun d => t && decide (d ∈ B.ends c)).length ≤ 1 := by
        cases t with
        | false => simp [List.filter_eq_nil_iff.2]
        | true => simpa using once c (third rfl).1 fun h => ic ⟨rfl, h⟩
      have oa := once a la ia; have ob := once b lb ib
      have same : ∀ f < B.graph.length, i ≠ f → 0 < ((B.ends i).filter fun d => d ∈ B.ends f).length → ∃ u ∈ B.ends f, ∀ d ∈ B.ends f, d ∈ B.ends i ↔ d = u := fun f lf n h =>
        have ⟨u, mu, nu⟩ := some_one h
        ⟨u, of_decide_eq_true nu, fun d m => ⟨fun k => code.once i li f lf n d k u mu m (of_decide_eq_true nu), fun k => k ▸ mu⟩⟩
      exact .inr ⟨by omega, same a la ia (by omega), same b lb ib (by omega)⟩
  -- there is such an edge
  have size : (B.ends a).length = 3 := by
    obtain ⟨d, m⟩ := List.exists_mem_of_length_pos (l := B.ends a) (by omega)
    obtain ⟨e, le, ea, ze, de⟩ := partner silent la za m
    exact ((others e le ze ea).resolve_left fun n => n.1 d m de).1
  have sum := congr (congrArg HXor.hXor (meets_evenly silent (B.ends a))) (meets_evenly silent (B.ends b))
  rw [← xorAll_xor, xorAll_congr (g := fun i => if i = a then 1 else 0) fun i m => ?_, xorAll_one (nodup_between _ _), if_pos (mem_between.2 ⟨Nat.zero_le _, la⟩)] at sum
  · exact nomatch sum
  · have li := (mem_between.1 m).2
    show _ = if i = a then 1 else 0
    by_cases ia : i = a
    · subst ia
      rw [if_pos rfl, meets_none (fun d m n => nb d n m), za, xorAll_congr (g := fun _ => 1) fun d m => by rw [has_eq, if_pos m]; rfl]
      match B.ends i, size with
      | [_, _, _], _ => simp
    · rw [if_neg ia]
      cases zi : z i with
      | false => simp only [Bool.toNat_false, Nat.mul_zero]; rw [xorAll_zero fun _ _ => rfl, xorAll_zero fun _ _ => rfl]; rfl
      | true =>
        rcases others i li zi ia with n | ⟨_, ⟨u, mu, hu⟩, v, mv, hv⟩
        · rw [meets_none n.1, meets_none n.2]; rfl
        · rw [Bool.toNat_true, meets_one (good.nodup_ends a) mu hu, meets_one (good.nodup_ends b) mv hv]; rfl

/-- Two errors are not both outside. -/
theorem not_both [good : B.Good] (code : B.Sparse) (thin : t = true → B.Thin) (left : Silent B s o) (h : Three B s o a b c t) : False := by
  by_cases share : B.Meet a b
  · obtain ⟨x, xa, xb⟩ := share
    by_cases xc : t = true ∧ x ∈ B.ends c
    · have ⟨yes, xc⟩ := xc
      obtain ⟨a3, e, le, xe, ea, eb, ec⟩ := star code left h xa xb yes xc
      have ⟨b3, _⟩ := star code left h.swap xb xa yes xc
      have ⟨lc, ac, bc⟩ := h.third yes
      exact (thin yes).thin x e le xe a h.la b h.lb c lc xa xb xc h.ab ac bc a3 b3 ea eb ec
    · -- `c` is not at `x`, and it meets three edges there: `a`, `b` and the one in the silent set of `a`
      obtain ⟨yes, a3, ⟨u, ua, uc⟩, e, le, ea, eb, xe, v, ve, vc⟩ := corner code left h xa xb xc
      obtain ⟨_, b3, ⟨w, wb, wc⟩, _⟩ := corner code left h.swap xb xa xc
      exact (thin yes).thin x c (h.third yes).1 (fun m => xc ⟨yes, m⟩) a h.la b h.lb e le xa xb xe h.ab ea.symm eb.symm a3 b3 ⟨u, uc, ua⟩ ⟨w, wc, wb⟩ ⟨v, vc, ve⟩
  · by_cases ma : t = true ∧ B.Meet a c
    · have apart : ¬ B.Meet b a := fun ⟨d, m, n⟩ => share ⟨d, n, m⟩
      exact alone code thin left h.swap apart fun yes mb => lonely code (thin yes) left h share yes ma.2 mb
    · exact alone code thin left h share fun yes m => ma ⟨yes, m⟩

/-! ## At most three errors -/

/-- If at most three edges are chosen and `a` and `b` are among them, there is at most one more. -/
theorem third_one {l : List Nat} (few : (l.filter T).length ≤ 3) (ma : a ∈ l) (mb : b ∈ l) (ab : a ≠ b) (ta : T a = true) (tb : T b = true) :
    ∃ c t, (t = true → c ∈ l ∧ a ≠ c ∧ b ≠ c ∧ 3 ≤ (l.filter T).length) ∧ ∀ i ∈ l, T i = (decide (i = a) ^^ decide (i = b) ^^ (t && decide (i = c))) := by
  by_cases more : ∃ c ∈ l, T c = true ∧ a ≠ c ∧ b ≠ c
  · obtain ⟨c, mc, tc, ac, bc⟩ := more
    refine ⟨c, true, fun _ => ⟨mc, ac, bc, not_longer (l₁ := [a, b, c]) (by simp [ab, ac, bc]) fun d m => ?_⟩, fun i mi => ?_⟩
    · simp at m; rcases m with rfl | rfl | rfl <;> exact List.mem_filter.2 ⟨by assumption, by assumption⟩
    by_cases ia : i = a
    · subst ia; simp [ta, ab, ac]
    · by_cases ib : i = b
      · subst ib; simp [tb, ab.symm, bc]
      · by_cases ic : i = c
        · subst ic; simp [tc, ia, ib]
        · cases ti : T i with
          | false => simp [ia, ib, ic]
          | true =>
            have := not_longer (l₁ := [a, b, c, i]) (l₂ := l.filter T) (by simp [ab, ac, bc]; exact ⟨fun h => ia h.symm, fun h => ib h.symm, fun h => ic h.symm⟩) fun d m => by
              simp at m; rcases m with rfl | rfl | rfl | rfl <;> exact List.mem_filter.2 ⟨by assumption, by assumption⟩
            simp at this; omega
  · refine ⟨a, false, fun h => (nomatch h), fun i mi => ?_⟩
    by_cases ia : i = a
    · subst ia; simp [ta, ab]
    · by_cases ib : i = b
      · subst ib; simp [tb, ab.symm]
      · cases ti : T i with
        | false => simp [ia, ib]
        | true => exact absurd ⟨i, mi, ti, fun h => ia h.symm, fun h => ib h.symm⟩ more

/-- **At most one of at most three errors is outside of the basis**, for each graph that is `Sparse`, and `Thin` if there are three. -/
theorem one_outside [good : B.Good] (code : B.Sparse) (few : B.graph.count T ≤ 3) (thin : 3 ≤ B.graph.count T → B.Thin) (left : Silent B (B.graph.syndrome T) o)
    (la : a < B.graph.length) (lb : b < B.graph.length) (ta : T a = true) (tb : T b = true) (oa : o a = true) (ob : o b = true) : a = b := by
  refine Classical.byContradiction fun ab => ?_
  obtain ⟨c, t, third, all⟩ := third_one few (List.mem_range.2 la) (List.mem_range.2 lb) ab ta tb
  refine not_both code (fun y => thin (third y).2.2.2) left (a := a) (b := b) (c := c) (t := t) ⟨la, lb, ab, oa, ob, fun y => ?_, fun d => ?_⟩
  · have ⟨x, y, z, _⟩ := third y; exact ⟨List.mem_range.1 x, y, z⟩
  · have bit := good.syndrome T d
    have one : ∀ e < B.graph.length, (xorAll (B.near d) fun i => (decide (i = e)).toNat) = (decide (d ∈ B.ends e)).toNat := fun e le => by
      rw [xorAll_congr (g := fun i => if i = e then 1 else 0) fun i _ => by by_cases h : i = e <;> simp [h], xorAll_one (Board.nodup_near d)]
      by_cases m : d ∈ B.ends e <;> simp [m, le]
    have last : (xorAll (B.near d) fun i => (t && decide (i = c)).toNat) = (t && decide (d ∈ B.ends c)).toNat := by
      cases yes : t with
      | false => exact xorAll_zero fun _ _ => rfl
      | true => exact one c (List.mem_range.1 (third yes).1)
    have three : ∀ x y z : Bool, (x ^^ y ^^ z).toNat = x.toNat ^^^ (y.toNat ^^^ z.toNat) := by decide
    rw [xorAll_congr fun i m => by rw [all i (List.mem_range.2 (Board.mem_near.1 m).1), three], xorAll_xor, xorAll_xor, one a la, one b lb, last, ← three] at bit
    exact (by decide : ∀ x y : Bool, x.toNat = y.toNat → x = y) _ _ bit

end Outside
end DecoderProof.IR.Named
