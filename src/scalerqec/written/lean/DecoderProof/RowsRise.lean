import DecoderProof.RowsWeigh
/-!
# How heights and slacks change

If no tight pair leads further, the heights of the outer blossoms rise by `t`, and those of the inner ones sink by `t`.  All rows of outer nodes stay
rows (`Stage.rise_row`), also if an inner blossom sinks to 0, and then this blossom is gone.  In this case the search starts again (`restart`).
What has been reached is not lost (`Stage.rise_kept`), and there are fewer blossoms outside of it (`rank_lt`).
-/
namespace DecoderProof.Rows
variable {k : Nat}

/-- The new heights. -/
def raised (h : Table k) (m : Fin k → Nat) (t : Nat) : Table k := fun u v =>
  if 0 < h u v ∨ (2 ≤ m u ∧ m u = m v) then if 2 ≤ m u then h u v + t else if m u = 1 ∧ u ≠ v then h u v - t else h u v else h u v

/-- The new slacks. -/
def eased (c h : Table k) (m : Fin k → Nat) (t : Nat) : Table k := fun u v =>
  if 0 < h u v ∨ (2 ≤ m u ∧ m u = m v) then c u v else
    c u v + t * ((if m u = 1 then 1 else 0) + if m v = 1 then 1 else 0) - t * ((if 2 ≤ m u then 1 else 0) + if 2 ≤ m v then 1 else 0)

/-- How much the number of a node changes. -/
def risen (m : Fin k → Nat) (t : Nat) (v : Fin k) : Int := if 2 ≤ m v then t else if m v = 1 then -t else 0

/-- `t` is not too much. -/
structure Change (c h : Table k) (m : Fin k → Nat) (t : Nat) : Prop where
  inner : ∀ u v, u ≠ v → m u = 1 → 0 < h u v → t ≤ h u v
  reach : ∀ u v, 2 ≤ m u → m v = 0 → t ≤ c u v
  outer : ∀ u v, 2 ≤ m u → 2 ≤ m v → m u ≠ m v → 2 * t ≤ c u v

variable {c h : Table k} {P : Fin k → Map k} {m : Fin k → Nat} {M : Map k} {r : Fin k} {t : Nat}

theorem raised_pos {u v : Fin k} (p : 0 < raised h m t u v) : 0 < h u v ∨ (2 ≤ m u ∧ m u = m v) := by
  refine Classical.byContradiction fun n => ?_
  unfold raised at p; rw [if_neg n] at p; exact n (.inl p)

namespace Stage
set_option linter.unusedSectionVars false
variable (S : Stage c h P m M r)
include S

theorem raised_same {u v : Fin k} (p : 0 < raised h m t u v) : m u = m v := (raised_pos p).elim (S.mark u v) (·.2)
theorem raised_outer {u v : Fin k} (hu : 2 ≤ m u) (e : m u = m v) : raised h m t u v = h u v + t := by
  unfold raised; rw [if_pos (.inr ⟨hu, e⟩), if_pos hu]
theorem raised_inner {u v : Fin k} (hu : m u = 1) (ne : u ≠ v) : raised h m t u v = h u v - t := by
  unfold raised; split
  · rw [if_neg (by omega), if_pos ⟨hu, ne⟩]
  · omega
theorem raised_zero {u v : Fin k} (hu : m u = 0) : raised h m t u v = h u v := by
  unfold raised; split
  · rw [if_neg (by omega), if_neg (by omega)]
  · rfl
theorem raised_own {v : Fin k} : h v v ≤ raised h m t v v := by
  unfold raised; have := S.heights.own v; grind

theorem raised_heights : Heights (raised h m t) := by
  have H := S.heights
  refine ⟨fun u v => ?_, fun v => Nat.lt_of_lt_of_le (H.own v) S.raised_own, fun u v w ne => ?_⟩
  · have := H.sym u v; have := S.mark u v; have := S.mark v u; unfold raised; grind
  · by_cases p : 0 < raised h m t u v ∧ 0 < raised h m t v w
    · have e1 := S.raised_same p.1; have e2 := S.raised_same p.2
      have := H.ultra u v w ne
      rcases Nat.lt_or_ge (m u) 2 with l | l
      · by_cases z : m u = 0
        · rw [S.raised_zero z, S.raised_zero (e1 ▸ z), S.raised_zero z]; exact this
        · have one : m u = 1 := by omega
          by_cases uv : u = v
          · subst uv; exact Nat.min_le_right _ _
          · by_cases vw : v = w
            · subst vw; exact Nat.min_le_left _ _
            · rw [S.raised_inner one uv, S.raised_inner (e1 ▸ one) vw, S.raised_inner one ne]; omega
      · rw [S.raised_outer l e1, S.raised_outer (e1 ▸ l) e2, S.raised_outer l (e1.trans e2)]; omega
    · omega

theorem eased_sym : ∀ u v, eased c h m t u v = eased c h m t v u := fun u v => by
  have := S.sym u v; have := S.heights.sym u v
  unfold eased; rw [this, S.sym u v, Nat.add_comm (if m u = 1 then 1 else 0), Nat.add_comm (if 2 ≤ m u then 1 else 0)]
  by_cases e : m u = m v
  · rw [e]
  · have : ¬ m v = m u := fun s => e s.symm
    simp only [e, this, and_false]

theorem eased_same {u v : Fin k} (p : 0 < h u v ∨ (2 ≤ m u ∧ m u = m v)) : eased c h m t u v = c u v := if_pos p
theorem eased_own {v : Fin k} : eased c h m t v v = c v v := if_pos (.inl (S.heights.own v))

theorem balanced {d : Table k} {Y : Fin k → Int} (B : Balanced d c h Y) (C : Change c h m t) :
    Balanced d (eased c h m t) (raised h m t) fun v => Y v + risen m t v := by
  intro u v ne
  have := B u v ne
  by_cases p : 0 < h u v ∨ (2 ≤ m u ∧ m u = m v)
  · have e : m u = m v := p.elim (S.mark u v) (·.2)
    rw [S.eased_same p]
    rcases Nat.lt_or_ge (m u) 2 with l | l
    · by_cases z : m u = 0
      · rw [S.raised_zero z]; simp only [risen, ← e, z]; simp; omega
      · have one : m u = 1 := by omega
        have := C.inner u v ne one (p.resolve_right (by omega))
        rw [S.raised_inner one ne]; simp only [risen, ← e, one]; simp; omega
    · rw [S.raised_outer l e]; simp only [risen, ← e, l, if_true]; omega
  · have h0 : h u v = 0 := by omega
    have := C.reach u v; have := C.reach v u; have := C.outer u v
    have := S.sym u v
    have e : raised h m t u v = 0 := by unfold raised; rw [if_neg p]; exact h0
    rw [e]
    show _ = _ + (Y u + risen m t u) + (Y v + risen m t v)
    unfold eased risen; rw [if_neg p]
    repeat' split
    all_goals omega

/-- The rows of the outer nodes stay rows. -/
theorem rise_row (C : Change c h m t) {u : Fin k} (hu : 2 ≤ m u) :
    Row (eased c h m t) (raised h m t) (P u) fun v => v = u ∨ (v ≠ r ∧ M v = v) := by
  have R := S.row u hu
  have H := S.heights
  refine ⟨R.twice, R.left, fun v => ?_, fun v w ne => ?_⟩
  · have z := R.tight v
    by_cases p : 0 < h v (P u v) ∨ (2 ≤ m v ∧ m v = m (P u v))
    · rw [S.eased_same p]; exact z
    · have o := S.outer u hu v; have i := S.inner u hu v; have n := S.partner_zero hu (x := v)
      have := C.reach
      unfold eased; rw [if_neg p, z]
      rcases Nat.lt_or_ge (m v) 2 with l | l
      · by_cases zero : m v = 0
        · simp [zero, n zero]
        · have one : m v = 1 := by omega
          have : 2 ≤ m (P u v) := (i one).resolve_left fun q => p (.inl q)
          simp [one, this, show ¬ m (P u v) = 1 by omega]
      · have : m (P u v) = 1 := (o l).resolve_left fun q => p (.inr ⟨l, q.symm⟩)
        simp [this, l, show ¬ m v = 1 by omega]
  · have once := R.once v w ne
    by_cases p : 0 < raised h m t v w
    · have e := S.raised_same p
      have cong {x : Fin k} : held (raised h m t) (P u) x = if P u x = x then 0 else raised h m t x (P u x) := rfl
      rcases Nat.lt_or_ge (m v) 2 with l | l
      · by_cases z : m v = 0
        · have {x : Fin k} (z : m x = 0) : held (raised h m t) (P u) x = held h (P u) x := by rw [cong, S.raised_zero z]; rfl
          rw [this z, this (e ▸ z), S.raised_zero z]; exact once
        · have one : m v = 1 := by omega
          have le {x : Fin k} (one : m x = 1) : held h (P u) x - t ≤ held (raised h m t) (P u) x := by
            rw [cong]; unfold held; split
            · omega
            · rw [S.raised_inner one fun s => ‹¬ _› s.symm]; exact Nat.le_refl _
          have := le one; have := le (e ▸ one); rw [S.raised_inner one ne]; omega
      · have up {x : Fin k} (l : 2 ≤ m x) : held (raised h m t) (P u) x = held h (P u) x + t ∨
            (held h (P u) x = 0 ∧ (P u x = x ∨ m (P u x) ≠ m x)) := by
          by_cases q : P u x = x
          · exact .inr ⟨held_own q, .inl q⟩
          · by_cases s : m x = m (P u x)
            · left; rw [cong, if_neg q, S.raised_outer l s]; unfold held; rw [if_neg q]
            · refine .inr ⟨?_, .inr fun e => s e.symm⟩
              unfold held; rw [if_neg q]
              exact Nat.eq_zero_of_not_pos fun a => s (S.mark _ _ a)
        have := S.leave u hu v w l e ne
        rw [S.raised_outer l e]
        rcases up l with a | ⟨a, a'⟩ <;> rcases up (x := w) (e ▸ l) with b | ⟨b, b'⟩
        · omega
        · omega
        · omega
        · exact (this a' (by rwa [e])).elim
    · omega

/-- What is left of a blossom is matched inside. -/
theorem rise_within (C : Change c h m t) (v : Fin k) : Within (eased c h m t) (raised h m t) (P v) v := by
  have W := S.within v
  have H := S.heights
  have H' : Heights (raised h m t) := S.raised_heights
  rcases Nat.lt_or_ge (m v) 2 with l | l
  · have old {x : Fin k} (p : 0 < raised h m t v x) : 0 < h v x := (raised_pos p).resolve_right (by omega)
    have up {x : Fin k} (hx : 0 < h v x) : held h (P v) x - t ≤ held (raised h m t) (P v) x ∧ (m v = 0 → held (raised h m t) (P v) x = held h (P v) x) := by
      have := S.mark v x hx
      unfold held; split
      · exact ⟨by omega, fun _ => rfl⟩
      · by_cases z : m v = 0
        · rw [S.raised_zero (by omega)]; exact ⟨by omega, fun _ => rfl⟩
        · rw [S.raised_inner (by omega) fun s => ‹¬ _› s.symm]; exact ⟨Nat.le_refl _, fun q => absurd q z⟩
    refine ⟨W.own, fun x p => ?_, fun x p => W.twice x (old p), fun x p => W.moved x (old p), fun x p => ?_, fun x y p q ne => ?_⟩
    · by_cases xv : x = v
      · subst xv; rw [W.own]; exact p
      · have once := W.once x v (old p) (H.own v) xv
        rw [held_own (f := P v) W.own, H.sym x v] at once
        have := up (old p)
        have pos : 0 < held (raised h m t) (P v) x := by
          by_cases z : m v = 0
          · rw [S.raised_zero z] at p; rw [this.2 z]; omega
          · rw [S.raised_inner (by omega) fun s => xv s.symm] at p; omega
        have : 0 < raised h m t x (P v x) := by
          unfold held at pos; split at pos
          · omega
          · exact pos
        exact H'.trans p this
    · rw [S.eased_same (.inl (H.trans (H.comm (old p)) (W.stays x (old p))))]; exact W.tight x (old p)
    · have once := W.once x y (old p) (old q) ne
      have a := up (old p); have b := up (old q)
      have mx := S.mark v x (old p)
      by_cases z : m v = 0
      · rw [S.raised_zero (by omega), a.2 z, b.2 z]; exact once
      · rw [S.raised_inner (by omega) ne]; omega
  · have R := S.row v l
    have R' := S.rise_row C l
    have own : P v v = v := (R.left v).2 (.inl rfl)
    refine ⟨own, fun x p => ?_, fun x _ => R.twice x, fun x p xv s => ?_, fun x _ => R'.tight x, fun x y _ _ ne => R'.once x y ne⟩
    · by_cases xv : x = v
      · subst xv; rw [own]; exact p
      · have e := S.raised_same p
        -- `v` is left out, so `x` has its partner in the same blossom
        have stay : P v x ≠ x ∧ m (P v x) = m v := by
          have := S.leave v l x v (by omega) e.symm xv
          refine Classical.byContradiction fun n => this ?_ (.inl own)
          by_cases a : P v x = x
          · exact .inl a
          · exact .inr fun b => n ⟨a, b.trans e.symm⟩
        rw [S.raised_outer l stay.2.symm]
        by_cases z : t = 0
        · subst z; rw [S.raised_outer l e] at p; exact W.stays x p
        · omega
    · have e := S.raised_same p
      rcases (R.left x).1 s with s | s
      · exact xv s
      · have := S.free x s.2 s.1; omega

theorem rise_alone : ∀ v, M v = v → v ≠ r → ∀ w, 0 < raised h m t v w → w = v := fun v f ne w p => by
  rw [S.raised_zero (S.free v f ne)] at p; exact S.alone v f ne w p

/-- **The search goes on** if no inner blossom has sunk to 0. -/
theorem rise (C : Change c h m t) (closed : ∀ u v, u ≠ v → m u = 1 → 0 < h u v → t < h u v) :
    Stage (eased c h m t) (raised h m t) P m M r := by
  have pos {a x : Fin k} (one : m a = 1) : 0 < raised h m t a x ↔ 0 < h a x := by
    refine ⟨fun p => (raised_pos p).resolve_right (by omega), fun p => ?_⟩
    by_cases e : a = x
    · subst e; exact Nat.lt_of_lt_of_le p S.raised_own
    · have := closed a x e one p; rw [S.raised_inner one e]; omega
  refine ⟨S.raised_heights, S.eased_sym, fun _ _ => S.raised_same, S.rise_within C, S.root, S.free, S.rise_alone, fun _ => S.rise_row C, S.leave, S.outer,
    fun u hu v one => (S.inner u hu v one).imp_left (pos one).2, S.other, fun a one => ?_⟩
  obtain ⟨p, q, two⟩ := S.two a one
  exact ⟨p, q, fun u hu x hx out => two u hu x ((pos one).1 hx) (Nat.eq_zero_of_not_pos fun s => by have := (pos one).2 s; omega)⟩

/-- **What has been reached is not lost.**  A node that has a row is outer whenever the heights change, and its row stays a row. -/
theorem rise_kept {d : Table k} {Y : Fin k → Int} (B : Balanced d c h Y) (C : Change c h m t) (diag : ∀ v, c v v = 0) (pos : 0 < t) {u : Fin k} {f : Map k}
    (R : Row c h f fun v => v = u ∨ (v ≠ r ∧ M v = v)) :
    2 ≤ m u ∧ Row (eased c h m t) (raised h m t) f fun v => v = u ∨ (v ≠ r ∧ M v = v) := by
  have := S.root
  have most (v : Fin k) : risen m t v ≤ t ∧ (risen m t v = t → 2 ≤ m v) := by unfold risen; grind
  have root : risen m t r = t := if_pos S.root
  have := Row.rises S.heights S.raised_heights B (S.balanced B C) (fun v => by rw [S.eased_own]; exact diag v) R (S.row r S.root) (S.rise_row C S.root)
    (fun v q => by have := S.free v q.2 q.1; simp [risen, this]) (by have := (most u).1; omega)
  exact ⟨(most u).2 (by omega), this.2⟩

end Stage

/-! ## The start of a search -/

/-- What holds between two searches, and whenever the search from `r` starts again.  `d` are the costs, and `M` is the matching. -/
structure Base (d c h : Table k) (P : Fin k → Map k) (M : Map k) (r : Fin k) (Y : Fin k → Int) : Prop where
  heights : Heights h
  sym : ∀ u v, c u v = c v u
  diag : ∀ v, c v v = 0
  within : ∀ v, Within c h (P v) v
  own : M r = r
  row : Row c h M fun v => v = r ∨ (v ≠ r ∧ M v = v)
  alone : ∀ v, M v = v → v ≠ r → ∀ w, 0 < h v w → w = v
  balanced : Balanced d c h Y
  still : ∀ v, M v = v → v ≠ r → Y v = 0

/-- The marks at the start: only the blossom of `r` is reached. -/
def fresh (h : Table k) (r : Fin k) : Fin k → Nat := fun v => if 0 < h r v then r + 2 else 0

variable {d : Table k} {Y : Fin k → Int}

/-- **A search can start**: the nodes in the blossom of `r` get the rows that leave it out. -/
theorem Base.start (A : Base d c h P M r Y) : Stage c h (spread h P r M) (fresh h r) M r := by
  have H := A.heights
  have R := A.row
  -- the matching does not leave the blossom of `r`
  have stays {x : Fin k} (hx : 0 < h r x) : 0 < h r (M x) := by
    by_cases e : x = r
    · subst e; rw [A.own]; exact hx
    · have := R.once x r e
      rw [held_own A.own, H.sym x r] at this
      have pos : 0 < held h M x := by omega
      unfold held at pos; split at pos
      · omega
      · exact H.trans hx pos
  have goes {x : Fin k} (hx : ¬ 0 < h r x) : ¬ 0 < h r (M x) := fun p => hx (by have := stays p; rwa [R.twice] at this)
  have val (v x : Fin k) : spread h P r M v x = if 0 < h r v ∧ ¬ 0 < h r x then M x else P v x := rfl
  have mark {v : Fin k} (hv : 2 ≤ fresh h r v) : 0 < h r v := by unfold fresh at hv; split at hv; assumption; omega
  have zero {v : Fin k} (hv : ¬ 0 < h r v) : fresh h r v = 0 := if_neg hv
  have two {v : Fin k} (hv : 0 < h r v) : fresh h r v = r + 2 := if_pos hv
  have free {v : Fin k} (f : v ≠ r ∧ M v = v) : ¬ 0 < h r v := fun p => f.1 (A.alone v f.2 f.1 r (H.comm p)).symm
  have rows {u : Fin k} (hu : 0 < h r u) : Row c h (spread h P r M u) fun v => v = u ∨ (v ≠ r ∧ M v = v) := by
    have W := A.within u
    have to {x : Fin k} (hx : 0 < h r x) : 0 < h u x := H.trans (H.comm hu) hx
    have fr {x : Fin k} (hx : 0 < h u x) : 0 < h r x := H.trans hu hx
    have i {x : Fin k} (hx : 0 < h r x) : spread h P r M u x = P u x := by rw [val, if_neg fun s => s.2 hx]
    have o {x : Fin k} (hx : ¬ 0 < h r x) : spread h P r M u x = M x := by rw [val, if_pos ⟨hu, hx⟩]
    refine ⟨fun x => ?_, fun x => ?_, fun x => ?_, fun x y ne => ?_⟩ <;> by_cases hx : 0 < h r x
    · rw [i hx, i (fr (W.stays x (to hx)))]; exact W.twice x (to hx)
    · rw [o hx, o (goes hx)]; exact R.twice x
    · rw [i hx]
      exact ⟨fun e => .inl (Classical.byContradiction fun n => W.moved x (to hx) n e), fun e => e.elim (fun e => e ▸ W.own) fun f => absurd hx (free f)⟩
    · rw [o hx]
      have xr : x ≠ r := fun e => hx (e ▸ H.own r)
      refine (R.left x).trans ⟨fun e => .inr (e.resolve_left xr), fun e => .inr (e.resolve_left fun e => hx (e ▸ hu))⟩
    · rw [i hx]; exact W.tight x (to hx)
    · rw [o hx]; exact R.tight x
    · by_cases p : 0 < h x y
      · have hy := H.trans hx p
        rw [held_congr (i hx), held_congr (i hy)]; exact W.once x y (to hx) (to hy) ne
      · omega
    · by_cases p : 0 < h x y
      · have hy : ¬ 0 < h r y := fun q => hx (H.trans q (H.comm p))
        rw [held_congr (o hx), held_congr (o hy)]; exact R.once x y ne
      · omega
  have root := two (H.own r)
  refine ⟨H, A.sym, fun u v p => ?_, fun v => ?_, by omega, fun v f ne => zero (free ⟨ne, f⟩), A.alone, fun u hu => rows (mark hu), fun u hu v w hv e ne ev ew => ?_,
    fun u hu v hv => ?_, fun u hu v one => ?_, fun u hu v z => ?_, fun a one => ?_⟩
  · have : 0 < h r u ↔ 0 < h r v := ⟨fun q => H.trans q p, fun q => H.trans q (H.comm p)⟩
    unfold fresh; simp only [this]
  · by_cases hv : 0 < h r v
    · refine (A.within v).congr H fun x p => ?_
      rw [val, if_neg fun s => s.2 (H.trans hv p)]
    · have : spread h P r M v = P v := by funext x; rw [val, if_neg fun s => hv s.1]
      rw [this]; exact A.within v
  · -- only the node that is left out has no partner in the blossom
    have hu := mark hu
    have only {x : Fin k} (hx : 0 < h r x) (ex : spread h P r M u x = x ∨ fresh h r (spread h P r M u x) ≠ fresh h r x) : x = u := by
      have W := (A.within u)
      have ux := H.trans (H.comm hu) hx
      have i : spread h P r M u x = P u x := by rw [val, if_neg fun s => s.2 hx]
      refine Classical.byContradiction fun n => ?_
      rcases ex with q | q
      · rw [i] at q; exact W.moved x ux n q
      · rw [i, two hx, two (H.trans hu (W.stays x ux))] at q; exact q rfl
    have hv := mark hv
    have hw : 0 < h r w := Classical.byContradiction fun n => by rw [two hv, zero n] at e; omega
    exact ne ((only hv ev).trans (only hw (by rw [← e]; exact ew)).symm)
  · have hu := mark hu; have hv := mark hv
    have i : spread h P r M u v = P u v := by rw [val, if_neg fun s => s.2 hv]
    left; rw [i, two hv, two (H.trans hu ((A.within u).stays v (H.trans (H.comm hu) hv)))]
  · unfold fresh at one; split at one <;> omega
  · have hv : ¬ 0 < h r v := fun p => by rw [two p] at z; omega
    rw [val, if_pos ⟨mark hu, hv⟩]
  · unfold fresh at one; split at one <;> omega

/-- **The heights and slacks have changed**, and the search can start again. -/
theorem Base.rise {P' : Fin k → Map k} (A : Base d c h P M r Y) (S : Stage c h P' m M r) (C : Change c h m t) :
    Base d (eased c h m t) (raised h m t) P' M r fun v => Y v + risen m t v := by
  refine ⟨S.raised_heights, S.eased_sym, fun v => by rw [S.eased_own]; exact A.diag v, S.rise_within C, A.own, ?_, S.rise_alone, S.balanced A.balanced C,
    fun v f ne => ?_⟩
  · by_cases z : t = 0
    · have e1 : eased c h m t = c := by
        funext u v; subst z; unfold eased; split <;> simp
      have e2 : raised h m t = h := by
        funext u v; subst z; unfold raised; split
        · split
          · rfl
          · split <;> rfl
        · rfl
      rw [e1, e2]; exact A.row
    · exact (S.rise_kept A.balanced C A.diag (by omega) A.row).2
  · have := S.free v f ne
    have := A.still v f ne
    simp [risen, *]

/-! ## How many there are -/

open Classical in
/-- How many nodes have the property. -/
noncomputable def tally (p : Fin k → Prop) : Nat := (List.finRange k).countP fun v => decide (p v)

theorem tally_le {p q : Fin k → Prop} (h : ∀ v, p v → q v) : tally p ≤ tally q :=
  List.countP_mono_left fun v _ e => by simp only [decide_eq_true_eq] at e ⊢; exact h v e

theorem tally_all (p : Fin k → Prop) : tally p ≤ k := by
  classical
  have := List.countP_le_length (l := List.finRange k) (p := fun v => decide (p v))
  rwa [List.length_finRange] at this

theorem tally_pos {p : Fin k → Prop} {a : Fin k} (pa : p a) : 0 < tally p := by
  unfold tally
  exact List.countP_pos_iff.2 ⟨a, List.mem_finRange a, by simp only [decide_eq_true_eq]; exact pa⟩

theorem tally_lt {p q : Fin k → Prop} (h : ∀ v, p v → q v) {a : Fin k} (qa : q a) (pa : ¬ p a) : tally p < tally q := by
  classical
  have all : ∀ l : List (Fin k), a ∈ l → l.countP (fun v => decide (p v)) < l.countP fun v => decide (q v) := by
    intro l
    induction l with
    | nil => intro m; cases m
    | cons b l ih =>
      intro m
      have le : l.countP (fun v => decide (p v)) ≤ l.countP fun v => decide (q v) :=
        List.countP_mono_left fun v _ e => by simp only [decide_eq_true_eq] at e ⊢; exact h v e
      rw [List.countP_cons, List.countP_cons]
      have := h b
      by_cases e : a = b
      · subst e; simp [qa, pa]; omega
      · have := ih ((List.mem_cons.1 m).resolve_left e)
        by_cases pb : p b <;> by_cases qb : q b <;> simp [pb, qb] <;> first | omega | exact absurd (h b pb) qb
  exact all _ (List.mem_finRange a)

/-- The first node with a property. -/
theorem first_of {p : Fin k → Prop} (some : ∃ v, p v) : ∃ v, p v ∧ ∀ w, p w → v ≤ w := by
  obtain ⟨v, hv⟩ := some
  induction n : v.val using Nat.strongRecOn generalizing v with
  | ind n ih =>
    by_cases h : ∃ w, p w ∧ w < v
    · obtain ⟨w, hw, lt⟩ := h
      exact ih w.val (by omega) w hw rfl
    · exact ⟨v, hv, fun w hw => Classical.byContradiction fun g => h ⟨w, hw, by omega⟩⟩

/-- How many nodes without `O` are not the first ones of their blossoms. -/
noncomputable def rank (h : Table k) (O : Fin k → Prop) : Nat := tally fun v => ¬ O v ∧ ∃ w, w < v ∧ 0 < h v w ∧ ¬ O w

theorem rank_le {h h' : Table k} {O O' : Fin k → Prop} (more : ∀ v, O v → O' v) (less : ∀ v w, 0 < h' v w → ¬ O' v → ¬ O' w → 0 < h v w) :
    rank h' O' ≤ rank h O := tally_le fun v ⟨o, w, lt, p, ow⟩ => ⟨fun q => o (more v q), w, lt, less v w p o ow, fun q => ow (more w q)⟩

/-- **If a blossom opens, the rank gets less.** -/
theorem rank_lt {h h' : Table k} {O O' : Fin k → Prop} (H : Heights h) (H' : Heights h') (more : ∀ v, O v → O' v)
    (less : ∀ v w, 0 < h' v w → ¬ O' v → ¬ O' w → 0 < h v w) {u v : Fin k} (ou : ¬ O' u) (ov : ¬ O' v) (p : 0 < h u v) (z : h' u v = 0) :
    rank h' O' < rank h O := by
  obtain ⟨a, ⟨oa, ha⟩, la⟩ := first_of (p := fun w => ¬ O' w ∧ 0 < h u w) ⟨u, ou, H.own u⟩
  have some : ∃ x, (¬ O' x ∧ 0 < h u x) ∧ h' a x = 0 := by
    refine Classical.byContradiction fun no => ?_
    have pu : 0 < h' a u := Nat.pos_of_ne_zero fun e => no ⟨u, ⟨ou, H.own u⟩, e⟩
    have pv : 0 < h' a v := Nat.pos_of_ne_zero fun e => no ⟨v, ⟨ov, p⟩, e⟩
    have := H'.trans (H'.comm pu) pv; omega
  obtain ⟨b, ⟨⟨ob, hb⟩, zb⟩, lb⟩ := first_of some
  have ab : a < b := by
    have := la b ⟨ob, hb⟩
    have : a ≠ b := fun e => by have := H'.own a; rw [← e] at zb; omega
    omega
  refine tally_lt (a := b) (fun v ⟨o, w, lt, p, ow⟩ => ⟨fun q => o (more v q), w, lt, less v w p o ow, fun q => ow (more w q)⟩)
    ⟨fun q => ob (more b q), a, ab, H.trans (H.comm hb) ha, fun q => oa (more a q)⟩ fun ⟨_, w, lt, q, ow⟩ => ?_
  have hw : 0 < h u w := H.trans hb (less b w q ob ow)
  have : ¬ h' a w = 0 := fun e => by have := lb w ⟨⟨ow, hw⟩, e⟩; omega
  have := H'.trans (Nat.pos_of_ne_zero this) (H'.comm q); omega

end DecoderProof.Rows
