import DecoderProof.RowsRise
/-!
# From one search to the next

`Rest` is what holds between two searches: all rows inside of the blossoms, the matching with tight pairs, and bounds of all numbers.  `Head` is
what holds whenever the search from `r` starts again.  The numbers stay small, because the number of `r` is at most twice the largest cost: there is
another node without a partner (`Rest.another`), whose number is still 0.
-/
namespace DecoderProof.Rows
variable {k : Nat}

/-- What holds between two searches.  No cost is above `D`, and all searches so far have raised a height by at most `W`. -/
structure Rest (D W : Nat) (d c h : Table k) (P : Fin k → Map k) (M : Map k) (Y : Fin k → Int) : Prop where
  heights : Heights h
  sym : ∀ u v, c u v = c v u
  diag : ∀ v, c v v = 0
  within : ∀ v, Within c h (P v) v
  row : Row c h M fun v => M v = v
  alone : ∀ v, M v = v → ∀ w, 0 < h v w → w = v
  balanced : Balanced d c h Y
  still : ∀ v, M v = v → Y v = 0
  high : ∀ u v, h u v ≤ 1 + W
  slack : ∀ u v, c u v ≤ 2 * D + 2 * W

/-- What holds whenever the search from `r` starts again.  Each node in `U` has been reached and has a row. -/
structure Head (D W : Nat) (d c h : Table k) (P : Fin k → Map k) (M : Map k) (r : Fin k) (U : Fin k → Prop) (Y : Fin k → Int) : Prop where
  base : Base d c h P M r Y
  kept : ∀ u, U u → ∃ f, Row c h f fun v => v = u ∨ (v ≠ r ∧ M v = v)
  pos : 0 ≤ Y r
  high : ∀ u v, (h u v : Int) ≤ 1 + W + Y r
  slack : ∀ u v, (c u v : Int) ≤ 2 * D + 2 * W + 2 * Y r

variable {D W : Nat} {d c h : Table k} {P P' : Fin k → Map k} {M : Map k} {r : Fin k} {U : Fin k → Prop} {Y : Fin k → Int} {m : Fin k → Nat} {t : Nat}

theorem Rest.more {W' : Nat} (R : Rest D W d c h P M Y) (le : W ≤ W') : Rest D W' d c h P M Y :=
  { R with high := fun u v => Nat.le_trans (R.high u v) (by omega), slack := fun u v => Nat.le_trans (R.slack u v) (by omega) }

/-- One more search. -/
theorem Rest.head (R : Rest D W d c h P M Y) (own : M r = r) : Head D W d c h P M r (fun _ => False) Y := by
  have z := R.still r own
  refine ⟨⟨R.heights, R.sym, R.diag, R.within, own, ?_, fun v f _ => R.alone v f, R.balanced, fun v f _ => R.still v f⟩, fun u q => q.elim, by omega,
    fun u v => by have := R.high u v; omega, fun u v => by have := R.slack u v; omega⟩
  have := R.row
  refine ⟨this.twice, fun v => (this.left v).trans ⟨fun e => ?_, fun e => e.elim (fun e => e ▸ own) (·.2)⟩, this.tight, this.once⟩
  by_cases q : v = r
  · exact .inl q
  · exact .inr ⟨q, e⟩

/-- The number of nodes is even, so another node has no partner, too. -/
theorem another (even : k % 2 = 0) (twice : ∀ v, M (M v) = v) (own : M r = r) : ∃ e, e ≠ r ∧ M e = e := by
  refine Classical.byContradiction fun no => ?_
  have nd := List.nodup_finRange k
  have all (v : Fin k) : v ∈ List.finRange k := List.mem_finRange v
  have := even_of_pairs twice _ ((List.finRange k).erase r) rfl (nd.erase _) (fun v i => by
    have i := (nd.mem_erase_iff).1 i
    exact (nd.mem_erase_iff).2 ⟨fun e => i.1 (by rw [← twice v, e, own]), all _⟩) fun v i e => no ⟨v, ((nd.mem_erase_iff).1 i).1, e⟩
  have l := List.length_erase_of_mem (all r)
  have := r.isLt
  rw [List.length_finRange] at l; omega

theorem raised_none : raised h m 0 = h := by
  funext u v; unfold raised; split
  · split
    · rfl
    · split <;> rfl
  · rfl
theorem eased_none : eased c h m 0 = c := by funext u v; unfold eased; split <;> simp

/-- The bounds after a change. -/
theorem Head.rise (H : Head D W d c h P M r U Y) (S : Stage c h P' m M r) (C : Change c h m t) :
    Head D W d (eased c h m t) (raised h m t) P' M r U fun v => Y v + risen m t v := by
  have up : risen m t r = t := if_pos S.root
  refine ⟨H.base.rise S C, fun u hu => ?_, by have := H.pos; omega, fun u v => ?_, fun u v => ?_⟩
  · obtain ⟨f, R⟩ := H.kept u hu
    by_cases z : t = 0
    · subst z; rw [raised_none, eased_none]; exact ⟨f, R⟩
    · exact ⟨f, (S.rise_kept H.base.balanced C H.base.diag (by omega) R).2⟩
  · have := H.high u v
    have : raised h m t u v ≤ h u v + t := by unfold raised; repeat' split
                                              all_goals omega
    omega
  · have := H.slack u v
    have : eased c h m t u v ≤ c u v + 2 * t := by
      unfold eased; repeat' split
      all_goals omega
    omega

theorem Head.rows (H : Head D W d c h P M r U Y) (within : ∀ v, Within c h (P' v) v) : Head D W d c h P' M r U Y :=
  ⟨{ H.base with within := within }, H.kept, H.pos, H.high, H.slack⟩

/-- The slack to a node that has no partner bounds the number of `r`. -/
theorem Head.least (H : Head D W d c h P M r U Y) (dle : ∀ u v, d u v ≤ D) {e : Fin k} (ne : e ≠ r) (free : M e = e) : (c r e : Int) + Y r ≤ 2 * D := by
  have b := H.base.balanced r e ne.symm
  have z := H.base.still e free ne
  have : h r e = 0 := Nat.eq_zero_of_not_pos fun p => ne (H.base.alone e free ne r (H.base.heights.comm p)).symm
  have := dle r e
  omega

theorem Head.top (H : Head D W d c h P M r U Y) (even : k % 2 = 0) (dle : ∀ u v, d u v ≤ D) : Y r ≤ 2 * D := by
  obtain ⟨x, ne, free⟩ := another even H.base.row.twice H.base.own
  have := H.least dle ne free
  omega

/-- **The end of a search**: `r` and `b` have a partner now, and no other node has lost its partner. -/
theorem Head.done (H : Head D W d c h P M r U Y) (within : ∀ v, Within c h (P' v) v) (most : Y r ≤ 2 * D) {b : Fin k} {M' : Map k}
    (R : Row c h M' fun x => x ≠ r ∧ x ≠ b ∧ M x = x) : Rest D (W + 2 * D) d c h P' M' Y ∧ M' r ≠ r ∧ ∀ v, M' v = v → M v = v := by
  refine ⟨⟨H.base.heights, H.base.sym, H.base.diag, within, ⟨R.twice, fun v => .rfl, R.tight, R.once⟩, fun v f => ?_, H.base.balanced, fun v f => ?_,
    fun u v => by have := H.high u v; omega, fun u v => by have := H.slack u v; omega⟩, fun e => ((R.left r).1 e).1 rfl, fun v e => ((R.left v).1 e).2.2⟩
  · have := (R.left v).1 f; exact H.base.alone v this.2.2 this.1
  · have := (R.left v).1 f; exact H.base.still v this.2.2 this.1

/-- **A blossom has opened**: all outer nodes keep their rows, and the rank is less. -/
theorem Head.opened (H : Head D W d c h P M r U Y) (S : Stage c h P' m M r) (C : Change c h m t) {u v : Fin k} (ne : u ≠ v) (one : m u = 1)
    (p : 0 < h u v) (e : h u v = t) : Head D W d (eased c h m t) (raised h m t) P' M r (fun x => 2 ≤ m x) (fun v => Y v + risen m t v) ∧
      rank (raised h m t) (fun x => 2 ≤ m x) < rank h fun x => U x ∨ 2 ≤ m x := by
  have H' := H.rise S C
  refine ⟨⟨H'.base, fun u hu => ⟨_, S.rise_row C hu⟩, H'.pos, H'.high, H'.slack⟩, rank_lt S.heights S.raised_heights (fun v q => ?_)
    (fun v w q o _ => ((raised_pos q).resolve_right fun q => o q.1)) (u := u) (v := v) (by omega) (by have := S.mark u v p; omega) p ?_⟩
  · refine q.elim (fun q => ?_) id
    obtain ⟨f, R⟩ := H.kept v q
    exact (S.rise_kept H.base.balanced C H.base.diag (by omega) R).1
  · rw [S.raised_inner one ne]; omega

/-- **The pair with the least slack is tight now.** -/
theorem Head.tight (H : Head D W d c h P M r U Y) (S : Stage c h P' m M r) (dsym : ∀ u v, d u v = d v u) {a b : Fin k} (ha : 2 ≤ m a) (hb : m b ≠ 1)
    (ne : m b ≠ m a) (e : c a b >>> (if 2 ≤ m b then 1 else 0) = t) : eased c h m t a b = 0 := by
  have z : h a b = 0 := Nat.eq_zero_of_not_pos fun p => ne (S.mark a b p).symm
  unfold eased
  rw [if_neg (by omega), if_neg (show ¬ m a = 1 by omega), if_neg hb, if_pos ha]
  by_cases q : 2 ≤ m b
  · have := outer_even S.heights dsym H.base.balanced (F := fun v => v ≠ r ∧ M v = v) (fun v f => H.base.still v f.2 f.1) (fun e : a = b => ne (by rw [e]))
      (S.row a ha) (S.row b q)
    rw [if_pos q] at e ⊢
    have : c a b >>> 1 = c a b / 2 := Nat.shiftRight_eq_div_pow _ 1
    omega
  · rw [if_neg q] at e ⊢
    have : c a b >>> 0 = c a b := rfl
    omega

theorem rank_less (even : 0 < k) : rank h U < k := by
  have := tally_lt (k := k) (p := fun v => ¬ U v ∧ ∃ w, w < v ∧ 0 < h v w ∧ ¬ U w) (q := fun _ => True) (fun _ _ => trivial) (a := ⟨0, even⟩) trivial
    fun ⟨_, w, lt, _⟩ => Nat.not_lt_zero _ (show w.val < 0 from lt)
  exact Nat.lt_of_lt_of_le this (tally_all _)

/-- How many nodes have no partner. -/
noncomputable def loose (M : Map k) : Nat := tally fun v => M v = v

theorem loose_even (even : k % 2 = 0) (twice : ∀ v, M (M v) = v) : loose M % 2 = 0 := by
  have mem (v : Fin k) : v ∈ (List.finRange k).filter (fun v => !decide (M v = v)) ↔ M v ≠ v := by simp
  have := even_of_pairs twice _ _ rfl ((List.nodup_finRange k).filter _) (fun v i => (mem _).2 fun e => (mem v).1 i (by rw [twice] at e; exact e.symm))
    fun v i => (mem v).1 i
  have all := List.length_eq_countP_add_countP (fun v => decide (M v = v)) (l := List.finRange k)
  rw [List.length_finRange, List.countP_eq_length_filter (p := fun v => decide ¬ _)] at all
  have same : (fun v => decide ¬ decide (M v = v) = true) = fun v => !decide (M v = v) := by funext v; by_cases h : M v = v <;> simp [h]
  rw [same] at all
  have : loose M = (List.finRange k).countP fun v => decide (M v = v) := by
    unfold loose tally; congr 1; funext v; exact decide_eq_decide.2 .rfl
  omega

/-- **Each search takes two nodes away**, because the number of nodes without a partner stays even. -/
theorem loose_less (even : k % 2 = 0) (twice : ∀ v, M (M v) = v) {M' : Map k} (twice' : ∀ v, M' (M' v) = v) (more : ∀ v, M' v = v → M v = v) (own : M r = r)
    (now : M' r ≠ r) : loose M' + 2 ≤ loose M := by
  have a : loose M' < loose M := tally_lt more (a := r) own now
  have b := loose_even even twice
  have c := loose_even even twice'
  omega

end DecoderProof.Rows
