import ScalerCore.RefineSteps

/-!
# Lists of events

The kernels `dedupe`, `apply` and `weigh` share the loop `forEvents`, which visits the events shot after
shot. `runs_forEvents` is the rule for this loop. The rest are facts about `Model.first` (where a shot's
events begin), `Model.eventsOf` (a shot's events as a list) and `Model.keepFirst`.
-/

set_option linter.constructorNameAsVariable false

namespace ScalerCore.Kernel

open ScalerCore.MiniC

/-! ### Where the events are -/

theorem first_succ (cnt : Array UInt64) (i : Nat) :
    Model.first cnt (i + 1) = Model.first cnt i + (cnt.getD i 0).toNat := by
  simp [Model.first, List.range_succ]

theorem first_mono (cnt : Array UInt64) {i j : Nat} (h : i ≤ j) : Model.first cnt i ≤ Model.first cnt j := by
  induction h with
  | refl => exact Nat.le_refl _
  | step _ ih => rw [first_succ]; omega

/-- Event `k` of shot `i` lies before the end of the list. -/
theorem first_add_lt {cnt : Array UInt64} {i k shots : Nat} (hi : i < shots) (hk : k < (cnt.getD i 0).toNat) :
    Model.first cnt i + k < Model.first cnt shots :=
  Nat.lt_of_lt_of_le (by rw [first_succ]; omega) (first_mono cnt hi)

/-- No two events share a position. -/
theorem first_add_inj {cnt : Array UInt64} {i k i' k' : Nat} (hk : k < (cnt.getD i 0).toNat)
    (hk' : k' < (cnt.getD i' 0).toNat) (h : Model.first cnt i + k = Model.first cnt i' + k') : i = i' ∧ k = k' := by
  have key : ∀ {a b p q : Nat}, p < (cnt.getD a 0).toNat → Model.first cnt a + p = Model.first cnt b + q → ¬ a < b :=
    fun hp h hab => by have := first_add_lt hab hp; omega
  have : i = i' := by have := key hk h; have := key hk' h.symm; omega
  subst this; exact ⟨rfl, by omega⟩

theorem getElem?_eventsOf (cnt ev : Array UInt64) (i k : Nat) : (Model.eventsOf cnt ev i)[k]? =
    if k < (cnt.getD i 0).toNat then some (ev.getD (Model.first cnt i + k) 0).toNat else none := by
  rw [Model.eventsOf, List.getElem?_map]
  by_cases h : k < (cnt.getD i 0).toNat
  · rw [List.getElem?_range h, if_pos h]; rfl
  · rw [List.getElem?_eq_none (by rw [List.length_range]; omega), if_neg h]; rfl

/-- One more event of shot `i`. -/
theorem take_succ_eventsOf (cnt ev : Array UInt64) {i k : Nat} (h : k < (cnt.getD i 0).toNat) :
    (Model.eventsOf cnt ev i).take (k + 1) =
      (Model.eventsOf cnt ev i).take k ++ [(ev.getD (Model.first cnt i + k) 0).toNat] := by
  rw [List.take_add_one, getElem?_eventsOf, if_pos h]; rfl

/-- All events of shot `i`. -/
theorem take_eventsOf (cnt ev : Array UInt64) (i : Nat) :
    (Model.eventsOf cnt ev i).take (cnt.getD i 0).toNat = Model.eventsOf cnt ev i :=
  List.take_of_length_le (by rw [Model.eventsOf, List.length_map, List.length_range]; exact Nat.le_refl _)

/-! ### The event loop -/

/-- The variables that `forEvents` itself assigns to. -/
def counters : List V := [.e, .i, .n, .k, .c]

theorem forEvents_parts (before body after : Stmt V A) :
    before.Part (forEvents before body after) ∧ body.Part (forEvents before body after) ∧
      after.Part (forEvents before body after) ∧ counters ⊆ (forEvents before body after).scalars := by
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_⟩ <;> intro x hx
  case refine_7 =>
    simp only [counters, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl <;> simp [forEvents, block, Stmt.scalars]
  all_goals simp [forEvents, block, Stmt.scalars, Stmt.arrays, hx]

/-- **The event loop.** `I i t` says what holds in state `t` before shot `i`, and `J i k t` before event `k`
of shot `i`. They must not mention the `counters` of the loop, and the three parts of its body must not assign to
these. `body` finds the number of its shot in `i`, the position of its event in `e` and its column in `c`. -/
theorem runs_forEvents {before body after p : Stmt V A} {s t : State V A} {Q : State V A → Prop} (I : Nat → State V A → Prop)
    (J : Nat → Nat → State V A → Prop) (F : p.During s t) (valid : s.Valid ty)
    (cnt : (s.var .shots).toNat ≤ (s.arr .cnt).size) (ev : Model.first (s.arr .cnt) (s.var .shots).toNat ≤ (s.arr .ev).size)
    (start : I 0 t)
    (hbefore : ∀ i t, i < (s.var .shots).toNat → p.During s t → t.var .i = UInt64.ofNat i → I i t → before.Runs ty t (J i 0))
    (hbody : ∀ i k t, i < (s.var .shots).toNat → k < ((s.arr .cnt).getD i 0).toNat → p.During s t → t.var .i = UInt64.ofNat i →
      (t.var .e).toNat = Model.first (s.arr .cnt) i + k → t.var .c = (t.arr .ev).getD (Model.first (s.arr .cnt) i + k) 0 →
      J i k t → body.Runs ty t (J i (k + 1)))
    (hafter : ∀ i t, i < (s.var .shots).toNat → p.During s t → t.var .i = UInt64.ofNat i →
      J i ((s.arr .cnt).getD i 0).toNat t → after.Runs ty t (I (i + 1)))
    (done : ∀ t, p.During s t → I (s.var .shots).toNat t → Q t)
    (params : V.shots ∉ p.scalars ∧ A.cnt ∉ p.arrays := by decide)
    (free : ∀ x ∈ counters, x ∉ before.scalars ∧ x ∉ body.scalars ∧ x ∉ after.scalars := by decide)
    (sub : (forEvents before body after).Part p := by decide)
    (stable : ∀ x ∈ counters, ∀ t v, (∀ i, I i t → I i (t.set x v)) ∧ ∀ i k, J i k t → J i k (t.set x v) := by
      intro x hx t v
      simp only [counters, List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl | rfl | rfl | rfl <;> exact ⟨fun _ h => h, fun _ _ h => h⟩) :
    (forEvents before body after).Runs ty t Q := by
  have ev64 := valid.size .ev
  obtain ⟨pbefore, pbody, pafter, pcounters⟩ := forEvents_parts before body after
  replace pbefore := pbefore.trans sub
  replace pbody := pbody.trans sub
  replace pafter := pafter.trans sub
  have mem : ∀ x ∈ counters, x ∈ p.scalars := fun x hx => sub.1 (pcounters hx)
  unfold forEvents at sub ⊢
  refine runs_seq.2 (runs_asgn.2 ⟨_, rfl, ?_⟩)
  refine runs_loop (p := p) (m := s.var .shots) (fun i t => (t.var .e).toNat = Model.first (s.arr .cnt) i ∧ I i t)
    (F.set (mem .e (by decide)) _) ?_ ⟨rfl, (stable .e (by decide) t _).1 0 start⟩ (fun i t hi F _ hti ⟨he, hI⟩ => ?_)
    (fun t F _ ⟨_, hI⟩ => done t F hI) ?_ fun i t v ⟨h, h'⟩ => ⟨h, (stable .i (by decide) t v).1 i h'⟩
  · simp [eval_var, F.var _ params.1]
  · simp only [runs_block, runs_block_one]
    have end_le : Model.first (s.arr .cnt) i + ((s.arr .cnt).getD i 0).toNat ≤ (s.arr .ev).size := by
      rw [← first_succ]; exact Nat.le_trans (first_mono _ hi) ev
    refine (hbefore i t hi F hti hI).next F (fun u Fu fu hJ => ?_) pbefore
    have hui : u.var .i = UInt64.ofNat i := (fu.var _ (free .i (by decide)).1).trans hti
    refine runs_load.2 ⟨_, rfl, by rw [Fu.size, hui, toNat_ofNat hi]; omega, ?_⟩
    rw [Fu.arr _ params.2, hui, toNat_ofNat hi]
    refine runs_loop (p := p) (m := (s.arr .cnt).getD i 0)
      (fun k t => (t.var .e).toNat = Model.first (s.arr .cnt) i + k ∧ J i k t) (Fu.set (mem .n (by decide)) _) rfl
      ⟨?_, (stable .n (by decide) u _).2 i 0 hJ⟩ (fun k w hk Fw fw _ ⟨he', hJ⟩ => ?_)
      (fun w Fw fw ⟨_, hJ⟩ => ?_) ?_ fun k t v ⟨h, h'⟩ => ⟨h, (stable .k (by decide) t v).2 i k h'⟩
    · rw [State.set_var, if_neg (by decide), fu.var _ (free .e (by decide)).1, he]; rfl
    · have hwi : w.var .i = UInt64.ofNat i := by
        rw [fw.var .i (by simp [Stmt.scalars, block, (free .i (by decide)).2.1])]; exact hui
      refine runs_block.2 (runs_load.2 ⟨_, rfl, by rw [Fw.size, he']; omega, ?_⟩)
      refine runs_block.2 ((hbody i k (w.set .c _) hi hk (Fw.set (mem .c (by decide)) _) hwi he' (by simp [he'])
        ((stable .c (by decide) w _).2 i k hJ)).next (Fw.set (mem .c (by decide)) _) (fun x _ fx hJ => ?_) pbody)
      refine runs_block_one.2 (runs_asgn.2 ⟨_, rfl, ?_, (stable .e (by decide) x _).2 i _ hJ⟩)
      have hxe : (x.var .e).toNat = Model.first (s.arr .cnt) i + k := by
        rw [fx.var _ (free .e (by decide)).2.1]; exact he'
      rw [State.set_var, if_pos rfl, toNat_add] <;> rw [hxe]
      · rfl
      · show _ + 1 < _; omega
    · have hwi : w.var .i = UInt64.ofNat i := by
        rw [fw.var .i (by simp [Stmt.scalars, block, (free .i (by decide)).2.1])]; exact hui
      refine (hafter i w hi Fw hwi hJ).next Fw (fun x _ fx hI => ⟨?_, hI⟩) pafter
      rw [fx.var _ (free .e (by decide)).2.2, first_succ]; assumption
    · exact ⟨fun x hx => sub.1 (by simp [block, Stmt.scalars] at hx ⊢; rcases hx with rfl | rfl | hx | rfl <;> simp [*]),
        fun x hx => sub.2 (by simp [block, Stmt.arrays] at hx ⊢; exact .inr (.inl hx))⟩
  · exact ⟨fun x hx => sub.1 (List.mem_append_right _ hx), fun x hx => sub.2 (List.mem_append_right _ hx)⟩

/-! ### Exclusive groups -/

/-- What becomes of event `k`, with column `c`, of a shot with events `l`: it is replaced by `null` if its group
is not 0 and occurred before. -/
def kept (grp : Nat → Nat) (null : Nat) (l : List Nat) (k c : Nat) : Nat :=
  if grp c ≠ 0 ∧ grp c ∈ (l.take k).map grp then null else c

theorem kept_or (grp : Nat → Nat) (null : Nat) (l : List Nat) (k c : Nat) :
    kept grp null l k c = null ∨ kept grp null l k c = c := by unfold kept; split <;> simp

/-- `Model.keepFirst`, position by position. -/
theorem getElem?_keepFirst (grp : Nat → Nat) (null : Nat) (l : List Nat) (k : Nat) :
    (Model.keepFirst grp null [] l)[k]? = l[k]?.map (kept grp null l k) := by
  suffices h : ∀ (l : List Nat) (seen : List Nat) (k : Nat), (Model.keepFirst grp null seen l)[k]? =
      l[k]?.map fun c => if grp c ≠ 0 ∧ (grp c ∈ seen ∨ grp c ∈ (l.take k).map grp) then null else c by
    rw [h]; congr 1; funext c; simp [kept]
  intro l
  induction l with
  | nil => simp [Model.keepFirst]
  | cons a l ih =>
    intro seen k
    unfold Model.keepFirst
    split <;> rename_i h <;> cases k with
    | zero => simp_all
    | succ k =>
      simp only [List.getElem?_cons_succ, ih, List.take_succ_cons, List.map_cons, List.mem_cons]
      congr 1; funext c
      congr 1
      grind

theorem trunc_ite {p : Prop} [Decidable p] {a b : UInt64} (ha : a.toNat < 2 ^ 32) (hb : b.toNat < 2 ^ 32) :
    (if p then a else b) &&& 0xffffffff = if p then a else b := by
  split <;> rw [← UInt64.toNat_inj, UInt64.toNat_and] <;>
    exact Nat.and_two_pow_sub_one_of_lt_two_pow (n := 32) ‹_›

/-- One event of `dedupe`. With `g` the group of its column `c`, this replaces the event by `null` unless
`stamp[g] < t`, and writes `t` into `stamp[g]`, or 0 for group 0. -/
theorem runs_dedupeStep {s : State V A} (hc : (s.var .c).toNat < (s.arr .grp).size)
    (hg : ((s.arr .grp).getD (s.var .c).toNat 0).toNat < (s.arr .stamp).size) (he : (s.var .e).toNat < (s.arr .ev).size)
    (c32 : (s.var .c).toNat < 2 ^ 32) (null32 : (s.var .null).toNat < 2 ^ 32) :
    (block [
      .load .g .grp V.c, .load .z .stamp V.g, .store .stamp V.g ((V.t : Exp V) * .bin .lt 0 V.g),
      .asgn .m ((0 : Exp V) - .bin .lt V.z V.t),
      .store .ev V.e (((V.c : Exp V) &&& (V.m : Exp V)) |||
        ((V.null : Exp V) &&& ((V.m : Exp V) ^^^ (0xffffffffffffffff : Exp V))))]).Runs ty s fun t =>
      let g := ((s.arr .grp).getD (s.var .c).toNat 0).toNat
      t.arr .stamp = (s.arr .stamp).setIfInBounds g (if g = 0 then 0 else s.var .t) ∧
      t.arr .ev = (s.arr .ev).setIfInBounds (s.var .e).toNat
        (if (s.arr .stamp).getD g 0 < s.var .t then s.var .c else s.var .null) := by
  exec
  refine ⟨hc, hg, hg, he, ?_, ?_⟩
  · congr 1
    generalize (s.arr .grp).getD (s.var .c).toNat 0 = g
    by_cases h0 : g = 0
    · subst h0; simp
    · have h0' : g.toNat ≠ 0 := fun h => h0 (UInt64.toNat_inj.1 h)
      have : 0 < g := UInt64.lt_iff_toNat_lt.2 (Nat.pos_of_ne_zero h0')
      simp [this, h0']
  · congr 1
    exact (congrArg (· &&& _) (select ..)).trans (trunc_ite c32 null32)

end ScalerCore.Kernel
