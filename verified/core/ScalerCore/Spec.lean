import ScalerCore.RefineEvents

/-!
# What the functions in `scaler_kernel.h` do

For each kernel `k` this file states what the caller must provide (`…Pre`) and proves what the kernel then
does (`k_correct`): it **runs to its end without undefined behaviour** (`k.exec ty s = some t`), the array it
writes becomes the function of `Model.lean`, the generator state advances by exactly the number of words drawn,
and no other array changes.

`s : State V A` is the situation at the call: `s.var` holds the scalar arguments and `s.arr` the memory that
the array arguments point to. `s.Valid ty` says that sizes are below `2^64` and that `uint32_t` arrays hold
32-bit values, which is true for every C program.

The comments at the preconditions say which lines of `QEPG/engine/sampler.cpp` and `alias.hpp` guarantee them
(`leakage.cpp` and `nearclifford.cpp` call the kernels in the same ways); `RefineCalls.lean` proves the steps that
need an argument. At the end of this file, `wellFormed` decides the preconditions for concrete arguments.
`lake exe emit --vectors` applies it to every test vector.
-/

set_option linter.constructorNameAsVariable false

namespace ScalerCore.Kernel

open ScalerCore.MiniC

/-- An alias table of which every possible outcome satisfies `P`. Slot `i` can give `i` itself, unless its
threshold is 0, or its alias. `alias_table` in `alias.hpp` makes `2^k` slots, `1 ≤ k ≤ 23`, with
`shift = 64 - k`, and checks that only outcomes `< a.size()` are possible (`Table.of_alias_table`). -/
structure Table (tab : Array UInt64) (shift : UInt64) (P : Nat → Prop) : Prop where
  shift_lt : shift.toNat < 64
  size : tab.size = 2 ^ (64 - shift.toNat)
  slot : ∀ i < tab.size, tab.getD i 0 >>> 24 ≠ 0 → P i
  alias : ∀ i < tab.size, P (tab.getD i 0 &&& 0xffffff).toNat

theorem Table.pick {tab : Array UInt64} {shift : UInt64} {P : Nat → Prop} (h : Table tab shift P) (r : UInt64) :
    P (Model.pick tab shift r).toNat := by
  have hs : (r >>> shift).toNat < tab.size := h.size ▸ slot_lt h.shift_lt r
  simp only [Model.pick]
  by_cases hlt : r &&& (0xffffffffff : UInt64) < tab.getD (r >>> shift).toNat 0 >>> 24
  · rw [if_pos hlt]
    exact h.slot _ hs fun h0 => absurd (h0 ▸ hlt) (Nat.not_lt_zero _)
  · rw [if_neg hlt]; exact h.alias _ hs

/-! ### scatter -/

/-- What `scatter` needs. `Sampler::chunk` calls it once for each block of columns. -/
structure ScatterPre (s : State V A) : Prop where
  /-- `uint64_t st[4]`. -/
  st : (s.arr .st).size = 4
  /-- From `poisson_table`. The outcome is a number of events, so there is nothing to check about it. -/
  ctab : Table (s.arr .ctab) (s.var .cshift) fun _ => True
  /-- `alias_from(rate)` has one outcome for each column that `pack` stores. -/
  tab : Table (s.arr .tab) (s.var .shift) (cols s).Has
  /-- Output bits that do not exist are refused, and `Layout` has room for all others. The padding of `pack` is
  word 0, and a row has at least one word. Of long rows, only a window is in memory: it has room for all columns that
  begin in its first `step_` words, because no column is longer than `width_ - step_` words more. -/
  wd : (cols s).Fits (s.var .words).toNat
  /-- `out` has `chunk_` rows, and `smask` is `chunk_ - 1`. -/
  out : ((s.var .smask).toNat + 1) * (s.var .words).toNat ≤ (s.arr .out).size

/-- **`scaler_scatter`** draws `n + 1` words, the first of which determines the number `n` of events, and
changes `out` as `Model.scatter` says. -/
theorem scatter_correct {s : State V A} (valid : s.Valid ty) (h : ScatterPre s) :
    let g := Model.Rng.ofArray (s.arr .st)
    let n := (s.var .lo + Model.pick (s.arr .ctab) (s.var .cshift) (g.word 0)).toNat
    ∃ t, scatter.exec ty s = some t ∧ t.arr = fun
      | .st => (g.skip (n + 1)).toArray
      | .out => Model.scatter (s.arr .ctab) (s.var .cshift) (s.var .lo) (s.arr .tab) (s.var .shift) (s.var .smask)
          (s.var .words).toNat (cols s) g.word (s.arr .out)
      | a => s.arr a := by
  intro g n
  show scatter.Runs ty s _
  unfold scatter
  simp only [runs_block, runs_block_one]
  -- Up to the loop, only local variables change.
  refine (runs_loadRng s h.st).next (p := .seq loadRng (.seq rngStep (.seq (pick .ctab .cshift) (.asgn .n 0)))) (.refl s)
    fun t Ft _ hg => ?_
  refine runs_seq.1 ((runs_sample t ?_ ?_).next Ft fun u Fu _ ⟨hg', _, hc⟩ => ?_)
  · rw [Ft.var _ (by decide)]; exact h.ctab.shift_lt
  · rw [Ft.arr _ (by decide), Ft.var _ (by decide)]; exact h.ctab.size
  refine (runs_assign rfl).next Fu fun v Fv f hn => ?_
  have hn : (v.var .n).toNat = n := by
    rw [hn, Fu.var _ (by decide), hc, Ft.arr _ (by decide), Ft.var _ (by decide), hg]; rfl
  -- Before event `k`, `k + 1` words have been drawn and `k` events are in `out`.
  refine runs_loop (p := scatter) (fun k t => rng t = g.skip (k + 1) ∧ t.arr .out =
    (List.range k).foldl (init := s.arr .out) fun o i =>
      let (row, c) := Model.event (s.arr .tab) (s.var .shift) (s.var .smask) (g.word (i + 1))
      Model.flip (cols s) (row * (s.var .words).toNat) c o) (Fv.mono (by decide) (by decide)) rfl ⟨?_, Fv.arr _ (by decide)⟩
    (fun k t _ F _ _ ⟨hg, ho⟩ => ?_) fun t F _ ⟨hg, ho⟩ => ?_
  · rw [rng_frame f, hg', hg]; rfl
  · refine (runs_event (F.valid valid (by decide)) ?_ ?_ ?_ ?_ ?_).next (p := scatter) (.refl t) fun u _ _ ⟨hg', ho'⟩ => ⟨?_, ?_⟩
    · rw [F.var _ (by decide)]; exact h.tab.shift_lt
    · rw [F.arr _ (by decide), F.var _ (by decide)]; exact h.tab.size
    · rw [cols_frame F, F.arr _ (by decide), F.var _ (by decide)]; exact h.tab.pick _
    · rw [cols_frame F, F.var _ (by decide)]; exact h.wd
    · simp (disch := decide) only [F.var, F.size]; exact h.out
    · rw [hg', hg]; rfl
    · rw [ho', cols_frame F, hg, List.range_succ, List.foldl_append, ← ho]
      simp (disch := decide) only [F.var, F.arr]; rfl
  · rw [hn] at hg ho
    refine (runs_storeRng t (by rw [F.size]; exact h.st)).next F fun u F f hst => funext fun a => ?_
    cases a
    case st => rw [hst, hg]
    case out => rw [f.arr _ (by decide), ho]; rfl
    all_goals exact F.arr _ (by decide)

/-- **`scaler_scatter`, bit by bit**: bit `b` of row `row` is flipped by the parity of the number of events that
fall into this row and have a column that flips `b`. -/
theorem scatter_bits {s : State V A} (valid : s.Valid ty) (h : ScatterPre s) :
    let g := Model.Rng.ofArray (s.arr .st)
    let n := (s.var .lo + Model.pick (s.arr .ctab) (s.var .cshift) (g.word 0)).toNat
    let words := (s.var .words).toNat
    ∃ t, scatter.exec ty s = some t ∧ ∀ row ≤ (s.var .smask).toNat, ∀ b < 64 * words,
      Model.bit words (t.arr .out) row b = (Model.bit words (s.arr .out) row b ^^ (List.range n).foldl (fun p i =>
        let e := Model.event (s.arr .tab) (s.var .shift) (s.var .smask) (g.word (i + 1))
        p ^^ (e.1 == row && (cols s).flips e.2 b)) false) := by
  intro g n words
  obtain ⟨t, ht, ha⟩ := scatter_correct valid h
  refine ⟨t, ht, fun row hrow b hb => ?_⟩
  rw [ha]
  exact Model.bit_scatter h.wd hb (Nat.le_trans (Nat.mul_le_mul_right _ (Nat.succ_le_succ hrow)) h.out)

/-! ### draw -/

/-- What `draw` needs. It draws event counts, events, and coins (`Background::add`). -/
structure DrawPre (s : State V A) : Prop where
  st : (s.arr .st).size = 4
  tab : Table (s.arr .tab) (s.var .shift) fun _ => True
  /-- The vectors are resized to the number of draws before each call. -/
  dst : (s.arr .dst).size = (s.var .n).toNat

/-- **`scaler_draw`** draws `n` words and stores `n` outcomes. -/
theorem draw_correct {s : State V A} (h : DrawPre s) :
    let g := Model.Rng.ofArray (s.arr .st)
    let n := (s.var .n).toNat
    ∃ t, draw.exec ty s = some t ∧ t.arr = fun
      | .st => (g.skip n).toArray
      | .dst => Model.draw (s.arr .tab) (s.var .shift) (s.var .lo) n g.word
      | a => s.arr a := by
  intro g n
  show draw.Runs ty s _
  unfold draw
  simp only [runs_block, runs_block_one]
  refine (runs_loadRng s h.st).next (p := draw) (.refl s) fun t F₀ f hg => ?_
  refine runs_loop (fun k t => rng t = g.skip k ∧ ∀ i < k, (t.arr .dst).getD i 0 =
    (s.var .lo + Model.pick (s.arr .tab) (s.var .shift) (g.word i)) &&& 0xffffffff) F₀ rfl ⟨hg, by simp⟩
    (fun k t hk F _ hi ⟨hg, hd⟩ => ?_) fun t F f ⟨hg, hd⟩ => ?_
  · simp only [runs_block, runs_block_one]
    refine runs_seq.1 ((runs_sample t ?_ ?_).next (p := .seq rngStep (pick .tab .shift)) (.refl t) fun u f _ ⟨hg', _, hc⟩ => ?_)
    · rw [F.var _ (by decide)]; exact h.tab.shift_lt
    · rw [F.arr _ (by decide), F.var _ (by decide)]; exact h.tab.size
    exec
    have hk' : k < (s.arr .dst).size := by rw [h.dst, ← F₀.var .n (by decide)]; exact hk
    rw [f.arr _ (by decide), f.var .i (by decide), hi, toNat_ofNat hk, F.size]
    refine ⟨hk', ?_, fun i hik => ?_⟩
    · show rng u = _; rw [hg', hg]; rfl
    · rw [getD_set (by rw [F.size]; exact hk')]
      split
      · next hik =>
        subst hik
        rw [hc, f.var .lo (by decide), F.arr _ (by decide), F.var _ (by decide), F.var _ (by decide), hg]; rfl
      · exact hd i (by omega)
  · rw [F₀.var .n (by decide)] at hg hd
    refine (runs_storeRng t (by rw [F.size]; exact h.st)).next F fun u F f hst => funext fun a => ?_
    cases a
    case st => rw [hst, hg]
    case dst => rw [f.arr _ (by decide)]; exact eq_ofFn (by rw [← f.size, F.size, h.dst]) hd
    all_goals exact F.arr _ (by decide)

/-! ### sum -/

/-- What `sum` needs: one count per shot, and one word for the result. -/
structure SumPre (s : State V A) : Prop where
  cnt : (s.var .shots).toNat ≤ (s.arr .cnt).size
  res : (s.arr .res).size = 1

/-- **`scaler_sum`** adds up the counts. The sum is exact, not only modulo `2^64`, for up to `2^32` shots
(`sum_toNat`). -/
theorem sum_correct {s : State V A} (h : SumPre s) :
    ∃ t, sum.exec ty s = some t ∧ t.arr = fun
      | .res => #[Model.sum (s.arr .cnt) (s.var .shots).toNat]
      | a => s.arr a := by
  show sum.Runs ty s _
  unfold sum
  simp only [runs_block, runs_block_one]
  refine (runs_assign rfl).next (p := sum) (.refl s) fun t F₀ _ h0 => ?_
  have hn := F₀.var .shots (by decide)
  refine runs_loop (fun k t => t.var .total = Model.sum (s.arr .cnt) k) F₀ rfl h0
    (fun k t hk F _ hi hs => ?_) fun t F _ hs => ?_
  · exec
    rw [hi, toNat_ofNat hk, F.arr _ (by decide), hs]
    exact ⟨Nat.lt_of_lt_of_le (hn ▸ hk) h.cnt, by rw [Model.sum, Model.sum, List.range_succ, List.foldl_append]; rfl⟩
  · exec
    have size : (t.arr .res).size = 1 := by rw [F.size]; exact h.res
    refine ⟨by rw [size]; decide, funext fun a => ?_⟩
    cases a
    case res =>
      rw [State.setArr_arr, if_pos rfl, hs, hn]
      refine Array.ext (by simp [size]) fun i hi _ => ?_
      have : i = 0 := by simpa [size] using hi
      subst this; simp
    all_goals exact F.arr _ (by decide)

/-! ### Kernels that go through the events of each shot -/

/-- One count per shot, and as many events as the counts say: `ev` has been resized to the sum of the counts
(`Sampler::chunk`, with `scaler_sum`), or the counts have been added up before (`EventSampler::run`). -/
structure EventsPre (s : State V A) : Prop where
  cnt : (s.var .shots).toNat ≤ (s.arr .cnt).size
  ev : Model.first (s.arr .cnt) (s.var .shots).toNat ≤ (s.arr .ev).size

/-- What `weigh` needs. -/
structure WeighPre (s : State V A) : Prop extends EventsPre s where
  /-- There is a log ratio for each column. Events are weighed as they are drawn, before `dedupe` puts in `null`. -/
  lw : ∀ e < Model.first (s.arr .cnt) (s.var .shots).toNat, ((s.arr .ev).getD e 0).toNat < (s.arr .lw).size
  res : (s.arr .res).size = (s.var .shots).toNat

/-- **`scaler_weigh`** adds up the log ratios of each shot's events, modulo `2^64`. `weigh_toInt` says when this is the
true sum. -/
theorem weigh_correct {s : State V A} (valid : s.Valid ty) (h : WeighPre s) :
    ∃ t, weigh.exec ty s = some t ∧ t.arr = fun
      | .res => Array.ofFn (n := (s.var .shots).toNat) fun i => Model.weigh (s.arr .cnt) (s.arr .ev) (s.arr .lw) i
      | a => s.arr a := by
  show weigh.Runs ty s _
  unfold weigh
  refine runs_forEvents (p := weigh)
    (fun i t => ∀ j < i, (t.arr .res).getD j 0 = Model.weigh (s.arr .cnt) (s.arr .ev) (s.arr .lw) j)
    (fun i k t => (∀ j < i, (t.arr .res).getD j 0 = Model.weigh (s.arr .cnt) (s.arr .ev) (s.arr .lw) j) ∧
      t.var .total = ((Model.eventsOf (s.arr .cnt) (s.arr .ev) i).take k).foldl (fun t c => t + (s.arr .lw).getD c 0) 0)
    (.refl s) valid h.cnt h.ev (by simp) ?_ ?_ ?_ ?_
  · intro i t _ _ _ hr
    exec; exact ⟨hr, rfl⟩
  · intro i k t hi hk F _ _ hc ⟨hr, ht⟩
    exec
    rw [hc, F.arr .ev (by decide), F.arr .lw (by decide)]
    refine ⟨h.lw _ (first_add_lt hi hk), hr, ?_⟩
    rw [take_succ_eventsOf _ _ hk, List.foldl_append, ← ht]; rfl
  · intro i t hi F hti ⟨hr, ht⟩
    have hi' : i < (t.arr .res).size := by rw [F.size, h.res]; exact hi
    exec
    rw [hti, toNat_ofNat hi]
    refine ⟨hi', fun j hj => ?_⟩
    rw [getD_set hi']
    split
    · next hji => subst hji; rw [ht, take_eventsOf]; rfl
    · exact hr j (by omega)
  · intro t F hr
    funext a
    cases a
    case res => exact eq_ofFn (by rw [F.size, h.res]) hr
    all_goals exact F.arr _ (by decide)

/-- What `apply` needs. -/
structure ApplyPre (s : State V A) : Prop extends EventsPre s where
  /-- Events are columns. `dedupe` puts in the column `null`, for which `pack` got an extra, empty column. -/
  col : ∀ e < Model.first (s.arr .cnt) (s.var .shots).toNat, (cols s).Has ((s.arr .ev).getD e 0).toNat
  /-- As for `scatter`. -/
  wd : (cols s).Fits (s.var .words).toNat
  out : (s.var .shots).toNat * (s.var .words).toNat ≤ (s.arr .out).size

/-- **`scaler_apply`** XORs every event's column into its shot's row. -/
theorem apply_correct {s : State V A} (valid : s.Valid ty) (h : ApplyPre s) :
    ∃ t, apply.exec ty s = some t ∧ t.arr = fun
      | .out => Model.apply (s.arr .cnt) (s.arr .ev) (cols s) (s.var .shots).toNat (s.var .words).toNat (s.arr .out)
      | a => s.arr a := by
  show apply.Runs ty s _
  have out64 := valid.size .out
  -- The rows of the shots before `i` end where the row of shot `i` begins, and this row ends inside `out`.
  have row {i : Nat} (hi : i < (s.var .shots).toNat) :
      i * (s.var .words).toNat + (s.var .words).toNat ≤ (s.arr .out).size := by
    rw [← Nat.succ_mul]; exact Nat.le_trans (Nat.mul_le_mul_right _ hi) h.out
  unfold apply
  refine runs_forEvents (p := apply)
    (fun i t => t.arr .out = Model.apply (s.arr .cnt) (s.arr .ev) (cols s) i (s.var .words).toNat (s.arr .out))
    (fun i k t => (t.var .base).toNat = i * (s.var .words).toNat ∧ t.arr .out =
      ((Model.eventsOf (s.arr .cnt) (s.arr .ev) i).take k).foldl (fun o c => Model.flip (cols s) (i * (s.var .words).toNat) c o)
        (Model.apply (s.arr .cnt) (s.arr .ev) (cols s) i (s.var .words).toNat (s.arr .out)))
    (.refl s) valid h.cnt h.ev rfl ?_ ?_ ?_ ?_
  · intro i t hi F hti ho
    have := row hi
    exec
    rw [F.var .words (by decide), toNat_mul] <;> rw [hti, toNat_ofNat hi]
    · exact ⟨rfl, ho⟩
    · omega
  · intro i k t hi hk F _ _ hc ⟨hb, ho⟩
    have := row hi
    rw [F.arr .ev (by decide)] at hc
    refine (runs_flip t (F.valid valid (by decide)) ?_ ?_).next (p := flip) (.refl t) fun u _ f ho' => ⟨?_, ?_⟩
    · rw [cols_frame F, hc]; exact h.col _ (first_add_lt hi hk)
    · intro w hw
      rw [F.arr _ (by decide)] at hw
      have : w.toNat < _ := h.wd w hw
      rw [hb, F.size]; omega
    · rw [f.var _ (by decide), hb]
    · rw [ho', cols_frame F, hb, hc, take_succ_eventsOf _ _ hk, List.foldl_append, ← ho]; rfl
  · intro i t _ _ _ ⟨_, ho⟩
    exec
    rw [ho, take_eventsOf]
    simp only [Model.apply, List.range_succ, List.foldl_append]; rfl
  · intro t F ho
    funext a
    cases a
    case out => exact ho
    all_goals exact F.arr _ (by decide)

/-- **`scaler_apply`, bit by bit**: bit `b` of row `row` is flipped by the parity of the number of events of shot
`row` whose column flips `b`. -/
theorem apply_bits {s : State V A} (valid : s.Valid ty) (h : ApplyPre s) :
    let words := (s.var .words).toNat
    ∃ t, apply.exec ty s = some t ∧ ∀ row < (s.var .shots).toNat, ∀ b < 64 * words,
      Model.bit words (t.arr .out) row b = (Model.bit words (s.arr .out) row b ^^
        (Model.eventsOf (s.arr .cnt) (s.arr .ev) row).foldl (fun p c => p ^^ (cols s).flips c b) false) := by
  intro words
  obtain ⟨t, ht, ha⟩ := apply_correct valid h
  refine ⟨t, ht, fun row hrow b hb => ?_⟩
  rw [ha]
  exact Model.bit_apply h.wd hb hrow h.out

/-- What `dedupe` needs. -/
structure DedupePre (s : State V A) : Prop extends EventsPre s where
  /-- `group` has an entry for every column that can occur. -/
  grp : ∀ e < Model.first (s.arr .cnt) (s.var .shots).toNat, ((s.arr .ev).getD e 0).toNat < (s.arr .grp).size
  /-- `check` refuses group numbers above `groups`, and `stamp` has `groups + 1` entries. -/
  stamp : ∀ e < Model.first (s.arr .cnt) (s.var .shots).toNat,
    ((s.arr .grp).getD ((s.arr .ev).getD e 0).toNat 0).toNat < (s.arr .stamp).size
  /-- No stamp is from the future. `stamp` starts with zeros, and after each call the caller adds `shots` to
  `epoch`; so this holds for all later calls, by the last claim of `dedupe_correct`. -/
  old : ∀ v ∈ s.arr .stamp, v.toNat ≤ (s.var .epoch).toNat
  /-- `epoch` is the number of shots that a thread has done. -/
  epoch : (s.var .epoch).toNat + (s.var .shots).toNat < 2 ^ 64
  /-- `null` is the number of columns: at most `2^23`, because alias tables do not have more outcomes, or a `uint32_t`. -/
  null : (s.var .null).toNat < 2 ^ 32

/-- **`scaler_dedupe`** replaces, in the events of each shot, all but the first event of each group by `null`. -/
theorem dedupe_correct {s : State V A} (valid : s.Valid ty) (h : DedupePre s) :
    let group (c : Nat) := ((s.arr .grp).getD c 0).toNat
    let shots := (s.var .shots).toNat
    ∃ t, dedupe.exec ty s = some t ∧
      (∀ i < shots, Model.eventsOf (s.arr .cnt) (t.arr .ev) i =
        Model.keepFirst group (s.var .null).toNat [] (Model.eventsOf (s.arr .cnt) (s.arr .ev) i)) ∧
      -- Nothing else changes, except `stamp`, which is ready for the next call.
      (∀ e, Model.first (s.arr .cnt) shots ≤ e → (t.arr .ev).getD e 0 = (s.arr .ev).getD e 0) ∧
      (∀ a, a ≠ .ev → a ≠ .stamp → t.arr a = s.arr a) ∧ (∀ a, (t.arr a).size = (s.arr a).size) ∧
      ∀ v ∈ t.arr .stamp, v.toNat ≤ (s.var .epoch).toNat + shots := by
  intro group shots
  show dedupe.Runs ty s _
  have := h.cnt
  have := h.ev
  have h64 := h.epoch
  let events := Model.eventsOf (s.arr .cnt) (s.arr .ev)
  let stamp (t : State V A) (g : Nat) := ((t.arr .stamp).getD g 0).toNat
  -- The events up to position `n` are rewritten, the others are still the original ones.
  let Ev (n : Nat) (t : State V A) : Prop :=
    (∀ i k, k < ((s.arr .cnt).getD i 0).toNat → Model.first (s.arr .cnt) i + k < n →
      ((t.arr .ev).getD (Model.first (s.arr .cnt) i + k) 0).toNat =
        kept group (s.var .null).toNat (events i) k ((s.arr .ev).getD (Model.first (s.arr .cnt) i + k) 0).toNat) ∧
    ∀ e, n ≤ e → (t.arr .ev).getD e 0 = (s.arr .ev).getD e 0
  unfold dedupe
  -- In shot `i`, a group has the stamp `epoch + i + 1` iff it has occurred in this shot. All other stamps are smaller.
  refine runs_forEvents (p := dedupe)
    (fun i t => Ev (Model.first (s.arr .cnt) i) t ∧ ∀ g, stamp t g ≤ (s.var .epoch).toNat + i)
    (fun i k t => Ev (Model.first (s.arr .cnt) i + k) t ∧ (t.var .t).toNat = (s.var .epoch).toNat + i + 1 ∧
      (∀ g, stamp t g ≤ (s.var .epoch).toNat + i + 1) ∧
      ∀ g, stamp t g = (s.var .epoch).toNat + i + 1 ↔ g ≠ 0 ∧ g ∈ ((events i).take k).map group)
    (.refl s) valid h.cnt h.ev ⟨⟨?_, fun _ _ => rfl⟩, fun g => ?_⟩ ?_ ?_ ?_ ?_
  · intro i k _ hlt; exact absurd hlt (by simp [Model.first])
  · by_cases hg : g < (s.arr .stamp).size
    · exact h.old _ (getD_mem hg)
    · simp [stamp, hg]
  · intro i t hi F hti ⟨hev, hst⟩
    have ht : (t.var .epoch + t.var .i + UInt64.ofNat 1).toNat = (s.var .epoch).toNat + i + 1 := by
      have h1 : (t.var .epoch + t.var .i).toNat = (s.var .epoch).toNat + i := by
        rw [F.var .epoch (by decide), hti, toNat_add] <;> rw [toNat_ofNat hi]; omega
      rw [toNat_add] <;> rw [h1]
      · rfl
      · show _ + 1 < _; omega
    exec
    refine ⟨hev, ht, fun g => Nat.le_succ_of_le (hst g), fun g => ⟨fun h => ?_, fun ⟨_, h⟩ => ?_⟩⟩
    · have := hst g; have h : stamp t g = _ := h; omega
    · simp at h
  · intro i k t hi hk F _ he hc ⟨⟨hev, hrest⟩, ht, hle, hseen⟩
    have hpos := first_add_lt hi hk
    have hin : Model.first (s.arr .cnt) i + k < (s.arr .ev).size := by omega
    rw [hrest _ (Nat.le_refl _)] at hc
    have hg := h.grp _ hpos
    have hs := h.stamp _ hpos
    have hc32 := valid.narrow .ev rfl _ (getD_mem hin)
    have step := runs_dedupeStep (s := t) (by rwa [F.size, hc]) (by rwa [F.size, F.arr .grp (by decide), hc])
      (by rwa [F.size, he]) (by rwa [hc]) (by rw [F.var .null (by decide)]; exact h.null)
    rw [F.arr .grp (by decide), F.var .null (by decide), hc, he] at step
    refine step.next F fun u _ f ⟨hst', hev'⟩ => ?_
    generalize hcd : (s.arr .ev).getD (Model.first (s.arr .cnt) i + k) 0 = c at *
    have hin' : Model.first (s.arr .cnt) i + k < (t.arr .ev).size := by rwa [F.size]
    have hs' : group c.toNat < (t.arr .stamp).size := by rwa [F.size]
    have hst' (g : Nat) : stamp u g = if g = group c.toNat then (if group c.toNat = 0 then 0 else (t.var .t).toNat) else stamp t g := by
      have hst' : u.arr .stamp = (t.arr .stamp).setIfInBounds (group c.toNat) (if group c.toNat = 0 then 0 else t.var .t) := hst'
      simp only [stamp, hst', getD_set hs']
      by_cases hgc : g = group c.toNat
      · rw [if_pos hgc, if_pos hgc]
        by_cases h0 : group c.toNat = 0
        · rw [if_pos h0, if_pos h0]; rfl
        · rw [if_neg h0, if_neg h0]
      · rw [if_neg hgc, if_neg hgc]
    have hev' : u.arr .ev = (t.arr .ev).setIfInBounds (Model.first (s.arr .cnt) i + k)
      (if (t.arr .stamp).getD (group c.toNat) 0 < t.var .t then c else s.var .null) := hev'
    -- The event is kept unless its group has occurred before in this shot.
    have hlt' : (t.arr .stamp).getD (group c.toNat) 0 < t.var .t ↔
        ¬ (group c.toNat ≠ 0 ∧ group c.toNat ∈ ((events i).take k).map group) := by
      have := hle (group c.toNat)
      rw [← hseen, UInt64.lt_iff_toNat_lt, ht]; simp only [stamp] at this ⊢; omega
    refine ⟨⟨fun i' k' hk' hlt => ?_, fun e he => ?_⟩, ?_, fun g => ?_, fun g => ?_⟩
    · rw [hev', getD_set hin']
      by_cases heq : Model.first (s.arr .cnt) i' + k' = Model.first (s.arr .cnt) i + k
      · obtain ⟨rfl, rfl⟩ := first_add_inj hk' hk heq
        rw [if_pos heq, hcd, kept]
        by_cases hlt : (t.arr .stamp).getD (group c.toNat) 0 < t.var .t
        · rw [if_pos hlt, if_neg (hlt'.1 hlt)]
        · rw [if_neg hlt, if_pos (Classical.not_not.1 (mt hlt'.2 hlt))]
      · rw [if_neg heq]; exact hev i' k' hk' (by omega)
    · rw [hev', getD_set hin', if_neg (by omega)]
      exact hrest e (by omega)
    · rw [f.var _ (by decide), ht]
    · rw [hst', ht]
      split
      · split <;> omega
      · exact hle g
    · rw [hst', ht, take_succ_eventsOf _ _ hk, hcd, List.map_append, List.mem_append]
      by_cases hgc : g = group c.toNat
      · by_cases h0 : group c.toNat = 0 <;> simp [hgc, h0]
      · rw [if_neg hgc, hseen]; simp [hgc, events]
  · intro i t _ _ _ ⟨hev, _, hle, _⟩
    exact runs_skip.2 ⟨by rw [first_succ]; exact hev, hle⟩
  · intro t F ⟨⟨hev, hrest⟩, hst⟩
    refine ⟨fun i hi => List.ext_getElem? fun k => ?_, hrest,
      fun a h1 h2 => F.arr a (by cases a <;> first | decide | contradiction), F.size, fun v hv => ?_⟩
    · rw [getElem?_keepFirst, getElem?_eventsOf, getElem?_eventsOf]
      by_cases hk : k < ((s.arr .cnt).getD i 0).toNat
      · rw [if_pos hk, if_pos hk, hev i k hk (first_add_lt hi hk)]; rfl
      · rw [if_neg hk, if_neg hk]; rfl
    · obtain ⟨g, hg, rfl⟩ := Array.mem_iff_getElem.1 hv
      have := hst g
      simpa [stamp, hg] using this

/-! ### Checking the preconditions for concrete arguments -/

instance (cols : Model.Columns) (c : Nat) : Decidable (cols.Has c) := inferInstanceAs (Decidable (_ ∧ _))
instance (cols : Model.Columns) (words : Nat) : Decidable (cols.Fits words) :=
  inferInstanceAs (Decidable (∀ w ∈ cols.word, w.toNat < words))

/-- All arrays, so that a claim about every array can be checked. -/
def A.all : List A := [.st, .tab, .ctab, .wd, .mk, .out, .dst, .cnt, .ev, .grp, .stamp, .lw, .res]

instance (p : A → Prop) [DecidablePred p] : Decidable (∀ a, p a) :=
  decidable_of_iff (∀ a ∈ A.all, p a) ⟨fun h a => h a (by cases a <;> decide), fun h a _ => h a⟩

-- A structure of propositions is decidable because the conjunction of its fields is.
instance (s : State V A) : Decidable (s.Valid ty) :=
  decidable_of_iff (_ ∧ _) ⟨fun ⟨a, b⟩ => ⟨a, b⟩, fun ⟨a, b⟩ => ⟨a, b⟩⟩
instance (tab : Array UInt64) (shift : UInt64) (P : Nat → Prop) [DecidablePred P] : Decidable (Table tab shift P) :=
  decidable_of_iff (_ ∧ _ ∧ _ ∧ _) ⟨fun ⟨a, b, c, d⟩ => ⟨a, b, c, d⟩, fun ⟨a, b, c, d⟩ => ⟨a, b, c, d⟩⟩
instance (s : State V A) : Decidable (ScatterPre s) :=
  decidable_of_iff (_ ∧ _ ∧ _ ∧ _ ∧ _) ⟨fun ⟨a, b, c, d, e⟩ => ⟨a, b, c, d, e⟩, fun ⟨a, b, c, d, e⟩ => ⟨a, b, c, d, e⟩⟩
instance (s : State V A) : Decidable (DrawPre s) :=
  decidable_of_iff (_ ∧ _ ∧ _) ⟨fun ⟨a, b, c⟩ => ⟨a, b, c⟩, fun ⟨a, b, c⟩ => ⟨a, b, c⟩⟩
instance (s : State V A) : Decidable (SumPre s) :=
  decidable_of_iff (_ ∧ _) ⟨fun ⟨a, b⟩ => ⟨a, b⟩, fun ⟨a, b⟩ => ⟨a, b⟩⟩
instance (s : State V A) : Decidable (EventsPre s) :=
  decidable_of_iff (_ ∧ _) ⟨fun ⟨a, b⟩ => ⟨a, b⟩, fun ⟨a, b⟩ => ⟨a, b⟩⟩
instance (s : State V A) : Decidable (WeighPre s) :=
  decidable_of_iff (EventsPre s ∧ _ ∧ _) ⟨fun ⟨a, b, c⟩ => ⟨a, b, c⟩, fun ⟨a, b, c⟩ => ⟨a, b, c⟩⟩
instance (s : State V A) : Decidable (ApplyPre s) :=
  decidable_of_iff (EventsPre s ∧ _ ∧ _ ∧ _) ⟨fun ⟨a, b, c, d⟩ => ⟨a, b, c, d⟩, fun ⟨a, b, c, d⟩ => ⟨a, b, c, d⟩⟩
instance (s : State V A) : Decidable (DedupePre s) :=
  decidable_of_iff (EventsPre s ∧ _ ∧ _ ∧ _ ∧ _ ∧ _)
    ⟨fun ⟨a, b, c, d, e, f⟩ => ⟨a, b, c, d, e, f⟩, fun ⟨a, b, c, d, e, f⟩ => ⟨a, b, c, d, e, f⟩⟩

/-- The precondition of the function with this name in `fns`. -/
def Pre : String → State V A → Prop
  | "scatter" => ScatterPre
  | "draw" => DrawPre
  | "sum" => SumPre
  | "dedupe" => DedupePre
  | "apply" => ApplyPre
  | "weigh" => WeighPre
  | _ => fun _ => False

instance (name : String) (s : State V A) : Decidable (Pre name s) := by
  unfold Pre; split <;> infer_instance

/-- Whether `s` satisfies the preconditions of the function with this name. -/
def wellFormed (name : String) (s : State V A) : Bool := s.Valid ty ∧ Pre name s

theorem wellFormed_iff {name : String} {s : State V A} : wellFormed name s = true ↔ s.Valid ty ∧ Pre name s :=
  decide_eq_true_iff

/-- **No undefined behaviour**: every printed function runs to its end on arguments that pass the check. -/
theorem runs_of_wellFormed {f : Fn} (hf : f ∈ fns) {s : State V A} (h : wellFormed f.name s = true) :
    ∃ t, f.body.exec ty s = some t := by
  obtain ⟨valid, h⟩ := wellFormed_iff.1 h
  have run {p : Stmt V A} {Q : State V A → Prop} (h : ∃ t, p.exec ty s = some t ∧ Q t) : ∃ t, p.exec ty s = some t :=
    let ⟨t, ht, _⟩ := h; ⟨t, ht⟩
  simp only [fns, List.mem_cons, List.not_mem_nil, or_false] at hf
  rcases hf with rfl | rfl | rfl | rfl | rfl | rfl
  · exact run (scatter_correct valid h)
  · exact run (draw_correct h)
  · exact run (sum_correct h)
  · exact run (dedupe_correct valid h)
  · exact run (apply_correct valid h)
  · exact run (weigh_correct valid h)

/-- Arguments for all six functions: two rows, the columns 0 and 1 and the column `null = 2`, and one shot, whose two
events belong to the same group. -/
def tiny : State V A where
  var
    | .shift | .cshift => 63
    | .lo | .n | .smask | .shots | .words | .stride => 1
    | .null => 2
    | .epoch => 5
    | _ => 0
  arr
    | .st => #[1, 2, 3, 4]
    | .tab | .ctab => #[0x8000000000000001, 1]
    | .wd => #[0, 0, 0]
    | .mk => #[1, 2, 0]
    | .out => #[0, 0]
    | .dst | .res => #[0]
    | .cnt => #[2]
    | .ev => #[0, 1]
    | .grp => #[1, 1]
    | .stamp => #[0, 3]
    | .lw => #[10, 20]

/-- The theorems above are not about nothing. -/
example : tiny.Valid ty ∧ ScatterPre tiny ∧ DrawPre tiny ∧ SumPre tiny ∧ DedupePre tiny ∧ ApplyPre tiny ∧ WeighPre tiny := by
  decide

end ScalerCore.Kernel
