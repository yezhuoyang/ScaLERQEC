import ScalerCore.Spec

/-!
# The C++ samplers meet the preconditions

The comments in `Spec.lean` say where each precondition comes from. Most of them can be read off the C++ code
(an array has just been resized, or an index has been checked). This file proves those that need an argument:

* `Table.of_alias_table`: the check at the end of `alias_table` in `alias.hpp` makes sure that a table never gives
  an outcome for which there is no weight, and so no column.
* `events_of_sum`, `dedupe_of_draw`, `apply_of_dedupe`: `Sampler::chunk` passes the results of one kernel to the
  next. The results of `draw` and `sum` satisfy the preconditions of `dedupe`, and its results those of `apply`.
  Where events go from `draw` straight to `weigh` or `apply`, `draw_mem` says that they are columns.
* `weigh_toInt`: the check in `LogRatios::sum` makes sure that a shot's log ratio is the true sum, although `weigh`
  adds modulo `2^64`.
-/

set_option linter.constructorNameAsVariable false

namespace ScalerCore.Kernel

open ScalerCore.MiniC

/-! ### Alias tables -/

/-- The weight of outcome `c`, as `alias_table` adds it up in `got[c]` when it checks a finished table: slot `s` gives
its threshold to `s` and the rest of `2^40` to its alias. -/
def recount (tab : Array UInt64) (c : Nat) : Nat :=
  ((List.range tab.size).map fun s =>
    let threshold := (tab.getD s 0 >>> 24).toNat
    (if s = c then threshold else 0) + if (tab.getD s 0 &&& 0xffffff).toNat = c then 2 ^ 40 - threshold else 0).sum

/-- **Outcomes of weight 0 never occur.** -/
theorem Table.of_recount {tab : Array UInt64} {shift : UInt64} (shift_lt : shift.toNat < 64)
    (size : tab.size = 2 ^ (64 - shift.toNat)) : Table tab shift fun c => recount tab c ≠ 0 := by
  have pos {s c : Nat} (hs : s < tab.size) (h : 0 < (if s = c then (tab.getD s 0 >>> 24).toNat else 0) +
      if (tab.getD s 0 &&& 0xffffff).toNat = c then 2 ^ 40 - (tab.getD s 0 >>> 24).toNat else 0) : recount tab c ≠ 0 :=
    Nat.ne_of_gt (List.sum_pos_iff_exists_pos_nat.2 ⟨_, List.mem_map.2 ⟨s, List.mem_range.2 hs, rfl⟩, h⟩)
  refine ⟨shift_lt, size, fun s hs h => pos hs ?_, fun s hs => pos hs ?_⟩
  · have : (tab.getD s 0 >>> 24).toNat ≠ 0 := fun h' => h (UInt64.toNat_inj.1 h')
    rw [if_pos rfl]; omega
  · have : (tab.getD s 0 >>> 24).toNat < 2 ^ 40 := by
      rw [UInt64.toNat_shiftRight, Nat.shiftRight_eq_div_pow, show (24 : UInt64).toNat % 64 = 24 from rfl]
      have := (tab.getD s 0).toNat_lt
      omega
    rw [if_pos rfl]; omega

/-- A table from `alias_table(a, k)` gives only outcomes below `m = a.size()`. Its aliases are slot numbers, because they
come from the lists `small` and `large`; and it throws unless `got[c]` is 0 for every slot number `c ≥ m`. -/
theorem Table.of_alias_table {tab : Array UInt64} {shift : UInt64} {m : Nat} (shift_lt : shift.toNat < 64)
    (size : tab.size = 2 ^ (64 - shift.toNat)) (aliases : ∀ s < tab.size, (tab.getD s 0 &&& 0xffffff).toNat < tab.size)
    (checked : ∀ c < tab.size, m ≤ c → recount tab c = 0) : Table tab shift (· < m) := by
  have h := Table.of_recount shift_lt size
  have below {c : Nat} (hc : c < tab.size) (h : recount tab c ≠ 0) : c < m := Nat.lt_of_not_le fun hm => h (checked c hc hm)
  exact ⟨shift_lt, size, fun s hs h0 => below hs (h.slot s hs h0), fun s hs => below (aliases s hs) (h.alias s hs)⟩

theorem Table.mono {tab : Array UInt64} {shift : UInt64} {P Q : Nat → Prop} (h : Table tab shift P)
    (sub : ∀ c, P c → Q c) : Table tab shift Q :=
  ⟨h.shift_lt, h.size, fun i hi h0 => sub _ (h.slot i hi h0), fun i hi => sub _ (h.alias i hi)⟩

/-! ### From one kernel to the next -/

/-- What `scaler_draw` stores when `lo` is 0: outcomes of the table. -/
theorem draw_mem {tab : Array UInt64} {shift : UInt64} {P : Nat → Prop} (h : Table tab shift P)
    (small : ∀ c, P c → c < 2 ^ 32) {n : Nat} {word : Nat → UInt64} {k : Nat} (hk : k < n) :
    P ((Model.draw tab shift 0 n word).getD k 0).toNat := by
  have hp := h.pick (word k)
  rw [show (Model.draw tab shift 0 n word).getD k 0 = (0 + Model.pick tab shift (word k)) &&& 0xffffffff by
      simp [Model.draw, hk], UInt64.zero_add, UInt64.toNat_and]
  exact (Nat.and_two_pow_sub_one_of_lt_two_pow (n := 32) (small _ hp)).symm ▸ hp

theorem size_draw (tab : Array UInt64) (shift lo : UInt64) (n : Nat) (word : Nat → UInt64) :
    (Model.draw tab shift lo n word).size = n := by simp [Model.draw]

/-- The result of `scaler_sum` is the number of events: up to `2^32` counts of 32 bits do not overflow. -/
theorem sum_toNat {cnt : Array UInt64} (small : ∀ v ∈ cnt, v.toNat < 2 ^ 32) {shots : Nat} (h : shots ≤ 2 ^ 32) :
    (Model.sum cnt shots).toNat = Model.first cnt shots := by
  have key : ∀ k ≤ shots, (Model.sum cnt k).toNat = Model.first cnt k ∧ Model.first cnt k ≤ k * (2 ^ 32 - 1) := by
    intro k
    induction k with
    | zero => exact fun _ => ⟨rfl, Nat.zero_le _⟩
    | succ k ih =>
      intro hk
      obtain ⟨h₁, h₂⟩ := ih (by omega)
      have hc : (cnt.getD k 0).toNat ≤ 2 ^ 32 - 1 := by
        by_cases hk : k < cnt.size
        · exact Nat.le_sub_one_of_lt (small _ (getD_mem hk))
        · simp [hk]
      have hs : Model.sum cnt (k + 1) = Model.sum cnt k + cnt.getD k 0 := by simp [Model.sum, List.range_succ]
      rw [hs, first_succ, toNat_add] <;> rw [h₁]
      · exact ⟨rfl, by omega⟩
      · omega
  exact (key shots (Nat.le_refl _)).1

variable {s : State V A}

/-- `ev` has been resized to the sum of the counts (`s.event.resize(total)`). -/
theorem events_of_sum (valid : s.Valid ty) (cnt : (s.arr .cnt).size = (s.var .shots).toNat)
    (shots : (s.var .shots).toNat ≤ 2 ^ 32)
    (ev : (s.arr .ev).size = (Model.sum (s.arr .cnt) (s.var .shots).toNat).toNat) : EventsPre s :=
  ⟨Nat.le_of_eq cnt.symm, by rw [ev, sum_toNat (valid.narrow .cnt rfl) shots]; exact Nat.le_refl _⟩

/-- The events have just been drawn from a table whose outcomes have an entry in `grp`. (`EventSampler` also has one for
`null`, because `null` may be among the events that `render` is given.) -/
theorem dedupe_of_draw {tab : Array UInt64} {shift : UInt64} {word : Nat → UInt64} (valid : s.Valid ty)
    (cnt : (s.arr .cnt).size = (s.var .shots).toNat) (shots : (s.var .shots).toNat ≤ 2 ^ 32)
    (ev : s.arr .ev = Model.draw tab shift 0 (Model.sum (s.arr .cnt) (s.var .shots).toNat).toNat word)
    (table : Table tab shift (· < (s.arr .grp).size)) (columns : (s.arr .grp).size < 2 ^ 32)
    (null : (s.var .null).toNat ≤ (s.arr .grp).size) (groups : ∀ g ∈ s.arr .grp, g.toNat < (s.arr .stamp).size)
    (old : ∀ v ∈ s.arr .stamp, v.toNat ≤ (s.var .epoch).toNat)
    (epoch : (s.var .epoch).toNat + (s.var .shots).toNat < 2 ^ 64) : DedupePre s := by
  have hev : ∀ e < Model.first (s.arr .cnt) (s.var .shots).toNat, ((s.arr .ev).getD e 0).toNat < (s.arr .grp).size := by
    intro e he
    rw [ev, sum_toNat (valid.narrow .cnt rfl) shots]
    exact draw_mem table (fun c hc => Nat.lt_trans hc columns) he
  exact ⟨events_of_sum valid cnt shots (ev ▸ size_draw ..), hev, fun e he => groups _ (getD_mem (hev e he)), old, epoch,
    Nat.lt_of_le_of_lt null columns⟩

/-- Every position belongs to an event. -/
theorem exists_event {cnt : Array UInt64} {shots e : Nat} (he : e < Model.first cnt shots) :
    ∃ i < shots, ∃ k < (cnt.getD i 0).toNat, e = Model.first cnt i + k := by
  induction shots with
  | zero => simp [Model.first] at he
  | succ i ih =>
    by_cases h : e < Model.first cnt i
    · obtain ⟨j, hj, hk⟩ := ih h; exact ⟨j, Nat.lt_succ_of_lt hj, hk⟩
    · rw [first_succ] at he
      exact ⟨i, Nat.lt_succ_self i, e - Model.first cnt i, by omega, by omega⟩

/-- `dedupe` has run on `s` and has given `t`; its events, which are the old ones or `null`, go to `apply` in a call `s'`
with the same shots. All columns exist, `null` included. -/
theorem apply_of_dedupe {s' t : State V A} (valid : s.Valid ty) (h : DedupePre s) (run : dedupe.exec ty s = some t)
    (shots : s'.var .shots = s.var .shots) (cnt : s'.arr .cnt = s.arr .cnt) (ev : s'.arr .ev = t.arr .ev)
    (columns : ∀ c, c < (s.arr .grp).size ∨ c = (s.var .null).toNat → (cols s').Has c)
    (wd : (cols s').Fits (s'.var .words).toNat)
    (out : (s'.var .shots).toNat * (s'.var .words).toNat ≤ (s'.arr .out).size) : ApplyPre s' := by
  obtain ⟨t', run', events, _, _, size, _⟩ := dedupe_correct valid h
  cases run.symm.trans run'
  refine ⟨⟨by rw [shots, cnt]; exact h.cnt, by rw [shots, cnt, ev, size]; exact h.ev⟩, fun e he => ?_, wd, out⟩
  rw [shots, cnt] at he
  obtain ⟨i, hi, k, hk, rfl⟩ := exists_event he
  have hold := h.grp _ (first_add_lt hi hk)
  have := congrArg (·[k]?) (events i hi)
  simp only [getElem?_keepFirst, getElem?_eventsOf, if_pos hk, Option.map_some, Option.some.injEq] at this
  rw [ev, this]
  rcases kept_or .. with h | h <;> rw [h]
  · exact columns _ (.inr rfl)
  · exact columns _ (.inl hold)

/-! ### Log ratios -/

/-- What C++ makes of a number with `static_cast<int64_t>`. A log ratio is such a number, in units of `2^-32`. -/
def signed (x : UInt64) : Int := x.toInt64.toInt

theorem signed_add {x y : UInt64} (h : (signed x).natAbs + (signed y).natAbs < 2 ^ 63) :
    signed (x + y) = signed x + signed y := by
  simp only [signed] at *
  rw [UInt64.toInt64_add, Int64.toInt_add]
  exact Int.bmod_eq_of_le (by omega) (by omega)

/-- **The log ratio of a shot is the true sum of those of its events**, if the largest absolute value among them times the
number of events is below `2^63`. `LogRatios::sum` refuses to call `scaler_weigh` if this is not so. -/
theorem weigh_toInt {cnt ev lw : Array UInt64} {i largest : Nat}
    (bound : ∀ c ∈ Model.eventsOf cnt ev i, (signed (lw.getD c 0)).natAbs ≤ largest)
    (room : (cnt.getD i 0).toNat * largest < 2 ^ 63) :
    signed (Model.weigh cnt ev lw i) = ((Model.eventsOf cnt ev i).map fun c => signed (lw.getD c 0)).sum := by
  have key (l : List Nat) (hl : ∀ c ∈ l, (signed (lw.getD c 0)).natAbs ≤ largest) :
      ∀ t : UInt64, (signed t).natAbs + l.length * largest < 2 ^ 63 →
        signed (l.foldl (fun t c => t + lw.getD c 0) t) = signed t + (l.map fun c => signed (lw.getD c 0)).sum := by
    induction l with
    | nil => intro t _; simp
    | cons c l ih =>
      intro t ht
      have hc := hl c (.head _)
      rw [List.length_cons, Nat.succ_mul] at ht
      have hs : signed (t + lw.getD c 0) = _ := signed_add (by omega)
      rw [List.foldl_cons, ih (fun d hd => hl d (.tail _ hd)) _ (by omega), hs, List.map_cons, List.sum_cons]
      omega
  simpa [signed, Model.weigh] using key _ bound 0 (by simpa [signed, Model.eventsOf] using room)

end ScalerCore.Kernel
