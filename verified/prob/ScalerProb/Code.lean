import ScalerProb.Chunk
import ScalerCore.RefineCalls

/-!
# The printed code samples the noise model

The functions in `scaler_kernel.h` are printed from the programs in `ScalerCore/Kernel.lean`. Here is `Sampler::chunk` of
`sampler.cpp`, call by call: each `scaler_…(…)` is an execution of the program from which that function is printed, with
the same arguments. `chunk_code` says that this never does anything undefined, and flips in the rows of the chunk exactly the
bits that `Sampler.flips` computes from the words of the generator. By `chunk_law`, the rows would therefore be independent
shots of the noise model, up to the error of the tables, if the words were independent and uniform. `run_code_law` says what
this means for a real generator.

These theorems are about chunks that are held as whole rows. Of long shots, `Sampler::chunk` holds only a window at a time. The
same theorems for them are in `Window.lean`.

What remains to be trusted: the printer and the C compiler; that the C++ code makes these calls, and that the constructors
prepare their arguments as the structures `Block`, `Grouped`, `Coins`, `Background` and `LongSampler` say (`pattern.py` tests
this, bit for bit); and that the generator is good.
-/

namespace ScalerProb

open Finset ScalerCore ScalerCore.MiniC
open ScalerCore.Kernel (V A ty)
open scoped ENNReal

/-! ### Calls -/

/-- The state at the call of a function with these arguments. Its local variables start at 0. -/
def call (var : List (V × UInt64)) (arr : List (A × Array UInt64)) : State V A where
  var v := (var.lookup v).getD 0
  arr a := (arr.lookup a).getD #[]

theorem call_valid {var : List (V × UInt64)} {arr : List (A × Array UInt64)}
    (h : ∀ p ∈ arr, p.2.size < 2 ^ 64 ∧ (ty p.1 = .u32 → ∀ v ∈ p.2, v.toNat < 2 ^ 32)) : (call var arr).Valid ty := by
  have key : ∀ a, (call var arr).arr a = #[] ∨ (a, (call var arr).arr a) ∈ arr := fun a => by
    simp only [call]
    cases hl : arr.lookup a with
    | none => exact .inl rfl
    | some b =>
      obtain ⟨l, l', h, _⟩ := List.lookup_eq_some_iff.1 hl
      exact .inr (by rw [h]; simp)
  constructor
  · intro a
    rcases key a with h' | h'
    · rw [h']; decide
    · exact (h _ h').1
  · intro a ha v hv
    rcases key a with h' | h'
    · rw [h'] at hv; simp at hv
    · exact (h _ h').2 ha v hv

/-- `std::vector::resize` -/
def resize (a : Array UInt64) (n : ℕ) : Array UInt64 := Array.ofFn fun i : Fin n => a.getD i 0

theorem size_resize (a : Array UInt64) (n : ℕ) : (resize a n).size = n := by simp [resize]

theorem skip_skip (g : Model.Rng) (a b : ℕ) : (g.skip a).skip b = g.skip (a + b) := by
  induction b with
  | zero => rfl
  | succ b ih => exact congrArg Model.Rng.next ih

theorem word_skip (g : Model.Rng) (a i : ℕ) : (g.skip a).word i = g.word (a + i) :=
  congrArg Model.Rng.out (skip_skip ..)

theorem ofArray_toArray (g : Model.Rng) : Model.Rng.ofArray g.toArray = g := rfl

theorem toArray_ofArray {a : Array UInt64} (h : a.size = 4) : (Model.Rng.ofArray a).toArray = a := by
  refine Array.ext h.symm fun i hi _ => ?_
  have hi : i < 4 := hi
  interval_cases i <;> simp [Model.Rng.toArray, Model.Rng.ofArray, h]

/-- The tables of the sampler are what the kernels expect. (`Kernel.recount` is another name for the sum `weight`.) -/
theorem Alias.table (t : Alias) : Kernel.Table t.slots t.shift fun c => weight t.slots c ≠ 0 := by
  have := t.one_le
  have := t.le_max
  exact Kernel.Table.of_recount (by rw [t.shift_eq]; omega) (by rw [t.size, t.shift_eq]; congr 1; omega)

theorem Alias.size_lt (t : Alias) : t.slots.size < 2 ^ 64 := by
  rw [t.size]; exact Nat.pow_lt_pow_right (by decide) (by have := t.le_max; omega)

/-- A call `scaler_draw(st, t.slots.data(), dst, t.shift, lo, n)` -/
def drawCall (t : Alias) (st dst : Array UInt64) (lo n : UInt64) : State V A :=
  call [(.shift, t.shift), (.lo, lo), (.n, n)] [(.st, st), (.tab, t.slots), (.dst, dst)]

theorem draw_code (t : Alias) (lo n : UInt64) {st dst : Array UInt64} (hst : st.size = 4) (hdst : dst.size = n.toNat) :
    ∃ a, Kernel.draw.exec ty (drawCall t st dst lo n) = some a ∧
      a.arr .st = ((Model.Rng.ofArray st).skip n.toNat).toArray ∧
      a.arr .dst = Model.draw t.slots t.shift lo n.toNat (Model.Rng.ofArray st).word := by
  obtain ⟨a, ha, h⟩ := Kernel.draw_correct (s := drawCall t st dst lo n) ⟨hst, t.table.mono fun _ _ => trivial, hdst⟩
  exact ⟨a, ha, congrFun h .st, congrFun h .dst⟩

theorem draw_narrow {tab : Array UInt64} {shift lo : UInt64} {n : ℕ} {w : ℕ → UInt64} :
    ∀ v ∈ Model.draw tab shift lo n w, v.toNat < 2 ^ 32 := by
  intro v hv
  obtain ⟨i, rfl⟩ := Array.mem_ofFn.1 hv
  rw [UInt64.toNat_and]
  exact Nat.and_lt_two_pow _ (by decide)

/-- Outcomes below `2^32` are stored as they are. -/
theorem getD_draw (t : Alias) (small : t.lo.toNat + 2 ^ 24 ≤ 2 ^ 32) {n i : ℕ} (hi : i < n) (w : ℕ → UInt64) :
    ((Model.draw t.slots t.shift t.lo n w).getD i 0).toNat = t.pick (w i) := by
  have h : t.pick (w i) < 2 ^ 32 := by rw [t.pick_eq]; have := t.pick_lt (w i); omega
  rw [show (Model.draw t.slots t.shift t.lo n w).getD i 0 = (t.lo + Model.pick t.slots t.shift (w i)) &&& 0xffffffff by
    simp [Model.draw, hi], UInt64.toNat_and]
  exact Nat.and_two_pow_sub_one_of_lt_two_pow (n := 32) h

/-- The columns in a call. -/
theorem Packed.cols_eq {cols : Model.Columns} {size words : ℕ} (h : Packed cols size words) (hs : 0 < size) :
    (⟨(UInt64.ofNat cols.stride).toNat, cols.word, cols.mask⟩ : Model.Columns) = cols := by
  have h1 := (h.has 0 hs).1
  have h2 := h.word_size
  rw [UInt64.toNat_ofNat_of_lt' (by simp only [UInt64.size]; omega)]

theorem Packed.words_eq {cols : Model.Columns} {size words : ℕ} (h : Packed cols size words) :
    (UInt64.ofNat words).toNat = words :=
  UInt64.toNat_ofNat_of_lt' (by have := h.words_lt; simp only [UInt64.size]; omega)

theorem Packed.narrow {cols : Model.Columns} {size words : ℕ} (h : Packed cols size words) :
    ∀ v ∈ cols.word, v.toNat < 2 ^ 32 := fun v hv => (h.fits v hv).trans h.words_lt

/-! ### The events of several shots -/

/-- The events of `n` shots, as `scaler_dedupe` and `scaler_apply` expect them: `cnt` has the number of events of each shot,
`ev` the events, shot after shot. All events satisfy `P`. -/
structure Events (n : ℕ) (P : ℕ → Prop) (cnt ev : Array UInt64) : Prop where
  shots : n < 2 ^ 32
  cnt_le : n ≤ cnt.size
  cnt_size : cnt.size < 2 ^ 64
  cnt_narrow : ∀ v ∈ cnt, v.toNat < 2 ^ 32
  ev_le : Model.first cnt n ≤ ev.size
  ev_size : ev.size < 2 ^ 64
  ev_narrow : ∀ v ∈ ev, v.toNat < 2 ^ 32
  all : ∀ e < Model.first cnt n, P (ev.getD e 0).toNat

theorem Events.mono {n : ℕ} {P Q : ℕ → Prop} {cnt ev : Array UInt64} (h : Events n P cnt ev) (hPQ : ∀ c, P c → Q c) :
    Events n Q cnt ev := { h with all := fun e he => hPQ _ (h.all e he) }

theorem ofNat_toNat {n : ℕ} (h : n < 2 ^ 32) : (UInt64.ofNat n).toNat = n :=
  UInt64.toNat_ofNat_of_lt' (h.trans (by decide))

/-- `apply(cnt, ev, cols, out, shots, words)` in `sampler.cpp`, which calls `scaler_apply` -/
def applyCall (cols : Model.Columns) (words : ℕ) (cnt ev out : Array UInt64) (shots : ℕ) : State V A :=
  call [(.shots, .ofNat shots), (.words, .ofNat words), (.stride, .ofNat cols.stride)]
    [(.cnt, cnt), (.ev, ev), (.wd, cols.word), (.mk, cols.mask), (.out, out)]

theorem apply_code {cols : Model.Columns} {size words n : ℕ} (packed : Packed cols size words) (hsize : 0 < size)
    {cnt ev out : Array UInt64} (h : Events n (· < size) cnt ev) (hout : n * words ≤ out.size) (hsz : out.size < 2 ^ 64) :
    ∃ t, Kernel.apply.exec ty (applyCall cols words cnt ev out n) = some t ∧
      t.arr .out = Model.apply cnt ev cols n words out := by
  have hcols : Kernel.cols (applyCall cols words cnt ev out n) = cols := packed.cols_eq hsize
  have hwords : ((applyCall cols words cnt ev out n).var .words).toNat = words := packed.words_eq
  have hshots : ((applyCall cols words cnt ev out n).var .shots).toNat = n := ofNat_toNat h.shots
  have valid : (applyCall cols words cnt ev out n).Valid ty := call_valid (by
    simp only [List.forall_mem_cons]
    exact ⟨⟨h.cnt_size, fun _ => h.cnt_narrow⟩, ⟨h.ev_size, fun _ => h.ev_narrow⟩,
      ⟨packed.word_size, fun _ => packed.narrow⟩, ⟨packed.mask_size, nofun⟩, ⟨hsz, nofun⟩, nofun⟩)
  obtain ⟨t, ht, h'⟩ := Kernel.apply_correct valid ⟨⟨by rw [hshots]; exact h.cnt_le, by rw [hshots]; exact h.ev_le⟩,
    fun e he => by rw [hshots] at he; rw [hcols]; exact packed.has _ (h.all e he),
    by rw [hcols, hwords]; exact packed.fits, by rw [hshots, hwords]; exact hout⟩
  refine ⟨t, ht, (congrFun h' .out).trans ?_⟩
  dsimp only
  rw [hcols, hwords, hshots]; rfl

/-! ### Stages -/

/-- What the stages work on: the generator, the rows, and `Scratch`. -/
structure Memory where
  st : Array UInt64
  out : Array UInt64
  count : Array UInt64
  event : Array UInt64
  stamp : Array UInt64
  epoch : UInt64

/-- What holds between two stages that work on `n` shots, if `scaler_dedupe` will treat at most `left` more shots. -/
structure Memory.Ok (n words left : ℕ) (s : Memory) : Prop where
  st : s.st.size = 4
  out : n * words ≤ s.out.size
  out_size : s.out.size < 2 ^ 64
  /-- The kernel `dedupe` recognises old stamps by this. -/
  stamp : ∀ v ∈ s.stamp, v.toNat ≤ s.epoch.toNat
  epoch : s.epoch.toNat + left < 2 ^ 64

theorem Memory.Ok.mono {n words left left' : ℕ} {s : Memory} (h : s.Ok n words left) (hl : left' ≤ left) : s.Ok n words left' :=
  ⟨h.st, h.out, h.out_size, h.stamp, (Nat.add_le_add_left hl _).trans_lt h.epoch⟩

/-- The program `exec` runs, reads as many words from the generator as `p` does, and XORs the result of `p` into the rows of
`n` shots. Its calls of `scaler_dedupe` treat at most `cost` shots. -/
def Implements (n words D cost : ℕ) (exec : Memory → Option Memory) (p : Reader (Fin n → Fin D → Bool)) : Prop :=
  ∀ (left : ℕ) (s : Memory), s.Ok n words (left + cost) →
    ∃ t, exec s = some t ∧ t.Ok n words left ∧
      t.st = ((Model.Rng.ofArray s.st).skip (p.run (Model.Rng.ofArray s.st).word).2).toArray ∧
      ∀ (i : Fin n) (j : Fin D),
        Model.bit words t.out i j = (Model.bit words s.out i j ^^ (p.run (Model.Rng.ofArray s.st).word).1 i j)

namespace Implements

variable {n words D c c' : ℕ} {e e' : Memory → Option Memory} {p q : Reader (Fin n → Fin D → Bool)}

theorem mono (h : Implements n words D c e p) (hc : c ≤ c') : Implements n words D c' e p :=
  fun left s hs => h left s (hs.mono (Nat.add_le_add_left hc _))

theorem nothing : Implements n words D 0 some (.done fun _ _ => false) :=
  fun _ s hs => ⟨s, rfl, hs, (toArray_ofArray hs.st).symm, fun _ _ => (Bool.xor_false _).symm⟩

/-- One stage after the other. -/
theorem seq (h : Implements n words D c e p) (h' : Implements n words D c' e' q) :
    Implements n words D (c' + c) (fun s => (e s).bind e') (p.xor q) := by
  intro left s hs
  obtain ⟨t, ht, tok, tst, tbits⟩ := h (left + c') s (by rwa [Nat.add_assoc])
  obtain ⟨u, hu, uok, ust, ubits⟩ := h' left t tok
  rw [tst, ofArray_toArray, funext (word_skip _ _)] at ust ubits
  refine ⟨u, by show (e s).bind e' = _; rw [ht]; exact hu, uok, ?_, fun i j => ?_⟩
  · rw [ust, skip_skip, Reader.xor, Reader.run_bind, Reader.run_map]
  · rw [ubits, tbits, Reader.xor, Reader.run_bind, Reader.run_map, Bool.xor_assoc]

end Implements

variable {m n words D : ℕ}

/-! #### A block -/

/-- `scaler_scatter(st, b.count.slots.data(), b.event.slots.data(), b.columns.wd.data(), b.columns.mk.data(), out,
b.count.shift, b.count.lo, b.event.shift, chunk_ - 1, words, stride)` -/
def Block.args (b : Block m words) (s : Memory) : State V A :=
  call [(.cshift, b.count.shift), (.lo, b.count.lo), (.shift, b.event.shift), (.smask, rowMask m),
      (.words, .ofNat words), (.stride, .ofNat b.columns.stride)]
    [(.st, s.st), (.ctab, b.count.slots), (.tab, b.event.slots), (.wd, b.columns.word), (.mk, b.columns.mask),
      (.out, s.out)]

def Block.exec (b : Block m words) (s : Memory) : Option Memory := do
  let t ← Kernel.scatter.exec ty (b.args s)
  some { s with st := t.arr .st, out := t.arr .out }

theorem Block.implements (b : Block m words) (hD : D ≤ 64 * words) :
    Implements (2 ^ m) words D 0 b.exec (b.flips D) := by
  intro left s hs
  have hsize : 0 < b.size := Nat.pos_of_ne_zero fun h => b.some_rate (sum_eq_zero fun c _ => absurd c.2 (by omega))
  have hbits := b.bits
  have hcols : Kernel.cols (b.args s) = b.columns := b.packed.cols_eq hsize
  have hwords : ((b.args s).var .words).toNat = words := b.packed.words_eq
  have hmask : ((b.args s).var .smask).toNat + 1 = 2 ^ m := by
    rw [show (b.args s).var .smask = rowMask m from rfl, rowMask_toNat (by omega), Nat.sub_add_cancel Nat.one_le_two_pow]
  have valid : (b.args s).Valid ty := call_valid (by
    simp only [List.forall_mem_cons]
    exact ⟨⟨by rw [hs.st]; decide, nofun⟩, ⟨b.count.size_lt, nofun⟩, ⟨b.event.size_lt, nofun⟩,
      ⟨b.packed.word_size, fun _ => b.packed.narrow⟩, ⟨b.packed.mask_size, nofun⟩, ⟨hs.out_size, nofun⟩, nofun⟩)
  obtain ⟨t, ht, h⟩ := Kernel.scatter_correct valid ⟨hs.st, b.count.table.mono fun _ _ => trivial,
    b.event.table.mono fun c hc => by rw [hcols]; exact b.packed.has c (b.drawn c hc).1,
    by rw [hcols, hwords]; exact b.packed.fits, by rw [hmask, hwords]; exact hs.out⟩
  have hout : t.arr .out = b.scatter (Model.Rng.ofArray s.st).word s.out := by
    refine (congrFun h .out).trans ?_
    dsimp only
    rw [hcols, hwords]; rfl
  obtain ⟨h1, h2⟩ := b.scatter_eq (Model.Rng.ofArray s.st).word hs.out hD
  have hsz : (t.arr .out).size = s.out.size := by rw [hout, Block.scatter, Model.size_scatter]
  have hst : t.arr .st = ((Model.Rng.ofArray s.st).skip (b.count.pick ((Model.Rng.ofArray s.st).word 0) + 1)).toArray :=
    congrFun h .st
  refine ⟨{ s with st := t.arr .st, out := t.arr .out }, by rw [Block.exec, ht]; rfl,
    ⟨by rw [hst]; rfl, hs.out.trans_eq hsz.symm, hsz.trans_lt hs.out_size, hs.stamp, hs.epoch⟩, by rw [h1, ← hst],
    fun i j => ?_⟩
  show Model.bit words (t.arr .out) i j = _
  rw [hout]; exact h2 i j

/-! #### Columns of which the events are drawn shot by shot -/

namespace EventTable

variable (g : EventTable words)

/-- `scaler_dedupe(cnt, group.data(), stamp.data(), ev, shots, epoch, null)`, after `stamp.resize(groups + 1, 0)`. The
number `null` is the number of columns: `g.group.size()` in `Sampler::chunk` and `null_` in `EventSampler::run`. -/
def dedupeCall (cnt stamp ev : Array UInt64) (shots : ℕ) (epoch : UInt64) : State V A :=
  call [(.shots, .ofNat shots), (.epoch, epoch), (.null, .ofNat g.size)]
    [(.cnt, cnt), (.grp, g.group), (.stamp, resize stamp (g.groups + 1)), (.ev, ev)]

/-- The first thing that happens to the events of `n` shots: `scaler_dedupe`, unless there are no groups. -/
def dedupe (n : ℕ) (cnt ev : Array UInt64) (s : Memory) : Option Memory :=
  if g.groups = 0 then some { s with event := ev } else
    (Kernel.dedupe.exec ty (g.dedupeCall cnt s.stamp ev n s.epoch)).map fun t =>
      { s with event := t.arr .ev, stamp := t.arr .stamp, epoch := s.epoch + .ofNat n }

/-- `scaler_dedupe` and `apply` -/
def exec (n : ℕ) (cnt ev : Array UInt64) (s : Memory) : Option Memory := do
  let d ← g.dedupe n cnt ev s
  let t ← Kernel.apply.exec ty (applyCall g.columns words cnt d.event d.out n)
  some { d with out := t.arr .out }

theorem dedupe_code {cnt stamp ev : Array UInt64} {epoch : UInt64}
    (h : Events n (fun c => c < g.group.size ∧ c ≤ g.size) cnt ev) (hstamp : ∀ v ∈ stamp, v.toNat ≤ epoch.toNat)
    (hepoch : epoch.toNat + n < 2 ^ 64) :
    ∃ t, Kernel.dedupe.exec ty (g.dedupeCall cnt stamp ev n epoch) = some t ∧ Events n (· < g.size + 1) cnt (t.arr .ev) ∧
      (∀ i < n, Model.eventsOf cnt (t.arr .ev) i = Model.keepFirst g.groupOf g.size [] (Model.eventsOf cnt ev i)) ∧
      ∀ v ∈ t.arr .stamp, v.toNat ≤ epoch.toNat + n := by
  have hshots : ((g.dedupeCall cnt stamp ev n epoch).var .shots).toNat = n := ofNat_toNat h.shots
  have hnull : ((g.dedupeCall cnt stamp ev n epoch).var .null).toNat = g.size := ofNat_toNat g.size_lt
  have old : ∀ v ∈ resize stamp (g.groups + 1), v.toNat ≤ epoch.toNat := by
    intro v hv
    obtain ⟨i, rfl⟩ := Array.mem_ofFn.1 hv
    by_cases hi : (i : ℕ) < stamp.size
    · exact hstamp _ (Kernel.getD_mem hi)
    · simp [Array.getD, hi]
  have grp32 : ∀ v ∈ g.group, v.toNat < 2 ^ 32 := by
    intro v hv
    obtain ⟨i, hi, rfl⟩ := Array.mem_iff_getElem.1 hv
    have := g.group_le i
    rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem hi, Option.getD_some] at this
    exact this.trans_lt g.groups_lt
  have valid : (g.dedupeCall cnt stamp ev n epoch).Valid ty := call_valid (by
    have := g.groups_lt
    simp only [List.forall_mem_cons]
    exact ⟨⟨h.cnt_size, fun _ => h.cnt_narrow⟩, ⟨g.group_size, fun _ => grp32⟩, ⟨by rw [size_resize]; omega, nofun⟩,
      ⟨h.ev_size, fun _ => h.ev_narrow⟩, nofun⟩)
  obtain ⟨t, ht, events, _, _, size, stamps⟩ := Kernel.dedupe_correct valid
    ⟨⟨by rw [hshots]; exact h.cnt_le, by rw [hshots]; exact h.ev_le⟩, fun e he => by rw [hshots] at he; exact (h.all e he).1,
      fun e _ => (Nat.lt_succ_of_le (g.group_le _)).trans_eq (size_resize ..).symm, old, by rw [hshots]; exact hepoch,
      by rw [hnull]; exact g.size_lt⟩
  rw [hshots, hnull] at events
  rw [hshots] at stamps
  replace events : ∀ i < n, Model.eventsOf cnt (t.arr .ev) i =
    Model.keepFirst g.groupOf g.size [] (Model.eventsOf cnt ev i) := events
  refine ⟨t, ht, { h with ev_le := ?_, ev_size := ?_, ev_narrow := ?_, all := fun e he => ?_ }, events, stamps⟩
  · exact h.ev_le.trans_eq (size .ev).symm
  · exact (size .ev).trans_lt h.ev_size
  · exact (exec_valid _ valid ht).narrow .ev rfl
  · obtain ⟨i, hi, k, hk, rfl⟩ := Kernel.exists_event he
    have := congrArg (·[k]?) (events i hi)
    simp only [Kernel.getElem?_keepFirst, Kernel.getElem?_eventsOf, if_pos hk, Option.map_some, Option.some.injEq] at this
    show ((t.arr .ev).getD _ 0).toNat < _
    rw [this]
    rcases Kernel.kept_or .. with h' | h' <;> rw [h']
    · exact Nat.lt_succ_self _
    · exact Nat.lt_succ_of_le (h.all _ he).2

theorem keepFirst_eq_self {grp : ℕ → ℕ} (null : ℕ) (h : ∀ c, grp c = 0) (seen l : List ℕ) :
    Model.keepFirst grp null seen l = l := by
  induction l generalizing seen with
  | nil => rfl
  | cons c l ih => rw [Model.keepFirst, if_neg (by simp [h]), ih]

theorem dedupe_spec {left : ℕ} {cnt ev : Array UInt64} {s : Memory}
    (h : Events n (fun c => c < g.group.size ∧ c ≤ g.size) cnt ev) (hs : s.Ok n words (left + n)) :
    ∃ d, g.dedupe n cnt ev s = some d ∧ d.Ok n words left ∧ d.st = s.st ∧ d.out = s.out ∧
      Events n (· < g.size + 1) cnt d.event ∧
      ∀ i < n, Model.eventsOf cnt d.event i = Model.keepFirst g.groupOf g.size [] (Model.eventsOf cnt ev i) := by
  have hepoch := hs.epoch
  by_cases hg : g.groups = 0
  · exact ⟨{ s with event := ev }, if_pos hg,
      ⟨hs.st, hs.out, hs.out_size, hs.stamp, by show s.epoch.toNat + left < _; omega⟩, rfl, rfl,
      h.mono fun c hc => Nat.lt_succ_of_le hc.2,
      fun i _ => (keepFirst_eq_self _ (fun c => Nat.le_zero.1 (hg ▸ g.group_le c)) _ _).symm⟩
  · obtain ⟨t, ht, tev, tkeep, tstamp⟩ := g.dedupe_code h hs.stamp (by omega)
    have hn : (s.epoch + .ofNat n).toNat = s.epoch.toNat + n := by
      rw [Kernel.toNat_add (by rw [ofNat_toNat h.shots]; omega), ofNat_toNat h.shots]
    exact ⟨{ s with event := t.arr .ev, stamp := t.arr .stamp, epoch := s.epoch + .ofNat n },
      by rw [dedupe, if_neg hg, ht]; rfl, ⟨hs.st, hs.out, hs.out_size, fun v hv => (tstamp v hv).trans_eq hn.symm,
        by show (s.epoch + .ofNat n).toNat + left < _; omega⟩, rfl, rfl, tev, tkeep⟩

theorem exec_spec {left : ℕ} {cnt ev : Array UInt64} {s : Memory}
    (h : Events n (fun c => c < g.group.size ∧ c ≤ g.size) cnt ev) (hs : s.Ok n words (left + n)) :
    ∃ t, g.exec n cnt ev s = some t ∧ t.Ok n words left ∧ t.st = s.st ∧ ∀ (i : Fin n) (j : Fin D), D ≤ 64 * words →
      Model.bit words t.out i j = (Model.bit words s.out i j ^^ g.flipsOf D (Model.eventsOf cnt ev i) j) := by
  obtain ⟨d, hd, dok, dst, dout, dev, dkeep⟩ := g.dedupe_spec h hs
  obtain ⟨t, ht, tout⟩ := apply_code g.packed (Nat.succ_pos _) dev dok.out dok.out_size
  refine ⟨{ d with out := t.arr .out }, by simp only [exec, hd, ht, Option.bind_eq_bind, Option.bind_some],
    ⟨dok.st, ?_, ?_, dok.stamp, dok.epoch⟩, dst, fun i j hD => ?_⟩
  · show _ ≤ (t.arr .out).size
    rw [tout, Model.size_apply]; exact dok.out
  · show (t.arr .out).size < _
    rw [tout, Model.size_apply]; exact dok.out_size
  · show Model.bit words (t.arr .out) i j = _
    rw [tout, Model.bit_apply g.packed.fits (j.2.trans_le hD) i.2 dok.out, dout, dkeep i i.2, flipsOf, xorList_eq_foldl]

/-- What `scaler_draw` stores: columns. -/
theorem draw_events (hn : n < 2 ^ 32) {cnt : Array UInt64} (size : cnt.size = n) (narrow : ∀ v ∈ cnt, v.toNat < 2 ^ 32)
    (w : ℕ → UInt64) : Events n (fun c => c < g.group.size ∧ c ≤ g.size) cnt
      (Model.draw g.event.slots g.event.shift 0 (Model.first cnt n) w) where
  shots := hn
  cnt_le := size.ge
  cnt_size := by omega
  cnt_narrow := narrow
  ev_le := (Kernel.size_draw ..).ge
  ev_size := by rw [Kernel.size_draw, ← Kernel.sum_toNat narrow hn.le]; exact UInt64.toNat_lt _
  ev_narrow := draw_narrow
  all e he := by
    have := Kernel.draw_mem (g.event.table.mono fun c hc => (g.drawn c hc).1) (fun c hc => hc.trans g.size_lt) he (word := w)
    exact ⟨this.trans_le g.size_le, this.le⟩

end EventTable

/-- `scaler_sum(cnt, &total, shots)` -/
def sumCall (cnt : Array UInt64) (shots : ℕ) : State V A := call [(.shots, .ofNat shots)] [(.cnt, cnt), (.res, #[0])]

theorem sum_code {cnt : Array UInt64} (hn : n < 2 ^ 32) (size : cnt.size = n) (narrow : ∀ v ∈ cnt, v.toNat < 2 ^ 32) :
    ∃ t, Kernel.sum.exec ty (sumCall cnt n) = some t ∧ ((t.arr .res).getD 0 0).toNat = Model.first cnt n := by
  have hn' := ofNat_toNat hn
  obtain ⟨t, ht, h⟩ := Kernel.sum_correct (s := sumCall cnt n) ⟨hn'.trans_le size.ge, rfl⟩
  refine ⟨t, ht, ?_⟩
  rw [congrFun h .res]
  show (Model.sum cnt (UInt64.ofNat n).toNat).toNat = _
  rw [hn', Kernel.sum_toNat narrow hn.le]

/-- The columns in groups, in `Sampler::chunk`. -/
def Grouped.exec (g : Grouped words) (n : ℕ) (s : Memory) : Option Memory := do
  let a ← Kernel.draw.exec ty (drawCall g.count s.st (resize s.count n) g.count.lo (.ofNat n))
  let b ← Kernel.sum.exec ty (sumCall (a.arr .dst) n)
  let total := (b.arr .res).getD 0 0
  let c ← Kernel.draw.exec ty (drawCall g.event (a.arr .st) (resize s.event total.toNat) 0 total)
  g.toEventTable.exec n (a.arr .dst) (c.arr .dst) { s with st := c.arr .st, count := a.arr .dst }

/-- The events that `scaler_draw` stores for shots with the numbers of events `cnt` are the lists that `Reader.lists` reads. -/
theorem eventsOf_lists (event : Alias) (lo : event.lo = 0) {cnt : Array UInt64} {ns : List ℕ} (hlen : ns.length = n)
    (hcnt : ∀ i < n, (cnt.getD i 0).toNat = ns.getD i 0) (w : ℕ → UInt64) :
    ((Reader.lists event.pick ns).run w).2 = Model.first cnt n ∧
      ∀ i < n, Model.eventsOf cnt (Model.draw event.slots event.shift 0 (Model.first cnt n) w) i =
        ((Reader.lists event.pick ns).run w).1.getD i [] := by
  have hfirst : ∀ i ≤ n, Model.first cnt i = (ns.take i).sum := by
    intro i
    induction i with
    | zero => exact fun _ => rfl
    | succ i ih =>
      intro hi
      have h : i < ns.length := by omega
      rw [Kernel.first_succ, ih (by omega), hcnt i hi, List.sum_take_succ _ _ h, List.getD_eq_getElem?_getD,
        List.getElem?_eq_getElem h, Option.getD_some]
  rw [Reader.run_lists]
  constructor
  · rw [hfirst n le_rfl, List.take_of_length_le hlen.le]
  · intro i hi
    rw [Model.eventsOf, hcnt i hi]
    simp only [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (hi.trans_eq hlen.symm), Option.map_some,
      Option.getD_some]
    refine List.map_congr_left fun k hk => ?_
    rw [← hfirst i hi.le]
    have hlt : Model.first cnt i + k < Model.first cnt n :=
      Kernel.first_add_lt hi (by rw [hcnt i hi]; exact List.mem_range.1 hk)
    have := getD_draw event (by rw [lo]; decide) hlt w
    rwa [lo] at this

/-- The same if `scaler_draw` has drawn the numbers of events, too. -/
theorem eventsOf_draw (count event : Alias) (small : count.lo.toNat + 2 ^ 24 ≤ 2 ^ 32) (lo : event.lo = 0) (n : ℕ)
    (w : ℕ → UInt64) :
    let cnt := Model.draw count.slots count.shift count.lo n w
    let ev := Model.draw event.slots event.shift 0 (Model.first cnt n) fun k => w (n + k)
    let r := ((Reader.list count.pick n).bind fun ns => .lists event.pick ns).run w
    r.2 = n + Model.first cnt n ∧ ∀ i < n, Model.eventsOf cnt ev i = r.1.getD i [] := by
  intro cnt ev r
  obtain ⟨h1, h2⟩ := eventsOf_lists event lo (n := n) (cnt := cnt) (ns := (List.range n).map fun i => count.pick (w i)) (by simp)
    (fun i hi => (getD_draw count small hi w).trans (by simp [hi])) fun k => w (n + k)
  simp only [r, Reader.run_bind, Reader.run_list]
  exact ⟨by rw [h1], h2⟩

theorem Grouped.implements (g : Grouped words) (hn : n < 2 ^ 32) (hD : D ≤ 64 * words) :
    Implements n words D n (g.exec n) (g.flips n D) := by
  intro left s hs
  have hB := ofNat_toNat hn
  -- the number of events of each shot
  obtain ⟨a, ha, ast, acnt⟩ := draw_code g.count g.count.lo (.ofNat n) hs.st ((size_resize s.count _).trans hB.symm)
  rw [hB] at ast acnt
  have cnt32 : ∀ v ∈ a.arr .dst, v.toNat < 2 ^ 32 := by rw [acnt]; exact draw_narrow
  have cntsize : (a.arr .dst).size = n := by rw [acnt, Kernel.size_draw]
  -- the number of events
  obtain ⟨b, hb, total⟩ := sum_code hn cntsize cnt32
  -- the events
  obtain ⟨c, hc, cst, cev⟩ := draw_code g.event 0 ((b.arr .res).getD 0 0) (st := a.arr .st) (by rw [ast]; rfl)
    (size_resize s.event _)
  rw [total, ast, ofArray_toArray] at cst cev
  rw [skip_skip] at cst
  rw [funext (word_skip _ _)] at cev
  -- the columns
  obtain ⟨t, ht, tok, tst, tbits⟩ := g.exec_spec (D := D) (ev := c.arr .dst) (s := { s with st := c.arr .st, count := a.arr .dst })
    (by rw [cev]; exact g.draw_events hn cntsize cnt32 _) ⟨by rw [cst]; rfl, hs.out, hs.out_size, hs.stamp, hs.epoch⟩
  -- what the reader does with the same words
  obtain ⟨h1, h2⟩ := eventsOf_draw g.count g.event g.count_small g.event_lo n (Model.Rng.ofArray s.st).word
  rw [← acnt, ← cev] at h2
  rw [← acnt] at h1
  refine ⟨t, by simp only [Grouped.exec, ha, hb, hc, Option.bind_eq_bind, Option.bind_some]; exact ht, tok, ?_, fun i j => ?_⟩
  · rw [tst]
    show c.arr .st = _
    rw [cst, Grouped.flips, Reader.run_map, h1]
  · rw [tbits i j hD, Grouped.flips, Reader.run_map]
    dsimp only
    rw [← h2 i i.2]

/-! #### `Background::add` -/

/-- One table of coins: one event for every shot. (The vector `event` holds some old numbers, which are all overwritten.) -/
def Coins.exec (c : Coins words) (n : ℕ) (s : Memory) : Option Memory := do
  let a ← Kernel.draw.exec ty (drawCall c.table s.st (resize s.event n) 0 (.ofNat n))
  let b ← Kernel.apply.exec ty (applyCall c.columns words (Array.replicate n 1) (a.arr .dst) s.out n)
  some { s with st := a.arr .st, out := b.arr .out, event := a.arr .dst }

theorem first_ones {n i : ℕ} (hi : i ≤ n) : Model.first (Array.replicate n 1) i = i := by
  induction i with
  | zero => rfl
  | succ i ih =>
    have hi' : i < n := hi
    rw [Kernel.first_succ, ih hi'.le, show (Array.replicate n (1 : UInt64)).getD i 0 = 1 by simp [hi']]
    rfl

theorem eventsOf_ones {n i : ℕ} (hi : i < n) (ev : Array UInt64) :
    Model.eventsOf (Array.replicate n 1) ev i = [(ev.getD i 0).toNat] := by
  rw [Model.eventsOf, first_ones hi.le, show (Array.replicate n (1 : UInt64)).getD i 0 = 1 by simp [hi]]
  rfl

theorem Coins.implements (c : Coins words) (hn : n < 2 ^ 32) (hD : D ≤ 64 * words) :
    Implements n words D 0 (c.exec n) (c.flips n D) := by
  intro left s hs
  have hB := ofNat_toNat hn
  obtain ⟨a, ha, ast, aev⟩ := draw_code c.table 0 (.ofNat n) hs.st ((size_resize s.event _).trans hB.symm)
  rw [hB] at ast aev
  have evsize : (a.arr .dst).size = n := by rw [aev, Kernel.size_draw]
  have drawn : Kernel.Table c.table.slots c.table.shift (· < 2 ^ c.table.k) :=
    c.table.table.mono fun x hx => by
      by_contra h
      exact hx (by rw [c.equal, if_neg h])
  have small : ∀ x < 2 ^ c.table.k, x < 2 ^ 32 := fun x hx =>
    hx.trans (Nat.pow_lt_pow_right (by decide) (by have := c.table.le_max; omega))
  obtain ⟨b, hb, bout⟩ := apply_code (n := n) (cnt := Array.replicate n 1) (ev := a.arr .dst) c.packed (by positivity)
    { shots := hn
      cnt_le := Array.size_replicate.ge
      cnt_size := by rw [Array.size_replicate]; omega
      cnt_narrow := fun v hv => by rw [Array.eq_of_mem_replicate hv]; decide
      ev_le := (first_ones le_rfl).trans_le evsize.ge
      ev_size := by omega
      ev_narrow := by rw [aev]; exact draw_narrow
      all := fun e he => by rw [aev]; exact Kernel.draw_mem drawn small (he.trans_eq (first_ones le_rfl)) }
    hs.out hs.out_size
  refine ⟨{ s with st := a.arr .st, out := b.arr .out, event := a.arr .dst },
    by simp only [Coins.exec, ha, hb, Option.bind_eq_bind, Option.bind_some], ⟨?_, ?_, ?_, hs.stamp, hs.epoch⟩, ?_, ?_⟩
  · rw [ast]; rfl
  · rw [bout, Model.size_apply]; exact hs.out
  · rw [bout, Model.size_apply]; exact hs.out_size
  · rw [ast, Coins.flips, Reader.run_map, Reader.run_list]
  · intro i j
    rw [bout, Model.bit_apply c.packed.fits (j.2.trans_le hD) i.2 hs.out, eventsOf_ones i.2, Coins.flips, Reader.run_map,
      Reader.run_list]
    have := getD_draw c.table (by rw [c.table_lo]; decide) i.2 (Model.Rng.ofArray s.st).word
    rw [c.table_lo, ← aev] at this
    have hl : ((List.range n).map fun i => c.table.pick ((Model.Rng.ofArray s.st).word i)).getD i 0 =
        c.table.pick ((Model.Rng.ofArray s.st).word i) := by simp [i.2]
    dsimp only
    rw [List.foldl_cons, List.foldl_nil, Bool.false_xor, this, hl]

/-- The loop at the end of `Background::add`: `rows[i * words + w] ^= constant_[w]` for all shots `i` and all `w < words`. -/
def addRow (row : Array UInt64) (shots words : ℕ) (out : Array UInt64) : Array UInt64 :=
  (List.range shots).foldl (init := out) fun o i =>
    (List.range words).foldl (init := o) fun o w => Model.xorAt o (i * words + w) (row.getD w 0)

theorem foldl_xor_single (n a : ℕ) (q : ℕ → Bool) :
    (List.range n).foldl (fun p x => p ^^ (x == a && q x)) false = (decide (a < n) && q a) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.foldl_append, ih, List.foldl_cons, List.foldl_nil]
    rcases lt_trichotomy a n with h | rfl | h
    · simp [h, Nat.lt_succ_of_lt h, beq_false_of_ne h.ne']
    · simp
    · simp [h.ne, show ¬ a < n by omega, show ¬ a < n + 1 by omega]

theorem size_addRow (row : Array UInt64) (shots words : ℕ) (out : Array UInt64) :
    (addRow row shots words out).size = out.size :=
  Model.size_foldl _ (fun _ _ => Model.size_foldl _ (fun _ _ => Model.size_xorAt ..) _ _) _ _

theorem bit_addRow (row : Array UInt64) {shots words : ℕ} {out : Array UInt64} (hout : shots * words ≤ out.size) {i b : ℕ}
    (hi : i < shots) (hb : b < 64 * words) :
    Model.bit words (addRow row shots words out) i b = (Model.bit words out i b ^^ Model.bit words row 0 b) := by
  have hb' : b / 64 < words := Nat.div_lt_of_lt_mul hb
  have hin : i * words + b / 64 < out.size := by
    have := (Nat.mul_le_mul_right words hi).trans hout
    rw [Nat.succ_mul] at this
    omega
  rw [addRow, Model.bit_foldl (f := fun x => x == i && Model.bit words row 0 b) _
    (fun _ _ => Model.size_foldl _ (fun _ _ => Model.size_xorAt ..) _ _)]
  · rw [foldl_xor_single, decide_eq_true hi, Bool.true_and]
  · intro o x _ ho
    rw [Model.bit_foldl (f := fun w => w == b / 64 && (x == i && (row.getD w 0).toNat.testBit (b % 64))) _
      (fun _ _ => Model.size_xorAt ..)]
    · rw [foldl_xor_single, decide_eq_true hb', Bool.true_and]
      show _ = (_ ^^ (x == i && (row.getD (0 * words + b / 64) 0).toNat.testBit (b % 64)))
      rw [Nat.zero_mul, Nat.zero_add]
    · intro o' w hw ho'
      have hw := List.mem_range.1 hw
      rw [Model.bit_xorAt (by rw [ho', ho]; exact hin)]
      congr 1
      rw [← Bool.and_assoc]
      congr 1
      rw [Bool.eq_iff_iff, Bool.and_eq_true, beq_iff_eq, beq_iff_eq, beq_iff_eq]
      constructor
      · intro h
        have h1 : x = i := by
          have := congrArg (· / words) h
          simpa [Nat.mul_comm _ words, Nat.mul_add_div (by omega : 0 < words), Nat.div_eq_of_lt hw, Nat.div_eq_of_lt hb'] using this
        subst h1
        exact ⟨by omega, rfl⟩
      · rintro ⟨rfl, rfl⟩; rfl

/-- `Background::add`: the tables of coins one after the other, then the constant row, unless it is empty. -/
def Background.exec (b : Background words) (n : ℕ) (s : Memory) : Option Memory := do
  let t ← b.coins.foldlM (fun s c => c.exec n s) s
  some (if b.constant.isEmpty then t else { t with out := addRow b.constant n words t.out })

theorem Background.implements (b : Background words) (hn : n < 2 ^ 32) (hD : D ≤ 64 * words) :
    Implements n words D 0 (b.exec n) (b.flips n D) := by
  have constant : Implements n words D 0
      (fun s => some (if b.constant.isEmpty then s else { s with out := addRow b.constant n words s.out }))
      (.done fun _ j => Model.bit words b.constant 0 j) := by
    intro left s hs
    by_cases h : b.constant.isEmpty
    · refine ⟨s, congrArg some (if_pos h), hs, (toArray_ofArray hs.st).symm, fun i j => ?_⟩
      have h0 : b.constant = #[] := Array.isEmpty_iff.1 h
      simp [Reader.run, h0, Model.bit]
    · refine ⟨{ s with out := addRow b.constant n words s.out }, congrArg some (if_neg h), ⟨hs.st, ?_, ?_, hs.stamp, hs.epoch⟩,
        (toArray_ofArray hs.st).symm, fun i j => bit_addRow b.constant hs.out i.2 (j.2.trans_le hD)⟩
      · rw [size_addRow]; exact hs.out
      · rw [size_addRow]; exact hs.out_size
  unfold Background.exec Background.flips
  induction b.coins with
  | nil => exact constant
  | cons c cs ih =>
    simp only [List.foldlM_cons, bind_assoc]
    exact (c.implements hn hD).seq ih

/-! ### `Sampler::chunk` -/

/-- One stage of `Sampler::chunk`. -/
def Stage.exec : Stage m words → Memory → Option Memory
  | .block b => b.exec
  | .grouped g => g.exec (2 ^ m)
  | .background b => b.exec (2 ^ m)

theorem Stage.implements (stage : Stage m words) (hm : m ≤ 12) (hD : D ≤ 64 * words) :
    Implements (2 ^ m) words D (2 ^ m) stage.exec (stage.flips D) := by
  have hn : 2 ^ m < 2 ^ 32 := Nat.pow_lt_pow_right (by decide) (by omega)
  cases stage with
  | block b => exact (b.implements hD).mono (Nat.zero_le _)
  | grouped g => exact g.implements hn hD
  | background b => exact (b.implements hn hD).mono (Nat.zero_le _)

namespace Sampler

/-- The stages of `Sampler::chunk`, one after the other. -/
def exec (S : Sampler m words) : Memory → Option Memory := S.foldr (fun stage e s => (stage.exec s).bind e) some

theorem implements (S : Sampler m words) (hm : m ≤ 12) (hD : D ≤ 64 * words) :
    Implements (2 ^ m) words D (S.length * 2 ^ m) S.exec (S.flips D) := by
  unfold exec flips
  induction S with
  | nil => exact Implements.nothing.mono (Nat.zero_le _)
  | cons stage S ih => rw [List.length_cons, Nat.succ_mul]; exact (stage.implements hm hD).seq ih

/-- `Sampler::chunk` for whole rows (`width_ = body_`, so there is one step): `seed_state` puts the generator into some state
`st`, the rows are 0 (and one word more, which `copy_rows` may read), and the stages follow. -/
def chunk (S : Sampler m words) (st : Array UInt64) (s : Memory) : Option Memory :=
  S.exec { s with st, out := Array.replicate (2 ^ m * words + 1) 0 }

/-- The chunks that a thread computes one after the other, with the same `Scratch`: the rows of each. `sts` are the states
that `seed_state` gives for them. -/
def chunks (S : Sampler m words) : List (Array UInt64) → Memory → Option (List (Array UInt64))
  | [], _ => some []
  | st :: sts, s => (S.chunk st s).bind fun t => (S.chunks sts t).map (t.out :: ·)

end Sampler

theorem bit_zeros (n words i j : ℕ) : Model.bit words (Array.replicate n 0) i j = false := by
  have : (Array.replicate n (0 : UInt64)).getD (i * words + j / 64) 0 = 0 := by
    rw [Array.getD_eq_getD_getElem?, Array.getElem?_replicate]
    split <;> rfl
  rw [Model.bit, this, UInt64.toNat_zero, Nat.zero_testBit]

/-- **`Sampler::chunk`** for whole rows. The calls of the printed functions never do anything undefined, and the bits in the
rows at the end are the function `S.pattern` of the first words of the generator. By `chunk_law`, this function turns
independent uniform words into independent shots of the noise model, up to the error of the tables.

`words < 2^32` and `2^m ≤ 4096` hold by `Layout`, `kMaxChunk` and `kLongChunk`; `S.length` is the number of stages, `D` the
number of output bits, and `M` an upper bound of the number of words that a chunk reads. -/
theorem chunk_code (S : Sampler m words) (hm : m ≤ 12) (hwords : words < 2 ^ 32) (hD : D ≤ 64 * words) {M : ℕ}
    (hM : (S.flips D).depth ≤ M) {st : Array UInt64} (hst : st.size = 4) (left : ℕ) {s : Memory}
    (stamp : ∀ v ∈ s.stamp, v.toNat ≤ s.epoch.toNat) (epoch : s.epoch.toNat + (left + S.length * 2 ^ m) < 2 ^ 64) :
    ∃ t, S.chunk st s = some t ∧
      (∀ (i : Fin (2 ^ m)) (j : Fin D),
        Model.bit words t.out i j = S.pattern D (fun k : Fin M => (Model.Rng.ofArray st).word k) i j) ∧
      (∀ v ∈ t.stamp, v.toNat ≤ t.epoch.toNat) ∧ t.epoch.toNat + left < 2 ^ 64 := by
  have hsize : 2 ^ m * words + 1 < 2 ^ 64 := by
    have := Nat.mul_le_mul (Nat.pow_le_pow_right two_pos hm) hwords.le
    omega
  obtain ⟨t, ht, tok, _, tbits⟩ := S.implements hm hD left { s with st, out := Array.replicate (2 ^ m * words + 1) 0 }
    ⟨hst, by simp, by simpa using hsize, stamp, epoch⟩
  have h : (S.flips D).run (Model.Rng.ofArray st).word =
      (S.flips D).run (extend fun k : Fin M => (Model.Rng.ofArray st).word k) :=
    Reader.run_congr _ fun k hk => by rw [extend, dif_pos (hk.trans_le hM)]
  refine ⟨t, ht, fun i j => ?_, tok.stamp, tok.epoch⟩
  rw [tbits, bit_zeros, Bool.false_xor, Sampler.pattern, ← h]

/-- **A whole run of the printed code.** A thread starts with an empty `Scratch` and computes any number of chunks, one after
the other. Every chunk is the function `S.pattern` of the words that its own generator gives. So `run_law` says how far the
rows of a run are from independent shots of the noise model, if all these words are independent and uniform. -/
theorem run_code (S : Sampler m words) (hm : m ≤ 12) (hwords : words < 2 ^ 32) (hD : D ≤ 64 * words) {M : ℕ}
    (hM : (S.flips D).depth ≤ M) (sts : List (Array UInt64)) (hsts : ∀ st ∈ sts, st.size = 4)
    (short : sts.length * (S.length * 2 ^ m) < 2 ^ 64) :
    ∃ rows, S.chunks sts ⟨#[], #[], #[], #[], #[], 0⟩ = some rows ∧ rows.length = sts.length ∧
      ∀ (k : ℕ) (hk : k < sts.length) (i : Fin (2 ^ m)) (j : Fin D),
        Model.bit words (rows.getD k #[]) i j = S.pattern D (fun n : Fin M => (Model.Rng.ofArray sts[k]).word n) i j := by
  suffices h : ∀ s : Memory, (∀ v ∈ s.stamp, v.toNat ≤ s.epoch.toNat) →
      s.epoch.toNat + sts.length * (S.length * 2 ^ m) < 2 ^ 64 → ∃ rows, S.chunks sts s = some rows ∧
        rows.length = sts.length ∧ ∀ (k : ℕ) (hk : k < sts.length) (i : Fin (2 ^ m)) (j : Fin D),
          Model.bit words (rows.getD k #[]) i j = S.pattern D (fun n : Fin M => (Model.Rng.ofArray sts[k]).word n) i j from
    h _ (by simp) (by simpa using short)
  clear short
  induction sts with
  | nil => exact fun s _ _ => ⟨[], rfl, rfl, fun k hk => absurd hk (Nat.not_lt_zero k)⟩
  | cons st sts ih =>
    intro s hstamp hepoch
    rw [List.length_cons, Nat.succ_mul] at hepoch
    obtain ⟨t, ht, tbits, tstamp, tepoch⟩ := chunk_code S hm hwords hD hM (hsts st List.mem_cons_self) _ hstamp hepoch
    obtain ⟨rows, hrows, hlen, hbits⟩ := ih (fun st h => hsts st (List.mem_cons_of_mem _ h)) t tstamp tepoch
    refine ⟨t.out :: rows, by rw [Sampler.chunks, ht, Option.bind_some, hrows]; rfl, by simp [hlen], fun k hk => ?_⟩
    cases k with
    | zero => exact tbits
    | succ k => exact hbits k (Nat.lt_of_succ_lt_succ hk)

/-! ### The law of one call, and of a run -/

/-- **What a good generator is.** A program computes the function `f` of the words of its generator, the state of which is random
with law `G`. Take any set `A` of outputs. If the words of the generator lead to `A` with a probability that exceeds the one
for words with the law `U` by at most `δ`, then so does the program. -/
theorem prob_le_of_good {Ω W α : Type*} {G : PMF Ω} {word : Ω → W} {f : W → α} {out : Ω → α}
    (h : ∀ ω ∈ G.support, out ω = f (word ω)) {U : PMF W} {A : Set α} {δ : ℝ≥0∞}
    (good : (G.map word).toOuterMeasure (f ⁻¹' A) ≤ U.toOuterMeasure (f ⁻¹' A) + δ) :
    (G.map out).toOuterMeasure A ≤ (U.map f).toOuterMeasure A + δ := by
  rw [PMF.toOuterMeasure_map_apply] at good
  rw [PMF.toOuterMeasure_map_apply, PMF.toOuterMeasure_map_apply]
  refine le_of_eq_of_le (PMF.toOuterMeasure_apply_eq_of_inter_support_eq _ ?_) good
  exact Set.ext fun ω => and_congr_left fun hω => by simp only [Set.mem_preimage, h ω hω]

/-- The rows after one call of `scaler_scatter` for the block `b`, if they were `out` before and the generator was in the state
`st`. The result is `none` if the program does anything undefined. -/
def Block.after (b : Block m words) (out st : Array UInt64) : Option (Array UInt64) :=
  (b.exec ⟨st, out, #[], #[], #[], 0⟩).map Memory.out

/-- **One call of the printed `scaler_scatter` samples the noise model** of its block of columns. This joins the semantics of the C
code (`Kernel.scatter_correct`), the lemma about bits (`Model.bit_scatter`) and the theorem about laws (`scatter_law`).

`out` may have any contents. The call never does anything undefined. What it flips has the law of `2^m` independent shots of the
noise model, up to `b.countError + b.columnError` and an error `δ` that is due to the generator: the state of the generator is
random with any law `G`, `A` is any set of outputs, and `δ` is by how much the probability of `A` grows if the `M` words that the
call may read come from this generator instead of being independent and uniform. -/
theorem scatter_code_law (b : Block m words) {out : Array UInt64} (hout : 2 ^ m * words ≤ out.size)
    (hsize : out.size < 2 ^ 64) (hD : D ≤ 64 * words) {M : ℕ} (hM : ∀ r, b.count.pick r < M) (G : PMF (Array UInt64))
    (hG : ∀ st ∈ G.support, st.size = 4) (A : Set (Fin (2 ^ m) → Fin D → Bool)) (δ : ℝ≥0∞)
    (good : (G.map fun st (i : Fin M) => (Model.Rng.ofArray st).word i).toOuterMeasure
        ((fun w => ((b.flips D).run (extend w)).1) ⁻¹' A) ≤
      (uniformWords M).toOuterMeasure ((fun w => ((b.flips D).run (extend w)).1) ⁻¹' A) + δ) :
    (∀ st ∈ G.support, (b.after out st).isSome) ∧
      (G.map fun st (i : Fin (2 ^ m)) (j : Fin D) =>
        Model.bit words out i j ^^ Model.bit words ((b.after out st).getD #[]) i j).toOuterMeasure A ≤
        (indep fun _ : Fin (2 ^ m) => b.noise D).toOuterMeasure A + (δ + (b.countError + b.columnError)) := by
  have code : ∀ st ∈ G.support, ∃ rows, b.after out st = some rows ∧ ∀ (i : Fin (2 ^ m)) (j : Fin D),
      (Model.bit words out i j ^^ Model.bit words rows i j) =
        ((b.flips D).run (extend fun i : Fin M => (Model.Rng.ofArray st).word i)).1 i j := by
    intro st hst
    obtain ⟨t, ht, _, _, bits⟩ := b.implements hD 0 ⟨st, out, #[], #[], #[], 0⟩ ⟨hG st hst, hout, hsize, by simp, by simp⟩
    refine ⟨t.out, by rw [Block.after, ht]; rfl, fun i j => ?_⟩
    rw [bits, ← Bool.xor_assoc, Bool.xor_self, Bool.false_xor]
    exact congrArg (fun p : (Fin (2 ^ m) → Fin D → Bool) × ℕ => p.1 i j)
      (Reader.run_congr _ fun k hk => by rw [extend, dif_pos (hk.trans_le (b.depth_flips hM D))])
  constructor
  · intro st hst
    obtain ⟨rows, h, _⟩ := code st hst
    rw [h]; rfl
  · refine (prob_le_of_good (fun st hst => ?_) good).trans ?_
    · obtain ⟨rows, h, bits⟩ := code st hst
      funext i j
      rw [h]; exact bits i j
    · rw [uniformWords_run _ M (b.depth_flips hM D)]
      refine (add_le_add ((prob_le_add_tv _ _ A).trans (add_le_add le_rfl (b.tv_flips D))) le_rfl).trans_eq ?_
      ring

/-- `run_code_law` for any code that computes `S.pattern` from the words of its generators. `rows k` is its chunk `k`. -/
theorem Sampler.law_of_good (S : Sampler m words) {M K : ℕ} (hM : (S.flips D).depth ≤ M) (G : PMF (Fin K → Array UInt64))
    {rows : Fin K → Array UInt64 → Fin (2 ^ m) → Fin D → Bool}
    (code : ∀ st ∈ G.support, ∀ k, rows k (st k) = S.pattern D fun i : Fin M => (Model.Rng.ofArray (st k)).word i)
    (A : Set (Fin K → Fin (2 ^ m) → Fin D → Bool)) (δ : ℝ≥0∞)
    (good : (G.map fun st k (i : Fin M) => (Model.Rng.ofArray (st k)).word i).toOuterMeasure
        ((fun w k => S.pattern D (w k)) ⁻¹' A) ≤
      (indep fun _ : Fin K => uniformWords M).toOuterMeasure ((fun w k => S.pattern D (w k)) ⁻¹' A) + δ) :
    (G.map fun st k => rows k (st k)).toOuterMeasure A ≤
      (indep fun _ : Fin K => indep fun _ : Fin (2 ^ m) => S.noise D).toOuterMeasure A + (δ + S.error K) := by
  refine (prob_le_of_good (fun st hst => funext (code st hst)) good).trans ?_
  rw [indep_map (fun _ : Fin K => uniformWords M) fun _ => S.pattern D]
  refine (add_le_add ((prob_le_add_tv _ _ A).trans (add_le_add le_rfl (run_law S K D hM))) le_rfl).trans_eq ?_
  ring

/-- The output bits of a chunk of the printed code that works in the memory `s`. (There is a result, by `chunk_code`.) -/
def Sampler.rows (S : Sampler m words) (D : ℕ) (s : Memory) (st : Array UInt64) (i : Fin (2 ^ m)) (j : Fin D) : Bool :=
  ((S.chunk st s).map fun t => Model.bit words t.out i j).getD false

/-- **The printed code samples the noise model.** It computes `K` chunks, chunk `k` from the state `st k` of its generator, in a
memory `s k` with any old contents that `chunk_code` allows. The law `G` of the states is arbitrary; it may be the one that
`seed_state` gives for a random seed. Let `A` be any set of outputs, for example those that some statistical test rejects.
If this test, applied to what `S.pattern` makes of the words of the generator, rejects them with a probability that exceeds the
one for truly random words by at most `δ`, then it rejects the output of the code with a probability that exceeds the one for
independent shots of the noise model by at most `δ + S.error K`.

(An assumption about the test is needed. No law of the 256 bits of a state makes more than four words independent and uniform,
so there are tests that recognise the generator; for a good generator they have nothing to do with sampling.) -/
theorem run_code_law (S : Sampler m words) (hm : m ≤ 12) (hwords : words < 2 ^ 32) (hD : D ≤ 64 * words) {M K : ℕ}
    (hM : (S.flips D).depth ≤ M) (s : Fin K → Memory) (stamp : ∀ k, ∀ v ∈ (s k).stamp, v.toNat ≤ (s k).epoch.toNat)
    (epoch : ∀ k, (s k).epoch.toNat + S.length * 2 ^ m < 2 ^ 64) (G : PMF (Fin K → Array UInt64))
    (hG : ∀ st ∈ G.support, ∀ k, (st k).size = 4) (A : Set (Fin K → Fin (2 ^ m) → Fin D → Bool)) (δ : ℝ≥0∞)
    (good : (G.map fun st k (i : Fin M) => (Model.Rng.ofArray (st k)).word i).toOuterMeasure
        ((fun w k => S.pattern D (w k)) ⁻¹' A) ≤
      (indep fun _ : Fin K => uniformWords M).toOuterMeasure ((fun w k => S.pattern D (w k)) ⁻¹' A) + δ) :
    (G.map fun st k => S.rows D (s k) (st k)).toOuterMeasure A ≤
      (indep fun _ : Fin K => indep fun _ : Fin (2 ^ m) => S.noise D).toOuterMeasure A + (δ + S.error K) :=
  S.law_of_good hM G (rows := fun k => S.rows D (s k)) (fun st hst k => by
    funext i j
    obtain ⟨t, ht, hbits, _⟩ := chunk_code S hm hwords hD hM (hG st hst k) 0 (stamp k) (by simpa using epoch k)
    show S.rows D (s k) (st k) i j = _
    rw [Sampler.rows, ht]; exact hbits i j) A δ good

end ScalerProb
