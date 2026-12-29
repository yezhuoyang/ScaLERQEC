import LerProof.Pools
/-!
# All rows of a door at once

`Account.doorOk` checks the rows of a door with a few operations on numbers that have one block for each row.  The rows of the next doors
are first added up for each form of a run or a gap (`Pools`), because these sums get the same factors.
The rows for the single rivals have checks of their own (`Rivals`).
-/
namespace LerProof
open DecoderProof
namespace Grid
open Tables (cut)

/-! ### The comparison -/

namespace Account
variable {A : Account}

/-- The first `n` rows of one kind are at least the rows in the blocks of `x`. -/
noncomputable def coversOk (A : Account) (own : Bool) (s n x : Nat) : Bool :=
  let mask := halves A.width A.span n
  let len := 2 * A.span * n
  lanesLe A.width len (2 ^ (A.width - 1) * ones A.width len)
    ((x >>> (A.width * bif own then A.route.mid else A.route.mid + 1)) &&& mask)
    (((bif own then A.page s else A.page s >>> (A.width * A.span)) &&& mask) * 2 ^ (A.route.base + A.fine))

theorem sums_lt (wide : A.Wide) {own : Bool} {s : Nat} {ts : Fan → Lot → List (Nat × Nat)} (small : A.caps s ts < 2 ^ A.width)
    (pages : ∀ f ∈ (A.route.stop s).fans, A.pageOk f.next = true)
    (turns : ∀ f ∈ (A.route.stop s).fans, ∀ l ∈ f.lots, l.turn + 1 ≤ 2 * A.route.mid) : A.sums own s ts < 2 ^ A.block := by
  refine Vec.lt_of_lanes wide.1 fun q hq => ?_
  rw [(sums_fits wide pages).lanes small]
  refine sum_zero fun f hf => sum_zero fun l hl => ?_
  have turn := turns f hf l hl
  have zero (i a : Nat) (ha : a ≤ 2 * A.route.mid + 1) : Fits.up (lane A.width (A.row (!own) f.next i)) a q = 0 := by
    rw [Fits.up, if_neg (by rw [span] at hq; omega)]; exact row_over _ _ _ (by rw [span] at *; omega)
  refine sum_zero fun t _ => ?_
  dsimp only
  rw [zero _ _ (by cases own <;> simp only [cond_true, cond_false] <;> omega),
    zero _ _ (by cases own <;> simp only [cond_true, cond_false] <;> omega)]
  simp

/-- **One comparison for many rows.** -/
theorem rows_ok (wide : A.Wide) {own : Bool} {s : Nat} {L : List (Fan → Lot → List (Nat × Nat))}
    (small : ∀ ts ∈ L, A.caps s ts < 2 ^ A.width) (pages : ∀ f ∈ (A.route.stop s).fans, A.pageOk f.next = true) (page : A.pageOk s = true)
    (turns : ∀ f ∈ (A.route.stop s).fans, ∀ l ∈ f.lots, l.turn + 1 ≤ 2 * A.route.mid)
    (h : A.coversOk own s L.length (stack A.block (L.map (A.sums own s))) = true) {i : Nat} (hi : i < L.length) : A.RowOk own s i L[i] := by
  have mem : L[i] ∈ L := List.getElem_mem hi
  refine row_ok wide (small _ mem) (fun q hq => ?_) pages page turns
  have w0 := wide.1
  have s0 : 0 < A.span := Nat.succ_pos _
  rw [coversOk, ones_eq w0, fill_times] at h
  have key := lanesLe_sound w0 h (2 * A.span * i + q) (by
    have : 2 * A.span * i + 2 * A.span ≤ 2 * A.span * L.length := by rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ hi
    omega)
  have big : q < 2 * A.span := by omega
  -- the left side
  have left : lane A.width ((stack A.block (L.map (A.sums own s)) >>> (A.width * bif own then A.route.mid else A.route.mid + 1)) &&&
      halves A.width A.span L.length) (2 * A.span * i + q) =
        lane A.width (A.sums own s L[i] >>> (A.width * bif own then A.route.mid else A.route.mid + 1)) q := by
    rw [lane_block big, lane_halves w0 s0, if_pos hi, lane_mod, if_pos hq, ← lane_block big, lane_shiftRight, lane_shiftRight]
    generalize ha : (bif own then A.route.mid else A.route.mid + 1) = a
    have ha : a ≤ A.route.mid + 1 := by rw [← ha]; cases own <;> simp
    rw [Nat.add_assoc, lane_block (by rw [span] at *; omega)]
    congr 1
    rw [show A.width * (2 * A.span) = A.block from rfl, lane_stack fun x hx => ?_, List.getD_eq_getElem?_getD, List.getElem?_map,
      List.getElem?_eq_getElem hi]
    simp only [Option.map_some, Option.getD_some]
    obtain ⟨ts, hts, rfl⟩ := List.mem_map.1 hx
    exact sums_lt wide (small ts hts) pages turns
  -- the right side
  have cap (q : Nat) := page_le (own := own) wide page i q
  have fits : 2 ^ (A.route.base + A.fine) * A.cap < 2 ^ A.width := by
    have := wide.2
    have c : A.cap < 2 ^ A.bits := by have := Nat.two_pow_pos A.bits; rw [Account.cap]; omega
    refine Nat.lt_of_lt_of_le ((Nat.mul_lt_mul_left (Nat.two_pow_pos _)).2 c) ?_
    rw [← Nat.pow_add]; exact Nat.pow_le_pow_right (by decide) (by omega)
  have right (q : Nat) (hq : q < A.span) : lane A.width ((bif own then A.page s else A.page s >>> (A.width * A.span)) &&&
      halves A.width A.span L.length) (2 * A.span * i + q) = lane A.width (A.row own s i) q := by
    rw [lane_block (by omega), lane_halves w0 s0, if_pos hi]
    exact congrArg (lane A.width · q) (lane_page own s i)
  have small (q : Nat) : lane A.width ((bif own then A.page s else A.page s >>> (A.width * A.span)) &&&
      halves A.width A.span L.length) q ≤ A.cap := by
    rw [lane_and]
    refine Nat.le_trans Nat.and_le_left ?_
    cases own with
    | true => exact page_lane wide page q
    | false => rw [cond_false, lane_shiftRight]; exact page_lane wide page _
  have times {x : Nat} (hx : ∀ q, lane A.width x q ≤ A.cap) (q : Nat) :
      lane A.width (x * 2 ^ (A.route.base + A.fine)) q = 2 ^ (A.route.base + A.fine) * lane A.width x q := by
    rw [Nat.mul_comm]; exact lane_mul (fun q => Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ (hx q)) fits) q
  rw [left, times small, right q hq] at key
  rwa [times cap]
/-! ### The sums over the runs, for the kernel

These functions use recursors, and the fields of runs are taken out by one step: the kernel does not compute a term again
that it has seen, but it can only see this when the numbers of a term are written out. -/

section
variable (A)

/-- The terms for each form of a run and of a gap. -/
def runTerms (P : RunRow) : List (List (Nat × Nat)) := [(0, 2 ^ A.fine)] :: ((1, 2 ^ A.fine) :: P.mids) :: P.steps
def gapTerms (P : GapRow) : List (List (Nat × Nat)) :=
  [(0, 2 ^ A.fine)] :: [(0, P.alone), (P.start, P.weight), (1, 2 ^ A.fine)] :: P.steps

/-- A row for the single rivals of the last arc of a run, which depend on the last two arcs only. -/
noncomputable def tailRow (t i : Nat) : Nat := 2 + 2 * A.ops.length + (A.route.stop t).outs.length + i

/-- The single rivals of all arcs of a run but the first one. -/
noncomputable def laterTs (t tail : Nat) : List Arc → List (Nat × Nat)
  | [_, _] => [(A.tailRow t tail, 2 ^ A.fine)]
  | [a, e, e'] => [(0, A.route.cost (A.route.ruler.early (A.route.midGap a e)) e (A.route.ruler.late (A.route.midGap e e'))),
      (A.tailRow t tail, 2 ^ A.fine)]
  | _ => []
noncomputable def totTs (f : Fan) (l : Lot) : List (Nat × Nat) :=
  (1, 2 ^ A.fine) :: ((A.forms.run f.run).mids ++ A.laterTs f.next l.tail l.arcs)

def sameArc (a b : Arc) : Bool := Nat.beq a.edge b.edge && Nat.beq a.tail b.tail && Nat.beq a.head b.head

/-- The number of the tail is that of the last two arcs. -/
noncomputable def tailIs (t tail : Nat) (l : List Arc) : Bool :=
  let is_ (e e' : Arc) : Bool :=
    let T := (A.route.stop t).tails.get tail
    Nat.blt tail (A.route.stop t).tailCount && sameArc e T.1 && sameArc e' T.2
  match l with
  | [_] => true
  | [e, e'] => is_ e e'
  | [_, e, e'] => is_ e e'
  | _ => true

noncomputable def share (_ : Account) (l : List Lot) : Nat := List.rec 0 (fun a _ r => Nat.add r (Nat.add a.lo a.hi)) l

/-- What the rows for the last arcs, and those for the classes of the next door, add to the sums. -/
noncomputable def later : Fan → Nat
  | ⟨t, _, _, _, _, _, _, _, lots⟩ => List.rec 0 (fun a _ r => Lot.rec (fun arcs own turn lo hi tail =>
      Nat.add r (Nat.mul (A.copies true ⟨arcs, own, turn, lo, hi, tail⟩) (A.rowSum false t (A.laterTs t tail arcs)))) a) lots
noncomputable def other : Fan → Nat
  | ⟨t, _, _, _, _, _, kin, kout, lots⟩ => A.bundle false lots * (2 ^ A.fine * A.row true t (2 + A.ops.length + kin) * 2 ^ A.block +
      2 ^ A.fine * A.row true t 0 * 2 ^ (A.block * A.massRow kout))

/-- The rows of one next door. -/
noncomputable def fanOwn (f : Fan) : Nat :=
  A.bundle true f.lots * stack A.block ((A.runTerms (A.forms.run f.run)).map (dot (A.row (!true) f.next))) + A.later f * 2 ^ A.block
noncomputable def fanGap (f : Fan) : Nat :=
  A.bundle false f.lots * stack A.block ((A.gapTerms (A.forms.gap f.form)).map (dot (A.row (!false) f.next))) + A.other f

/-- The largest sum of the factors in some lists of terms. -/
noncomputable def most (_ : Account) (L : List (List (Nat × Nat))) : Nat :=
  List.rec 0 (fun ts _ r => (fun x => bif Nat.ble x r then r else x) (dot (fun _ => 1) ts)) L

/-- A limit for the lanes of the two sums. -/
noncomputable def capOwn : Fan → Nat
  | ⟨_, _, _, _, _, i, _, _, lots⟩ => A.share lots * (A.cap * (A.most (A.runTerms (A.forms.run i)) + (2 ^ A.fine + A.route.ruler.total)))
noncomputable def capGap : Fan → Nat
  | ⟨_, _, _, _, i, _, _, _, lots⟩ => A.share lots * (A.cap * (A.most (A.gapTerms (A.forms.gap i)) + 2 ^ A.fine))

noncomputable def overFans (_ : Account) (g : Fan → Nat) (l : List Fan) : Nat := List.rec 0 (fun f _ r => Nat.add r (g f)) l

/-- All rows of a door, form by form. -/
noncomputable def doorOwn (l : List Fan) : Nat :=
  A.pools true Fan.run (fun i => A.runTerms (A.forms.run i)) (2 + 2 * A.ops.length) l + A.overFans A.later l * 2 ^ A.block
noncomputable def doorGap (l : List Fan) : Nat :=
  A.pools false Fan.form (fun i => A.gapTerms (A.forms.gap i)) (2 + A.ops.length) l + A.overFans A.other l

/-- The checks of a door that is not at the far side: the forms of its runs and the room for the sums, and the rows for each reading. -/
noncomputable def roomOk (s : Nat) : Bool :=
  let S := A.route.stop s
  (Nat.blt S.place A.route.sheet.n || Nat.beq S.place (A.route.sheet.n + 1)) && A.pageOk s &&
    (S.fans.all fun f => A.gapFormOk S f && Nat.blt f.run A.forms.runCount &&
      f.lots.all fun l => A.runFormOk f l && A.tailIs f.next l.tail l.arcs) &&
      Nat.blt (A.overFans A.capOwn S.fans) (2 ^ A.width) && Nat.blt (A.overFans A.capGap S.fans) (2 ^ A.width)
noncomputable def ownRowsOk (s : Nat) : Bool := A.coversOk true s (2 + A.ops.length) (A.doorOwn (A.route.stop s).fans)
noncomputable def gapRowsOk (s : Nat) : Bool :=
  A.coversOk false s (2 + 2 * A.ops.length + (A.route.stop s).outs.length) (A.doorGap (A.route.stop s).fans)
noncomputable def doorOk (s : Nat) : Bool := A.roomOk s && A.ownRowsOk s && A.gapRowsOk s

/-- Each form has terms for all states, with rows that all doors have. -/
noncomputable def shapeOk : Bool :=
  (A.forms.gaps.all fun _ P => Nat.beq P.steps.length (2 * A.ops.length) &&
    (A.gapTerms P).all fun ts => ts.all fun p => Nat.blt p.1 (2 + A.ops.length)) &&
      A.forms.runs.all fun _ P => Nat.beq P.steps.length A.ops.length &&
        (A.runTerms P).all fun ts => ts.all fun p => Nat.blt p.1 (2 + 2 * A.ops.length)

/-- What `shapeOk` checks. -/
structure Shape : Prop where
  gap : ∀ i < A.forms.gapCount, (A.forms.gap i).steps.length = 2 * A.ops.length ∧
    ∀ ts ∈ A.gapTerms (A.forms.gap i), ∀ p ∈ ts, p.1 < 2 + A.ops.length
  run : ∀ i < A.forms.runCount, (A.forms.run i).steps.length = A.ops.length ∧
    ∀ ts ∈ A.runTerms (A.forms.run i), ∀ p ∈ ts, p.1 < 2 + 2 * A.ops.length

theorem shape {B : Book} {fine top : Nat} (forms : A.forms.ok B fine top = true) (h : A.shapeOk = true) : A.Shape := by
  simp only [Forms.ok, Bool.and_eq_true] at forms
  rw [shapeOk, Bool.and_eq_true] at h
  constructor
  · intro i hi
    have := Tree.all_get forms.1.1.1.2 h.1 i (Nat.zero_le _) hi
    simp only [Bool.and_eq_true, Nat.beq_eq, List.all_eq_true, Nat.blt_eq] at this
    exact this
  · intro i hi
    have := Tree.all_get forms.1.1.2 h.2 i (Nat.zero_le _) hi
    simp only [Bool.and_eq_true, Nat.beq_eq, List.all_eq_true, Nat.blt_eq] at this
    exact this

end

/-! ### These functions are the sums -/

section
variable {own : Bool} {s t : Nat}

theorem rec_sum (g : Nat → Nat) (n : Nat) : (Nat.rec 0 (fun i r => Nat.add r (g i)) n : Nat) = ((List.range n).map g).sum := by
  induction n with
  | zero => rfl
  | succ n ih =>
    show Nat.add (Nat.rec 0 (fun i r => Nat.add r (g i)) n) (g n) = _
    rw [ih, List.range_succ, List.map_append, List.sum_append]; simp

theorem dot_class (row : Nat → Nat) (g : Nat → Nat) :
    dot row (A.byClass t g) = ((List.range (A.route.stop t).outs.length).map fun k => g k * row (A.massRow k)).sum := by
  rw [dot, byClass, List.map_map]; rfl

/-- The terms of the rows of a door, for each of the two kinds. -/
noncomputable def ownRows (A : Account) : List (Fan → Lot → List (Nat × Nat)) :=
  A.oneTs :: A.totTs :: (List.range A.ops.length).map A.ownTs
noncomputable def gapRows (A : Account) (s : Nat) : List (Fan → Lot → List (Nat × Nat)) :=
  A.oneTs :: A.totGapTs :: ((List.range (2 * A.ops.length)).map A.gapTs ++ (List.range (A.route.stop s).outs.length).map A.massTs)

theorem range_getD {α β : Type} (g : List α → β) (l : List (List α)) {n : Nat} (h : l.length = n) :
    (List.range n).map (fun i => g (l.getD i [])) = l.map g := by
  subst h
  refine List.ext_getElem (by simp) fun i a b => ?_
  simp only [List.length_map, List.length_range] at a b
  simp [List.getElem?_eq_getElem b]

/-- The sums of the rows are the sums over the runs of the blocks for one run. -/
theorem stack_sums (b : Nat) (own : Bool) (s : Nat) (L : List (Fan → Lot → List (Nat × Nat))) : stack b (L.map (A.sums own s)) =
    ((A.route.stop s).fans.map fun f => (f.lots.map fun l => A.copies own l *
      stack b (L.map fun ts => dot (A.row (!own) f.next) (ts f l))).sum).sum := by
  show stack b (L.map fun ts => ((A.route.stop s).fans.map fun f => (f.lots.map fun l => A.copies own l *
    dot (A.row (!own) f.next) (ts f l)).sum).sum) = _
  refine (stack_sum b (fun (f : Fan) (ts : Fan → Lot → List (Nat × Nat)) => (f.lots.map fun l => A.copies own l *
    dot (A.row (!own) f.next) (ts f l)).sum) _ _).trans ?_
  refine congrArg List.sum (List.map_congr_left fun f _ => ?_)
  refine (stack_sum b (fun (l : Lot) (ts : Fan → Lot → List (Nat × Nat)) => A.copies own l *
    dot (A.row (!own) f.next) (ts f l)) _ _).trans ?_
  exact congrArg List.sum (List.map_congr_left fun l _ => stack_mul _ _ _ _)

theorem sum_mul_right {α : Type} (g : α → Nat) (c : Nat) (l : List α) : (l.map g).sum * c = (l.map fun a => g a * c).sum := by
  induction l with
  | nil => exact Nat.zero_mul _
  | cons a l ih => simp only [List.map_cons, List.sum_cons, Nat.add_mul, ih]

theorem fanOwn_eq (f : Fan) (full : (A.forms.run f.run).steps.length = A.ops.length) :
    A.fanOwn f = (f.lots.map fun l => A.copies true l *
      stack A.block (A.ownRows.map fun ts => dot (A.row (!true) f.next) (ts f l))).sum := by
  obtain ⟨t, flat, norm, slot, form, i, kin, kout, lots⟩ := f
  have open_ : A.fanOwn ⟨t, flat, norm, slot, form, i, kin, kout, lots⟩ = (lots.map (A.copies true)).sum *
      stack A.block ((A.runTerms (A.forms.run i)).map (dot (A.row false t))) +
      (lots.map fun l => A.copies true l * A.rowSum false t (A.laterTs t l.tail l.arcs)).sum * 2 ^ A.block := by
    rw [← bundle_eq, ← list_sum]; rfl
  rw [open_, sum_mul_right, sum_mul_right, sum_add]
  refine congrArg List.sum (List.map_congr_left fun l hl => ?_)
  rw [Nat.mul_assoc, ← Nat.mul_add]
  congr 1
  dsimp only at full ⊢
  rw [runTerms, rowSum_eq, ownRows]
  simp only [List.map_cons, stack, List.map_map, Function.comp_def, Bool.not_true]
  rw [show (List.range A.ops.length).map (fun x => dot (A.row false t) (A.ownTs x ⟨t, flat, norm, slot, form, i, kin, kout, lots⟩ l)) =
    (A.forms.run i).steps.map (dot (A.row false t)) from range_getD _ _ full]
  have tot : dot (A.row false t) (A.totTs ⟨t, flat, norm, slot, form, i, kin, kout, lots⟩ l) =
      dot (A.row false t) ((1, 2 ^ A.fine) :: (A.forms.run i).mids) + dot (A.row false t) (A.laterTs t l.tail l.arcs) := by
    rw [totTs, ← List.cons_append, dot_append]
  rw [tot, show dot (A.row false t) (A.oneTs ⟨t, flat, norm, slot, form, i, kin, kout, lots⟩ l) = dot (A.row false t)
      [(0, 2 ^ A.fine)] from rfl]
  generalize 2 ^ A.block = b
  grind

theorem stack_unit (b n k c : Nat) (hk : k < n) (g : Nat → Nat) (h : ∀ i, g i = if k = i then c else 0) :
    stack b ((List.range n).map g) = c * 2 ^ (b * k) := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [List.range_succ, List.map_append, stack_append, List.length_map, List.length_range]
    rcases Nat.lt_or_ge k n with lt | ge
    · rw [ih lt]; simp [stack, h n, show k ≠ n by omega]
    · obtain rfl : k = n := by omega
      rw [show (List.range k).map g = (List.range k).map fun _ => 0 from List.map_congr_left fun i hi => by
        rw [h, if_neg (by have := List.mem_range.1 hi; omega)], stack_zero]
      simp [stack, h k]

theorem fanGap_eq (s : Nat) (f : Fan) (full : (A.forms.gap f.form).steps.length = 2 * A.ops.length)
    (kout : f.kout < (A.route.stop s).outs.length) : A.fanGap f = (f.lots.map fun l => A.copies false l *
      stack A.block ((A.gapRows s).map fun ts => dot (A.row (!false) f.next) (ts f l))).sum := by
  obtain ⟨t, flat, norm, slot, form, i, kin, kout', lots⟩ := f
  have open_ : A.fanGap ⟨t, flat, norm, slot, form, i, kin, kout', lots⟩ = (lots.map (A.copies false)).sum *
      (stack A.block ((A.gapTerms (A.forms.gap form)).map (dot (A.row true t))) +
        2 ^ A.fine * A.row true t (2 + A.ops.length + kin) * 2 ^ A.block +
          2 ^ A.fine * A.row true t 0 * 2 ^ (A.block * A.massRow kout')) := by
    rw [← bundle_eq, Nat.add_assoc, Nat.mul_add]; rfl
  rw [open_, sum_mul_right]
  refine congrArg List.sum (List.map_congr_left fun l _ => ?_)
  congr 1
  dsimp only at full kout ⊢
  rw [gapTerms, gapRows]
  simp only [List.map_cons, stack, List.map_append, List.map_map, stack_append, List.length_map, List.length_range, Function.comp_def,
    Bool.not_false]
  rw [show (List.range (2 * A.ops.length)).map (fun x =>
      dot (A.row true t) (A.gapTs x ⟨t, flat, norm, slot, form, i, kin, kout', lots⟩ l)) =
        (A.forms.gap form).steps.map (dot (A.row true t)) from range_getD _ _ full,
    stack_unit A.block _ kout' (2 ^ A.fine * A.row true t 0) kout _ fun k => ?_]
  · have tot : dot (A.row true t) (A.totGapTs ⟨t, flat, norm, slot, form, i, kin, kout', lots⟩ l) =
        dot (A.row true t) [(0, (A.forms.gap form).alone), ((A.forms.gap form).start, (A.forms.gap form).weight), (1, 2 ^ A.fine)] +
          2 ^ A.fine * A.row true t (2 + A.ops.length + kin) := by
      simp only [totGapTs, dot, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega
    rw [tot, show A.block * A.massRow kout' = A.block * kout' + (A.block * (2 * A.ops.length) + (A.block + A.block)) by
      rw [massRow, Nat.mul_add, Nat.mul_add]; omega, Nat.pow_add, Nat.pow_add, Nat.pow_add,
      show dot (A.row true t) (A.oneTs ⟨t, flat, norm, slot, form, i, kin, kout', lots⟩ l) = dot (A.row true t)
        [(0, 2 ^ A.fine)] from rfl]
    generalize 2 ^ A.block = b
    generalize 2 ^ (A.block * (2 * A.ops.length)) = c
    generalize 2 ^ (A.block * kout') = d
    grind
  · show dot (A.row true t) (bif Nat.beq kout' k then _ else _) = _
    by_cases e : kout' = k
    · rw [if_pos e, e, Nat.beq_refl, cond_true]; simp [dot]
    · rw [if_neg e, show Nat.beq kout' k = false from Bool.eq_false_iff.2 fun h => e (Nat.eq_of_beq_eq_true h)]; rfl

/-! ### The limit for the lanes -/

theorem dot_const (c : Nat) (l : List (Nat × Nat)) : dot (fun _ => c) l = c * dot (fun _ => 1) l := by
  induction l with
  | nil => rfl
  | cons p l ih => rw [dot_cons, dot_cons, ih, Nat.mul_add]; grind

theorem dot_zero (l : List (Nat × Nat)) : dot (fun _ => 0) l = 0 := by rw [dot_const, Nat.zero_mul]

theorem most_le (L : List (List (Nat × Nat))) : ∀ ts ∈ L, dot (fun _ => 1) ts ≤ A.most L := by
  induction L with
  | nil => simp
  | cons a L ih =>
    have e : A.most (a :: L) = bif Nat.ble (dot (fun _ => 1) a) (A.most L) then A.most L else dot (fun _ => 1) a := rfl
    intro ts h
    rw [e]
    cases c : Nat.ble (dot (fun _ => 1) a) (A.most L) with
    | true =>
      rcases List.mem_cons.1 h with rfl | h
      · exact Nat.le_of_ble_eq_true c
      · exact ih ts h
    | false =>
      have c : ¬ dot (fun _ => 1) a ≤ A.most L := fun x => by rw [Nat.ble_eq_true_of_le x] at c; exact absurd c (by decide)
      rcases List.mem_cons.1 h with rfl | h
      · exact Nat.le_refl _
      · exact Nat.le_trans (ih ts h) (by show A.most L ≤ dot (fun _ => 1) a; omega)

theorem getD_most {l : List (List (Nat × Nat))} {i : Nat} {m : Nat} (h : ∀ ts ∈ l, dot (fun _ => 1) ts ≤ m) :
    dot (fun _ => 1) (l.getD i []) ≤ m := by
  rw [List.getD_eq_getElem?_getD]
  cases e : l[i]? with
  | none => exact Nat.zero_le _
  | some ts => exact h ts (List.mem_of_getElem? e)

/-- The limit of a row, if each run has a limit for the sum of its factors. -/
theorem caps_le {s : Nat} {ts : Fan → Lot → List (Nat × Nat)} {g : Fan → Nat} {m : Fan → Nat}
    (e : ∀ f, g f = A.share f.lots * (A.cap * m f)) (h : ∀ f ∈ (A.route.stop s).fans, ∀ l ∈ f.lots, dot (fun _ => 1) (ts f l) ≤ m f) :
    A.caps s ts ≤ A.overFans g (A.route.stop s).fans := by
  rw [show A.overFans g (A.route.stop s).fans = ((A.route.stop s).fans.map g).sum from list_sum _ _]
  refine sum_map_le fun f hf => ?_
  rw [e, show A.share f.lots = (f.lots.map fun a => a.lo + a.hi).sum from list_sum _ _, sum_mul_right]
  refine sum_map_le fun l hl => Nat.mul_le_mul_left _ ?_
  rw [dot_const]; exact Nat.mul_le_mul_left _ (h f hf l hl)

/-- The rows of the next doors with these limits stay in their blocks when they are added up. -/
theorem pool_lt (wide : A.Wide) {own : Bool} {s : Nat} {g m : Fan → Nat} (e : ∀ f, g f = A.share f.lots * (A.cap * m f))
    (one : ∀ f, 1 ≤ m f)
    (small : A.overFans g (A.route.stop s).fans < 2 ^ A.width) (pages : ∀ f ∈ (A.route.stop s).fans, A.pageOk f.next = true)
    (turns : ∀ f ∈ (A.route.stop s).fans, ∀ l ∈ f.lots, l.turn + 1 ≤ 2 * A.route.mid) (i : Nat) :
    ((A.route.stop s).fans.map fun f => A.bundle own f.lots * A.row (!own) f.next i).sum < 2 ^ A.block := by
  have key := sums_lt (own := own) (ts := fun _ _ => [(i, 1)]) wide (Nat.lt_of_le_of_lt (caps_le e fun f _ _ _ => one f) small) pages turns
  refine Nat.lt_of_le_of_lt (Nat.le_of_eq (congrArg List.sum (List.map_congr_left fun f _ => ?_))) key
  rw [bundle_eq, sum_mul_right]
  exact congrArg List.sum (List.map_congr_left fun l _ => by simp [dot])

theorem doorOwn_eq (wide : A.Wide) {s : Nat} (small : A.overFans A.capOwn (A.route.stop s).fans < 2 ^ A.width)
    (pages : ∀ f ∈ (A.route.stop s).fans, A.pageOk f.next = true)
    (turns : ∀ f ∈ (A.route.stop s).fans, ∀ l ∈ f.lots, l.turn + 1 ≤ 2 * A.route.mid)
    (few : ∀ f ∈ (A.route.stop s).fans, ∀ ts ∈ A.runTerms (A.forms.run f.run), ∀ p ∈ ts, p.1 < 2 + 2 * A.ops.length) :
    A.doorOwn (A.route.stop s).fans = ((A.route.stop s).fans.map A.fanOwn).sum := by
  rw [doorOwn, pools_eq wide.1 (fun i _ => pool_lt wide (g := A.capOwn) (m := fun f => A.most (A.runTerms (A.forms.run f.run)) +
    (2 ^ A.fine + A.route.ruler.total)) (fun f => rfl) (fun f => by
      have := Nat.two_pow_pos A.fine; show 1 ≤ _ + (2 ^ A.fine + _); omega) small pages turns i) few,
    show A.overFans A.later (A.route.stop s).fans = ((A.route.stop s).fans.map A.later).sum from list_sum _ _, sum_mul_right, sum_add]
  rfl

theorem doorGap_eq (wide : A.Wide) {s : Nat} (small : A.overFans A.capGap (A.route.stop s).fans < 2 ^ A.width)
    (pages : ∀ f ∈ (A.route.stop s).fans, A.pageOk f.next = true)
    (turns : ∀ f ∈ (A.route.stop s).fans, ∀ l ∈ f.lots, l.turn + 1 ≤ 2 * A.route.mid)
    (few : ∀ f ∈ (A.route.stop s).fans, ∀ ts ∈ A.gapTerms (A.forms.gap f.form), ∀ p ∈ ts, p.1 < 2 + A.ops.length) :
    A.doorGap (A.route.stop s).fans = ((A.route.stop s).fans.map A.fanGap).sum := by
  rw [doorGap, pools_eq wide.1 (fun i _ => pool_lt wide (g := A.capGap) (m := fun f => A.most (A.gapTerms (A.forms.gap f.form)) +
    2 ^ A.fine) (fun f => rfl) (fun f => by have := Nat.two_pow_pos A.fine; show 1 ≤ _ + 2 ^ A.fine; omega) small pages turns i) few,
    show A.overFans A.other (A.route.stop s).fans = ((A.route.stop s).fans.map A.other).sum from list_sum _ _, sum_add]
  rfl

theorem class_le {t p : Nat} {g : Nat → Nat} (h : ∀ k, g k ≤ p) : dot (fun _ => 1) (A.byClass t g) ≤ (A.route.stop t).outs.length * p := by
  rw [dot_class]
  generalize (A.route.stop t).outs.length = n
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, Nat.succ_mul]
    exact Nat.add_le_add ih (by simpa using h n)

theorem and_bit (x k : Nat) : x &&& 2 ^ k = (x.testBit k).toNat * 2 ^ k := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [Nat.testBit_and, Nat.testBit_two_pow]
  by_cases e : k = i
  · subst e
    cases h : x.testBit k <;> simp
  · cases h : x.testBit k <;> simp [e]

/-- A price is at most all prices together. -/
theorem _root_.LerProof.Grid.Ruler.Facts.wins_le {Q : Ruler} (F : Q.Facts) (x y : Nat) : Q.wins x y ≤ Q.total := by
  have w := F.wide
  have H : 2 ^ (Q.wide - 1) * Q.ones = fill Q.wide (2 ^ (Q.wide - 1)) Q.size := by rw [F.ones, fill_times]
  have top : 2 ^ (Q.wide - 1) < 2 ^ Q.wide := Nat.pow_lt_pow_right (by decide) (by omega)
  let z := (y ||| 2 ^ (Q.wide - 1) * Q.ones) - x
  have bit (j : Nat) : lane Q.wide (z &&& 2 ^ (Q.wide - 1) * Q.ones) j =
      (if j < Q.size then ((lane Q.wide z j).testBit (Q.wide - 1)).toNat else 0) * 2 ^ (Q.wide - 1) := by
    rw [lane_and, H, lane_fill top]
    split
    · exact and_bit _ _
    · simp
  have flag (j : Nat) : lane Q.wide (Q.cmp x y) j = if j < Q.size then ((lane Q.wide z j).testBit (Q.wide - 1)).toNat else 0 := by
    show lane Q.wide ((z &&& 2 ^ (Q.wide - 1) * Q.ones) >>> (Q.wide - 1)) j = _
    rw [lane_shiftRight_part (Nat.sub_le _ _) fun j => by rw [bit]; exact Nat.mul_mod_left _ _, bit, Nat.shiftRight_eq_div_pow,
      Nat.mul_div_cancel _ (Nat.two_pow_pos _)]
  have packs : Packs Q.wide Q.size (Q.cmp x y) fun j => ((lane Q.wide z j).testBit (Q.wide - 1)).toNat := flag
  have all : Q.total = tot Q.size fun i => LerProof.lane Q.wide Q.cost i :=
    Packs.sum (by omega) (F.packs (x := Q.cost) (by simp) fun _ _ => rfl) F.sum
  rw [Ruler.wins, F.cost_sum packs fun _ _ => Bool.toNat_le _, all]
  exact tot_mono fun i _ => by split <;> omega

/-! ### The rows for the last arcs -/

/-- The row of a tail is at least the prices of the single rivals of the last arc. -/
def TailOk (A : Account) (t i : Nat) (e e' : Arc) : Prop := ∀ q,
  dot (fun k => lane A.width (A.row false t k) q) (A.byClass t fun k =>
    A.route.cost (A.route.ruler.early (A.route.midGap e e')) e' (A.route.outRow t k)) ≤
      2 ^ A.fine * lane A.width (A.row false t (A.tailRow t i)) q
def TailsOk (A : Account) (t : Nat) : Prop :=
  ∀ i < (A.route.stop t).tailCount, A.TailOk t i ((A.route.stop t).tails.get i).1 ((A.route.stop t).tails.get i).2

theorem same_arc {a b : Arc} (h : sameArc a b = true) : a = b := by
  obtain ⟨x, y, z⟩ := a
  obtain ⟨x', y', z'⟩ := b
  simp only [sameArc, Bool.and_eq_true, Nat.beq_eq] at h
  obtain ⟨⟨rfl, rfl⟩, rfl⟩ := h
  rfl

theorem TailOk.val {t i : Nat} {e e' : Arc} (h : A.TailOk t i e e') (z : Int) : dot (fun k => A.val false t k z) (A.byClass t fun k =>
    A.route.cost (A.route.ruler.early (A.route.midGap e e')) e' (A.route.outRow t k)) ≤ 2 ^ A.fine * A.val false t (A.tailRow t i) z := by
  by_cases c : z.natAbs ≤ A.route.mid
  · simp only [Account.val, if_pos c]; exact h _
  · simp only [Account.val, if_neg c, dot_zero]; exact Nat.zero_le _

/-- The row of a tail stands for the sum over the classes. -/
theorem tot_le {f : Fan} {l : Lot} (tails : A.TailsOk f.next) (is_ : A.tailIs f.next l.tail l.arcs = true) (j : Int) :
    dot (A.pair true j f l) (A.totOwnTs f l) ≤ dot (A.pair true j f l) (A.totTs f l) := by
  rw [totOwnTs, totTs, ← List.cons_append, ← List.cons_append, dot_append, dot_append]
  refine Nat.add_le_add_left ?_ _
  have key {e e' : Arc} (h : (let T := (A.route.stop f.next).tails.get l.tail
      Nat.blt l.tail (A.route.stop f.next).tailCount && sameArc e T.1 && sameArc e' T.2) = true) :
      dot (A.pair true j f l) (A.byClass f.next fun k =>
        A.route.cost (A.route.ruler.early (A.route.midGap e e')) e' (A.route.outRow f.next k)) ≤
          dot (A.pair true j f l) [(A.tailRow f.next l.tail, 2 ^ A.fine)] := by
    simp only [Bool.and_eq_true, Nat.blt_eq] at h
    obtain ⟨⟨lt, a⟩, b⟩ := h
    have t := tails _ lt
    rw [← same_arc a, ← same_arc b] at t
    show dot (fun i => l.lo * A.val (!true) f.next i _ + l.hi * A.val (!true) f.next i _) _ ≤ dot (fun i => l.lo * _ + l.hi * _) _
    rw [← dot_two, ← dot_two]
    refine Nat.add_le_add (Nat.mul_le_mul_left _ ?_) (Nat.mul_le_mul_left _ ?_)
    all_goals
      refine Nat.le_trans (t.val _) (Nat.le_of_eq ?_)
      simp [dot]
  generalize l.arcs = arcs at *
  match arcs with
  | [] => exact Nat.le_refl _
  | [_] => exact Nat.le_refl _
  | [e, e'] => exact key is_
  | [a, e, e'] =>
    show dot _ (_ :: _) ≤ dot _ (_ :: _)
    rw [dot_cons, dot_cons]
    exact Nat.add_le_add_left (key is_) _
  | _ :: _ :: _ :: _ :: _ => exact Nat.le_refl _

/-- **The check of a door.** -/
theorem door_facts (R : A.route.Facts) (Q : A.route.ruler.Facts) (wide : A.Wide) {s : Nat}
    (gaps : A.route.gapsOk s (A.route.stop s) = true) (tails : ∀ f ∈ (A.route.stop s).fans, A.TailsOk f.next)
    (sing : ∀ γ < (A.route.stop s).ins.length, A.RowOk true s (2 + A.ops.length + γ) (A.singTs s γ))
    (shape : A.Shape)
    (pages : ∀ f ∈ (A.route.stop s).fans, A.pageOk f.next = true) (h : A.doorOk s = true) : A.DoorFacts s := by
  simp only [doorOk, roomOk, ownRowsOk, gapRowsOk, Bool.and_eq_true, Bool.or_eq_true, Nat.blt_eq, Nat.beq_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨place, page⟩, forms⟩, co⟩, cg⟩, own⟩, gap⟩ := h
  have turns : ∀ f ∈ (A.route.stop s).fans, ∀ l ∈ f.lots, l.turn + 1 ≤ 2 * A.route.mid := fun f hf l hl =>
    (((R.stop s).fans f hf).lots l hl).2.2.1
  have gapLt : ∀ f ∈ (A.route.stop s).fans, f.form < A.forms.gapCount := fun f hf => by
    have := (forms f hf).1.1
    simp only [gapFormOk, Bool.and_eq_true, Nat.blt_eq] at this
    exact this.1.1.1.1.1.1.1
  have runLt : ∀ f ∈ (A.route.stop s).fans, f.run < A.forms.runCount := fun f hf => (forms f hf).1.2
  have kout : ∀ f ∈ (A.route.stop s).fans, f.kout < (A.route.stop s).outs.length := fun f hf => by
    simp only [Route.gapsOk, Bool.and_eq_true, List.all_eq_true] at gaps
    exact (Route.has_mem (gaps.1.1 f hf).2).1
  -- the sums
  have sumOwn : A.doorOwn (A.route.stop s).fans = stack A.block ((A.ownRows).map (A.sums true s)) := by
    rw [stack_sums, doorOwn_eq wide co pages turns fun f hf => (shape.run _ (runLt f hf)).2]
    exact congrArg List.sum (List.map_congr_left fun f hf => fanOwn_eq f (shape.run _ (runLt f hf)).1)
  have sumGap : A.doorGap (A.route.stop s).fans = stack A.block ((A.gapRows s).map (A.sums false s)) := by
    rw [stack_sums, doorGap_eq wide cg pages turns fun f hf => (shape.gap _ (gapLt f hf)).2]
    exact congrArg List.sum (List.map_congr_left fun f hf => fanGap_eq s f (shape.gap _ (gapLt f hf)).1 (kout f hf))
  have lenOwn : A.ownRows.length = 2 + A.ops.length := by simp [ownRows]; omega
  have lenGap : (A.gapRows s).length = 2 + 2 * A.ops.length + (A.route.stop s).outs.length := by simp [gapRows]; omega
  rw [sumOwn, ← lenOwn] at own
  rw [sumGap, ← lenGap] at gap
  -- the limits
  let T := A.route.ruler.total
  have smallOwn : ∀ ts ∈ A.ownRows, A.caps s ts < 2 ^ A.width := fun ts hts => by
    refine Nat.lt_of_le_of_lt (caps_le (g := A.capOwn) (m := fun f => A.most (A.runTerms (A.forms.run f.run)) + (2 ^ A.fine + T))
      (fun f => rfl) fun f hf l hl => ?_) co
    show _ ≤ A.most (A.runTerms (A.forms.run f.run)) + (2 ^ A.fine + T)
    have most := A.most_le (A.runTerms (A.forms.run f.run))
    generalize A.most (A.runTerms (A.forms.run f.run)) = m at *
    rw [runTerms] at most
    simp only [ownRows, List.mem_cons, List.mem_map, List.mem_range] at hts
    rcases hts with rfl | rfl | ⟨i, _, rfl⟩
    · exact Nat.le_trans (most [(0, 2 ^ A.fine)] (by simp)) (Nat.le_add_right _ _)
    · rw [totTs, ← List.cons_append, dot_append]
      refine Nat.add_le_add (most _ (by simp)) ?_
      match l.arcs with
      | [] => exact Nat.zero_le _
      | [_] => exact Nat.zero_le _
      | [_, _] => show 2 ^ A.fine * 1 + 0 ≤ _; omega
      | [a, e, e'] =>
        have : A.route.cost (A.route.ruler.early (A.route.midGap a e)) e (A.route.ruler.late (A.route.midGap e e')) ≤ T := Q.wins_le _ _
        show A.route.cost _ _ _ * 1 + (2 ^ A.fine * 1 + 0) ≤ _; omega
      | _ :: _ :: _ :: _ :: _ => exact Nat.zero_le _
    · exact Nat.le_trans (getD_most fun ts h => most ts (by simp [h])) (Nat.le_add_right _ _)
  have smallGap : ∀ ts ∈ A.gapRows s, A.caps s ts < 2 ^ A.width := fun ts hts => by
    refine Nat.lt_of_le_of_lt (caps_le (g := A.capGap) (m := fun f => A.most (A.gapTerms (A.forms.gap f.form)) + 2 ^ A.fine)
        (fun f => rfl) fun f hf l hl => ?_) cg
    show _ ≤ A.most (A.gapTerms (A.forms.gap f.form)) + 2 ^ A.fine
    have most := A.most_le (A.gapTerms (A.forms.gap f.form))
    generalize A.most (A.gapTerms (A.forms.gap f.form)) = m at *
    rw [gapTerms] at most
    simp only [gapRows, List.mem_cons, List.mem_append, List.mem_map, List.mem_range] at hts
    rcases hts with rfl | rfl | ⟨i, _, rfl⟩ | ⟨k, _, rfl⟩
    · exact Nat.le_trans (most [(0, 2 ^ A.fine)] (by simp)) (Nat.le_add_right _ _)
    · have := most [(0, (A.forms.gap f.form).alone), ((A.forms.gap f.form).start, (A.forms.gap f.form).weight), (1, 2 ^ A.fine)] (by simp)
      simp only [totGapTs, dot, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil] at *
      omega
    · exact Nat.le_trans (getD_most fun ts h => most ts (by simp [h])) (Nat.le_add_right _ _)
    · refine Nat.le_trans ?_ (Nat.le_add_left _ _)
      rw [massTs]; cases Nat.beq f.kout k
      · exact Nat.zero_le _
      · simp [dot]
  -- the rows
  have rowsOwn {i : Nat} (hi : i < (A.ownRows).length) := rows_ok wide smallOwn pages page turns own hi
  have rowsGap {i : Nat} (hi : i < (A.gapRows s).length) := rows_ok wide smallGap pages page turns gap hi
  have at_ {own : Bool} {L : List (Fan → Lot → List (Nat × Nat))} (ok : ∀ {i : Nat} (hi : i < L.length), A.RowOk own s i L[i])
      {i : Nat} {ts : Fan → Lot → List (Nat × Nat)} (e : L[i]? = some ts) : A.RowOk own s i ts := by
    obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.1 e
    exact ok hi
  refine ⟨by omega, page, fun f hf => (forms f hf).1.1, fun f hf l hl => ((forms f hf).2 l hl).1, fun own => ?_, fun j hj => ?_,
    fun i hi => ?_, sing, at_ rowsGap rfl, fun i hi => ?_, fun k hk => ?_⟩
  · cases own
    · exact at_ rowsGap rfl
    · exact at_ rowsOwn rfl
  · exact Nat.le_trans (sum_map_le fun f hf => sum_map_le fun l hl => tot_le (tails f hf) ((forms f hf).2 l hl).2 j)
      (at_ (i := 1) (ts := A.totTs) rowsOwn rfl j hj)
  · refine at_ rowsOwn ?_
    rw [Nat.add_comm, ownRows]
    simp only [List.getElem?_cons_succ]; simp [hi]
  · refine at_ rowsGap ?_
    rw [Nat.add_comm, gapRows]
    simp only [List.getElem?_cons_succ]
    rw [List.getElem?_append_left (by simpa using hi)]; simp [hi]
  · refine at_ rowsGap ?_
    rw [massRow, show 2 + 2 * A.ops.length + k = (2 * A.ops.length + k) + 2 by omega, gapRows]
    simp only [List.getElem?_cons_succ]
    rw [List.getElem?_append_right (by simp)]; simp [hk]

end

end Account
end Grid
end LerProof
