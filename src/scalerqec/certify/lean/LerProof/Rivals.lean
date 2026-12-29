import LerProof.Bulk
import LerProof.Prices
import LerProof.Quick
/-!
# The rows for the prices of single rivals

The first arc of a run has single rivals that depend on the class of the gap in front of it, and those of the last arc depend on the
class of the gap behind it.  `soloOk` checks the rows of some classes in front of a door with one number that has a frame for each class.
The rows for the last arcs (`tailsOk`) are used by all doors that lead to the same one.  Both checks can be cut into slices (`Slices`),
because a theorem of the kernel keeps all its numbers until it ends.
-/
namespace LerProof
open DecoderProof
namespace Grid
open Tables (cut)
namespace Account

section
variable (A : Account)

abbrev frame : Nat := A.route.ruler.frame A.block

/-- `inRow`, `outRow` and the rows between two arcs, for the kernel. -/
noncomputable def quickIn (s : Nat) (l : List (Nat × Nat)) : Nat :=
  A.route.ruler.quickLeast (fun p => A.route.ruler.quickEarly ⟨p.1, p.2, (A.route.stop s).place, (A.route.stop s).ahead⟩) l
noncomputable def quickOut (t k : Nat) : Nat :=
  A.route.ruler.quickLeast (fun p => A.route.ruler.quickLate ⟨(A.route.stop t).place, (A.route.stop t).back, p.1, p.2⟩)
    ((A.route.stop t).outs.getD k [])

/-- The prices for the classes of gaps that start at `t`, each times the row of its class. -/
noncomputable def overOuts (t n a : Nat) : Nat :=
  Nat.rec 0 (fun k r => Nat.add r (Nat.mul (A.route.ruler.race A.block n a (A.quickOut t k)) (A.row false t (A.massRow k))))
    (A.route.stop t).outs.length

/-- The prices of the single rivals of the first arc of a longer run. -/
noncomputable def headRace (n x : Nat) (e e' : Arc) : Nat :=
  A.route.ruler.race A.block n (A.route.ruler.ahead A.block n (spread A.frame n (A.route.ruler.limit e)) x)
    (A.route.ruler.quickLate (A.route.midGap e e'))

/-- The single rivals of the first arc, in one frame for each class of gaps in front; `x` are the rows of these classes. -/
noncomputable def soloSum (t n x : Nat) : List Arc → Nat
  | [e] => A.overOuts t n (A.route.ruler.ahead A.block n (spread A.frame n (A.route.ruler.limit e)) x)
  | e :: e' :: _ => A.headRace n x e e' * A.row false t 0
  | [] => 0

noncomputable def soloFan (n x : Nat) : Fan → Nat
  | ⟨t, _, _, _, _, _, _, _, lots⟩ => List.rec 0 (fun a _ r => Lot.rec (fun arcs own turn lo hi tail =>
      Nat.add r (Nat.mul (A.copies true ⟨arcs, own, turn, lo, hi, tail⟩) (A.soloSum t n x arcs))) a) lots

/-- The rows of the classes `lo ... lo + n - 1` in front of a door. -/
noncomputable def inRows (s lo n : Nat) : Nat := heapAll A.frame (A.quickIn s) (((A.route.stop s).ins.drop lo).take n)

noncomputable def capSolo : Fan → Nat
  | ⟨t, _, _, _, _, _, _, _, lots⟩ => A.share lots * (A.cap * (((A.route.stop t).outs.length + 1) * A.route.ruler.total))

noncomputable def under (x y : Nat) : Bool := lanesLe A.width A.span (2 ^ (A.width - 1) * Grid.ones A.width A.span) x y

/-- The check of the rows for the first arcs of the runs from a door, for the classes `lo ... lo + n - 1` of the gap in front. -/
noncomputable def soloOk (s lo n : Nat) : Bool :=
  let S := A.route.stop s
  let all := A.overFans (A.soloFan n (A.inRows s lo n)) S.fans
  Nat.ble (lo + n) S.ins.length && Nat.blt (n * A.route.ruler.total) (2 ^ A.route.ruler.wide - 1) &&
    Nat.blt (A.overFans A.capSolo S.fans) (2 ^ A.width) &&
      (List.range n).all fun i => A.under (cut A.frame all i >>> (A.width * A.route.mid))
        (A.row true s (2 + A.ops.length + (lo + i)) * 2 ^ (A.route.base + A.fine))

/-- Two arcs of a run that follow each other. -/
noncomputable def linkOk (e e' : Arc) : Bool :=
  Nat.blt e.edge A.route.sheet.m && A.route.sheet.known e && Nat.blt e'.edge A.route.sheet.m && A.route.sheet.known e' &&
    Nat.beq e'.tail e.head

/-- The check of the rows for the last arcs of the runs to a door, for the numbers `lo ... lo + n - 1` of these arcs. -/
noncomputable def tailsOk (t lo n : Nat) : Bool :=
  let S := A.route.stop t
  let Q := A.route.ruler
  let x := heapAll A.frame (fun i => Prod.rec (fun e e' => Q.quickEarly (A.route.midGap e e')) (S.tails.get (lo + i))) (List.range n)
  let y := heapAll A.frame (fun i => Prod.rec (fun _ e' => Q.limit e') (S.tails.get (lo + i))) (List.range n)
  let all := A.overOuts t n (Q.ahead A.block n y x)
  Nat.blt (n * Q.total) (2 ^ Q.wide - 1) && Nat.blt (A.cap * (S.outs.length * Q.total)) (2 ^ A.width) &&
    (List.range n).all fun i => Prod.rec (fun e e' => A.linkOk e e') (S.tails.get (lo + i)) &&
      A.under (cut A.frame all i) (A.row false t (A.tailRow t (lo + i)) * 2 ^ A.fine)
end

/-- The numbers from `lo` on that are less than `hi` are in slices for which a check holds. -/
def Slices (p : Nat → Nat → Bool) (lo hi : Nat) : Prop := ∀ i, lo ≤ i → i < hi → ∃ a n, a ≤ i ∧ i < a + n ∧ p a n = true

theorem Slices.one {p : Nat → Nat → Bool} {a n : Nat} (h : p a n = true) : Slices p a (a + n) := fun _ l r => ⟨a, n, l, r, h⟩

theorem Slices.join {p : Nat → Nat → Bool} {lo mid hi : Nat} (h : Slices p lo mid) (h' : Slices p mid hi) : Slices p lo hi := fun i a b =>
  (Nat.lt_or_ge i mid).elim (h i a) fun c => h' i c b

variable {A : Account}

theorem quickIn_eq (s : Nat) : A.quickIn s = A.route.ruler.least (A.route.rowIn (A.route.stop s)) := by
  funext l; rw [quickIn, Ruler.quick_least]; exact congrArg (A.route.ruler.least · l) (funext fun p => Ruler.quick_early _ _)

theorem quickOut_eq (t k : Nat) : A.quickOut t k = A.route.outRow t k := by
  rw [quickOut, Ruler.quick_least]
  exact congrArg (A.route.ruler.least · _) (funext fun p => Ruler.quick_late _ _)

theorem under_lane (wide : A.Wide) {x y : Nat} (h : A.under x y = true) {q : Nat} (hq : q < A.span) :
    lane A.width x q ≤ lane A.width y q := by
  rw [under, ones_eq wide.1, fill_times] at h
  exact lanesLe_sound wide.1 h q hq

/-- The lanes of a row with a power of two as factor. -/
theorem row_times (wide : A.Wide) {own : Bool} {s i e : Nat} (page : A.pageOk s = true) (small : e ≤ A.route.base + A.fine) (q : Nat) :
    lane A.width (A.row own s i * 2 ^ e) q = 2 ^ e * lane A.width (A.row own s i) q := by
  have cap := page_le (own := own) wide page i
  have b : 2 ^ e * A.cap < 2 ^ A.width := by
    have := wide.2
    have c : A.cap < 2 ^ A.bits := by have := Nat.two_pow_pos A.bits; rw [Account.cap]; omega
    refine Nat.lt_of_lt_of_le ((Nat.mul_lt_mul_left (Nat.two_pow_pos e)).2 c) ?_
    rw [← Nat.pow_add]; exact Nat.pow_le_pow_right (by decide) (by omega)
  rw [Nat.mul_comm, lane_mul fun q => Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ (cap q)) b]

section
variable (R : A.route.Facts) (f : A.route.sheet.Facts) (Q : A.route.ruler.Facts) (gaps : ∀ s, A.route.gapsOk s (A.route.stop s) = true)
include R f Q gaps

theorem overOuts_eq {t n : Nat} {x : Nat → Nat} {e : Nat → Arc} (hx : ∀ γ < n, ∃ r, A.route.ruler.Row (x γ) r)
    (he : ∀ γ < n, e γ ∈ A.route.sheet.grid.arcs) (small : n * A.route.ruler.total < 2 ^ A.route.ruler.wide - 1) :
    A.overOuts t n (A.route.ruler.ahead A.block n (stack A.frame ((List.range n).map fun γ => A.route.ruler.limit (e γ)))
      (stack A.frame ((List.range n).map x))) =
        stack A.frame ((List.range n).map fun γ =>
          dot (A.row false t) (A.byClass t fun k => A.route.cost (x γ) (e γ) (A.route.outRow t k))) := by
  rw [List.map_congr_left fun γ _ => dot_class (A := A) (A.row false t) fun k => A.route.cost (x γ) (e γ) (A.route.outRow t k),
    stack_sum _ fun k γ => A.route.cost (x γ) (e γ) (A.route.outRow t k) * A.row false t (A.massRow k)]
  refine (rec_sum _ _).trans (congrArg List.sum (List.map_congr_left fun k hk => ?_))
  rw [quickOut_eq, Q.race_eq f hx he (R.out_row f Q gaps (List.mem_range.1 hk)) small,
    List.map_congr_left fun γ _ => Nat.mul_comm _ _, stack_mul]
  exact Nat.mul_comm _ _

omit R f Q gaps in
theorem inRows_eq {s lo n : Nat} (h : lo + n ≤ (A.route.stop s).ins.length) :
    A.inRows s lo n = stack A.frame ((List.range n).map fun i => A.route.inRow s (lo + i)) := by
  rw [inRows, heapAll_eq, quickIn_eq,
    ← range_getD _ (((A.route.stop s).ins.drop lo).take n) (n := n) (by rw [List.length_take, List.length_drop]; omega)]
  refine congrArg _ (List.map_congr_left fun i hi => congrArg _ ?_)
  have hi := List.mem_range.1 hi
  rw [List.getD_eq_getElem?_getD, List.getElem?_take_of_lt hi, List.getElem?_drop, List.getD_eq_getElem?_getD]

theorem soloSum_eq {s lo n : Nat} {f' : Fan} (hf : f' ∈ (A.route.stop s).fans) {l : Lot} (hl : l ∈ f'.lots)
    (len : lo + n ≤ (A.route.stop s).ins.length) (small : n * A.route.ruler.total < 2 ^ A.route.ruler.wide - 1) :
    A.soloSum f'.next n (A.inRows s lo n) l.arcs =
      stack A.frame ((List.range n).map fun i => dot (A.row false f'.next) (A.singTs s (lo + i) f' l)) := by
  have hw : 0 < A.route.ruler.wide := by have := Q.wide; omega
  have rows : ∀ i < n, ∃ r, A.route.ruler.Row (A.route.inRow s (lo + i)) r := fun i h => R.in_row f Q gaps (by omega)
  have arcs := Ok.path_arcs (Route.path_ok f (((R.stop s).fans f' hf).lots l hl).1).2.1
  have mid {e e' : Arc} {l' : List Arc} (h : l.arcs = e :: e' :: l') :=
    R.mid_fine f (r := A.route.leg A.route.calm s f' l) (List.mem_flatMap.2 ⟨f', hf, List.mem_map.2 ⟨l, hl, rfl⟩⟩) (pre := []) h
  rw [inRows_eq len]
  unfold singTs
  generalize l.arcs = L at *
  match L with
  | [] => simp [soloSum, dot, Route.firstN, stack_zero]
  | [e] =>
    have mem := arcs e (by simp)
    have lt := Ruler.row_lt (room := A.block) hw (Q.limit_ok f mem)
    show A.overOuts _ _ _ = _
    rw [spread_eq (Ruler.frame_pos hw) lt, ← stack_const (Ruler.frame_pos hw) lt, overOuts_eq R f Q gaps rows (fun _ _ => mem) small]
    rfl
  | e :: e' :: l' =>
    obtain ⟨_, fine, mem, _⟩ := mid rfl
    show A.headRace _ _ e e' * _ = _
    rw [headRace, Ruler.quick_late, Q.race_one f rows mem (Q.late_row f fine) small, Nat.mul_comm, ← stack_mul]
    refine congrArg _ (List.map_congr_left fun i _ => ?_)
    show _ = dot _ [(0, _)]
    simp only [dot, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
    exact Nat.mul_comm _ _

/-- **The rows for the first arcs.** -/
theorem solo_ok (wide : A.Wide) {s : Nat} (page : A.pageOk s = true) (pages : ∀ f ∈ (A.route.stop s).fans, A.pageOk f.next = true)
    (h : Slices (A.soloOk s) 0 (A.route.stop s).ins.length) :
    ∀ γ < (A.route.stop s).ins.length, A.RowOk true s (2 + A.ops.length + γ) (A.singTs s γ) := by
  intro γ₀ h₀
  obtain ⟨lo, n, le, lt₀, h⟩ := h γ₀ (Nat.zero_le _) h₀
  obtain ⟨i₀, rfl⟩ := Nat.exists_eq_add_of_le le
  have hi₀ : i₀ < n := by omega
  simp only [soloOk, Bool.and_eq_true, Nat.ble_eq, Nat.blt_eq, List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨⟨len, small⟩, caps⟩, rows⟩ := h
  have hw : 0 < A.route.ruler.wide := by have := Q.wide; omega
  have turns : ∀ f ∈ (A.route.stop s).fans, ∀ l ∈ f.lots, l.turn + 1 ≤ 2 * A.route.mid := fun f hf l hl =>
    (((R.stop s).fans f hf).lots l hl).2.2.1
  have all : A.overFans (A.soloFan n (A.inRows s lo n)) (A.route.stop s).fans =
      stack A.frame ((List.range n).map fun i => A.sums true s (A.singTs s (lo + i))) := by
    have := stack_sums (A := A) A.frame true s ((List.range n).map fun i => A.singTs s (lo + i))
    rw [List.map_map] at this
    refine Eq.trans ?_ this.symm
    rw [show A.overFans _ (A.route.stop s).fans = ((A.route.stop s).fans.map _).sum from list_sum _ _]
    refine congrArg List.sum (List.map_congr_left fun g hg => ?_)
    have open_ : A.soloFan n (A.inRows s lo n) g = (g.lots.map fun l => A.copies true l *
        A.soloSum g.next n (A.inRows s lo n) l.arcs).sum := by
      obtain ⟨t, flat, norm, slot, form, i, kin, kout, lots⟩ := g
      rw [← list_sum]; rfl
    rw [open_]
    refine congrArg List.sum (List.map_congr_left fun l hl => ?_)
    rw [soloSum_eq R f Q gaps hg hl len small, List.map_map]; rfl
  have price (x y : Nat) (e : Arc) : A.route.cost x e y ≤ A.route.ruler.total := Q.wins_le _ _
  have capsLe (γ : Nat) : A.caps s (A.singTs s γ) < 2 ^ A.width := by
    refine Nat.lt_of_le_of_lt (caps_le (g := A.capSolo) (m := fun f => ((A.route.stop f.next).outs.length + 1) * A.route.ruler.total)
      (fun f => rfl) fun g hg l hl => ?_) caps
    show _ ≤ ((A.route.stop g.next).outs.length + 1) * A.route.ruler.total
    rw [singTs, Nat.succ_mul]; split
    · refine Nat.le_trans (class_le (p := A.route.ruler.total) fun k => ?_) (Nat.le_add_right _ _)
      rw [Route.aloneN.eq_def]; split; exact price _ _ _; exact Nat.zero_le _
    · rw [dot_cons]
      refine Nat.le_trans ?_ (Nat.le_add_left _ _)
      show A.route.firstN s γ l.arcs * 1 + 0 ≤ A.route.ruler.total
      rw [Nat.mul_one, Nat.add_zero, Route.firstN.eq_def]; split; exact price _ _ _; exact Nat.zero_le _
  have lt (γ : Nat) : A.sums true s (A.singTs s γ) < 2 ^ A.frame :=
    Nat.lt_of_lt_of_le (sums_lt wide (capsLe γ) pages turns) (Nat.pow_le_pow_right (by decide) (Ruler.room_le hw))
  refine row_ok wide (capsLe _) (fun q hq => ?_) pages page turns
  have := under_lane wide (rows i₀ hi₀) hq
  rw [all, show cut A.frame (stack A.frame ((List.range n).map fun i => A.sums true s (A.singTs s (lo + i)))) i₀ =
    lane A.frame _ i₀ from rfl, lane_stack_range (fun i _ => lt (lo + i)), if_pos hi₀] at this
  exact this

omit R Q gaps in
theorem link_fine {e e' : Arc} (h : A.linkOk e e' = true) :
    A.route.ruler.Fine (A.route.midGap e e') ∧ e' ∈ A.route.sheet.grid.arcs := by
  simp only [linkOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at h
  obtain ⟨⟨⟨⟨lt, k⟩, lt'⟩, k'⟩, link⟩ := h
  have ae := (f.known lt k).1
  have ae' := (f.known lt' k').1
  have a := Ruler.arc_ends f ae
  have b := Ruler.arc_ends f ae'
  refine ⟨⟨?_, ?_, ?_, ?_, ?_⟩, ae'⟩
  · show e.head ≤ _; omega
  · show (bif A.route.goesUp e then e.head else e.tail) ≤ _; cases A.route.goesUp e <;> simp only [cond_true, cond_false] <;> omega
  · show e'.tail ≤ _; omega
  · show (bif A.route.goesUp e' then e'.tail else e'.head) ≤ _; cases A.route.goesUp e' <;> simp only [cond_true, cond_false] <;> omega
  · show A.route.sheet.grid.need e.head e'.tail ≤ 1
    rw [link, need_self]; exact Nat.zero_le _

/-- **The rows for the last arcs.** -/
theorem tails_ok (wide : A.Wide) {t : Nat} (page : A.pageOk t = true)
    (h : Slices (A.tailsOk t) 0 (A.route.stop t).tailCount) : A.TailsOk t := by
  intro j₀ h₀
  obtain ⟨lo, n, le, lt₀, h⟩ := h j₀ (Nat.zero_le _) h₀
  obtain ⟨i₀, rfl⟩ := Nat.exists_eq_add_of_le le
  have hi₀ : i₀ < n := by omega
  simp only [tailsOk, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨small, caps⟩, rows⟩ := h
  have hw : 0 < A.route.ruler.wide := by have := Q.wide; omega
  let T (i : Nat) := (A.route.stop t).tails.get (lo + i)
  have fine : ∀ i < n, A.route.ruler.Fine (A.route.midGap (T i).1 (T i).2) ∧ (T i).2 ∈ A.route.sheet.grid.arcs :=
    fun i hi => link_fine f (rows i hi).1
  let V (i : Nat) := dot (A.row false t) (A.byClass t fun k =>
    A.route.cost (A.route.ruler.early (A.route.midGap (T i).1 (T i).2)) (T i).2 (A.route.outRow t k))
  have all := overOuts_eq R f Q gaps (t := t) (x := fun i => A.route.ruler.early (A.route.midGap (T i).1 (T i).2)) (e := fun i => (T i).2)
    (fun i hi => Q.early_row f (fine i hi).1) (fun i hi => (fine i hi).2) small
  have lanes (i : Nat) := (Fits.dot (page_le (own := false) wide page) (A.byClass t fun k =>
    A.route.cost (A.route.ruler.early (A.route.midGap (T i).1 (T i).2)) (T i).2 (A.route.outRow t k))).lanes (by
      rw [dot_const]
      exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ (class_le fun k => Q.wins_le _ _)) caps)
  have over {q : Nat} (hq : A.span ≤ q) (ts : List (Nat × Nat)) : dot (fun k => lane A.width (A.row false t k) q) ts = 0 := by
    simp only [row_over false t _ hq, dot_zero]
  have lt (i : Nat) : V i < 2 ^ A.frame := by
    have : V i < 2 ^ (A.width * A.span) := Vec.lt_of_lanes wide.1 fun q hq => by rw [lanes i q, over hq]
    refine Nat.lt_of_lt_of_le this (Nat.pow_le_pow_right (by decide) (Nat.le_trans ?_ (Ruler.room_le hw)))
    exact Nat.mul_le_mul_left _ (by omega)
  intro q
  by_cases hq : q < A.span
  · have key := under_lane wide (rows i₀ hi₀).2 hq
    rw [heapAll_eq, heapAll_eq] at key
    simp only [Ruler.quick_early] at key
    rw [show A.overOuts t _ _ = _ from all, show cut A.frame (stack A.frame ((List.range n).map V)) i₀ =
      lane A.frame _ i₀ from rfl, lane_stack_range (fun i _ => lt i), if_pos hi₀, lanes i₀ q,
      row_times wide page (Nat.le_add_left _ _)] at key
    exact key
  · rw [over (Nat.le_of_not_lt hq)]; exact Nat.zero_le _
end

end Account
end Grid
end LerProof
