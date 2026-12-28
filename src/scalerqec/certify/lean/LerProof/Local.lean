import LerProof.Chain
/-!
# Failures of minimum-weight decoding contain a chain

A chain runs from the near side to the far side.  It alternates between *runs*, whose edges are faults, and *gaps*,
whose edges belong to the correction.  A gap costs at least the distance between its ends; a run saves at most the
weight of the cheapest correction with the same two ends.  The correction is lightest, up to the tolerance `κ`, so the
gaps in every segment of the chain cost no more than the runs between them save plus `κ` and the price of joining the two
ends of the segment to the boundary.  Hence the chain survives a search that keeps track of the slack, caps it at every
stop (`cap`) and gives up where it is too low to be recovered (`dip`).

The search is local.  Every node sees a few nodes around it, and only these can be the other end of a gap or of a run.  A
gap or a run that leads further is cut at a node from which the way leaves the neighbourhood, and goes on from there.
-/
namespace LerProof
open DecoderProof
open Net (edges places)

/-- The rules of the search, in units of `δ`. -/
structure Rules where
  /-- `sees h a`: node `a` lies in the neighbourhood of `h`. -/
  sees : Nat → Nat → Bool
  /-- A gap or a run that began at `h` may be cut at `a`. -/
  cut : Nat → Nat → Bool
  /-- The least a gap from `h` to `a` costs, and the most a run from `a` to `c` saves. -/
  gap : Nat → Nat → Nat
  gain : Nat → Nat → Nat
  /-- Joining `a` to the boundary costs at most `cap a`; with the tolerance added, it costs less than one unit more than
  `dip a`. -/
  dip : Nat → Nat
  cap : Nat → Nat
  /-- With this slack the search stops after a run that ended at `h`.  The chain cannot close with less slack. -/
  last : Nat → Int

/-- The rules fit the graph. -/
structure Rules.Fit (R : Rules) (N : Net) (δ κ : Nat) : Prop where
  gap_le : ∀ h T a, h ≤ N.near → N.Walk h T a → δ * R.gap h a ≤ N.len (edges T)
  /-- A way that leaves the neighbourhood of `h` has first come to a node where it may be cut. -/
  leave : ∀ h, h ≤ N.near → ∀ d, N.Uses d → d.a = h ∨ R.sees h d.a = true → R.sees h d.b = false →
    d.b = h ∨ d.a ≠ h ∧ R.cut h d.a = true
  gain_ge : ∀ a c, a ≤ N.near → R.sees a c = true → ∃ l, (∀ i ∈ l, i < N.m) ∧
    (∀ b < N.n, N.bd l b = ((a == b) ^^ (c == b))) ∧ N.len l ≤ δ * R.gain a c
  edge : ∀ a, a ≤ N.near → ∃ l, (∀ i ∈ l, i < N.m) ∧ (∀ b < N.n, N.bd l b = (a == b)) ∧
    N.len l ≤ δ * R.cap a ∧ N.len l + κ < δ * (R.dip a + 1)
  last_le : ∀ h T, h ≤ N.near → N.Walk h T N.far → (δ : Int) * (R.last h + R.dip N.far) ≤ N.len (edges T)

/-- Where the search stands: after a run that ended at `h`, or in a gap that was cut at `h`; or before a run from `a`. -/
inductive Stage
  | free (h : Nat) (b : Int)
  | go (a : Nat) (b : Int)

/-- One more fault for a run that began at `a` and stays in its neighbourhood. -/
def longer (N : Net) (sees : Nat → Bool) (a : Nat) (r : List Nat × Nat) : List (List Nat × Nat) :=
  ((N.darts r.2).filter fun d => d.2 != a && sees d.2).map fun d => (r.1 ++ [d.1], d.2)

/-- The runs from `a` with at most `k` faults that stay in its neighbourhood, each with the node it leads to. -/
def runs (N : Net) (sees : Nat → Bool) (a : Nat) : Nat → List (List Nat × Nat)
  | 0 => []
  | k + 1 => longer N sees a ([], a) ++ (runs N sees a k).flatMap (longer N sees a)

namespace Rules
variable (R : Rules) (N : Net)

/-- The nodes where a gap from `h` can end.  At the start a run may begin at the near side itself. -/
def ends (h : Nat) : List Nat :=
  (if h = N.near then [N.near] else []) ++ (List.range N.n).filter fun a => a != h && R.sees h a

/-- Go on from `a` with slack `b`: after a gap with a run, after a run with a gap (`turn`), or as before (`stay`). -/
def onward (F : List Nat) (a : Nat) (b : Int) (cut : Bool) (turn stay : Nat → Int → Stage) : List (List Nat × Stage) :=
  (F, turn a (min b (R.cap a))) :: if cut then [(F, stay a (min b (R.cap a)))] else []

/-- The moves of the search, with the faults that they name. -/
def moves : Stage → List (List Nat × Stage)
  | .free h b => ((R.ends N h).filter fun a => decide (-R.dip a ≤ b - R.gap h a)).flatMap fun a =>
      R.onward [] a (b - R.gap h a) (R.cut h a) .go .free
  | .go a b => ((runs N (R.sees a) a N.m).filter fun r => decide (-R.dip r.2 ≤ b + R.gain a r.2)).flatMap fun r =>
      R.onward r.1 r.2 (b + R.gain a r.2) (R.cut a r.2) .free .go

def stop : Stage → Bool
  | .free h b => decide (R.last h ≤ b)
  | .go _ _ => false

/-- The fault sets that the search finds within `n` moves. -/
def found : Nat → Stage → List (List Nat)
  | 0, s => if R.stop s then [[]] else []
  | n + 1, s => if R.stop s then [[]] else (R.moves N s).flatMap fun m => (found n m.2).map (m.1 ++ ·)

end Rules

/-! ## Runs inside a neighbourhood -/

theorem mem_longer {N : Net} {sees : Nat → Bool} {a : Nat} {r r' : List Nat × Nat} : r' ∈ longer N sees a r ↔
    ∃ i, N.Uses ⟨i, r.2, r'.2⟩ ∧ r'.2 ≠ a ∧ sees r'.2 = true ∧ r'.1 = r.1 ++ [i] := by
  obtain ⟨P, c⟩ := r'
  simp only [longer, List.mem_map, List.mem_filter, Net.mem_darts, Bool.and_eq_true, bne_iff_ne, Prod.mk.injEq,
    Prod.exists]
  constructor
  · rintro ⟨i, b, ⟨hu, hb, hs⟩, rfl, rfl⟩; exact ⟨i, hu, hb, hs, rfl⟩
  · rintro ⟨i, hu, hb, hs, rfl⟩; exact ⟨i, c, ⟨hu, hb, hs⟩, rfl, rfl⟩

theorem runs_mono {N : Net} {sees : Nat → Bool} {a j k : Nat} (h : j ≤ k) {r : List Nat × Nat}
    (hr : r ∈ runs N sees a j) : r ∈ runs N sees a k := by
  induction j generalizing k r with
  | zero => simp [runs] at hr
  | succ j ih =>
    obtain ⟨k, rfl⟩ : ∃ i, k = i + 1 := ⟨k - 1, by omega⟩
    simp only [runs, List.mem_append, List.mem_flatMap] at hr ⊢
    exact hr.imp_right fun ⟨r', h', hr'⟩ => ⟨r', ih (by omega) h', hr'⟩

/-! ## The account of a trail -/

namespace Rules

/-- An account of the rest `T` of a trail.  A segment of it, up to the gap that ends at `t`, decides how much slack is
needed.  The gaps of the segment cost `G` units of `δ`, covered by its correction edges `L` and by `p`, the weight of the
open gap so far.  Its runs save `g` units, enough for edges `l` with the same ends as `L`, except for `t` and for the
node `a`: within a run this is where the run began, and within a gap it is the place that the trail has reached.  A slack
that is enough for the segment satisfies `Q`. -/
def Account (R : Rules) (N : Net) (δ : Nat) (e : Choice) (p a : Nat) (T : List Dart) (Q : Int → Prop) : Prop :=
  ∃ G g t l, ∃ L : List Nat, L.Sublist ((edges T).filter fun i => !e i) ∧ t ≤ N.near ∧ δ * G ≤ p + N.len L ∧
    N.len l ≤ δ * g ∧ (∀ i ∈ l, i < N.m) ∧ (∀ c < N.n, N.bd l c = ((a == c) ^^ N.bd L c ^^ (t == c))) ∧
    ∀ b : Int, G ≤ b + g + R.dip t → Q b

/-- **Exchange on a segment.**  The gaps of a segment that begins at `c` and ends at `t` cost no more than the runs
between them save and the price of joining `c` and `t` to the boundary. -/
theorem Fit.segment {R : Rules} {N : Net} {δ κ : Nat} (fit : R.Fit N δ κ) {x : Choice} (hx : N.Light κ x)
    {G g t c v : Nat} {l L k : List Nat}
    (hn : L.Nodup) (hL : ∀ i ∈ L, i < N.m ∧ x i = true) (ht : t ≤ N.near) (cost : δ * G ≤ N.len L)
    (save : N.len l ≤ δ * g) (hl : ∀ i ∈ l, i < N.m)
    (ends : ∀ i < N.n, N.bd l i = ((c == i) ^^ N.bd L i ^^ (t == i)))
    (hk : ∀ i ∈ k, i < N.m) (join : ∀ i < N.n, N.bd k i = (c == i)) (price : N.len k ≤ δ * v) :
    G ≤ v + g + R.dip t := by
  obtain ⟨lt, hlt, elt, -, plt⟩ := fit.edge t ht
  have light := Net.exchange hx hn hL (k := l ++ (k ++ lt))
    (List.forall_mem_append.2 ⟨hl, List.forall_mem_append.2 ⟨hk, hlt⟩⟩) fun i hi => by
      rw [Net.bd_append, Net.bd_append, ends i hi, join i hi, elt i hi]
      cases c == i <;> cases t == i <;> simp
  rw [Net.len_append, Net.len_append] at light
  have : δ * G < δ * (v + g + R.dip t + 1) := by
    simp only [Nat.mul_add] at plt ⊢; omega
  exact Nat.le_of_lt_succ (Nat.lt_of_mul_lt_mul_left this)

namespace Account
variable {R : Rules} {N : Net} {δ κ : Nat} {e x : Choice} {p a c h : Nat} {d : Dart} {S T : List Dart} {Q Q' : Int → Prop}

theorem mono (A : R.Account N δ e p a T Q) (h : ∀ b, Q b → Q' b) : R.Account N δ e p a T Q' := by
  obtain ⟨G, g, t, l, L, sub, ht, cost, save, hl, ends, find⟩ := A
  exact ⟨G, g, t, l, L, sub, ht, cost, save, hl, ends, fun b hb => h b (find b hb)⟩

/-- The trail ends with a gap. -/
theorem last (fit : R.Fit N δ κ) (hh : h ≤ N.near) (hS : N.Walk h S N.far) (hQ : ∀ b, R.last h ≤ b → Q b) :
    R.Account N δ e (N.len (edges S)) N.far [] Q := by
  refine ⟨(R.last h + R.dip N.far).toNat, 0, N.far, [], [], List.nil_sublist _, Nat.le_succ _, ?_, Nat.zero_le _, by simp,
    fun c _ => by simp [Net.bd], fun b hb => hQ b (by omega)⟩
  have low := fit.last_le h S hh hS
  rcases Int.le_total 0 (R.last h + R.dip N.far) with pos | neg
  · obtain ⟨n, hn⟩ := Int.eq_ofNat_of_zero_le pos
    rw [hn] at low ⊢; simp only [Int.toNat_natCast, Net.len, Nat.add_zero]; exact_mod_cast low
  · rw [Int.toNat_eq_zero.2 neg]; exact Nat.zero_le _

/-- A correction edge lengthens the open gap. -/
theorem skip (hd : N.Uses d) (he : e d.i = false) (A : R.Account N δ e (p + N.w d.i) d.b T Q) :
    R.Account N δ e p d.a (d :: T) Q := by
  obtain ⟨G, g, t, l, L, sub, ht, cost, save, hl, ends, find⟩ := A
  refine ⟨G, g, t, l, d.i :: L, by simpa [he] using sub, ht, by simpa [Net.len, Nat.add_assoc] using cost, save, hl,
    fun c hc => ?_, find⟩
  rw [ends c hc, Net.bd, hd.inc]; cases d.a == c <;> cases d.b == c <;> simp

/-- A fault is no part of the correction. -/
theorem pass (he : e d.i = true) (A : R.Account N δ e p a T Q) : R.Account N δ e p a (d :: T) Q := by
  obtain ⟨G, g, t, l, L, sub, rest⟩ := A
  exact ⟨G, g, t, l, L, by simpa [he] using sub, rest⟩

/-- A gap that ends at `a`. -/
theorem gap (fit : R.Fit N δ κ) (hh : h ≤ N.near) (hS : N.Walk h S a) (A : R.Account N δ e 0 a T Q) :
    R.Account N δ e (N.len (edges S)) a T fun b => Q (b - R.gap h a) := by
  obtain ⟨G, g, t, l, L, sub, ht, cost, save, hl, ends, find⟩ := A
  refine ⟨R.gap h a + G, g, t, l, L, sub, ht, ?_, save, hl, ends, fun b hb => find _ (by omega)⟩
  rw [Nat.mul_add]; simpa using Nat.add_le_add (fit.gap_le h S a hh hS) cost

/-- A run from `a` to `c`. -/
theorem run (fit : R.Fit N δ κ) (ha : a ≤ N.near) (hs : R.sees a c = true) (A : R.Account N δ e 0 c T Q) :
    R.Account N δ e 0 a T fun b => Q (b + R.gain a c) := by
  obtain ⟨G, g, t, l, L, sub, ht, cost, save, hl, ends, find⟩ := A
  obtain ⟨l', hl', ends', save'⟩ := fit.gain_ge a c ha hs
  refine ⟨G, R.gain a c + g, t, l' ++ l, L, sub, ht, cost, ?_, List.forall_mem_append.2 ⟨hl', hl⟩, fun i hi => ?_,
    fun b hb => find _ (by omega)⟩
  · rw [Net.len_append, Nat.mul_add]; exact Nat.add_le_add save' save
  · rw [Net.bd_append, ends' i hi, ends i hi]; cases c == i <;> simp

/-- At every stop the slack may be capped, and the search may give up where the slack is too low.  Either this is no
restriction for the segment, or the segment can end here. -/
theorem gate (fit : R.Fit N δ κ) (hx : N.Light κ x) (hn : (edges T).Nodup)
    (hT : ∀ i ∈ edges T, i < N.m ∧ x i = !e i) (ha : a ≤ N.near) (A : R.Account N δ e 0 a T Q) :
    R.Account N δ e 0 a T fun b => -R.dip a ≤ b ∧ Q (min b (R.cap a)) := by
  obtain ⟨G, g, t, l, L, sub, ht, cost, save, hl, ends, find⟩ := A
  obtain ⟨k, hk, join, price, -⟩ := fit.edge a ha
  have hL : ∀ i ∈ L, i < N.m ∧ x i = true := fun i hi => by
    have := List.mem_filter.1 (sub.subset hi)
    exact ⟨(hT i this.1).1, (hT i this.1).2.trans this.2⟩
  have low := fit.segment hx (hn.sublist (sub.trans List.filter_sublist)) hL ht (by simpa using cost) save hl ends hk join price
  by_cases hc : g + R.dip t ≤ G + R.dip a
  · exact ⟨G, g, t, l, L, sub, ht, cost, save, hl, ends, fun b hb => ⟨by omega, find _ (by omega)⟩⟩
  · exact ⟨0, 0, a, [], [], List.nil_sublist _, ha, Nat.zero_le _, Nat.zero_le _, by simp, fun c _ => by simp [Net.bd],
      fun b hb => ⟨by omega, find _ (by omega)⟩⟩

end Account

/-! ## Moves of the search -/

/-- From the stage `s` the search finds faults among the edges `E`. -/
private def Finds (R : Rules) (N : Net) (e : Choice) (E : List Nat) (k : Nat) (s : Stage) : Prop :=
  ∃ F ∈ R.found N k s, F.Sublist (E.filter e)

variable {R : Rules} {N : Net} {δ κ : Nat} {e x : Choice}

/-- A move adds the faults that it names. -/
private theorem Finds.step {s t : Stage} {F P E : List Nat} {k : Nat} (hm : (F, t) ∈ R.moves N s)
    (hF : F.Sublist (P.filter e)) (A : R.Finds N e E k t) : R.Finds N e (P ++ E) (k + 1) s := by
  obtain ⟨F', h, sub⟩ := A
  by_cases hs : R.stop s = true
  · exact ⟨[], by simp [found, hs], List.nil_sublist _⟩
  · refine ⟨F ++ F', ?_, by rw [List.filter_append]; exact hF.append sub⟩
    simp only [found, if_neg hs, List.mem_flatMap, List.mem_map]
    exact ⟨_, hm, F', h, rfl⟩

private theorem Finds.stop {h k : Nat} {b : Int} {E : List Nat} (hb : R.last h ≤ b) : R.Finds N e E k (.free h b) :=
  ⟨[], by cases k <;> simp [found, Rules.stop, hb], List.nil_sublist _⟩

/-- More moves find at least the same sets. -/
theorem found_mono {j k : Nat} (h : j ≤ k) {s : Stage} {F : List Nat} (hF : F ∈ R.found N j s) : F ∈ R.found N k s := by
  induction j generalizing k s F with
  | zero =>
    simp only [found] at hF
    split at hF
    · rename_i hs; cases k <;> simpa [found, hs] using hF
    · simp at hF
  | succ j ih =>
    obtain ⟨k, rfl⟩ : ∃ i, k = i + 1 := ⟨k - 1, by omega⟩
    simp only [found] at hF ⊢
    split at hF
    · rename_i hs; simpa [hs] using hF
    · rename_i hs
      rw [if_neg hs]
      simp only [List.mem_flatMap, List.mem_map] at hF ⊢
      obtain ⟨m, hm, G, hG, rfl⟩ := hF
      exact ⟨m, hm, G, ih (by omega) hG, rfl⟩

private theorem Finds.mono {s : Stage} {E : List Nat} {j k : Nat} (h : j ≤ k) (A : R.Finds N e E j s) :
    R.Finds N e E k s := by
  obtain ⟨F, hF, sub⟩ := A
  exact ⟨F, found_mono h hF, sub⟩

theorem mem_moves_free {h a : Nat} {b : Int} (ha : a ∈ R.ends N h) (hb : -R.dip a ≤ b - R.gap h a) :
    ([], .go a (min (b - R.gap h a) (R.cap a))) ∈ R.moves N (.free h b) ∧
    (R.cut h a = true → ([], .free a (min (b - R.gap h a) (R.cap a))) ∈ R.moves N (.free h b)) := by
  have : ∀ m ∈ R.onward [] a (b - R.gap h a) (R.cut h a) .go .free, m ∈ R.moves N (.free h b) := fun m hm =>
    List.mem_flatMap.2 ⟨a, List.mem_filter.2 ⟨ha, decide_eq_true hb⟩, hm⟩
  exact ⟨this _ (by simp [onward]), fun hc => this _ (by simp [onward, hc])⟩

theorem mem_moves_go {a c : Nat} {b : Int} {P : List Nat} {k : Nat} (hr : (P, c) ∈ runs N (R.sees a) a k) (hk : k ≤ N.m)
    (hb : -R.dip c ≤ b + R.gain a c) :
    (P, .free c (min (b + R.gain a c) (R.cap c))) ∈ R.moves N (.go a b) ∧
    (R.cut a c = true → (P, .go c (min (b + R.gain a c) (R.cap c))) ∈ R.moves N (.go a b)) := by
  have : ∀ m ∈ R.onward P c (b + R.gain a c) (R.cut a c) .free .go, m ∈ R.moves N (.go a b) := fun m hm =>
    List.mem_flatMap.2 ⟨(P, c), List.mem_filter.2 ⟨runs_mono hk hr, decide_eq_true hb⟩, hm⟩
  exact ⟨this _ (by simp [onward]), fun hc => this _ (by simp [onward, hc])⟩

theorem runs_seen {sees : Nat → Bool} {a k : Nat} {r : List Nat × Nat} (h : r ∈ runs N sees a k) :
    r.2 ≠ a ∧ sees r.2 = true := by
  cases k with
  | zero => simp [runs] at h
  | succ k =>
    simp only [runs, List.mem_append, List.mem_flatMap] at h
    obtain h | ⟨_, _, h⟩ := h <;> obtain ⟨_, _, hb, hs, _⟩ := mem_longer.1 h <;> exact ⟨hb, hs⟩

namespace Account
variable {a c h k : Nat} {S T : List Dart} {P E : List Nat}

/-- A gap from `h` ends at `a`, where a run begins. -/
private theorem gap_turn (fit : R.Fit N δ κ) (hx : N.Light κ x) (hn : (edges T).Nodup)
    (hT : ∀ i ∈ edges T, i < N.m ∧ x i = !e i) (hh : h ≤ N.near) (ha : a ≤ N.near) (hS : N.Walk h S a) (he : a ∈ R.ends N h)
    (A : R.Account N δ e 0 a T fun b => R.Finds N e E k (.go a b)) :
    R.Account N δ e (N.len (edges S)) a T fun b => R.Finds N e E (k + 1) (.free h b) :=
  ((A.gate fit hx hn hT ha).gap fit hh hS).mono fun _ hb => .step (P := []) (mem_moves_free he hb.1).1 (List.nil_sublist _) hb.2

/-- A gap from `h` is cut at `a`. -/
private theorem gap_stay (fit : R.Fit N δ κ) (hx : N.Light κ x) (hn : (edges T).Nodup)
    (hT : ∀ i ∈ edges T, i < N.m ∧ x i = !e i) (hh : h ≤ N.near) (ha : a ≤ N.near) (hS : N.Walk h S a) (he : a ∈ R.ends N h)
    (hc : R.cut h a = true) (A : R.Account N δ e 0 a T fun b => R.Finds N e E k (.free a b)) :
    R.Account N δ e (N.len (edges S)) a T fun b => R.Finds N e E (k + 1) (.free h b) :=
  ((A.gate fit hx hn hT ha).gap fit hh hS).mono fun _ hb =>
    .step (P := []) ((mem_moves_free he hb.1).2 hc) (List.nil_sublist _) hb.2

/-- A run from `a` ends at `c`, where a gap begins. -/
private theorem run_turn (fit : R.Fit N δ κ) (hx : N.Light κ x) (hn : (edges T).Nodup)
    (hT : ∀ i ∈ edges T, i < N.m ∧ x i = !e i) (ha : a ≤ N.near) (hc : c ≤ N.near) {j : Nat}
    (hr : (P, c) ∈ runs N (R.sees a) a j) (hj : j ≤ N.m) (hP : ∀ i ∈ P, e i = true)
    (A : R.Account N δ e 0 c T fun b => R.Finds N e E k (.free c b)) :
    R.Account N δ e 0 a T fun b => R.Finds N e (P ++ E) (k + 1) (.go a b) :=
  ((A.gate fit hx hn hT hc).run fit ha (runs_seen hr).2).mono fun _ hb =>
    .step (mem_moves_go hr hj hb.1).1 (by rw [List.filter_eq_self.2 hP]; exact List.Sublist.refl _) hb.2

/-- A run from `a` is cut at `c`. -/
private theorem run_stay (fit : R.Fit N δ κ) (hx : N.Light κ x) (hn : (edges T).Nodup)
    (hT : ∀ i ∈ edges T, i < N.m ∧ x i = !e i) (ha : a ≤ N.near) (hc : c ≤ N.near) {j : Nat}
    (hr : (P, c) ∈ runs N (R.sees a) a j) (hj : j ≤ N.m) (hP : ∀ i ∈ P, e i = true) (hcut : R.cut a c = true)
    (A : R.Account N δ e 0 c T fun b => R.Finds N e E k (.go c b)) :
    R.Account N δ e 0 a T fun b => R.Finds N e (P ++ E) (k + 1) (.go a b) :=
  ((A.gate fit hx hn hT hc).run fit ha (runs_seen hr).2).mono fun _ hb =>
    .step ((mem_moves_go hr hj hb.1).2 hcut) (by rw [List.filter_eq_self.2 hP]; exact List.Sublist.refl _) hb.2

end Account

/-- A path does not come back to a node. -/
private theorem ahead {h : Nat} {d : Dart} {T : List Dart} (hf : h ≠ N.far) (hw : N.Walk d.b T N.far)
    (hn : h ∉ places T) : d.b ≠ h := by
  cases T with
  | nil => rintro rfl; exact hf hw
  | cons c T => rintro rfl; exact hn (by simp [← hw.2.1])

/-- The rest of a trail has an account, both in a gap that began at `h` and has reached `u` along `S`, and in a run that
began at `a` and has reached `c` along `P`.  Only the gap at the start can still be empty. -/
private theorem account (hN : N.Ok) (fit : R.Fit N δ κ) (hx : N.Light κ x) {T : List Dart}
    (hT : ∀ i ∈ edges T, i < N.m ∧ x i = !e i) (hn : (edges T).Nodup) (hm : T.length ≤ N.m) :
    (∀ h S u, h ≤ N.near → h ≠ N.far →
      (h = N.near ∧ u = h ∨ u ≠ h ∧ u ≠ N.near ∧ (R.sees h u = true ∨ u = N.far)) → N.Walk h S u →
      (places S ++ places T).Nodup → N.Walk u T N.far →
      R.Account N δ e (N.len (edges S)) u T fun b => R.Finds N e (edges T) (T.length + 1) (.free h b)) ∧
    ∀ a P c j, a ≤ N.near → a ≠ N.far → (P, c) ∈ runs N (R.sees a) a j → j + T.length ≤ N.m → (∀ i ∈ P, e i = true) →
      a ∉ places T → (places T).Nodup → N.Walk c T N.far →
      R.Account N δ e 0 a T fun b => R.Finds N e (P ++ edges T) (T.length + 1) (.go a b) := by
  induction T with
  | nil =>
    refine ⟨fun h S u hh _ _ hS _ hu => ?_, fun a P c j ha _ hr hj hP _ _ hc => ?_⟩
    · cases hu; exact .last fit hh hS fun b hb => .stop hb
    · cases hc
      exact .run_turn fit hx hn hT ha (Nat.le_succ _) hr (by simpa using hj) hP
        (.last (S := []) fit (Nat.le_succ _) rfl fun b hb => .stop hb)
  | cons d T ih =>
    obtain ⟨gaps, runs⟩ := ih (fun i hi => hT i (List.mem_cons_of_mem _ hi)) hn.tail (by simp at hm; omega)
    -- The rest of the trail from its first place, as a new gap or as a new run.
    have gap (hw : N.Walk d.a (d :: T) N.far) (hp : (places (d :: T)).Nodup) (he : e d.i = false) :
        R.Account N δ e 0 d.a (d :: T) fun b => R.Finds N e (edges (d :: T)) (T.length + 1) (.free d.a b) := by
      have ne := ahead hw.1.2.2.1 hw.2.2 (List.nodup_cons.1 hp).1
      have near : R.sees d.a d.b = true ∨ d.b = N.far := by
        cases hs : R.sees d.a d.b
        · have := fit.leave d.a (hw.1.le hN) d hw.1 (.inl rfl) hs; grind
        · exact .inl rfl
      have := gaps d.a [d] d.b (hw.1.le hN) hw.1.2.2.1 (.inr ⟨ne, hw.1.2.2.2, near⟩) ⟨hw.1, rfl, rfl⟩ hp hw.2.2
      refine (Account.skip hw.1 he (by simpa [Net.len] using this)).mono ?_
      rintro b ⟨F, hF, hs⟩; exact ⟨F, hF, by simpa [he] using hs⟩
    have run (hw : N.Walk d.a (d :: T) N.far) (hp : (places (d :: T)).Nodup) (he : e d.i = true) :
        R.Account N δ e 0 d.a (d :: T) fun b => R.Finds N e (edges (d :: T)) (T.length + 1) (.go d.a b) := by
      have hp := List.nodup_cons.1 hp
      have ne := ahead hw.1.2.2.1 hw.2.2 hp.1
      have near : R.sees d.a d.b = true := by
        cases hs : R.sees d.a d.b
        · have := fit.leave d.a (hw.1.le hN) d hw.1 (.inl rfl) hs; grind
        · rfl
      exact (runs d.a [d.i] d.b 1 (hw.1.le hN) hw.1.2.2.1 (by simp [LerProof.runs, mem_longer, hw.1, ne, near])
        (by simp at hm; omega) (by simpa using he) hp.1 hp.2 hw.2.2).pass he
    refine ⟨fun h S u hh hf ho hS hp hu => ?_, fun a P c j ha hf hr hj hP hq hp hc => ?_⟩
    · obtain rfl : d.a = u := hu.2.1
      have here : d.a = h ∨ R.sees h d.a = true := by have := hu.1.2.2.1; grind
      have ends : d.a ∈ R.ends N h := by have := hu.1.2.2.1; have := hu.1.le hN; grind [Rules.ends]
      have hp' := (List.nodup_append.1 hp).2.1
      cases he : e d.i
      · have hp : (places (S ++ [d]) ++ places T).Nodup := by simpa using hp
        have ne : d.b ≠ h := ahead hf hu.2.2 fun hm => by
          refine (List.nodup_append.1 hp).2.2 h ?_ h hm rfl
          cases S with
          | nil => cases hS; simp
          | cons c S => simp [hS.2.1]
        by_cases hs : R.sees h d.b = true ∨ d.b = N.far
        · have := gaps h (S ++ [d]) d.b hh hf (.inr ⟨ne, hu.1.2.2.2, hs⟩) (hS.snoc hu.1) hp hu.2.2
          refine (Account.skip hu.1 he (by simpa [Net.len_append, Net.len] using this)).mono ?_
          rintro b ⟨F, hF, hs⟩; exact ⟨F, found_mono (by simp) hF, by simpa [he] using hs⟩
        · have := fit.leave h hh d hu.1 here (by simpa using (not_or.1 hs).1)
          exact .gap_stay fit hx hn hT hh (hu.1.le hN) hS ends (this.resolve_left ne).2 (gap hu hp' he)
      · exact .gap_turn fit hx hn hT hh (hu.1.le hN) hS ends (run hu hp' he)
    · obtain rfl : d.a = c := hc.2.1
      have hj' : j + 1 + T.length ≤ N.m := by simp at hj; omega
      cases he : e d.i
      · exact .run_turn fit hx hn hT ha (hc.1.le hN) hr (by omega) hP (gap hc hp he)
      · have ne := ahead hf hc.2.2 (List.not_mem_of_not_mem_cons hq)
        cases hs : R.sees a d.b
        · have := fit.leave a ha d hc.1 (.inr (runs_seen hr).2) hs
          exact .run_stay fit hx hn hT ha (hc.1.le hN) hr (by omega) hP (this.resolve_left ne).2 (run hc hp he)
        · have more : (P ++ [d.i], d.b) ∈ LerProof.runs N (R.sees a) a (j + 1) :=
            List.mem_append.2 (.inr (List.mem_flatMap.2 ⟨_, hr, mem_longer.2 ⟨d.i, hc.1, ne, hs, rfl⟩⟩))
          have := runs a (P ++ [d.i]) d.b (j + 1) ha hf more hj' (by simpa [or_imp, forall_and, he] using hP)
            (List.not_mem_of_not_mem_cons hq) (List.nodup_cons.1 hp).2 hc.2.2
          refine (this.pass he).mono ?_
          rintro b ⟨F, hF, hs⟩; exact ⟨F, found_mono (by simp) hF, by simpa using hs⟩

/-- **Coverage.**  On every bad pattern the search finds distinct faults that all occurred. -/
theorem cover (hN : N.Ok) (fit : R.Fit N δ κ) (e : Choice) (he : N.Bad κ e) :
    ∃ F ∈ R.found N (N.m + 1) (.free N.near 0), F.Nodup ∧ ∀ i ∈ F, i < N.m ∧ e i = true := by
  obtain ⟨x, hx, hs, ho⟩ := he
  obtain ⟨T, hT, hn, hp, hz, hm⟩ := Net.trail hN (fun i => x i ^^ e i) (fun a ha => by simp [Net.odd_xor, hs a ha])
    (by simpa [Net.odd_xor] using ho)
  replace hz : ∀ i ∈ edges T, i < N.m ∧ x i = !e i := fun i hi => by
    obtain ⟨d, hd, rfl⟩ := List.mem_map.1 hi
    exact ⟨hT.lt _ hi, by simpa [Bool.eq_not] using hz d hd⟩
  obtain ⟨G, g, t, l, L, sub, ht, cost, save, hl, ends, find⟩ := (account hN fit hx hz hn hm).1 N.near [] N.near
    (Nat.le_refl _) (Nat.succ_ne_self _) (.inl ⟨rfl, rfl⟩) rfl hp hT
  have hL : ∀ i ∈ L, i < N.m ∧ x i = true := fun i hi => by
    have := List.mem_filter.1 (sub.subset hi)
    exact ⟨(hz i this.1).1, (hz i this.1).2.trans this.2⟩
  have low := fit.segment (v := 0) (k := []) hx (hn.sublist (sub.trans List.filter_sublist)) hL ht
    (by simpa [Net.len] using cost) save hl ends (by simp)
    (fun i hi => by simp only [Net.bd]; exact (beq_false_of_ne (Nat.ne_of_gt (Nat.lt_succ_of_lt hi))).symm) (by simp [Net.len])
  obtain ⟨F, hF, hs⟩ := find 0 (by omega)
  refine ⟨F, found_mono (by omega) hF, hs.nodup (hn.sublist List.filter_sublist), fun i hi => ?_⟩
  have := List.mem_filter.1 (hs.subset hi)
  exact ⟨(hz i this.1).1, this.2⟩

end Rules
end LerProof
