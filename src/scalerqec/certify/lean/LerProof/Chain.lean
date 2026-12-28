import LerProof.Graph
/-!
# Failures of minimum-weight decoding contain a chain

A chain runs from the near side to the far side.  It alternates between *runs*, whose edges are faults, and *gaps*,
whose edges belong to the correction.  A gap costs at least the distance between its ends; a run saves at most the
weight of the cheapest correction with the same two ends.  The correction is lightest, up to the tolerance `κ`, so the
gaps in every segment of the chain cost no more than the runs between them save plus `κ` and the price of joining the two
ends of the segment to the boundary.  Hence the chain survives a search that keeps track of the slack, caps it where a run
ends (`cap`) and gives up where it is too low to be recovered (`dip`).
-/
namespace LerProof
open DecoderProof

/-- What the search has to know about distances, in units of `δ`: `gap h a` is a lower bound on the weight of any walk
from `h` to `a`, and `gain a c` an upper bound on the weight of some correction with ends `a` and `c`.  Joining `a` to
the boundary costs at most `cap a`; with the tolerance added, it costs less than one unit more than `dip a`. -/
structure Table (N : Net) (δ κ : Nat) (gap gain : Nat → Nat → Nat) (dip cap : Nat → Nat) : Prop where
  pos : 0 < δ
  gap_le : ∀ h T a, h ≤ N.near → N.Walk h T a → δ * gap h a ≤ N.len (Net.edges T)
  gain_ge : ∀ a c, a ≤ N.near → c ≤ N.near → ∃ l, (∀ i ∈ l, i < N.m) ∧
    (∀ b < N.n, N.bd l b = ((a == b) ^^ (c == b))) ∧ N.len l ≤ δ * gain a c
  edge : ∀ a, a ≤ N.near → ∃ l, (∀ i ∈ l, i < N.m) ∧ (∀ b < N.n, N.bd l b = (a == b)) ∧
    N.len l ≤ δ * cap a ∧ N.len l + κ < δ * (dip a + 1)

/-- Search states.  `free h b`: a run has just ended at `h` with slack `b`.  `run a c b`: a run that began at `a` has
reached `c`; `b` is the slack before the run is credited. -/
inductive St
  | free (h : Nat) (b : Int)
  | run (a c : Nat) (b : Int)

/-- Where the next run may begin after a run that ended at `h`.  At the start it may begin at the near side itself. -/
def tails (n h : Nat) : List Nat :=
  if h = n + 1 then (n + 1) :: List.range n else (List.range n).filter fun a => a != h

/-- Where the next run may begin if the slack is `b`. -/
def starts (n : Nat) (gap : Nat → Nat → Nat) (dip : Nat → Nat) (h : Nat) (b : Int) : List Nat :=
  (tails n h).filter fun a => decide ((gap h a : Int) ≤ b + dip a)

/-- The chain search. -/
def chain (N : Net) (gap gain : Nat → Nat → Nat) (dip cap : Nat → Nat) : Search St where
  stop
    | .free h b => decide ((gap h N.far : Int) ≤ b + dip N.far)
    | .run _ _ _ => false
  next
    | .free h b =>
      if h = N.far then []
      else (starts N.n gap dip h b).flatMap fun a => (N.darts a).map fun d => (some d.1, .run a d.2 (b - gap h a))
    | .run a c b => (none, .free c (min (b + gain a c) (cap c))) :: (N.darts c).map fun d => (some d.1, .run a d.2 b)

/-! ## Walks and lists of edges -/

namespace Net
variable {N : Net}

theorem len_append (l k : List Nat) : N.len (l ++ k) = N.len l + N.len k := by
  induction l with
  | nil => simp [len]
  | cons i l ih => simp only [List.cons_append, len, ih, Nat.add_assoc]

theorem bd_append (l k : List Nat) (a : Nat) : N.bd (l ++ k) a = (N.bd l a ^^ N.bd k a) := by
  induction l with
  | nil => simp [bd]
  | cons i l ih => simp only [List.cons_append, bd, ih, Bool.xor_assoc]

theorem odd_xor (x y : Choice) (a : Nat) : N.odd (fun i => x i ^^ y i) a = (N.odd x a ^^ N.odd y a) := by
  simp only [odd, Bool.and_xor_distrib_right]
  induction N.m with
  | zero => rfl
  | succ m ih => simp only [par, ih, Bool.xor_assoc, Bool.xor_left_comm]

theorem Uses.le (hN : N.Ok) {d : Dart} (hd : N.Uses d) : d.a ≤ N.near := by
  have := hN.u_le _ hd.1; have := hN.v_le _ hd.1
  rcases hd.2.1 with h | h <;> omega

theorem Uses.inc {d : Dart} (hd : N.Uses d) (c : Nat) : N.inc d.i c = ((d.a == c) ^^ (d.b == c)) := by
  rcases hd.2.1 with ⟨h, h'⟩ | ⟨h, h'⟩ <;> simp only [Net.inc, h, h', Bool.xor_comm]

theorem Walk.lt {a b : Nat} {T : List Dart} (h : N.Walk a T b) : ∀ i ∈ edges T, i < N.m := by
  induction T generalizing a with
  | nil => simp
  | cons d T ih => exact List.forall_mem_cons.2 ⟨h.1.1, ih h.2.2⟩

theorem Walk.snoc {a : Nat} {S : List Dart} {d : Dart} (h : N.Walk a S d.a) (hd : N.Uses d) :
    N.Walk a (S ++ [d]) d.b := by
  induction S generalizing a with
  | nil => exact ⟨hd, h.symm, rfl⟩
  | cons c S ih => exact ⟨h.1, h.2.1, ih h.2.2⟩

/-- A path does not come back to a node. -/
private theorem Walk.ne {a : Nat} {S T : List Dart} {d : Dart} (h : N.Walk a S d.a) (hS : S ≠ [])
    (hn : (places S ++ places (d :: T)).Nodup) : d.a ≠ a := by
  cases S with
  | nil => exact absurd rfl hS
  | cons c S =>
    rintro e
    exact (List.nodup_append.1 hn).2.2 c.a (by simp) d.a (by simp) (h.2.1.trans e.symm)

end Net

/-! ## Moves of the search -/

/-- When a run may begin at `a`. -/
private theorem mem_tails {n h a : Nat} (ha : a ≤ n + 1) (hn : a ≠ n) (hh : h = n + 1 ∨ a ≠ n + 1 ∧ a ≠ h) :
    a ∈ tails n h := by
  unfold tails; split <;> simp <;> omega

/-- Where the search stops it finds the empty set. -/
private theorem Search.sets_stop {σ : Type} {A : Search σ} {s : σ} (hs : A.stop s = true) (k : Nat) :
    [] ∈ A.sets k s := by
  cases k <;> simp [sets, hs]

/-- A move adds the fault it names. -/
private theorem Search.sets_next {σ : Type} {A : Search σ} {s t : σ} {o : Option Nat} (hs : A.stop s = false)
    (ho : (o, t) ∈ A.next s) {k : Nat} {F : List Nat} (hF : F ∈ A.sets k t) : o.toList ++ F ∈ A.sets (k + 1) s := by
  simp only [sets, hs, Bool.false_eq_true, if_false, List.mem_flatMap, List.mem_map]
  exact ⟨_, ho, F, hF, rfl⟩

/-! ## The account of a trail -/

open Net (edges places)

/-- An account of the rest `T` of a trail.  A segment of it, up to the gap that ends at `t`, decides how much slack is
needed.  The gaps of the segment cost `G` units of `δ`, covered by its correction edges `L` and by `p`, the weight of the
open gap so far.  Its runs save `g` units, enough for edges `l` with the same ends as `L`, except for `t` and for the
node `a`: within a run this is where the run began, and within a gap it is the place that the trail has reached.  If the
slack `b` is enough for the segment, the search finds faults on `T` within `k` moves from the state `s b`. -/
private def Account (N : Net) (δ : Nat) (gap gain : Nat → Nat → Nat) (dip cap : Nat → Nat) (e : Choice) (p a : Nat)
    (T : List Dart) (k : Nat) (s : Int → St) : Prop :=
  ∃ G g t l, ∃ L : List Nat, L.Sublist ((edges T).filter fun i => !e i) ∧ t ≤ N.near ∧ δ * G ≤ p + N.len L ∧
    N.len l ≤ δ * g ∧ (∀ i ∈ l, i < N.m) ∧ (∀ c < N.n, N.bd l c = ((a == c) ^^ N.bd L c ^^ (t == c))) ∧
    ∀ b : Int, G ≤ b + g + dip t → ∃ F ∈ (chain N gap gain dip cap).sets k (s b), F.Sublist ((edges T).filter e)

/-- **Exchange on a segment.**  The gaps of a segment that begins at `c` and ends at `t` cost no more than the runs
between them save and the price of joining `c` and `t` to the boundary. -/
private theorem segment {N : Net} {δ κ : Nat} {gap gain : Nat → Nat → Nat} {dip cap : Nat → Nat}
    (tab : Table N δ κ gap gain dip cap) {x : Choice} (hx : N.Light κ x) {G g t c v : Nat} {l L k : List Nat}
    (hn : L.Nodup) (hL : ∀ i ∈ L, i < N.m ∧ x i = true) (ht : t ≤ N.near) (cost : δ * G ≤ N.len L)
    (save : N.len l ≤ δ * g) (hl : ∀ i ∈ l, i < N.m)
    (ends : ∀ i < N.n, N.bd l i = ((c == i) ^^ N.bd L i ^^ (t == i)))
    (hk : ∀ i ∈ k, i < N.m) (join : ∀ i < N.n, N.bd k i = (c == i)) (price : N.len k ≤ δ * v) :
    G ≤ v + g + dip t := by
  obtain ⟨lt, hlt, elt, -, plt⟩ := tab.edge t ht
  have light := Net.exchange hx hn hL (k := l ++ (k ++ lt))
    (List.forall_mem_append.2 ⟨hl, List.forall_mem_append.2 ⟨hk, hlt⟩⟩) fun i hi => by
      rw [Net.bd_append, Net.bd_append, ends i hi, join i hi, elt i hi]
      cases c == i <;> cases t == i <;> simp
  rw [Net.len_append, Net.len_append] at light
  have : δ * G < δ * (v + g + dip t + 1) := by
    simp only [Nat.mul_add] at plt ⊢; omega
  exact Nat.le_of_lt_succ (Nat.lt_of_mul_lt_mul_left this)

namespace Account
variable {N : Net} {δ κ : Nat} {gap gain : Nat → Nat → Nat} {dip cap : Nat → Nat} {e x : Choice} {p a c h k : Nat}
  {d : Dart} {S T : List Dart} {s : Int → St}

/-- The trail ends with a gap. -/
private theorem last (tab : Table N δ κ gap gain dip cap) (hh : h ≤ N.near) (hS : N.Walk h S N.far) :
    Account N δ gap gain dip cap e (N.len (edges S)) N.far [] 0 (.free h) :=
  ⟨gap h N.far, 0, N.far, [], [], List.nil_sublist _, Nat.le_succ _, tab.gap_le h S _ hh hS, Nat.zero_le _, by simp,
    fun c _ => by simp [Net.bd],
    fun b hb => ⟨[], Search.sets_stop (by simpa [chain] using hb) 0, List.nil_sublist _⟩⟩

/-- A run ends at `c`. -/
private theorem credit (tab : Table N δ κ gap gain dip cap) (hx : N.Light κ x) (ha : a ≤ N.near) (hc : c ≤ N.near)
    (hn : (edges T).Nodup) (hT : ∀ i ∈ edges T, i < N.m ∧ x i = !e i)
    (A : Account N δ gap gain dip cap e 0 c T k (.free c)) :
    Account N δ gap gain dip cap e 0 a T (k + 1) (.run a c) := by
  obtain ⟨G, g, t, l, L, sub, ht, cost, save, hl, ends, find⟩ := A
  obtain ⟨l', hl', ends', save'⟩ := tab.gain_ge a c ha hc
  obtain ⟨lc, hlc, elc, plc, -⟩ := tab.edge c hc
  have hL : ∀ i ∈ L, i < N.m ∧ x i = true := fun i hi => by
    have := List.mem_filter.1 (sub.subset hi)
    exact ⟨(hT i this.1).1, (hT i this.1).2.trans this.2⟩
  have low := segment tab hx (hn.sublist (sub.trans List.filter_sublist)) hL ht (by simpa using cost) save hl ends hlc elc plc
  refine ⟨G, gain a c + g, t, l' ++ l, L, sub, ht, cost, ?_, List.forall_mem_append.2 ⟨hl', hl⟩, fun i hi => ?_,
    fun b hb => ?_⟩
  · rw [Net.len_append, Nat.mul_add]; exact Nat.add_le_add save' save
  · rw [Net.bd_append, ends' i hi, ends i hi]; cases c == i <;> simp
  · obtain ⟨F, hF, hs⟩ := find (min (b + gain a c) (cap c)) (by omega)
    exact ⟨F, Search.sets_next (o := none) rfl List.mem_cons_self hF, hs⟩

/-- A correction edge lengthens the open gap. -/
private theorem skip (hd : N.Uses d) (he : e d.i = false)
    (A : Account N δ gap gain dip cap e (p + N.w d.i) d.b T k s) :
    Account N δ gap gain dip cap e p d.a (d :: T) (k + 2) s := by
  obtain ⟨G, g, t, l, L, sub, ht, cost, save, hl, ends, find⟩ := A
  refine ⟨G, g, t, l, d.i :: L, by simpa [he] using sub, ht, by simpa [Net.len, Nat.add_assoc] using cost, save, hl,
    fun c hc => ?_, fun b hb => ?_⟩
  · rw [ends c hc, Net.bd, hd.inc]; cases d.a == c <;> cases d.b == c <;> simp
  · obtain ⟨F, hF, hs⟩ := find b hb
    exact ⟨F, Search.sets_mono _ (Nat.le_add_right k 2) hF, by simpa [he] using hs⟩

/-- A fault continues the open run. -/
private theorem extend (hd : N.Uses d) (he : e d.i = true) (A : Account N δ gap gain dip cap e 0 a T k (.run a d.b)) :
    Account N δ gap gain dip cap e 0 a (d :: T) (k + 2) (.run a d.a) := by
  obtain ⟨G, g, t, l, L, sub, ht, cost, save, hl, ends, find⟩ := A
  refine ⟨G, g, t, l, L, by simpa [he] using sub, ht, cost, save, hl, ends, fun b hb => ?_⟩
  obtain ⟨F, hF, hs⟩ := find b hb
  have hm : (some d.i, St.run a d.b b) ∈ (chain N gap gain dip cap).next (.run a d.a b) :=
    List.mem_cons_of_mem _ (List.mem_map.2 ⟨(d.i, d.b), Net.mem_darts.2 hd, rfl⟩)
  exact ⟨d.i :: F, Search.sets_next rfl hm (Search.sets_mono _ (Nat.le_succ k) hF), by simpa [he] using hs⟩

/-- A fault ends the open gap and begins a run.  Either the slack must pay for this gap alone, or the segment goes on. -/
private theorem start (tab : Table N δ κ gap gain dip cap) (hN : N.Ok) (hd : N.Uses d) (he : e d.i = true)
    (hh : h ≤ N.near) (hf : h ≠ N.far) (hS : N.Walk h S d.a) (ht : d.a ∈ tails N.n h)
    (A : Account N δ gap gain dip cap e 0 d.a T k (.run d.a d.b)) :
    Account N δ gap gain dip cap e (N.len (edges S)) d.a (d :: T) (k + 1) (.free h) := by
  obtain ⟨G, g, t, l, L, sub, le, cost, save, hl, ends, find⟩ := A
  have here := tab.gap_le h S _ hh hS
  have go : ∀ b : Int, gap h d.a ≤ b + dip d.a → gap h d.a + G ≤ b + g + dip t →
      ∃ F ∈ (chain N gap gain dip cap).sets (k + 1) (.free h b), F.Sublist ((edges (d :: T)).filter e) := by
    intro b h₁ h₂
    cases hs : (chain N gap gain dip cap).stop (.free h b)
    · obtain ⟨F, hF, hsub⟩ := find (b - gap h d.a) (by omega)
      have hm : (some d.i, St.run d.a d.b (b - gap h d.a)) ∈ (chain N gap gain dip cap).next (.free h b) := by
        simp only [chain, if_neg hf, List.mem_flatMap, List.mem_map]
        exact ⟨d.a, List.mem_filter.2 ⟨ht, decide_eq_true h₁⟩, (d.i, d.b), Net.mem_darts.2 hd, rfl⟩
      exact ⟨d.i :: F, Search.sets_next hs hm hF, by simpa [he] using hsub⟩
    · exact ⟨[], Search.sets_stop hs _, List.nil_sublist _⟩
  by_cases hc : g + dip t ≤ G + dip d.a
  · refine ⟨gap h d.a + G, g, t, l, L, by simpa [he] using sub, le, ?_, save, hl, ends, fun b hb => go b ?_ ?_⟩
    · rw [Nat.mul_add]; simpa using Nat.add_le_add here cost
    · omega
    · omega
  · refine ⟨gap h d.a, 0, d.a, [], [], List.nil_sublist _, hd.le hN, by simpa [Net.len] using here, Nat.zero_le _,
      by simp, fun c _ => by simp [Net.bd], fun b hb => go b ?_ ?_⟩
    · omega
    · omega

end Account

/-- The rest of a trail has an account, both in a gap that began at `h` and has reached `u` along `S`, and in a run that
began at `a` and has reached `c`.  Only the gap at the start can still be empty. -/
private theorem account {N : Net} (hN : N.Ok) {δ κ : Nat} {gap gain : Nat → Nat → Nat} {dip cap : Nat → Nat}
    (tab : Table N δ κ gap gain dip cap) {e x : Choice} (hx : N.Light κ x) {T : List Dart}
    (hT : ∀ i ∈ edges T, x i = !e i) (hn : (edges T).Nodup) :
    (∀ h S u, h ≤ N.near → h ≠ N.far → (h = N.near ∨ S ≠ [] ∧ u ≠ N.near) → N.Walk h S u →
      (places S ++ places T).Nodup → N.Walk u T N.far →
      Account N δ gap gain dip cap e (N.len (edges S)) u T (2 * T.length) (.free h)) ∧
    ∀ a c, a ≤ N.near → (places T).Nodup → N.Walk c T N.far →
      Account N δ gap gain dip cap e 0 a T (2 * T.length + 1) (.run a c) := by
  induction T with
  | nil =>
    refine ⟨fun h S u hh _ _ hS _ hu => ?_, fun a c ha _ hc => ?_⟩
    · cases hu; exact .last tab hh hS
    · cases hc; exact .credit tab hx ha (Nat.le_succ _) hn (by simp) (.last tab (S := []) (Nat.le_succ _) rfl)
  | cons d T ih =>
    obtain ⟨hd, hT'⟩ := List.forall_mem_cons.1 hT
    obtain ⟨gaps, runs⟩ := ih hT' hn.tail
    refine ⟨fun h S u hh hf ho hS hp hu => ?_, fun a c ha hp hc => ?_⟩
    · obtain ⟨hu, rfl, hw⟩ := hu
      cases he : e d.i
      · have := gaps h (S ++ [d]) d.b hh hf (.inr ⟨by simp, hu.2.2.2⟩) (hS.snoc hu) (by simpa using hp) hw
        exact .skip hu he (by simpa [Net.len_append, Net.len] using this)
      · exact .start tab hN hu he hh hf hS
          (mem_tails (hu.le hN) hu.2.2.1 (ho.imp_right fun ht => ⟨ht.2, hS.ne ht.1 hp⟩))
          (runs d.a d.b (hu.le hN) (List.nodup_append.1 hp).2.1.tail hw)
    · have hw' := hc
      obtain ⟨hu, rfl, hw⟩ := hc
      cases he : e d.i
      · have := gaps d.a [d] d.b (hu.le hN) hu.2.2.1 (.inr ⟨by simp, hu.2.2.2⟩) ⟨hu, rfl, rfl⟩ hp hw
        exact .credit tab hx ha (hu.le hN) hn (fun i hi => ⟨hw'.lt i hi, hT i hi⟩)
          (.skip hu he (by simpa [Net.len] using this))
      · exact .extend hu he (runs a d.b ha hp.tail hw)

/-- **Coverage.**  On every bad pattern the chain search finds distinct faults that all occurred. -/
theorem chain_cover {N : Net} (hN : N.Ok) {δ κ : Nat} {gap gain : Nat → Nat → Nat} {dip cap : Nat → Nat}
    (tab : Table N δ κ gap gain dip cap) (e : Choice) (he : N.Bad κ e) :
    ∃ F ∈ (chain N gap gain dip cap).sets (2 * N.m + 2) (.free N.near 0), F.Nodup ∧ ∀ i ∈ F, i < N.m ∧ e i = true := by
  obtain ⟨x, hx, hs, ho⟩ := he
  obtain ⟨T, hT, hn, hp, hz, hm⟩ := Net.trail hN (fun i => x i ^^ e i) (fun a ha => by simp [Net.odd_xor, hs a ha])
    (by simpa [Net.odd_xor] using ho)
  replace hz : ∀ i ∈ edges T, x i = !e i := by simpa [Bool.eq_not] using hz
  obtain ⟨G, g, t, l, L, sub, ht, cost, save, hl, ends, find⟩ := (account hN tab hx hz hn).1 N.near [] N.near
    (Nat.le_refl _) (Nat.succ_ne_self _) (.inl rfl) rfl hp hT
  have hL : ∀ i ∈ L, i < N.m ∧ x i = true := fun i hi => by
    have := List.mem_filter.1 (sub.subset hi)
    exact ⟨hT.lt i this.1, (hz i this.1).trans this.2⟩
  have low := segment (v := 0) (k := []) tab hx (hn.sublist (sub.trans List.filter_sublist)) hL ht
    (by simpa [Net.len] using cost) save hl ends (by simp)
    (fun i hi => by simp only [Net.bd]; exact (beq_false_of_ne (Nat.ne_of_gt (Nat.lt_succ_of_lt hi))).symm) (by simp [Net.len])
  obtain ⟨F, hF, hs⟩ := find 0 (by omega)
  refine ⟨F, Search.sets_mono _ (by omega) hF, hs.nodup (hn.sublist List.filter_sublist), fun i hi => ?_⟩
  have := List.mem_filter.1 (hs.subset hi)
  exact ⟨hT.lt i this.1, this.2⟩

end LerProof
