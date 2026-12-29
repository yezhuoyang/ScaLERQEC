import LerProof.Shortest
/-!
# The chain with the fewest faults

On a bad pattern a chain leads from the near side to the far side.  It alternates between gaps and runs of faults, and
its slack never becomes too small to be recovered.  Usually a pattern contains many such chains, and a bound that adds up
the prices of all chains counts the pattern once for each.  Here one of them is chosen: the chain with the *fewest faults*;
among these the one whose gaps are shortest in total; among these the one in which the fewest single faults are passed
against the direction of their edge.  No part of this chain can be improved (`Firm`):

* no run can be left out, and no fault at the end of a run (`Firm.leave`, `Firm.drop`);
* no single fault can be turned round (`Firm.turn`).

All lengths are exact.  So nothing here depends on the units of a certificate, and nothing on the probabilities.
-/
namespace LerProof
open DecoderProof
open Net (edges places)

/-- A run of the faults `P` that leads from `a` to `b`. -/
structure Hop where
  a : Nat
  b : Nat
  P : List Dart

namespace Hop

/-- The nodes of a run, both ends included. -/
def nodes (r : Hop) : List Nat := places r.P ++ [r.b]

/-- Where the gap before the runs `rs` ends. -/
def next (N : Net) : List Hop → Nat
  | [] => N.far
  | r :: _ => r.a

/-- A gap from `h` begins with slack `s`, and the runs `rs` follow.  A gap costs the distance between its ends, and a run
saves the gain.  Where a gap ends, the slack is not below the value from which it cannot be recovered.  Where a run
ends, the slack is capped. -/
def Pass (N : Net) (κ : Nat) : Nat → Int → List Hop → Prop
  | h, s, [] => N.Reach h N.far ∧ (N.dist h N.far : Int) ≤ s + N.height N.far + κ
  | h, s, r :: rs => N.Reach h r.a ∧ (N.dist h r.a : Int) ≤ s + N.height r.a + κ ∧
      Pass N κ r.b (min (s - N.dist h r.a + N.gain r.a r.b) (N.height r.b)) rs

/-- Runs of different faults that occurred, on different nodes. -/
structure Track (N : Net) (e : Choice) (rs : List Hop) : Prop where
  walk : ∀ r ∈ rs, N.Walk r.a r.P r.b ∧ r.P ≠ [] ∧ ∀ i ∈ edges r.P, e i = true
  once : (rs.flatMap fun r => edges r.P).Nodup
  apart : (rs.flatMap nodes).Nodup

variable {N : Net} {κ : Nat} {h h' : Nat} {s s' : Int} {r : Hop} {rs : List Hop}

theorem Pass.reach (p : Pass N κ h s rs) : N.Reach h (next N rs) := by cases rs <;> exact p.1

theorem Pass.gap (p : Pass N κ h s rs) : (N.dist h (next N rs) : Int) ≤ s + N.height (next N rs) + κ := by
  cases rs
  · exact p.2
  · exact p.2.1

/-- What follows is still possible from another node, if the slack after the gap is no smaller. -/
theorem Pass.weaken (p : Pass N κ h s rs) (reach : N.Reach h' (next N rs))
    (le : s - N.dist h (next N rs) ≤ s' - N.dist h' (next N rs)) : Pass N κ h' s' rs := by
  induction rs generalizing h h' s s' with
  | nil => exact ⟨reach, by have := p.2; simp only [next] at le; omega⟩
  | cons r rs ih =>
    obtain ⟨-, low, p⟩ := p
    simp only [next] at le reach
    exact ⟨reach, by omega, ih p p.reach (by omega)⟩

/-! ## Every bad pattern contains a chain -/

/-- The search without rounding, in which every node sees all others. -/
private noncomputable def exact (N : Net) (κ : Nat) : Rules where
  sees h a := @decide (N.Reach h a) (Classical.propDecidable _)
  cut _ _ := false
  gap := N.dist
  gain := N.gain
  dip a := N.height a + κ
  cap := N.height
  last h := N.dist h N.far - κ

/-- Every node is joined to the boundary. -/
def _root_.LerProof.Net.Joined (N : Net) : Prop := ∀ a ≤ N.near, N.Reach N.near a ∨ N.Reach a N.far

private theorem join (hN : N.Ok) (hJ : N.Joined) {a : Nat} (ha : a ≤ N.near) : ∃ l, (∀ i ∈ l, i < N.m) ∧
    (∀ b < N.n, N.bd l b = (a == b)) ∧ N.len l ≤ N.height a := by
  have none : ∀ b < N.n, (N.near == b) = false ∧ (N.far == b) = false := fun b hb => by
    constructor <;> refine beq_false_of_ne fun e => ?_
    · change N.n + 1 = b at e; omega
    · change N.n = b at e; omega
  have near (h : N.Reach N.near a) : ∃ l, (∀ i ∈ l, i < N.m) ∧ (∀ b < N.n, N.bd l b = (a == b)) ∧
      N.len l ≤ N.dist N.near a := by
    obtain ⟨T, hT, e⟩ := Net.dist_walk h
    exact ⟨edges T, hT.lt, fun b hb => by rw [hT.bd hN hb, (none b hb).1, Bool.false_xor], Nat.le_of_eq e⟩
  have far (h : N.Reach a N.far) : ∃ l, (∀ i ∈ l, i < N.m) ∧ (∀ b < N.n, N.bd l b = (a == b)) ∧
      N.len l ≤ N.dist a N.far := by
    obtain ⟨T, hT, e⟩ := Net.dist_walk h
    exact ⟨edges T, hT.lt, fun b hb => by rw [hT.bd hN hb, (none b hb).2, Bool.xor_false], Nat.le_of_eq e⟩
  -- The shorter of the two ways, if both exist, else the one that exists.
  by_cases h₁ : N.Reach N.near a
  · by_cases h₂ : N.Reach a N.far
    · rcases Nat.le_total (N.dist N.near a) (N.dist a N.far) with le | le
      · rw [Net.height, Nat.min_eq_left le]; exact near h₁
      · rw [Net.height, Nat.min_eq_right le]; exact far h₂
    · rw [Net.height, Nat.min_eq_left (Net.dist_le_none h₂ (Nat.le_refl _) ha)]; exact near h₁
  · have h₂ := (hJ a ha).resolve_left h₁
    rw [Net.height, Nat.min_eq_right (Net.dist_le_none h₁ ha (Nat.le_succ _))]; exact far h₂

private theorem exact_fit (hN : N.Ok) (hJ : N.Joined) : (exact N κ).Fit N 1 κ := by
  refine ⟨fun h T a _ hT => ?_, fun h hh d hd ha hb => ?_, fun a c ha hc => ?_, fun a ha => ?_, fun h T _ hT => ?_⟩
  · simpa [exact] using Net.dist_le hT
  · simp only [exact, decide_eq_true_eq, decide_eq_false_iff_not] at ha hb
    exact absurd (ha.elim (fun e => e ▸ hd.reach) fun r => r.trans hd.reach) hb
  · simp only [exact, decide_eq_true_eq] at hc
    have hc' : c ≤ N.near := by obtain ⟨T, hT⟩ := hc; exact hT.end_le hN ha
    simp only [exact, Nat.one_mul, Net.gain]
    rcases Nat.le_total (N.dist a c) (N.height a + N.height c) with le | le
    · obtain ⟨T, hT, e⟩ := Net.dist_walk hc
      exact ⟨edges T, hT.lt, fun b hb => hT.bd hN hb, by omega⟩
    · obtain ⟨l, h₁, h₂, h₃⟩ := join hN hJ ha
      obtain ⟨l', h₁', h₂', h₃'⟩ := join hN hJ hc'
      exact ⟨l ++ l', List.forall_mem_append.2 ⟨h₁, h₁'⟩, fun b hb => by rw [Net.bd_append, h₂ b hb, h₂' b hb],
        by rw [Net.len_append]; omega⟩
  · obtain ⟨l, h₁, h₂, h₃⟩ := join hN hJ ha
    exact ⟨l, h₁, h₂, by simpa [exact] using h₃, by simp only [exact]; omega⟩
  · have := Net.dist_le hT
    simp only [exact, Net.height_far]; omega

/-- The runs that a chain meets on the rest `T` of a trail, after a gap from `h` that began with slack `s`. -/
private def Ahead (N : Net) (κ : Nat) (e : Choice) (T : List Dart) (h : Nat) (s : Int) : Prop :=
  ∃ rs, (∀ r ∈ rs, N.Walk r.a r.P r.b ∧ r.P ≠ [] ∧ ∀ i ∈ edges r.P, e i = true) ∧
    (rs.flatMap fun r => edges r.P).Sublist (edges T) ∧ (rs.flatMap nodes).Sublist (places T ++ [N.far]) ∧ Pass N κ h s rs

/-- The same within a run that began at `a` and has reached `c`. -/
private def Within (N : Net) (κ : Nat) (e : Choice) (T : List Dart) (a c : Nat) (s : Int) : Prop :=
  ∃ P b rs, N.Walk c P b ∧ (∀ i ∈ edges P, e i = true) ∧
    (∀ r ∈ rs, N.Walk r.a r.P r.b ∧ r.P ≠ [] ∧ ∀ i ∈ edges r.P, e i = true) ∧
    (edges P ++ rs.flatMap fun r => edges r.P).Sublist (edges T) ∧
    ((places P ++ [b]) ++ rs.flatMap nodes).Sublist (places T ++ [N.far]) ∧
    Pass N κ b (min (s + N.gain a b) (N.height b)) rs

private theorem Ahead.skip {e : Choice} {T : List Dart} (d : Dart) (A : Ahead N κ e T h s) : Ahead N κ e (d :: T) h s := by
  obtain ⟨rs, h₁, h₂, h₃, p⟩ := A
  exact ⟨rs, h₁, by simpa using h₂.cons d.i, by simpa using h₃.cons d.a, p⟩

private theorem account (hN : N.Ok) (hJ : N.Joined) {e x : Choice} (hx : N.Light κ x) {T : List Dart}
    (hT : ∀ i ∈ edges T, i < N.m ∧ x i = !e i) (hn : (edges T).Nodup) :
    (∀ h S u, h ≤ N.near → N.Walk h S u → N.Walk u T N.far →
      (exact N κ).Account N 1 e (N.len (edges S)) u T (Ahead N κ e T h)) ∧
    ∀ a c, a ≤ N.near → N.Reach a c → N.Walk c T N.far →
      (exact N κ).Account N 1 e 0 a T (Within N κ e T a c) := by
  have fit := exact_fit (κ := κ) hN hJ
  have sees {a c : Nat} (r : N.Reach a c) : (exact N κ).sees a c = true := by simpa [exact] using r
  induction T with
  | nil =>
    have stop {h S} (hh : h ≤ N.near) (hS : N.Walk h S N.far) :
        (exact N κ).Account N 1 e (N.len (edges S)) N.far [] (Ahead N κ e [] h) :=
      .last fit hh hS fun b hb => ⟨[], by simp, by simp, by simp, ⟨S, hS⟩, by
        simp only [exact] at hb; simp only [Net.height_far]; omega⟩
    refine ⟨fun h S u hh hS hu => ?_, fun a c ha hac hc => ?_⟩
    · cases hu; exact stop hh hS
    · cases hc
      refine (((stop (h := N.far) (S := []) (Nat.le_succ _) rfl).gate fit hx hn hT (Nat.le_succ _)).run fit ha
        (sees hac)).mono fun b hb => ?_
      obtain ⟨-, rs, h₁, h₂, h₃, p⟩ := hb
      cases rs with
      | nil => exact ⟨[], N.far, [], rfl, by simp, by simp, by simp, by simp, p⟩
      | cons r rs =>
        have := (h₁ r (by simp)).2.1
        simp only [List.flatMap_cons, edges, List.map_nil, List.sublist_nil, List.append_eq_nil_iff, List.map_eq_nil_iff] at h₂
        exact absurd h₂.1 this
  | cons d T ih =>
    obtain ⟨gaps, runs⟩ := ih (fun i hi => hT i (List.mem_cons_of_mem _ hi)) hn.tail
    refine ⟨fun h S u hh hS hu => ?_, fun a c ha hac hc => ?_⟩
    · obtain rfl : d.a = u := hu.2.1
      cases he : e d.i
      · have := gaps h (S ++ [d]) d.b hh (hS.snoc hu.1) hu.2.2
        exact (Rules.Account.skip hu.1 he (by simpa [Net.len_append, Net.len] using this)).mono fun _ => .skip d
      · have run := (runs d.a d.b (hu.1.le hN) hu.1.reach hu.2.2).pass he
        refine ((run.gate fit hx hn hT (hu.1.le hN)).gap fit hh hS).mono fun b hb => ?_
        obtain ⟨low, P, c, rs, hP, hf, h₁, h₂, h₃, p⟩ := hb
        simp only [exact] at low p
        refine ⟨⟨d.a, c, d :: P⟩ :: rs, List.forall_mem_cons.2 ⟨⟨⟨hu.1, rfl, hP⟩, by simp, by simpa [he] using hf⟩, h₁⟩,
          by simpa using h₂, by simpa [nodes] using h₃, ⟨S, hS⟩, by simp only; omega, ?_⟩
        exact p.weaken p.reach (by simp only; omega)
    · obtain rfl : d.a = c := hc.2.1
      cases he : e d.i
      · have := gaps d.a [d] d.b (hc.1.le hN) ⟨hc.1, rfl, rfl⟩ hc.2.2
        have gap := Rules.Account.skip hc.1 he (p := 0) (by simpa [Net.len] using this)
        refine ((gap.gate fit hx hn hT (hc.1.le hN)).run fit ha (sees hac)).mono fun b hb => ?_
        obtain ⟨-, rs, h₁, h₂, h₃, p⟩ := hb
        exact ⟨[], d.a, rs, rfl, by simp, h₁, by simpa using h₂.cons d.i, by simpa using (List.cons_sublist_cons (a := d.a)).2 h₃, p⟩
      · refine ((runs a d.b ha (hac.trans hc.1.reach) hc.2.2).pass he).mono fun b hb => ?_
        obtain ⟨P, c, rs, hP, hf, h₁, h₂, h₃, p⟩ := hb
        exact ⟨d :: P, c, rs, ⟨hc.1, rfl, hP⟩, by simpa [he] using hf, h₁, by simpa using h₂, by simpa using h₃, p⟩

/-- **Every bad pattern contains a chain.** -/
theorem exists_track (hN : N.Ok) (hJ : N.Joined) {e : Choice} (he : N.Bad κ e) :
    ∃ rs, Track N e rs ∧ Pass N κ N.near 0 rs := by
  obtain ⟨x, hx, hs, ho⟩ := he
  obtain ⟨T, hT, hn, hp, hz, -⟩ := Net.trail hN (fun i => x i ^^ e i) (fun a ha => by simp [Net.odd_xor, hs a ha])
    (by simpa [Net.odd_xor] using ho)
  replace hz : ∀ i ∈ edges T, i < N.m ∧ x i = !e i := fun i hi => by
    obtain ⟨d, hd, rfl⟩ := List.mem_map.1 hi
    exact ⟨hT.lt _ hi, by simpa [Bool.eq_not] using hz d hd⟩
  obtain ⟨G, g, t, l, L, sub, ht, cost, save, hl, ends, find⟩ := (account (κ := κ) hN hJ hx hz hn).1 N.near [] N.near
    (Nat.le_refl _) rfl hT
  have hL : ∀ i ∈ L, i < N.m ∧ x i = true := fun i hi => by
    have := List.mem_filter.1 (sub.subset hi)
    exact ⟨(hz i this.1).1, (hz i this.1).2.trans this.2⟩
  have low := (exact_fit (κ := κ) hN hJ).segment (v := 0) (k := []) hx (hn.sublist (sub.trans List.filter_sublist)) hL ht
    (by simpa [Net.len] using cost) save hl ends (by simp)
    (fun i hi => by simp only [Net.bd]; exact (beq_false_of_ne (Nat.ne_of_gt (Nat.lt_succ_of_lt hi))).symm) (by simp [Net.len])
  obtain ⟨rs, h₁, h₂, h₃, p⟩ := find 0 (by omega)
  refine ⟨rs, ⟨h₁, hn.sublist h₂, List.Nodup.sublist h₃ ?_⟩, p⟩
  -- A walk that has not ended does not stand at the far side.
  refine List.nodup_append.2 ⟨hp, by simp, fun a ha b hb => ?_⟩
  obtain rfl := List.mem_singleton.1 hb
  obtain ⟨d, hd, rfl⟩ := List.mem_map.1 ha
  suffices all : ∀ {T : List Dart} {a}, N.Walk a T N.far → ∀ d ∈ T, d.a ≠ N.far from all hT d hd
  intro T
  induction T with
  | nil => simp
  | cons c T ih => exact fun h => List.forall_mem_cons.2 ⟨h.1.2.2.1, ih h.2.2⟩

/-! ## The order of the chains -/

/-- The number of faults, the total length of the gaps, and the number of single faults that are passed against the
direction of their edge. -/
def faults (rs : List Hop) : Nat := (rs.map fun r => r.P.length).sum
noncomputable def total (N : Net) (h : Nat) (rs : List Hop) : Nat :=
  List.rec (fun h => N.dist h N.far) (fun r _ ih h => N.dist h r.a + ih r.b) rs h
def against (N : Net) (rs : List Hop) : Nat := rs.countP fun r => match r.P with
  | [d] => N.u d.i != d.a
  | _ => false

/-- The runs `rs'` come before the runs `rs` in the order. -/
def Before (N : Net) (h : Nat) (rs' rs : List Hop) : Prop :=
  faults rs' < faults rs ∨ faults rs' = faults rs ∧ (total N h rs' < total N h rs ∨
    total N h rs' = total N h rs ∧ against N rs' < against N rs)

private theorem exists_first {α : Type} {Q : α → Prop} (f g k : α → Nat) (h : ∃ x, Q x) :
    ∃ x, Q x ∧ ∀ y, Q y → ¬(f y < f x ∨ f y = f x ∧ (g y < g x ∨ g y = g x ∧ k y < k x)) := by
  obtain ⟨x, hx⟩ := h
  obtain ⟨_, ⟨x, hx, rfl⟩, least⟩ := Net.exists_least (P := fun n => ∃ x, Q x ∧ f x = n) ⟨_, x, hx, rfl⟩
  obtain ⟨_, ⟨y, ⟨hy, e⟩, rfl⟩, least'⟩ := Net.exists_least (P := fun n => ∃ y, (Q y ∧ f y = f x) ∧ g y = n) ⟨_, x, ⟨hx, rfl⟩, rfl⟩
  obtain ⟨_, ⟨z, ⟨hz, e₁, e₂⟩, rfl⟩, least''⟩ := Net.exists_least (P := fun n => ∃ z, (Q z ∧ f z = f x ∧ g z = g y) ∧ k z = n)
    ⟨_, y, ⟨hy, e, rfl⟩, rfl⟩
  refine ⟨z, hz, fun w hw less => ?_⟩
  have h₁ := least _ ⟨w, hw, rfl⟩
  rcases less with lt | ⟨eq, less⟩
  · omega
  have h₂ := least' _ ⟨w, ⟨hw, eq.trans e₁⟩, rfl⟩
  rcases less with lt | ⟨eq', lt⟩
  · omega
  have h₃ := least'' _ ⟨w, ⟨hw, eq.trans e₁, eq'.trans e₂⟩, rfl⟩
  omega

/-- The runs `rs'` use no fault and no node that `rs` do not use. -/
private def Under (N : Net) (e : Choice) (rs' rs : List Hop) : Prop :=
  (∀ r ∈ rs', N.Walk r.a r.P r.b ∧ r.P ≠ [] ∧ ∀ i ∈ edges r.P, e i = true) ∧
    (∃ l : List Nat, l.Perm (rs'.flatMap fun r => edges r.P) ∧ l.Sublist (rs.flatMap fun r => edges r.P)) ∧
    ∃ l : List Nat, l.Perm (rs'.flatMap nodes) ∧ l.Sublist (rs.flatMap nodes)

private theorem Under.cons {e : Choice} {rs' : List Hop} (U : Under N e rs' rs)
    (hr : N.Walk r.a r.P r.b ∧ r.P ≠ [] ∧ ∀ i ∈ edges r.P, e i = true) : Under N e (r :: rs') (r :: rs) := by
  obtain ⟨h, ⟨l, p, s⟩, l', p', s'⟩ := U
  exact ⟨List.forall_mem_cons.2 ⟨hr, h⟩, ⟨edges r.P ++ l, p.append_left _, s.append_left _⟩,
    nodes r ++ l', p'.append_left _, s'.append_left _⟩

private theorem Track.under {e : Choice} {rs' : List Hop} (U : Under N e rs' rs) (h : Track N e rs) : Track N e rs' := by
  obtain ⟨w, ⟨l, p, s⟩, l', p', s'⟩ := U
  exact ⟨w, p.nodup_iff.1 (h.once.sublist s), p'.nodup_iff.1 (h.apart.sublist s')⟩

private theorem Before.cons {rs' : List Hop} (B : Before N r.b rs' rs) : Before N h (r :: rs') (r :: rs) := by
  have f (l : List Hop) : faults (r :: l) = r.P.length + faults l := by simp [faults]
  have t (l : List Hop) : total N h (r :: l) = N.dist h r.a + total N r.b l := rfl
  have a (l : List Hop) : against N (r :: l) = against N l + against N [r] := by
    simp only [against, List.countP_cons, List.countP_nil, Nat.zero_add]
  unfold Before at *
  rw [f, f, t, t, a, a rs]
  omega

/-! ## What cannot be improved -/

/-- No part of the run `r`, which lies between a gap from `h` and a gap to `x`, can be improved. -/
structure Firm (N : Net) (h : Nat) (r : Hop) (x : Nat) : Prop where
  /-- Without the run the slack would be smaller. -/
  leave : N.dist h r.a + N.dist r.b x < N.dist h x + N.gain r.a r.b
  /-- Without the last fault as well. -/
  drop : ∀ S d, r.P = S ++ [d] → N.dist d.b x < N.dist d.a x + N.gain d.a d.b
  /-- A single fault cannot be turned round. -/
  turn : ∀ d, r.P = [d] → d.a ≠ N.near → d.b ≠ N.far → N.dist h d.b + N.height d.a ≤ N.dist h d.a + N.height d.b →
    N.dist d.b x + N.height d.a < N.dist d.a x + N.height d.b ∨
      N.dist d.b x + N.height d.a = N.dist d.a x + N.height d.b ∧ N.u d.i = d.a

/-- Every run is firm. -/
def Firms (N : Net) : Nat → List Hop → Prop
  | _, [] => True
  | h, r :: rs => Firm N h r (next N rs) ∧ Firms N r.b rs

private theorem firm (hN : N.Ok) {e : Choice} (hh : h ≤ N.near)
    (hr : N.Walk r.a r.P r.b ∧ r.P ≠ [] ∧ ∀ i ∈ edges r.P, e i = true)
    (hrs : ∀ r ∈ rs, N.Walk r.a r.P r.b ∧ r.P ≠ [] ∧ ∀ i ∈ edges r.P, e i = true) (hx : next N rs ≤ N.near)
    (p : Pass N κ h s (r :: rs)) (first : ∀ rs', Under N e rs' (r :: rs) → Pass N κ h s rs' → ¬Before N h rs' (r :: rs)) :
    Firm N h r (next N rs) := by
  obtain ⟨reach, low, p'⟩ := p
  obtain ⟨hP, ne, hf⟩ := hr
  have ha : r.a ≤ N.near := by
    cases hc : r.P with
    | nil => exact absurd hc ne
    | cons d T => rw [hc] at hP; exact hP.2.1 ▸ hP.1.le hN
  have hb : r.b ≤ N.near := hP.end_le hN ha
  have faults_cons (r : Hop) : faults (r :: rs) = r.P.length + faults rs := by simp [faults]
  have total_eq (h : Nat) : ∃ c, ∀ h, total N h rs = N.dist h (next N rs) + c := by
    cases rs with
    | nil => exact ⟨0, fun h => rfl⟩
    | cons r rs => exact ⟨total N r.b rs, fun h => rfl⟩
  have leave : N.dist h r.a + N.dist r.b (next N rs) < N.dist h (next N rs) + N.gain r.a r.b := by
    refine Nat.lt_of_not_le fun le => first rs ⟨hrs, ⟨_, .refl _, ?_⟩, _, .refl _, ?_⟩ ?_ ?_
    · rw [List.flatMap_cons]; exact List.sublist_append_right ..
    · rw [List.flatMap_cons]; exact List.sublist_append_right ..
    · exact p'.weaken (reach.trans (.trans ⟨_, hP⟩ p'.reach)) (by omega)
    · have := List.length_pos_iff.2 ne
      exact .inl (by rw [faults_cons]; omega)
  refine ⟨leave, fun S d hS => ?_, fun d hd near far le => ?_⟩
  · obtain ⟨a, b, P⟩ := r
    simp only at *
    subst hS
    have split : ∀ {S : List Dart} {a}, N.Walk a (S ++ [d]) b → N.Walk a S d.a ∧ N.Uses d ∧ d.b = b := by
      intro S
      induction S with
      | nil => exact fun h => ⟨h.2.1.symm, h.1, h.2.2⟩
      | cons c S ih => exact fun h => ⟨⟨h.1, h.2.1, (ih h.2.2).1⟩, (ih h.2.2).2⟩
    obtain ⟨hS, hd, rfl⟩ := split hP
    have hda := hd.le hN
    refine Nat.lt_of_not_le fun le => ?_
    by_cases single : S = []
    · subst single; cases hS
      have := N.dist_tri d.a hh hx; omega
    · refine first (⟨a, d.a, S⟩ :: rs) ⟨List.forall_mem_cons.2 ⟨⟨hS, single, fun i hi => hf i ?_⟩, hrs⟩, ⟨_, .refl _, ?_⟩, _,
        .refl _, ?_⟩ ⟨reach, low, ?_⟩ ?_
      · simp only [edges, List.map_append, List.mem_append]; exact .inl hi
      · simp only [List.flatMap_cons]
        exact List.Sublist.append_right (by simp) _
      · simp only [List.flatMap_cons]
        exact List.Sublist.append_right (by simp [nodes]) _
      · have := Net.gain_tri ha hda hb
        have := (Net.height_le_gain hda hb).2
        exact p'.weaken (hd.reach.trans p'.reach) (by simp only; omega)
      · exact .inl (by rw [faults_cons, faults_cons]; simp)
  · obtain ⟨a, b, P⟩ := r
    simp only at *
    subst hd
    obtain ⟨hd, rfl, hb'⟩ := hP
    cases hb'
    have back : N.Uses ⟨d.i, d.b, d.a⟩ := ⟨hd.1, hd.2.1.symm.imp (fun e => ⟨e.2, e.1⟩) (fun e => ⟨e.2, e.1⟩), far, near⟩
    have hda : d.a < N.n := by
      have h₁ : d.a ≤ N.n + 1 := ha
      have h₂ : d.a ≠ N.n := hd.2.2.1
      have h₃ : d.a ≠ N.n + 1 := near
      omega
    have hdb : d.b < N.n := by
      have h₁ : d.b ≤ N.n + 1 := hb
      have h₂ : d.b ≠ N.n := far
      have h₃ : d.b ≠ N.n + 1 := hd.2.2.2
      omega
    have sym : N.gain d.b d.a = N.gain d.a d.b := by rw [Net.gain, Net.gain, Net.dist_symm hda hdb, Nat.add_comm]
    refine Classical.byContradiction fun loose => absurd ?_ (first (⟨d.b, d.a, [⟨d.i, d.b, d.a⟩]⟩ :: rs) ⟨List.forall_mem_cons.2
      ⟨⟨⟨back, rfl, rfl⟩, by simp, by simpa using hf⟩, hrs⟩, ⟨_, .refl _, by simp⟩,
      [d.a, d.b] ++ rs.flatMap nodes, ?_, by simp [nodes]⟩ ⟨reach.trans hd.reach, by simp only; omega, ?_⟩)
    · obtain ⟨c, hc⟩ := total_eq 0
      have t₁ : total N h (⟨d.b, d.a, [⟨d.i, d.b, d.a⟩]⟩ :: rs) = N.dist h d.b + (N.dist d.a (next N rs) + c) := by
        rw [← hc]; rfl
      have t₂ : total N h (⟨d.a, d.b, [d]⟩ :: rs) = N.dist h d.a + (N.dist d.b (next N rs) + c) := by rw [← hc]; rfl
      refine .inr ⟨by rw [faults_cons, faults_cons]; rfl, ?_⟩
      rw [t₁, t₂]
      by_cases eq : N.dist d.b (next N rs) + N.height d.a = N.dist d.a (next N rs) + N.height d.b
      · have other : N.u d.i ≠ d.a := fun e => loose (.inr ⟨eq, e⟩)
        have u : N.u d.i = d.b := by rcases hd.2.1 with e | e; exact absurd e.1 other; exact e.2
        rcases Nat.lt_or_ge (N.dist h d.b + N.dist d.a (next N rs)) (N.dist h d.a + N.dist d.b (next N rs)) with lt | ge
        · exact .inl (by omega)
        · refine .inr ⟨by omega, ?_⟩
          have ne : ¬N.u d.i = d.a := other
          simp only [against, List.countP_cons, u, bne_self_eq_false, Bool.false_eq_true, if_false]
          have : (d.b != d.a) = true := bne_iff_ne.2 (u ▸ other)
          simp [this]
      · have : ¬N.dist d.b (next N rs) + N.height d.a < N.dist d.a (next N rs) + N.height d.b := fun lt => loose (.inl lt)
        exact .inl (by omega)
    · simp only [List.flatMap_cons]
      exact List.Perm.append_right _ (by simpa [nodes] using List.Perm.swap ..)
    · have : ¬N.dist d.b (next N rs) + N.height d.a < N.dist d.a (next N rs) + N.height d.b := fun lt => loose (.inl lt)
      exact p'.weaken (hd.reach.trans p'.reach) (by simp only [sym]; omega)

private theorem firms (hN : N.Ok) {e : Choice} (hh : h ≤ N.near)
    (hrs : ∀ r ∈ rs, N.Walk r.a r.P r.b ∧ r.P ≠ [] ∧ ∀ i ∈ edges r.P, e i = true) (p : Pass N κ h s rs)
    (first : ∀ rs', Under N e rs' rs → Pass N κ h s rs' → ¬Before N h rs' rs) : Firms N h rs := by
  induction rs generalizing h s with
  | nil => trivial
  | cons r rs ih =>
    obtain ⟨hr, hrs⟩ := List.forall_mem_cons.1 hrs
    have ends {r : Hop} (hr : N.Walk r.a r.P r.b ∧ r.P ≠ [] ∧ ∀ i ∈ edges r.P, e i = true) : r.a ≤ N.near := by
      obtain ⟨hP, ne, -⟩ := hr
      cases hc : r.P with
      | nil => exact absurd hc ne
      | cons d T => rw [hc] at hP; exact hP.2.1 ▸ hP.1.le hN
    refine ⟨firm hN hh hr hrs ?_ p first, ih (hr.1.end_le hN (ends hr)) hrs p.2.2 fun rs' U p' B => ?_⟩
    · cases rs with
      | nil => exact Nat.le_succ _
      | cons r' rs => exact ends (hrs r' (by simp))
    · exact first (r :: rs') (U.cons hr) ⟨p.1, p.2.1, p'⟩ B.cons

/-- **The chain with the fewest faults.**  Every bad pattern contains a chain of which no part can be improved. -/
theorem exists_firm (hN : N.Ok) (hJ : N.Joined) {e : Choice} (he : N.Bad κ e) :
    ∃ rs, Track N e rs ∧ Pass N κ N.near 0 rs ∧ Firms N N.near rs := by
  obtain ⟨rs, ⟨t, p⟩, first⟩ := exists_first faults (total N N.near) (against N) (exists_track hN hJ he)
  exact ⟨rs, t, p, firms hN (Nat.le_refl _) t.walk p fun rs' U p' => first rs' ⟨t.under U, p'⟩⟩

end Hop
end LerProof
