import LerProof.Marks
/-!
# Minimum-weight decoding of small models

For a small part of the graph the weight of a lightest correction can be tabulated for every syndrome and both values of
the observable.  The table `W` is certified like a distance table: no edge leads to a smaller weight, and every entry is
reached through some edge.  Comparing the two halves of `W` shows where every decoder within the contract is right,
where it is wrong, and where ties, or the tolerance of the contract, leave it free.
-/
namespace LerProof.Weigh
open DecoderProof
open Exact (Marks)

/-- An edge of the part as the list of its bits in a view: its detectors, and `n` for the observable. -/
structure Step where
  bits : List Nat
  w : Nat

/-- No edge leads to a smaller weight.  The result adds up, for each entry, the edges through which it is reached. -/
def reach (n k H one W : Nat) : List Step → Nat → Option Nat
  | [], A => some A
  | e :: es, A =>
    let V := Nat.add (Vec.perm k (n + 1) e.bits W) (Nat.mul e.w one)
    cond (lanesLe k (Nat.pow 2 (n + 1)) H W V)
      (reach n k H one W es (Nat.add A (lanesCmp k (Nat.pow 2 (n + 1)) H V W))) none

def reachOk (n k W : Nat) (es : List Step) (A A' : Nat) : Bool :=
  match reach n k (rep k (Nat.pow 2 (Nat.sub k 1)) (n + 1)) (rep k 1 (n + 1)) W es A with
  | some Q => Nat.beq Q A'
  | none => false

/-- The steps are the edges of the part, which flip no other detectors than those in `sel`. -/
def stepsOk (sel : List Nat) (k : Nat) : Graph → List Step → Bool
  | [], [] => true
  | g :: G, e :: es =>
    Nat.beq g.w e.w && Nat.blt 0 g.w && Nat.blt g.w (Nat.pow 2 (Nat.sub k 2)) && Nat.ble g.obs 1
      && Nat.beq (Nat.land g.dets (scope sel)) g.dets && Nat.beq (seen sel g.dets g.obs) (Vec.mask e.bits)
      && e.bits.all (fun b => Nat.ble b sel.length) && stepsOk sel k G es
  | _, _ => false

/-- Small weights, zero for the empty correction, and every other entry is reached. -/
def tableOk (n k count W A : Nat) : Bool :=
  let N := Nat.pow 2 (n + 1)
  let H := rep k (Nat.pow 2 (Nat.sub k 1)) (n + 1)
  Nat.ble 3 k && Nat.blt count (Nat.pow 2 (Nat.sub k 1)) && Nat.blt W (Nat.pow 2 (Nat.mul k N))
    && lanesLe k N H W (rep k (Nat.pow 2 (Nat.sub k 2)) (n + 1)) && Nat.beq (Nat.mod W (Nat.pow 2 k)) 0
    && lanesLe k N H (Nat.sub (rep k 1 (n + 1)) 1) A

/-- `F` marks the entries that weigh more than the entry with the other observable and the tolerance `κ` together. -/
def markOk (n k κ W F : Nat) : Bool :=
  let N := Nat.pow 2 (n + 1)
  Nat.blt (Nat.succ κ) (Nat.pow 2 (Nat.sub k 2)) && Nat.beq (Vec.widen k (n + 1) F)
    (lanesCmp k N (rep k (Nat.pow 2 (Nat.sub k 1)) (n + 1))
      (Nat.add (Vec.flip k (n + 1) n W) (rep k (Nat.succ κ) (n + 1))) W)

/-- The other half of a bit table. -/
def swap (n F : Nat) : Nat :=
  Nat.lor (Nat.shiftRight F (Nat.pow 2 n)) (Nat.shiftLeft (Nat.mod F (Nat.pow 2 (Nat.pow 2 n))) (Nat.pow 2 n))

/-- The edges that are not in the part touch neither its detectors nor the observable. -/
def restOk (sel : List Nat) (G : Graph) : Bool :=
  G.all fun g => Nat.beq (Nat.land g.dets (scope sel)) 0 && Nat.beq g.obs 0

/-- All steps are certified, in stages. -/
inductive Reached (n k W : Nat) : List Step → Nat → Prop
  | nil : Reached n k W [] 0
  | stage {es es' : List Step} {A A' : Nat} (h : Reached n k W es A) (h' : reachOk n k W es' A A' = true) :
      Reached n k W (es ++ es') A'

/-! ## The least weight for each view -/

/-- `V` gives the least weight of the choices of edges that lead to a view. -/
private structure Least (sel : List Nat) (G : Graph) (V : Nat → Nat) : Prop where
  low : ∀ y, V (seen sel (G.syndrome y) (G.observables y)) ≤ G.weight y
  attained : ∀ x < 2 ^ (sel.length + 1), ∃ y, seen sel (G.syndrome y) (G.observables y) = x ∧ G.weight y ≤ V x

/-- A view is the number of a lane. -/
theorem seen_lt (sel : List Nat) (s l : Nat) : seen sel s l < 2 ^ (sel.length + 1) := by
  have := select_lt sel s
  rw [Exact.seen_eq_add, Nat.pow_succ]
  rcases Nat.mod_two_eq_zero_or_one l with h | h <;> rw [h] <;> omega

/-- Applying a mask twice changes nothing. -/
private theorem xor_twice (x d : Nat) : x ^^^ d ^^^ d = x := by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

/-- If no edge leads to a smaller weight, no choice weighs less than the table says. -/
private theorem le_weight {sel : List Nat} {V : Nat → Nat} (zero : V 0 = 0) {G : Graph}
    (step : ∀ g ∈ G, ∀ x < 2 ^ (sel.length + 1), V x ≤ V (x ^^^ seen sel g.dets g.obs) + g.w) (y : Choice) :
    V (seen sel (G.syndrome y) (G.observables y)) ≤ G.weight y := by
  induction G generalizing y with
  | nil => show V (seen sel 0 0) ≤ 0; rw [seen_zero, zero]; exact Nat.le_refl 0
  | cons g G ih =>
    rw [List.forall_mem_cons] at step
    have rest := ih step.2 fun i => y (i + 1)
    simp only [Graph.syndrome, Graph.observables, Graph.weight]
    generalize (fun i => y (i + 1)) = z at rest ⊢
    cases y 0 with
    | false => simpa using rest
    | true =>
      have := step.1 _ (seen_lt sel (g.dets ^^^ Graph.syndrome G z) (g.obs ^^^ Graph.observables G z))
      rw [seen_xor, Nat.xor_comm (seen sel g.dets g.obs), xor_twice] at this
      simp only [if_true]
      rw [seen_xor, Nat.xor_comm]
      omega

/-- Add an edge to a choice, or remove it. -/
private theorem toggle {G : Graph} {g : Edge} (hg : g ∈ G) (y : Choice) : ∃ z, G.syndrome z = G.syndrome y ^^^ g.dets ∧
    G.observables z = G.observables y ^^^ g.obs ∧ G.weight z ≤ G.weight y + g.w := by
  induction G generalizing y with
  | nil => simp at hg
  | cons k G ih =>
    rcases List.mem_cons.1 hg with rfl | hg
    · refine ⟨cons (!y 0) fun i => y (i + 1), ?_⟩
      simp only [Graph.syndrome, Graph.observables, Graph.weight, cons]
      cases y 0
      · simp [Nat.xor_comm, Nat.add_comm]
      · simp [Nat.xor_comm g.dets, Nat.xor_comm g.obs, xor_twice]
        omega
    · obtain ⟨z, s, o, w⟩ := ih hg fun i => y (i + 1)
      refine ⟨cons (y 0) z, ?_⟩
      simp only [Graph.syndrome, Graph.observables, Graph.weight, cons, s, o, Nat.xor_assoc, Nat.add_assoc]
      exact ⟨rfl, rfl, Nat.add_le_add_left w _⟩

/-- The empty choice weighs nothing. -/
private theorem weight_quiet (G : Graph) : G.weight quiet = 0 := by
  induction G with
  | nil => rfl
  | cons g G ih => exact (Nat.zero_add _).trans ih

/-- If every entry is reached through some edge, a path of edges leads to every view. -/
private theorem attained {sel : List Nat} {V : Nat → Nat} {G : Graph} (pos : ∀ g ∈ G, 0 < g.w)
    (reach : ∀ x < 2 ^ (sel.length + 1), x ≠ 0 → ∃ g ∈ G, V (x ^^^ seen sel g.dets g.obs) + g.w ≤ V x) (x : Nat)
    (hx : x < 2 ^ (sel.length + 1)) : ∃ y, seen sel (G.syndrome y) (G.observables y) = x ∧ G.weight y ≤ V x := by
  by_cases h : x = 0
  · refine ⟨quiet, ?_, weight_quiet G ▸ Nat.zero_le _⟩
    rw [Graph.syndrome_eq, Graph.observables_eq, pick_quiet, pick_quiet, seen_zero, h]
  obtain ⟨g, hg, le⟩ := reach x hx h
  have := pos g hg
  obtain ⟨y, hy, wy⟩ := attained pos reach (x ^^^ seen sel g.dets g.obs) (Nat.xor_lt_two_pow hx (seen_lt ..))
  obtain ⟨z, s, o, w⟩ := toggle hg y
  exact ⟨z, by rw [s, o, seen_xor, hy, xor_twice], by omega⟩
termination_by V x
decreasing_by omega

/-! ## Lanes of the table -/

/-- The numbers in a table of weights leave room for one addition in each lane. -/
private structure Small (n k W : Nat) : Prop where
  width : 3 ≤ k
  size : W < 2 ^ (k * 2 ^ (n + 1))
  le : ∀ x, lane k W x ≤ 2 ^ (k - 2)

/-- Two of the largest weights fit into half a lane. -/
private theorem room {k : Nat} (h : 3 ≤ k) : 0 < k ∧ 2 ^ (k - 1) = 2 * 2 ^ (k - 2) ∧ 2 ^ (k - 1) < 2 ^ k :=
  ⟨by omega, by rw [← Nat.pow_succ']; congr 1; omega, Nat.two_pow_pred_lt_two_pow (by omega)⟩

/-- Lanes of a row of ones. -/
private theorem lane_ones {k : Nat} (hk : 0 < k) (N x : Nat) : lane k (fill k 1 N) x = if x < N then 1 else 0 :=
  lane_fill (Nat.one_lt_two_pow (Nat.ne_of_gt hk)) N x

/-- Compare the table `W` with the table `Q + C`.  In `Q` the entries of `W` are exchanged, and `C` adds `c` to each. -/
private theorem compare {n k W : Nat} (h : Small n k W) {Q C c d : Nat} (hQ : Q < 2 ^ (k * 2 ^ (n + 1)))
    (lQ : ∀ x < 2 ^ (n + 1), lane k Q x = lane k W (x ^^^ d)) (hc : c < 2 ^ (k - 2))
    (lC : ∀ x, lane k C x = if x < 2 ^ (n + 1) then c else 0) :
    (lanesLe k (2 ^ (n + 1)) (fill k (2 ^ (k - 1)) (2 ^ (n + 1))) W (Q + C) = true →
      ∀ x < 2 ^ (n + 1), lane k W x ≤ lane k W (x ^^^ d) + c) ∧
    ∀ x, lane k (lanesCmp k (2 ^ (n + 1)) (fill k (2 ^ (k - 1)) (2 ^ (n + 1))) (Q + C) W) x =
      if x < 2 ^ (n + 1) ∧ lane k W (x ^^^ d) + c ≤ lane k W x then 1 else 0 := by
  obtain ⟨hk, half, whole⟩ := room h.width
  have part (x : Nat) : lane k Q x + lane k C x = if x < 2 ^ (n + 1) then lane k W (x ^^^ d) + c else 0 := by
    rw [lC]; split
    · rw [lQ x ‹_›]
    · rw [lane_eq_zero hQ (Nat.le_of_not_lt ‹_›)]
  have fit (x : Nat) : lane k Q x + lane k C x < 2 ^ (k - 1) := by
    have := h.le (x ^^^ d); rw [part]; split <;> omega
  have sum (x : Nat) := (lane_add (fun x => Nat.lt_trans (fit x) whole) x).trans (part x)
  refine ⟨fun le x hx => ?_, fun x => ?_⟩
  · have := lanesLe_sound hk le x hx
    rwa [sum, if_pos hx] at this
  · rw [lanesCmp_sound hk (fun x => sum x ▸ part x ▸ fit x) (fun x hx => by rw [sum, if_neg (Nat.not_lt.2 hx)])
      fun x => Nat.lt_of_le_of_lt (h.le x) (by omega), sum]
    by_cases hx : x < 2 ^ (n + 1) <;> simp [hx]

/-- The lanes have room for the step, and its bits belong to a view. -/
private def Fine (n k : Nat) (e : Step) : Prop := e.w < 2 ^ (k - 2) ∧ ∀ b ∈ e.bits, b < n + 1

/-- What the comparison with the steps `es` shows, if `A` counts the steps through which an entry is reached. -/
private structure Compared (n k W : Nat) (es : List Step) (A : Nat) : Prop where
  low : ∀ e ∈ es, ∀ x < 2 ^ (n + 1), lane k W x ≤ lane k W (x ^^^ Vec.mask e.bits) + e.w
  count : ∀ x, lane k A x ≤ es.length
  through : ∀ x, lane k A x ≠ 0 → ∃ e ∈ es, lane k W (x ^^^ Vec.mask e.bits) + e.w ≤ lane k W x

/-- One more step. -/
private theorem Compared.step {n k W : Nat} (h : Small n k W) {es : List Step} {e : Step} (fine : Fine n k e)
    (few : es.length + 1 < 2 ^ k) {A : Nat} (hA : Compared n k W es A) :
    let H := fill k (2 ^ (k - 1)) (2 ^ (n + 1))
    let V := Vec.perm k (n + 1) e.bits W + e.w * fill k 1 (2 ^ (n + 1))
    lanesLe k (2 ^ (n + 1)) H W V = true → Compared n k W (es ++ [e]) (A + lanesCmp k (2 ^ (n + 1)) H V W) := by
  intro H V le
  obtain ⟨hk, half, whole⟩ := room h.width
  have scaled (x : Nat) : lane k (e.w * fill k 1 (2 ^ (n + 1))) x = if x < 2 ^ (n + 1) then e.w else 0 := by
    have := fine.1
    rw [lane_mul fun x => by rw [lane_ones hk]; split <;> omega, lane_ones hk]; split <;> simp
  obtain ⟨lt, lanes⟩ := Vec.lane_perm hk fine.2 h.size
  obtain ⟨low, cmp⟩ := compare h lt lanes fine.1 scaled
  have sum (x : Nat) : lane k (A + lanesCmp k (2 ^ (n + 1)) H V W) x = lane k A x +
      if x < 2 ^ (n + 1) ∧ lane k W (x ^^^ Vec.mask e.bits) + e.w ≤ lane k W x then 1 else 0 := by
    rw [lane_add fun x => ?_, cmp]
    have := hA.count x
    rw [cmp]; split <;> omega
  refine ⟨?_, fun x => ?_, fun x hx => ?_⟩
  · exact List.forall_mem_append.2 ⟨hA.low, by simpa using low le⟩
  · have := hA.count x
    rw [sum, List.length_append, List.length_singleton]; split <;> omega
  · rw [sum] at hx
    split at hx
    · rename_i c; exact ⟨e, by simp, c.2⟩
    · obtain ⟨f, hf, le⟩ := hA.through x hx
      exact ⟨f, List.mem_append_left _ hf, le⟩

/-- One more list of steps. -/
private theorem Compared.steps {n k W : Nat} (h : Small n k W) {es es' : List Step} (fine : ∀ e ∈ es', Fine n k e)
    (few : (es ++ es').length < 2 ^ k) {A Q : Nat} (hA : Compared n k W es A)
    (hr : reach n k (fill k (2 ^ (k - 1)) (2 ^ (n + 1))) (fill k 1 (2 ^ (n + 1))) W es' A = some Q) :
    Compared n k W (es ++ es') Q := by
  induction es' generalizing es A with
  | nil => cases hr; rwa [List.append_nil]
  | cons e es' ih =>
    rw [List.forall_mem_cons] at fine
    rw [reach, Bool.cond_eq_ite] at hr
    split at hr
    · rename_i le
      rw [List.append_cons] at few ⊢
      exact ih fine.2 few (hA.step h fine.1 (by simp at few; omega) le) hr
    · cases hr

/-- All stages together. -/
private theorem Reached.compared {n k W : Nat} (h : Small n k W) {es : List Step} {A : Nat} (hr : Reached n k W es A)
    (fine : ∀ e ∈ es, Fine n k e) (few : es.length < 2 ^ k) : Compared n k W es A := by
  induction hr with
  | nil => exact ⟨by simp, fun x => by simp [lane], fun x hx => absurd (by simp [lane]) hx⟩
  | stage _ h' ih =>
    rw [List.forall_mem_append] at fine
    rw [reachOk, rep_eq, rep_eq] at h'
    split at h'
    · rename_i hQ
      exact Nat.eq_of_beq_eq_true h' ▸ (ih fine.1 (by simp at few; omega)).steps h fine.2 few hQ
    · cases h'

/-! ## What the checks say -/

/-- The step `e` describes the edge `g`. -/
private structure Fits (sel : List Nat) (k : Nat) (g : Edge) (e : Step) : Prop where
  weight : g.w = e.w
  pos : 0 < g.w
  small : g.w < 2 ^ (k - 2)
  obs : g.obs ≤ 1
  inside : g.dets &&& scope sel = g.dets
  view : seen sel g.dets g.obs = Vec.mask e.bits
  bits : ∀ b ∈ e.bits, b ≤ sel.length

/-- The steps are the edges, in the same order. -/
private theorem stepsOk_sound {sel : List Nat} {k : Nat} {G : Graph} {es : List Step}
    (h : stepsOk sel k G es = true) :
    (∀ g ∈ G, ∃ e ∈ es, Fits sel k g e) ∧ ∀ e ∈ es, ∃ g ∈ G, Fits sel k g e := by
  induction G generalizing es with
  | nil => cases es with
    | nil => simp
    | cons => cases h
  | cons g G ih => cases es with
    | nil => cases h
    | cons e es =>
      simp only [stepsOk, Bool.and_eq_true, List.all_eq_true, Nat.beq_eq, Nat.blt_eq, Nat.ble_eq] at h
      obtain ⟨⟨⟨⟨⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩, h₅⟩, h₆⟩, h₇⟩, h⟩ := h
      have fits : Fits sel k g e := ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇⟩
      obtain ⟨a, b⟩ := ih h
      refine ⟨List.forall_mem_cons.2 ⟨⟨e, List.mem_cons_self, fits⟩, fun g hg => ?_⟩,
        List.forall_mem_cons.2 ⟨⟨g, List.mem_cons_self, fits⟩, fun e he => ?_⟩⟩
      · obtain ⟨e, he, f⟩ := a g hg; exact ⟨e, List.mem_cons_of_mem _ he, f⟩
      · obtain ⟨g, hg, f⟩ := b e he; exact ⟨g, List.mem_cons_of_mem _ hg, f⟩

/-- What `tableOk` says, lane by lane. -/
private theorem tableOk_sound {n k count W A : Nat} (h : tableOk n k count W A = true) :
    Small n k W ∧ count < 2 ^ k ∧ lane k W 0 = 0 ∧ ∀ x < 2 ^ (n + 1), x ≠ 0 → lane k A x ≠ 0 := by
  simp only [tableOk, Bool.and_eq_true, Nat.ble_eq, Nat.blt_eq, Nat.beq_eq, rep_eq] at h
  obtain ⟨⟨⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩, h₅⟩, h₆⟩ := h
  obtain ⟨hk, half, whole⟩ := room h₁
  have pos := Nat.two_pow_pos (n + 1)
  have one (x : Nat) : lane k 1 x = if x = 0 then 1 else 0 := by
    simpa using lane_single (Nat.one_lt_two_pow (Nat.ne_of_gt hk)) 0 x
  refine ⟨⟨h₁, h₃, fun x => ?_⟩, Nat.lt_trans h₂ whole, by rw [lane_zero]; exact h₅, fun x hx x0 => ?_⟩
  · by_cases hx : x < 2 ^ (n + 1)
    · have := lanesLe_sound hk h₄ x hx
      rwa [lane_fill (by simp only [Nat.pow_eq, Nat.sub_eq]; omega), if_pos hx] at this
    · rw [lane_eq_zero h₃ (Nat.le_of_not_lt hx)]; exact Nat.zero_le _
  · have := lanesLe_sound hk h₆ x hx
    simp only [Nat.sub_eq] at this
    rw [lane_sub fun j => by rw [one, lane_ones hk]; split <;> simp_all, lane_ones hk, one, if_pos hx,
      if_neg x0] at this
    omega

/-- The table holds the least weights. -/
private theorem least {sel : List Nat} {k : Nat} {G : Graph} {es : List Step} {W A : Nat}
    (h₁ : stepsOk sel k G es = true) (h₂ : tableOk sel.length k es.length W A = true)
    (h₃ : Reached sel.length k W es A) : Least sel G (lane k W) := by
  obtain ⟨small, few, zero, aims⟩ := tableOk_sound h₂
  obtain ⟨edge, step⟩ := stepsOk_sound h₁
  have fine : ∀ e ∈ es, Fine sel.length k e := fun e he => by
    obtain ⟨g, _, f⟩ := step e he
    exact ⟨f.weight ▸ f.small, fun b hb => Nat.lt_succ_of_le (f.bits b hb)⟩
  have table := h₃.compared small fine few
  refine ⟨le_weight zero fun g hg x hx => ?_, attained (fun g hg => ?_) fun x hx x0 => ?_⟩
  · obtain ⟨e, he, f⟩ := edge g hg
    rw [f.view, f.weight]; exact table.low e he x hx
  · obtain ⟨e, _, f⟩ := edge g hg; exact f.pos
  · obtain ⟨e, he, le⟩ := table.through x (aims x hx x0)
    obtain ⟨g, hg, f⟩ := step e he
    exact ⟨g, hg, by rw [f.view, f.weight]; exact le⟩

/-- **The table holds the least weights.**  Every explanation weighs at least as much as the table says for what a decoder
sees of it, and some explanation of each view has this weight. -/
theorem table_least {sel : List Nat} {n k : Nat} (hn : sel.length = n) {G : Graph} {es : List Step} {W A : Nat}
    (h₁ : stepsOk sel k G es = true) (h₂ : tableOk n k es.length W A = true) (h₃ : Reached n k W es A) :
    (∀ y, G.syndrome y &&& scope sel = G.syndrome y ∧ G.observables y < 2 ∧
      lane k W (seen sel (G.syndrome y) (G.observables y)) ≤ G.weight y) ∧
    ∀ x < 2 ^ (n + 1), ∃ y, seen sel (G.syndrome y) (G.observables y) = x ∧ G.weight y ≤ lane k W x := by
  subst hn
  have table := least h₁ h₂ h₃
  have part := (stepsOk_sound h₁).1
  refine ⟨fun y => ⟨?_, ?_, table.low y⟩, table.attained⟩
  · rw [Graph.syndrome_eq]
    exact pick_inside (List.forall_mem_map.2 fun g hg => let ⟨_, _, f⟩ := part g hg; f.inside) y
  · rw [Graph.observables_eq]
    exact pick_lt_two (List.forall_mem_map.2 fun g hg => let ⟨_, _, f⟩ := part g hg; Nat.lt_succ_of_le f.obs) y

/-- The view with the other value of the observable. -/
theorem seen_other (sel : List Nat) (s : Nat) {l : Nat} (hl : l < 2) :
    seen sel s l ^^^ 2 ^ sel.length = seen sel s (1 - l) := by
  have flip := seen_xor sel s 0 l 1
  have none := Exact.seen_eq_add sel 0 0
  have top := Exact.seen_eq_add sel 0 1
  rw [seen_zero] at none
  rw [show seen sel 0 1 = 2 ^ sel.length by omega, Nat.xor_zero] at flip
  rw [← flip]
  obtain rfl | rfl : l = 0 ∨ l = 1 := by omega
  · rfl
  · rfl

/-- The marked views are those that weigh more than the other one and the tolerance together. -/
private theorem markOk_sound {sel : List Nat} {k κ W F : Nat} (h : Small sel.length k W)
    (hF : F < 2 ^ 2 ^ (sel.length + 1)) (hm : markOk sel.length k κ W F = true) : ∀ s, ∀ l < 2,
      (F.testBit (seen sel s l) = true ↔ lane k W (seen sel s (1 - l)) + κ < lane k W (seen sel s l)) := by
  intro s l hl
  simp only [markOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq, rep_eq] at hm
  obtain ⟨small, hm⟩ := hm
  change κ + 1 < 2 ^ (k - 2) at small
  obtain ⟨hk, half, whole⟩ := room h.width
  obtain ⟨lt, lanes⟩ := Vec.lane_flip hk (Nat.lt_succ_self _) h.size
  have cmp := (compare h lt lanes small (lane_fill (by omega) _)).2 (seen sel s l)
  have := (Vec.lane_widen hk hF).2 _ (seen_lt sel s l)
  rw [hm] at this
  have := cmp.symm.trans this
  rw [seen_other sel s hl] at this
  constructor
  · intro marked
    rw [if_pos marked] at this
    split at this
    · rename_i c; omega
    · cases this
  · intro lt
    rw [if_pos ⟨seen_lt sel s l, by omega⟩] at this
    split at this
    · assumption
    · cases this

/-- The marks of the other half. -/
theorem testBit_swap {sel : List Nat} {F : Nat} (hF : F < 2 ^ 2 ^ (sel.length + 1)) :
    swap sel.length F < 2 ^ 2 ^ (sel.length + 1) ∧ ∀ s, ∀ l < 2,
      (swap sel.length F).testBit (seen sel s l) = F.testBit (seen sel s (1 - l)) := by
  have high : F >>> 2 ^ sel.length < 2 ^ 2 ^ sel.length := by
    rw [Nat.shiftRight_eq_div_pow]
    exact Nat.div_lt_of_lt_mul (by rwa [← Nat.pow_add, ← Nat.mul_two, ← Nat.pow_succ])
  obtain ⟨lt, bits⟩ := Exact.testBit_halves rfl high (Nat.mod_lt F (Nat.two_pow_pos (2 ^ sel.length)))
  refine ⟨lt, fun s l hl => ?_⟩
  obtain rfl | rfl : l = 0 ∨ l = 1 := by omega
  · refine (bits s).1.trans ?_
    rw [Nat.testBit_shiftRight, Exact.seen_eq_add]; simp
  · refine (bits s).2.trans ?_
    rw [Nat.testBit_mod_two_pow, Exact.seen_eq_add, decide_eq_true (select_lt sel s)]; simp

/-! ## The decoder -/

/-- An explanation within the tolerance `κ` leads to a view that weighs at most `κ` more than the other one. -/
private theorem best_le {sel : List Nat} {G₁ G₂ : Graph} (hS : Splits (scope sel) G₁ G₂) {V : Nat → Nat}
    (h : Least sel G₁ V) {κ s : Nat} {x : Choice} (hx : Graph.Best (G₁ ++ G₂) s x κ) (l : Nat) :
    V (seen sel s (Graph.observables (G₁ ++ G₂) x)) ≤ V (seen sel s l) + κ := by
  have view (l : Nat) : seen sel (s &&& scope sel) l = seen sel s l := by rw [seen, select_scope]; rfl
  have digit (s l : Nat) : seen sel s l % 2 ^ sel.length = select sel s := by
    rw [Exact.seen_eq_add, Nat.mul_add_mod, Nat.mod_eq_of_lt (select_lt sel s)]
  obtain ⟨⟨hs, hmin⟩, ho⟩ := Best.part hS hx
  obtain ⟨y, hy, wy⟩ := h.attained _ (seen_lt sel s l)
  have low := h.low x
  rw [hs, view, ← ho] at low
  have inside : G₁.syndrome y &&& scope sel = G₁.syndrome y := by
    rw [Graph.syndrome_eq]; exact pick_inside (by simpa using hS.inside) y
  have same : select sel (G₁.syndrome y) = select sel (s &&& scope sel) := by
    rw [← digit _ (G₁.observables y), hy, digit, select_scope]
  have := hmin y (select_inj inside (by rw [Nat.and_assoc, Nat.and_self]) same)
  omega

/-- Every decoder within the contract is wrong where `F` says so, and right on the other half. -/
theorem matching_marks {sel : List Nat} {n k κ : Nat} (hn : sel.length = n) {S : Nat → Nat → Prop}
    (hS : ∀ s l, S s l → l < 2) {G₁ G₂ : Graph} {es : List Step} {W A F : Nat} (h₁ : stepsOk sel k G₁ es = true)
    (h₂ : restOk sel G₂ = true) (h₃ : tableOk n k es.length W A = true) (h₄ : Reached n k W es A)
    (hF : F < 2 ^ 2 ^ (n + 1)) (h₅ : markOk n k κ W F = true) (hR : ∀ s l, S s l → Reaches (G₁ ++ G₂) s)
    {D : Nat → Nat} (hD : MinWeight (G₁ ++ G₂) D κ) : Marks sel S D F (swap n F) := by
  subst hn
  have part := (stepsOk_sound h₁).1
  simp only [restOk, List.all_eq_true, Bool.and_eq_true, Nat.beq_eq] at h₂
  have splits : Splits (scope sel) G₁ G₂ := ⟨fun g hg => let ⟨_, _, f⟩ := part g hg; f.inside, h₂⟩
  have table := least h₁ h₃ h₄
  have heavy := markOk_sound (tableOk_sound h₃).1 hF h₅
  obtain ⟨swap_lt, swapped⟩ := testBit_swap hF
  have bit : ∀ g ∈ G₁ ++ G₂, g.obs < 2 := List.forall_mem_append.2
    ⟨fun g hg => let ⟨_, _, f⟩ := part g hg; Nat.lt_succ_of_le f.obs, fun g hg => by rw [(h₂ g hg).2]; decide⟩
  have answer (s l : Nat) (hs : S s l) : D s < 2 ∧ ∀ l, lane k W (seen sel s (D s)) ≤ lane k W (seen sel s l) + κ := by
    obtain ⟨x, hx, ho⟩ := hD s (hR s l hs)
    refine ⟨?_, fun l => ho ▸ best_le splits table hx l⟩
    rw [← ho, Graph.observables_eq]; exact pick_lt_two (List.forall_mem_map.2 bit) x
  refine ⟨hF, swap_lt, fun s l hs marked same => ?_, fun s l hs marked => Decidable.byContradiction fun wrong => ?_⟩
  · have := (heavy _ _ (hS s l hs)).1 marked
    have := (answer s l hs).2 (1 - l)
    rw [same] at this
    omega
  · have hl := hS s l hs
    have := (heavy _ _ (Nat.lt_succ_of_le (Nat.sub_le _ _))).1 (swapped _ _ hl ▸ marked)
    rw [Nat.sub_sub_self (Nat.le_of_lt_succ hl)] at this
    have other : D s = 1 - l := by have := (answer s l hs).1; omega
    have := (answer s l hs).2 l
    rw [other] at this
    omega

/-- **The answers that the contract allows.**  If the syndrome `s` has an explanation, then the contract with the tolerance
`κ` allows exactly those answers that `F` does not mark as too heavy. -/
theorem allowed_iff {sel : List Nat} {n k κ : Nat} (hn : sel.length = n) {G₁ G₂ : Graph} {es : List Step} {W A F : Nat}
    (h₁ : stepsOk sel k G₁ es = true) (h₂ : restOk sel G₂ = true) (h₃ : tableOk n k es.length W A = true)
    (h₄ : Reached n k W es A) (hF : F < 2 ^ 2 ^ (n + 1)) (h₅ : markOk n k κ W F = true) {s : Nat}
    (hs : Reaches (G₁ ++ G₂) s) (d : Nat) :
    (∃ x, Graph.Best (G₁ ++ G₂) s x κ ∧ Graph.observables (G₁ ++ G₂) x = d) ↔ d < 2 ∧ F.testBit (seen sel s d) = false := by
  subst hn
  have part := (stepsOk_sound h₁).1
  simp only [restOk, List.all_eq_true, Bool.and_eq_true, Nat.beq_eq] at h₂
  have splits : Splits (scope sel) G₁ G₂ := ⟨fun g hg => let ⟨_, _, f⟩ := part g hg; f.inside, h₂⟩
  have table := least h₁ h₃ h₄
  have heavy := markOk_sound (tableOk_sound h₃).1 hF h₅
  have view (l : Nat) : seen sel (s &&& scope sel) l = seen sel s l := by rw [seen, select_scope]; rfl
  have digit (s l : Nat) : seen sel s l % 2 ^ sel.length = select sel s := by
    rw [Exact.seen_eq_add, Nat.mul_add_mod, Nat.mod_eq_of_lt (select_lt sel s)]
  have top (s : Nat) {l : Nat} (hl : l < 2) : seen sel s l / 2 ^ sel.length = l := by
    rw [Exact.seen_eq_add, Nat.mod_eq_of_lt hl, Nat.mul_add_div (Nat.two_pow_pos _),
      Nat.div_eq_of_lt (select_lt sel s), Nat.add_zero]
  constructor
  · rintro ⟨x, hx, rfl⟩
    have bit : ∀ g ∈ G₁ ++ G₂, g.obs < 2 := List.forall_mem_append.2
      ⟨fun g hg => let ⟨_, _, f⟩ := part g hg; Nat.lt_succ_of_le f.obs, fun g hg => by rw [(h₂ g hg).2]; decide⟩
    have hd : Graph.observables (G₁ ++ G₂) x < 2 := by
      rw [Graph.observables_eq]; exact pick_lt_two (List.forall_mem_map.2 bit) x
    refine ⟨hd, Bool.eq_false_iff.2 fun marked => ?_⟩
    have := (heavy s _ hd).1 marked
    have := best_le splits table hx (1 - Graph.observables (G₁ ++ G₂) x)
    omega
  · rintro ⟨hd, unmarked⟩
    have bit (x : Choice) : G₁.observables x < 2 := by
      rw [Graph.observables_eq]
      exact pick_lt_two (List.forall_mem_map.2 fun g hg => let ⟨_, _, f⟩ := part g hg; Nat.lt_succ_of_le f.obs) x
    -- the answer is not marked, so its weight is within `κ` of the other one
    have free : ¬lane k W (seen sel s (1 - d)) + κ < lane k W (seen sel s d) := fun lt => by
      rw [(heavy s d hd).2 lt] at unmarked; cases unmarked
    obtain ⟨y, hy, wy⟩ := table.attained _ (seen_lt sel s d)
    have inside (u : Choice) : G₁.syndrome u &&& scope sel = G₁.syndrome u := by
      rw [Graph.syndrome_eq]; exact pick_inside (by simpa using splits.inside) u
    have same : G₁.syndrome y = s &&& scope sel :=
      select_inj (inside y) (by rw [Nat.and_assoc, Nat.and_self])
        (by rw [← digit _ (G₁.observables y), hy, digit, select_scope])
    have answer : G₁.observables y = d := by rw [← top (G₁.syndrome y) (bit y), hy, top s hd]
    have best : Graph.Best G₁ (s &&& scope sel) y κ := ⟨same, fun u hu => by
      have low := table.low u
      rw [hu, view] at low
      have := bit u
      rcases (by omega : G₁.observables u = d ∨ G₁.observables u = 1 - d) with e | e <;> rw [e] at low <;> omega⟩
    obtain ⟨z, hz, oz⟩ := Best.whole splits hs best
    exact ⟨z, hz, oz.trans answer⟩

open Exact (look meets) in
/-- **A table that keeps the contract.**  If the table `T` never gives an answer that is marked as too heavy, then its
answers are those of corrections within `κ` of the lightest ones, for every syndrome that has an explanation. -/
theorem table_keeps {sel : List Nat} {n k κ : Nat} (hn : sel.length = n) {G₁ G₂ : Graph} {es : List Step} {W A F T : Nat}
    (h₁ : stepsOk sel k G₁ es = true) (h₂ : restOk sel G₂ = true) (h₃ : tableOk n k es.length W A = true)
    (h₄ : Reached n k W es A) (hF : F < 2 ^ 2 ^ (n + 1)) (h₅ : markOk n k κ W F = true) (hT : T < 2 ^ 2 ^ n)
    (h₆ : Nat.land F (meets n T) = 0) : MinWeight (G₁ ++ G₂) (look sel T) κ := by
  intro s hs
  have hD : look sel T s < 2 := Nat.mod_lt _ (by decide)
  refine (allowed_iff hn h₁ h₂ h₃ h₄ hF h₅ hs _).2 ⟨hD, ?_⟩
  have met : (meets n T).testBit (seen sel s (look sel T s)) = true := by
    rw [((Exact.marks_exact hn hT).2.2 s _ hD).2]; exact beq_self_eq_true _
  have := congrArg (·.testBit (seen sel s (look sel T s))) h₆
  simpa only [Nat.land_eq, Nat.testBit_and, met, Nat.zero_testBit, Bool.and_true] using this

end LerProof.Weigh
