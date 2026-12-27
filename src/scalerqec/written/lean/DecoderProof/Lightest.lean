import DecoderProof.Graph
/-!
# A decoder that keeps the contract

`lightest G` is a program that meets the contract of minimum-weight decoding on every graph, hyperedges and several
observables included (`lightest_minWeight`).  It is meant as a reference, and as the fallback of a guarded decoder.

The program goes through the edges once and keeps a table of *ways*: what a choice of the edges so far flips, and the
least weight for it.  A way is dropped as soon as it disagrees with the syndrome at a detector that no later edge touches.
So the table has at most one entry for each pattern on the detectors that are still open, and each value of the
observables.  This is Viterbi's algorithm.  The order of the edges decides how large the table gets, but not the answer.
-/
namespace DecoderProof

/-- What some choice of edges flips, and what it weighs. -/
structure Way where
  s : Nat
  l : Nat
  w : Nat

namespace Way

/-- One more edge. -/
def add (g : Edge) (a : Way) : Way := ⟨a.s ^^^ g.dets, a.l ^^^ g.obs, a.w + g.w⟩

/-- An order in which ways that flip the same are neighbours. -/
def before (a b : Way) : Bool := a.s < b.s || (a.s == b.s && a.l ≤ b.l)

/-- Of neighbours that flip the same, keep the lighter one. -/
def merge : List Way → List Way
  | a :: b :: r => if a.s = b.s ∧ a.l = b.l then merge ((if b.w < a.w then b else a) :: r) else a :: merge (b :: r)
  | r => r
termination_by r => r.length

/-- The lightest way in a list. -/
def best : List Way → Option Way
  | [] => none
  | a :: r => match best r with
    | none => some a
    | some b => some (if b.w < a.w then b else a)

end Way

/-- The detectors that some edge touches. -/
def Graph.touched : Graph → Nat
  | [] => 0
  | g :: G => g.dets ||| Graph.touched G

/-- Extend the ways `A` by all choices of the edges, as far as they can still lead to the syndrome `s`. -/
def ways (s : Nat) : Graph → List Way → List Way
  | [], A => A
  | g :: G, A =>
    let left := Graph.touched G
    ways s G (Way.merge (((A ++ A.map (·.add g)).filter fun a => (a.s ^^^ s) &&& left == a.s ^^^ s).mergeSort Way.before))

/-- The observables of a lightest explanation of `s`, or `0` if there is none. -/
def lightest (G : Graph) (s : Nat) : Nat :=
  ((Way.best ((ways s G [⟨0, 0, 0⟩]).filter (·.s == s))).map (·.l)).getD 0

/-! ## Correctness -/

/-- Merging loses no way, except for a lighter one. -/
private theorem merge_sound : ∀ {A : List Way} {a : Way}, a ∈ Way.merge A → a ∈ A
  | [], _, h => by simp [Way.merge] at h
  | [_], _, h => by simpa [Way.merge] using h
  | b :: c :: r, a, h => by
    rw [Way.merge] at h
    split at h
    · have := merge_sound h
      split at this <;> simp only [List.mem_cons] at this ⊢ <;> grind
    · rcases List.mem_cons.1 h with rfl | h
      · simp
      · exact List.mem_cons_of_mem _ (merge_sound h)
termination_by A => A.length

private theorem merge_complete : ∀ {A : List Way} {a : Way}, a ∈ A →
    ∃ b ∈ Way.merge A, b.s = a.s ∧ b.l = a.l ∧ b.w ≤ a.w
  | [], _, h => by simp at h
  | [b], a, h => ⟨a, by simpa [Way.merge] using h, rfl, rfl, Nat.le_refl _⟩
  | b :: c :: r, a, h => by
    rw [Way.merge]
    split
    · rename_i same
      have : ∃ a' ∈ (if c.w < b.w then c else b) :: r, a'.s = a.s ∧ a'.l = a.l ∧ a'.w ≤ a.w := by
        simp only [List.mem_cons] at h
        rcases h with rfl | rfl | h
        · exact ⟨_, List.mem_cons_self, by split <;> simp [same], by split <;> simp [same], by split <;> omega⟩
        · exact ⟨_, List.mem_cons_self, by split <;> simp [same], by split <;> simp [same], by split <;> omega⟩
        · exact ⟨a, List.mem_cons_of_mem _ h, rfl, rfl, Nat.le_refl _⟩
      obtain ⟨a', h', s, l, w⟩ := this
      obtain ⟨b', hb, s', l', w'⟩ := merge_complete h'
      exact ⟨b', hb, s'.trans s, l'.trans l, Nat.le_trans w' w⟩
    · rcases List.mem_cons.1 h with rfl | h
      · exact ⟨a, List.mem_cons_self, rfl, rfl, Nat.le_refl _⟩
      · obtain ⟨b', hb, rest⟩ := merge_complete h
        exact ⟨b', List.mem_cons_of_mem _ hb, rest⟩
termination_by A => A.length

/-- The lightest way is one of the ways, and no other one is lighter. -/
private theorem best_spec {A : List Way} {a : Way} (h : a ∈ A) : ∃ b ∈ A, Way.best A = some b ∧ b.w ≤ a.w := by
  induction A generalizing a with
  | nil => simp at h
  | cons c r ih =>
    rw [Way.best]
    cases hr : Way.best r with
    | none =>
      cases r with
      | nil => exact ⟨c, by simp, rfl, by simp at h; simp [h]⟩
      | cons d r => obtain ⟨b, _, hb, _⟩ := ih (List.mem_cons_self (a := d) (l := r)); rw [hr] at hb; cases hb
    | some b =>
      have mem : b ∈ r := by
        cases r with
        | nil => simp [Way.best] at hr
        | cons d r => obtain ⟨b', hb', eq, _⟩ := ih (List.mem_cons_self (a := d) (l := r)); rw [hr] at eq; cases eq; exact hb'
      refine ⟨_, ?_, rfl, ?_⟩
      · split
        · exact List.mem_cons_of_mem _ mem
        · exact List.mem_cons_self
      · rcases List.mem_cons.1 h with rfl | h
        · split <;> omega
        · obtain ⟨b', _, eq, le⟩ := ih h
          rw [hr] at eq; cases eq
          split <;> omega

/-- What edges flip is touched by them. -/
theorem syndrome_touched (G : Graph) (x : Choice) : G.syndrome x &&& G.touched = G.syndrome x := by
  induction G generalizing x with
  | nil => exact Nat.zero_and _
  | cons g G ih =>
    have rest := ih fun i => x (i + 1)
    rw [Graph.syndrome, Graph.touched]
    refine Nat.eq_of_testBit_eq fun i => ?_
    have := congrArg (·.testBit i) rest
    simp only [Nat.testBit_and, Nat.testBit_xor, Nat.testBit_or] at this ⊢
    cases x 0 <;> simp <;> grind

/-- Every way in the table comes from a choice of edges. -/
private theorem ways_sound (s : Nat) {G : Graph} {A : List Way} {b : Way} (h : b ∈ ways s G A) :
    ∃ a ∈ A, ∃ x, b.s = a.s ^^^ G.syndrome x ∧ b.l = a.l ^^^ G.observables x ∧ b.w = a.w + G.weight x := by
  induction G generalizing A with
  | nil => exact ⟨b, h, quiet, by simp [Graph.syndrome], by simp [Graph.observables], by simp [Graph.weight]⟩
  | cons g G ih =>
    obtain ⟨c, hc, x, hs, hl, hw⟩ := ih h
    have := (List.mem_filter.1 (List.mem_mergeSort.1 (merge_sound hc))).1
    rcases List.mem_append.1 this with ha | ha
    · refine ⟨c, ha, cons false x, ?_⟩
      simp only [Graph.syndrome, Graph.observables, Graph.weight, cons]
      simp [hs, hl, hw]
    · obtain ⟨a, mem, rfl⟩ := List.mem_map.1 ha
      refine ⟨a, mem, cons true x, ?_⟩
      simp only [Graph.syndrome, Graph.observables, Graph.weight, cons, Way.add] at hs hl hw ⊢
      simp [hs, hl, hw, Nat.xor_assoc, Nat.add_assoc]

/-- Every choice of edges that leads to the syndrome has a way in the table that is not heavier. -/
private theorem ways_complete (s : Nat) {G : Graph} {A : List Way} {a : Way} (ha : a ∈ A) (x : Choice)
    (h : a.s ^^^ G.syndrome x = s) :
    ∃ b ∈ ways s G A, b.s = s ∧ b.l = a.l ^^^ G.observables x ∧ b.w ≤ a.w + G.weight x := by
  induction G generalizing A a x with
  | nil => exact ⟨a, ha, by simpa [Graph.syndrome] using h, by simp [Graph.observables], by simp [Graph.weight]⟩
  | cons g G ih =>
    have next : ∃ c ∈ A ++ A.map (·.add g), c.s ^^^ Graph.syndrome G (fun i => x (i + 1)) = s ∧
        c.l ^^^ Graph.observables G (fun i => x (i + 1)) = a.l ^^^ Graph.observables (g :: G) x ∧
        c.w + Graph.weight G (fun i => x (i + 1)) = a.w + Graph.weight (g :: G) x := by
      simp only [Graph.syndrome, Graph.observables, Graph.weight] at h ⊢
      cases h0 : x 0 <;> rw [h0] at h <;> simp only [if_true, Bool.false_eq_true, if_false, Nat.zero_xor] at h ⊢
      · exact ⟨a, List.mem_append_left _ ha, h, rfl, by omega⟩
      · refine ⟨a.add g, List.mem_append_right _ (List.mem_map_of_mem ha), ?_⟩
        simp only [Way.add, Nat.xor_assoc, Nat.add_assoc]
        exact ⟨h, trivial, trivial⟩
    obtain ⟨c, hc, hs, hl, hw⟩ := next
    have alive : ((c.s ^^^ s) &&& Graph.touched G == c.s ^^^ s) = true := by
      rw [← hs, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor, syndrome_touched]; exact beq_self_eq_true _
    have kept : c ∈ ((A ++ A.map (·.add g)).filter fun a => (a.s ^^^ s) &&& Graph.touched G == a.s ^^^ s).mergeSort
        Way.before := List.mem_mergeSort.2 (List.mem_filter.2 ⟨hc, alive⟩)
    obtain ⟨d, hd, ds, dl, dw⟩ := merge_complete kept
    obtain ⟨b, hb, bs, bl, bw⟩ := ih hd (fun i => x (i + 1)) (by rw [ds, hs])
    exact ⟨b, hb, bs, by rw [bl, dl, hl], by omega⟩

/-- **The program meets the contract**, on every graph. -/
theorem lightest_minWeight (G : Graph) : MinWeight G (lightest G) := by
  intro s ⟨x, hx⟩
  have found (y : Choice) (hy : G.syndrome y = s) : ∃ b ∈ (ways s G [⟨0, 0, 0⟩]).filter (·.s == s), b.w ≤ G.weight y := by
    obtain ⟨b, hb, bs, _, bw⟩ := ways_complete s (a := ⟨0, 0, 0⟩) (List.mem_singleton.2 rfl) y (by simpa using hy)
    exact ⟨b, List.mem_filter.2 ⟨hb, by simp [bs]⟩, by simpa using bw⟩
  obtain ⟨b₀, h₀, _⟩ := found x hx
  obtain ⟨b, hb, eq, _⟩ := best_spec h₀
  obtain ⟨mem, bs⟩ := List.mem_filter.1 hb
  obtain ⟨a, ha, y, ys, yl, yw⟩ := ways_sound s mem
  cases List.mem_singleton.1 ha
  simp only [Nat.zero_xor, Nat.zero_add] at ys yl yw
  refine ⟨y, ⟨by rw [← ys]; simpa using bs, fun z hz => ?_⟩, by simp [lightest, eq, yl]⟩
  obtain ⟨c, hc, cw⟩ := found z hz
  obtain ⟨b', _, eq', le⟩ := best_spec hc
  rw [eq] at eq'; cases eq'
  omega

/-- Every graph has a decoder within the contract, so a claim about all of them is not empty. -/
theorem MinWeight.exists (G : Graph) : ∃ D, MinWeight G D := ⟨lightest G, lightest_minWeight G⟩

/-! ## The order of the edges -/

private theorem xor_swap (a b c : Nat) : a ^^^ (b ^^^ c) = b ^^^ (a ^^^ c) := by
  rw [← Nat.xor_assoc, Nat.xor_comm a, Nat.xor_assoc]

/-- Reordering the edges changes nothing about what they can flip at which weight. -/
private theorem reorder {G G' : Graph} (h : G.Perm G') (x : Choice) : ∃ y, G'.syndrome y = G.syndrome x ∧
    G'.observables y = G.observables x ∧ G'.weight y = G.weight x := by
  induction h generalizing x with
  | nil => exact ⟨x, rfl, rfl, rfl⟩
  | cons g _ ih =>
    obtain ⟨y, s, l, w⟩ := ih fun i => x (i + 1)
    exact ⟨cons (x 0) y, congrArg ((if x 0 then g.dets else 0) ^^^ ·) s, congrArg ((if x 0 then g.obs else 0) ^^^ ·) l,
      congrArg ((if x 0 then g.w else 0) + ·) w⟩
  | swap g k G =>
    exact ⟨cons (x 1) (cons (x 0) fun i => x (i + 2)), xor_swap .., xor_swap .., Nat.add_left_comm ..⟩
  | trans _ _ ih₁ ih₂ =>
    obtain ⟨y, s, l, w⟩ := ih₁ x
    obtain ⟨z, s', l', w'⟩ := ih₂ y
    exact ⟨z, s'.trans s, l'.trans l, w'.trans w⟩

/-- The contract does not depend on the order of the edges. -/
theorem MinWeight.perm {G G' : Graph} (h : G.Perm G') {D : Nat → Nat} {κ : Nat} (hD : MinWeight G' D κ) :
    MinWeight G D κ := by
  intro s ⟨x, hx⟩
  obtain ⟨y, ys, _, _⟩ := reorder h x
  obtain ⟨z, ⟨zs, zw⟩, zl⟩ := hD s ⟨y, ys.trans hx⟩
  obtain ⟨z', s', l', w'⟩ := reorder h.symm z
  refine ⟨z', ⟨s'.trans zs, fun u hu => ?_⟩, l'.trans zl⟩
  obtain ⟨v, vs, _, vw⟩ := reorder h u
  have := zw v (vs.trans hu)
  omega

end DecoderProof
