import LerProof.Obligations
/-!
# Matching graphs

Nodes `0 … n-1` are detectors.  The boundary is split in two: node `n` is the *far* side and node `n+1` the *near* side.
Every edge that flips the observable touches the near side.  Two facts about minimum-weight corrections are proved here:
an exchange argument (`exchange`), and the existence of a path from the near side to the far side in the difference of
an error and a wrong correction (`trail`).  Corrections may miss the minimum weight by a tolerance `κ`.
-/
namespace LerProof
open DecoderProof

/-- Parity after a change at one position. -/
private theorem par_change {m i : Nat} (hi : i < m) {f g : Nat → Bool} (h : ∀ j, j ≠ i → g j = f j) :
    par m g = (par m f ^^ (f i ^^ g i)) := by
  induction m with
  | zero => omega
  | succ m ih =>
    by_cases e : i = m
    · subst e
      rw [par, par, par_congr fun j hj => h j (by omega)]
      cases f i <;> cases g i <;> simp
    · rw [par, par, ih (by omega), h m (by omega), Bool.xor_assoc]

/-- Total after a change at one position. -/
private theorem tot_change {m i : Nat} (hi : i < m) {f g : Nat → Nat} (h : ∀ j, j ≠ i → g j = f j) :
    tot m g + f i = tot m f + g i := by
  induction m with
  | zero => omega
  | succ m ih =>
    by_cases e : i = m
    · subst e
      rw [tot, tot, tot_congr fun j hj => h j (by omega)]; omega
    · have := ih (by omega)
      rw [tot, tot, h m (by omega)]; omega

/-- An odd number of positions is at least one. -/
private theorem par_true {m : Nat} {f : Nat → Bool} (h : par m f = true) : ∃ i < m, f i = true := by
  induction m with
  | zero => simp [par] at h
  | succ m ih =>
    by_cases e : f m = true
    · exact ⟨m, by omega, e⟩
    · obtain ⟨i, hi, hf⟩ := ih (by simpa [par, e] using h)
      exact ⟨i, by omega, hf⟩

private theorem tot_le {m : Nat} {f : Nat → Nat} (h : ∀ i, f i ≤ 1) : tot m f ≤ m := by
  induction m with
  | zero => exact Nat.le_refl 0
  | succ m ih => have := h m; rw [tot]; omega

/-- A graph with `n` detectors and `m` edges.  Edge `i` joins `u i` and `v i` and weighs `w i`. -/
structure Net where
  n : Nat
  m : Nat
  u : Nat → Nat
  v : Nat → Nat
  w : Nat → Nat

/-- Edge `i`, walked from `a` to `b`. -/
structure Dart where
  i : Nat
  a : Nat
  b : Nat
deriving DecidableEq

namespace Net

/-- The far side of the boundary. -/
abbrev far (N : Net) : Nat := N.n
/-- The near side of the boundary, which carries the observable. -/
abbrev near (N : Net) : Nat := N.n + 1

structure Ok (N : Net) : Prop where
  u_le : ∀ i < N.m, N.u i ≤ N.near
  v_le : ∀ i < N.m, N.v i ≤ N.near
  loopless : ∀ i < N.m, N.u i ≠ N.v i
  pos : ∀ i < N.m, 0 < N.w i

/-- Edge `i` ends at `a`. -/
def inc (N : Net) (i a : Nat) : Bool := (N.u i == a) ^^ (N.v i == a)

/-- Parity of the chosen edges at a node. -/
def odd (N : Net) (x : Choice) (a : Nat) : Bool := par N.m fun i => x i && N.inc i a

/-- Weight of the chosen edges. -/
def wt (N : Net) (x : Choice) : Nat := tot N.m fun i => if x i then N.w i else 0

/-- Parity of a list of edges at a node. -/
def bd (N : Net) : List Nat → Nat → Bool
  | [], _ => false
  | i :: l, a => N.inc i a ^^ N.bd l a

/-- Weight of a list of edges. -/
def len (N : Net) : List Nat → Nat
  | [] => 0
  | i :: l => N.w i + N.len l

/-- No choice with the same syndrome is lighter than `x` by more than `κ`. -/
def Light (N : Net) (κ : Nat) (x : Choice) : Prop := ∀ y, (∀ a < N.n, N.odd y a = N.odd x a) → N.wt x ≤ N.wt y + κ

/-- The pattern `e` is one on which some light correction has the wrong observable. -/
def Bad (N : Net) (κ : Nat) (e : Choice) : Prop :=
  ∃ x, N.Light κ x ∧ (∀ a < N.n, N.odd x a = N.odd e a) ∧ N.odd x N.near ≠ N.odd e N.near

/-- The dart follows an edge, does not leave the far side and does not enter the near side. -/
def Uses (N : Net) (d : Dart) : Prop :=
  d.i < N.m ∧ ((N.u d.i = d.a ∧ N.v d.i = d.b) ∨ (N.v d.i = d.a ∧ N.u d.i = d.b)) ∧ d.a ≠ N.far ∧ d.b ≠ N.near

/-- The ways to leave `a`: each edge with its other end. -/
def darts (N : Net) (a : Nat) : List (Nat × Nat) :=
  (List.range N.m).flatMap fun i =>
    (if N.u i = a ∧ a ≠ N.far ∧ N.v i ≠ N.near then [(i, N.v i)] else [])
      ++ if N.v i = a ∧ a ≠ N.far ∧ N.u i ≠ N.near then [(i, N.u i)] else []

theorem mem_darts {N : Net} {a : Nat} {d : Nat × Nat} : d ∈ N.darts a ↔ N.Uses ⟨d.1, a, d.2⟩ := by
  obtain ⟨i, b⟩ := d
  simp only [darts, Uses, List.mem_flatMap, List.mem_range, List.mem_append, List.mem_ite_nil_right,
    List.mem_singleton, Prod.mk.injEq]
  grind

/-- A walk from `a` to `b`.  It can meet the boundary only at its two ends. -/
def Walk (N : Net) : Nat → List Dart → Nat → Prop
  | a, [], b => a = b
  | a, d :: T, b => N.Uses d ∧ d.a = a ∧ N.Walk d.b T b

/-- The edges of a walk. -/
abbrev edges (T : List Dart) : List Nat := T.map (·.i)

/-- The nodes that a walk leaves. -/
abbrev places (T : List Dart) : List Nat := T.map (·.a)

/-! ## Exchange -/

theorem odd_put (N : Net) (x : Choice) {i : Nat} (hi : i < N.m) (b : Bool) (a : Nat) :
    N.odd (put x i b) a = (N.odd x a ^^ ((x i ^^ b) && N.inc i a)) := by
  rw [odd, par_change hi (f := fun j => x j && N.inc j a) fun j hj => by simp [put, hj]]
  simp only [put, if_true, odd]
  cases x i <;> cases b <;> cases N.inc i a <;> rfl

theorem wt_put (N : Net) (x : Choice) {i : Nat} (hi : i < N.m) (b : Bool) :
    N.wt (put x i b) + (if x i then N.w i else 0) = N.wt x + if b then N.w i else 0 := by
  simpa [wt, put] using tot_change hi (f := fun j => if x j then N.w j else 0)
    (g := fun j => if put x i b j then N.w j else 0) fun j hj => by simp [put, hj]

/-- Change the choice at each position of a list. -/
def toggle (x : Choice) : List Nat → Choice
  | [] => x
  | i :: l => put (toggle x l) i (!toggle x l i)

theorem toggle_other (x : Choice) {l : List Nat} {i : Nat} (h : i ∉ l) : toggle x l i = x i := by
  induction l with
  | nil => rfl
  | cons j l ih =>
    rw [List.mem_cons, not_or] at h
    rw [toggle, put, if_neg h.1, ih h.2]

theorem odd_toggle (N : Net) (x : Choice) {l : List Nat} (h : ∀ i ∈ l, i < N.m) (a : Nat) :
    N.odd (toggle x l) a = (N.odd x a ^^ N.bd l a) := by
  induction l with
  | nil => exact (Bool.xor_false _).symm
  | cons i l ih =>
    rw [List.forall_mem_cons] at h
    rw [toggle, odd_put N _ h.1, ih h.2, bd]
    cases toggle x l i <;> cases N.inc i a <;> simp

/-- A change at any edges adds at most their weight. -/
theorem wt_toggle_le (N : Net) (x : Choice) {l : List Nat} (h : ∀ i ∈ l, i < N.m) :
    N.wt (toggle x l) ≤ N.wt x + N.len l := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons i l ih =>
    rw [List.forall_mem_cons] at h
    have h₁ := ih h.2
    have h₂ := wt_put N (toggle x l) h.1 (!toggle x l i)
    rw [toggle, len]
    split at h₂ <;> split at h₂ <;> omega

/-- A change at distinct chosen edges saves exactly their weight. -/
theorem wt_toggle_eq {N : Net} {x : Choice} {l : List Nat} (hl : l.Nodup)
    (h : ∀ i ∈ l, i < N.m ∧ x i = true) : N.wt (toggle x l) + N.len l = N.wt x := by
  induction l with
  | nil => rfl
  | cons i l ih =>
    rw [List.nodup_cons] at hl
    rw [List.forall_mem_cons] at h
    have h₁ := ih hl.2 h.2
    have h₂ := wt_put N (toggle x l) h.1.1 false
    have h₃ : toggle x l i = true := (toggle_other x hl.1).trans h.1.2
    rw [toggle, len, h₃]
    simp only [h₃, if_true, Bool.false_eq_true, if_false] at h₂
    rw [Bool.not_true]; omega

/-- Part of a light correction weighs hardly more than anything else with the same ends. -/
theorem exchange {N : Net} {κ : Nat} {x : Choice} (hx : N.Light κ x) {l k : List Nat} (hl : l.Nodup)
    (hin : ∀ i ∈ l, i < N.m ∧ x i = true) (hk : ∀ i ∈ k, i < N.m) (h : ∀ a < N.n, N.bd l a = N.bd k a) :
    N.len l ≤ N.len k + κ := by
  have h₁ := wt_toggle_eq hl hin
  have h₂ := wt_toggle_le N (toggle x l) hk
  have h₃ := hx (toggle (toggle x l) k) fun a ha => by
    rw [odd_toggle N _ hk, odd_toggle N x fun i hi => (hin i hi).1, h a ha]; simp
  omega

/-! ## Trails -/

/-- The two ends of an edge, in either order. -/
private theorem inc_ends {N : Net} {i a b : Nat} (h : (N.u i = a ∧ N.v i = b) ∨ (N.v i = a ∧ N.u i = b)) (c : Nat) :
    N.inc i c = ((a == c) ^^ (b == c)) := by
  rcases h with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · rfl
  · exact Bool.xor_comm ..

/-- If `v` is the only odd node, not counting the far side, then a trail of chosen edges leads to the far side, from `v`
or, if the way passes there, from the near side. -/
theorem trail_from {N : Net} (hN : N.Ok) (z : Choice) {v : Nat} (hv : v ≤ N.near)
    (h : ∀ a ≤ N.near, a ≠ N.far → N.odd z a = (v == a)) :
    ∃ v' T, (v' = v ∨ v' = N.near) ∧ N.Walk v' T N.far ∧ (edges T).Nodup ∧ (∀ d ∈ T, z d.i = true) ∧
      T.length ≤ tot N.m fun i => (z i).toNat := by
  by_cases hf : v = N.far
  · exact ⟨v, [], .inl rfl, hf, .nil, by simp, by simp⟩
  obtain ⟨i, hi, hz⟩ := par_true (by rw [← odd, h v hv hf, beq_self_eq_true])
  rw [Bool.and_eq_true] at hz
  obtain ⟨b, hb, he⟩ : ∃ b ≤ N.near, (N.u i = v ∧ N.v i = b) ∨ (N.v i = v ∧ N.u i = b) := by
    by_cases hu : N.u i = v
    · exact ⟨_, hN.v_le i hi, .inl ⟨hu, rfl⟩⟩
    · exact ⟨_, hN.u_le i hi, .inr ⟨by simpa [inc, beq_false_of_ne hu] using hz.2, rfl⟩⟩
  have hs : tot N.m (fun j => (put z i false j).toNat) + 1 = tot N.m fun j => (z j).toNat := by
    simpa [put, hz.1] using tot_change hi (f := fun j => (z j).toNat) (g := fun j => (put z i false j).toNat)
      fun j hj => by simp [put, hj]
  obtain ⟨v', T, hv', hT, hn, hc, hl⟩ := trail_from hN (put z i false) hb fun a ha hf => by
    rw [odd_put N z hi, h a ha hf, inc_ends he, hz.1]; cases v == a <;> simp
  have hc : ∀ d ∈ T, d.i ≠ i ∧ z d.i = true := fun d hd => by simpa [put] using hc d hd
  by_cases hr : v' = N.near
  · exact ⟨v', T, .inr hr, hT, hn, fun d hd => (hc d hd).2, by omega⟩
  · obtain rfl := hv'.resolve_right hr
    refine ⟨v, ⟨i, v, v'⟩ :: T, .inl rfl, ⟨⟨hi, he, hf, hr⟩, rfl, hT⟩, List.nodup_cons.2 ⟨fun hm => ?_, hn⟩, ?_, ?_⟩
    · obtain ⟨d, hd, e⟩ := List.mem_map.1 hm
      exact (hc d hd).1 e
    · exact List.forall_mem_cons.2 ⟨hz.1, fun d hd => (hc d hd).2⟩
    · rw [List.length_cons]; omega
termination_by tot N.m fun i => (z i).toNat
decreasing_by omega

/-- The rest of a walk is a walk. -/
private theorem Walk.rest {N : Net} {a b : Nat} {S T : List Dart} {d : Dart} (h : N.Walk a (S ++ d :: T) b) :
    N.Walk d.a (d :: T) b := by
  induction S generalizing a with
  | nil => exact ⟨h.1, rfl, h.2.2⟩
  | cons c S ih => exact ih h.2.2

/-- Without its loops a walk is a path. -/
private theorem Walk.simple {N : Net} {a b : Nat} {T : List Dart} (h : N.Walk a T b) :
    ∃ T', T'.Sublist T ∧ N.Walk a T' b ∧ (places T').Nodup := by
  induction T generalizing a with
  | nil => exact ⟨[], .slnil, h, .nil⟩
  | cons d T ih =>
    obtain ⟨hd, rfl, hT⟩ := h
    obtain ⟨T', sub, hT', hn⟩ := ih hT
    by_cases hm : d.a ∈ places T'
    · obtain ⟨c, hc, e⟩ := List.mem_map.1 hm
      obtain ⟨S, R, rfl⟩ := List.append_of_mem hc
      refine ⟨c :: R, .cons _ ((List.sublist_append_right S _).trans sub), e ▸ hT'.rest, hn.sublist ?_⟩
      exact (List.sublist_append_right S _).map _
    · exact ⟨d :: T', List.cons_sublist_cons.2 sub, ⟨hd, rfl, hT'⟩, List.nodup_cons.2 ⟨hm, hn⟩⟩

/-- A choice with even degree at each detector and odd degree at the near side contains a path from the near side to the
far side. -/
theorem trail {N : Net} (hN : N.Ok) (z : Choice) (h₀ : ∀ a < N.n, N.odd z a = false) (h₁ : N.odd z N.near = true) :
    ∃ T, N.Walk N.near T N.far ∧ (edges T).Nodup ∧ (places T).Nodup ∧ (∀ d ∈ T, z d.i = true) ∧ T.length ≤ N.m := by
  obtain ⟨v, T, hv, hT, hn, hc, hl⟩ := trail_from hN z (Nat.le_refl _) fun a ha hf => by
    by_cases e : a = N.near
    · rw [e, h₁, beq_self_eq_true]
    · rw [h₀ a (by grind), beq_false_of_ne (Ne.symm e)]
  obtain ⟨T', sub, hT', hp⟩ := (or_self_iff.1 hv ▸ hT : N.Walk N.near T N.far).simple
  exact ⟨T', hT', hn.sublist (sub.map _), hp, fun d hd => hc d (sub.subset hd),
    Nat.le_trans sub.length_le (Nat.le_trans hl (tot_le fun i => Bool.toNat_le _))⟩

set_option linter.unusedVariables false in
/-- Ends of a walk, seen from the detectors. -/
theorem Walk.bd {N : Net} (hN : N.Ok) {a b : Nat} {T : List Dart} (h : N.Walk a T b) {c : Nat} (hc : c < N.n) :
    N.bd (edges T) c = ((a == c) ^^ (b == c)) := by
  induction T generalizing a with
  | nil => cases h; exact (Bool.xor_self _).symm
  | cons d T ih =>
    obtain ⟨hd, rfl, hT⟩ := h
    rw [edges, List.map_cons, Net.bd, ih hT, inc_ends hd.2.1]
    cases d.b == c <;> simp

end Net
end LerProof
