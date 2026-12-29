import LerProof.SyndromesNear
/-!
# Nearly lightest, one half after the other

`near_of` has a table with one entry for each syndrome.  The edges of a code like the surface code have two halves without a common detector, and then two
small tables are enough: `near_halves`.  A lightest correction is lightest in each half, and what it weighs too much adds up.
-/
namespace LerProof.Syndromes
open DecoderProof

/-- Is this edge inside of `m`? -/
def inside (m : Nat) (g : Edge) : Bool := Nat.beq (Nat.land g.dets m) g.dets

/-- The edges of one half.  The others stay in the list, without detectors and without weight. -/
def half (m : Nat) (b : Bool) (G : Graph) : Graph := G.map fun g => bif inside m g == b then g else ⟨0, [], []⟩

/-- The two graphs have the same edges, and each edge is inside of `m` or has nothing in `m`. -/
def halved (m : Nat) : Graph → Graph → Bool
  | [], [] => true
  | g :: G, f :: F => g.D == f.D && (inside m g || Nat.beq (Nat.land g.dets m) 0) && halved m G F
  | _, _ => false

/-- **The check** for `near_halves`. -/
noncomputable def nearlyHalves (w : Nat) (one two : List Nat) (G F : Graph) (M κ₁ κ₂ : Nat) : Bool :=
  halved (scope one) G F && nearly w one (half (scope one) true G) (half (scope one) true F) M κ₁ &&
    nearly w two (half (scope one) false G) (half (scope one) false F) M κ₂

private theorem swap_xor (a b c : Nat) : a ^^^ (b ^^^ c) = b ^^^ (a ^^^ c) := by rw [← Nat.xor_assoc, Nat.xor_comm a b, Nat.xor_assoc]

private theorem weight_halves (m : Nat) (G : Graph) (x : Choice) : G.weight x = (half m true G).weight x + (half m false G).weight x := by
  induction G generalizing x with
  | nil => rfl
  | cons g G ih =>
    have := ih fun i => x (i + 1)
    simp only [half, List.map_cons, Graph.weight] at this ⊢
    rw [this]
    cases inside m g <;> cases x 0 <;> simp <;> omega

private theorem syndrome_halves (m : Nat) (G : Graph) (x : Choice) :
    G.syndrome x = (half m true G).syndrome x ^^^ (half m false G).syndrome x := by
  induction G generalizing x with
  | nil => exact (Nat.xor_zero 0).symm
  | cons g G ih =>
    have := ih fun i => x (i + 1)
    have none : (⟨0, [], []⟩ : Edge).dets = 0 := rfl
    simp only [half, List.map_cons, Graph.syndrome] at this ⊢
    rw [this]
    cases inside m g <;> cases x 0 <;> simp [none, Nat.xor_assoc, swap_xor]

/-- One half of `y`, and the other half of `x`. -/
private theorem swapped (m : Nat) (b : Bool) (G : Graph) (x y : Choice) : ∃ z : Choice,
    G.weight z = (half m b G).weight y + (half m (!b) G).weight x ∧ G.syndrome z = (half m b G).syndrome y ^^^ (half m (!b) G).syndrome x := by
  induction G generalizing x y with
  | nil => exact ⟨x, rfl, (Nat.xor_zero 0).symm⟩
  | cons g G ih =>
    obtain ⟨z, h₁, h₂⟩ := ih (fun i => x (i + 1)) fun i => y (i + 1)
    have none : (⟨0, [], []⟩ : Edge).dets = 0 := rfl
    refine ⟨fun | 0 => bif inside m g == b then y 0 else x 0 | i + 1 => z i, ?_, ?_⟩
    · simp only [half, List.map_cons, Graph.weight] at h₁ ⊢
      rw [h₁]
      cases inside m g <;> cases b <;> cases x 0 <;> cases y 0 <;> simp <;> omega
    · simp only [half, List.map_cons, Graph.syndrome] at h₂ ⊢
      rw [h₂]
      generalize Graph.syndrome (List.map _ G) _ = A
      generalize Graph.syndrome (List.map _ G) _ = B
      cases inside m g <;> cases b <;> cases x 0 <;> cases y 0 <;> simp [none, Nat.xor_assoc] <;> exact swap_xor _ _ _

/-- A lightest correction is lightest in each half. -/
private theorem best_half (m : Nat) (b : Bool) {G : Graph} {s : Nat} {x : Choice} (best : G.Best s x 0) :
    (half m b G).Best ((half m b G).syndrome x) x 0 := by
  refine ⟨rfl, fun y hy => ?_⟩
  obtain ⟨z, h₁, h₂⟩ := swapped m b G x y
  have whole := weight_halves m G x
  have parts := syndrome_halves m G x
  have := best.2 z (by rw [h₂, hy, ← best.1, parts]; cases b <;> simp [Nat.xor_comm])
  cases b <;> simp only [Bool.not_true, Bool.not_false] at h₁ <;> omega

private theorem syndrome_same {m : Nat} {G F : Graph} (h : halved m G F = true) (x : Choice) : F.syndrome x = G.syndrome x := by
  induction G generalizing F x with
  | nil => cases F with
    | nil => rfl
    | cons f F => exact nomatch h
  | cons g G ih => cases F with
    | nil => exact nomatch h
    | cons f F =>
      simp only [halved, Bool.and_eq_true, beq_iff_eq] at h
      have dets : f.dets = g.dets := by rw [Edge.dets, Edge.dets, h.1.1]
      rw [Graph.syndrome, Graph.syndrome, ih h.2, dets]

/-- What the first half flips is the part of the syndrome in `m`. -/
private theorem syndrome_half {m : Nat} {G F : Graph} (h : halved m G F = true) (x : Choice) :
    (half m true F).syndrome x = F.syndrome x &&& m := by
  induction G generalizing F x with
  | nil => cases F with
    | nil => exact (Nat.zero_and _).symm
    | cons f F => exact nomatch h
  | cons g G ih => cases F with
    | nil => exact nomatch h
    | cons f F =>
      simp only [halved, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
      have dets : f.dets = g.dets := by rw [Edge.dets, Edge.dets, h.1.1]
      have := ih h.2 fun i => x (i + 1)
      have none : (⟨0, [], []⟩ : Edge).dets = 0 := rfl
      have side : inside m f = inside m g := by rw [inside, inside, dets]
      have alone : ((bif inside m f == true then f else ⟨0, [], []⟩ : Edge)).dets = f.dets &&& m := by
        rcases h.1.2 with a | a
        · rw [side, a]; exact (dets ▸ Nat.eq_of_beq_eq_true a : f.dets &&& m = f.dets).symm
        · have zero : f.dets &&& m = 0 := dets ▸ Nat.eq_of_beq_eq_true a
          cases e : inside m f with
          | false => exact zero.symm
          | true => exact (Nat.eq_of_beq_eq_true e : f.dets &&& m = f.dets).symm
      simp only [half, List.map_cons, Graph.syndrome] at this ⊢
      rw [this, alone, Nat.and_xor_distrib_right]
      cases x 0 <;> simp

/-- **A lightest correction of `G` is nearly one of `F`**, for edges in two halves. -/
theorem near_halves {w M κ₁ κ₂ : Nat} {one two : List Nat} {G F : Graph} (h : nearlyHalves w one two G F M κ₁ κ₂ = true) :
    ∀ s x, G.Best s x 0 → F.Best s x (κ₁ + κ₂) := by
  intro s x best
  simp only [nearlyHalves, Bool.and_eq_true] at h
  obtain ⟨⟨apart, first⟩, second⟩ := h
  have b₁ := near_of first _ _ (best_half (scope one) true best)
  have b₂ := near_of second _ _ (best_half (scope one) false best)
  have seen : F.syndrome x = s := (syndrome_same apart x).trans best.1
  refine ⟨seen, fun y hy => ?_⟩
  have e₁ : (half (scope one) true F).syndrome y = (half (scope one) true F).syndrome x := by
    rw [syndrome_half apart, syndrome_half apart, hy, seen]
  have e₂ : (half (scope one) false F).syndrome y = (half (scope one) false F).syndrome x := by
    have hy' := syndrome_halves (scope one) F y
    have hx' := syndrome_halves (scope one) F x
    rw [hy, e₁] at hy'; rw [seen] at hx'
    have := congrArg ((half (scope one) true F).syndrome x ^^^ ·) (hy'.symm.trans hx')
    simpa [← Nat.xor_assoc] using this
  have := b₁.2 y (e₁.trans b₁.1)
  have := b₂.2 y (e₂.trans b₂.1)
  have := weight_halves (scope one) F x
  have := weight_halves (scope one) F y
  omega

end LerProof.Syndromes
