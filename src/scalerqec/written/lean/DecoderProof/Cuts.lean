import DecoderProof.Graph
/-!
# Guarded decoders

Fast decoders come without a guarantee, but one answer can be checked.  A *cut* is a set of detectors with an amount.  If
no edge is charged with more than its weight by the cuts it crosses, then every explanation of a syndrome weighs at least
the total amount of the cuts that contain an odd number of its detectors (`packing_le`).  This is the easy half of the
duality of matchings and cuts, and it holds for hypergraphs as well.

A *guarded* decoder uses the answer of any program at all if cuts show that it is within `κ` of optimal, and otherwise asks
a decoder that is known to meet the contract.  Then it meets the contract itself (`guarded_minWeight`), whatever the
program is.  The amounts can also be fractions (`guarded_minWeight_scale`).
In a graph where all edges have three detectors and the weight one, for example, each detector may get the amount 1/3.
-/
namespace DecoderProof

/-- A set of detectors with an amount. -/
structure Cut where
  amount : Nat
  set : List Nat

/-- The set contains an odd number of the detectors in the mask `s`. -/
def Cut.odd (c : Cut) (s : Nat) : Bool := c.set.foldr (fun d b => s.testBit d ^^ b) false

/-- Total amount of the cuts that contain an odd number of the detectors in `s`. -/
def charge (cuts : List Cut) (s : Nat) : Nat := (cuts.map fun c => if c.odd s then c.amount else 0).sum

/-- A detector that two masks share is counted twice, so the parities add up. -/
theorem Cut.odd_xor (c : Cut) (s t : Nat) : c.odd (s ^^^ t) = (c.odd s ^^ c.odd t) := by
  unfold odd
  induction c.set with
  | nil => rfl
  | cons d l ih =>
    rw [List.foldr_cons, ih, Nat.testBit_xor]
    simp only [List.foldr_cons, Bool.xor_assoc, Bool.xor_left_comm]

/-- The charge is the sum over the cuts. -/
private theorem charge_cons (c : Cut) (cuts : List Cut) (s : Nat) :
    charge (c :: cuts) s = (if c.odd s then c.amount else 0) + charge cuts s := rfl

/-- The empty syndrome is not charged. -/
theorem charge_zero (cuts : List Cut) : charge cuts 0 = 0 := by
  induction cuts with
  | nil => rfl
  | cons c cuts ih =>
    have : c.odd 0 = false := by simpa using c.odd_xor 0 0
    simp [charge_cons, ih, this]

/-- A cut that charges `s ^^^ t` charges `s` or `t`. -/
theorem charge_xor (cuts : List Cut) (s t : Nat) : charge cuts (s ^^^ t) ≤ charge cuts s + charge cuts t := by
  induction cuts with
  | nil => exact Nat.le_refl 0
  | cons c cuts ih =>
    simp only [charge_cons, Cut.odd_xor]
    cases c.odd s <;> cases c.odd t <;> simp <;> omega

/-- **Weak duality.**  If the cuts charge no edge with more than its weight, no explanation is lighter than its charge. -/
theorem packing_le {G : Graph} {cuts : List Cut} (h : ∀ g ∈ G, charge cuts g.dets ≤ g.w) (x : Choice) :
    charge cuts (G.syndrome x) ≤ G.weight x := by
  induction G generalizing x with
  | nil => exact Nat.le_of_eq (charge_zero cuts)
  | cons g G ih =>
    refine Nat.le_trans (charge_xor cuts _ _) (Nat.add_le_add ?_ (ih (fun k hk => h k (by simp [hk])) _))
    cases x 0
    · exact Nat.le_of_eq (charge_zero cuts)
    · exact h g (by simp)

/-- The choice of the listed edges. -/
def picked (l : List Nat) : Choice := fun i => l.contains i

/-- The guard: the edges explain the syndrome, and the cuts prove that they are within `κ` of optimal. -/
def accepts (G : Graph) (κ s : Nat) (edges : List Nat) (cuts : List Cut) : Bool :=
  G.syndrome (picked edges) == s && G.all (fun g => decide (charge cuts g.dets ≤ g.w))
    && decide (G.weight (picked edges) ≤ charge cuts s + κ)

theorem accepts_best {G : Graph} {κ s : Nat} {edges : List Nat} {cuts : List Cut} (h : accepts G κ s edges cuts = true) :
    G.Best s (picked edges) κ := by
  simp only [accepts, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨hs, hc⟩, hw⟩ := h
  exact ⟨hs, fun y hy => Nat.le_trans hw (Nat.add_le_add_right (hy ▸ packing_le hc y) κ)⟩

/-- Any program `propose` behind a guard, with the decoder `D₀` as the fallback. -/
def guarded (G : Graph) (κ : Nat) (propose : Nat → List Nat × List Cut) (D₀ : Nat → Nat) (s : Nat) : Nat :=
  if accepts G κ s (propose s).1 (propose s).2 then G.observables (picked (propose s).1) else D₀ s

/-- A decoder that meets the contract also meets it with more tolerance. -/
theorem MinWeight.mono {G : Graph} {D : Nat → Nat} {κ₀ κ : Nat} (h : MinWeight G D κ₀) (hκ : κ₀ ≤ κ) :
    MinWeight G D κ := by
  intro s hs
  obtain ⟨x, hx, ho⟩ := h s hs
  exact ⟨x, ⟨hx.1, fun y hy => Nat.le_trans (hx.2 y hy) (Nat.add_le_add_left hκ _)⟩, ho⟩

/-- **The guard rule.**  Whatever `propose` does, the guarded decoder meets the contract. -/
theorem guarded_minWeight {G : Graph} {κ₀ κ : Nat} (hκ : κ₀ ≤ κ) (propose : Nat → List Nat × List Cut) {D₀ : Nat → Nat}
    (h₀ : MinWeight G D₀ κ₀) : MinWeight G (guarded G κ propose D₀) κ := by
  intro s hs
  unfold guarded
  split
  · exact ⟨_, accepts_best ‹_›, rfl⟩
  · exact h₀.mono hκ s hs

/-- The same graph with `m` times the weights. -/
def Graph.scale (m : Nat) (G : Graph) : Graph := G.map fun g => { g with w := m * g.w }

theorem Graph.syndrome_scale (m : Nat) (G : Graph) (x : Choice) : (G.scale m).syndrome x = G.syndrome x := by
  induction G generalizing x with
  | nil => rfl
  | cons g G ih => simp only [scale, List.map_cons, syndrome, Edge.dets] at ih ⊢; rw [ih]

theorem Graph.observables_scale (m : Nat) (G : Graph) (x : Choice) :
    (G.scale m).observables x = G.observables x := by
  induction G generalizing x with
  | nil => rfl
  | cons g G ih => simp only [scale, List.map_cons, observables, Edge.obs] at ih ⊢; rw [ih]

theorem Graph.weight_scale (m : Nat) (G : Graph) (x : Choice) : (G.scale m).weight x = m * G.weight x := by
  induction G generalizing x with
  | nil => rfl
  | cons g G ih =>
    simp only [scale, List.map_cons, weight] at ih ⊢
    rw [ih, Nat.mul_add]
    cases x 0 <;> simp

/-- The contract does not depend on the unit of the weights.  An excess below one unit is no excess. -/
theorem MinWeight.scale_iff {G : Graph} {D : Nat → Nat} {m κ r : Nat} (hr : r < m) :
    MinWeight (G.scale m) D (m * κ + r) ↔ MinWeight G D κ := by
  have weights (a b : Nat) : m * a ≤ m * b + (m * κ + r) ↔ a ≤ b + κ := by
    constructor
    · intro h
      have : m * a < m * (b + κ + 1) := by simp only [Nat.mul_add, Nat.mul_one]; omega
      exact Nat.le_of_lt_succ (Nat.lt_of_mul_lt_mul_left this)
    · intro h
      have := Nat.mul_le_mul_left m h
      rw [Nat.mul_add] at this
      omega
  simp only [MinWeight, Graph.Best, Graph.syndrome_scale, Graph.observables_scale, Graph.weight_scale, weights]

/-- **The guard rule with fractions.**  The amounts of the cuts may be multiples of `1 / m`: measured in this unit, an
answer is accepted if it is less than one full unit of weight above what the tolerance allows. -/
theorem guarded_minWeight_scale {G : Graph} {κ₀ κ m : Nat} (hm : 0 < m) (hκ : κ₀ ≤ κ)
    (propose : Nat → List Nat × List Cut) {D₀ : Nat → Nat} (h₀ : MinWeight G D₀ κ₀) :
    MinWeight G (guarded (G.scale m) (m * κ + (m - 1)) propose D₀) κ := by
  have hr : m - 1 < m := Nat.sub_lt hm Nat.one_pos
  exact (MinWeight.scale_iff hr).1 (guarded_minWeight (Nat.le_refl _) propose ((MinWeight.scale_iff hr).2 (h₀.mono hκ)))

/-- The same without a tolerance. -/
theorem guarded_minWeight_unit {G : Graph} {m : Nat} (hm : 0 < m) (propose : Nat → List Nat × List Cut) {D₀ : Nat → Nat}
    (h₀ : MinWeight G D₀) : MinWeight G (guarded (G.scale m) (m - 1) propose D₀) := by
  have h := guarded_minWeight_scale hm (Nat.le_refl 0) propose h₀
  rwa [Nat.mul_zero, Nat.zero_add] at h

end DecoderProof
