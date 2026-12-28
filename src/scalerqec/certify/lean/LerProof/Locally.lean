import LerProof.Interval
import LerProof.Rules
/-!
# A factor that holds at every place

`Spec.approx` compares the weight of a whole correction with the minimum.  This is enough if there are few faults: a decoder
within the factor `a / b` is right if the faults weigh less than the share `b / (a + b)` of every logical operator
(`approx_right`).  But in a large code many faults happen, far away from each other.  Then the minimum is large, a factor
leaves much slack, and a decoder may spend all of it at one place and be wrong there.  The same is true of a tolerance.

`Spec.locally` compares weights at every place.  A *cycle* is a set of edges that flips no detector.  Of each cycle, the
correction contains at most `a / b` times the weight that it leaves out, so nowhere an exchange of edges saves more than this
factor.  This demand lies between the matching contract and `approx` (`cheapest_refines_locally`, `locally_refines_approx`),
and for the factor one it is the matching contract (`locally_one`).

Now it does not matter what happens elsewhere.  Whenever a decoder with this contract errs, the faults contain the share
`b / (a + b)` of the weight of some irreducible logical operator (`locally_share`).  For the matching contract the share is
one half (`MinWeight.half`), and for the factor 3/2 it is 2/5.  So the upper end of the interval is at most the probability
of this event, for codes of every size (`locally_high`).
-/
namespace LerProof
open DecoderProof

open DecoderProof.Graph in
/-- Two sets of edges that flip the same detectors but not the same observables differ on an irreducible logical operator:
each of its edges is in exactly one of the two sets. -/
theorem _root_.DecoderProof.Graph.exists_between {G : Graph} {x y : Choice} (same : G.syndrome x = G.syndrome y)
    (ne : G.observables x ≠ G.observables y) : ∃ z, G.Logical z ∧ ∀ i, z i = true → x i = !y i := by
  have cut (ds : List Nat) (hd : ds.length = G.length) :
      pick ds (fun i => decide (i < G.length) && (x i ^^ y i)) = pick ds x ^^^ pick ds y := by
    rw [← pick_xor]; exact pick_congr fun i hi => by simp [hd ▸ hi]
  obtain ⟨z, hz, part⟩ := Graph.exists_logical (G := G) (x := fun i => decide (i < G.length) && (x i ^^ y i))
    (fun i h => by simp at h; exact h.1)
    (by rw [Graph.syndrome_eq, cut _ (by simp), ← Graph.syndrome_eq, ← Graph.syndrome_eq, same, Nat.xor_self])
    (by
      rw [Graph.observables_eq, cut _ (by simp), ← Graph.observables_eq, ← Graph.observables_eq]
      exact fun h => ne (by rw [← Nat.xor_zero (G.observables x), ← Nat.xor_self (G.observables y), ← Nat.xor_assoc, h,
        Nat.zero_xor]))
  refine ⟨z, hz, fun i h => ?_⟩
  have := part i h
  cases hx : x i <;> cases hy : y i <;> simp_all

open DecoderProof.Graph in
/-- Weigh the edges in `x` and the others separately. -/
theorem _root_.DecoderProof.Graph.weight_split (G : Graph) (y x : Choice) :
    G.weight y = G.weight (fun i => y i && x i) + G.weight fun i => y i && !x i := by
  induction G generalizing x y with
  | nil => rfl
  | cons g G ih =>
    have := ih (fun i => y (i + 1)) fun i => x (i + 1)
    simp only [Graph.weight]
    by_cases hy : y 0 = true <;> by_cases hx : x 0 = true <;> simp [hx, hy] <;> omega

open DecoderProof.Graph in
/-- A part of a set of edges weighs no more than the whole set. -/
theorem _root_.DecoderProof.Graph.weight_mono (G : Graph) {x y : Choice} (h : ∀ i, x i = true → y i = true) : G.weight x ≤ G.weight y := by
  have := G.weight_split y x
  rw [show (fun i => y i && x i) = x from funext fun i => by have := h i; cases hx : x i <;> simp_all] at this
  omega

namespace Spec
variable {G : Graph} {a b : Nat} {D : Nat → Nat} {lo hi : Rat}

/-- **How many faults a factor allows.**  A decoder within the factor `a / b` is right if the edges `y` that have occurred
weigh less than the share `b / (a + b)` of every irreducible logical operator. -/
theorem approx_right (hD : (approx G a b).Kept D) {y : Choice}
    (few : ∀ z, G.Logical z → (a + b) * G.weight y < b * G.weight z) : D (G.syndrome y) = G.observables y := by
  refine Classical.byContradiction fun err => ?_
  obtain ⟨x, ⟨hx, light⟩, ho⟩ := hD _ ⟨y, rfl⟩
  obtain ⟨z, hz, other⟩ := Graph.exists_between hx (ho ▸ err)
  have mine := G.weight_mono (x := fun i => z i && x i) (y := x) fun i h => (Bool.and_eq_true_iff.1 h).2
  have theirs := G.weight_mono (x := fun i => z i && !x i) (y := y) fun i h => by
    have := other i (Bool.and_eq_true_iff.1 h).1; simp_all
  have := Nat.mul_le_mul_left b (Nat.add_le_add mine theirs)
  rw [← G.weight_split z x, Nat.mul_add] at this
  have := light y rfl
  have := few z hz
  rw [Nat.add_mul] at this
  omega

/-- The observables of an explanation that is within the factor `a / b` at every place: of each set of edges that flips no
detector, it contains at most `a / b` times the weight that it leaves out. -/
def locally (G : Graph) (a b : Nat) : Spec := fun s l => (∃ x, G.syndrome x = s) →
  ∃ x, (G.syndrome x = s ∧ ∀ z, G.syndrome z = 0 →
    b * G.weight (fun i => z i && x i) ≤ a * G.weight fun i => z i && !x i) ∧ G.observables x = l

/-- Lightest explanations are within every factor of at least one, at every place. -/
theorem cheapest_refines_locally (h : b ≤ a) : (cheapest G).Refines (locally G a b) := fun _ _ q hs =>
  let ⟨x, hx, e⟩ := q hs; ⟨x, ⟨hx.1, fun _ hz => Nat.mul_le_mul h (hx.exchange hz)⟩, e⟩

/-- What is within a factor at every place is so as a whole. -/
theorem locally_refines_approx (h : b ≤ a) : (locally G a b).Refines (approx G a b) := fun _ _ q hs => by
  obtain ⟨x, ⟨hx, light⟩, e⟩ := q hs
  refine ⟨x, ⟨hx, fun y hy => ?_⟩, e⟩
  -- `x` and `y` differ by a cycle, so what `x` has and `y` has not weighs little compared with the opposite
  have cycle := light (fun i => x i ^^ y i) (by rw [Graph.syndrome_xor, hx, hy, Nat.xor_self])
  rw [show (fun i => (x i ^^ y i) && x i) = fun i => x i && !y i from funext fun i => by cases x i <;> cases y i <;> rfl,
    show (fun i => (x i ^^ y i) && !x i) = fun i => y i && !x i from funext fun i => by cases x i <;> cases y i <;> rfl]
    at cycle
  rw [G.weight_split x y, G.weight_split y x, show (fun i => y i && x i) = fun i => x i && y i from
    funext fun i => Bool.and_comm .., Nat.mul_add, Nat.mul_add]
  exact Nat.add_le_add (Nat.mul_le_mul_right _ h) cycle

/-- Without slack this is the matching contract. -/
theorem locally_one {s l : Nat} : locally G 1 1 s l ↔ cheapest G 0 s l :=
  ⟨fun q hs => by
    obtain ⟨x, ⟨hx, light⟩, e⟩ := locally_refines_approx (Nat.le_refl 1) s l q hs
    exact ⟨x, ⟨hx, fun y hy => by have := light y hy; omega⟩, e⟩,
  cheapest_refines_locally (Nat.le_refl 1) s l⟩

/-- Some decoder keeps the contract. -/
theorem locally_total (h : b ≤ a) : (locally G a b).Total := fun s =>
  let ⟨l, hl⟩ := cheapest_total G 0 s; ⟨l, cheapest_refines_locally h s l hl⟩

/-- **The share of a logical operator.**  If a decoder that is within the factor `a / b` at every place errs when the edges
`y` have occurred, then these edges contain the share `b / (a + b)` of some irreducible logical operator `z`. -/
theorem locally_share (hD : (locally G a b).Kept D) {y : Choice} (err : D (G.syndrome y) ≠ G.observables y) :
    ∃ z, G.Logical z ∧ b * G.weight (fun i => z i && !y i) ≤ a * G.weight fun i => z i && y i := by
  obtain ⟨x, ⟨hx, light⟩, ho⟩ := hD _ ⟨y, rfl⟩
  obtain ⟨z, hz, other⟩ := Graph.exists_between hx (ho ▸ err)
  have := light z hz.closed
  rw [show (fun i => z i && x i) = fun i => z i && !y i from funext fun i => by cases h : z i <;> simp [other, h],
    show (fun i => z i && !x i) = fun i => z i && y i from funext fun i => by cases h : z i <;> simp [other, h]] at this
  exact ⟨z, hz, this⟩

/-- **The interval for codes of every size.**  If the mechanisms of an error model are the edges of the graph, then the upper
end is at most the probability that the share `b / (a + b)` of some irreducible logical operator has occurred. -/
theorem locally_high {M : Dem} (hM : M.Proper) (same : M.mechs.map (·.dets) = G.map (·.dets) ∧
    M.mechs.map (·.obs) = G.map (·.obs)) (r : Range (expect M.den M.mechs) (locally G a b) lo hi) :
    hi ≤ Pr M.probs fun y => ∃ z, G.Logical z ∧
      b * G.weight (fun i => z i && !y i) ≤ a * G.weight fun i => z i && y i :=
  r.ge_iff.2 fun {D} hD => by
    change ler M D ≤ _
    rw [ler_eq]
    exact Pr_mono hM.law fun y err => locally_share hD (by
      rw [Graph.syndrome_eq, Graph.observables_eq, ← same.1, ← same.2]; exact err)

/-- The same share for circuits.  Their noise consists of symptoms, and `parts` says of which edges each symptom is made. -/
theorem _root_.LerProof.Made.share {parts dets obs : List Nat} (h : Made G parts dets obs) (hD : (locally G a b).Kept D)
    {y : Choice} (err : D (pick dets y) ≠ pick obs y) :
    ∃ z, G.Logical z ∧ b * G.weight (fun i => z i && !(pick parts y).testBit i)
      ≤ a * G.weight fun i => z i && (pick parts y).testBit i :=
  locally_share hD (by rwa [← h.syndrome, ← h.observables])

end Spec
end LerProof
