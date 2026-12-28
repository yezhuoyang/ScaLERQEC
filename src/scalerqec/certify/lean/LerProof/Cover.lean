import LerProof.Union
import LerProof.Sums
/-!
# Union bounds that know the noise

`ler_le_union` charges each half of a logical operator the largest price of all symptoms, to the power of its size.  With
unequal error rates this is far from what the halves cost.  Here each set of symptoms is charged the product of its own
prices, and the weights of the decoder may follow the noise.

* `covers wt F θ`: sets of entries of the list `F` such that every choice whose entries in `F` weigh at least `θ` contains one
  of them (`exists_cover`).  With weights that are all one these are the parts with `θ` entries (`covers_one`).
* `Graph.Listed`: a list that has all irreducible logical operators with `w` edges.
* `Graph.Costs`: what the logical operators with `w` edges cost in a union bound.  A complete list gives the cost with the own
  prices of the symptoms (`Costs.of_listed`), a count gives the cost with the largest price (`Costs.of_atMost`).
* `ler_le_costs`: the logical error rate is at most the sum of these costs up to a size `top`, plus a tail.
* `ler_le_union_prices`: edges of the same weight.  The operators up to the size `W` are listed and pay their own prices, those
  up to the size `top` are counted and pay the largest price.
* `ler_le_cover`: any weights.  A decoder that returns an explanation of least weight, up to `κ`, fails only if the symptoms
  that occurred weigh at least `⌈(weight F - κ) / 2⌉` inside some irreducible logical operator `F`.

Nothing here is evaluated by the kernel; `Listed` has the checks.
-/
namespace LerProof
open DecoderProof

open DecoderProof.Graph in
/-- The weight of the edge number `i`. -/
def _root_.DecoderProof.Graph.weightAt (G : Graph) (i : Nat) : Nat := (G.map (·.w)).getD i 0

/-- Sets of entries of `F` of which each choice with a weight of at least `θ` inside `F` contains one: go along the list
until the chosen entries weigh `θ`. -/
def covers (wt : Nat → Nat) : List Nat → Nat → List (List Nat)
  | _, 0 => [[]]
  | [], _ + 1 => []
  | i :: F, θ + 1 => (covers wt F (θ + 1 - wt i)).map (i :: ·) ++ covers wt F (θ + 1)

theorem mem_covers {wt : Nat → Nat} {F P : List Nat} {θ : Nat} (h : P ∈ covers wt F θ) : P.Sublist F := by
  induction F generalizing θ P with
  | nil => cases θ with
    | zero => simp [covers] at h; subst h; simp
    | succ θ => simp [covers] at h
  | cons i F ih => cases θ with
    | zero => simp [covers] at h; subst h; simp
    | succ θ =>
      rw [covers, List.mem_append, List.mem_map] at h
      rcases h with ⟨P, hP, rfl⟩ | h
      · exact (ih hP).cons_cons i
      · exact (ih h).cons i

/-- Only the weights of the entries matter. -/
theorem covers_congr {wt wt' : Nat → Nat} {F : List Nat} (h : ∀ i ∈ F, wt i = wt' i) (θ : Nat) :
    covers wt F θ = covers wt' F θ := by
  induction F generalizing θ with
  | nil => cases θ <;> rfl
  | cons i F ih => cases θ with
    | zero => rfl
    | succ θ => rw [covers, covers, h i (by simp), ih fun j hj => h j (by simp [hj]), ih fun j hj => h j (by simp [hj])]

/-- With the weight one for each entry, these are the parts with `θ` entries. -/
theorem covers_one (F : List Nat) (θ : Nat) : covers (fun _ => 1) F θ = parts F θ := by
  induction F generalizing θ with
  | nil => cases θ <;> rfl
  | cons i F ih => cases θ with
    | zero => rfl
    | succ θ => rw [covers, parts, Nat.add_sub_cancel, ih, ih]

/-- The weight of the entries of `F` that `y` chooses. -/
def chosenWeight (wt : Nat → Nat) (y : Choice) (F : List Nat) : Nat := (F.map fun i => if y i then wt i else 0).sum

/-- A choice that is heavy enough inside `F` contains one of the sets. -/
theorem exists_cover {wt : Nat → Nat} {F : List Nat} {y : Choice} {θ : Nat} (h : θ ≤ chosenWeight wt y F) :
    ∃ P ∈ covers wt F θ, ∀ i ∈ P, y i = true := by
  induction F generalizing θ with
  | nil =>
    obtain rfl : θ = 0 := by simpa [chosenWeight] using h
    exact ⟨[], by simp [covers], by simp⟩
  | cons i F ih => cases θ with
    | zero => exact ⟨[], by simp [covers], by simp⟩
    | succ θ =>
      by_cases hi : y i = true
      · obtain ⟨P, hP, all⟩ := ih (θ := θ + 1 - wt i) (by
          simp only [chosenWeight, List.map_cons, List.sum_cons, hi, if_true] at h ⊢; omega)
        exact ⟨i :: P, List.mem_append_left _ (List.mem_map_of_mem hP), by simpa [hi] using all⟩
      · obtain ⟨P, hP, all⟩ := ih (θ := θ + 1) (by
          simp only [chosenWeight, List.map_cons, List.sum_cons, hi] at h ⊢; simpa using h)
        exact ⟨P, List.mem_append_right _ hP, all⟩

/-! ## Weights of lists of edges -/

end LerProof
namespace DecoderProof.Graph
open LerProof

/-- The weight of the edges of a list that are chosen. -/
theorem weight_picked (G : Graph) {F : List Nat} (nodup : F.Nodup) (inside : ∀ i ∈ F, i < G.length) (y : Choice) :
    G.weight (fun i => picked F i && y i) = chosenWeight G.weightAt y F := by
  have at_ (i : Nat) (hi : i < G.length) : G[i].w = G.weightAt i := by
    rw [weightAt, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem hi]; rfl
  rw [weight_eq (c := fun i => if (flips F).testBit i then (if y i then G.weightAt i else 0) else 0) fun i hi => by
    rw [testBit_flips nodup, at_ i hi]
    by_cases hF : i ∈ F <;> cases hy : y i <;> simp [picked, hF]]
  exact tot_flips nodup inside _

/-- The chosen edges of a list and the others. -/
theorem weight_parts (G : Graph) (z y : Choice) :
    G.weight z = G.weight (fun i => z i && y i) + G.weight fun i => z i && !y i := by
  induction G generalizing z y with
  | nil => rfl
  | cons g G ih =>
    simp only [weight]
    rw [ih (fun i => z (i + 1)) fun i => y (i + 1)]
    by_cases hz : z 0 = true <;> by_cases hy : y 0 = true <;> simp [hz, hy] <;> omega

/-- **A list of all irreducible logical operators with `w` edges.**  It may have other sets of edges too. -/
def Listed (G : Graph) (w : Nat) (𝓛 : List (List Nat)) : Prop :=
  (∀ F ∈ 𝓛, F.Nodup ∧ ∀ i ∈ F, i < G.length) ∧ ∀ z, G.Logical z → G.size z = w → ∃ F ∈ 𝓛, z = picked F

/-- Graphs whose edges flip the same detectors and observables have the same logical operators, whatever the weights. -/
theorem Listed.alike {G G' : Graph} (h : G'.map (·.dets) = G.map (·.dets) ∧ G'.map (·.obs) = G.map (·.obs)) {w : Nat}
    {𝓛 : List (List Nat)} (listed : G.Listed w 𝓛) : G'.Listed w 𝓛 := by
  have len : G'.length = G.length := by simpa using congrArg List.length h.1
  have syn (x : Choice) : G'.syndrome x = G.syndrome x := by rw [syndrome_eq, syndrome_eq, h.1]
  have obs (x : Choice) : G'.observables x = G.observables x := by rw [observables_eq, observables_eq, h.2]
  refine ⟨fun F hF => ⟨(listed.1 F hF).1, len ▸ (listed.1 F hF).2⟩, fun z hz size => listed.2 z ?_ ?_⟩
  · exact ⟨fun i hi => len ▸ hz.inside i hi, syn z ▸ hz.closed, obs z ▸ hz.flips,
      fun y part hy => hz.small y part ((syn y).trans hy)⟩
  · rw [← size, Graph.size, Graph.size, len]

/-- The same graph with other weights: the edge number `i` gets the weight number `i` of the list. -/
def reweigh (G : Graph) (ws : List Nat) : Graph := List.zipWith (fun g x => { g with w := x }) G ws

/-- Other weights do not change what the edges flip. -/
theorem reweigh_alike {G : Graph} {ws : List Nat} (len : ws.length = G.length) :
    (G.reweigh ws).map (·.dets) = G.map (·.dets) ∧ (G.reweigh ws).map (·.obs) = G.map (·.obs) := by
  induction G generalizing ws with
  | nil => exact ⟨rfl, rfl⟩
  | cons g G ih =>
    cases ws with
    | nil => cases len
    | cons x ws =>
      obtain ⟨d, o⟩ := ih (ws := ws) (by simpa using len)
      exact ⟨congrArg (g.dets :: ·) d, congrArg (g.obs :: ·) o⟩

/-- **What the logical operators with `w` edges cost.**  A decoder with the tolerance `κ` can fail by such an operator only if
all symptoms of one of the sets in a list have occurred, and the products of the prices of these sets add up to at most `B`.
-/
def Costs (G : Graph) (κ : Nat) (price : Nat → Rat) (w : Nat) (B : Rat) : Prop :=
  ∃ 𝓟 : List (List Nat), rsum 𝓟 (wgt price) ≤ B ∧ (∀ P ∈ 𝓟, P.Nodup) ∧
    ∀ (z y : Choice), G.Logical z → G.size z = w → G.weight (fun i => z i && !y i) ≤ G.weight (fun i => z i && y i) + κ →
      ∃ P ∈ 𝓟, ∀ i ∈ P, y i = true

/-- The least weight inside the operator `F` with which a decoder with the tolerance `κ` can fail by it. -/
def need (G : Graph) (κ : Nat) (F : List Nat) : Nat := ((F.map G.weightAt).sum - κ + 1) / 2

/-- The cost of a list of operators, each with the own prices of its symptoms. -/
def cost (G : Graph) (κ : Nat) (price : Nat → Rat) (𝓛 : List (List Nat)) : Rat :=
  rsum (𝓛.flatMap fun F => covers G.weightAt F (G.need κ F)) (wgt price)

/-- **Own prices.**  If all logical operators with `w` edges are listed, they cost what their heavy parts cost. -/
theorem Costs.of_listed {G : Graph} {w : Nat} {𝓛 : List (List Nat)} (listed : G.Listed w 𝓛) (κ : Nat) (price : Nat → Rat) :
    G.Costs κ price w (G.cost κ price 𝓛) := by
  refine ⟨_, Rat.le_refl, fun P hP => ?_, fun z y hz size half => ?_⟩
  · obtain ⟨F, hF, hP⟩ := List.mem_flatMap.1 hP
    exact (listed.1 F hF).1.sublist (mem_covers hP)
  · obtain ⟨F, hF, rfl⟩ := listed.2 z hz size
    obtain ⟨nodup, inside⟩ := listed.1 F hF
    have split := G.weight_parts (picked F) y
    have whole : G.weight (picked F) = (F.map G.weightAt).sum := by
      have := G.weight_picked nodup inside fun _ => true
      simp only [Bool.and_true, chosenWeight, if_true] at this
      exact this
    have chosen := G.weight_picked nodup inside y
    obtain ⟨P, hP, all⟩ := exists_cover (wt := G.weightAt) (F := F) (y := y) (θ := G.need κ F) (by
      rw [need, ← chosen, ← whole]; omega)
    exact ⟨P, List.mem_flatMap.2 ⟨F, hF, hP⟩, all⟩

/-- **The largest price.**  If the logical operators with `w` edges are only counted, and all edges have the same weight,
each half of an operator pays the largest price for each of its symptoms. -/
theorem Costs.of_atMost {G : Graph} {c κ : Nat} (weight : ∀ g ∈ G, g.w = c) (hκ : κ < c) {price : Nat → Rat}
    (h₀ : ∀ i, 0 ≤ price i) {q : Rat} (hq₀ : 0 ≤ q) (hq : ∀ i < G.length, price i ≤ q) {w N : Nat} (count : G.AtMost w N) :
    G.Costs κ price w (((N * choose w ((w + 1) / 2) : Nat) : Rat) * q ^ ((w + 1) / 2)) := by
  obtain ⟨𝓛, few, ok, all⟩ := count
  let inside := 𝓛.filter fun F => F.all fun i => decide (i < G.length)
  have mem {F : List Nat} (h : F ∈ inside) : F ∈ 𝓛 ∧ ∀ i ∈ F, i < G.length := by simpa [inside] using h
  refine ⟨inside.flatMap fun F => parts F ((w + 1) / 2), ?_, fun P hP => ?_, fun z y hz size half => ?_⟩
  · exact halves_le h₀ hq₀ (Nat.le_trans (List.length_filter_le _ _) few) fun F hF =>
      ⟨(ok F (mem hF).1).2, fun i hi => hq i ((mem hF).2 i hi)⟩
  · obtain ⟨F, hF, hP⟩ := List.mem_flatMap.1 hP
    exact (ok F (mem hF).1).1.sublist (mem_parts hP).1
  · have half := half_size weight hκ half
    obtain ⟨F, hF, e⟩ := all z hz size
    have both : (fun i => z i && y i) = picked (F.filter y) := funext fun i => by
      rw [e, Bool.eq_iff_iff]; simp [picked]
    rw [both, size] at half
    obtain ⟨P, hP, chosen⟩ := exists_part (Nat.le_trans half (tot_picked_le _ _))
    refine ⟨P, List.mem_flatMap.2 ⟨F, ?_, hP⟩, chosen⟩
    have : ∀ i ∈ F, i < G.length := fun i hi => hz.inside i (by rw [e]; simpa [picked] using hi)
    simpa [inside, hF] using this

end DecoderProof.Graph
namespace LerProof
open DecoderProof

/-! ## The bounds -/

/-- **Union bound from the costs of the logical operators of each size.**  The operators with more than `top` edges are
covered by `K` symptoms that occur together, whichever they are. -/
theorem ler_le_costs {C : Circuit} {dets obs : List Nat} {price : Nat → Rat} (noise : Symptoms C dets obs price) {G : Graph}
    (same : dets = G.map (·.dets) ∧ obs = G.map (·.obs)) {κ : Nat} {T : Rat} (hT : rsum (List.range G.length) price ≤ T)
    {top K : Nat} {B : Nat → Rat} (costs : ∀ w ≤ top, G.Costs κ price w (B w))
    (tail : ∀ (z y : Choice), G.Logical z → top < G.size z →
      G.weight (fun i => z i && !y i) ≤ G.weight (fun i => z i && y i) + κ → K ≤ G.size fun i => z i && y i)
    {D : Nat → Nat} (hD : MinWeight G D κ) : C.ler D ≤ rsum (List.range (top + 1)) B + power T K := by
  obtain ⟨𝓟, h𝓟⟩ := Classical.axiomOfChoice (r := fun w 𝓟 => w ≤ top →
    rsum (𝓟 : List (List Nat)) (wgt price) ≤ B w ∧ (∀ P ∈ 𝓟, P.Nodup) ∧
      ∀ (z y : Choice), G.Logical z → G.size z = w → G.weight (fun i => z i && !y i) ≤ G.weight (fun i => z i && y i) + κ →
        ∃ P ∈ 𝓟, ∀ i ∈ P, y i = true) fun w => by
      by_cases hw : w ≤ top
      · obtain ⟨𝓟, h⟩ := costs w hw; exact ⟨𝓟, fun _ => h⟩
      · exact ⟨[], fun h => absurd h hw⟩
  let sets := (List.range (top + 1)).flatMap 𝓟
  rw [noise.ler_eq D]
  refine Rat.le_trans (noise.mono (B := fun y => (∃ P ∈ sets, P.Nodup ∧ ∀ i ∈ P, y i = true) ∨
    ∃ F ∈ subsets G.length K, ∀ i ∈ F, y i = true) fun y err => ?_) (Rat.le_trans (noise.either _ _) ?_)
  · obtain ⟨z, hz, half⟩ := hD.half_same same err
    by_cases hw : G.size z ≤ top
    · obtain ⟨P, hP, chosen⟩ := (h𝓟 _ hw).2.2 z y hz rfl half
      exact .inl ⟨P, List.mem_flatMap.2 ⟨G.size z, List.mem_range.2 (by omega), hP⟩, (h𝓟 _ hw).2.1 P hP, chosen⟩
    · refine .inr (exists_subset (Nat.le_trans (tail z y hz (by omega) half) (tot_mono fun i _ => ?_)))
      cases h : z i <;> simp [h]
  · have few := noise.cover sets (A := fun y => ∃ P ∈ sets, P.Nodup ∧ ∀ i ∈ P, y i = true) fun _ h => h
    have many := noise.many G.length K
    have price0 := noise.price_nonneg
    have := power_mono (rsum_nonneg fun i _ => price0 i) hT K
    have : rsum sets (wgt price) ≤ rsum (List.range (top + 1)) B := by
      rw [rsum_flatMap]
      exact rsum_le fun w hw => (h𝓟 w (by have := List.mem_range.1 hw; omega)).1
    grind

/-- A sum whose terms vanish above `W`. -/
private theorem rsum_upto {W top : Nat} (h : W ≤ top) (f : Nat → Rat) :
    rsum (List.range (top + 1)) (fun w => if w ≤ W then f w else 0) = rsum (List.range (W + 1)) f := by
  induction h with
  | refl => exact rsum_congr fun w hw => if_pos (by have := List.mem_range.1 hw; omega)
  | @step top h ih =>
    rw [List.range_succ, rsum_append, ih, rsum_cons, rsum_nil, if_neg (Nat.not_le.2 (Nat.lt_succ_of_le h)), Rat.add_zero,
      Rat.add_zero]

/-- **Union bound with own prices.**  All edges have the same weight, and the tolerance `κ` of the decoder is less than that.
The logical operators with at most `W` edges are listed, and each of their halves is charged the product of the prices of its
own symptoms.  The operators with more than `W` and at most `top` edges are counted, and their halves are charged the largest
price `q`. -/
theorem ler_le_union_prices {C : Circuit} {dets obs : List Nat} {price : Nat → Rat} (noise : Symptoms C dets obs price)
    {G : Graph} (same : dets = G.map (·.dets) ∧ obs = G.map (·.obs)) {c κ : Nat} (weight : ∀ g ∈ G, g.w = c) (hκ : κ < c)
    {q T : Rat} (h₀ : 0 ≤ q) (hq : ∀ i < G.length, price i ≤ q) (hT : rsum (List.range G.length) price ≤ T) {W top : Nat}
    (hW : W ≤ top) {𝓛 : Nat → List (List Nat)} (listed : ∀ w ≤ W, G.Listed w (𝓛 w)) {N : Nat → Nat}
    (count : ∀ w ≤ top, G.AtMost w (N w)) {D : Nat → Nat} (hD : MinWeight G D κ) :
    C.ler D ≤ rsum (List.range (W + 1)) (fun w => rsum ((𝓛 w).flatMap fun F => parts F ((w + 1) / 2)) (wgt price))
      + unionBound q T top fun w => if w ≤ W then 0 else N w := by
  have price0 := noise.price_nonneg
  -- the listed operators: at least half of the edges
  have own (w : Nat) (hw : w ≤ W) :
      G.Costs κ price w (rsum ((𝓛 w).flatMap fun F => parts F ((w + 1) / 2)) (wgt price)) := by
    obtain ⟨ok, all⟩ := listed w hw
    refine ⟨_, Rat.le_refl, fun P hP => ?_, fun z y hz size half => ?_⟩
    · obtain ⟨F, hF, hP⟩ := List.mem_flatMap.1 hP
      exact (ok F hF).1.sublist (mem_parts hP).1
    · have half := half_size weight hκ half
      obtain ⟨F, hF, e⟩ := all z hz size
      have both : (fun i => z i && y i) = picked (F.filter y) := funext fun i => by
        rw [e, Bool.eq_iff_iff]; simp [picked]
      rw [both, size] at half
      obtain ⟨P, hP, chosen⟩ := exists_part (Nat.le_trans half (tot_picked_le _ _))
      exact ⟨P, List.mem_flatMap.2 ⟨F, hF, hP⟩, chosen⟩
  have bound := ler_le_costs noise same hT (top := top) (K := (top + 2) / 2)
    (B := fun w => if w ≤ W then rsum ((𝓛 w).flatMap fun F => parts F ((w + 1) / 2)) (wgt price)
      else ((N w * choose w ((w + 1) / 2) : Nat) : Rat) * q ^ ((w + 1) / 2))
    (fun w hw => by
      by_cases small : w ≤ W
      · rw [if_pos small]; exact own w small
      · rw [if_neg small]; exact Graph.Costs.of_atMost weight hκ price0 h₀ hq (count w hw))
    (fun z y _ large half => by have := half_size weight hκ half; omega) hD
  suffices e : rsum (List.range (top + 1)) (fun w => if w ≤ W then
      rsum ((𝓛 w).flatMap fun F => parts F ((w + 1) / 2)) (wgt price)
        else ((N w * choose w ((w + 1) / 2) : Nat) : Rat) * q ^ ((w + 1) / 2)) =
      rsum (List.range (W + 1)) (fun w => rsum ((𝓛 w).flatMap fun F => parts F ((w + 1) / 2)) (wgt price)) +
        rsum (List.range (top + 1)) (fun w => (((if w ≤ W then 0 else N w) * choose w ((w + 1) / 2) : Nat) : Rat)
          * q ^ ((w + 1) / 2)) by
    rw [e] at bound
    rw [unionBound, ← Rat.add_assoc]
    exact bound
  rw [← rsum_upto hW, ← rsum_add]
  refine rsum_congr fun w _ => ?_
  by_cases small : w ≤ W
  · simp [small, Rat.zero_mul, Rat.add_zero]
  · simp [small, Rat.zero_add]

/-- **Union bound for weights that follow the noise.**  The decoder returns an explanation of least weight, up to `κ`, for
any weights.  The logical operators with at most `W` edges are listed.  Each of them is charged for the sets of its symptoms
that weigh at least `⌈(weight - κ) / 2⌉` (`Graph.cost`), with the own prices of the symptoms.  A larger operator is covered by
`K` symptoms that occur together: the weights lie between `lo` and `hi`. -/
theorem ler_le_cover {C : Circuit} {dets obs : List Nat} {price : Nat → Rat} (noise : Symptoms C dets obs price) {G : Graph}
    (same : dets = G.map (·.dets) ∧ obs = G.map (·.obs)) {κ : Nat} {T : Rat} (hT : rsum (List.range G.length) price ≤ T)
    {W : Nat} {𝓛 : Nat → List (List Nat)} (listed : ∀ w ≤ W, G.Listed w (𝓛 w)) {lo hi K : Nat}
    (between : ∀ g ∈ G, lo ≤ g.w ∧ g.w ≤ hi) (hK : 2 * (hi * K) + κ < lo * (W + 1) + 2 * hi) {D : Nat → Nat}
    (hD : MinWeight G D κ) :
    C.ler D ≤ rsum (List.range (W + 1)) (fun w => G.cost κ price (𝓛 w)) + power T K := by
  refine ler_le_costs noise same hT (fun w hw => Graph.Costs.of_listed (listed w hw) κ price) (fun z y hz large half => ?_) hD
  -- the weight of a choice lies between `lo` and `hi` times its size
  have bounds (x : Choice) : lo * G.size x ≤ G.weight x ∧ G.weight x ≤ hi * G.size x := by
    have e : G.weight x = tot G.length fun i => if x i then G.weightAt i else 0 :=
      Graph.weight_eq fun i hi => by
        rw [Graph.weightAt, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem hi]; rfl
    have at_ (i : Nat) (h : i < G.length) : lo ≤ G.weightAt i ∧ G.weightAt i ≤ hi := by
      rw [Graph.weightAt, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem h]
      exact between _ (List.getElem_mem h)
    rw [e, Graph.size, ← tot_scale, ← tot_scale]
    exact ⟨tot_mono fun i h => by cases x i <;> simp [(at_ i h).1], tot_mono fun i h => by cases x i <;> simp [(at_ i h).2]⟩
  have split := G.weight_parts z y
  have light := (bounds z).1
  have heavy := (bounds fun i => z i && y i).2
  have more : lo * (W + 1) ≤ lo * G.size z := Nat.mul_le_mul_left lo large
  refine Nat.le_of_not_lt fun lt => ?_
  have : hi * (G.size (fun i => z i && y i) + 1) ≤ hi * K := Nat.mul_le_mul_left hi lt
  rw [Nat.mul_add, Nat.mul_one] at this
  omega

end LerProof
