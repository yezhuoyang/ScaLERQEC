import LogicalQ.StepsSum
import LerProof.SyndromesNear
/-!
# Both ends for every decoder that is close to a lightest set

A decoder with rounded weights, or with another order of ties, does not always take a lightest set of edges for the exact weights `ln((1 − P)/P)`.  This page has both ends for every
decoder whose set is at most `δ` heavier, and `Blossom` is one of them:

    { s = ∂T }  c ← D(s)  { c = L(C) }          for a set C with ∂C = ∂T that is at most δ heavier than any other one
    low ≤ ℙ[ L(C) ≠ L(T) for every such C ]
    ℙ[ L(C) ≠ L(T) for some such C ] ≤ high
    ─────────────────────────────────────────────────────
    low ≤ ℙ[ c ≠ L ] ≤ high

The kernel adds up with whole numbers for the weights, `S·ln((1 − P)/P)` rounded.  The error of rounding is at most 1/2 for each edge of a set, and as many edges as there are detectors are
enough, so it allows for `S·δ` and one more for each detector.
-/
namespace LogicalQ
open DecoderProof (Graph)
open Noise
variable {n : ℕ}

/-- The same edges with these weights -/
def refined (G : Graph) (l : List ℕ) : Graph := (G.zip l).map fun x => { x.1 with w := x.2 }

theorem refined_syndrome : ∀ {G : Graph} {l : List ℕ}, G.length = l.length → ∀ x, (refined G l).syndrome x = G.syndrome x
  | [], [], _, _ => rfl
  | g :: G, a :: l, h, x => by
    show (if x 0 then g.dets else 0) ^^^ (refined G l).syndrome _ = (if x 0 then g.dets else 0) ^^^ Graph.syndrome G _
    rw [refined_syndrome (by simpa using h)]
theorem refined_observables : ∀ {G : Graph} {l : List ℕ}, G.length = l.length → ∀ x, (refined G l).observables x = G.observables x
  | [], [], _, _ => rfl
  | g :: G, a :: l, h, x => by
    show (if x 0 then g.obs else 0) ^^^ (refined G l).observables _ = (if x 0 then g.obs else 0) ^^^ Graph.observables G _
    rw [refined_observables (by simpa using h)]

theorem refined_own : ∀ {G : Graph}, refined G (G.map (·.w)) = G
  | [] => rfl
  | g :: G => congrArg (g :: ·) (refined_own (G := G))

/-! ## Sets with few edges -/

/-- The edges in `x` -/
def used (G : Graph) (x : DecoderProof.Choice) : Finset ℕ := (Finset.range G.length).filter (x ·)
theorem used_sub {G : Graph} {x y : DecoderProof.Choice} (h : ∀ i, y i = true → x i = true) : used G y ⊆ used G x :=
  Finset.monotone_filter_right _ fun i _ => h i

theorem syndrome_lt {D : ℕ} : ∀ {G : Graph}, (∀ g ∈ G, g.dets < 2 ^ D) → ∀ x, Graph.syndrome G x < 2 ^ D
  | [], _, _ => Nat.two_pow_pos D
  | g :: G, low, x => Nat.xor_lt_two_pow (by split; exacts [low g (.head _), Nat.two_pow_pos D]) (syndrome_lt (fun g h => low g (.tail _ h)) _)

/-- **For each set there is a part with the same syndrome that has no more edges than there are detectors**: two of more than `2 ^ D` parts have the same syndrome, and what is in only one
of them changes nothing. -/
theorem pruned {G : Graph} {D : ℕ} (low : ∀ g ∈ G, g.dets < 2 ^ D) (x : DecoderProof.Choice) :
    ∃ y : DecoderProof.Choice, (∀ i, y i = true → x i = true) ∧ G.syndrome y = G.syndrome x ∧ (used G y).card ≤ D := by
  classical
  obtain ⟨y, ⟨inside, same⟩, least⟩ := WellFounded.has_min (measure fun y : DecoderProof.Choice => (used G y).card).wf
    {y | (∀ i, y i = true → x i = true) ∧ G.syndrome y = G.syndrome x} ⟨x, fun _ h => h, rfl⟩
  refine ⟨y, inside, same, not_lt.1 fun many => ?_⟩
  obtain ⟨A, hA, B, hB, ne, eq⟩ := Finset.exists_ne_map_eq_of_card_lt_of_maps_to (s := (used G y).powerset) (t := Finset.range (2 ^ D))
    (f := fun A => G.syndrome fun i => decide (i ∈ A)) (by rw [Finset.card_range, Finset.card_powerset]; exact Nat.pow_lt_pow_right (by norm_num) many)
    (fun A _ => by simpa using syndrome_lt low _)
  rw [Finset.mem_powerset] at hA hB
  have sub : ∀ i, (y i ^^ (decide (i ∈ A) ^^ decide (i ∈ B))) = true → y i = true := fun i h => by
    by_contra no
    have a : i ∉ A := fun h => no (Finset.mem_filter.1 (hA h)).2
    have b : i ∉ B := fun h => no (Finset.mem_filter.1 (hB h)).2
    simp [a, b, no] at h
  refine least (fun i => y i ^^ (decide (i ∈ A) ^^ decide (i ∈ B))) ⟨fun i h => inside i (sub i h), ?_⟩ (Finset.card_lt_card ⟨used_sub sub, fun all => ne (Finset.ext fun i => ?_)⟩)
  · rw [Graph.syndrome_both, Graph.syndrome_both, eq, Nat.xor_self, Nat.xor_zero, same]
  · by_contra other
    have some : i ∈ used G y := by
      by_cases a : i ∈ A
      · exact hA a
      · exact hB (by tauto)
    have z : (y i ^^ (decide (i ∈ A) ^^ decide (i ∈ B))) = true := (Finset.mem_filter.1 (all some)).2
    rw [(Finset.mem_filter.1 some).2] at z
    by_cases a : i ∈ A <;> by_cases b : i ∈ B <;> simp_all

/-! ## Rounded weights -/

theorem refined_weight : ∀ {G : Graph} {l : List ℕ}, G.length = l.length → ∀ x, (refined G l).weight x = ∑ i ∈ used G x, l.getD i 0
  | [], [], _, _ => rfl
  | g :: G, a :: l, h, x => by
    show (if x 0 then a else 0) + (refined G l).weight _ = _
    rw [refined_weight (by simpa using h), used, used, Finset.sum_filter, Finset.sum_filter, List.length_cons, Finset.sum_range_succ', add_comm]
    rfl

/-- **`Blossom` has a lightest answer for every syndrome**, if the circuit has at most as many detectors as its limit, and so many edges always weigh less than its limit for the errors. -/
theorem Experiment.lightest_blossom {e : Experiment n} {_ : DecoderProof.IR.Named.Limits} {B : DecoderProof.IR.Named.Board} (lightest : e.decoder.promising.Lightest B.graph B.detectors)
    (answered : e.decoder.promising.Answered B.graph (DecoderProof.IR.Named.Blossom.Few B)) (sound : e.decoder.sound = true) (sized : e.decoder.sized = true)
    (every : ∀ s < 2 ^ B.detectors, ∃ T, B.graph.syndrome T = s) (size : B.detectors ≤ DecoderProof.IR.Named.cap)
    (dets : ∀ g ∈ B.graph, g.dets < 2 ^ B.detectors) {top : ℕ} (light : ∀ a ∈ B.graph.map (·.w), a ≤ top) (small : B.detectors * top < DecoderProof.IR.Named.long) :
    e.Lightest B.graph B.detectors := by
  refine Experiment.lightest_of lightest answered sound sized fun s hs => ?_
  obtain ⟨T, is⟩ := every s hs
  obtain ⟨y, -, same, few⟩ := pruned dets T
  refine ⟨y, same.trans is, ?_, ?_⟩
  · have : ∀ n s, _root_.DecoderProof.tot n (fun v => (Nat.testBit s v).toNat) ≤ n := fun n s => by
      induction n with
      | zero => exact le_rfl
      | succ n ih => rw [DecoderProof.tot]; have := Bool.toNat_le (s.testBit n); omega
    exact (this _ _).trans size
  · refine lt_of_le_of_lt ?_ ((Nat.mul_le_mul_right top few).trans_lt small)
    show B.graph.weight y ≤ _
    rw [← refined_own (G := B.graph), refined_weight (List.length_map _).symm, refined_own, ← smul_eq_mul]
    refine Finset.sum_le_card_nsmul _ _ _ fun i hi => ?_
    have hi : i < (B.graph.map (·.w)).length := by rw [List.length_map]; exact Finset.mem_range.1 (Finset.mem_filter.1 hi).1
    rw [show (B.graph.map (·.w)).getD i 0 = (B.graph.map (·.w))[i] by simp only [List.getD, List.getElem?_eq_getElem hi, Option.getD_some]]
    exact light _ (List.getElem_mem hi)

/-- `C` is a set of edges with `∂C = s` that is at most `δ` heavier than any other one. -/
def Weighs.Close (w : Weighs) (V : Values) (T : List Fault) (δ : ℝ) (s : ℕ) (C : DecoderProof.Choice) : Prop :=
  w.graph.syndrome C = s ∧ ∀ C', w.graph.syndrome C' = s → w.heavy V T C ≤ w.heavy V T C' + δ

theorem sum_zipIdx {α : Type} (f : ℕ → ℝ) : ∀ (l : List α) (k : ℕ), ((l.zipIdx k).map fun e => f e.2).sum = ∑ i ∈ Finset.range l.length, f (k + i)
  | [], _ => rfl
  | a :: l, k => by
    rw [List.zipIdx_cons, List.map_cons, List.sum_cons, sum_zipIdx f l, List.length_cons, Finset.sum_range_succ', add_comm]
    simp only [Nat.add_zero, Nat.add_assoc, Nat.add_comm 1]

section
variable {w : Weighs} {V : Values} {T : List Fault} {D S κ : ℕ} {δ : ℝ} {d : ℕ → Option ℕ} {l : List ℕ} (len : w.graph.length = l.length)
  (low : ∀ g ∈ w.graph, g.dets < 2 ^ D) (light : ∀ a ∈ l, κ < a) (round : ∀ e ∈ l.zipIdx, |(e.1 : ℝ) - S * w.exact V T e.2| ≤ 1 / 2)

theorem Weighs.heavy_sum (x : DecoderProof.Choice) : w.heavy V T x = ∑ i ∈ used w.graph x, w.exact V T i := by
  rw [Weighs.heavy, sum_zipIdx (fun i => if x i then w.exact V T i else 0), used, Finset.sum_filter]
  simp only [Nat.zero_add]

include len round in
/-- The error of rounding is at most 1/2 for each edge of a set. -/
theorem rounded_sum (x : DecoderProof.Choice) : |((refined w.graph l).weight x : ℝ) - S * w.heavy V T x| ≤ (used w.graph x).card / 2 := by
  rw [refined_weight len, Weighs.heavy_sum, Nat.cast_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_card_nsmul _ _ (1 / 2) fun i hi => ?_).trans (le_of_eq (by rw [nsmul_eq_mul]; ring)))
  have hi : i < l.length := len ▸ Finset.mem_range.1 (Finset.mem_filter.1 hi).1
  have := round (l[i], i) (List.mk_mem_zipIdx_iff_getElem?.2 (by simp [hi]))
  rwa [show l.getD i 0 = l[i] by simp [List.getD, hi]]

include len light round in
theorem exact_pos {x : DecoderProof.Choice} {i : ℕ} (hi : i ∈ used w.graph x) : κ + 1 / 2 ≤ S * w.exact V T i := by
  have hi : i < l.length := len ▸ Finset.mem_range.1 (Finset.mem_filter.1 hi).1
  have h1 := round (l[i], i) (List.mk_mem_zipIdx_iff_getElem?.2 (by simp [hi]))
  have h2 : (κ : ℝ) + 1 ≤ l[i] := by exact_mod_cast light _ (List.getElem_mem hi)
  rw [abs_le] at h1
  linarith [h1.2]

include len low light round in
/-- **From the exact weights to whole numbers.**  A set that is close to a lightest one has no more edges than there are detectors. -/
theorem Weighs.Close.whole {s : ℕ} {C : DecoderProof.Choice} (near : w.Close V T δ s C) (pos : 0 < S) (room : S * δ + D ≤ κ) : (refined w.graph l).Best s C κ := by
  obtain ⟨syndrome, least⟩ := near
  have S0 : (0 : ℝ) < S := by exact_mod_cast pos
  have few : (used w.graph C).card ≤ D := by
    obtain ⟨y, inside, same, few⟩ := pruned low C
    by_contra many
    obtain ⟨i, hi, no⟩ := Finset.exists_mem_notMem_of_card_lt_card (few.trans_lt (not_le.1 many))
    have h1 := least y (same.trans syndrome)
    have h2 : w.exact V T i + w.heavy V T y ≤ w.heavy V T C := by
      rw [Weighs.heavy_sum, Weighs.heavy_sum, ← Finset.sum_insert no]
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.insert_subset hi (used_sub inside)) fun j hj _ =>
        le_of_mul_le_mul_left (by have := exact_pos len light round hj; have : (0 : ℝ) ≤ κ := Nat.cast_nonneg κ; linarith) S0
    have h3 := exact_pos len light round hi
    have h4 := mul_le_mul_of_nonneg_left (show w.exact V T i ≤ δ by linarith) S0.le
    have : (0 : ℝ) ≤ D := Nat.cast_nonneg D
    linarith
  refine ⟨(refined_syndrome len C).trans syndrome, fun C' h => ?_⟩
  obtain ⟨y, inside, same, few'⟩ := pruned low C'
  have h1 := rounded_sum len round C
  have h2 := rounded_sum len round y
  have h3 := mul_le_mul_of_nonneg_left (least y (same.trans ((refined_syndrome len C').symm.trans h))) S0.le
  have h4 : (refined w.graph l).weight y ≤ (refined w.graph l).weight C' := by
    rw [refined_weight len, refined_weight len]; exact Finset.sum_le_sum_of_subset (used_sub inside)
  have few : ((used w.graph C).card : ℝ) ≤ D := by exact_mod_cast few
  have few' : ((used w.graph y).card : ℝ) ≤ D := by exact_mod_cast few'
  have h4 : ((refined w.graph l).weight y : ℝ) ≤ (refined w.graph l).weight C' := by exact_mod_cast h4
  rw [abs_le] at h1 h2
  rw [mul_add] at h3
  have : ((refined w.graph l).weight C : ℝ) ≤ (refined w.graph l).weight C' + κ := by linarith [h1.2, h2.1]
  exact_mod_cast this

include len low light round in
theorem Weighs.Near.whole (near : w.Near V T D δ d) (pos : 0 < S) (room : S * δ + D ≤ κ) : CloseTo (refined w.graph l) D κ d := fun s hs => by
  obtain ⟨C, syndrome, answer, least⟩ := near s hs
  exact ⟨C, Weighs.Close.whole len low light round ⟨syndrome, least⟩ pos room, by rw [refined_observables len, answer]⟩

include len low light round in
/-- **From whole numbers to the exact weights** -/
theorem Weighs.Near.of (pos : 0 < S) (room : κ + D ≤ S * δ) (is : ∀ s < 2 ^ D, ∃ C, (refined w.graph l).Best s C κ ∧ d s = some (w.graph.observables C)) :
    w.Near V T D δ d := fun s hs => by
  obtain ⟨C, ⟨syndrome, least⟩, answer⟩ := is s hs
  have S0 : (0 : ℝ) < S := by exact_mod_cast pos
  have few : (used w.graph C).card ≤ D := by
    obtain ⟨y, inside, same, few⟩ := pruned low C
    by_contra many
    obtain ⟨i, hi, no⟩ := Finset.exists_mem_notMem_of_card_lt_card (few.trans_lt (not_le.1 many))
    have h1 := least y ((refined_syndrome len y).trans (same.trans ((refined_syndrome len C).symm.trans syndrome)))
    have h2 : l.getD i 0 + (refined w.graph l).weight y ≤ (refined w.graph l).weight C := by
      rw [refined_weight len, refined_weight len, ← Finset.sum_insert (f := fun i => l.getD i 0) no]
      exact Finset.sum_le_sum_of_subset (Finset.insert_subset hi (used_sub inside))
    have hi : i < l.length := len ▸ Finset.mem_range.1 (Finset.mem_filter.1 hi).1
    have h3 := light _ (List.getElem_mem hi)
    rw [show l.getD i 0 = l[i] by simp [List.getD, hi]] at h2
    omega
  refine ⟨C, (refined_syndrome len C).symm.trans syndrome, answer, fun C' h => ?_⟩
  obtain ⟨y, inside, same, few'⟩ := pruned low C'
  have h1 := rounded_sum len round C
  have h2 := rounded_sum len round y
  have h3 : ((refined w.graph l).weight C : ℝ) ≤ (refined w.graph l).weight y + κ := by exact_mod_cast least y ((refined_syndrome len y).trans (same.trans h))
  have h4 : w.heavy V T y ≤ w.heavy V T C' := by
    rw [Weighs.heavy_sum, Weighs.heavy_sum]
    exact Finset.sum_le_sum_of_subset_of_nonneg (used_sub inside) fun j hj _ =>
      le_of_mul_le_mul_left (by have := exact_pos len light round hj; have : (0 : ℝ) ≤ κ := Nat.cast_nonneg κ; linarith) S0
  have few : ((used w.graph C).card : ℝ) ≤ D := by exact_mod_cast few
  have few' : ((used w.graph y).card : ℝ) ≤ D := by exact_mod_cast few'
  rw [abs_le] at h1 h2
  refine (le_of_mul_le_mul_left ?_ S0).trans (add_le_add_left h4 δ)
  rw [mul_add]; linarith [h1.1, h2.2]
end

/-- Both ends from the sum over all syndromes. -/
theorem near_ends {A : Asked} (each : A.each = true) (one : A.parts.length = 1) {den : ℕ} {W : Shares} {sel : List ℕ} {G : Graph} {κ : ℕ} {low high : ℚ}
    (small : (G.all fun g => decide (g.obs < 2)) = true) (sum : LerProof.Syndromes.Near (asCircuit den A.bits.length A.parts.length W) sel G κ low high) :
    (∀ d, CloseTo G A.bits.length κ d → low ≤ A.rate (asCircuit den A.bits.length A.parts.length W) d) ∧
      ∀ d, CloseTo G A.bits.length κ d → A.rate (asCircuit den A.bits.length A.parts.length W) d ≤ high :=
  ⟨fun _ => least_of each one sum.proper asCircuit_detectors (asCircuit_observables.trans one) small (sum.lower id fun _ => rfl),
    fun _ => most_of each one sum.proper asCircuit_detectors (asCircuit_observables.trans one) small (sum.upper id fun _ => rfl)⟩

/-- **From the two ends to the assertion, for every decoder close to a lightest set.**  The lower end can be one for all decoders. -/
theorem Experiment.holds_near (e : Experiment n) (f : Found) {names : Terms} {L m α β den : ℕ} {W M : Shares} {low high : ℚ} {t : ℝ} {w : Weighs} {δ : Rate}
    {S κ κ' : ℕ} {l : List ℕ} (weighs : e.whose = .sets w) (near : w.takes = .near δ) (graph : w.graph = f.graph)
    (same : f.same e = true) (known : f.known e = true) (shared : f.shared e names L m α β W = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) (lightest : e.Lightest f.graph f.asked.bits.length)
    (fitted : w.fits den f.asked.bits.length W M = true) (sharp : Weighs.sharp den M S l = true) (len : w.graph.length = l.length) (pos : 0 < S)
    (dets : ∀ g ∈ w.graph, g.dets < 2 ^ f.asked.bits.length) (light : ∀ a ∈ l, κ < a)
    (least : ∀ d, CloseTo (refined w.graph l) f.asked.bits.length κ d → low ≤ f.asked.rate (asCircuit den f.asked.bits.length f.asked.parts.length W) d)
    (most : ∀ d, CloseTo (refined w.graph l) f.asked.bits.length κ d → f.asked.rate (asCircuit den f.asked.bits.length f.asked.parts.length W) d ≤ high)
    (close : ∀ s x, f.graph.Best s x 0 → (refined w.graph l).Best s x κ')
    (room : ∀ V, e.InRange V → κ' + f.asked.bits.length ≤ S * δ.at (e.noise.values V) ∧ S * δ.at (e.noise.values V) + f.asked.bits.length ≤ κ)
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) (value : ∀ V, e.InRange V → names.Right (e.noise.values V) t)
    (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, b.1 = .ge ∧ b.2.at V ≤ low ∨ b.1 = .le ∧ high ≤ b.2.at V)
    (right : e.Right := by exact Experiment.right_none rfl) : e.Holds := by
  refine e.holds_shared f same known shared fits h0 h1 unit value (right := right) (fun V inside T is decoder hd b hb => ?_) (weighs := fun w' hw V inside T is => ?_)
    (lower := fun h => by rw [weighs] at h; cases h) (some := fun l h => by rw [weighs] at h; cases h) (all := fun w k l h => by rw [weighs] at h; cases h)
  · obtain ⟨-, round⟩ := Weighs.fitted fitted is (value V inside) h0 h1 unit
    rw [Experiment.About, weighs] at hd
    simp only [Weighs.About, near] at hd
    have near := hd.whole len dets light (round sharp) pos (room V inside).2
    obtain ⟨s, q⟩ := b
    rcases ends V inside _ hb with ⟨rfl, h⟩ | ⟨rfl, h⟩
    · exact h.trans (by exact_mod_cast least _ near)
    · exact le_trans (by exact_mod_cast most _ near) h
  · obtain rfl : w = w' := Whose.sets.inj (weighs.symm.trans hw)
    obtain ⟨whole, round⟩ := Weighs.fitted fitted is (value V inside) h0 h1 unit
    rw [Weighs.Right, near]
    have less : κ' ≤ κ := by
      have := (room V inside).1.trans ((le_add_of_nonneg_right (Nat.cast_nonneg f.asked.bits.length)).trans (room V inside).2)
      exact_mod_cast (le_add_of_nonneg_right (Nat.cast_nonneg (α := ℝ) f.asked.bits.length)).trans this
    refine ⟨whole, .of len dets (fun a ha => less.trans_lt (light a ha)) (round sharp) pos (room V inside).1 fun s hs => ?_⟩
    obtain ⟨C, best, answer⟩ := lightest s hs
    exact ⟨C, close s C best, by rw [answer, graph]⟩

end LogicalQ
