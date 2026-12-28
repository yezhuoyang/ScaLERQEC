import LerProof.DrawnDecoder
import LerProof.DrawnCluster
import LerProof.SoundCluster
/-!
# Draws for the cluster route, with the bound of a certificate

`DrawnCluster` proves limits from draws of a list that is assumed to be complete, and of a list that merely exists.  Here
the list is a definition, the bound `U` comes from the numbers that a certificate of the cluster route has proved, and
there is a statement for one decoder.

* **The list** (`Graph.halves`): every set of `⌈w / 2⌉` marks of every irreducible logical operator with `w ≤ top`
  marks, each operator once.  Each mark has the same price `q`, the largest price of a symptom.
* **The bound.**  If there are at most `N w` operators with `w` marks, which is what a certificate proves
  (`Graph.AtMost`), the prices of the list add up to at most the first part of the union bound
  (`Graph.halves_le`).  So every `U` that is at least this number will do; `Cluster.first_le` is the test for the kernel.
* **The rule** may be any function of the pattern that names, for each possible failure, a half inside the pattern, unless
  more than `top / 2` marks were flipped (`Graph.Chooses`).  There is such a rule (`Graph.chooses_exists`).  This asks less
  than `Symptoms.Selects`: a rule that follows one logical operator of the failure, and gives up if this one has more
  than `top` marks, is of this kind.
* **One draw** (`Drawn.drawHalf`) is `Drawn.drawBy` for this list, these prices, and a list of channels.
* **The channels** may be any list that acts like the noise of the circuit (`Acting`): the faults of one channel exclude each
  other, the price covers all faults behind a symptom, and the circuit ends with a syndrome and observables as often as the
  channels leave symptoms that show them.  The operations of the circuit itself, `Circuit.symptomChannels`, are such a list.

Then, for every such rule and every such list of channels, with the rest `power T ((top + 2) / 2)` for the patterns with more than `top / 2` faults:

* `Acting.listed_limits`: `U * Pr[Sure] ≤ C.ler D ≤ U * Pr[Maybe] + rest` for every decoder within the contract;
* `Acting.listed_decoder`: `U * Pr[D wrong] ≤ C.ler D ≤ U * Pr[D wrong] + rest` for every decoder within the contract.
  So one decoder has one event, and its rate is known up to the rest;
* `Acting.listed_decoder_le`: the left inequality holds for every decoder and every rule, with or without a contract.

`Cluster.Counted` has the same with the numbers of a certificate, and the statements about many draws.
-/
namespace LerProof
open DecoderProof

/-! ## Lists without repetitions -/

/-- A list without repetitions is at most as long as a list that has a partner for each of its entries, if no two entries
share a partner. -/
private theorem length_le_of_rel {α β : Type} [DecidableEq β] (R : α → β → Prop) :
    ∀ (l : List α) (l' : List β), l.Nodup → (∀ a ∈ l, ∃ b ∈ l', R a b) →
      (∀ a ∈ l, ∀ a' ∈ l, ∀ b, R a b → R a' b → a = a') → l.length ≤ l'.length
  | [], _, _, _, _ => Nat.zero_le _
  | a :: l, l', nodup, total, inj => by
    obtain ⟨b, hb, rab⟩ := total a (by simp)
    obtain ⟨ha, nodup⟩ := List.nodup_cons.1 nodup
    have rest := length_le_of_rel R l (l'.erase b) nodup (fun a' ha' => by
        obtain ⟨b', hb', r'⟩ := total a' (by simp [ha'])
        refine ⟨b', (List.mem_erase_of_ne ?_).2 hb', r'⟩
        intro e
        subst e
        have : a = a' := inj a (by simp) a' (by simp [ha']) b' rab r'
        exact ha (this ▸ ha'))
      (fun a₁ h₁ a₂ h₂ => inj a₁ (by simp [h₁]) a₂ (by simp [h₂]))
    rw [List.length_erase_of_mem hb] at rest
    have : 0 < l'.length := List.length_pos_of_mem hb
    simp only [List.length_cons]; omega

/-- A set of numbers below `n` does not contain `n` or a larger number. -/
private theorem not_picked {n k : Nat} {L : List Nat} (h : L ∈ subsets n k) {i : Nat} (hi : n ≤ i) : picked L i = false := by
  rw [picked, Bool.eq_false_iff]
  intro c
  have := (mem_subsets h).2.2 i (by simpa using c)
  omega

/-- The list `subsets n k` has each set once, and different entries are different sets. -/
theorem subsets_inj : ∀ {n k : Nat} {L L' : List Nat}, L ∈ subsets n k → L' ∈ subsets n k → picked L = picked L' → L = L'
  | 0, 0, L, L', h, h', _ => by
    simp only [subsets, List.mem_singleton] at h h'; rw [h, h']
  | 0, k + 1, L, L', h, _, _ => by simp [subsets] at h
  | n + 1, 0, L, L', h, h', _ => by
    simp only [subsets, List.mem_singleton] at h h'; rw [h, h']
  | n + 1, k + 1, L, L', h, h', e => by
    rw [subsets, List.mem_append, List.mem_map] at h h'
    have at_n (A : List Nat) : picked (n :: A) n = true := by simp [picked]
    rcases h with ⟨A, hA, rfl⟩ | h <;> rcases h' with ⟨B, hB, rfl⟩ | h'
    · have : picked A = picked B := funext fun i => by
        by_cases hi : i = n
        · rw [hi, not_picked hA (Nat.le_refl n), not_picked hB (Nat.le_refl n)]
        · have := congrFun e i
          simpa [picked, hi] using this
      rw [subsets_inj hA hB this]
    · have := congrFun e n
      rw [at_n, not_picked h' (Nat.le_refl n)] at this
      cases this
    · have := congrFun e n
      rw [at_n, not_picked h (Nat.le_refl n)] at this
      cases this
    · exact subsets_inj h h' e

/-- No set is listed twice. -/
theorem subsets_nodup : ∀ n k : Nat, (subsets n k).Nodup
  | _, 0 => by cases ‹Nat› <;> simp [subsets]
  | 0, _ + 1 => by simp [subsets]
  | n + 1, k + 1 => by
    rw [subsets, List.nodup_append]
    refine ⟨List.pairwise_map.2 ((subsets_nodup n k).imp fun ne e => ne (List.cons.inj e).2), subsets_nodup n (k + 1), ?_⟩
    intro L hL L' hL' e
    obtain ⟨A, _, rfl⟩ := List.mem_map.1 hL
    have := (mem_subsets hL').2.2 n (e ▸ List.mem_cons_self)
    omega

/-- A list of different numbers below `n` takes as many numbers as it has entries. -/
private theorem tot_picked {n : Nat} {L : List Nat} (nodup : L.Nodup) (lt : ∀ i ∈ L, i < n) :
    tot n (fun i => (picked L i).toNat) = L.length := by
  rw [tot_count]
  refine Nat.le_antisymm (List.Nodup.length_le_of_subset (List.nodup_range.filter _) fun i hi => ?_)
    (List.Nodup.length_le_of_subset nodup fun i hi => ?_)
  · simpa [picked] using (List.mem_filter.1 hi).2
  · exact List.mem_filter.2 ⟨List.mem_range.2 (lt i hi), by simpa [picked] using hi⟩

/-- A sum over the entries of a list, by their numbers. -/
private theorem rsum_getD (l : List (List Nat)) (f : List Nat → Rat) :
    rsum (List.range l.length) (fun j => f (l.getD j [])) = rsum l f := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.length_cons, List.range_succ_eq_map, rsum_cons, rsum_map]
    simp only [List.getD_cons_zero, List.getD_cons_succ, Nat.succ_eq_add_one, ih, rsum_cons]

/-- An entry of a list by its number. -/
private theorem getD_eq {l : List (List Nat)} {j : Nat} (h : j < l.length) : l.getD j [] = l[j] := by
  first
    | simp [List.getD_eq_getElem?_getD, h]
    | simp [List.getD, List.getElem?_eq_getElem h]

/-! ## The list of a graph -/

end LerProof
namespace DecoderProof.Graph
open LerProof
variable {G : Graph}

open Classical in
/-- **All irreducible logical operators with `w` marks**, each once, as lists of their marks in descending order. -/
noncomputable def operators (G : Graph) (w : Nat) : List (List Nat) :=
  (subsets G.length w).filter fun L => decide (G.Logical (picked L))

/-- **The list of the draws**: all sets of `⌈w / 2⌉` marks of all irreducible logical operators with `w ≤ top` marks. -/
noncomputable def halves (G : Graph) (top : Nat) : List (List Nat) :=
  (List.range (top + 1)).flatMap fun w => (G.operators w).flatMap fun L => parts L ((w + 1) / 2)

theorem mem_operators {w : Nat} {L : List Nat} : L ∈ G.operators w ↔ L ∈ subsets G.length w ∧ G.Logical (picked L) := by
  simp [operators]

/-- Every irreducible logical operator is on the list. -/
theorem operators_complete {z : Choice} (hz : G.Logical z) : ∃ L ∈ G.operators (G.size z), z = picked L := by
  obtain ⟨L, hL, all⟩ := exists_subset (n := G.length) (k := G.size z) (y := z) (Nat.le_refl _)
  obtain ⟨nodup, len, lt⟩ := mem_subsets hL
  have inside : ∀ i, z i = true → i ∈ L := fun i hi => Classical.byContradiction fun out => by
    have sub : ∀ j ∈ i :: L, j ∈ (List.range G.length).filter z := fun j hj => by
      rcases List.mem_cons.1 hj with rfl | hj
      · exact List.mem_filter.2 ⟨List.mem_range.2 (hz.inside j hi), hi⟩
      · exact List.mem_filter.2 ⟨List.mem_range.2 (lt j hj), all j hj⟩
    have := List.Nodup.length_le_of_subset (List.nodup_cons.2 ⟨out, nodup⟩) sub
    rw [← tot_count, List.length_cons, len] at this
    exact Nat.lt_irrefl _ this
  have e : z = picked L := funext fun i => by
    rw [Bool.eq_iff_iff]
    exact ⟨fun hi => by simpa [picked] using inside i hi, fun hi => all i (by simpa [picked] using hi)⟩
  exact ⟨L, mem_operators.2 ⟨hL, e ▸ hz⟩, e⟩

/-- The list is not longer than any bound for the number of logical operators. -/
theorem operators_length_le {w N : Nat} (h : G.AtMost w N) : (G.operators w).length ≤ N := by
  obtain ⟨𝓛, few, _, all⟩ := h
  refine Nat.le_trans (length_le_of_rel (fun L F => picked L = picked F) _ 𝓛 ((subsets_nodup _ _).filter _)
    (fun L hL => ?_) fun L hL L' hL' F e e' => ?_) few
  · obtain ⟨sub, logical⟩ := mem_operators.1 hL
    obtain ⟨nodup, len, lt⟩ := mem_subsets sub
    exact all _ logical ((tot_picked nodup lt).trans len)
  · exact subsets_inj (mem_operators.1 hL).1 (mem_operators.1 hL').1 (e.trans e'.symm)

theorem mem_halves {top : Nat} {P : List Nat} :
    P ∈ G.halves top ↔ ∃ w ≤ top, ∃ L ∈ G.operators w, P ∈ parts L ((w + 1) / 2) := by
  simp only [halves, List.mem_flatMap, List.mem_range, Nat.lt_succ_iff]

/-- No half has a mark twice. -/
theorem halves_nodup {top : Nat} {P : List Nat} (h : P ∈ G.halves top) : P.Nodup := by
  obtain ⟨w, _, L, hL, hP⟩ := mem_halves.1 h
  exact (mem_subsets (mem_operators.1 hL).1).1.sublist (mem_parts hP).1

/-- **The prices of the list.**  With the price `q` for each mark, and at most `N w` logical operators with `w` marks, the
products of the prices add up to at most the first part of the union bound. -/
theorem halves_le {top : Nat} {N : Nat → Nat} (count : ∀ w ≤ top, G.AtMost w (N w)) {q : Rat} (h₀ : 0 ≤ q) :
    rsum (G.halves top) (wgt fun _ => q) ≤
      rsum (List.range (top + 1)) fun w => ((N w * choose w ((w + 1) / 2) : Nat) : Rat) * q ^ ((w + 1) / 2) := by
  rw [halves, rsum_flatMap]
  refine rsum_le fun w hw => ?_
  have hw : w ≤ top := Nat.lt_succ_iff.1 (List.mem_range.1 hw)
  exact LerProof.halves_le (fun _ => h₀) h₀ (operators_length_le (count w hw)) fun L hL =>
    ⟨(mem_subsets (mem_operators.1 hL).1).2.1, fun _ _ => Rat.le_refl⟩

/-- The list is complete up to `top`. -/
theorem halves_complete (top : Nat) :
    Symptoms.Complete G top (G.halves top).length fun j => (G.halves top).getD j [] := fun z hz hw => by
  obtain ⟨L, hL, e⟩ := operators_complete hz
  refine ⟨L, e, fun P hP => ?_⟩
  obtain ⟨j, hj, same⟩ := List.mem_iff_getElem.1 (mem_halves.2 ⟨G.size z, hw, L, hL, hP⟩)
  exact ⟨j, hj, (getD_eq hj).trans same⟩

/-- **What is asked of a rule.**  For each possible failure it names a half that lies inside the pattern, unless more than
`top / 2` marks were flipped. -/
def Chooses (G : Graph) (κ top : Nat) (rule : Drawn.Tally → Nat) : Prop :=
  ∀ n : Drawn.Tally, G.Maybe κ n.odd →
    (rule n < (G.halves top).length ∧ ∀ i ∈ (G.halves top).getD (rule n) [], 0 < n i) ∨
      ∃ P ∈ subsets G.length ((top + 2) / 2), ∀ i ∈ P, n.odd i = true

/-- There is such a rule, if all marks weigh the same and the tolerance is less than that. -/
theorem chooses_exists {c κ : Nat} (weight : ∀ g ∈ G, g.w = c) (hκ : κ < c) (top : Nat) : ∃ rule, G.Chooses κ top rule := by
  classical
  let inside (n : Drawn.Tally) : Prop := ∃ j, j < (G.halves top).length ∧ ∀ i ∈ (G.halves top).getD j [], 0 < n i
  refine ⟨fun n => if h : inside n then Classical.choose h else 0, fun n maybe => ?_⟩
  rcases Symptoms.covered weight hκ (halves_complete top) maybe with ⟨j, hj, all⟩ | many
  · have h : inside n := ⟨j, hj, fun i hi => by
      have : n i % 2 = 1 := by simpa [Drawn.Tally.odd] using all i hi
      omega⟩
    refine .inl ?_
    simp only [dif_pos h]
    exact Classical.choose_spec h
  · exact .inr many

end DecoderProof.Graph
namespace LerProof
open DecoderProof
variable {G : Graph}

/-! ## One draw, and what it says about the logical error rate -/

/-- **One draw for the list of a graph**, with the noisy operations `cs`: a half of an irreducible logical operator with at
most `top` marks, with the price `q` for each of its marks and the bound `U`; faults that flip its marks; and the noise of
all other operations.  It is accepted if the rule names this half for the pattern, and then with one divided by the number
of ways to give the marks of the half to different operations that have flipped them.  The result is `none` if the draw is
void or not accepted. -/
noncomputable def Drawn.drawHalf (den : Nat) (G : Graph) (top : Nat) (q U : Rat) (rule : Tally → Nat) (cs : List Channel) :
    Chance (Option Tally) :=
  drawBy den (G.halves top).length (fun j => (G.halves top).getD j []) (fun _ _ => q) U rule cs

namespace Acting
open Chance Drawn
variable {C : Circuit} {dets obs : List Nat} {price : Nat → Rat} {cs : List Channel}
  (acting : Acting C dets obs price cs) {G : Graph}
  (same : dets = G.map (·.dets) ∧ obs = G.map (·.obs))
variable {κ top m : Nat} {F : Nat → List Nat} {q : Nat → Nat → Rat} {U T : Rat} {rule : Tally → Nat}

/-- For each possible failure the rule names an item of the list that lies inside the pattern, unless more than `top / 2`
marks were flipped. -/
def Finds (G : Graph) (κ top m : Nat) (F : Nat → List Nat) (rule : Tally → Nat) : Prop :=
  ∀ n : Tally, G.Maybe κ n.odd → (rule n < m ∧ ∀ i ∈ F (rule n), 0 < n i) ∨
    ∃ P ∈ subsets G.length ((top + 2) / 2), ∀ i ∈ P, n.odd i = true

include acting

/-- **From below.**  An event is at least `U` times as likely as a draw that is accepted and has it.  This holds for every
rule. -/
theorem draw_below (hq : ∀ j i, price i ≤ q j i) (pos : 0 < U) (A : Choice → Prop) :
    U * (drawBy C.den m F q U rule cs).Pr (Accepted fun n => A n.odd) ≤
      (Drawn.noise C.den cs).Pr fun n => A n.odd := by
  have priced (j i : Nat) : (load i cs : Rat) / C.den ≤ q j i := Rat.le_trans (acting.priced i) (hq j i)
  have cancel (v : Rat) : U * (v / U) = v := by rw [Rat.mul_comm]; exact Rat.div_mul_cancel (Rat.ne_of_gt pos)
  have := drawBy_le (m := m) (F := F) (U := U) (rule := rule) acting.exclusive priced (Rat.le_of_lt pos) fun n => A n.odd
  have := Rat.mul_le_mul_of_nonneg_left this (Rat.le_of_lt pos)
  rwa [cancel] at this

/-- **From above.**  An event of possible failures is at most `U` times as likely as a draw that is accepted and has it,
up to the probability of more than `top / 2` faults. -/
theorem draw_above (nodup : ∀ j < m, (F j).Nodup) (hq : ∀ j i, price i ≤ q j i) (pos : 0 < U)
    (hT : rsum (List.range G.length) price ≤ T) (finds : Finds G κ top m F rule) {A : Choice → Prop}
    (hA : ∀ y, A y → G.Maybe κ y) :
    (Drawn.noise C.den cs).Pr (fun n => A n.odd) ≤ U * (drawBy C.den m F q U rule cs).Pr (Accepted fun n => A n.odd) +
      power T ((top + 2) / 2) := by
  have priced (j i : Nat) : (load i cs : Rat) / C.den ≤ q j i := Rat.le_trans (acting.priced i) (hq j i)
  have cancel (v : Rat) : U * (v / U) = v := by rw [Rat.mul_comm]; exact Rat.div_mul_cancel (Rat.ne_of_gt pos)
  have proper := noise_proper acting.exclusive
  -- the patterns of the event in which the rule names an item
  let named (n : Tally) : Prop := A n.odd ∧ rule n < m ∧ ∀ i ∈ F (rule n), 0 < n i
  let many (y : Choice) : Prop := ∃ P ∈ subsets G.length ((top + 2) / 2), ∀ i ∈ P, y i = true
  have split : (Drawn.noise C.den cs).Pr (fun n => A n.odd) ≤
      (Drawn.noise C.den cs).Pr named + (Drawn.noise C.den cs).Pr fun n => many n.odd :=
    Rat.le_trans (proper.pr_mono fun n a => (finds n (hA _ a)).imp (fun found => ⟨a, found⟩) id)
      (proper.pr_or named fun n => many n.odd)
  have rest : (Drawn.noise C.den cs).Pr (fun n => many n.odd) ≤ power T ((top + 2) / 2) := by
    exact Rat.le_trans (acting.many G.length ((top + 2) / 2))
      (power_mono (rsum_nonneg fun i _ => acting.price_nonneg i) hT ((top + 2) / 2))
  have law := drawBy_law (m := m) (F := F) (U := U) (rule := rule) priced (A := named)
    fun n ⟨_, lt, flipped⟩ => ⟨lt, nodup _ lt, flipped⟩
  have less := drawBy_mono (m := m) (F := F) (U := U) (rule := rule) acting.exclusive priced (Rat.le_of_lt pos)
    (A := named) (B := fun n => A n.odd) fun n a => a.1
  have less := Rat.mul_le_mul_of_nonneg_left less (Rat.le_of_lt pos)
  rw [law, cancel] at less
  grind

include same

/-- The rate of a decoder is the probability of the marks on which it is wrong. -/
theorem ler_wrong (D : Nat → Nat) : C.ler D =
    (Drawn.noise C.den cs).Pr fun n => D (G.syndrome n.odd) ≠ G.observables n.odd := by
  rw [acting.ler_eq D]
  have syn (y : Choice) : pick dets y = G.syndrome y := by rw [Graph.syndrome_eq, same.1]
  have ob (y : Choice) : pick obs y = G.observables y := by rw [Graph.observables_eq, same.2]
  simp only [syn, ob]

/-- **Limits for all decoders within the contract at once.** -/
theorem listed_limits (nodup : ∀ j < m, (F j).Nodup) (hq : ∀ j i, price i ≤ q j i) (pos : 0 < U)
    (hT : rsum (List.range G.length) price ≤ T) (finds : Finds G κ top m F rule) {D : Nat → Nat} (hD : MinWeight G D κ) :
    U * (drawBy C.den m F q U rule cs).Pr (Drawn.Sure G κ) ≤ C.ler D ∧
      C.ler D ≤ U * (drawBy C.den m F q U rule cs).Pr (Drawn.Maybe G κ) + power T ((top + 2) / 2) :=
  have ⟨low, high⟩ := acting.between same hD
  ⟨Rat.le_trans (acting.draw_below hq pos (G.Sure κ)) low,
    Rat.le_trans high (acting.draw_above nodup hq pos hT finds fun _ maybe => maybe)⟩

/-- **A lower limit for any decoder**, and any rule: it fails at least `U` times as often as a draw is accepted on which it
is wrong. -/
theorem listed_decoder_le (hq : ∀ j i, price i ≤ q j i) (pos : 0 < U) (D : Nat → Nat) :
    U * (drawBy C.den m F q U rule cs).Pr (Drawn.Wrong G D) ≤ C.ler D :=
  acting.ler_wrong same D ▸ acting.draw_below hq pos fun y => D (G.syndrome y) ≠ G.observables y

/-- **One decoder within the contract.**  Its rate is `U` times the probability that a draw is accepted and the decoder is
wrong on the pattern, up to the probability of more than `top / 2` faults. -/
theorem listed_decoder (nodup : ∀ j < m, (F j).Nodup) (hq : ∀ j i, price i ≤ q j i) (pos : 0 < U)
    (hT : rsum (List.range G.length) price ≤ T) (finds : Finds G κ top m F rule) {D : Nat → Nat} (hD : MinWeight G D κ) :
    U * (drawBy C.den m F q U rule cs).Pr (Drawn.Wrong G D) ≤ C.ler D ∧
      C.ler D ≤ U * (drawBy C.den m F q U rule cs).Pr (Drawn.Wrong G D) + power T ((top + 2) / 2) := by
  refine ⟨acting.listed_decoder_le same hq pos D, ?_⟩
  rw [acting.ler_wrong same D]
  refine acting.draw_above (A := fun y => D (G.syndrome y) ≠ G.observables y) nodup hq pos hT finds fun y wrong => ?_
  obtain ⟨x, best, answer⟩ := hD _ ⟨y, rfl⟩
  exact ⟨x, best, answer ▸ wrong⟩

end Acting

/-! ## With the numbers of a certificate -/

namespace Cluster
open Chance Drawn

private theorem div_nonneg (m n : Nat) : (0 : Rat) ≤ (m : Rat) / n := by
  rw [Rat.div_def]
  refine Rat.mul_nonneg Rat.natCast_nonneg ?_
  rcases Nat.eq_zero_or_pos n with rfl | h
  · simp
  · exact Rat.le_of_lt (Rat.inv_pos.2 (Rat.natCast_pos.2 h))

/-- A product of zero and anything, to any power above zero. -/
private theorem power_zero : ∀ k : Nat, 0 ≤ power 0 k
  | 0 => by decide
  | k + 1 => by rw [power, Rat.zero_mul, Rat.div_def, Rat.zero_mul]; exact Rat.le_refl

/-- **The test for the bound of the draws**: the first part of the union bound is at most `x / y`. -/
theorem first_le {a b top : Nat} {N : Nat → Nat} {x y : Nat} (ok : unionOk a b 0 top N x y = true) :
    rsum (List.range (top + 1)) (fun w => ((N w * choose w ((w + 1) / 2) : Nat) : Rat) * ((a : Rat) / b) ^ ((w + 1) / 2)) ≤
      (x : Rat) / y := by
  have := unionOk_sound ok
  rw [unionBound, show ((0 : Nat) : Rat) / b = 0 by rw [Rat.div_def]; exact Rat.zero_mul _] at this
  have := power_zero ((top + 2) / 2)
  grind

/-- **The test for the rest**: more than `top / 2` faults have a probability of at most `x / y`. -/
theorem rest_le {b c top x y : Nat} (ok : unionOk 0 b c top (fun _ => 0) x y = true) :
    power ((c : Rat) / b) ((top + 2) / 2) ≤ (x : Rat) / y := by
  have := unionOk_sound ok
  have none : rsum (List.range (top + 1))
      (fun w => (((fun _ => 0) w * choose w ((w + 1) / 2) : Nat) : Rat) * (((0 : Nat) : Rat) / b) ^ ((w + 1) / 2)) = 0 := by
    rw [← rsum_zero (List.range (top + 1))]
    refine rsum_congr fun w _ => ?_
    rw [Nat.zero_mul]; exact Rat.zero_mul _
  rw [unionBound, none, Rat.zero_add] at this
  exact this

namespace Counted
variable {C : Circuit} {dets obs : List Nat} {S G : Graph} {den a c : Nat} {N : Nat → Nat} {D : Nat → Nat}
  (h : Counted dets obs S G a c N) {cs : List Channel} (acting : Acting C dets obs (priceOf S den) cs) {top x y t₁ t₂ : Nat}
  {rule : Tally → Nat}

section
include h

/-- The symptoms are the edges of the graph, so there are as many. -/
private theorem same_length : S.length = G.length := by
  have := congrArg List.length (h.symptoms.symm.trans h.same.1)
  simpa using this

/-- The price of each mark is at most the largest one. -/
private theorem priced (j i : Nat) : priceOf S den i ≤ (fun (_ _ : Nat) => (a : Rat) / den) j i := price_le h.prices i

private theorem total : rsum (List.range G.length) (priceOf S den) ≤ (c : Rat) / den :=
  h.same_length ▸ price_sum h.prices

/-- The prices of the list add up to at most `U`. -/
private theorem listed (ok : unionOk a den 0 top N x y = true) :
    rsum (List.range (G.halves top).length) (fun j => wgt ((fun (_ _ : Nat) => (a : Rat) / den) j)
      ((G.halves top).getD j [])) ≤ (x : Rat) / y := by
  rw [rsum_getD (G.halves top) (wgt fun _ => (a : Rat) / den)]
  exact Rat.le_trans (Graph.halves_le (fun w _ => h.counts w) (div_nonneg a den)) (first_le ok)

omit h acting in
private theorem nodup (j : Nat) (hj : j < (G.halves top).length) : ((G.halves top).getD j []).Nodup := by
  rw [getD_eq hj]; exact Graph.halves_nodup (List.getElem_mem hj)

include acting

/-- **The law of one draw is a law**, if `U = x / y` is at least the first part of the union bound. -/
theorem draw_proper (ok : unionOk a den 0 top N x y = true) (rule : Tally → Nat) :
    (drawHalf C.den G top ((a : Rat) / den) ((x : Rat) / y) rule cs).Proper :=
  drawBy_proper acting.exclusive (fun j i => Rat.le_trans (acting.priced i) (h.priced j i)) (h.listed ok)

variable (ok : unionOk a den 0 top N x y = true) (pos : 0 < (x : Rat) / y)
  (rest : unionOk 0 den c top (fun _ => 0) t₁ t₂ = true)

/-- For every decoder within the contract: the limits of the two events of the contract. -/
theorem draw_limits (pos : 0 < (x : Rat) / y) (rest : unionOk 0 den c top (fun _ => 0) t₁ t₂ = true)
    (chooses : G.Chooses 0 top rule) (hD : MinWeight G D) :
    (x : Rat) / y * (drawHalf C.den G top ((a : Rat) / den) ((x : Rat) / y) rule cs).Pr (Drawn.Sure G 0) ≤ C.ler D ∧
      C.ler D ≤ (x : Rat) / y * (drawHalf C.den G top ((a : Rat) / den) ((x : Rat) / y) rule cs).Pr (Drawn.Maybe G 0) +
        (t₁ : Rat) / t₂ :=
  have ⟨low, high⟩ := acting.listed_limits h.same nodup h.priced pos h.total chooses hD
  ⟨low, Rat.le_trans high (Rat.add_le_add_left.2 (rest_le rest))⟩

/-- For one decoder within the contract: the limits of one event. -/
theorem draw_decoder (pos : 0 < (x : Rat) / y) (rest : unionOk 0 den c top (fun _ => 0) t₁ t₂ = true)
    (chooses : G.Chooses 0 top rule) (hD : MinWeight G D) :
    (x : Rat) / y * (drawHalf C.den G top ((a : Rat) / den) ((x : Rat) / y) rule cs).Pr (Drawn.Wrong G D) ≤ C.ler D ∧
      C.ler D ≤ (x : Rat) / y * (drawHalf C.den G top ((a : Rat) / den) ((x : Rat) / y) rule cs).Pr (Drawn.Wrong G D) +
        (t₁ : Rat) / t₂ :=
  have ⟨low, high⟩ := acting.listed_decoder h.same nodup h.priced pos h.total chooses hD
  ⟨low, Rat.le_trans high (Rat.add_le_add_left.2 (rest_le rest))⟩

/-- For any decoder and any rule: a lower limit. -/
theorem draw_decoder_le (pos : 0 < (x : Rat) / y) (D : Nat → Nat) (rule : Tally → Nat) :
    (x : Rat) / y * (drawHalf C.den G top ((a : Rat) / den) ((x : Rat) / y) rule cs).Pr (Drawn.Wrong G D) ≤ C.ler D :=
  acting.listed_decoder_le h.same h.priced pos D

include ok pos rest

/-! ### Many draws -/

/-- **What the numbers of accepted draws prove**, for the two events of the contract.  The logical error rate of each
decoder within the contract lies between the lower limit and the upper limit plus the rest, or the numbers `n₁` of sure
and `n₂` of possible failures are unlikely. -/
theorem drawn {n n₁ n₂ : Nat} {δ lo hi hi' : Rat} (chooses : G.Chooses 0 top rule) (h₁ : LowerLimit ((x : Rat) / y) n n₁ δ lo)
    (h₂ : UpperLimit ((x : Rat) / y) n n₂ δ hi) (le : hi + (t₁ : Rat) / t₂ ≤ hi') (hD : MinWeight G D) :
    (lo ≤ C.ler D ∧ C.ler D ≤ hi') ∨ (drawHalf C.den G top ((a : Rat) / den) ((x : Rat) / y) rule cs).Unlikely n n₁ n₂
      (Drawn.Sure G 0) (Drawn.Maybe G 0) δ := by
  have ⟨low, high⟩ := h.draw_limits acting pos rest chooses hD
  rcases (h.draw_proper acting ok rule).limits_tail low high h₁ h₂ with ⟨a, b⟩ | unlikely
  · exact .inl ⟨a, Rat.le_trans b le⟩
  · exact .inr unlikely

/-- **What the procedure is worth.**  A rule tells the limits for all possible numbers of accepted draws.  Then `n` draws
lead to limits that are wrong for some decoder within the contract with a probability of at most `2 δ`. -/
theorem drawn_confidence {n : Nat} {δ : Rat} (hδ : 0 ≤ δ) {lower upper : Nat → Rat} (chooses : G.Chooses 0 top rule)
    (h₁ : ∀ k ≤ n, LowerLimit ((x : Rat) / y) n k δ (lower k)) (h₂ : ∀ k ≤ n, UpperLimit ((x : Rat) / y) n k δ (upper k)) :
    Chance.Pr (shots (drawHalf C.den G top ((a : Rat) / den) ((x : Rat) / y) rule cs) n) (fun l => ∃ D, MinWeight G D ∧
      ¬ (lower (number (Drawn.Sure G 0) l) ≤ C.ler D ∧
        C.ler D ≤ upper (number (Drawn.Maybe G 0) l) + (t₁ : Rat) / t₂)) ≤ δ + δ := by
  have proper := h.draw_proper acting ok rule
  refine Rat.le_trans ((shots_proper proper n).pr_mono fun l => ?_)
    (proper.confidence (Drawn.Sure G 0) (Drawn.Maybe G 0) hδ h₁ h₂)
  rintro ⟨D, hD, wrong⟩ ⟨low, high⟩
  have limits := h.draw_limits acting pos rest chooses hD
  exact wrong ⟨Rat.le_trans low limits.1, by have := limits.2; grind⟩

/-- **What the number of draws on which one decoder is wrong proves.**  The logical error rate of a decoder within the
contract lies between the lower limit and the upper limit plus the rest, or the numbers of accepted draws on which it is
wrong are unlikely: at least `n₁`, or at most `n₂`.  One counts them, so `n₁ = n₂`, unless the verdict on some draws is not
known. -/
theorem decoder {n n₁ n₂ : Nat} {δ lo hi hi' : Rat} (chooses : G.Chooses 0 top rule)
    (h₁ : LowerLimit ((x : Rat) / y) n n₁ δ lo) (h₂ : UpperLimit ((x : Rat) / y) n n₂ δ hi)
    (le : hi + (t₁ : Rat) / t₂ ≤ hi') (hD : MinWeight G D) :
    (lo ≤ C.ler D ∧ C.ler D ≤ hi') ∨ (drawHalf C.den G top ((a : Rat) / den) ((x : Rat) / y) rule cs).Unlikely n n₁ n₂
      (Drawn.Wrong G D) (Drawn.Wrong G D) δ := by
  have ⟨low, high⟩ := h.draw_decoder acting pos rest chooses hD
  rcases (h.draw_proper acting ok rule).limits_tail low high h₁ h₂ with ⟨a, b⟩ | unlikely
  · exact .inl ⟨a, Rat.le_trans b le⟩
  · exact .inr unlikely

/-- The same as a statement about the procedure: limits that are found in this way for one decoder within the contract are
wrong with a probability of at most `2 δ`. -/
theorem decoder_confidence {n : Nat} {δ : Rat} (hδ : 0 ≤ δ) {lower upper : Nat → Rat} (chooses : G.Chooses 0 top rule)
    (h₁ : ∀ k ≤ n, LowerLimit ((x : Rat) / y) n k δ (lower k)) (h₂ : ∀ k ≤ n, UpperLimit ((x : Rat) / y) n k δ (upper k))
    (hD : MinWeight G D) :
    Chance.Pr (shots (drawHalf C.den G top ((a : Rat) / den) ((x : Rat) / y) rule cs) n) (fun l =>
      ¬ (lower (number (Drawn.Wrong G D) l) ≤ C.ler D ∧
        C.ler D ≤ upper (number (Drawn.Wrong G D) l) + (t₁ : Rat) / t₂)) ≤ δ + δ := by
  have ⟨low, high⟩ := h.draw_decoder acting pos rest chooses hD
  exact (h.draw_proper acting ok rule).confidence_tail (Drawn.Wrong G D) (Drawn.Wrong G D) hδ low high h₁ h₂

omit rest in
/-- **A lower limit for any decoder**, with or without a contract, and for any rule: its logical error rate is at least the
lower limit, or so many accepted draws on which it is wrong are unlikely. -/
theorem decoder_lower {n n₁ : Nat} {δ lo : Rat} (h₁ : LowerLimit ((x : Rat) / y) n n₁ δ lo) (D : Nat → Nat)
    (rule : Tally → Nat) : lo ≤ C.ler D ∨
      Chance.Pr (shots (drawHalf C.den G top ((a : Rat) / den) ((x : Rat) / y) rule cs) n)
        (fun l => n₁ ≤ number (Drawn.Wrong G D) l) ≤ δ :=
  (h.draw_proper acting ok rule).lower (h.draw_decoder_le acting pos D rule) h₁

end
end Counted
end Cluster

end LerProof
