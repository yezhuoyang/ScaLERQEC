import LerProof.Halves
import LerProof.Sums
/-!
# Upper bounds from classes of half logical operators

A list of classes of patterns with `h` symptoms (`Graph.Classes`) is *complete* if it has every half of every logical
operator with `2 * h` symptoms, where no logical operator is smaller.  This file shows

* how to see this without a list of the operators (`Graph.Classes.complete`): two patterns of one class in different groups
  make up such an operator, so there are at most as many such pairs as operators times halves, and if there are as many,
  no half is missing;
* an upper bound for decoders that explain each syndrome with the fewest symptoms (`Halves.ceiling`), in which the
  halves of the smallest operators count only where such a decoder can be wrong, and
* the same bound for decoders that break ties by majority (`Majority`), which are wrong only where every decoder is wrong.
-/
namespace LerProof
open DecoderProof
open scoped LerProof

/-- **Ties by majority.**  The decoder explains each syndrome with the fewest symptoms, and among the answers that are
possible in this way it gives one that the most explanations have: for every list of different lightest explanations with the
same observables there is a list of at least the same length of different lightest explanations with the observables `D s`.
Explanations are different if they differ in an edge of the graph. -/
def Majority (G : Graph) (D : Nat → Nat) : Prop :=
  ∀ s, (∃ x, G.syndrome x = s) → ∀ (o : Nat) (l : List Choice), l.Pairwise (fun x y => ∃ i < G.length, x i ≠ y i) →
    (∀ x ∈ l, G.Best s x ∧ G.observables x = o) →
    ∃ l' : List Choice, l'.Pairwise (fun x y => ∃ i < G.length, x i ≠ y i) ∧
      (∀ x ∈ l', G.Best s x ∧ G.observables x = D s) ∧ l.length ≤ l'.length

/-- A syndrome that can be explained has a lightest explanation. -/
private theorem exists_best {G : Graph} {s : Nat} {x : Choice} (hx : G.syndrome x = s) : ∃ x, G.Best s x := by
  generalize hw : G.weight x = w
  induction w using Nat.strongRecOn generalizing x with
  | ind w ih =>
    by_cases best : ∀ y, G.syndrome y = s → G.weight x ≤ G.weight y
    · exact ⟨x, hx, fun y hy => best y hy⟩
    · simp only [Classical.not_forall, Nat.not_le] at best
      obtain ⟨y, hy, lt⟩ := best
      exact ih (G.weight y) (hw ▸ lt) hy rfl

/-- A decoder that breaks ties by majority explains each syndrome with the fewest symptoms. -/
theorem Majority.minWeight {G : Graph} {D : Nat → Nat} (M : Majority G D) : MinWeight G D := by
  intro s ⟨x, hx⟩
  obtain ⟨x₀, best⟩ := exists_best hx
  obtain ⟨l', -, all, len⟩ := M s ⟨x, hx⟩ (G.observables x₀) [x₀] (List.pairwise_singleton _ _) (by simpa using best)
  cases l' with
  | nil => simp at len
  | cons x' l' => exact ⟨x', all x' List.mem_cons_self⟩

namespace Halves

/-! ## Pairs of patterns in different groups -/

/-- All patterns of a class. -/
def members (K : List (List (List Nat))) : List (List Nat) := K.flatMap fun g => g

/-- All pairs of an entry of one list and an entry of another one. -/
def product {α β : Type} (l : List α) (k : List β) : List (α × β) := l.flatMap fun a => k.map fun b => (a, b)

/-- All pairs of patterns of a class that are in different groups, in both orders. -/
def cross : List (List (List Nat)) → List (List Nat × List Nat)
  | [] => []
  | g :: K => product g (members K) ++ product (members K) g ++ cross K

theorem mem_product {α β : Type} {l : List α} {k : List β} {p : α × β} : p ∈ product l k ↔ p.1 ∈ l ∧ p.2 ∈ k := by
  simp only [product, List.mem_flatMap, List.mem_map]
  constructor
  · rintro ⟨a, ha, b, hb, rfl⟩; exact ⟨ha, hb⟩
  · rintro ⟨ha, hb⟩; exact ⟨p.1, ha, p.2, hb, rfl⟩

private theorem length_product {α β : Type} (l : List α) (k : List β) : (product l k).length = l.length * k.length := by
  induction l with
  | nil => simp [product]
  | cons a l ih =>
    have : product (a :: l) k = k.map (fun b => (a, b)) ++ product l k := List.flatMap_cons ..
    rw [this, List.length_append, List.length_map, ih, List.length_cons, Nat.succ_mul, Nat.add_comm]

private theorem nodup_product {α β : Type} {l : List α} {k : List β} (hl : l.Nodup) (hk : k.Nodup) :
    (product l k).Nodup := by
  refine List.pairwise_flatMap.2 ⟨fun a _ => List.pairwise_map.2 (hk.imp fun ne e => ne (Prod.mk.inj e).2), ?_⟩
  refine hl.imp fun {a a'} ne x hx y hy e => ?_
  obtain ⟨b, -, rfl⟩ := List.mem_map.1 hx
  obtain ⟨b', -, rfl⟩ := List.mem_map.1 hy
  exact ne (Prod.mk.inj e).1

theorem members_cons (g : List (List Nat)) (K : List (List (List Nat))) : members (g :: K) = g ++ members K :=
  List.flatMap_cons ..

theorem length_members (K : List (List (List Nat))) : (members K).length = total K := by
  induction K with
  | nil => rfl
  | cons g K ih => rw [members_cons, List.length_append, ih, total_cons]

/-- The number of these pairs. -/
theorem length_cross (K : List (List (List Nat))) :
    (cross K).length + (K.map fun g => g.length ^ 2).sum = total K ^ 2 := by
  induction K with
  | nil => rfl
  | cons g K ih =>
    rw [cross, List.length_append, List.length_append, length_product, length_product, length_members, List.map_cons,
      List.sum_cons, total_cons]
    simp only [Nat.pow_two, Nat.add_mul, Nat.mul_add] at ih ⊢
    rw [Nat.mul_comm (total K) g.length]
    omega

/-- Both patterns of such a pair belong to the class. -/
theorem cross_members {K : List (List (List Nat))} {p : List Nat × List Nat} (hp : p ∈ cross K) :
    p.1 ∈ members K ∧ p.2 ∈ members K := by
  induction K with
  | nil => cases hp
  | cons g K ih =>
    rw [members_cons]
    rw [cross, List.mem_append, List.mem_append, mem_product, mem_product] at hp
    rcases hp with (⟨ha, hb⟩ | ⟨ha, hb⟩) | hp
    · exact ⟨List.mem_append_left _ ha, List.mem_append_right _ hb⟩
    · exact ⟨List.mem_append_right _ ha, List.mem_append_left _ hb⟩
    · exact ⟨List.mem_append_right _ (ih hp).1, List.mem_append_right _ (ih hp).2⟩

/-- The patterns of such a pair are in different groups. -/
theorem cross_differ {o : List Nat → Nat} {K : List (List (List Nat))}
    (groups : K.Pairwise fun g g' => ∀ a ∈ g, ∀ b ∈ g', o a ≠ o b) {p : List Nat × List Nat} (hp : p ∈ cross K) :
    o p.1 ≠ o p.2 := by
  induction K with
  | nil => cases hp
  | cons g K ih =>
    obtain ⟨first, rest⟩ := List.pairwise_cons.1 groups
    have other : ∀ a ∈ g, ∀ b ∈ members K, o a ≠ o b := fun a ha b hb => by
      obtain ⟨g', hg', hb⟩ := List.mem_flatMap.1 hb
      exact first g' hg' a ha b hb
    rw [cross, List.mem_append, List.mem_append, mem_product, mem_product] at hp
    rcases hp with (⟨ha, hb⟩ | ⟨ha, hb⟩) | hp
    · exact other _ ha _ hb
    · exact fun e => other _ hb _ ha e.symm
    · exact ih rest hp

/-- No pair occurs twice, if no pattern does. -/
theorem nodup_cross {K : List (List (List Nat))} (nodup : (members K).Nodup) : (cross K).Nodup := by
  induction K with
  | nil => exact List.nodup_nil
  | cons g K ih =>
    rw [members_cons] at nodup
    obtain ⟨hg, hK, apart⟩ := List.nodup_append.1 nodup
    refine List.nodup_append.2 ⟨List.nodup_append.2 ⟨nodup_product hg hK, nodup_product hK hg, fun p hp q hq e => ?_⟩,
      ih hK, fun p hp q hq e => ?_⟩
    · subst e
      exact apart _ (mem_product.1 hp).1 _ (mem_product.1 hq).1 rfl
    · subst e
      rcases List.mem_append.1 hp with hp | hp
      · exact apart _ (mem_product.1 hp).1 _ (cross_members hq).1 rfl
      · exact apart _ (mem_product.1 hp).2 _ (cross_members hq).2 rfl

private theorem length_crosses (𝓐 : List (List (List (List Nat)))) : (𝓐.flatMap cross).length = pairs 𝓐 := by
  induction 𝓐 with
  | nil => rfl
  | cons K 𝓐 ih =>
    have := length_cross K
    have e : pairs (K :: 𝓐) = (total K ^ 2 - (K.map fun g => g.length ^ 2).sum) + pairs 𝓐 := rfl
    rw [List.flatMap_cons, List.length_append, ih, e]; omega

/-! ## Parts of a list -/

theorem length_parts (F : List Nat) (k : Nat) : (parts F k).length = choose F.length k := by
  induction F generalizing k with
  | nil => cases k <;> rfl
  | cons i F ih => cases k with
    | zero => rfl
    | succ k => simp [parts, choose, ih]

/-- The entries of a list with some property are one of its parts. -/
theorem filter_mem_parts (p : Nat → Bool) (F : List Nat) : F.filter p ∈ parts F (F.filter p).length := by
  induction F with
  | nil => simp [parts]
  | cons i F ih =>
    by_cases hi : p i = true
    · rw [List.filter_cons_of_pos hi, List.length_cons, parts]
      exact List.mem_append_left _ (List.mem_map_of_mem ih)
    · rw [List.filter_cons_of_neg hi]
      cases e : (F.filter p).length with
      | zero => rw [List.length_eq_zero_iff.1 e]; simp [parts]
      | succ k => rw [parts]; exact List.mem_append_right _ (e ▸ ih)

/-- The number of pairs of a list with `w` entries and one of its parts with `h` entries. -/
private theorem length_halves {𝓛 : List (List Nat)} {w : Nat} (h : Nat) (shape : ∀ F ∈ 𝓛, F.length = w) :
    (𝓛.flatMap fun F => (parts F h).map fun P => (F, P)).length = 𝓛.length * choose w h := by
  induction 𝓛 with
  | nil => simp
  | cons F 𝓛 ih =>
    rw [List.flatMap_cons, List.length_append, List.length_map, length_parts, shape F List.mem_cons_self,
      ih fun F' hF' => shape F' (List.mem_cons_of_mem F hF'), List.length_cons, Nat.succ_mul, Nat.add_comm]

/-! ## Copies of lemmas that are private in `Union` -/

theorem mem_parts {F P : List Nat} {k : Nat} (h : P ∈ parts F k) : P.Sublist F ∧ P.length = k := by
  induction F generalizing k P with
  | nil => cases k with
    | zero => simp [parts] at h; subst h; simp
    | succ k => simp [parts] at h
  | cons i F ih => cases k with
    | zero => simp [parts] at h; subst h; simp
    | succ k =>
      rw [parts, List.mem_append, List.mem_map] at h
      rcases h with ⟨P, hP, rfl⟩ | h
      · exact ⟨(ih hP).1.cons_cons i, by simp [(ih hP).2]⟩
      · exact ⟨(ih h).1.cons i, (ih h).2⟩

/-- If `y` chooses at least `k` entries, it chooses all entries of some part with `k` entries. -/
theorem exists_part {F : List Nat} {y : Choice} {k : Nat} (h : k ≤ (F.filter y).length) :
    ∃ P ∈ parts F k, ∀ i ∈ P, y i = true := by
  induction F generalizing k with
  | nil => obtain rfl : k = 0 := by simpa using h
           exact ⟨[], by simp [parts], by simp⟩
  | cons i F ih => cases k with
    | zero => exact ⟨[], by simp [parts], by simp⟩
    | succ k =>
      by_cases hi : y i = true
      · obtain ⟨P, hP, all⟩ := ih (k := k) (by simpa [hi] using h)
        exact ⟨i :: P, List.mem_append_left _ (List.mem_map_of_mem hP), by simpa [hi] using all⟩
      · obtain ⟨P, hP, all⟩ := ih (k := k + 1) (by simpa [hi] using h)
        exact ⟨P, List.mem_append_right _ hP, all⟩

private theorem tot_add (m : Nat) (f g : Nat → Nat) : tot m (fun i => f i + g i) = tot m f + tot m g := by
  induction m with
  | zero => rfl
  | succ m ih => simp only [tot, ih]; omega

private theorem tot_eq_length (m : Nat) (z : Choice) : tot m (fun i => (z i).toNat) = ((List.range m).filter z).length := by
  induction m with
  | zero => rfl
  | succ m ih => rw [tot, ih, List.range_succ, List.filter_append]; cases h : z m <;> simp [h]; omega

/-- A list chooses at most as many edges as it has entries. -/
theorem tot_picked_le (m : Nat) (F : List Nat) : tot m (fun i => (picked F i).toNat) ≤ F.length := by
  rw [tot_eq_length]
  exact List.Nodup.length_le_of_subset (List.nodup_range.filter _) fun i hi => by
    simpa [picked] using (List.mem_filter.1 hi).2

/-- If all edges have the same weight, only the number of edges matters. -/
private theorem weight_const {G : Graph} {c : Nat} (weight : ∀ g ∈ G, g.w = c) (x : Choice) : G.weight x = c * G.size x := by
  have : G.weight x = tot G.length fun i => c * (x i).toNat :=
    Graph.weight_eq fun i hi => by rw [weight _ (List.getElem_mem hi)]; cases x i <;> simp
  rw [this, Graph.size]
  generalize G.length = m
  induction m with
  | zero => rfl
  | succ m ih => rw [tot, tot, ih, Nat.mul_add]

/-- If at least half of the weight of `z` has occurred, up to a tolerance that is less than the weight of one edge, then at
least half of its edges have occurred. -/
theorem half_size {G : Graph} {c κ : Nat} (weight : ∀ g ∈ G, g.w = c) (hκ : κ < c) {y z : Choice}
    (h : G.weight (fun i => z i && !y i) ≤ G.weight (fun i => z i && y i) + κ) :
    (G.size z + 1) / 2 ≤ G.size fun i => z i && y i := by
  rw [weight_const weight, weight_const weight] at h
  have split : G.size z = G.size (fun i => z i && y i) + G.size fun i => z i && !y i := by
    simp only [Graph.size, ← tot_add]
    exact tot_congr fun i _ => by cases z i <;> cases y i <;> rfl
  have : G.size (fun i => z i && !y i) ≤ G.size fun i => z i && y i := by
    refine Nat.le_of_not_lt fun lt => ?_
    have := Nat.mul_le_mul_left c (Nat.succ_le_of_lt lt)
    rw [Nat.mul_succ] at this
    omega
  omega

private theorem power_nonneg {T : Rat} (hT : 0 ≤ T) (k : Nat) : 0 ≤ power T k := by
  induction k with
  | zero => exact (by decide : (0 : Rat) ≤ 1)
  | succ k ih =>
    have := Rat.natCast_nonneg (a := k)
    rw [power, Rat.div_def]
    exact Rat.mul_nonneg (Rat.mul_nonneg hT ih) (Rat.le_of_lt (Rat.inv_pos.2 (by grind)))

theorem power_mono {S T : Rat} (hS : 0 ≤ S) (h : S ≤ T) (k : Nat) : power S k ≤ power T k := by
  induction k with
  | zero => exact Rat.le_refl
  | succ k ih =>
    have := Rat.natCast_nonneg (a := k)
    rw [power, power, Rat.div_def, Rat.div_def]
    exact Rat.mul_le_mul_of_nonneg_right (Rat.le_trans (Rat.mul_le_mul_of_nonneg_left ih hS)
      (Rat.mul_le_mul_of_nonneg_right h (power_nonneg (Rat.le_trans hS h) k))) (Rat.le_of_lt (Rat.inv_pos.2 (by grind)))

/-- A product of `k` numbers that are at most `q`. -/
private theorem wgt_le_pow {price : Nat → Rat} {q : Rat} (h₀ : ∀ i, 0 ≤ price i) {F : List Nat} (h : ∀ i ∈ F, price i ≤ q) :
    wgt price F ≤ q ^ F.length := by
  induction F with
  | nil => rw [wgt, List.length_nil, Rat.pow_zero]; exact Rat.le_refl
  | cons i F ih =>
    have hi := h i (by simp)
    have := Rat.mul_le_mul_of_nonneg_left (ih fun j hj => h j (by simp [hj])) (h₀ i)
    have := Rat.mul_le_mul_of_nonneg_right hi (Rat.pow_nonneg (n := F.length) (Rat.le_trans (h₀ i) hi))
    rw [wgt, List.length_cons, Rat.pow_succ]
    grind

/-- A sum of at most `n` terms that are at most `c`. -/
theorem rsum_le_const {α : Type} {l : List α} {f : α → Rat} {c : Rat} {n : Nat} (hc : 0 ≤ c) (h : ∀ a ∈ l, f a ≤ c)
    (hn : l.length ≤ n) : rsum l f ≤ (n : Rat) * c := by
  have : rsum l f ≤ (l.length : Rat) * c := by
    induction l with
    | nil => simp [Rat.zero_mul]
    | cons a l ih =>
      have := h a (by simp)
      have := ih (fun b hb => h b (by simp [hb])) (Nat.le_of_succ_le hn)
      rw [rsum_cons, List.length_cons, Rat.natCast_add]; grind
  exact Rat.le_trans this (Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 hn) hc)

/-- The halves of `N` operators with `w` edges. -/
theorem halves_le {price : Nat → Rat} {q : Rat} (h₀ : ∀ i, 0 ≤ price i) (hq : 0 ≤ q) {w k N : Nat}
    {𝓛 : List (List Nat)} (few : 𝓛.length ≤ N) (h : ∀ F ∈ 𝓛, F.length = w ∧ ∀ i ∈ F, price i ≤ q) :
    rsum (𝓛.flatMap fun F => parts F k) (wgt price) ≤ ((N * choose w k : Nat) : Rat) * q ^ k := by
  rw [rsum_flatMap, Rat.natCast_mul, Rat.mul_assoc]
  have pos := Rat.pow_nonneg (n := k) hq
  refine rsum_le_const (Rat.mul_nonneg Rat.natCast_nonneg pos) (fun F hF => ?_) few
  refine rsum_le_const pos (fun P hP => ?_) (Nat.le_of_eq ((length_parts F k).trans (by rw [(h F hF).1])))
  obtain ⟨sub, len⟩ := mem_parts hP
  exact len ▸ wgt_le_pow h₀ fun i hi => (h F hF).2 i (sub.subset hi)

/-! ## The list is complete -/

section complete
variable {G : Graph} {h : Nat} {win : Nat → Nat} {T lo hi : Nat} {𝓐 : List (List (List (List Nat)))}

private theorem picked_iff {F : List Nat} {i : Nat} : picked F i = true ↔ i ∈ F := List.contains_iff_mem

private theorem xor_eq_zero {a b : Nat} (e : a ^^^ b = 0) : a = b := by
  have := congrArg (· ^^^ b) e
  simpa [Nat.xor_assoc] using this

/-- Two sets of edges that differ in no edge are equal. -/
private theorem eq_of_size_zero {x y : Choice} (hx : ∀ i, x i = true → i < G.length) (hy : ∀ i, y i = true → i < G.length)
    (none : G.size (fun i => x i ^^ y i) = 0) : x = y := by
  obtain ⟨F, -, len, e⟩ := Graph.exists_picked (G := G) (x := fun i => x i ^^ y i) (fun i hi => by
    cases hxi : x i
    · exact hy i (by simpa [hxi] using hi)
    · exact hx i hxi)
  rw [none] at len
  obtain rfl := List.length_eq_zero_iff.1 len
  funext i
  have := congrFun e i
  cases hxi : x i <;> cases hyi : y i <;> simp_all [picked]

/-- **Two small explanations of one syndrome with different observables** make up a logical operator of the smallest size:
they have `h` edges each and no edge in common. -/
theorem operator_of_pair (distance : ∀ z, G.Logical z → 2 * h ≤ G.size z) {x y : Choice}
    (hx : ∀ i, x i = true → i < G.length) (hy : ∀ i, y i = true → i < G.length) (sx : G.size x ≤ h) (sy : G.size y ≤ h)
    (syn : G.syndrome x = G.syndrome y) (obs : G.observables x ≠ G.observables y) :
    G.Logical (fun i => x i ^^ y i) ∧ G.size (fun i => x i ^^ y i) = 2 * h ∧ G.size x = h ∧ G.size y = h ∧
      ∀ i, x i = true → y i = false := by
  have inside : ∀ i, (x i ^^ y i) = true → i < G.length := fun i hi => by
    cases hxi : x i
    · exact hy i (by simpa [hxi] using hi)
    · exact hx i hxi
  obtain ⟨z, hz, part⟩ := Graph.exists_logical (G := G) (x := fun i => x i ^^ y i) inside
    (by rw [Graph.syndrome_xor, syn, Nat.xor_self]) (by rw [Graph.observables_xor]; exact fun e => obs (xor_eq_zero e))
  have big := distance z hz
  have sum := Graph.size_xor G x y
  have less : G.size (fun i => (x i ^^ y i) ^^ z i) + G.size z = G.size (fun i => x i ^^ y i) := Graph.size_without G part
  have same : (fun i => x i ^^ y i) = z := eq_of_size_zero inside hz.inside (by omega)
  have none : G.size (fun i => (x i && y i) ^^ false) = 0 := by simp only [Bool.xor_false]; omega
  have apart := eq_of_size_zero (G := G) (x := fun i => x i && y i) (y := fun _ => false)
    (fun i hi => hx i (by simp at hi; exact hi.1)) (by simp) none
  refine ⟨same ▸ hz, by omega, by omega, by omega, fun i hi => ?_⟩
  have := congrFun apart i
  simpa [hi] using this

private theorem pairwise_mem {α : Type} {R : α → α → Prop} {l : List α} (h : l.Pairwise R) {a b : α} (ha : a ∈ l)
    (hb : b ∈ l) : a = b ∨ R a b ∨ R b a := by
  induction l with
  | nil => cases ha
  | cons c l ih =>
    obtain ⟨first, rest⟩ := List.pairwise_cons.1 h
    rcases List.mem_cons.1 ha with ea | ha' <;> rcases List.mem_cons.1 hb with eb | hb'
    · exact .inl (ea.trans eb.symm)
    · exact .inr (.inl (ea ▸ first _ hb'))
    · exact .inr (.inr (eb ▸ first _ ha'))
    · exact ih rest ha' hb'

/-- Patterns of the list that are the same set are the same pattern. -/
theorem eq_of_picked (H : G.Classes h win T lo hi 𝓐) {a b : List Nat} (ha : a ∈ flat 𝓐) (hb : b ∈ flat 𝓐)
    (e : picked a = picked b) : a = b := by
  rcases pairwise_mem (flat_pairwise H) ha hb with r | r | r
  · exact r
  · exact absurd e r
  · exact absurd e.symm r

/-- The list has every half of every logical operator with `2 * h` symptoms. -/
def Complete (G : Graph) (h : Nat) (𝓐 : List (List (List (List Nat)))) : Prop :=
  ∀ z, G.Logical z → G.size z = 2 * h → ∀ y : Choice, (∀ i, y i = true → z i = true) → G.size y = h →
    ∃ a ∈ flat 𝓐, picked a = y

/-- What a pair of patterns has to do with a logical operator and one of its halves. -/
private def Partner (𝓐 : List (List (List (List Nat)))) (p q : List Nat × List Nat) : Prop :=
  p.1 ∈ flat 𝓐 ∧ p.2 ∈ flat 𝓐 ∧ picked q.1 = (fun i => picked p.1 i ^^ picked p.2 i) ∧ picked q.2 = picked p.1

open DecoderProof.Graph in
/-- **Completeness without a list of the operators.**  No logical operator has fewer than `2 * h` symptoms, and at most `N`
have so many.  Two patterns of one class in different groups make up one of them.  If there are `N * choose (2 * h) h` such
pairs, then every half of every such operator is in the list. -/
theorem _root_.DecoderProof.Graph.Classes.complete (H : G.Classes h win T lo hi 𝓐)
    (distance : ∀ z, G.Logical z → 2 * h ≤ G.size z) {N : Nat} (count : G.AtMost (2 * h) N)
    (all : pairs 𝓐 = N * choose (2 * h) h) : Complete G h 𝓐 := by
  obtain ⟨𝓛, few, shape, listed⟩ := count
  have pattern : ∀ K ∈ 𝓐, ∀ a ∈ members K, a ∈ flat 𝓐 ∧ a.Nodup ∧ a.length = h ∧ ∀ i ∈ a, i < G.length := by
    intro K hK a ha
    obtain ⟨g, hg, hag⟩ := List.mem_flatMap.1 ha
    exact ⟨List.mem_flatMap.2 ⟨K, hK, ha⟩, H.shape K hK g hg a hag⟩
  have one : ∀ p p' q, Partner 𝓐 p q → Partner 𝓐 p' q → p = p' := by
    intro p p' q ⟨a, b, e, f⟩ ⟨a', b', e', f'⟩
    have first : p.1 = p'.1 := eq_of_picked H a a' (f.symm.trans f')
    have second : p.2 = p'.2 := eq_of_picked H b b' (funext fun i => by
      have e₁ : (picked p.1 i ^^ picked p.2 i) = (picked p'.1 i ^^ picked p'.2 i) := congrFun (e.symm.trans e') i
      have e₂ : picked p.1 i = picked p'.1 i := congrFun (f.symm.trans f') i
      rw [e₂] at e₁
      cases h₁ : picked p'.1 i <;> cases h₂ : picked p.2 i <;> cases h₃ : picked p'.2 i <;> simp_all)
    exact Prod.ext first second
  have nodup : (𝓐.flatMap cross).Nodup := by
    refine List.pairwise_flatMap.2 ⟨fun K hK => nodup_cross ?_, H.rising.imp fun {K K'} lt p hp q hq e => ?_⟩
    · exact List.pairwise_flatMap.2 ⟨fun g hg => (H.different K hK g hg).imp fun ne e => ne (by rw [e]),
        (H.groups K hK).imp fun ne a ha b hb e => ne a ha b hb (by rw [e])⟩
    · obtain ⟨g, hg, ha⟩ := List.mem_flatMap.1 (cross_members hp).1
      obtain ⟨g', hg', hb⟩ := List.mem_flatMap.1 (cross_members hq).1
      exact Nat.ne_of_lt (lt g hg _ ha g' hg' _ hb) (by rw [e])
  have partner : ∀ p ∈ 𝓐.flatMap cross, ∃ q ∈ 𝓛.flatMap (fun F => (parts F h).map fun P => (F, P)), Partner 𝓐 p q := by
    intro p hp
    obtain ⟨K, hK, hp⟩ := List.mem_flatMap.1 hp
    obtain ⟨ha, hb⟩ := cross_members hp
    have differ := cross_differ (o := fun a => G.observables (picked a)) (H.groups K hK) hp
    obtain ⟨fa, na, la, ia⟩ := pattern K hK _ ha
    obtain ⟨fb, nb, lb, ib⟩ := pattern K hK _ hb
    obtain ⟨g, hg, hag⟩ := List.mem_flatMap.1 ha
    obtain ⟨g', hg', hbg⟩ := List.mem_flatMap.1 hb
    have syn := H.same K hK g hg _ hag g' hg' _ hbg
    obtain ⟨hz, size, -, -, apart⟩ := operator_of_pair distance (x := picked p.1) (y := picked p.2)
      (fun i hi => ia i (picked_iff.1 hi)) (fun i hi => ib i (picked_iff.1 hi))
      (by rw [Graph.size_picked na ia, la]; exact Nat.le_refl _) (by rw [Graph.size_picked nb ib, lb]; exact Nat.le_refl _)
      syn differ
    obtain ⟨F, hF, e⟩ := listed _ hz size
    have sub : picked (F.filter (picked p.1)) = picked p.1 := funext fun i => by
      rw [Bool.eq_iff_iff, picked_iff, List.mem_filter]
      refine ⟨fun m => m.2, fun m => ⟨picked_iff.1 ?_, m⟩⟩
      rw [← e]; simp [m, apart i m]
    have len : (F.filter (picked p.1)).length = h := by
      rw [← Graph.size_picked (G := G) ((shape F hF).1.sublist List.filter_sublist)
        (fun i hi => ia i (picked_iff.1 (List.mem_filter.1 hi).2)), sub, Graph.size_picked na ia, la]
    exact ⟨(F, F.filter (picked p.1)), List.mem_flatMap.2 ⟨F, hF, List.mem_map.2 ⟨_, len ▸ filter_mem_parts _ F, rfl⟩⟩,
      fa, fb, e.symm, sub⟩
  have short : (𝓛.flatMap fun F => (parts F h).map fun P => (F, P)).length ≤ (𝓐.flatMap cross).length := by
    rw [length_halves h fun F hF => (shape F hF).2, length_crosses, all]
    exact Nat.mul_le_mul_right _ few
  have onto := ((partners one nodup partner).2 short).1
  intro z hz size y part half
  obtain ⟨F, hF, e⟩ := listed z hz size
  have sub : picked (F.filter y) = y := funext fun i => by
    rw [Bool.eq_iff_iff, picked_iff, List.mem_filter]
    refine ⟨fun m => m.2, fun m => ⟨picked_iff.1 ?_, m⟩⟩
    rw [← e]; exact part i m
  have len : (F.filter y).length = h := by
    rw [← Graph.size_picked (G := G) ((shape F hF).1.sublist List.filter_sublist)
      (fun i hi => hz.inside i (part i (List.mem_filter.1 hi).2)), sub, half]
  obtain ⟨p, -, fa, -, -, f⟩ := onto (F, F.filter y)
    (List.mem_flatMap.2 ⟨F, hF, List.mem_map.2 ⟨_, len ▸ filter_mem_parts y F, rfl⟩⟩)
  exact ⟨p.1, fa, f.symm.trans sub⟩

/-- **The other explanations.**  If a set of at most `h` edges has the syndrome of a pattern of a complete list and other
observables, then it is a pattern of the list. -/
theorem Complete.other (C : Complete G h 𝓐) (H : G.Classes h win T lo hi 𝓐) (distance : ∀ z, G.Logical z → 2 * h ≤ G.size z)
    {a : List Nat} (ha : a ∈ flat 𝓐) {x : Choice} (inside : ∀ i, x i = true → i < G.length) (few : G.size x ≤ h)
    (syn : G.syndrome x = G.syndrome (picked a)) (other : G.observables x ≠ G.observables (picked a)) :
    ∃ b ∈ flat 𝓐, picked b = x := by
  obtain ⟨K, hK, hm⟩ := List.mem_flatMap.1 ha
  obtain ⟨g, hg, hag⟩ := List.mem_flatMap.1 hm
  obtain ⟨na, la, ia⟩ := H.shape K hK g hg a hag
  obtain ⟨hz, size, sx, -, apart⟩ := operator_of_pair distance inside (fun i hi => ia i (picked_iff.1 hi)) few
    (by rw [Graph.size_picked na ia, la]; exact Nat.le_refl _) syn other
  exact C _ hz size x (fun i hi => by simp [hi, apart i hi]) sx

end complete

/-! ## The upper bound -/

section above
variable {G : Graph} {h : Nat} {win : Nat → Nat} {T' lo hi : Nat} {𝓐 : List (List (List (List Nat)))}

/-- Only the edges of the graph count. -/
private theorem size_congr {x y : Choice} (e : ∀ i < G.length, x i = y i) : G.size x = G.size y :=
  tot_congr fun i hi => by rw [e i hi]

private theorem size_mono {x y : Choice} (part : ∀ i, x i = true → y i = true) : G.size x ≤ G.size y :=
  tot_mono fun i _ => by
    cases hx : x i
    · exact Nat.zero_le _
    · rw [part i hx]; exact Nat.le_refl _

/-- A sum over a part of a list of numbers that are not negative. -/
private theorem rsum_filter_le {α : Type} {l : List α} {f : α → Rat} (p : α → Bool) (h : ∀ a ∈ l, 0 ≤ f a) :
    rsum (l.filter p) f ≤ rsum l f := by
  induction l with
  | nil => exact Rat.le_refl
  | cons a l ih =>
    have := ih fun b hb => h b (List.mem_cons_of_mem a hb)
    have := h a List.mem_cons_self
    rw [List.filter_cons]
    split
    · rw [rsum_cons, rsum_cons]; grind
    · rw [rsum_cons]; grind

/-- **The upper bound from a complete list**, for a decoder that explains each syndrome with the fewest symptoms and is wrong
on at most `c` patterns of the list.  A failure contains half of a logical operator.  For the smallest operators this is a
pattern of the list: either the decoder is wrong on it, or one more symptom has occurred.  The larger operators are counted
as in `ler_le_union`. -/
theorem ceiling {C : Circuit} {dets obs : List Nat} {price : Nat → Rat} (noise : Symptoms C dets obs price)
    (same : dets = G.map (·.dets) ∧ obs = G.map (·.obs)) {w₁ : Nat} (weight : ∀ g ∈ G, g.w = w₁) (pos : 0 < w₁) {q T : Rat}
    (h₀ : 0 ≤ q) (hq : ∀ i < G.length, price i ≤ q) (hT : rsum (List.range G.length) price ≤ T) {top : Nat} {N : Nat → Nat}
    (counts : ∀ w ≤ top, G.AtMost w (N w)) (H : G.Classes h win T' lo hi 𝓐) (complete : Complete G h 𝓐)
    (distance : ∀ z, G.Logical z → 2 * h ≤ G.size z) {D : Nat → Nat} (hD : MinWeight G D 0) {c : Nat}
    (bad : ((flat 𝓐).filter fun a => decide (D (G.syndrome (picked a)) ≠ G.observables (picked a))).length ≤ c) :
    C.ler D ≤ c * q ^ h + count 𝓐 * q ^ h * T + unionBound q T top fun w => if w ≤ 2 * h then 0 else N w := by
  obtain ⟨𝓛, h𝓛⟩ := Classical.axiomOfChoice (r := fun w 𝓛 => w ≤ top → (𝓛 : List (List Nat)).length ≤ N w ∧
    (∀ F ∈ 𝓛, F.Nodup ∧ F.length = w) ∧ ∀ z, G.Logical z → G.size z = w → ∃ F ∈ 𝓛, z = picked F) fun w => by
      by_cases hw : w ≤ top
      · obtain ⟨𝓛, h⟩ := counts w hw; exact ⟨𝓛, fun _ => h⟩
      · exact ⟨[], fun h => absurd h hw⟩
  let inside (w : Nat) := if w ≤ 2 * h then [] else (𝓛 w).filter fun F => F.all fun i => decide (i < G.length)
  let halves := (List.range (top + 1)).flatMap fun w => (inside w).flatMap fun F => parts F ((w + 1) / 2)
  let bads := (flat 𝓐).filter fun a => decide (D (G.syndrome (picked a)) ≠ G.observables (picked a))
  let more := (flat 𝓐).flatMap fun a => ((List.range G.length).filter fun j => !a.contains j).map fun j => j :: a
  have mem {w : Nat} {F : List Nat} (hF : F ∈ inside w) : F ∈ 𝓛 w ∧ ∀ i ∈ F, i < G.length := by
    by_cases hw : w ≤ 2 * h
    · simp [inside, hw] at hF
    · simpa [inside, hw] using hF
  have pattern : ∀ a ∈ flat 𝓐, a.Nodup ∧ a.length = h ∧ ∀ i ∈ a, i < G.length := by
    intro a ha
    obtain ⟨K, hK, hm⟩ := List.mem_flatMap.1 ha
    obtain ⟨g, hg, hag⟩ := List.mem_flatMap.1 hm
    exact H.shape K hK g hg a hag
  rw [noise.ler_eq D]
  refine Rat.le_trans (noise.mono (B := fun y => ((∃ P ∈ bads, P.Nodup ∧ ∀ i ∈ P, y i = true) ∨
      ∃ P ∈ more, P.Nodup ∧ ∀ i ∈ P, y i = true) ∨ ((∃ P ∈ halves, P.Nodup ∧ ∀ i ∈ P, y i = true) ∨
      ∃ F ∈ subsets G.length ((top + 2) / 2), ∀ i ∈ F, y i = true)) fun y err => ?_) ?_
  · obtain ⟨z, hz, half⟩ := hD.half_same same err
    have half := half_size weight pos half
    obtain ⟨F, nodup, len, e⟩ := Graph.exists_picked hz.inside
    have both : (fun i => z i && y i) = picked (F.filter y) := funext fun i => by
      rw [e, Bool.eq_iff_iff]; simp [picked]
    rw [both] at half
    by_cases small : G.size z = 2 * h
    · -- a pattern of the list has occurred
      obtain ⟨P, hP, all⟩ := exists_part (k := h) (Nat.le_trans (by omega) (Nat.le_trans half (tot_picked_le _ _)))
      obtain ⟨sub, lenP⟩ := mem_parts hP
      have part : ∀ i, picked P i = true → z i = true := fun i hi => by
        rw [e]; exact picked_iff.2 (sub.subset (picked_iff.1 hi))
      have sizeP : G.size (picked P) = h := by
        rw [Graph.size_picked (nodup.sublist sub) fun i hi => hz.inside i (part i (picked_iff.2 hi)), lenP]
      obtain ⟨a, ha, ea⟩ := complete z hz small (picked P) part sizeP
      have occurred : ∀ i ∈ a, y i = true := fun i hi => all i (picked_iff.1 (ea ▸ picked_iff.2 hi))
      obtain ⟨na, la, ia⟩ := pattern a ha
      by_cases other : ∃ j < G.length, y j = true ∧ j ∉ a
      · obtain ⟨j, hj, yj, out⟩ := other
        refine .inl (.inr ⟨j :: a, List.mem_flatMap.2 ⟨a, ha, List.mem_map.2 ⟨j, List.mem_filter.2
          ⟨List.mem_range.2 hj, by simpa using out⟩, rfl⟩⟩, List.nodup_cons.2 ⟨out, na⟩, ?_⟩)
        exact List.forall_mem_cons.2 ⟨yj, occurred⟩
      · have exact : ∀ i < G.length, y i = picked a i := fun i hi => by
          rw [Bool.eq_iff_iff, picked_iff]
          refine ⟨fun yi => Classical.byContradiction fun out => other ⟨i, hi, yi, out⟩, occurred i⟩
        have wrong : D (G.syndrome (picked a)) ≠ G.observables (picked a) := by
          rw [Graph.syndrome_eq, Graph.observables_eq, ← same.1, ← same.2]
          rwa [pick_congr (ds := dets) (x := y) (y := picked a) (fun i hi => exact i (by simpa [same.1] using hi)),
            pick_congr (ds := obs) (x := y) (y := picked a) (fun i hi => exact i (by simpa [same.2] using hi))] at err
        exact .inl (.inl ⟨a, List.mem_filter.2 ⟨ha, by simpa using wrong⟩, na, occurred⟩)
    · have large : 2 * h < G.size z := by have := distance z hz; omega
      by_cases hw : G.size z ≤ top
      · obtain ⟨F', hF', e'⟩ := (h𝓛 _ hw).2.2 z hz rfl
        have both' : picked (F.filter y) = picked (F'.filter y) := both.symm.trans (funext fun i => by
          rw [e', Bool.eq_iff_iff]; simp [picked])
        rw [both'] at half
        obtain ⟨P, hP, all⟩ := exists_part (Nat.le_trans half (tot_picked_le _ _))
        refine .inr (.inl ⟨P, List.mem_flatMap.2 ⟨G.size z, List.mem_range.2 (by omega), List.mem_flatMap.2 ⟨F', ?_, hP⟩⟩,
          ((h𝓛 _ hw).2.1 F' hF').1.sublist (mem_parts hP).1, all⟩)
        have : ∀ i ∈ F', i < G.length := fun i hi => hz.inside i (by rw [e']; simpa [picked] using hi)
        simpa [inside, Nat.not_le.2 large, hF'] using this
      · refine .inr (.inr ?_)
        rcases few_or_many G.length ((top + 2) / 2) y with ⟨j, hj, F', hF', e'⟩ | many
        · obtain ⟨n', l', i'⟩ := mem_subsets hF'
          have : G.size (picked (F.filter y)) ≤ G.size (picked F') := by
            rw [← both, ← size_congr (x := y) e']
            exact size_mono fun i hi => by simp at hi; exact hi.2
          rw [Graph.size_picked n' i', l'] at this
          omega
        · exact many
  · refine Rat.le_trans (noise.either _ _) ?_
    have price0 := noise.price_nonneg
    have qh := Rat.pow_nonneg (n := h) h₀
    have T0 : 0 ≤ rsum (List.range G.length) price := rsum_nonneg fun i _ => price0 i
    have small : ∀ a ∈ flat 𝓐, wgt price a ≤ q ^ h := fun a ha => by
      obtain ⟨-, la, ia⟩ := pattern a ha
      exact la ▸ wgt_le_pow price0 fun i hi => hq i (ia i hi)
    have wgt0 : ∀ a : List Nat, 0 ≤ wgt price a := fun a => by
      induction a with
      | nil => exact (by decide : (0 : Rat) ≤ 1)
      | cons i a ih => exact Rat.mul_nonneg (price0 i) ih
    have e₁ := noise.either (fun y => ∃ P ∈ bads, P.Nodup ∧ ∀ i ∈ P, y i = true)
      (fun y => ∃ P ∈ more, P.Nodup ∧ ∀ i ∈ P, y i = true)
    have e₂ := noise.either (fun y => ∃ P ∈ halves, P.Nodup ∧ ∀ i ∈ P, y i = true)
      (fun y => ∃ F ∈ subsets G.length ((top + 2) / 2), ∀ i ∈ F, y i = true)
    have c₁ := noise.cover bads (A := fun y => ∃ P ∈ bads, P.Nodup ∧ ∀ i ∈ P, y i = true) fun _ h => h
    have c₂ := noise.cover more (A := fun y => ∃ P ∈ more, P.Nodup ∧ ∀ i ∈ P, y i = true) fun _ h => h
    have c₃ := noise.cover halves (A := fun y => ∃ P ∈ halves, P.Nodup ∧ ∀ i ∈ P, y i = true) fun _ h => h
    have c₄ := noise.many G.length ((top + 2) / 2)
    have b₁ : rsum bads (wgt price) ≤ (c : Rat) * q ^ h :=
      rsum_le_const qh (fun a ha => small a (List.mem_filter.1 ha).1) bad
    have b₂ : rsum more (wgt price) ≤ (count 𝓐 : Rat) * (q ^ h * T) := by
      rw [rsum_flatMap]
      refine rsum_le_const (Rat.mul_nonneg qh (Rat.le_trans T0 hT)) (fun a ha => ?_) (Nat.le_of_eq (length_flat 𝓐))
      rw [rsum_map]
      have : rsum ((List.range G.length).filter fun j => !a.contains j) (fun j => wgt price (j :: a))
          = wgt price a * rsum ((List.range G.length).filter fun j => !a.contains j) price := by
        rw [← rsum_mul]; exact rsum_congr fun j _ => Rat.mul_comm ..
      rw [this]
      have le := Rat.le_trans (rsum_filter_le (fun j => !a.contains j) fun j _ => price0 j) hT
      have := Rat.mul_le_mul_of_nonneg_left le (wgt0 a)
      have := Rat.mul_le_mul_of_nonneg_right (small a ha) (Rat.le_trans T0 hT)
      grind
    have b₃ : rsum halves (wgt price) ≤ rsum (List.range (top + 1))
        fun w => (((if w ≤ 2 * h then 0 else N w) * choose w ((w + 1) / 2) : Nat) : Rat) * q ^ ((w + 1) / 2) := by
      rw [rsum_flatMap]
      refine rsum_le fun w hw => ?_
      by_cases low : w ≤ 2 * h
      · have none : inside w = [] := by simp [inside, low]
        rw [none, if_pos low, Nat.zero_mul]
        simp [Rat.zero_mul]
      · obtain ⟨len, ok, _⟩ := h𝓛 w (by have := List.mem_range.1 hw; omega)
        rw [if_neg low]
        refine halves_le price0 h₀ (Nat.le_trans ?_ len) fun F hF => ⟨(ok F (mem hF).1).2, fun i hi =>
            hq i ((mem hF).2 i hi)⟩
        simp only [inside, if_neg low]
        exact List.length_filter_le _ _
    have b₄ := power_mono T0 hT ((top + 2) / 2)
    unfold unionBound
    grind

/-! ## On how many patterns the decoder is wrong -/

/-- The edges of the graph in a choice. -/
private def inner (G : Graph) (x : Choice) : Choice := fun i => decide (i < G.length) && x i

private theorem inner_inside (x : Choice) : ∀ i, inner G x i = true → i < G.length := fun i hi => by
  simp [inner] at hi; exact hi.1

private theorem inner_same (x : Choice) : ∀ i < G.length, inner G x i = x i := fun i hi => by simp [inner, hi]

private theorem syndrome_congr {x y : Choice} (e : ∀ i < G.length, x i = y i) : G.syndrome x = G.syndrome y := by
  rw [Graph.syndrome_eq, Graph.syndrome_eq]; exact pick_congr fun i hi => e i (by simpa using hi)

private theorem observables_congr {x y : Choice} (e : ∀ i < G.length, x i = y i) : G.observables x = G.observables y := by
  rw [Graph.observables_eq, Graph.observables_eq]; exact pick_congr fun i hi => e i (by simpa using hi)

/-- A pattern of the list with the syndrome of a class belongs to this class. -/
private theorem same_class (H : G.Classes h win T' lo hi 𝓐) {K : List (List (List Nat))} (hK : K ∈ 𝓐) {g₀ : List (List Nat)}
    (hg₀ : g₀ ∈ K) {a₀ : List Nat} (ha₀ : a₀ ∈ g₀) {b : List Nat} (hb : b ∈ flat 𝓐)
    (sb : G.syndrome (picked b) = G.syndrome (picked a₀)) : ∃ g ∈ K, b ∈ g := by
  obtain ⟨K', hK', hm⟩ := List.mem_flatMap.1 hb
  obtain ⟨g', hg', hbg⟩ := List.mem_flatMap.1 hm
  rcases pairwise_mem H.rising hK' hK with r | r | r
  · exact ⟨g', r ▸ hg', hbg⟩
  · exact absurd sb (Nat.ne_of_lt (r g' hg' b hbg g₀ hg₀ a₀ ha₀))
  · exact absurd sb.symm (Nat.ne_of_lt (r g₀ hg₀ a₀ ha₀ g' hg' b hbg))

/-- Patterns of a class with the same observables are in the same group. -/
private theorem same_group (H : G.Classes h win T' lo hi 𝓐) {K : List (List (List Nat))} (hK : K ∈ 𝓐)
    {g g' : List (List Nat)}
    (hg : g ∈ K) (hg' : g' ∈ K) {a b : List Nat} (ha : a ∈ g) (hb : b ∈ g')
    (o : G.observables (picked a) = G.observables (picked b)) : g = g' := by
  rcases pairwise_mem (H.groups K hK) hg hg' with r | r | r
  · exact r
  · exact absurd o (r a ha b hb)
  · exact absurd o.symm (r b hb a ha)

/-- All patterns of a class but those of one group. -/
private theorem filter_le {K : List (List (List Nat))} {p : List Nat → Bool} {g : List (List Nat)} (hg : g ∈ K)
    (none : ∀ a ∈ g, p a = false) : ((members K).filter p).length + g.length ≤ total K := by
  induction K with
  | nil => cases hg
  | cons g' K ih =>
    rw [members_cons, List.filter_append, List.length_append, total_cons]
    rcases List.mem_cons.1 hg with e | hg
    · have empty : g'.filter p = [] := List.filter_eq_nil_iff.2 fun a ha => by simp [none a (e ▸ ha)]
      have := List.length_filter_le p (members K)
      rw [length_members] at this
      rw [empty, List.length_nil, e]; omega
    · have := ih hg
      have := List.length_filter_le p g'
      omega

private theorem filter_flat_le {p : List Nat → Bool} {f : List (List (List Nat)) → Nat}
    (each : ∀ K ∈ 𝓐, ((members K).filter p).length ≤ f K) : ((flat 𝓐).filter p).length ≤ (𝓐.map f).sum := by
  induction 𝓐 with
  | nil => exact Nat.zero_le _
  | cons K 𝓐 ih =>
    have e : flat (K :: 𝓐) = members K ++ flat 𝓐 := List.flatMap_cons ..
    have := each K List.mem_cons_self
    have := ih fun K' hK' => each K' (List.mem_cons_of_mem K hK')
    rw [e, List.filter_append, List.length_append, List.map_cons, List.sum_cons]
    omega

private theorem smallest_le {K : List (List (List Nat))} {g : List (List Nat)} (hg : g ∈ K) : smallest K ≤ g.length := by
  have all : ∀ (L : List (List (List Nat))) (b : Nat), g ∈ L → (L.map List.length).foldr min b ≤ g.length := by
    intro L b hL
    induction L with
    | nil => cases hL
    | cons g' L ih =>
      rw [List.map_cons, List.foldr_cons]
      rcases List.mem_cons.1 hL with e | hL
      · rw [e]; exact Nat.min_le_left ..
      · exact Nat.le_trans (Nat.min_le_right ..) (ih hL)
  exact all K _ hg

private theorem largest_le {K : List (List (List Nat))} {n : Nat} (le : ∀ g ∈ K, g.length ≤ n) : largest K ≤ n := by
  induction K with
  | nil => exact Nat.zero_le _
  | cons g K ih =>
    rw [largest_cons]
    exact Nat.max_le.2 ⟨le g List.mem_cons_self, ih fun g' hg' => le g' (List.mem_cons_of_mem g hg')⟩

section fewest
variable {w₁ : Nat} (weight : ∀ g ∈ G, g.w = w₁) (pos : 0 < w₁) (H : G.Classes h win T' lo hi 𝓐) (complete : Complete G h 𝓐)
  (distance : ∀ z, G.Logical z → 2 * h ≤ G.size z)
include weight pos H complete distance

/-- **The answer for the syndrome of a class** is the observables of one of its patterns, if the decoder explains each
syndrome with the fewest symptoms. -/
private theorem answer {D : Nat → Nat} (hD : MinWeight G D) {K : List (List (List Nat))} (hK : K ∈ 𝓐) {g₀ : List (List Nat)}
    (hg₀ : g₀ ∈ K) {a₀ : List Nat} (ha₀ : a₀ ∈ g₀) :
    ∃ g ∈ K, ∃ a ∈ g, G.observables (picked a) = D (G.syndrome (picked a₀)) := by
  obtain ⟨x, best, ox⟩ := hD _ ⟨picked a₀, rfl⟩
  obtain ⟨n₀, l₀, i₀⟩ := H.shape K hK g₀ hg₀ a₀ ha₀
  have flat₀ : a₀ ∈ flat 𝓐 := List.mem_flatMap.2 ⟨K, hK, List.mem_flatMap.2 ⟨g₀, hg₀, ha₀⟩⟩
  have light : G.size (inner G x) ≤ h := by
    have := best.2 (picked a₀) rfl
    rw [weight_const weight, weight_const weight, Graph.size_picked n₀ i₀, l₀, Nat.add_zero] at this
    rw [size_congr (inner_same x)]
    exact Nat.le_of_mul_le_mul_left this pos
  by_cases o : G.observables (inner G x) = G.observables (picked a₀)
  · exact ⟨g₀, hg₀, a₀, ha₀, by rw [← o, observables_congr (inner_same x), ox]⟩
  · obtain ⟨b, hb, eb⟩ := complete.other H distance flat₀ (inner_inside x) light
      (by rw [syndrome_congr (inner_same x), best.1]) o
    obtain ⟨g', hg', hbg⟩ := same_class H hK hg₀ ha₀ hb (by rw [eb, syndrome_congr (inner_same x), best.1])
    exact ⟨g', hg', b, hbg, by rw [eb, observables_congr (inner_same x), ox]⟩

/-- The decoder is wrong on at most `total K - v` patterns of the class `K`, if each group of the class with the answer of
the decoder has at least `v` patterns. -/
private theorem bad_class {D : Nat → Nat} (hD : MinWeight G D) {K : List (List (List Nat))} (hK : K ∈ 𝓐) {v : Nat}
    (least : ∀ g ∈ K, ∀ a ∈ g, G.observables (picked a) = D (G.syndrome (picked a)) → v ≤ g.length) :
    ((members K).filter fun a => decide (D (G.syndrome (picked a)) ≠ G.observables (picked a))).length ≤ total K - v := by
  cases some : members K with
  | nil => exact Nat.zero_le _
  | cons a₀ rest =>
    rw [← some]
    obtain ⟨g₀, hg₀, ha₀⟩ := List.mem_flatMap.1 (some ▸ List.mem_cons_self : a₀ ∈ members K)
    obtain ⟨g, hg, a, ha, oa⟩ := answer weight pos H complete distance hD hK hg₀ ha₀
    have sa := H.same K hK g hg a ha g₀ hg₀ a₀ ha₀
    have := filter_le hg (p := fun a => decide (D (G.syndrome (picked a)) ≠ G.observables (picked a)))
      fun b hb => by
        rw [decide_eq_false_iff_not, Classical.not_not, H.same K hK g hg b hb g₀ hg₀ a₀ ha₀, ← oa]
        exact H.alike K hK g hg a ha b hb
    have := least g hg a ha (by rw [oa, sa])
    omega

/-- A decoder that explains each syndrome with the fewest symptoms is wrong on at most `cheapest` patterns. -/
theorem bad_le_cheapest {D : Nat → Nat} (hD : MinWeight G D) :
    ((flat 𝓐).filter fun a => decide (D (G.syndrome (picked a)) ≠ G.observables (picked a))).length ≤ cheapest 𝓐 :=
  filter_flat_le fun _ hK => bad_class weight pos H complete distance hD hK fun _ hg _ _ _ => smallest_le hg

/-- With ties by majority, no group of a class is larger than the one with the answer of the decoder. -/
private theorem majority_group {D : Nat → Nat} (M : Majority G D) {K : List (List (List Nat))} (hK : K ∈ 𝓐)
    {g : List (List Nat)} (hg : g ∈ K) {a : List Nat} (ha : a ∈ g)
    (oa : G.observables (picked a) = D (G.syndrome (picked a))) {g' : List (List Nat)} (hg' : g' ∈ K) :
    g'.length ≤ g.length := by
  cases e' : g' with
  | nil => exact Nat.zero_le _
  | cons b rest =>
    rw [← e']
    have hb : b ∈ g' := e' ▸ List.mem_cons_self
    by_cases ob : G.observables (picked b) = G.observables (picked a)
    · rw [same_group H hK hg' hg hb ha ob]; exact Nat.le_refl _
    have sb := H.same K hK g' hg' b hb g hg a ha
    have fa : a ∈ flat 𝓐 := List.mem_flatMap.2 ⟨K, hK, List.mem_flatMap.2 ⟨g, hg, ha⟩⟩
    have fb : b ∈ flat 𝓐 := List.mem_flatMap.2 ⟨K, hK, List.mem_flatMap.2 ⟨g', hg', hb⟩⟩
    -- small explanations of the syndrome are patterns of the list
    have listed : ∀ y : Choice, G.syndrome y = G.syndrome (picked a) → G.size (inner G y) ≤ h →
        ∃ c ∈ flat 𝓐, picked c = inner G y := by
      intro y sy few
      by_cases o : G.observables (inner G y) = G.observables (picked a)
      · exact complete.other H distance fb (inner_inside y) few (by rw [syndrome_congr (inner_same y), sy, sb])
          (by rw [o]; exact fun e => ob e.symm)
      · exact complete.other H distance fa (inner_inside y) few (by rw [syndrome_congr (inner_same y), sy]) o
    have shape : ∀ c ∈ flat 𝓐, G.size (picked c) = h := fun c hc => by
      obtain ⟨K₁, hK₁, hm⟩ := List.mem_flatMap.1 hc
      obtain ⟨g₁, hg₁, hc⟩ := List.mem_flatMap.1 hm
      obtain ⟨n₁, l₁, i₁⟩ := H.shape K₁ hK₁ g₁ hg₁ c hc
      rw [Graph.size_picked n₁ i₁, l₁]
    -- so the patterns of the class are lightest explanations
    have best : ∀ c ∈ g', G.Best (G.syndrome (picked a)) (picked c) := fun c hc => by
      have fc : c ∈ flat 𝓐 := List.mem_flatMap.2 ⟨K, hK, List.mem_flatMap.2 ⟨g', hg', hc⟩⟩
      refine ⟨H.same K hK g' hg' c hc g hg a ha, fun y sy => ?_⟩
      rw [weight_const weight, weight_const weight, shape c fc, Nat.add_zero, ← size_congr (inner_same y)]
      refine Nat.mul_le_mul_left _ (Nat.le_of_not_lt fun lt => ?_)
      obtain ⟨c', hc', ec'⟩ := listed y sy (Nat.le_of_lt lt)
      rw [← ec', shape c' hc'] at lt
      exact Nat.lt_irrefl _ lt
    obtain ⟨l', apart, all, len⟩ := M (G.syndrome (picked a)) ⟨picked a, rfl⟩ (G.observables (picked b)) (g'.map picked)
      (List.pairwise_map.2 ((H.different K hK g' hg').imp_of_mem fun {c c'} hc hc' ne =>
          Classical.byContradiction fun no => by
        refine ne (funext fun i => ?_)
        by_cases hi : i < G.length
        · exact Classical.byContradiction fun d => no ⟨i, hi, d⟩
        · have out : ∀ c ∈ g', picked c i = false := fun c hc => by
            rw [Bool.eq_false_iff]
            exact fun m => hi ((H.shape K hK g' hg' c hc).2.2 i (picked_iff.1 m))
          rw [out c hc, out c' hc']))
      (fun x hx => by
        obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hx
        exact ⟨best c hc, H.alike K hK g' hg' c hc b hb⟩)
    rw [List.length_map] at len
    -- the explanations with the answer of the decoder are patterns of the group `g`
    have partner : ∀ x ∈ l'.map (inner G), ∃ c ∈ g, x = picked c := by
      intro x hx
      obtain ⟨x, hx₀, rfl⟩ := List.mem_map.1 hx
      obtain ⟨bx, ox⟩ := all x hx₀
      have few : G.size (inner G x) ≤ h := by
        have := bx.2 (picked a) rfl
        rw [weight_const weight, weight_const weight, shape a fa, Nat.add_zero] at this
        rw [size_congr (inner_same x)]
        exact Nat.le_of_mul_le_mul_left this pos
      obtain ⟨c, hc, ec⟩ := listed x bx.1 few
      obtain ⟨g₁, hg₁, hc₁⟩ := same_class H hK hg ha hc (by rw [ec, syndrome_congr (inner_same x), bx.1])
      have := same_group H hK hg₁ hg hc₁ ha (by rw [ec, observables_congr (inner_same x), ox, oa])
      exact ⟨c, this ▸ hc₁, ec.symm⟩
    have nodup : (l'.map (inner G)).Nodup := List.pairwise_map.2 (apart.imp fun ⟨i, hi, ne⟩ e => ne (by
      have := congrFun e i
      rwa [inner_same _ i hi, inner_same _ i hi] at this))
    have := (partners (R := fun (x : Choice) (c : List Nat) => x = picked c) (fun x x' c e e' => e.trans e'.symm) nodup
      partner).1
    rw [List.length_map] at this
    omega

/-- A decoder that breaks ties by majority is wrong on at most `every` patterns, as few as any decoder. -/
theorem bad_le_every {D : Nat → Nat} (M : Majority G D) :
    ((flat 𝓐).filter fun a => decide (D (G.syndrome (picked a)) ≠ G.observables (picked a))).length ≤ every 𝓐 :=
  filter_flat_le fun _ hK => bad_class weight pos H complete distance M.minWeight hK fun _ hg _ ha oa =>
    largest_le fun _ hg' => majority_group weight pos H complete distance M hK hg ha oa hg'

end fewest

/-- **The upper bound from classes.**  The symptoms of a circuit are the edges of a graph, which all have the same weight.
The list `𝓐` has all halves of the smallest logical operators, which is known from the number of its pairs.  Then the halves
of these operators count only where a decoder that explains each syndrome with the fewest symptoms can be wrong: on at most
`c` patterns, and where one more symptom has occurred. -/
theorem ler_le_classes {C : Circuit} {dets obs : List Nat} {price : Nat → Rat} (noise : Symptoms C dets obs price)
    (same : dets = G.map (·.dets) ∧ obs = G.map (·.obs)) {w₁ : Nat} (weight : ∀ g ∈ G, g.w = w₁) (pos : 0 < w₁) {q T : Rat}
    (h₀ : 0 ≤ q) (hq : ∀ i < G.length, price i ≤ q) (hT : rsum (List.range G.length) price ≤ T) {top : Nat} {N : Nat → Nat}
    (counts : ∀ w ≤ top, G.AtMost w (N w)) (H : G.Classes h win T' lo hi 𝓐) (distance : ∀ z, G.Logical z → 2 * h ≤ G.size z)
    {M : Nat} (lightest : G.AtMost (2 * h) M) (all : pairs 𝓐 = M * choose (2 * h) h) {D : Nat → Nat} (hD : MinWeight G D)
    {c : Nat} (le : cheapest 𝓐 ≤ c) :
    C.ler D ≤ c * q ^ h + count 𝓐 * q ^ h * T + unionBound q T top fun w => if w ≤ 2 * h then 0 else N w :=
  have complete := H.complete distance lightest all
  ceiling noise same weight pos h₀ hq hT counts H complete distance hD
    (Nat.le_trans (bad_le_cheapest weight pos H complete distance hD) le)

/-- **The upper bound for ties by majority.**  The same with `every` in place of `cheapest`: such a decoder is wrong on a
pattern of the list only where every decoder is wrong. -/
theorem ler_le_majority {C : Circuit} {dets obs : List Nat} {price : Nat → Rat} (noise : Symptoms C dets obs price)
    (same : dets = G.map (·.dets) ∧ obs = G.map (·.obs)) {w₁ : Nat} (weight : ∀ g ∈ G, g.w = w₁) (pos : 0 < w₁) {q T : Rat}
    (h₀ : 0 ≤ q) (hq : ∀ i < G.length, price i ≤ q) (hT : rsum (List.range G.length) price ≤ T) {top : Nat} {N : Nat → Nat}
    (counts : ∀ w ≤ top, G.AtMost w (N w)) (H : G.Classes h win T' lo hi 𝓐) (distance : ∀ z, G.Logical z → 2 * h ≤ G.size z)
    {M : Nat} (lightest : G.AtMost (2 * h) M) (all : pairs 𝓐 = M * choose (2 * h) h) {D : Nat → Nat} (hD : Majority G D) :
    C.ler D ≤ every 𝓐 * q ^ h + count 𝓐 * q ^ h * T + unionBound q T top fun w => if w ≤ 2 * h then 0 else N w :=
  have complete := H.complete distance lightest all
  ceiling noise same weight pos h₀ hq hT counts H complete distance hD.minWeight
    (bad_le_every weight pos H complete distance hD)

end above

end Halves
end LerProof
