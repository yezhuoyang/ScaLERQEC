import LerProof.Cycles
/-!
# From the numbers of logical operators to the logical error rate

A decoder that corrects each set of faults with the fewest edges only fails if at least half of the edges of some
irreducible logical operator have occurred (`MinWeight.half_same`).  An operator with `w` edges has `choose w k` halves with
`k = ⌈w / 2⌉` edges, and each of them occurs with probability at most `q ^ k`.  This is the union bound for the operators
with at most `top` edges, of which there are at most `N w` with `w` edges.  For all larger ones together there is a second
way to count: at least `⌈(top + 1) / 2⌉` faults have occurred, whichever they are.

The second half of the file is a test of the bound with natural numbers only, for the kernel (`unionOk`).
-/
namespace LerProof
open DecoderProof

/-! ## Parts of a list -/

/-- All parts of a list that have `k` entries. -/
def parts : List Nat → Nat → List (List Nat)
  | _, 0 => [[]]
  | [], _ + 1 => []
  | i :: F, k + 1 => (parts F k).map (i :: ·) ++ parts F (k + 1)

private theorem length_parts (F : List Nat) (k : Nat) : (parts F k).length = choose F.length k := by
  induction F generalizing k with
  | nil => cases k <;> rfl
  | cons i F ih => cases k with
    | zero => rfl
    | succ k => simp [parts, choose, ih]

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

/-! ## Numbers of edges -/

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

/-- If `y` chooses at least `k` numbers below `n`, it contains a set of `k` of them. -/
theorem exists_subset {n k : Nat} {y : Choice} (h : k ≤ tot n fun i => (y i).toNat) :
    ∃ F ∈ subsets n k, ∀ i ∈ F, y i = true := by
  induction n generalizing k with
  | zero => obtain rfl : k = 0 := by simpa [tot] using h
            exact ⟨[], by simp [subsets], by simp⟩
  | succ n ih => cases k with
    | zero => exact ⟨[], by simp [subsets], by simp⟩
    | succ k =>
      by_cases hn : y n = true
      · obtain ⟨F, hF, all⟩ := ih (k := k) (by simp only [tot, hn, Bool.toNat_true] at h; omega)
        exact ⟨n :: F, List.mem_append_left _ (List.mem_map_of_mem hF), by simpa [hn] using all⟩
      · obtain ⟨F, hF, all⟩ := ih (k := k + 1) (by simpa [tot, hn] using h)
        exact ⟨F, List.mem_append_right _ hF, all⟩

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

/-! ## Sums of probabilities -/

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
private theorem rsum_le_const {α : Type} {l : List α} {f : α → Rat} {c : Rat} {n : Nat} (hc : 0 ≤ c) (h : ∀ a ∈ l, f a ≤ c)
    (hn : l.length ≤ n) : rsum l f ≤ (n : Rat) * c := by
  have : rsum l f ≤ (l.length : Rat) * c := by
    induction l with
    | nil => simp [Rat.zero_mul]
    | cons a l ih =>
      have := h a (by simp)
      have := ih (fun b hb => h b (by simp [hb])) (Nat.le_of_succ_le hn)
      rw [rsum_cons, List.length_cons, Rat.natCast_add]; grind
  exact Rat.le_trans this (Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 hn) hc)

/-! ## The union bound -/

/-- The bound for a decoder that corrects each set of faults with the fewest edges: `N w` logical operators have `w` edges,
for `w ≤ top`, each edge has a price of at most `q`, and all prices together are at most `T`. -/
def unionBound (q T : Rat) (top : Nat) (N : Nat → Nat) : Rat :=
  rsum (List.range (top + 1)) (fun w => ((N w * choose w ((w + 1) / 2) : Nat) : Rat) * q ^ ((w + 1) / 2))
    + power T ((top + 2) / 2)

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

/-- **Union bound for minimum-weight decoding.**  All edges have the same weight, and the tolerance `κ` of the decoder is
less than that.  Then the logical error rate is bounded in terms of the numbers `N w` of logical operators with `w` edges. -/
theorem ler_le_union {C : Circuit} {dets obs : List Nat} {price : Nat → Rat} (noise : Symptoms C dets obs price) {G : Graph}
    (same : dets = G.map (·.dets) ∧ obs = G.map (·.obs)) {c κ : Nat} (weight : ∀ g ∈ G, g.w = c) (hκ : κ < c) {q T : Rat}
    (h₀ : 0 ≤ q) (hq : ∀ i < G.length, price i ≤ q) (hT : rsum (List.range G.length) price ≤ T) {top : Nat} {N : Nat → Nat}
    (count : ∀ w ≤ top, G.AtMost w (N w)) {D : Nat → Nat} (hD : MinWeight G D κ) : C.ler D ≤ unionBound q T top N := by
  obtain ⟨𝓛, h𝓛⟩ := Classical.axiomOfChoice (r := fun w 𝓛 => w ≤ top → (𝓛 : List (List Nat)).length ≤ N w ∧
    (∀ F ∈ 𝓛, F.Nodup ∧ F.length = w) ∧ ∀ z, G.Logical z → G.size z = w → ∃ F ∈ 𝓛, z = picked F) fun w => by
      by_cases hw : w ≤ top
      · obtain ⟨𝓛, h⟩ := count w hw; exact ⟨𝓛, fun _ => h⟩
      · exact ⟨[], fun h => absurd h hw⟩
  -- the operators of size `w`, and their halves
  let inside (w : Nat) := (𝓛 w).filter fun F => F.all fun i => decide (i < G.length)
  let halves := (List.range (top + 1)).flatMap fun w => (inside w).flatMap fun F => parts F ((w + 1) / 2)
  have mem {w : Nat} {F : List Nat} (h : F ∈ inside w) : F ∈ 𝓛 w ∧ ∀ i ∈ F, i < G.length := by
    simpa [inside] using h
  rw [noise.ler_eq D]
  refine Rat.le_trans (noise.mono (B := fun y => (∃ P ∈ halves, P.Nodup ∧ ∀ i ∈ P, y i = true) ∨
    ∃ F ∈ subsets G.length ((top + 2) / 2), ∀ i ∈ F, y i = true) fun y err => ?_) (Rat.le_trans (noise.either _ _) ?_)
  · obtain ⟨z, hz, half⟩ := hD.half_same same err
    have half := half_size weight hκ half
    by_cases hw : G.size z ≤ top
    · obtain ⟨F, hF, e⟩ := (h𝓛 _ hw).2.2 z hz rfl
      have both : (fun i => z i && y i) = picked (F.filter y) := funext fun i => by
        rw [e, Bool.eq_iff_iff]; simp [picked]
      rw [both] at half
      obtain ⟨P, hP, all⟩ := exists_part (Nat.le_trans half (tot_picked_le _ _))
      refine .inl ⟨P, List.mem_flatMap.2 ⟨G.size z, List.mem_range.2 (by omega), List.mem_flatMap.2 ⟨F, ?_, hP⟩⟩,
        ((h𝓛 _ hw).2.1 F hF).1.sublist (mem_parts hP).1, all⟩
      have : ∀ i ∈ F, i < G.length := fun i hi => hz.inside i (by rw [e]; simpa [picked] using hi)
      simpa [inside, hF] using this
    · refine .inr (exists_subset (Nat.le_trans (Nat.le_trans (by omega) half) (tot_mono fun i _ => ?_)))
      cases h : z i <;> simp [h]
  · have few := noise.cover halves (A := fun y => ∃ P ∈ halves, P.Nodup ∧ ∀ i ∈ P, y i = true) fun _ h => h
    have many := noise.many G.length ((top + 2) / 2)
    have price0 := noise.price_nonneg
    have := power_mono (rsum_nonneg fun i _ => price0 i) hT ((top + 2) / 2)
    have : rsum halves (wgt price) ≤ rsum (List.range (top + 1))
        fun w => ((N w * choose w ((w + 1) / 2) : Nat) : Rat) * q ^ ((w + 1) / 2) := by
      rw [rsum_flatMap]
      refine rsum_le fun w hw => ?_
      obtain ⟨len, ok, _⟩ := h𝓛 w (by have := List.mem_range.1 hw; omega)
      exact halves_le price0 h₀ (Nat.le_trans (List.length_filter_le _ _) len) fun F hF =>
        ⟨(ok F (mem hF).1).2, fun i hi => hq i ((mem hF).2 i hi)⟩
    unfold unionBound
    grind

/-- A power of `r ≤ 1` falls with the exponent. -/
private theorem pow_le {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {t n : Nat} (h : t ≤ n) : r ^ n ≤ r ^ t := by
  induction h with
  | refl => exact Rat.le_refl
  | @step n _ ih => have := Rat.mul_le_mul_of_nonneg_left h₁ (Rat.pow_nonneg h₀ (n := n)); rw [Rat.pow_succ]; grind

private theorem mul_pow (r q : Rat) (k : Nat) : (r * q) ^ k = r ^ k * q ^ k := by
  induction k with
  | zero => simp [Rat.pow_zero]
  | succ k ih => rw [Rat.pow_succ, Rat.pow_succ, Rat.pow_succ, ih]; grind

private theorem power_mul (r T : Rat) (k : Nat) : power (r * T) k = r ^ k * power T k := by
  induction k with
  | zero => simp [power, Rat.pow_zero]
  | succ k ih => rw [power, power, ih, Rat.pow_succ]; simp only [Rat.div_def]; grind

/-- **Weaker noise.**  If every logical operator has at least `2 * t - 1` edges, the bound falls at least like the power `t` of
the noise. -/
theorem unionBound_power {q T r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) (hq : 0 ≤ q) (hT : 0 ≤ T) {top t : Nat} {N : Nat → Nat}
    (none : ∀ w, (w + 1) / 2 < t → N w = 0) (low : t ≤ (top + 2) / 2) :
    unionBound (r * q) (r * T) top N ≤ r ^ t * unionBound q T top N := by
  unfold unionBound
  rw [Rat.mul_add, ← rsum_mul, power_mul]
  have rest := Rat.mul_le_mul_of_nonneg_right (pow_le h₀ h₁ low) (power_nonneg hT ((top + 2) / 2))
  suffices h : rsum (List.range (top + 1)) (fun w => ((N w * choose w ((w + 1) / 2) : Nat) : Rat) * (r * q) ^ ((w + 1) / 2)) ≤
      rsum (List.range (top + 1)) (fun w => r ^ t * (((N w * choose w ((w + 1) / 2) : Nat) : Rat) * q ^ ((w + 1) / 2))) by
    grind
  refine rsum_le fun w _ => ?_
  by_cases hw : (w + 1) / 2 < t
  · rw [none w hw, Nat.zero_mul]; simp [Rat.zero_mul, Rat.mul_zero]
  · have := Rat.mul_le_mul_of_nonneg_right (pow_le h₀ h₁ (Nat.le_of_not_lt hw))
      (Rat.mul_nonneg (a := ((N w * choose w ((w + 1) / 2) : Nat) : Rat)) Rat.natCast_nonneg
        (Rat.pow_nonneg hq (n := (w + 1) / 2)))
    rw [mul_pow]; grind

/-! ## The same bound with natural numbers, for the kernel -/

/-- Entry `k` in row `n` of Pascal's triangle.  With `n + 1` bits for each entry, the whole row is one power. -/
def binomial (n k : Nat) : Nat :=
  Nat.mod (Nat.shiftRight (Nat.pow (Nat.succ (Nat.pow 2 (Nat.succ n))) n) (Nat.mul (Nat.succ n) k)) (Nat.pow 2 (Nat.succ n))

private theorem choose_le (n k : Nat) : choose n k ≤ 2 ^ n := by
  induction n generalizing k with
  | zero => cases k <;> simp [choose]
  | succ n ih => cases k with
    | zero => exact Nat.one_le_two_pow
    | succ k => have := ih k; have := ih (k + 1); rw [choose, Nat.pow_succ]; omega

/-- The digits of `(2 ^ s + 1) ^ n` to the base `2 ^ s` are the numbers in row `n`, since multiplying by `2 ^ s + 1` adds the
row to itself, moved by one place. -/
private theorem lane_row {s n : Nat} (hn : n < s) (k : Nat) : lane s ((2 ^ s + 1) ^ n) k = choose n k := by
  induction n generalizing k with
  | zero =>
    have one := lane_single (Nat.one_lt_two_pow (Nat.ne_of_gt hn)) 0 k
    rw [Nat.pow_zero, ← Nat.shiftLeft_zero (n := 1), ← Nat.mul_zero s, one]
    cases k <;> simp [choose]
  | succ n ih =>
    have ih := ih (Nat.lt_of_succ_lt hn)
    have moved (j : Nat) : lane s ((2 ^ s + 1) ^ n <<< s) j = if j < 1 then 0 else choose n (j - 1) := by
      have := lane_shiftLeft s ((2 ^ s + 1) ^ n) 1 j
      rwa [Nat.mul_one, ih] at this
    have small := Nat.pow_lt_pow_right (by decide : 1 < 2) hn
    rw [show (2 ^ s + 1) ^ (n + 1) = (2 ^ s + 1) ^ n + (2 ^ s + 1) ^ n <<< s by
      rw [Nat.pow_succ, Nat.mul_add, Nat.mul_one, Nat.add_comm, Nat.shiftLeft_eq], lane_add fun j => ?_, ih, moved]
    · cases k <;> simp [choose, Nat.add_comm]
    · rw [ih, moved]
      have := choose_le n j; have := choose_le n (j - 1)
      rw [Nat.pow_succ] at small
      split <;> omega

/-- The entry is the number of ways to choose `k` out of `n` things. -/
theorem binomial_eq (n k : Nat) : binomial n k = choose n k := lane_row (Nat.lt_succ_self n) k

/-- The product of the numbers from 1 to `n`. -/
def factorial : Nat → Nat
  | 0 => 1
  | n + 1 => Nat.mul (Nat.succ n) (factorial n)

/-- What `n` operators with `w` edges contribute to the bound for `q = a / b`, times `b ^ K`. -/
def unionTerm (a b K w n : Nat) : Nat :=
  let k := Nat.div (Nat.succ w) 2
  Nat.mul (Nat.mul n (binomial w k)) (Nat.mul (Nat.pow a k) (Nat.pow b (Nat.sub K k)))

/-- **The test for the kernel**: `unionBound (a / b) (c / b) top N ≤ x / y`, with both sides multiplied by `y * b ^ K * K!`.
-/
def unionOk (a b c top : Nat) (N : Nat → Nat) (x y : Nat) : Bool :=
  let K := Nat.div (Nat.add top 2) 2
  let F := factorial K
  let S := tot (Nat.succ top) fun w => unionTerm a b K w (N w)
  Nat.ble 1 b && Nat.ble 1 y
    && Nat.ble (Nat.mul y (Nat.add (Nat.mul F S) (Nat.pow c K))) (Nat.mul x (Nat.mul (Nat.pow b K) F))

private theorem factorial_pos (n : Nat) : 0 < factorial n := by
  induction n with
  | zero => exact Nat.one_pos
  | succ n ih => exact Nat.mul_pos (Nat.succ_pos n) ih

private theorem ratio_pow (a b k : Nat) : ((a : Rat) / b) ^ k = (a : Rat) ^ k / (b : Rat) ^ k := by
  induction k with
  | zero => simp only [Rat.pow_zero]; grind
  | succ k ih => simp only [Rat.pow_succ, Rat.div_def, Rat.inv_mul_rev]; grind

private theorem power_ratio (c b K : Nat) : power ((c : Rat) / b) K = (c : Rat) ^ K / ((b : Rat) ^ K * factorial K) := by
  induction K with
  | zero => rw [show factorial 0 = 1 from rfl]; simp only [power, Rat.pow_zero, Rat.natCast_ofNat]; grind
  | succ K ih =>
    have : ((factorial (K + 1) : Nat) : Rat) = ((K : Rat) + 1) * factorial K := by
      rw [show factorial (K + 1) = (K + 1) * factorial K from rfl, Rat.natCast_mul, Rat.natCast_add]; rfl
    rw [power, ih, this, Rat.pow_succ, Rat.pow_succ]
    simp only [Rat.div_def, Rat.inv_mul_rev]
    grind

/-- One term of the sum. -/
private theorem unionTerm_eq {a b K w : Nat} (hb : 0 < b) (hw : (w + 1) / 2 ≤ K) (n : Nat) :
    ((n * choose w ((w + 1) / 2) : Nat) : Rat) * ((a : Rat) / b) ^ ((w + 1) / 2)
      = (unionTerm a b K w n : Rat) / (b : Rat) ^ K := by
  have e : unionTerm a b K w n = n * choose w ((w + 1) / 2) * (a ^ ((w + 1) / 2) * b ^ (K - (w + 1) / 2)) := by
    rw [← binomial_eq]; rfl
  have b0 : (b : Rat) ≠ 0 := Rat.ne_of_gt (Rat.natCast_pos.2 hb)
  have pos (k : Nat) : (b : Rat) ^ k ≠ 0 := Rat.ne_of_gt (Rat.pow_pos (Rat.natCast_pos.2 hb))
  have split : (b : Rat) ^ K = (b : Rat) ^ ((w + 1) / 2) * (b : Rat) ^ (K - (w + 1) / 2) := by
    rw [← Rat.natCast_pow, ← Rat.natCast_pow, ← Rat.natCast_pow, ← Rat.natCast_mul, ← Nat.pow_add, Nat.add_sub_cancel' hw]
  have p₁ := pos ((w + 1) / 2)
  have p₂ := pos (K - (w + 1) / 2)
  rw [e, ratio_pow, split]
  simp only [Rat.natCast_mul, Rat.natCast_pow]
  generalize (b : Rat) ^ ((w + 1) / 2) = B₁ at *
  generalize (b : Rat) ^ (K - (w + 1) / 2) = B₂ at *
  grind

/-- If the test succeeds, the bound holds. -/
theorem unionOk_sound {a b c top : Nat} {N : Nat → Nat} {x y : Nat} (h : unionOk a b c top N x y = true) :
    unionBound ((a : Rat) / b) ((c : Rat) / b) top N ≤ (x : Rat) / y := by
  simp only [unionOk, Bool.and_eq_true, Nat.ble_eq] at h
  obtain ⟨⟨hb, hy⟩, h⟩ := h
  generalize hK : (top + 2) / 2 = K
  have h : y * (factorial K * tot (top + 1) (fun w => unionTerm a b K w (N w)) + c ^ K) ≤ x * (b ^ K * factorial K) := hK ▸ h
  have sum : rsum (List.range (top + 1))
      (fun w => ((N w * choose w ((w + 1) / 2) : Nat) : Rat) * ((a : Rat) / b) ^ ((w + 1) / 2))
      = (tot (top + 1) (fun w => unionTerm a b K w (N w)) : Nat) / (b : Rat) ^ K := by
    rw [← rsum_tot, Rat.div_def (rsum _ _), Rat.mul_comm, ← rsum_mul]
    refine rsum_congr fun w hw => ?_
    have := List.mem_range.1 hw
    rw [unionTerm_eq (K := K) hb (by omega), Rat.div_def, Rat.mul_comm]
  rw [unionBound, hK, sum, power_ratio]
  generalize tot (top + 1) (fun w => unionTerm a b K w (N w)) = S at h ⊢
  have h := Rat.natCast_le_natCast.2 h
  have hy : (0 : Rat) < y := Rat.natCast_pos.2 hy
  have hF : (0 : Rat) < factorial K := Rat.natCast_pos.2 (factorial_pos K)
  have hB : (0 : Rat) < (b : Rat) ^ K := Rat.pow_pos (Rat.natCast_pos.2 hb)
  simp only [Rat.natCast_mul, Rat.natCast_add, Rat.natCast_pow] at h
  generalize (b : Rat) ^ K = B at *
  generalize (c : Rat) ^ K = C at *
  generalize (factorial K : Rat) = F at *
  refine Rat.le_of_mul_le_mul_right (c := y * (B * F)) ?_ (Rat.mul_pos hy (Rat.mul_pos hB hF))
  have : (S / B + C / (B * F)) * (y * (B * F)) = y * (F * S + C) := by grind
  have : (x : Rat) / y * (y * (B * F)) = x * (B * F) := by grind
  grind

end LerProof
