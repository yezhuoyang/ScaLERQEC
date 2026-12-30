import LogicalQ.NearCount
/-!
# The ways that leave the memory, for a decoder with other weights

`EveryShort` leaves out the ways that begin in a memory and go on before its first or after its last round.  Here is the same with the slack `c` of `NearCount`: the kernel counts
the ways that stay in a short memory (`spinsNear`), and `net_every_near` is the upper end for every number of rounds.
-/
namespace LerProof
open DecoderProof
namespace Memory
variable {W : Weights} {d s c : Nat}

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl
private theorem one_pow_ (n : Nat) : (1 : Rat) ^ n = 1 := by
  induction n with
  | zero => exact Rat.pow_zero _
  | succ n ih => rw [Rat.pow_succ, ih, Rat.mul_one]

section
variable {γ : Type}
variable (W d s c) in
/-- `spins`, with the slack `c` -/
noncomputable def spinsNear (M z b : Nat) (k : List Nat → γ) : γ :=
  force (z ^ (b + 1)) fun B => force (digitsOf d s B) fun v => force (v * (2 * s + 1)) fun v₁ => force (v₁ * (2 * d + 1)) fun v₂ =>
  force (v₂ * (d - 1) + (v₁ * d + v * s)) fun o =>
  table W d (s + d) fun T =>
  each (fun i k => force (2 * d - 2 - i) fun x => each (fun j k => force (2 * d - j) fun y => each (fun l k =>
    force (z ^ nth (2 * s + y - l) (nths y (nths x T)) % B) k) (List.range (2 * s + 1)) k) (List.range (2 * d + 1)) k) (List.range (2 * d - 1)) fun R =>
  planes v v₁ v₂ R fun H => force H fun H =>
  each (fun l k => each (fun a k => cond (decide (1 ≤ l ∧ Column d l a)) (each (fun (m : Move) k => force (m.fee * z ^ m.spare) fun c => force m.up fun up =>
    m.to.rec (k (c, up, d, 0)) fun Q => force Q.1 fun l => force Q.2 fun a => k (c, up, l, a)) (moves W d (l, a)) k) (k [])) (List.range (d + 1)) k) (List.range d) fun L =>
  each (fun l k => force (z ^ W.near l) k) (List.range d) fun E =>
  each (fun (t : Nat) k => each (fun (m : Move) k => force (within s t m * z ^ m.spare) fun c =>
    m.to.rec (k (c, d, 0)) fun Q => force Q.1 fun l => force Q.2 fun a => k (c, l, a)) (nearMoves W d) k) (List.range (s + 1)) fun N =>
  each (fun t k => force t k) (List.range (s + 1)) fun ts =>
  each (fun l k => each (fun _ k => each (fun _ k => force (cond (Nat.beq l d) 1 (z ^ W.far d l)) k) ts k) (List.range (d + 1)) k) (List.range (d + 1)) fun S =>
  each (fun a k => force a k) (spin d s v v₁ v₂ o B H L E N ts M S) fun A =>
  each (fun n k => force (nth n A % z ^ ((n + 1) * W.top + c + 1) % (z - 1)) k) (List.range M) k

private theorem each_self (l : List Nat) (k : List Nat → γ) : each (fun a k => force a k) l k = k l := by
  rw [each_eq (g := fun a => a) (fun _ _ => force_eq _ _), List.map_id']

/-- The lists that `spin` gets. -/
theorem spins_lists_near (M z b : Nat) (k : List Nat → γ) : spinsNear W d s c M z b k =
    k ((List.range M).map fun n => nth n (spin d s (digitsOf d s (z ^ (b + 1))) (digitsOf d s (z ^ (b + 1)) * (2 * s + 1)) (digitsOf d s (z ^ (b + 1)) * (2 * s + 1) * (2 * d + 1))
      (digitsOf d s (z ^ (b + 1)) * (2 * s + 1) * (2 * d + 1) * (d - 1) + (digitsOf d s (z ^ (b + 1)) * (2 * s + 1) * d + digitsOf d s (z ^ (b + 1)) * s)) (z ^ (b + 1))
      (nsum3 (2 * d - 1) (2 * d + 1) (2 * s + 1) fun i j k => gapOf W d s z (z ^ (b + 1)) i j k * (2 ^ digitsOf d s (z ^ (b + 1))) ^ slotIn d s i j k)
      ((List.range d).map fun l => (List.range (d + 1)).map fun a => cellOf W d z l a) ((List.range d).map fun l => z ^ W.near l)
      ((List.range (s + 1)).map fun t : Nat => (nearMoves W d).map fun m => (within s t m * z ^ m.spare, spotOf d m.to)) (List.range (s + 1)) M
      (cubeOf (d + 1) (d + 1) (s + 1) fun l _ _ => cond (Nat.beq l d) 1 (z ^ W.far d l))) % z ^ ((n + 1) * W.top + c + 1) % (z - 1)) := by
  rw [spinsNear, force_eq, force_eq, force_eq, force_eq, force_eq, table_eq]
  generalize z ^ (b + 1) = B
  generalize digitsOf d s B = v
  rw [each_eq (g := fun i => (List.range (2 * d + 1)).map fun j => (List.range (2 * s + 1)).map fun l =>
      z ^ nth (2 * s + (2 * d - j) - l) (nths (2 * d - j) (nths (2 * d - 2 - i) (tableOf W d (s + d)))) % B) fun i k => ?gaps,
    show ((List.range (2 * d - 1)).map fun i => (List.range (2 * d + 1)).map fun j => (List.range (2 * s + 1)).map fun l =>
      z ^ nth (2 * s + (2 * d - j) - l) (nths (2 * d - j) (nths (2 * d - 2 - i) (tableOf W d (s + d)))) % B) =
      cubeOf (2 * d - 1) (2 * d + 1) (2 * s + 1) (gapOf W d s z B) from ?table,
    planes_eq, force_eq, each_eq (g := fun l => (List.range (d + 1)).map fun a => cellOf W d z l a) fun l k => ?cells, each_eq (g := fun l => z ^ W.near l) fun _ _ => force_eq ..,
    each_eq (g := fun t : Nat => (nearMoves W d).map fun m => (within s t m * z ^ m.spare, spotOf d m.to)) fun t k => ?near, each_self,
    each_eq (g := fun l => (List.range (d + 1)).map fun _ => (List.range (s + 1)).map fun _ => cond (Nat.beq l d) 1 (z ^ W.far d l)) fun l k => ?first, each_self,
    each_eq (g := fun n => nth n _ % _ % _) fun _ _ => force_eq ..]
  · rfl
  case gaps => rw [force_eq]; exact each_eq (fun j k => by rw [force_eq]; exact each_eq (fun _ _ => force_eq ..) _ _) _ _
  case table =>
    refine List.map_congr_left fun i hi => List.map_congr_left fun j hj => List.map_congr_left fun l hl => ?_
    have := List.mem_range.1 hi; have := List.mem_range.1 hj; have := List.mem_range.1 hl
    rw [tableOf, nths_map _ _ (by omega), nths_map _ _ (by omega), nth_map _ _ (by omega)]; rfl
  case cells =>
    refine each_eq (fun a k => ?_) _ _
    unfold cellOf
    by_cases c : 1 ≤ l ∧ Column d l a
    · rw [if_pos c, decide_eq_true c, cond_true]
      refine each_eq (fun m k => ?_) _ _
      rw [force_eq, force_eq]
      cases m.to with
      | none => rfl
      | some Q => exact (force_eq ..).trans (force_eq ..)
    · rw [if_neg c, decide_eq_false c, cond_false]
  case near =>
    refine each_eq (fun m k => ?_) _ _
    rw [force_eq]
    cases m.to with
    | none => rfl
    | some Q => exact (force_eq ..).trans (force_eq ..)
  case first => exact each_eq (fun _ _ => each_eq (fun _ _ => force_eq ..) _ _) _ _
end

private theorem digits_few (d s B : Nat) : d * (d + 1) * (s + 1) * B * ((2 * d - 1) * (2 * d + 1) * (2 * s + 1) * B) < 2 ^ digitsOf d s B := by
  unfold digitsOf
  generalize d * (d + 1) * (s + 1) = x
  generalize (2 * d - 1) * (2 * d + 1) * (2 * s + 1) = y
  have a := Nat.lt_log2_self (n := B)
  have b := Nat.lt_log2_self (n := x * y)
  rw [show x * B * (y * B) = B * B * (x * y) by ac_rfl, show 2 * Nat.log2 B + 2 + Nat.log2 (x * y) + 1 = (Nat.log2 B + 1) + (Nat.log2 B + 1) + (Nat.log2 (x * y) + 1) by omega,
    Nat.pow_add, Nat.pow_add]
  exact Nat.mul_lt_mul_of_lt_of_lt (Nat.mul_lt_mul_of_lt_of_lt a a) b

/-- **The program computes the ways inside a short memory.** -/
theorem spins_eq_near {γ : Type} (odd : d % 2 = 1) (hd : 2 ≤ d) {M z b : Nat} (z₀ : 0 < z) (long : ∀ n < M, (n + 1) * W.top + c ≤ b)
    (few : ∀ n < M, held W d s (fitting ((n + 1) * W.top + c)) n + 1 < z) (k : List Nat → γ) :
    spinsNear W d s c M z b k = k ((List.range M).map fun n => held W d s (fitting ((n + 1) * W.top + c)) n) := by
  rw [spins_lists_near]
  refine congrArg k (List.map_congr_left fun n hn => ?_)
  have hn := List.mem_range.1 hn
  have ready : Ready W d s z (z ^ (b + 1)) 0 (cubeOf (d + 1) (d + 1) (s + 1) fun l _ _ => cond (Nat.beq l d) 1 (z ^ W.far d l)) := by
    refine ⟨fun Q hQ t ht => ?_, fun t ht => ?_, fun l a t ht => ?_⟩
    · have is := mem_checks.1 hQ
      have a_le : Q.2 < d + 1 := by have := is.2.2; simp only [Column] at this; omega
      rw [look_cube, if_pos ⟨by omega, a_le, by omega⟩, show Nat.beq Q.1 d = false from
        Bool.eq_false_iff.2 fun h => by have := Nat.eq_of_beq_eq_true h; omega]
      simp only [hold, cond_false, Nat.zero_add]
    · rw [look_cube, if_pos ⟨by omega, by omega, by omega⟩, show Nat.beq d d = true from Nat.beq_refl d]
      simp only [hold, cond_true, Nat.pow_zero]
    · rw [look_cube, if_neg (by omega)]
  have all := spin_held (W := W) odd hd (Nat.pow_pos z₀) (digits_few d s (z ^ (b + 1))) M 0 _ ready n hn
  rw [Nat.zero_add] at all
  have down : ∀ x, x % z ^ (b + 1) % z ^ ((n + 1) * W.top + c + 1) = x % z ^ ((n + 1) * W.top + c + 1) := fun x =>
    Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow _ (by have := long n hn; omega))
  have low := (held_adds (W := W) (d := d) (s := s) n).low (Z := z) (n := (n + 1) * W.top + c) (few n hn)
  rw [show held W d s (fitting ((n + 1) * W.top + c)) n = _ from low, ← down, all, down]

/-- **The upper end as a count that knows the layers.** -/
theorem net_inside_near {r : Nat} (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {p : Rat} (p₀ : 0 ≤ p)
    {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) {A : Choice → Prop} (all : ∀ e, A e → Crossed W d r c e) :
    ∃ K, Pr A ≤ rsum (List.range K) fun n => (p / 15) ^ (n + 1) * (inside W d r (d + r) (fitting (((n + 1) * W.top + c))) n : Nat) := by
  obtain ⟨K, h⟩ := net_lists_near (r := r) good odd hd p₀ cover all
  have q₀ : 0 ≤ p / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg p₀ (by decide +kernel)
  refine ⟨K, Rat.le_trans h (rsum_le fun n _ => Rat.mul_le_mul_of_nonneg_left ?_ (Rat.pow_nonneg q₀))⟩
  rw [fitting_cast]
  exact starts_inside good odd hd (Nat.le_refl _) n _

variable (W d s c) in
/-- **What the kernel checks for the ways that leave the memory**, with the numbers `N` that it has already.  `M` is how many there are. -/
noncomputable def FewerNear (M : Nat) (ms : List Rat) (N : List Nat) : Bool :=
  force ((d + 1) / 2 - 1) fun k => force (k + ms.length) fun K => force (room (Nat.log2 ((s + 1) * nth (K - 1) N) + 1)) fun z =>
    decide (K ≤ M) && ((List.range K).all fun n => Nat.blt ((s + 1) * nth n N + 1) z) && spinsNear W d s c K z (K * W.top + c) fun C => Below s N C k ms

/-- **What the numbers say about a memory with `r + 1` layers**, for every `r ≥ s`. -/
theorem fewer_near {M : Nat} {ms : List Rat} {N : List Nat} (H : FewerNear W d s c M ms N = true) (odd : d % 2 = 1) (hd : 3 ≤ d)
    (all : ∀ n < M, ∀ J, crossing W d J (upto ((n + 1) * W.top + c)) n ≤ (nth n N : Nat)) {r : Nat} (long : s ≤ r) :
    (d + 1) / 2 - 1 + ms.length ≤ M ∧ ∀ n < (d + 1) / 2 - 1 + ms.length,
      (inside W d r (d + r) (fitting ((n + 1) * W.top + c)) n : Nat) + extra ms ((d + 1) / 2 - 1) n ≤ (r + 1) * (nth n N : Nat) := by
  rw [FewerNear, force_eq, force_eq, force_eq, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at H
  obtain ⟨⟨le, large⟩, H⟩ := H
  generalize room _ = z at large H
  have ways_le : ∀ n < (d + 1) / 2 - 1 + ms.length, ways W d (d + r) (fitting ((n + 1) * W.top + c)) n ≤ nth n N := fun n hn => by
    have := all n (by omega) (d + r)
    rw [fitting_cast, ← ways_cast] at this
    exact Rat.natCast_le_natCast.1 this
  have same : ∀ n, inside W d s (d + r) (fitting ((n + 1) * W.top + c)) n = held W d s (fitting ((n + 1) * W.top + c)) n := fun n =>
    inside_held odd (by omega) (by omega) _ n
  have short : ∀ n < (d + 1) / 2 - 1 + ms.length, held W d s (fitting ((n + 1) * W.top + c)) n ≤ (s + 1) * nth n N := fun n hn => by
    rw [← same]; exact Nat.le_trans (inside_ways ..) (Nat.mul_le_mul_left _ (ways_le n hn))
  have z₀ : 0 < z := by
    have := large 0 (List.mem_range.2 (by omega)); rw [Nat.blt_eq] at this; omega
  rw [spins_eq_near odd (by omega) z₀ (fun n hn => Nat.add_le_add_right (Nat.mul_le_mul_right _ hn) _) fun n hn => ?_] at H
  · refine ⟨le, fun n hn => ?_⟩
    have more : (inside W d r (d + r) (fitting ((n + 1) * W.top + c)) n : Nat) + (s + 1) * nth n N ≤ held W d s (fitting ((n + 1) * W.top + c)) n + (r + 1) * nth n N := by
      have := inside_le (W := W) (d := d) long (d + r) (fitting ((n + 1) * W.top + c)) n
      have := Nat.mul_le_mul_left (r - s) (ways_le n hn)
      obtain ⟨k, rfl⟩ : ∃ k, r = s + k := ⟨r - s, by omega⟩
      rw [Nat.add_sub_cancel_left] at *
      rw [same] at *
      rw [show s + k + 1 = s + 1 + k by omega, Nat.add_mul (s + 1) k]; omega
    have more : ((inside W d r (d + r) (fitting ((n + 1) * W.top + c)) n : Nat) : Rat) + (s + 1) * (nth n N : Nat) ≤
        (held W d s (fitting ((n + 1) * W.top + c)) n : Nat) + (r + 1) * (nth n N : Nat) := by exact_mod_cast more
    by_cases h : n < (d + 1) / 2 - 1
    · rw [extra_below ms h]
      have : ((held W d s (fitting ((n + 1) * W.top + c)) n : Nat) : Rat) ≤ (s + 1) * (nth n N : Nat) := by exact_mod_cast short n hn
      grind
    · have := below_spec ms H (by omega) hn
      rw [nth_map _ _ hn] at this
      grind
  · have := large n (List.mem_range.2 hn); rw [Nat.blt_eq] at this; have := short n hn; omega

/-- **The end on the graph without the ways that leave the memory**, for every `r ≥ s`. -/
theorem net_shorter_near {E F : Reach} {p₀ : Rat} {as ms : List Rat} (H : CountedNear W d c E (Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₀ as) = true)
    (H' : CountedNear W d c F (fun N _ _ => FewerNear W d s c F.errors ms N) = true)
    (odd : d % 2 = 1) (hd : 3 ≤ d) {r : Nat} (long : s ≤ r) {p : Rat} (pos : 0 < p) (small : p ≤ p₀)
    {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) {A : Choice → Prop} (chain : ∀ e, A e → Crossed W d r c e) :
    Pr A ≤ p ^ ((d + 1) / 2) * ((r + 1) * poly as p - poly ms p) := by
  obtain ⟨N, -, -, T, checked, good, -, -, -, -, all⟩ := CountedNear.numbers H' odd hd
  obtain ⟨le, less⟩ := fewer_near checked odd hd (fun n hn J => (all n hn).1 J) long
  obtain ⟨K, sum⟩ := net_inside_near (r := r) good odd hd (Rat.le_of_lt pos) cover chain
  have q₀ : 0 ≤ p / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg (Rat.le_of_lt pos) (by decide +kernel)
  let L := (d + 1) / 2 - 1 + ms.length
  let way (n : Nat) : Rat := if n < L then (nth n N : Nat) else crossing W d (d + r) (upto ((n + 1) * W.top + c)) n
  have way₀ : ∀ n, 0 ≤ way n := fun n => by
    simp only [way]; split
    · exact Rat.natCast_nonneg
    · exact crossing_nonneg (upto_nonneg _) n
  have way_le : ∀ n, ∃ J, way n ≤ crossing W d J (upto ((n + 1) * W.top + c)) n := fun n => by
    simp only [way]; split
    · exact ⟨T, le_of_same (all n (by omega)).2⟩
    · exact ⟨_, Rat.le_refl⟩
  have each : ∀ n, (inside W d r (d + r) (fitting ((n + 1) * W.top + c)) n : Nat) ≤ (r + 1) * way n - extra ms ((d + 1) / 2 - 1) n := fun n => by
    simp only [way]; split
    · next h => have := less n h; grind
    · next h =>
      rw [extra_above ms (by omega)]
      have : ((inside W d r (d + r) (fitting ((n + 1) * W.top + c)) n : Nat) : Rat) ≤ (r + 1) * (ways W d (d + r) (fitting ((n + 1) * W.top + c)) n : Nat) := by
        exact_mod_cast inside_ways (W := W) (d := d) (s := r) (d + r) (fitting ((n + 1) * W.top + c)) n
      rw [ways_cast, ← fitting_cast] at this
      grind
  have wide : rsum (List.range K) (fun n => (p / 15) ^ (n + 1) * (inside W d r (d + r) (fitting ((n + 1) * W.top + c)) n : Nat)) ≤
      rsum (List.range (K + L)) fun n => (p / 15) ^ (n + 1) * (inside W d r (d + r) (fitting ((n + 1) * W.top + c)) n : Nat) :=
    rsum_le_range List.nodup_range (fun a ha => by have := List.mem_range.1 ha; omega) fun n _ => Rat.mul_nonneg (Rat.pow_nonneg q₀) Rat.natCast_nonneg
  have upper := sum_near H odd hd pos small way₀ way_le (K + L)
  have lower := extra_sum p (K + L) ms ((d + 1) / 2 - 1) (by omega)
  rw [show (d + 1) / 2 - 1 + 1 = (d + 1) / 2 by omega] at lower
  have r₀ : (0 : Rat) ≤ r + 1 := by have := Rat.natCast_nonneg (a := r); grind
  have total := rsum_le (l := List.range (K + L)) fun n _ => Rat.mul_le_mul_of_nonneg_left (each n) (Rat.pow_nonneg (n := n + 1) q₀)
  have split : rsum (List.range (K + L)) (fun n => (p / 15) ^ (n + 1) * ((r + 1) * way n - extra ms ((d + 1) / 2 - 1) n)) +
      rsum (List.range (K + L)) (fun n => (p / 15) ^ (n + 1) * extra ms ((d + 1) / 2 - 1) n) = (r + 1) * rsum (List.range (K + L)) fun n => (p / 15) ^ (n + 1) * way n := by
    rw [← rsum_add, ← rsum_mul]; exact rsum_congr fun n _ => by grind
  have upper := Rat.mul_le_mul_of_nonneg_left upper r₀
  grind

/-- **One end for every number of rounds**, also for less than `s`, and for `p = 0`, where nothing happens. -/
theorem net_every_near {E F : Reach} {p₀ : Rat} {as ms : List Rat} (H : CountedNear W d c E (Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₀ as) = true)
    (H' : CountedNear W d c F (fun N _ _ => FewerNear W d s c F.errors ms N) = true)
    (odd : d % 2 = 1) (hd : 3 ≤ d) {r : Nat} {p : Rat} (p₁ : 0 ≤ p) (small : p ≤ p₀)
    {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) {A : Choice → Prop} (chain : ∀ e, A e → Crossed W d r c e) :
    Pr A ≤ p ^ ((d + 1) / 2) * ((r + 1) * poly as p - if s ≤ r then poly ms p else 0) := by
  have r₀ : (0 : Rat) ≤ r + 1 := by have := Rat.natCast_nonneg (a := r); grind
  have half : (d + 1) / 2 = (d + 1) / 2 - 1 + 1 := by omega
  by_cases zero : p = 0
  · obtain ⟨good, -⟩ := CountedNear.numbers H odd hd |>.choose_spec.choose_spec.choose_spec.choose_spec.2
    obtain ⟨K, all⟩ := net_ways_near (r := r) good odd hd p₁ cover chain
    have none (n : Nat) : (0 : Rat) ^ (n + 1) = 0 := by rw [Rat.pow_succ, Rat.mul_zero]
    refine Rat.le_trans all (le_of_same ?_)
    rw [zero, half, none, Rat.zero_mul, (rsum_congr (g := fun _ => 0) fun n _ => by rw [show (0 : Rat) / 15 = 0 by decide +kernel, none, Rat.zero_mul]).trans (rsum_zero _), Rat.mul_zero]
  · have pos : 0 < p := by grind
    split
    · next long => exact net_shorter_near H H' odd hd long pos small cover chain
    · obtain ⟨good, -⟩ := CountedNear.numbers H odd hd |>.choose_spec.choose_spec.choose_spec.choose_spec.2
      obtain ⟨K, all⟩ := net_ways_near (r := r) good odd hd p₁ cover chain
      refine Rat.le_trans all (Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (sum_near H odd hd pos small (fun n => crossing_nonneg (upto_nonneg _) n) (fun n => ⟨_, Rat.le_refl⟩) K) r₀) (le_of_same ?_))
      grind
end Memory
end LerProof
