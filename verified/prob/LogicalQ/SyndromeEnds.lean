import LogicalQ.SyndromeCounts
/-!
# Both ends from the counted sets

`SyndromeCounts.lean` counts for each syndrome.  Here the numbers become ends of `ℙ[B]` with H-groups: the sets with one syndrome and `k` errors are a group, and they get one answer.

* `Split`: of each group, so many sets flip something else than what is answered (or just this), for each answer that a smallest set gives.
* `split_counts`: from the counted classes.  `split_bits`: for many errors, from the sets for which each smallest set flips something else.
* `Derives.split`: the end that follows.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.BySyndrome
open DecoderProof (Graph)

/-- For each syndrome `s`: of the sets with `k` errors and this syndrome, at least `μ s` flip what is answered (`same`), or something else, for each answer that a smallest set gives. -/
def Split (G : Graph) (D : ℕ) (W : List ℕ) (E k : ℕ) (same : Bool) (μ : ℕ → ℕ) : Prop := ∀ s < 2 ^ E, μ s ≤ (alikeAt W E k s).length ∧ ∀ x ∈ alikeAt W E k s, ∀ c, Smallest G ((fromBits (outputs G D) x).syndrome D) c →
  μ s ≤ (alikeAt W E k s).countP fun y => decide ((fromBits (outputs G D) y).logical D = c) == same

section
variable {V W : List ℕ} {E L k s v : ℕ}

theorem ways_pos : 0 < ways V k v ↔ ∃ x < 2 ^ V.length, manyBits V.length x = k ∧ flipBits V x = v := by
  rw [ways_sum, Nat.pos_iff_ne_zero, Ne, Finset.sum_eq_zero_iff]
  constructor
  · intro h
    by_contra none
    exact h fun x hx => if_neg fun both => none ⟨x, Finset.mem_range.1 hx, both⟩
  · rintro ⟨x, hx, both⟩ h
    have := h x (Finset.mem_range.2 hx)
    rw [if_pos both] at this
    exact one_ne_zero this

theorem Shares.perm (perm : V.Perm W) {claim : ℕ × ℕ} (h : Shares W E L k claim) : Shares V E L k claim := by
  have same : ways V = ways W := by funext k v; exact ways_perm perm k v
  simpa only [Shares, Allowed, together, same] using h

/-- Every set with `k` errors has one syndrome. -/
theorem alikeAt_all (q : ℕ → Bool) : ∑ s ∈ Finset.range (2 ^ E), (alikeAt V E k s).countP q = (List.range (2 ^ V.length)).countP fun x => manyBits V.length x == k && q x := by
  simp only [alikeAt, List.countP_filter, range_countP]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [Finset.sum_eq_single_of_mem (flipBits V x % 2 ^ E) (Finset.mem_range.2 (Nat.mod_lt _ (Nat.two_pow_pos E))) fun s _ ne => if_neg fun both => ne ?_]
  · refine if_congr ?_ rfl rfl
    simp only [Bool.and_eq_true, beq_iff_eq, and_true]; exact and_comm
  · simp only [Bool.and_eq_true, beq_iff_eq] at both; exact both.2.2.symm

theorem mem_alikeAt {x : ℕ} : x ∈ alikeAt V E k s ↔ x < 2 ^ V.length ∧ manyBits V.length x = k ∧ flipBits V x % 2 ^ E = s := by
  simp only [alikeAt, List.mem_filter, List.mem_range, Bool.and_eq_true, beq_iff_eq]

theorem as_number (n : ℕ) (x : ℕ → Bool) : ∃ z < 2 ^ n, ∀ j < n, z.testBit j = x j :=
  ⟨Nat.ofBits fun i : Fin n => x i, Nat.ofBits_lt_two_pow _, fun j hj => by rw [Nat.testBit_ofBits_lt _ _ hj]⟩
end

section
variable {G : Graph} {D L K k : ℕ} {u : ℝ} {N : Names}
variable (dets : ∀ e ∈ G, e.dets < 2 ^ D) (names : N.fits (outputs G D) D L = true) (low : ∀ v ∈ outputs G D, v < 2 ^ (D + L))
include dets names low

/-- What `x` flips, from its short name -/
theorem named (x : ℕ → Bool) : G.syndrome x = flipBits N.up (flipsAt N.columns x) % 2 ^ D ∧ G.observables x = flipBits N.up (flipsAt N.columns x) / 2 ^ D := by
  rw [← up_flips names, (outputs_flip dets).1, (outputs_flip dets).2]; exact ⟨rfl, rfl⟩

theorem same_class (x y : ℕ → Bool) : G.syndrome x = G.syndrome y ↔ flipsAt N.columns x % 2 ^ N.bits = flipsAt N.columns y % 2 ^ N.bits := by
  obtain ⟨-, back, shift, small⟩ := Names.fits_iff names
  have hx := flipsAt_lt small (x := x)
  have hy := flipsAt_lt small (x := y)
  have ox := observables_lt dets low x
  have oy := observables_lt dets low y
  rw [(named dets names low x).2] at ox
  rw [(named dets names low y).2] at oy
  rw [(named dets names low x).1, (named dets names low y).1]
  generalize flipsAt N.columns x = a at *
  generalize flipsAt N.columns y = b at *
  constructor
  · intro h
    have xor : flipBits N.up a ^^^ flipBits N.up b = 2 ^ D * (flipBits N.up a / 2 ^ D ^^^ flipBits N.up b / 2 ^ D) := by
      rw [← Nat.div_add_mod (flipBits N.up a ^^^ flipBits N.up b) (2 ^ D), Nat.xor_div_two_pow, Nat.xor_mod_two_pow, h, Nat.xor_self, Nat.add_zero]
    rw [← flipBits_xor, ← shift _ (Nat.xor_lt_two_pow ox oy)] at xor
    have := congrArg (flipBits N.down) xor
    have top : 2 ^ N.bits * (flipBits N.up a / 2 ^ D ^^^ flipBits N.up b / 2 ^ D) < 2 ^ (N.bits + L) := by
      rw [pow_add]; exact Nat.mul_lt_mul_of_pos_left (Nat.xor_lt_two_pow ox oy) (Nat.two_pow_pos _)
    rw [back _ (Nat.xor_lt_two_pow hx hy), back _ top] at this
    have := congrArg (· % 2 ^ N.bits) this
    simp only [Nat.xor_mod_two_pow, Nat.mul_mod_right] at this
    exact eq_of_xor this
  · intro h
    have xor : a ^^^ b = 2 ^ N.bits * (a / 2 ^ N.bits ^^^ b / 2 ^ N.bits) := by
      rw [← Nat.div_add_mod (a ^^^ b) (2 ^ N.bits), Nat.xor_div_two_pow, Nat.xor_mod_two_pow, h, Nat.xor_self, Nat.add_zero]
    have div {c : ℕ} (hc : c < 2 ^ (N.bits + L)) : c / 2 ^ N.bits < 2 ^ L := by rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), Nat.mul_comm, ← pow_add]; exact hc
    have := congrArg (flipBits N.up) xor
    rw [flipBits_xor, shift _ (Nat.xor_lt_two_pow (div hx) (div hy))] at this
    have := congrArg (· % 2 ^ D) this
    simp only [Nat.xor_mod_two_pow, Nat.mul_mod_right] at this
    exact eq_of_xor this

theorem same_all {x y : ℕ → Bool} (h : G.syndrome x = G.syndrome y) : G.observables x = G.observables y ↔ flipsAt N.columns x = flipsAt N.columns y := by
  obtain ⟨-, back, -, small⟩ := Names.fits_iff names
  constructor
  · intro o
    rw [(named dets names low x).1, (named dets names low y).1] at h
    rw [(named dets names low x).2, (named dets names low y).2] at o
    rw [← back _ (flipsAt_lt small (x := x)), ← back _ (flipsAt_lt small (x := y))]
    congr 1
    rw [← Nat.div_add_mod (flipBits N.up (flipsAt N.columns x)) (2 ^ D), h, o, Nat.div_add_mod]
  · intro w; rw [(named dets names low x).2, (named dets names low y).2, w]

omit names low in
/-- A set of errors as a number, and as a choice of edges -/
theorem number_flips (x : ℕ) : (fromBits (outputs G D) x).syndrome D = G.syndrome x.testBit ∧ (fromBits (outputs G D) x).logical D = G.observables x.testBit := by
  rw [Happened.syndrome, Happened.logical, fromBits_flips, flipBits_eq, (outputs_flip dets).1, (outputs_flip dets).2]; exact ⟨rfl, rfl⟩

omit dets low in
theorem number_count (x : ℕ) : manyBits N.columns.length x = G.count x.testBit := by rw [manyBits_eq, count_size, same_length names]

/-- What a smallest set flips is one of the classes that are looked at. -/
theorem smallest_allowed {s c x : ℕ} (hx : x ∈ alikeAt N.columns N.bits k s) (h : Smallest G ((fromBits (outputs G D) x).syndrome D) c) :
    ∃ w < 2 ^ (N.bits + L), w % 2 ^ N.bits = s ∧ Allowed N.columns N.bits L (k + 1) s (w / 2 ^ N.bits) ∧
      ∀ y ∈ alikeAt N.columns N.bits k s, (fromBits (outputs G D) y).logical D = c ↔ flipBits N.columns y = w := by
  obtain ⟨-, -, -, small⟩ := Names.fits_iff names
  obtain ⟨-, size, class'⟩ := mem_alikeAt.1 hx
  obtain ⟨z, h1, h2, h3⟩ := h
  rw [(number_flips dets x).1] at h1 h3
  rw [flipBits_eq] at class'
  have same := (same_class dets names low z x.testBit).1 h1
  have count (y : ℕ → Bool) : ∃ n < 2 ^ N.columns.length, manyBits N.columns.length n = G.count y ∧ flipBits N.columns n = flipsAt N.columns y := by
    obtain ⟨n, hn, bits⟩ := as_number N.columns.length y
    refine ⟨n, hn, ?_, by rw [flipBits_eq]; exact flipsAt_congr bits⟩
    rw [manyBits_eq, count_size, ← same_length names]; exact size_congr bits
  refine ⟨flipsAt N.columns z, flipsAt_lt small, same.trans class', ⟨G.count z, ?_, ?_, fun t lt => ?_⟩, fun y hy => ?_⟩
  · rw [Nat.lt_succ_iff, ← size, number_count names]; exact h3 _ rfl
  · obtain ⟨n, hn, a, b⟩ := count z
    refine ways_pos.2 ⟨n, hn, a, b.trans ?_⟩
    rw [← same.trans class', Nat.mod_add_div]
  · refine Finset.sum_eq_zero fun o _ => Nat.eq_zero_of_not_pos fun pos => ?_
    obtain ⟨n, -, a, b⟩ := ways_pos.1 pos
    have lts : s < 2 ^ N.bits := class' ▸ Nat.mod_lt _ (Nat.two_pow_pos _)
    have : G.syndrome n.testBit = G.syndrome x.testBit := (same_class dets names low _ _).2 (by
      rw [← flipBits_eq, b, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lts, class'])
    have := h3 _ this
    rw [← number_count names, a] at this
    omega
  · obtain ⟨-, -, cy⟩ := mem_alikeAt.1 hy
    rw [(number_flips dets y).2, flipBits_eq, ← h2]
    refine same_all dets names low ((same_class dets names low _ _).2 ?_)
    rw [← flipBits_eq, cy, same.trans class']

/-- **From the counted classes** -/
theorem split_counts {claim : ℕ × ℕ} (h : Shares N.columns N.bits L k claim) : ∃ μ γ : ℕ → ℕ, claim.1 ≤ ∑ s ∈ Finset.range (2 ^ N.bits), μ s ∧ claim.2 ≤ ∑ s ∈ Finset.range (2 ^ N.bits), γ s ∧
    Split G D N.columns N.bits k false μ ∧ Split G D N.columns N.bits k true γ := by
  obtain ⟨μ, γ, a, b, each⟩ := h
  obtain ⟨-, -, -, small⟩ := Names.fits_iff names
  have key : ∀ s < 2 ^ N.bits, ∀ x ∈ alikeAt N.columns N.bits k s, ∀ c, Smallest G ((fromBits (outputs G D) x).syndrome D) c →
      μ s + (alikeAt N.columns N.bits k s).countP (fun y => decide ((fromBits (outputs G D) y).logical D = c)) ≤ (alikeAt N.columns N.bits k s).length ∧
      γ s ≤ (alikeAt N.columns N.bits k s).countP fun y => decide ((fromBits (outputs G D) y).logical D = c) := fun s hs x hx c hc => by
    obtain ⟨w, hw, is, allowed, same⟩ := smallest_allowed dets names low hx hc
    have number : (alikeAt N.columns N.bits k s).countP (fun y => decide ((fromBits (outputs G D) y).logical D = c)) = ways N.columns k w := by
      rw [← alikeAt_ways is]
      exact List.countP_congr fun y hy => by rw [decide_eq_true_eq, beq_iff_eq]; exact same y hy
    have div : w / 2 ^ N.bits < 2 ^ L := by rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), Nat.mul_comm, ← pow_add]; exact hw
    have := (each s hs).2 _ div allowed
    rw [show s + 2 ^ N.bits * (w / 2 ^ N.bits) = w by rw [← is, Nat.mod_add_div]] at this
    rwa [number, alikeAt_length small hs]
  refine ⟨μ, γ, a, b, fun s hs => ⟨by rw [alikeAt_length small hs]; exact (each s hs).1.1, fun x hx c hc => ?_⟩, fun s hs => ⟨by rw [alikeAt_length small hs]; exact (each s hs).1.2, fun x hx c hc => ?_⟩⟩
  · have := (key s hs x hx c hc).1
    have all := List.length_eq_countP_add_countP (fun y => decide ((fromBits (outputs G D) y).logical D = c)) (l := alikeAt N.columns N.bits k s)
    have other : (alikeAt N.columns N.bits k s).countP (fun y => decide ((fromBits (outputs G D) y).logical D = c) == false) =
        (alikeAt N.columns N.bits k s).countP fun y => ¬ decide ((fromBits (outputs G D) y).logical D = c) = true := List.countP_congr fun y _ => by simp
    rw [other]; omega
  · refine (key s hs x hx c hc).2.trans (le_of_eq (List.countP_congr fun y _ => by simp))

variable (short : ∀ x, ∃ y, G.syndrome y = G.syndrome x ∧ G.count y ≤ K)
include short

/-- **From the sets for which each smallest set flips something else, or none does**: `surely` and `perhaps` of `LongSum.lean`. -/
theorem split_bits : ∃ μ γ : ℕ → ℕ, ∑ s ∈ Finset.range (2 ^ N.bits), μ s = setsWith N.columns (surely N.columns N.bits L K).testBit k ∧
    ∑ s ∈ Finset.range (2 ^ N.bits), γ s + setsWith N.columns (perhaps N.columns N.bits L K).testBit k = N.columns.length.choose k ∧
    Split G D N.columns N.bits k false μ ∧ Split G D N.columns N.bits k true γ := by
  have down (y : ℕ) : flipBits N.down (fromBits (outputs G D) y).flips = flipBits N.columns y := by
    obtain ⟨-, back, -, small⟩ := Names.fits_iff names
    have : flipBits (outputs G D) y = flipBits N.up (flipsAt N.columns y.testBit) := by rw [flipBits_eq, up_flips names]
    rw [fromBits_flips, this, back _ (flipsAt_lt small), ← flipBits_eq]
  have alike {s x y : ℕ} (hx : x ∈ alikeAt N.columns N.bits k s) (hy : y ∈ alikeAt N.columns N.bits k s) :
      (fromBits (outputs G D) x).syndrome D = (fromBits (outputs G D) y).syndrome D := by
    rw [(number_flips dets x).1, (number_flips dets y).1, same_class dets names low, ← flipBits_eq, ← flipBits_eq, (mem_alikeAt.1 hx).2.2, (mem_alikeAt.1 hy).2.2]
  refine ⟨fun s => (alikeAt N.columns N.bits k s).countP fun y => (surely N.columns N.bits L K).testBit (flipBits N.columns y),
    fun s => (alikeAt N.columns N.bits k s).countP fun y => !(perhaps N.columns N.bits L K).testBit (flipBits N.columns y), alikeAt_all _, ?_, fun s _ => ⟨List.countP_le_length, fun x hx c hc => ?_⟩, fun s _ => ⟨List.countP_le_length, fun x hx c hc => ?_⟩⟩
  · rw [alikeAt_all, setsWith, ← many_choose, range_countP, range_countP, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun x _ => ?_
    cases (perhaps N.columns N.bits L K).testBit (flipBits N.columns x) <;> simp
  · refine List.countP_mono_left fun y hy bit => ?_
    rw [← down] at bit
    have := (losesAll_bit dets names low short (u := 0) fromBits_possible).2 bit c (alike hx hy ▸ hc)
    simp [this.symm]
  · refine List.countP_mono_left fun y hy bit => ?_
    rw [← down, Bool.not_eq_true'] at bit
    have := fun h => Bool.eq_false_iff.1 bit ((loses_bit dets names low short (u := 0) (T := fromBits (outputs G D) y) fromBits_possible).1 h)
    have : c = (fromBits (outputs G D) y).logical D := by
      by_contra ne; exact this ⟨c, alike hx hy ▸ hc, ne⟩
    simp [this]
omit short

/-- **H-groups** for all sets with one syndrome and `k` errors: they get one answer. -/
theorem Derives.split {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} (hu : 0 ≤ u) (le : u ≤ 1) {B : Run → Prop} {ks : List ℕ} (once : ks.Nodup) {same' : Bool} (μ : ℕ → ℕ → ℕ)
    (h : ∀ k ∈ ks, Split G D N.columns N.bits k same' (μ k))
    (each : ∀ T, Possible (same u (single (outputs G D))) T → T.count ∈ ks → ∀ c, Smallest G (T.syndrome D) c → decide (T.logical D = c) = same' → B ⟨T, some c⟩)
    (answer : ∀ T, Possible (same u (single (outputs G D))) T → T.count ∈ ks → Answer D C words T (Smallest G (T.syndrome D))) :
    Derives (same u (single (outputs G D))) D C words B .ge ((ks.map fun k => ((∑ s ∈ Finset.range (2 ^ N.bits), μ k s : ℕ) : ℝ) * (u ^ k * (1 - u) ^ ((outputs G D).length - k))).sum) := by
  classical
  have len : N.columns.length = (outputs G D).length := by rw [same_length names, outputs, List.length_map]
  set l : List (ℕ × ℕ × List ℕ) := ks.flatMap fun k => (List.range (2 ^ N.bits)).map fun s => (k, μ k s, alikeAt N.columns N.bits k s) with hl
  have mem {y} (hy : y ∈ l) : ∃ k ∈ ks, ∃ s < 2 ^ N.bits, y = (k, μ k s, alikeAt N.columns N.bits k s) := by
    obtain ⟨k, hk, hy⟩ := List.mem_flatMap.1 hy
    obtain ⟨s, hs, rfl⟩ := List.mem_map.1 hy
    exact ⟨k, hk, s, List.mem_range.1 hs, rfl⟩
  have rule := Derives.numbers (D := D) (C := C) (words := words) (B := B) (V := outputs G D) hu le l ?_ ?_ ?_
  · refine .lower (by simp) (fun _ => id) rule (le_of_eq ?_)
    rw [hl, sum_flat]
    refine congrArg List.sum (List.map_congr_left fun k _ => ?_)
    rw [List.map_map, ← list_sum, Nat.cast_list_sum, List.map_map, ← List.sum_map_mul_right]
    rfl
  · rw [hl, List.flatMap_assoc]
    refine List.nodup_flatMap.2 ⟨fun k _ => ?_, ?_⟩
    · rw [List.flatMap_map]
      refine List.nodup_flatMap.2 ⟨fun s _ => List.nodup_range.filter _, ?_⟩
      exact List.nodup_range.imp_of_mem fun {s s'} _ _ ne x hx hx' => ne ((mem_alikeAt.1 hx).2.2.symm.trans (mem_alikeAt.1 hx').2.2)
    · refine once.imp_of_mem fun {k k'} _ _ ne x hx hx' => ne ?_
      obtain ⟨y, hy, hx⟩ := List.mem_flatMap.1 hx
      obtain ⟨s, -, rfl⟩ := List.mem_map.1 hy
      obtain ⟨y', hy', hx'⟩ := List.mem_flatMap.1 hx'
      obtain ⟨s', -, rfl⟩ := List.mem_map.1 hy'
      exact (mem_alikeAt.1 hx).2.1.symm.trans (mem_alikeAt.1 hx').2.1
  · intro y hy x hx
    obtain ⟨k, -, s, -, rfl⟩ := mem hy
    obtain ⟨a, b, -⟩ := mem_alikeAt.1 hx
    rw [len] at a b
    exact ⟨a, b⟩
  · intro y hy
    obtain ⟨k, hk, s, hs, rfl⟩ := mem hy
    have count {x} (hx : x ∈ alikeAt N.columns N.bits k s) : (fromBits (outputs G D) x).count = k := by rw [fromBits_count, ← len, (mem_alikeAt.1 hx).2.1]
    have alike {x y : ℕ} (hx : x ∈ alikeAt N.columns N.bits k s) (hy : y ∈ alikeAt N.columns N.bits k s) :
        (fromBits (outputs G D) y).syndrome D = (fromBits (outputs G D) x).syndrome D := by
      rw [(number_flips dets x).1, (number_flips dets y).1, same_class dets names low, ← flipBits_eq, ← flipBits_eq, (mem_alikeAt.1 hx).2.2, (mem_alikeAt.1 hy).2.2]
    refine ⟨fun x hx z hz => alike hx hz, ?_⟩
    match e : alikeAt N.columns N.bits k s with
    | [] => exact .inl (Nat.le_zero.1 ((h k hk s hs).1.trans (by rw [e]; rfl)))
    | x :: Y =>
      have hx : x ∈ alikeAt N.columns N.bits k s := by rw [e]; exact List.mem_cons_self
      refine .inr ⟨x, List.mem_cons_self, (answer _ fromBits_possible (by rw [count hx]; exact hk)).weaken fun c hc => ?_⟩
      rw [← e]
      refine ((h k hk s hs).2 x hx c hc).trans ?_
      show _ ≤ List.countP _ _
      rw [List.countP_map]
      refine List.countP_mono_left fun y hy is => ?_
      rw [beq_iff_eq] at is
      rw [Function.comp_apply, decide_eq_true_eq]
      exact each _ fromBits_possible (by rw [count hy]; exact hk) c (alike hx hy ▸ hc) is
end
end LogicalQ.Noise.BySyndrome
