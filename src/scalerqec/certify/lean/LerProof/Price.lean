import LerProof.Chain
/-!
# Potentials for the chain search

The potential of a state is assembled from two tables: `K a c` bounds the total price of all runs from `a` to `c`, and
`X h b` bounds the total price of all ways to complete a chain after a run that ended at `h` with slack `b`.  Slacks lie
between `-z` and `cap h`, so the tables are finite.
-/
namespace LerProof
open DecoderProof

/-- The local inequalities for the tables. -/
structure Prices (N : Net) (gap gain : Nat → Nat → Nat) (dip cap : Nat → Nat) (z : Nat) (q : Nat → Rat)
    (K : Nat → Nat → Rat) (X : Nat → Int → Rat) : Prop where
  q_nonneg : ∀ i, 0 ≤ q i
  K_nonneg : ∀ a c, 0 ≤ K a c
  X_nonneg : ∀ h b, 0 ≤ X h b
  dip_le : ∀ a, a ≤ N.near → dip a ≤ z
  /-- Runs: one more fault in front of a run. -/
  K_ge : ∀ a c, a ≤ N.near → a ≠ N.far → c ≤ N.far →
    rsum (N.darts a) (fun d => q d.1 * ((if d.2 = c then 1 else 0) + if d.2 = N.far then 0 else K d.2 c)) ≤ K a c
  X_stop : ∀ h (b : Int), h ≤ N.near → b ≤ cap h → gap h N.far ≤ b + dip N.far → 1 ≤ X h b
  /-- Chains: a gap and a run in front of a completion. -/
  X_ge : ∀ h (b : Int), h ≤ N.near → h ≠ N.far → -z ≤ b → b ≤ cap h → b + dip N.far < gap h N.far →
    rsum (starts N.n gap dip h b)
      (fun a => rsum (List.range (N.n + 1)) fun c => K a c * X c (min (b - gap h a + gain a c) (cap c))) ≤ X h b

/-- The potential. -/
def potential (N : Net) (gain : Nat → Nat → Nat) (cap : Nat → Nat) (K : Nat → Nat → Rat) (X : Nat → Int → Rat) : St → Rat
  | .free h b => X h b
  | .run a c b => X c (min (b + gain a c) (cap c))
      + if c = N.far then 0 else rsum (List.range (N.n + 1)) fun c' => K c c' * X c' (min (b + gain a c') (cap c'))

/-- States the search visits. -/
def Reachable (N : Net) (cap : Nat → Nat) (z : Nat) : St → Prop
  | .free h b => h ≤ N.near ∧ -z ≤ b ∧ b ≤ cap h
  | .run a c b => (a ≤ N.near ∧ a ≠ N.far) ∧ c ≤ N.far ∧ -z ≤ b

/-- A sum against a unit vector. -/
theorem rsum_unit {n c : Nat} (hc : c < n) (f : Nat → Rat) :
    rsum (List.range n) (fun i => (if c = i then 1 else 0) * f i) = f c := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [List.range_succ, rsum_append, rsum_cons, rsum_nil]
    rcases Nat.lt_succ_iff_lt_or_eq.1 hc with h | rfl
    · rw [ih h, if_neg (Nat.ne_of_lt h)]; grind
    · have : ∀ i ∈ List.range c, (if c = i then 1 else 0) * f i = 0 := fun i hi => by
        rw [if_neg (Nat.ne_of_gt (List.mem_range.1 hi)), Rat.zero_mul]
      rw [rsum_congr this, rsum_zero, if_pos rfl]; grind

/-- A run begins at a detector or at the near side. -/
theorem tails_start {n h a : Nat} (ha : a ∈ tails n h) : a ≤ n + 1 ∧ a ≠ n := by grind [tails]

/-- A fault leads to a detector or to the far side. -/
theorem Net.Ok.dart_le {N : Net} (hN : N.Ok) {a : Nat} {d : Nat × Nat} (hd : d ∈ N.darts a) : d.2 ≤ N.far := by
  have h := Net.mem_darts.1 hd
  grind [Net.Uses, hN.u_le _ h.1, hN.v_le _ h.1]

/-- One more fault in front of a run, when a run that ends at `c` is worth `Y c`. -/
theorem Prices.fault {N : Net} (hN : N.Ok) {gap gain : Nat → Nat → Nat} {dip cap : Nat → Nat} {z : Nat} {q : Nat → Rat}
    {K : Nat → Nat → Rat} {X : Nat → Int → Rat} (h : Prices N gap gain dip cap z q K X) {a : Nat} (ha : a ≤ N.near ∧ a ≠ N.far) {Y : Nat → Rat}
    (hY : ∀ c, 0 ≤ Y c) :
    rsum (N.darts a) (fun d => q d.1 *
        (Y d.2 + if d.2 = N.far then 0 else rsum (List.range (N.n + 1)) fun c => K d.2 c * Y c))
      ≤ rsum (List.range (N.n + 1)) fun c => K a c * Y c := by
  have row : ∀ d ∈ N.darts a, q d.1 *
        (Y d.2 + if d.2 = N.far then 0 else rsum (List.range (N.n + 1)) fun c => K d.2 c * Y c)
      = rsum (List.range (N.n + 1)) fun c =>
        Y c * (q d.1 * ((if d.2 = c then 1 else 0) + if d.2 = N.far then 0 else K d.2 c)) := by
    intro d hd
    rw [← rsum_unit (Nat.lt_succ_of_le (hN.dart_le hd)) Y]
    split
    · rw [Rat.add_zero, ← rsum_mul]; exact rsum_congr fun c _ => by grind
    · rw [← rsum_add, ← rsum_mul]; exact rsum_congr fun c _ => by grind
  rw [rsum_congr row, rsum_comm]
  refine rsum_le fun c hc => ?_
  rw [rsum_mul, Rat.mul_comm]
  exact Rat.mul_le_mul_of_nonneg_right (h.K_ge a c ha.1 ha.2 (by grind)) (hY c)

/-- The potential is a super-invariant of the chain search. -/
theorem Prices.super {N : Net} (hN : N.Ok) {gap gain : Nat → Nat → Nat} {dip cap : Nat → Nat} {z : Nat} {q : Nat → Rat}
    {K : Nat → Nat → Rat} {X : Nat → Int → Rat} (h : Prices N gap gain dip cap z q K X) :
    Super (chain N gap gain dip cap) q (Reachable N cap z) (potential N gain cap K X) where
  nonneg := by
    rintro (⟨g, b⟩ | ⟨a, c, b⟩) _
    · exact h.X_nonneg g b
    · refine Rat.add_nonneg (h.X_nonneg _ _) ?_
      split
      · exact Rat.le_refl
      · exact rsum_nonneg fun _ _ => Rat.mul_nonneg (h.K_nonneg _ _) (h.X_nonneg _ _)
  stay := by
    rintro (⟨g, b⟩ | ⟨a, c, b⟩) hs _ m hm <;> simp only [chain] at hm
    · split at hm
      · simp at hm
      · simp only [List.mem_flatMap, List.mem_map] at hm
        obtain ⟨a, ha, d, hd, rfl⟩ := hm
        obtain ⟨ha, low⟩ := List.mem_filter.1 ha
        have := h.dip_le a (tails_start ha).1
        have low := of_decide_eq_true low
        exact ⟨tails_start ha, hN.dart_le hd, by omega⟩
    · simp only [List.mem_cons, List.mem_map] at hm
      obtain rfl | ⟨d, hd, rfl⟩ := hm
      · have := hs.2.2
        exact ⟨Nat.le_succ_of_le hs.2.1, by omega, by omega⟩
      · exact ⟨hs.1, hN.dart_le hd, hs.2.2⟩
  stop := by
    rintro (⟨g, b⟩ | ⟨a, c, b⟩) hs hst
    · exact h.X_stop g b hs.1 hs.2.2 (of_decide_eq_true hst)
    · simp [chain] at hst
  step := by
    rintro (⟨g, b⟩ | ⟨a, c, b⟩) hs hst <;> simp only [chain]
    · split
      · exact h.X_nonneg g b
      · rename_i hg
        simp only [rsum_flatMap, rsum_map]
        refine Rat.le_trans (rsum_le fun a ha => ?_)
          (h.X_ge g b hs.1 hg hs.2.1 hs.2.2 (Int.not_le.1 (of_decide_eq_false hst)))
        exact h.fault hN (tails_start (List.mem_filter.1 ha).1) fun _ => h.X_nonneg _ _
    · simp only [rsum_cons, rsum_map, fee, Rat.one_mul]
      refine Rat.add_le_add_left.2 ?_
      split
      · rename_i hc
        have : N.darts c = [] := List.eq_nil_iff_forall_not_mem.2 fun d hd => (Net.mem_darts.1 hd).2.2.1 hc
        rw [this]; exact Rat.le_refl
      · rename_i hc
        exact h.fault hN ⟨Nat.le_succ_of_le hs.2.1, hc⟩ fun _ => h.X_nonneg _ _

/-- **The matching theorem.**  The probability of the patterns on which some light correction is wrong is at most the
potential of the start. -/
theorem Prices.bound {N : Net} (hN : N.Ok) {δ κ : Nat} {gap gain : Nat → Nat → Nat} {dip cap : Nat → Nat} {z : Nat}
    (tab : Table N δ κ gap gain dip cap) {q : Nat → Rat} {K : Nat → Nat → Rat} {X : Nat → Int → Rat}
    (h : Prices N gap gain dip cap z q K X) {ps : List Rat} (law : Law ps) (hq : ∀ i, ps.getD i 0 ≤ q i) :
    Pr ps (N.Bad κ) ≤ X N.near 0 :=
  explore law hq (h.super hN) (2 * N.m + 2) (.free N.near 0) ⟨Nat.le_refl _, by omega, by omega⟩ fun e he => by
    obtain ⟨F, hF, hn, hs⟩ := chain_cover hN tab e he
    exact ⟨F, hF, hn, fun i hi => (hs i hi).2⟩

end LerProof
