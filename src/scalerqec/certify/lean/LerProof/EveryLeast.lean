import LerProof.EveryWindow
/-!
# The lower end with all straight ways, for a given distance and every number of rounds

The `r + 1` layers of the memory have `(r + 1) / (s + 1)` windows of `s` rounds without a common flip, and so (`Loses.piece`) every decoder loses at least

    (1 - (1 - 2 A) ^ ((r + 1) / (s + 1))) / 2,    A = c * (p / p₀) ^ ((d + 1) / 2),    for every p ≤ p₀.

The number `c` is what the pairs of `window_pairs` have together at `p₀`.  `Straight d s p₀ c` is what the kernel computes: the two sums over all ways
of a window (`number`), the flips that must not happen, and the inequality for `c`.  `memory_straight` is the theorem for the circuit.
-/
namespace LerProof.Memory.Ways
open DecoderProof

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

variable {d r s t : Nat} {x : Rat} {W : List Entry}

/-! ## All windows of a memory -/

theorem four_or_ten (n : Nat) : ∀ t, ∀ e ∈ flipsFrom d t n, e.1 = 4 ∨ e.1 = 10 := by
  have data (t : Nat) : ∀ e ∈ dataFlips d t, e.1 = 4 ∨ e.1 = 10 := fun e he => by
    obtain ⟨q, _, rfl⟩ := List.mem_map.1 he; exact .inr rfl
  have step (t s : Nat) : ∀ e ∈ stepFlips d t s, e.1 = 4 ∨ e.1 = 10 := fun e he => by
    rcases List.mem_append.1 he with he | he
    · obtain ⟨g, _, he⟩ := List.mem_flatMap.1 he
      simp only [List.mem_cons, List.not_mem_nil, or_false] at he
      rcases he with rfl | rfl | rfl <;> exact .inl rfl
    · obtain ⟨q, _, rfl⟩ := List.mem_map.1 he; exact .inr rfl
  induction n with
  | zero => exact data
  | succ n ih =>
    intro t e he
    simp only [flipsFrom, roundFlips, List.mem_append] at he
    rcases he with he | (he | he | he | he) | he
    · exact data _ e he
    all_goals first | exact step _ _ e he | exact ih _ e he

/-- **Windows without a common flip**, one after the other. -/
theorem windows {Λ : Nat} {A : Rat} (x₀ : 0 ≤ x) (x₁ : 10 * x ≤ 1) (one : ∀ t, Loses (flipping ((flipsFrom d t s).map (Entry.flip d r x))) Λ A) (M : Nat) :
    ∀ n t, M * (s + 1) ≤ n + 1 → Loses (flipping ((flipsFrom d t n).map (Entry.flip d r x))) Λ ((1 - (1 - 2 * A) ^ M) / 2) := by
  have none {l : List Entry} (h : ∀ e ∈ l, e.1 = 4 ∨ e.1 = 10) : Loses (flipping (l.map (Entry.flip d r x))) Λ 0 :=
    (HasPairs.zero _ fun f f₀ => flipping_nonneg (fun a ha => by
      obtain ⟨e, he, rfl⟩ := List.mem_map.1 ha
      show 0 ≤ e.1 * x ∧ e.1 * x ≤ 1
      rcases h e he with h | h <;> rw [h]
      · rw [show ((4 : Nat) : Rat) = 4 from rfl]; grind
      · rw [show ((10 : Nat) : Rat) = 10 from rfl]; grind) f₀).loses (flipping_law _)
  induction M with
  | zero => intro n t _; exact (none (four_or_ten n t)).congr (fun _ => rfl) (by rw [Rat.pow_zero]; grind)
  | succ M ih =>
    intro n t fits
    have mul : (M + 1) * (s + 1) = M * (s + 1) + (s + 1) := Nat.succ_mul _ _
    by_cases same : n = s
    · subst same
      have : M = 0 := by
        rcases Nat.eq_zero_or_pos M with h | h
        · exact h
        · have := Nat.mul_le_mul h (Nat.le_refl (n + 1)); omega
      subst this
      exact (one t).congr (fun _ => rfl) (by rw [Rat.pow_succ, Rat.pow_zero]; grind)
    · obtain ⟨m, rfl⟩ : ∃ m, n = s + 1 + m := ⟨n - (s + 1), by
        rcases Nat.lt_or_ge n (s + 1) with h | h
        · omega
        · omega⟩
      have more := ih m (t + s + 1) (by omega)
      have round : ∀ e ∈ roundFlips d (t + s), e.1 = 4 ∨ e.1 = 10 := fun e he =>
        four_or_ten (s + 1 + m) t e (by rw [flipsFrom_split]; exact List.mem_append_right _ (List.mem_append_left _ he))
      refine ((one t).piece ((none round).piece more (flipping_one _) (flipping_one _)) (flipping_one _) ?_).congr (fun f => ?_) ?_
      · exact (flipping_append _ _ _).symm.trans (flipping_one _)
      · rw [flipsFrom_split, List.map_append, List.map_append, flipping_append]
        congr 1; funext u; rw [flipping_append]
      · rw [Rat.pow_succ]; grind

/-! ## The flips of a round, without a search for the qubits that wait -/

variable (d) in
/-- The qubits without a gate in step `s`: nothing is where their gate would lead. -/
def waiting (s : Nat) : List Cell :=
  ((datas d).filter fun q => ¬(CheckZ d (meetZ (3 - s) q) ∨ CheckX d (meetX (3 - s) q))) ++
    ((checksX d).filter fun q => ¬Data d (meetX s q)) ++ (checksZ d).filter fun q => ¬Data d (meetZ s q)

private theorem back_Z (hs : s < 4) {q : Cell} (h : Data d q) : (∃ c, CheckZ d c ∧ q = meetZ s c) ↔ CheckZ d (meetZ (3 - s) q) := by
  obtain ⟨x, y⟩ := q
  unfold Data at h
  constructor
  · rintro ⟨⟨u, v⟩, hc, e⟩
    rcases (by omega : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3) with rfl | rfl | rfl | rfl <;>
      simp only [meetZ, CheckZ, Nat.reduceSub, Prod.mk.injEq] at hc e h ⊢ <;> omega
  · intro hc
    refine ⟨_, hc, ?_⟩
    rcases (by omega : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3) with rfl | rfl | rfl | rfl <;>
      simp only [meetZ, CheckZ, Nat.reduceSub, Prod.mk.injEq] at hc h ⊢ <;> omega

private theorem back_X (hs : s < 4) {q : Cell} (h : Data d q) : (∃ c, CheckX d c ∧ q = meetX s c) ↔ CheckX d (meetX (3 - s) q) := by
  obtain ⟨x, y⟩ := q
  unfold Data at h
  constructor
  · rintro ⟨⟨u, v⟩, hc, e⟩
    rcases (by omega : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3) with rfl | rfl | rfl | rfl <;>
      simp only [meetX, CheckX, Nat.reduceSub, Prod.mk.injEq] at hc e h ⊢ <;> omega
  · intro hc
    refine ⟨_, hc, ?_⟩
    rcases (by omega : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3) with rfl | rfl | rfl | rfl <;>
      simp only [meetX, CheckX, Nat.reduceSub, Prod.mk.injEq] at hc h ⊢ <;> omega

theorem waiting_eq (hs : s < 4) : idle d s = waiting d s := by
  have free (q : Cell) : (∀ g ∈ gates d s, q ≠ g.1 ∧ q ≠ g.2) ↔ ¬Busy d s q :=
    ⟨fun h ⟨g, hg, e⟩ => e.elim (h g hg).1 (h g hg).2, fun h g hg => ⟨fun e => h ⟨g, hg, .inl e⟩, fun e => h ⟨g, hg, .inr e⟩⟩⟩
  simp only [idle, waiting, List.filter_append, free]
  congr 1
  · congr 1
    · refine List.filter_congr fun q hq => ?_
      have hq := mem_datas.1 hq
      rw [decide_eq_decide, not_congr]
      exact (busy_data hq).trans (or_congr (back_Z hs hq) (back_X hs hq))
    · refine List.filter_congr fun q hq => ?_
      rw [decide_eq_decide, not_congr]
      exact busy_X (of_decide_eq_true (List.mem_filter.1 hq).2)
  · refine List.filter_congr fun q hq => ?_
    rw [decide_eq_decide, not_congr]
    exact busy_Z (of_decide_eq_true (List.mem_filter.1 hq).2)

variable (d) in
/-- The same list as `roundFlips d 0`. -/
def firstRound : List Entry := [0, 1, 2, 3].flatMap fun s =>
  (gates d s).flatMap (fun g => [(4, ends d 0 (s + 1) g.1), (4, ends d 0 (s + 1) g.2), (4, ends d 0 s g.1)]) ++ (waiting d s).map fun q => (10, ends d 0 (s + 1) q)

theorem firstRound_eq : firstRound d = roundFlips d 0 := by
  simp only [firstRound, roundFlips, stepFlips, List.flatMap_cons, List.flatMap_nil, List.append_nil, waiting_eq (show 0 < 4 by decide), waiting_eq (show 1 < 4 by decide),
    waiting_eq (show 2 < 4 by decide), waiting_eq (show 3 < 4 by decide)]

/-! ## What the kernel does -/

/-- A flip as four numbers: its level and one more, its rate, and the numbers of its two ends. -/
abbrev Four := Nat × Nat × Nat × Nat

def four (d : Nat) (e : Entry) : Four := (e.key, e.1, address d e.start, address d e.stop)

/-- The sum of `f` over the flips of the chosen levels, and `s`. -/
noncomputable def sumWhere (p : Nat → Bool) (f : Four → Nat) (L : List Four) : Nat → Nat :=
  L.rec (fun s => s) fun e _ more s => cond (p e.1) (force (f e + s) more) (more s)

/-- `1 + X + … + X ^ (n - 1)`. -/
noncomputable def powers (X n : Nat) : Nat := Nat.rec 0 (fun _ g => 1 + X * g) n

/-- **The sum over a window**, from the flips `D` of the first layer and `R` of the first round, if `f` is `X` times as much one layer later. -/
noncomputable def layered {γ : Type} (D R : List Four) (s : Nat) (p : Nat → Bool) (f : Four → Nat) (X : Nat) (k : Nat → γ) : γ :=
  force (sumWhere p f D 0) fun a => force (sumWhere p f R 0) fun b => force (powers X s) fun g => force (a * (1 + X * g) + b * g) k

theorem sumWhere_eq (p : Nat → Bool) (f : Four → Nat) (L : List Entry) : ∀ s, sumWhere p f (L.map (four d)) s =
    nsum L (fun e => if p e.key then f (four d e) else 0) + s := by
  induction L with
  | nil => intro s; exact (Nat.zero_add s).symm
  | cons e L ih =>
    intro s
    show cond (p e.key) (force (f (four d e) + s) (sumWhere p f (L.map (four d)))) (sumWhere p f (L.map (four d)) s) = _
    rw [force_eq, ih, ih, nsum_cons]
    cases p e.key
    · rw [cond_false, if_neg Bool.false_ne_true]; omega
    · rw [cond_true, if_pos rfl]; omega

theorem layered_eq {γ : Type} {p : Nat → Bool} (none : p 0 = false) {f : Four → Nat} {X : Nat}
    (shift : ∀ a b u v t, f (a, b, u + t * wide d, v + t * wide d) = f (a, b, u, v) * X ^ t) (k : Nat → γ) :
    layered ((dataFlips d 0).map (four d)) ((roundFlips d 0).map (four d)) s p f X k =
      k (nsum ((flipsFrom d 0 s).filter fun e => p e.key) fun e => f (four d e)) := by
  let F : Entry → Nat := fun e => if p e.key then f (four d e) else 0
  have near₁ := flips_near (d := d) (n := 1) (s := 1) 0 (by omega)
  have moved {l : List Entry} (near : ∀ e ∈ l, Near d 1 e.start ∧ Near d 1 e.stop) (t : Nat) : nsum (l.map (Entry.later t)) F = X ^ t * nsum l F := by
    rw [← nsum_mul, nsum, List.map_map]
    refine congrArg List.sum (List.map_congr_left fun e he => ?_)
    have near := near e he
    match e, near with
    | (n, .none), _ =>
      have zero : Entry.key (n, .none) = 0 := rfl
      show (if p (Entry.key (n, .none)) then _ else 0) = X ^ t * if p (Entry.key (n, .none)) then _ else 0
      rw [zero, none, if_neg Bool.false_ne_true, if_neg Bool.false_ne_true, Nat.mul_zero]
    | (n, some q), near =>
      show (if p (Entry.key (n, some q)) then f (Entry.key (n, some q), n, address d (later t q.1), address d (later t q.2)) else 0) = X ^ t * if p (Entry.key (n, some q)) then
        f (Entry.key (n, some q), n, address d q.1, address d q.2) else 0
      have a : address d (later t q.1) = _ := address_later t near.1
      have b : address d (later t q.2) = _ := address_later t near.2
      rw [a, b, shift]
      split
      · exact Nat.mul_comm _ _
      · exact (Nat.mul_zero _).symm
  have data (t : Nat) : nsum (dataFlips d t) F = X ^ t * nsum (dataFlips d 0) F := by
    rw [← moved (fun e he => near₁ e (List.mem_append_left _ he)) t, ← dataFlips_later, Nat.zero_add]
  have round (t : Nat) : nsum (roundFlips d t) F = X ^ t * nsum (roundFlips d 0) F := by
    rw [← moved (fun e he => near₁ e (List.mem_append_right _ (List.mem_append_left _ he))) t, ← roundFlips_later, Nat.zero_add]
  have next (n : Nat) : powers X (n + 1) = 1 + X * powers X n := rfl
  have all (n : Nat) : ∀ t, nsum (flipsFrom d t n) F = X ^ t * (nsum (dataFlips d 0) F * (1 + X * powers X n) + nsum (roundFlips d 0) F * powers X n) := by
    induction n with
    | zero => intro t; rw [flipsFrom, data, show powers X 0 = 0 from rfl]; simp only [Nat.mul_zero, Nat.add_zero, Nat.mul_one]
    | succ n ih =>
      intro t
      rw [flipsFrom, nsum_append, nsum_append, data, round, ih, next n, Nat.pow_succ]
      generalize nsum (dataFlips d 0) F = D, nsum (roundFlips d 0) F = R, powers X n = g, X ^ t = Y
      simp only [Nat.mul_add, Nat.mul_one]
      ac_rfl
  rw [layered, force_eq, force_eq, force_eq, force_eq, sumWhere_eq, sumWhere_eq, Nat.add_zero, Nat.add_zero, nsum_filter]
  refine congrArg k ?_
  have := all s 0
  rw [Nat.pow_zero, Nat.one_mul] at this
  exact this.symm

/-- What a piece counts in the first sum, with `y` for each letter `true`. -/
def counts₁ (y : Nat) (b : Bool) (m n : Nat) : Nat := bif b then n * y ^ m else n / n

/-- What a piece counts in the second sum, in units of `1 / z` for each letter `false`, rounded up. -/
def counts₂ (z y : Nat) (b : Bool) (m n : Nat) : Nat := bif b then n * n * y ^ m else (z ^ m + n - 1) / n

/-- **The coefficient of `y ^ k`** of the number `s y`, if `s 1 + 1 < y`. -/
noncomputable def coefficient (k y : Nat) (s : Nat → (Nat → Bool) → Bool) (use : Nat → Bool) : Bool :=
  s 1 fun one => Nat.blt (one + 1) y && s y fun Z => force (Z % y ^ (k + 1) % (y - 1) - Z % y ^ k % (y - 1)) use

/-- The most that leaves one place, in units of `p / 15`. -/
def most : Nat := 128

/-- For each level from 1 on, the row of numbers for `push`. -/
noncomputable def rowsAt (D R : List Four) (d s B A : Nat) : (List (List Nat) → Bool) → Bool := force (B ^ A) fun K =>
  each (fun i k => force ((bif Nat.beq (i + 1) d then 1 else B ^ wide d) * K ^ wide d) fun X =>
    layered D R s (Nat.beq (i + 1)) (fun e => e.2.1 * (bif Nat.beq (i + 1) d then 1 else B ^ e.2.2.2) * K ^ e.2.2.1) X fun M => digits K A M k) (List.range' 1 (d - 1))

/-- At most `most` leaves each place of level `i`. -/
noncomputable def fewAt (D R : List Four) (d s B A i : Nat) : Bool :=
  layered D R s (Nat.beq (i + 1)) (·.2.1) 1 fun all => Nat.blt all B &&
    layered D R s (Nat.beq (i + 1)) (fun e => e.2.1 * B ^ e.2.2.1) (B ^ wide d) fun M => digits B A M fun l => l.all fun n => Nat.ble n most

/-- **What the kernel computes** for windows of `s` rounds, for any use `k` of the results: the two sums over all ways, and how many flips of `4 x` and of
`10 x` a window has. -/
noncomputable def Windowed (d s : Nat) (k : Nat → Nat → Nat → Nat → Bool) : Bool :=
  let fours := each (γ := Bool) fun e k => force e.key fun a => force e.1 fun b => force (address d e.start) fun u => force (address d e.stop) fun v => k (a, b, u, v)
  fours (dataFlips d 0) fun D => fours (firstRound d) fun R => force ((s + 1) * wide d) fun A => force ((d + 1) / 2) fun h =>
    force (room (32 * d + 32)) fun y => force (room (7 * d + 12)) fun B =>
      (Nat.blt (A * most ^ d) B && (List.range d).all (fewAt D R d s B A)) &&
        rowsAt D R d s B A fun rows => layered D R s (Nat.beq 1) (fun e => e.2.1 * B ^ e.2.2.2) (B ^ wide d) fun P =>
          coefficient h y (fun y => number B (counts₁ y) rows P) fun S₁ => coefficient h y (fun y => number B (counts₂ 65536 y) rows P) fun S₂ =>
            layered D R s (fun n => !Nat.beq n 0) (fun e => cond (Nat.beq e.2.1 4) 1 0) 1 fun m₄ =>
              layered D R s (fun n => !Nat.beq n 0) (fun e => cond (Nat.beq e.2.1 10) 1 0) 1 fun m₁₀ => k S₁ S₂ m₄ m₁₀

/-- `c` is at most what one window of `s` rounds loses at `p₀`. -/
noncomputable def Straight (d s : Nat) (p₀ c : Rat) : Bool := Windowed d s fun S₁ S₂ m₄ m₁₀ =>
  decide (0 < p₀ ∧ 4 * p₀ ≤ 1 ∧ 0 ≤ c ∧
    0 ≤ (p₀ / 15) ^ ((d + 1) / 2) * S₁ - (p₀ / 15) ^ ((d + 1) / 2 + 1) / 4 * (S₂ / 65536 ^ (d - (d + 1) / 2)) ∧
    c ≤ (1 - 4 * (p₀ / 15)) ^ m₄ * (1 - 10 * (p₀ / 15)) ^ m₁₀ *
      ((p₀ / 15) ^ ((d + 1) / 2) * S₁ - (p₀ / 15) ^ ((d + 1) / 2 + 1) / 4 * (S₂ / 65536 ^ (d - (d + 1) / 2))))

/-! ### What it says -/

private theorem one_pow (n : Nat) : (1 : Rat) ^ n = 1 := by
  induction n with
  | zero => exact Rat.pow_zero _
  | succ n ih => rw [Rat.pow_succ, ih, Rat.mul_one]

theorem first_counts (b : Bool) (m n : Nat) : ((counts₁ 1 b m n : Nat) : Rat) ≤ n * share (b, m, n) * ((1 : Nat) : Rat) ^ (bif b then 0 else m) := by
  have one : (((1 : Nat) : Rat)) = 1 := rfl
  cases b
  · simp only [counts₁, cond_false, share, one, one_pow, Rat.mul_one]
    rcases Nat.eq_zero_or_pos n with rfl | h
    · rw [show (((0 : Nat) : Rat)) = 0 from rfl, Rat.zero_mul]; decide
    · rw [Nat.div_self h, Rat.mul_inv_cancel _ (Rat.ne_of_gt (by exact_mod_cast h))]; exact Rat.le_refl
  · simp only [counts₁, cond_true, share, Nat.one_pow, Nat.mul_one, Rat.pow_zero, Rat.mul_one]; exact Rat.le_refl

theorem second_counts (z : Nat) (b : Bool) (m n : Nat) : (n * square (b, m, n) * (z : Rat) ^ (bif b then 0 else m) : Rat) ≤ (counts₂ z 1 b m n : Nat) := by
  cases b
  · simp only [counts₂, cond_false, square]
    rcases Nat.eq_zero_or_pos n with rfl | h
    · simp only [Nat.div_zero, show (((0 : Nat) : Rat)) = 0 from rfl, Rat.zero_mul]; exact Rat.le_refl
    · have n₀ : (0 : Rat) < n := by exact_mod_cast h
      have cancel := Rat.mul_inv_cancel _ (Rat.ne_of_gt n₀)
      have up : z ^ m ≤ n * ((z ^ m + n - 1) / n) := by
        have := Nat.div_add_mod (z ^ m + n - 1) n
        have := Nat.mod_lt (z ^ m + n - 1) h
        omega
      have up : (z : Rat) ^ m ≤ n * ((z ^ m + n - 1) / n : Nat) := by exact_mod_cast up
      have := Rat.mul_le_mul_of_nonneg_left up (Rat.le_of_lt (Rat.inv_pos.2 n₀))
      rw [← Rat.mul_assoc, Rat.mul_comm _ (n : Rat), cancel, Rat.one_mul] at this
      rw [← Rat.mul_assoc, cancel, Rat.one_mul]; exact this
  · simp only [counts₂, cond_true, square, Nat.one_pow, Nat.mul_one, Rat.pow_zero, Rat.mul_one, Rat.natCast_mul]; exact Rat.le_refl

theorem first_scaled (y : Nat) : scaled (counts₁ 1) y = counts₁ y := by
  funext b m n; cases b <;> simp [scaled, counts₁]

theorem second_scaled (z y : Nat) : scaled (counts₂ z 1) y = counts₂ z y := by
  funext b m n; cases b <;> simp [scaled, counts₂]

theorem first_zero (y : Nat) (b : Bool) (m : Nat) : counts₁ y b m 0 = 0 := by cases b <;> simp [counts₁]
theorem second_zero (z y : Nat) (b : Bool) (m : Nat) : counts₂ z y b m 0 = 0 := by cases b <;> simp [counts₂]

/-- The number that is read off is the sum over the words with `k` letters `true`. -/
theorem coefficient_spec {A k y : Nat} {ψ : Bool → Nat → Nat → Nat} {L : List (Rung Spot)} {Ls : List (List (Rung Spot))} {s : Nat → (Nat → Bool) → Bool}
    (is : ∀ y k, s y k = k (masses (scaled ψ y) (fun _ => 1) A L Ls)) (k₁ : 1 ≤ k) {use : Nat → Bool} (h : coefficient k y s use = true) :
    use (masses ψ (fun g => if g = k then 1 else 0) A L Ls) = true := by
  have adds : Adds fun f => masses ψ f A L Ls := (mass_adds ..).add (mass_adds ..)
  have pow (y : Nat) : masses ψ (fun g => y ^ g) A L Ls = masses (scaled ψ y) (fun _ => 1) A L Ls := by
    rw [masses, masses, mass_pow _ _ _ _ _ _ _ 0, mass_pow _ _ _ _ _ _ _ 0, Nat.pow_zero, Nat.one_mul, Nat.one_mul]
  have one : masses ψ (fun _ => 1) A L Ls = masses (scaled ψ 1) (fun _ => 1) A L Ls := by
    rw [← pow]; simp only [Nat.one_pow]
  rw [coefficient, is, is, Bool.and_eq_true, force_eq] at h
  rw [adds.at_ (y := y) (by rw [one]; exact Nat.le_of_ble_eq_true h.1) k₁, pow]
  exact h.2

theorem each_on {α β γ : Type} {f : α → (β → γ) → γ} {g : α → β} (l : List α) (h : ∀ a ∈ l, ∀ k, f a k = k (g a)) : ∀ k, each f l k = k (l.map g) := by
  induction l with
  | nil => intro k; rfl
  | cons a l ih =>
    obtain ⟨here, h⟩ := List.forall_mem_cons.1 h
    intro k; exact (here _).trans (ih h _)

section
variable {A B : Nat} {rungs : List (Rung Spot)} {i : Nat} (here : ∀ e ∈ rungs, e.2.1.1 = i ∧ e.2.1.2 < A)
include here

/-- What leaves the places, from one number. -/
theorem few_digits {γ : Type} (small : nsum rungs (·.1) < B) (k : List Nat → γ) :
    digits B A (nsum rungs fun e => e.1 * B ^ e.2.1.2) k = k ((List.range A).map fun j => nsum (rungs.filter fun e => e.2.1.2 = j) (·.1)) := by
  have split := by_start here (fun v => B ^ v.2) (·.1)
  rw [show (nsum rungs fun e => e.1 * B ^ e.2.1.2) = nsum (List.range A) fun j => nsum (rungs.filter fun e => e.2.1.2 = j) (·.1) * B ^ j from
    (nsum_congr fun e _ => Nat.mul_comm _ _).trans (split.symm.trans (nsum_congr fun j _ => Nat.mul_comm _ _))]
  refine digits_eq A k fun j hj => Nat.lt_of_le_of_lt ?_ small
  have all := by_start here (fun _ => 1) (·.1)
  simp only [Nat.one_mul] at all
  rw [← all]
  exact le_nsum (List.mem_range.2 hj) fun j => nsum (rungs.filter fun e => e.2.1.2 = j) (·.1)

/-- The rows, from one number. -/
theorem row_digits {γ : Type} {G : Nat} (last : Bool) (stops : ∀ e ∈ rungs, e.2.2.2 < A) (out : ∀ j < A, nsum (rungs.filter fun e => e.2.1.2 = j) (·.1) ≤ G)
    (lanes : G < B) (k : List Nat → γ) :
    digits (B ^ A) A (nsum rungs fun e => e.1 * (bif last then 1 else B ^ e.2.2.2) * (B ^ A) ^ e.2.1.2) k = k ((List.range A).map (row B last rungs)) := by
  have split := by_start here (fun v => (B ^ A) ^ v.2) fun e => e.1 * bif last then 1 else B ^ e.2.2.2
  rw [show (nsum rungs fun e => e.1 * (bif last then 1 else B ^ e.2.2.2) * (B ^ A) ^ e.2.1.2) = nsum (List.range A) fun j => row B last rungs j * (B ^ A) ^ j from
    (nsum_congr fun e _ => Nat.mul_comm _ _).trans (split.symm.trans (nsum_congr fun j _ => Nat.mul_comm _ _))]
  refine digits_eq A k fun j hj => ?_
  obtain ⟨m, rfl⟩ : ∃ m, A = m + 1 := ⟨A - 1, by omega⟩
  have b₀ : 0 < B := by omega
  have le : row B last rungs j ≤ B ^ m * nsum (rungs.filter fun e => e.2.1.2 = j) (·.1) := by
    rw [row, ← nsum_mul]
    refine nsum_le fun e he => ?_
    rw [Nat.mul_comm]
    refine Nat.mul_le_mul_right _ ?_
    cases last
    · exact Nat.pow_le_pow_right b₀ (by have := stops e (List.mem_filter.1 he).1; omega)
    · exact Nat.pow_pos b₀
  rw [Nat.pow_succ]
  exact Nat.lt_of_le_of_lt le ((Nat.mul_lt_mul_left (Nat.pow_pos b₀)).2 (Nat.lt_of_le_of_lt (out j hj) lanes))
end

section
variable {B : Nat}

theorem rungs_near (i : Nat) : ∀ e ∈ (level (flipsFrom d 0 s) i).map (Entry.rung d), (e.2.1.1 = i ∧ e.2.1.2 < (s + 1) * wide d) ∧ e.2.2.1 = i + 1 ∧
    e.2.2.2 < (s + 1) * wide d := fun e he => by
  obtain ⟨e, inside, rfl⟩ := List.mem_map.1 he
  obtain ⟨mem, low, high⟩ := level_key inside
  have near := flips_near (d := d) (n := s) (s := s) 0 (by omega) e mem
  exact ⟨⟨low, address_lt near.1⟩, high, address_lt near.2⟩

/-- `layered` for the flips of one level. -/
theorem layered_level {γ : Type} (i : Nat) {f : Four → Nat} {X : Nat} (shift : ∀ a b u v t, f (a, b, u + t * wide d, v + t * wide d) = f (a, b, u, v) * X ^ t)
    (g : Rung Spot → Nat) (same : ∀ e : Entry, f (four d e) = g (e.rung d)) (k : Nat → γ) :
    layered ((dataFlips d 0).map (four d)) ((roundFlips d 0).map (four d)) s (Nat.beq (i + 1)) f X k = k (nsum ((level (flipsFrom d 0 s) i).map (Entry.rung d)) g) := by
  rw [layered_eq rfl shift, level, nsum, nsum, List.map_map, show ((flipsFrom d 0 s).filter fun e => Nat.beq (i + 1) e.key) = (flipsFrom d 0 s).filter fun e => e.key = i + 1 from
    List.filter_congr fun e _ => by rw [Bool.eq_iff_iff, Nat.beq_eq, decide_eq_true_eq]; exact eq_comm]
  exact congrArg (fun l => k (List.sum l)) (List.map_congr_left fun e _ => same e)

theorem few_spec {i : Nat} (h : fewAt ((dataFlips d 0).map (four d)) ((roundFlips d 0).map (four d)) d s B ((s + 1) * wide d) i = true) :
    ∀ j < (s + 1) * wide d, nsum (((level (flipsFrom d 0 s) i).map (Entry.rung d)).filter fun e => e.2.1.2 = j) (·.1) ≤ most := by
  rw [fewAt, layered_level i (fun _ _ _ _ _ => by rw [Nat.one_pow, Nat.mul_one]) (·.1) fun _ => rfl, Bool.and_eq_true] at h
  obtain ⟨small, h⟩ := h
  rw [layered_level i (fun a b u v t => by show b * B ^ (u + t * wide d) = b * B ^ u * (B ^ wide d) ^ t; rw [← Nat.pow_mul, Nat.pow_add, Nat.mul_comm t, Nat.mul_assoc])
    (fun e => e.1 * B ^ e.2.1.2) fun _ => rfl, few_digits (fun e he => (rungs_near i e he).1) (Nat.le_of_ble_eq_true small)] at h
  intro j hj
  exact Nat.le_of_ble_eq_true (List.all_eq_true.1 h _ (List.mem_map.2 ⟨j, List.mem_range.2 hj, rfl⟩))

theorem window_fine (out : ∀ i < d, ∀ j < (s + 1) * wide d, nsum (((level (flipsFrom d 0 s) i).map (Entry.rung d)).filter fun e => e.2.1.2 = j) (·.1) ≤ most) (n : Nat) :
    ∀ i, i + n = d → Fine ((s + 1) * wide d) most (levels d (flipsFrom d 0 s) i n) i := by
  induction n with
  | zero => intro i _; exact trivial
  | succ n ih => intro i le; exact ⟨⟨rungs_near i, out i (by omega)⟩, ih (i + 1) (by omega)⟩

theorem rows_spec (out : ∀ i < d, ∀ j < (s + 1) * wide d, nsum (((level (flipsFrom d 0 s) i).map (Entry.rung d)).filter fun e => e.2.1.2 = j) (·.1) ≤ most)
    (lanes : most < B) (hd : 1 ≤ d) (k : List (List Nat) → Bool) :
    rowsAt ((dataFlips d 0).map (four d)) ((roundFlips d 0).map (four d)) d s B ((s + 1) * wide d) k =
      k (rowsOf B ((s + 1) * wide d) (levels d (flipsFrom d 0 s) 1 (d - 1))) := by
  have rows (n : Nat) : ∀ i, i + n = d → (List.range' i n).map (fun i => (List.range ((s + 1) * wide d)).map (row B (Nat.beq (i + 1) d) ((level (flipsFrom d 0 s) i).map (Entry.rung d)))) =
      rowsOf B ((s + 1) * wide d) (levels d (flipsFrom d 0 s) i n) := by
    induction n with
    | zero => intro i _; rfl
    | succ n ih =>
      intro i le
      have last : (levels d (flipsFrom d 0 s) (i + 1) n).isEmpty = Nat.beq (i + 1) d := by
        rw [Bool.eq_iff_iff, Nat.beq_eq]
        cases n with
        | zero => exact ⟨fun _ => le, fun _ => rfl⟩
        | succ n => exact ⟨fun h => (Bool.false_ne_true h).elim, fun h => by omega⟩
      rw [List.range'_succ, List.map_cons, ih (i + 1) (by omega), levels_succ, rowsOf, last]
  rw [rowsAt, force_eq, ← rows (d - 1) 1 (by omega)]
  refine each_on _ (fun i hi k => ?_) k
  have hi : i < d := by have := List.mem_range'_1.1 hi; omega
  rw [force_eq, layered_level i ?_ (fun e => e.1 * (bif Nat.beq (i + 1) d then 1 else B ^ e.2.2.2) * (B ^ ((s + 1) * wide d)) ^ e.2.1.2) fun _ => rfl]
  · exact row_digits (fun e he => (rungs_near i e he).1) _ (fun e he => (rungs_near i e he).2.2) (out i hi) lanes k
  · intro a b u v t
    generalize B ^ ((s + 1) * wide d) = K
    show b * (bif Nat.beq (i + 1) d then 1 else B ^ (v + t * wide d)) * K ^ (u + t * wide d) =
      b * (bif Nat.beq (i + 1) d then 1 else B ^ v) * K ^ u * ((bif Nat.beq (i + 1) d then 1 else B ^ wide d) * K ^ wide d) ^ t
    rw [Nat.mul_pow, ← Nat.pow_mul K, Nat.pow_add K, Nat.mul_comm (wide d) t]
    cases Nat.beq (i + 1) d
    · simp only [cond_false, ← Nat.pow_mul, Nat.pow_add, Nat.mul_comm (wide d) t]; ac_rfl
    · simp only [cond_true, Nat.one_pow]; ac_rfl
end

/-- One window of `s` rounds loses at least `c` at `p₀`: from sums over its ways and from the number of its flips. -/
def Window (d s : Nat) (p₀ c : Rat) : Prop := ∃ (m₄ m₁₀ : Nat) (S₁ S₂ : Rat),
    ((flipsFrom d 0 s).countP (fun e => e.key ≠ 0 ∧ e.1 = 4) ≤ m₄ ∧ (flipsFrom d 0 s).countP (fun e => e.key ≠ 0 ∧ e.1 = 10) ≤ m₁₀) ∧
    (S₁ ≤ waySum d ((d + 1) / 2) (flipsFrom d 0 s) share ∧ waySum d ((d + 1) / 2) (flipsFrom d 0 s) square ≤ S₂ ∧ 0 ≤ S₂) ∧ 0 < p₀ ∧ 4 * p₀ ≤ 1 ∧ 0 ≤ c ∧
    0 ≤ (p₀ / 15) ^ ((d + 1) / 2) * S₁ - (p₀ / 15) ^ ((d + 1) / 2 + 1) / 4 * S₂ ∧ c ≤ (1 - 4 * (p₀ / 15)) ^ m₄ * (1 - 10 * (p₀ / 15)) ^ m₁₀ *
      ((p₀ / 15) ^ ((d + 1) / 2) * S₁ - (p₀ / 15) ^ ((d + 1) / 2 + 1) / 4 * S₂)

theorem windowed_spec {k : Nat → Nat → Nat → Nat → Bool} (h : Windowed d s k = true) (hd : 3 ≤ d) : ∃ m₄ m₁₀ S₁ S₂ : Nat,
    ((flipsFrom d 0 s).countP (fun e => e.key ≠ 0 ∧ e.1 = 4) ≤ m₄ ∧ (flipsFrom d 0 s).countP (fun e => e.key ≠ 0 ∧ e.1 = 10) ≤ m₁₀) ∧
    ((S₁ : Rat) ≤ waySum d ((d + 1) / 2) (flipsFrom d 0 s) share ∧ waySum d ((d + 1) / 2) (flipsFrom d 0 s) square ≤ (S₂ : Rat) / 65536 ^ (d - (d + 1) / 2) ∧
      0 ≤ (S₂ : Rat) / 65536 ^ (d - (d + 1) / 2)) ∧ k S₁ S₂ m₄ m₁₀ = true := by
  rw [Windowed, each_eq (g := four d) (fun e k => by simp only [force_eq]; rfl), each_eq (g := four d) (fun e k => by simp only [force_eq]; rfl), firstRound_eq] at h
  simp only [force_eq] at h
  rw [Bool.and_eq_true, Bool.and_eq_true] at h
  obtain ⟨⟨lanes, few⟩, h⟩ := h
  have lanes := Nat.le_of_ble_eq_true lanes
  have out := fun i (hi : i < d) => few_spec (List.all_eq_true.1 few i (List.mem_range.2 hi))
  have fine := window_fine out d 0 (by omega)
  have A₁ : 1 ≤ (s + 1) * wide d := Nat.mul_pos (Nat.succ_pos s) (by unfold wide; omega)
  have wide_enough : most < room (7 * d + 12) := by
    have one := Nat.pow_le_pow_right (show 0 < most by decide) (show 1 ≤ d by omega)
    have two := Nat.mul_le_mul A₁ one
    rw [Nat.pow_one, Nat.one_mul] at two
    exact Nat.lt_of_le_of_lt two lanes
  rw [rows_spec out wide_enough (by omega)] at h
  generalize room (7 * d + 12) = B at h lanes
  rw [layered_level (d := d) 0 (fun a b u v t => by show b * B ^ (v + t * wide d) = b * B ^ v * (B ^ wide d) ^ t; rw [← Nat.pow_mul, Nat.pow_add, Nat.mul_comm t, Nat.mul_assoc])
    (fun e => e.1 * B ^ e.2.2.2) fun _ => rfl] at h
  obtain ⟨n, rfl⟩ : ∃ n, d = n + 1 := ⟨d - 1, by omega⟩
  rw [Nat.add_sub_cancel] at h
  have near_row : (nsum ((level (flipsFrom (n + 1) 0 s) 0).map (Entry.rung (n + 1))) fun e => e.1 * B ^ e.2.2.2) =
      nsum ((level (flipsFrom (n + 1) 0 s) 0).map (Entry.rung (n + 1))) fun e => e.1 * bif (levels (n + 1) (flipsFrom (n + 1) 0 s) 1 n).isEmpty then 1 else B ^ e.2.2.2 := by
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    rfl
  rw [near_row] at h
  have size : (levels (n + 1) (flipsFrom (n + 1) 0 s) 1 n).length = n := by rw [levels, List.length_map, List.length_range']
  have spec {ψ : Bool → Nat → Nat → Nat} (zero : ∀ b m, ψ b m 0 = 0) (k : Nat → Bool) := number_spec (A := (s + 1) * wide (n + 1)) (B := B) zero (by decide : 1 ≤ most)
    A₁ fine (by show _ * most ^ ((levels (n + 1) (flipsFrom (n + 1) 0 s) 1 n).length + 1) < B; rw [size]; exact lanes) k
  have h := coefficient_spec (ψ := counts₁ 1) (fun y k => (spec (first_zero y) k).trans (by rw [first_scaled])) (by omega) h
  have h := coefficient_spec (ψ := counts₂ 65536 1) (fun y k => (spec (second_zero 65536 y) k).trans (by rw [second_scaled])) (by omega) h
  rw [layered_eq rfl fun _ _ _ _ _ => by rw [Nat.one_pow, Nat.mul_one], layered_eq rfl fun _ _ _ _ _ => by rw [Nat.one_pow, Nat.mul_one]] at h
  have tail : Fine ((s + 1) * wide (n + 1)) most (levels (n + 1) (flipsFrom (n + 1) 0 s) 1 n) 1 := fine.2
  have one := masses_words (R := fun a b => b ≤ a) (fun _ => Rat.le_refl) (fun h h' => Rat.le_trans h' h) (fun h h' => by grind)
    (fun h h' => Rat.mul_le_mul_of_nonneg_left h' h) share_nonneg first_counts ((n + 1 + 1) / 2) (L := (level (flipsFrom (n + 1) 0 s) 0).map (Entry.rung (n + 1))) tail
  have two := masses_words (R := fun a b => a ≤ b) (fun _ => Rat.le_refl) (fun h h' => Rat.le_trans h h') (fun h h' => by grind)
    (fun h h' => Rat.mul_le_mul_of_nonneg_left h' h) square_nonneg (second_counts 65536) ((n + 1 + 1) / 2) (L := (level (flipsFrom (n + 1) 0 s) 0).map (Entry.rung (n + 1))) tail
  rw [size, show ((1 : Nat) : Rat) = 1 from rfl, one_pow, Rat.one_mul] at one
  rw [size] at two
  have counts (q : Nat) : (flipsFrom (n + 1) 0 s).countP (fun e => e.key ≠ 0 ∧ e.1 = q) ≤
      nsum ((flipsFrom (n + 1) 0 s).filter fun e => !Nat.beq e.key 0) fun e => cond (Nat.beq (four (n + 1) e).2.1 q) 1 0 := by
    rw [nsum_filter]
    generalize flipsFrom (n + 1) 0 s = W
    induction W with
    | nil => exact Nat.le_refl _
    | cons e W ih =>
      rw [List.countP_cons, nsum_cons, Nat.add_comm]
      refine Nat.add_le_add ?_ ih
      split
      next h =>
        obtain ⟨a, b⟩ := of_decide_eq_true h
        show 1 ≤ if (!Nat.beq e.key 0) = true then cond (Nat.beq e.1 q) 1 0 else 0
        rw [Nat.beq_eq.mpr b, Bool.eq_false_iff.2 fun h => a (Nat.eq_of_beq_eq_true h)]; exact Nat.le_refl _
      · exact Nat.zero_le _
  have z₀ : (0 : Rat) < (65536 : Rat) ^ (n + 1 - (n + 1 + 1) / 2) := Rat.pow_pos (by decide +kernel)
  refine ⟨_, _, _, _, ⟨counts 4, counts 10⟩, ⟨one, ?_, ?_⟩, h⟩
  · rw [show ((65536 : Nat) : Rat) = 65536 from rfl] at two
    have := Rat.mul_le_mul_of_nonneg_left two (Rat.le_of_lt (Rat.inv_pos.2 z₀))
    rw [← Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt z₀), Rat.one_mul, Rat.mul_comm] at this
    rw [Rat.div_def]; exact this
  · rw [Rat.div_def]; exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 z₀))

theorem straight_spec {p₀ c : Rat} (h : Straight d s p₀ c = true) (hd : 3 ≤ d) : Window d s p₀ c := by
  obtain ⟨m₄, m₁₀, S₁, S₂, counts, sums, h⟩ := windowed_spec h hd
  exact ⟨m₄, m₁₀, S₁, _, counts, sums, of_decide_eq_true h⟩

/-! ## The theorem -/

/-- What a memory loses if one window loses `c` at `p₀`. -/
theorem _root_.LerProof.memory_loses {d s : Nat} {p₀ c : Rat} (H : Window d s p₀ c) (r a b : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r)
    (pos : 0 < b) (small : (a : Rat) / b ≤ p₀) (le : a ≤ b) :
    Loses (fun f => outcome (memory d r a b).den (fun s => f ((memory d r a b).seen s.m)) (memory d r a b).ops .none) (2 ^ (memory d r a b).detectors.length)
      ((1 - (1 - 2 * (c * (a / b / p₀) ^ ((d + 1) / 2))) ^ ((r + 1) / (s + 1))) / 2) := by
  obtain ⟨m₄, m₁₀, S₁, S₂, ⟨four, ten⟩, ⟨one, two, S₂₀⟩, p₀pos, fourth, c₀, some, enough⟩ := H
  have b₀ : (0 : Rat) < b := by exact_mod_cast pos
  let p : Rat := a / b
  have p_nonneg : 0 ≤ p := ratio_nonneg a b
  let y : Rat := p₀ / 15
  have y₀ : 0 < y := by show 0 < p₀ / 15; rw [Rat.div_def]; exact Rat.mul_pos p₀pos (by decide +kernel)
  have y₁ : 10 * y ≤ 1 := by show 10 * (p₀ / 15) ≤ 1; grind
  have x_eq : (a : Rat) / (15 * b : Nat) = p / 15 := by
    show (a : Rat) / (15 * b : Nat) = a / b / 15
    rw [Rat.natCast_mul, show ((15 : Nat) : Rat) = 15 from rfl]
    have := Rat.mul_inv_cancel _ (Rat.ne_of_gt b₀)
    grind
  have x_le : p / 15 ≤ y := by
    show p / 15 ≤ p₀ / 15
    rw [Rat.div_def, Rat.div_def]; exact Rat.mul_le_mul_of_nonneg_right small (by decide +kernel)
  have x₀ : 0 ≤ p / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg p_nonneg (by decide +kernel)
  have quarter : 4 * a ≤ b := by
    have : (4 : Rat) * a ≤ b := by
      have h : 4 * p ≤ 1 := by have : p ≤ p₀ := small; grind
      have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt b₀)
      have cancel : p * b = a := by
        show (a : Rat) / b * b = a
        rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt b₀), Rat.mul_one]
      rw [Rat.mul_assoc, cancel] at this
      grind
    exact_mod_cast this
  let t := p / p₀
  have ne : p₀ ≠ 0 := Rat.ne_of_gt p₀pos
  have t₀ : 0 ≤ t := by show 0 ≤ p / p₀; rw [Rat.div_def]; exact Rat.mul_nonneg p_nonneg (Rat.le_of_lt (Rat.inv_pos.2 p₀pos))
  have x_t : p / 15 = y * t := by show p / 15 = p₀ / 15 * (p / p₀); grind
  obtain ⟨k, len⟩ : ∃ k, d + 1 = 2 * k := ⟨(d + 1) / 2, by omega⟩
  have half : (d + 1) / 2 = k := by omega
  rw [half] at enough one two some ⊢
  have t₁ : t ≤ 1 := by
    show p / p₀ ≤ 1
    rw [Rat.div_def, ← Rat.mul_inv_cancel _ ne]; exact Rat.mul_le_mul_of_nonneg_right small (Rat.le_of_lt (Rat.inv_pos.2 p₀pos))
  have window (u : Nat) : Loses (flipping ((flipsFrom d u s).map (Entry.flip d r (p / 15)))) (2 ^ (places d r).length) (c * t ^ k) := by
    rw [← Nat.zero_add u, flipsFrom_later, List.map_map]
    have A₀ : 0 ≤ c * t ^ k := Rat.mul_nonneg c₀ (Rat.pow_nonneg t₀)
    by_cases zero : p / 15 = 0
    · have t_zero : t = 0 := by
        rw [x_t] at zero
        rcases Rat.mul_eq_zero.1 zero with h | h
        · exact absurd h (Rat.ne_of_gt y₀)
        · exact h
      refine ((HasPairs.zero _ fun f f₀ => ?_).loses (flipping_law _)).congr (fun _ => rfl) ?_
      · refine flipping_nonneg (fun q hq => ?_) f₀
        obtain ⟨e, _, rfl⟩ := List.mem_map.1 hq
        show 0 ≤ e.1 * (p / 15) ∧ e.1 * (p / 15) ≤ 1
        rw [zero, Rat.mul_zero]; exact ⟨Rat.le_refl, by decide⟩
      · rw [t_zero, show k = (k - 1) + 1 by omega, Rat.pow_succ, Rat.mul_zero, Rat.mul_zero]
    · have x_pos : 0 < p / 15 := by grind
      let Q (x : Rat) : Rat := (1 - 4 * x) ^ m₄ * (1 - 10 * x) ^ m₁₀
      let U (x : Rat) : Rat := x ^ k * S₁ - x ^ (k + 1) / 4 * S₂
      have quiet_le : Q y ≤ Q (p / 15) := by
        have a₀ : 0 ≤ 1 - 4 * y := by grind
        have b₀ : 0 ≤ 1 - 10 * y := by grind
        have a := Net.pow_le_pow a₀ (show 1 - 4 * y ≤ 1 - 4 * (p / 15) by grind) m₄
        have b := Net.pow_le_pow b₀ (show 1 - 10 * y ≤ 1 - 10 * (p / 15) by grind) m₁₀
        exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_left b (Rat.pow_nonneg a₀)) (Rat.mul_le_mul_of_nonneg_right a (Rat.pow_nonneg (by grind)))
      have shrink : U y * t ^ k ≤ U (p / 15) := by
        have T₀ : 0 ≤ y ^ (k + 1) * t ^ k * S₂ :=
          Rat.mul_nonneg (Rat.mul_nonneg (Rat.pow_nonneg (Rat.le_of_lt y₀)) (Rat.pow_nonneg t₀)) S₂₀
        have less := Rat.mul_le_mul_of_nonneg_right t₁ T₀
        show (y ^ k * S₁ - y ^ (k + 1) / 4 * S₂) * t ^ k ≤ (p / 15) ^ k * S₁ - (p / 15) ^ (k + 1) / 4 * S₂
        rw [x_t, mul_pow, mul_pow, Rat.pow_succ t]
        grind
      have U₀ : 0 ≤ U y * t ^ k := Rat.mul_nonneg some (Rat.pow_nonneg t₀)
      have Q₀ : 0 ≤ Q (p / 15) := Rat.mul_nonneg (Rat.pow_nonneg (by grind)) (Rat.pow_nonneg (by grind))
      refine window_pairs (k := k) len (by omega) x_pos (by grind) (flips_near (n := s) (s := s) 0 (by omega)) (four_or_ten s 0) four ten one two (Rat.le_trans U₀ shrink) A₀ ?_
      refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_right enough (Rat.pow_nonneg (n := k) t₀)) ?_
      show Q y * U y * t ^ k ≤ Q (p / 15) * U (p / 15)
      rw [Rat.mul_assoc]
      exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right quiet_le U₀) (Rat.mul_le_mul_of_nonneg_left shrink Q₀)
  have x₁ : 10 * (p / 15) ≤ 1 := by grind
  have all := windows x₀ x₁ window ((r + 1) / (s + 1)) r 0 (Nat.div_mul_le_self _ _)
  obtain ⟨F, -, μ, nonneg, unit, law⟩ := memory_all (r := r) pos quarter odd hr
  rw [x_eq] at law
  have size : (memory d r a b).detectors.length = (places d r).length := List.length_map _
  refine size ▸ ((Loses.zero nonneg _).piece all ?_ (flipping_one _)).congr (fun f => ?_) ?_
  · simp only [Rat.mul_one, unit]
  · refine (law f .none).trans ?_
    have zero : (memory d r a b).seen PauliFrame.none.m = 0 := (memory d r a b).seen_none
    simp only [Sweep.finish_none, zero, Nat.zero_xor]
  · grind

/-- **SD6, every decoder, every number of rounds, every `p = a / b ≤ p₀`.**  Whatever the decoder is, it answers `⊥` or another value than `L(T)` with at
least this probability. -/
theorem _root_.LerProof.memory_window {d s : Nat} {p₀ c : Rat} (H : Window d s p₀ c) (r a b : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r)
    (pos : 0 < b) (small : (a : Rat) / b ≤ p₀) (le : a ≤ b) (D : Nat → Option Nat) :
    Derives D ((memory d r a b).withNoise (memory_proper odd (by omega) hr pos le))
      ((memory d r a b).withNoise (memory_proper odd (by omega) hr pos le)).noneOrOther .ge
      ((1 - (1 - 2 * (c * (a / b / p₀) ^ ((d + 1) / 2))) ^ ((r + 1) / (s + 1))) / 2) :=
  Loses.derives _ (memory_loses H r a b odd hd hr pos small le) D

/-- The same from `Straight`, which the kernel computes once for a distance `d` and windows of `s` rounds. -/
theorem _root_.LerProof.memory_straight {d s : Nat} {p₀ c : Rat} (H : Straight d s p₀ c = true) (r a b : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r)
    (pos : 0 < b) (small : (a : Rat) / b ≤ p₀) (le : a ≤ b) (D : Nat → Option Nat) :
    Derives D ((memory d r a b).withNoise (memory_proper odd (by omega) hr pos le))
      ((memory d r a b).withNoise (memory_proper odd (by omega) hr pos le)).noneOrOther .ge
      ((1 - (1 - 2 * (c * (a / b / p₀) ^ ((d + 1) / 2))) ^ ((r + 1) / (s + 1))) / 2) :=
  memory_window (straight_spec H hd) r a b odd hd hr pos small le D

end LerProof.Memory.Ways
