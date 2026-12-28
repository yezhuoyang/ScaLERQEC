import DecoderProof.TableText
import DecoderProof.AllSets
/-!
# A lightest correction from a table

`least[e, t]` is the least weight of a set of the first `e` edges that flips the detectors in `t`.  The program fills this table edge by
edge, and goes back through it to find the edges.  `right` is the derivation: for any set `T` of edges, the correction weighs at most as much
as `T`, if both flip the same detectors.
-/
namespace DecoderProof.IR.Named.Table
variable {B : Board} {σ : State}

/-! ## Sums and rows -/

theorem xor_next {f : Nat → Nat} {n : Nat} : xorAll (between 0 (n + 1)) f = xorAll (between 0 n) f ^^^ f n := by
  rw [between_last (Nat.zero_le n), xor_last]

theorem sum_next {f : Nat → Nat} {n : Nat} : sumAll (between 0 (n + 1)) f = sumAll (between 0 n) f + f n := by
  rw [between_last (Nat.zero_le n), sum_last]

theorem xorAll_lt {k : Nat} {l : List Nat} {f : Nat → Nat} (h : ∀ d ∈ l, f d < 2 ^ k) : xorAll l f < 2 ^ k := by
  induction l with
  | nil => exact Nat.two_pow_pos k
  | cons d l ih => exact Nat.xor_lt_two_pow (h d (.head _)) (ih fun d m => h d (.tail _ m))

/-- `s[d] << d` in a register. -/
theorem shifted {b : Bool} {d : Nat} (h : d < 32) : Op.eval .sll b.toNat d = b.toNat * 1 <<< d := by
  rw [eval_shift h, Nat.one_shiftLeft]

theorem word {D E : Nat} (small : (E + 1) * 2 ^ D < 1073741824) : D < 32 := by
  have := Nat.le_mul_of_pos_left (2 ^ D) (Nat.succ_pos E)
  refine (Nat.pow_lt_pow_iff_right (a := 2) (by decide)).1 (Nat.lt_of_le_of_lt this (Nat.lt_trans small (by decide)))

/-- The rows of the table stand one after the other. -/
theorem rows {e E N : Nat} (h : e < E) : e * N + N ≤ E * N ∧ (e + 1) * N = e * N + N :=
  ⟨by rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right N h, Nat.succ_mul ..⟩

/-- The edge before, in registers. -/
theorem back_word {e k E : Nat} (is : e + k = E) (h : k < E) (small : E < 1073741824) :
    ∃ q, (e + (4294967296 - 1)) % 4294967296 = q ∧ e = q + 1 ∧ q < E := ⟨e - 1, by omega, by omega, by omega⟩

/-- An entry of a row up to `e` is no entry of the next one. -/
theorem apart {e i u t N a y : Nat} (hi : i ≤ e) (hu : u < N) : (if i * N + u = (e + 1) * N + t then a else y) = y :=
  if_neg (by have : i * N + N ≤ (e + 1) * N := (rows (Nat.lt_succ_of_le hi)).1; omega)

theorem next_word {e E : Nat} (he : e < E) (small : E < 1073741824) : (e + 1) % 4294967296 = e + 1 := by omega

/-- A place in the table, in registers. -/
theorem place {e E t D : Nat} (small : (E + 1) * 2 ^ D < 1073741824) (he : e < E + 1) (ht : t < 2 ^ D) :
    (e * 2 ^ D % 4294967296 + t) % 4294967296 = e * 2 ^ D + t := by
  have := rows (N := 2 ^ D) he
  omega

/-- An edge more: the entry `t` of the next row is written. -/
theorem fill {w : Nat → Nat} {e t c a k D : Nat} (ht : t < 2 ^ D) (hc : c < 2 ^ D) (value : a = min (w (e * 2 ^ D + t)) (w (e * 2 ^ D + (t ^^^ c)) + k))
    (before : ∀ u < t, w ((e + 1) * 2 ^ D + u) = min (w (e * 2 ^ D + u)) (w (e * 2 ^ D + (u ^^^ c)) + k)) : ∀ u < t + 1,
    (if (e + 1) * 2 ^ D + u = (e + 1) * 2 ^ D + t then a else w ((e + 1) * 2 ^ D + u)) =
      min (if e * 2 ^ D + u = (e + 1) * 2 ^ D + t then a else w (e * 2 ^ D + u))
        ((if e * 2 ^ D + (u ^^^ c) = (e + 1) * 2 ^ D + t then a else w (e * 2 ^ D + (u ^^^ c))) + k) := by
  intro u hu
  have next : (e + 1) * 2 ^ D = e * 2 ^ D + 2 ^ D := Nat.succ_mul ..
  have small := Nat.xor_lt_two_pow (Nat.lt_of_le_of_lt (Nat.le_of_lt_succ hu) ht) hc
  have (x y : Nat) (hx : x < 2 ^ D) : (if e * 2 ^ D + x = (e + 1) * 2 ^ D + t then a else y) = y := if_neg (by omega)
  rw [this _ _ small, this _ _ (by omega)]
  by_cases h : u = t
  · subst h; rw [if_pos rfl]; exact value
  · rw [if_neg (by omega)]; exact before u (by omega)

theorem keep_first {w : Nat → Nat} {e t a none N : Nat} (first : ∀ u, 1 ≤ u → u < N → w u = none) {u : Nat} (one : 1 ≤ u) (hu : u < N) :
    (if u = (e + 1) * N + t then a else w u) = none := by
  have := apart (e := e) (t := t) (a := a) (y := w u) (Nat.zero_le e) hu
  rw [Nat.zero_mul, Nat.zero_add] at this
  rw [this, first u one hu]

theorem keep_most {w : Nat → Nat} {e t a m N : Nat} (most : ∀ u, u < N → w (e * N + u) ≤ m) {u : Nat} (hu : u < N) :
    (if e * N + u = (e + 1) * N + t then a else w (e * N + u)) ≤ m := by
  rw [apart (Nat.le_refl _) hu]; exact most u hu

theorem keep_bound {w : Nat → Nat} {e t a m N : Nat} {P : Nat → Prop} (most : ∀ u, u < N → P u → w (e * N + u) ≤ m) {u : Nat} (hu : u < N) (is : P u) :
    (if e * N + u = (e + 1) * N + t then a else w (e * N + u)) ≤ m := by
  rw [apart (Nat.le_refl _) hu]; exact most u hu is

theorem keep_row {w c k : Nat → Nat} {e t a D : Nat} (row : ∀ i, i < e → c i < 2 ^ D ∧ ∀ u, u < 2 ^ D →
      w ((i + 1) * 2 ^ D + u) = min (w (i * 2 ^ D + u)) (w (i * 2 ^ D + (u ^^^ c i)) + k i)) {i u : Nat} (hi : i < e) (hu : u < 2 ^ D) :
    (if (i + 1) * 2 ^ D + u = (e + 1) * 2 ^ D + t then a else w ((i + 1) * 2 ^ D + u)) =
      min (if i * 2 ^ D + u = (e + 1) * 2 ^ D + t then a else w (i * 2 ^ D + u))
        ((if i * 2 ^ D + (u ^^^ c i) = (e + 1) * 2 ^ D + t then a else w (i * 2 ^ D + (u ^^^ c i))) + k i) := by
  rw [apart hi hu, apart (Nat.le_of_lt hi) hu, apart (Nat.le_of_lt hi) (Nat.xor_lt_two_pow hu (row i hi).1)]
  exact (row i hi).2 u hu

/-- The smaller one of two entries, in registers. -/
theorem smaller {a b k : Nat} (ha : a < 4294967296) (hb : b < 4294967296) :
    ((if b < a then 1 else 0) &&& (if k < (a + (4294967296 - b)) % 4294967296 then 1 else 0) ≠ 0 → (b + k) % 4294967296 = min a (b + k)) ∧
    ((if b < a then 1 else 0) &&& (if k < (a + (4294967296 - b)) % 4294967296 then 1 else 0) = 0 → a = min a (b + k)) := by
  by_cases h : b < a <;> by_cases h' : k < (a + (4294967296 - b)) % 4294967296 <;> simp only [h, h', if_true, if_false] <;> refine ⟨fun n => ?_, fun n => ?_⟩ <;>
    first | (exact absurd rfl n) | (exact absurd n (by decide)) | omega

theorem with_edge {w : Nat → Nat} {e t c k D : Nat} (most : ∀ u, u < 2 ^ D → w (e * 2 ^ D + u) ≤ 4294967295) (ht : t < 2 ^ D) (hc : c < 2 ^ D)
    (less : ¬((if w (e * 2 ^ D + (t ^^^ c)) < w (e * 2 ^ D + t) then 1 else 0) &&&
      (if k < (w (e * 2 ^ D + t) + (4294967296 - w (e * 2 ^ D + (t ^^^ c)))) % 4294967296 then 1 else 0)) = 0) :
    (w (e * 2 ^ D + (t ^^^ c)) + k) % 4294967296 = min (w (e * 2 ^ D + t)) (w (e * 2 ^ D + (t ^^^ c)) + k) :=
  (smaller (Nat.lt_succ_of_le (most _ ht)) (Nat.lt_succ_of_le (most _ (Nat.xor_lt_two_pow ht hc)))).1 less

theorem without_edge {w : Nat → Nat} {e t c k D : Nat} (most : ∀ u, u < 2 ^ D → w (e * 2 ^ D + u) ≤ 4294967295) (ht : t < 2 ^ D) (hc : c < 2 ^ D)
    (more : ((if w (e * 2 ^ D + (t ^^^ c)) < w (e * 2 ^ D + t) then 1 else 0) &&&
      (if k < (w (e * 2 ^ D + t) + (4294967296 - w (e * 2 ^ D + (t ^^^ c)))) % 4294967296 then 1 else 0)) = 0) :
    w (e * 2 ^ D + t) = min (w (e * 2 ^ D + t)) (w (e * 2 ^ D + (t ^^^ c)) + k) :=
  (smaller (Nat.lt_succ_of_le (most _ ht)) (Nat.lt_succ_of_le (most _ (Nat.xor_lt_two_pow ht hc)))).2 more

theorem next_most {w c k : Nat → Nat} {e t D m : Nat} (most : ∀ u, u < 2 ^ D → w (e * 2 ^ D + u) ≤ m)
    (now : ∀ u, u < t → w ((e + 1) * 2 ^ D + u) = min (w (e * 2 ^ D + u)) (w (e * 2 ^ D + (u ^^^ c e)) + k e)) (full : 2 ^ D ≤ t) {u : Nat} (hu : u < 2 ^ D) :
    w ((e + 1) * 2 ^ D + u) ≤ m := by
  rw [now u (Nat.lt_of_lt_of_le hu full)]; exact Nat.le_trans (Nat.min_le_left ..) (most u hu)

/-- A row knows a bound for `T`, if the row before does. -/
theorem bounded {w c k : Nat → Nat} {T : Choice} {e D : Nat} (small : c e < 2 ^ D)
    {n : Nat} (row : ∀ t, t < n → w ((e + 1) * 2 ^ D + t) = min (w (e * 2 ^ D + t)) (w (e * 2 ^ D + (t ^^^ c e)) + k e)) (full : 2 ^ D ≤ n)
    (before : ∀ t < 2 ^ D, t = xorAll (between 0 e) (fun i => (T i).toNat * c i) → w (e * 2 ^ D + t) ≤ sumAll (between 0 e) fun i => (T i).toNat * k i)
    {t : Nat} (ht : t < 2 ^ D) (is : t = xorAll (between 0 (e + 1)) fun i => (T i).toNat * c i) :
    w ((e + 1) * 2 ^ D + t) ≤ sumAll (between 0 (e + 1)) fun i => (T i).toNat * k i := by
  rw [xor_next] at is
  rw [sum_next, row t (Nat.lt_of_lt_of_le ht full)]
  cases h : T e with
  | false =>
    rw [h, Bool.toNat_false, Nat.zero_mul, Nat.xor_zero] at is
    have := before t ht is
    rw [Bool.toNat_false, Nat.zero_mul]
    omega
  | true =>
    rw [h, Bool.toNat_true, Nat.one_mul] at is
    have := before (t ^^^ c e) (Nat.xor_lt_two_pow ht small) (by rw [is, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero])
    rw [Bool.toNat_true, Nat.one_mul]
    omega

/-- The sums from an edge on, if its entry in the correction is written. -/
theorem back_xor {x : Choice} {c : Nat → Nat} {p E : Nat} {b : Bool} (h : p < E) : (xorAll (between p E) fun i => (if i = p then b else x i).toNat * c i) =
    b.toNat * c p ^^^ xorAll (between (p + 1) E) fun i => (x i).toNat * c i := by
  rw [between_first h, xorAll_cons, if_pos rfl]
  exact congrArg _ (xorAll_in fun d l _ => by rw [if_neg (by omega)])

theorem sumAll_in {a b : Nat} {f g : Nat → Nat} (h : ∀ d, a ≤ d → d < b → f d = g d) : sumAll (between a b) f = sumAll (between a b) g := by
  have (l : List Nat) (h : ∀ d ∈ l, f d = g d) : sumAll l f = sumAll l g := by
    induction l with
    | nil => rfl
    | cons d l ih => rw [sumAll_cons, sumAll_cons, h d (.head _), ih fun d m => h d (.tail _ m)]
  exact this _ fun d i => h d (mem_between.1 i).1 (mem_between.1 i).2

theorem back_sum {x : Choice} {c : Nat → Nat} {p E : Nat} {b : Bool} (h : p < E) : (sumAll (between p E) fun i => (if i = p then b else x i).toNat * c i) =
    b.toNat * c p + sumAll (between (p + 1) E) fun i => (x i).toNat * c i := by
  rw [between_first h, sumAll_cons, if_pos rfl]
  exact congrArg _ (sumAll_in fun d l _ => by rw [if_neg (by omega)])

/-- All rows up to the next one. -/
theorem next_rows {w c k : Nat → Nat} {e t D : Nat} (row : ∀ i, i < e → c i < 2 ^ D ∧ ∀ u, u < 2 ^ D →
      w ((i + 1) * 2 ^ D + u) = min (w (i * 2 ^ D + u)) (w (i * 2 ^ D + (u ^^^ c i)) + k i)) (hc : c e < 2 ^ D)
    (now : ∀ u, u < t → w ((e + 1) * 2 ^ D + u) = min (w (e * 2 ^ D + u)) (w (e * 2 ^ D + (u ^^^ c e)) + k e)) (full : 2 ^ D ≤ t) {i : Nat} (hi : i < e + 1) :
    c i < 2 ^ D ∧ ∀ u, u < 2 ^ D → w ((i + 1) * 2 ^ D + u) = min (w (i * 2 ^ D + u)) (w (i * 2 ^ D + (u ^^^ c i)) + k i) := by
  rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with l | rfl
  · exact row i l
  · exact ⟨hc, fun u hu => now u (Nat.lt_of_lt_of_le hu full)⟩

/-- The weight of the edges that are taken and what is left is the same after a step back, if the edge is not taken. -/
theorem left_out {w k : Nat → Nat} {x : Choice} {q t E N r : Nat} (hq : q < E) (same : w ((q + 1) * N + t) ^^^ w (q * N + t) < 1)
    (before : (w ((q + 1) * N + t) + sumAll (between (q + 1) E) fun i => (x i).toNat * k i) = r) :
    (w (q * N + t) + sumAll (between q E) fun i => (if i = q then (0 % 2 == 1) else x i).toNat * k i) = r := by
  have e : w ((q + 1) * N + t) = w (q * N + t) := by
    have := congrArg (· ^^^ w (q * N + t)) (Nat.lt_one_iff.1 same)
    simpa [Nat.xor_assoc] using this
  rw [back_sum hq, ← before, e]; simp

/-- The same, if it is taken. -/
theorem taken {w c k : Nat → Nat} {x : Choice} {q e t E D r : Nat} (row : ∀ i, i < e → c i < 2 ^ D ∧ ∀ u, u < 2 ^ D →
      w ((i + 1) * 2 ^ D + u) = min (w (i * 2 ^ D + u)) (w (i * 2 ^ D + (u ^^^ c i)) + k i)) (all : E ≤ e) (hq : q < E) (ht : t < 2 ^ D)
    (other : 1 ≤ w ((q + 1) * 2 ^ D + t) ^^^ w (q * 2 ^ D + t))
    (before : (w ((q + 1) * 2 ^ D + t) + sumAll (between (q + 1) E) fun i => (x i).toNat * k i) = r) :
    (w (q * 2 ^ D + (t ^^^ c q)) + sumAll (between q E) fun i => (if i = q then true else x i).toNat * k i) = r := by
  have e : w ((q + 1) * 2 ^ D + t) ≠ w (q * 2 ^ D + t) := fun h => by rw [h, Nat.xor_self] at other; exact absurd other (by decide)
  have := (row q (Nat.lt_of_lt_of_le hq all)).2 t ht
  rw [back_sum hq, ← before, Bool.toNat_true, Nat.one_mul]
  omega

theorem out_xor {x : Choice} {c : Nat → Nat} {q E t r : Nat} (hq : q < E) (before : (t ^^^ xorAll (between (q + 1) E) fun i => (x i).toNat * c i) = r) :
    (t ^^^ xorAll (between q E) fun i => (if i = q then (0 % 2 == 1) else x i).toNat * c i) = r := by
  rw [back_xor hq, ← before]; simp

theorem in_xor {x : Choice} {c : Nat → Nat} {q E t r : Nat} (hq : q < E) (before : (t ^^^ xorAll (between (q + 1) E) fun i => (x i).toNat * c i) = r) :
    (t ^^^ c q ^^^ xorAll (between q E) fun i => (if i = q then true else x i).toNat * c i) = r := by
  rw [back_xor hq, ← before, Bool.toNat_true, Nat.one_mul, Nat.xor_assoc, ← Nat.xor_assoc (c q), Nat.xor_self, Nat.zero_xor]

/-! ## Syndromes as numbers -/

theorem number_bit {s : Nat → Bool} {n i : Nat} : (number s n).testBit i = (decide (i < n) && s i) := by
  induction n with
  | zero => simp [number_zero]
  | succ n ih =>
    rw [number_step, Nat.add_comm, Nat.mul_comm, Nat.testBit_two_pow_mul_add _ (number_lt s n), ih]
    by_cases h : i < n
    · simp [h, Nat.lt_succ_of_lt h]
    · by_cases e : i = n
      · subst e; cases s i <;> simp
      · have : ¬ i < n + 1 := by omega
        have : i - n ≠ 0 := by omega
        cases s n <;> simp [*, Nat.testBit_lt_two_pow (Nat.one_lt_two_pow this)]

theorem number_self {s n : Nat} (h : s < 2 ^ n) : number s.testBit n = s := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [number_bit]
  by_cases l : i < n
  · simp [l]
  · simp [l, Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right (by decide) (Nat.not_lt.1 l)))]

theorem flips_bit {l : List Nat} (once : l.Nodup) (i : Nat) : (DecoderProof.flips l).testBit i = decide (i ∈ l) := by
  induction l with
  | nil => simp [DecoderProof.flips]
  | cons d l ih =>
    have ⟨new, once⟩ := List.nodup_cons.1 once
    rw [DecoderProof.flips, Nat.testBit_xor, ih once, Nat.testBit_two_pow]
    by_cases h : d = i
    · subst h; simp [new]
    · simp [h, show i ≠ d from fun j => h j.symm]

theorem code_flips {l : List Nat} {n : Nat} (once : l.Nodup) (low : ∀ i ∈ l, i < n) : code l = DecoderProof.flips l := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [code_number once low, number_bit, flips_bit once]
  by_cases h : i ∈ l
  · simp [h, low i h]
  · simp [h]

theorem syndrome_code {n : Nat} : ∀ (G : Graph) (x : Choice), (∀ g ∈ G, g.D.Nodup) → (∀ g ∈ G, ∀ d ∈ g.D, d < n) →
    (xorAll (between 0 G.length) fun e => (x e).toNat * code ((G[e]?.map Edge.D).getD [])) = G.syndrome x := by
  intro G
  induction G with
  | nil => exact fun _ _ _ => rfl
  | cons g G ih =>
    intro x once low
    rw [Graph.syndrome, ← ih _ (fun k i => once k (.tail _ i)) (fun k i => low k (.tail _ i)), between_zero, between_zero, List.length_cons, List.range_succ_eq_map, xorAll_cons]
    congr 1
    · cases x 0 <;> simp [Edge.dets, code_flips (once g (.head _)) (low g (.head _))]
    · unfold xorAll; rw [List.foldr_map]; rfl

theorem weight_sum : ∀ (G : Graph) (x : Choice), (sumAll (between 0 G.length) fun e => (x e).toNat * ((G[e]?.map Edge.w).getD 0)) = G.weight x := by
  intro G
  induction G with
  | nil => exact fun _ => rfl
  | cons g G ih =>
    intro x
    rw [Graph.weight, ← ih, between_zero, between_zero, List.length_cons, List.range_succ_eq_map, sumAll_cons]
    congr 1
    · cases x 0 <;> simp
    · unfold sumAll; rw [List.foldr_map]; rfl

/-- The syndrome from the columns. -/
theorem from_columns [good : B.Good] {w : Nat → Nat} {m : Nat} (cols : ∀ d, d < m → w d = sumAll (B.ends d) fun d => 1 <<< d)
    (all : B.graph.length ≤ m) (x : Choice) : (xorAll (between 0 B.graph.length) fun i => (x i).toNat * w i) = B.graph.syndrome x := by
  rw [← syndrome_code B.graph x good.once good.inside]
  exact xorAll_in fun d _ h => by rw [cols d (Nat.lt_of_lt_of_le h all)]; rfl

theorem syndrome_low [good : B.Good] (x : Choice) : B.graph.syndrome x < 2 ^ B.detectors := by
  rw [← syndrome_code B.graph x good.once good.inside]
  exact xorAll_lt fun d _ => by
    cases x d with
    | false => rw [Bool.toNat_false, Nat.zero_mul]; exact Nat.two_pow_pos _
    | true => rw [Bool.toNat_true, Nat.one_mul]; exact code_lt (e := d)

/-- The number of the syndrome is the syndrome. -/
theorem same_number {s f d D : Nat} (is : f = sumAll (between 0 d) fun d => (s.testBit d).toNat <<< d) (le : d ≤ D) (ge : D ≤ d) (known : s < 2 ^ D) :
    f = s := by
  obtain rfl := Nat.le_antisymm le ge
  rw [is]; exact number_self known

/-- The entry for the syndrome of `T` weighs at most as much as `T`. -/
theorem reach [B.Good] {w c : Nat → Nat} {T : Choice} {e m f N : Nat} (cols : ∀ d, d < m → c d = sumAll (B.ends d) fun d => 1 <<< d)
    (all : B.graph.length ≤ m)
    (bound : ∀ d, d < N → d = (xorAll (between 0 e) fun d => (T d).toNat * c d) → w (e * N + d) ≤ sumAll (between 0 e) fun d => (T d).toNat * B.weight d)
    (le : e ≤ B.graph.length) (ge : B.graph.length ≤ e) (low : f < N) (same : B.graph.syndrome T = f) :
    w (B.graph.length * N + f) ≤ B.graph.weight T := by
  obtain rfl := Nat.le_antisymm le ge
  rw [← weight_sum]
  exact bound f low (by rw [from_columns cols all, same])

/-- The way back has reached the first row. -/
theorem finished [B.Good] {w c : Nat → Nat} {x T : Choice} {s f t p k e d m out : Nat} (is : p + k = B.graph.length) (full : B.graph.length ≤ k)
    (syn : (t ^^^ xorAll (between p B.graph.length) fun d => (x d).toNat * c d) = f)
    (answer : out = xorAll (between p B.graph.length) fun d => (x d).toNat * B.flips d) (ht : t < 2 ^ B.detectors)
    (light : (w (p * 2 ^ B.detectors + t) + sumAll (between p B.graph.length) fun d => (x d).toNat * B.weight d) = w (B.graph.length * 2 ^ B.detectors + f))
    (less : w (B.graph.length * 2 ^ B.detectors + f) < 4294967295) (first : ∀ d, 1 ≤ d → d < 2 ^ B.detectors → w d = 4294967295)
    (bound : ∀ d, d < 2 ^ B.detectors → d = (xorAll (between 0 e) fun d => (T d).toNat * c d) → w (e * 2 ^ B.detectors + d) ≤ sumAll (between 0 e) fun d => (T d).toNat * B.weight d)
    (cols : ∀ d, d < m → c d = sumAll (B.ends d) fun d => 1 <<< d) (all : B.graph.length ≤ m) (le : e ≤ B.graph.length) (ge : B.graph.length ≤ e)
    (number : f = sumAll (between 0 d) fun d => (s.testBit d).toNat <<< d) (dle : d ≤ B.detectors) (dge : B.detectors ≤ d) (known : s < 2 ^ B.detectors) :
    B.graph.syndrome x = s ∧ B.graph.observables x = out ∧ (B.graph.syndrome T = s → B.graph.weight x ≤ B.graph.weight T) := by
  obtain rfl : p = 0 := by omega
  obtain rfl := same_number number dle dge known
  rw [Nat.zero_mul, Nat.zero_add] at light
  have : t = 0 := by
    rcases Nat.eq_zero_or_pos t with h | h
    · exact h
    · have := first t h ht; omega
  subst this
  refine ⟨?_, ?_, fun same => ?_⟩
  · rw [← from_columns cols all, ← syn, Nat.zero_xor]
  · rw [flips_sum, answer]
  · have := reach cols all bound le ge known same
    have := weight_sum B.graph x
    change (sumAll (between 0 B.graph.length) fun d => (x d).toNat * B.weight d) = _ at this
    omega

theorem none_left (a : Nat) : between a a = [] := by simp [between]

/-! ## The derivation -/

/-- What holds at the end, for any set `T`: the correction `x` explains the syndrome, the answer is what it flips, and it is not heavier than `T`
if `T` has this syndrome, too. -/
def Good (B : Board) (s : Nat) (T : Choice) (σ : State) : Prop :=
  B.graph.syndrome (σ.bit 3) = s ∧ B.graph.observables (σ.bit 3) = σ.var 0 ∧
    (B.graph.syndrome T = s → B.graph.weight (σ.bit 3) ≤ B.graph.weight T)

set_option linter.all false
set_option maxHeartbeats 2000000
theorem right [B.Good] {s : Nat} {T : Choice} {sure : Bool} (small : (B.graph.length + 1) * 2 ^ B.detectors < 1073741824) (known : s < 2 ^ B.detectors)
    (happens : sure = true → B.graph.syndrome T = s ∧ B.graph.weight T < 4294967295) :
    text.duties B sure (given s T 0) (Good B s T) ∧ text.before B sure (given s T 0) (Good B s T) (start s) := by
  have d32 := word small
  have pos := Nat.two_pow_pos B.detectors
  have width : (B.graph.length + 1) * 2 ^ B.detectors = B.graph.length * 2 ^ B.detectors + 2 ^ B.detectors := Nat.succ_mul ..
  have edges : B.graph.length < 1073741824 := by have := Nat.le_mul_of_pos_right (B.graph.length + 1) pos; omega
  have last {f : Nat} (h : f < 2 ^ B.detectors) : (B.graph.length * 2 ^ B.detectors + f) % 4294967296 = B.graph.length * 2 ^ B.detectors + f :=
    Nat.mod_eq_of_lt (by omega)
  simp only [text, Proof.duties, Proof.before, does, Formula.holds, Term.val, Val.val, Size.val, State.set, State.setBit, State.setWord, start,
    Board.among, Board.list, write, Named.put, ↓ltu_ne, ↓ltu_eq, eval_ltu, eval_add, eval_sub, eval_mul, eval_and, eval_xor,
    xorAll_nil, xorAll_cons, did_val, given_did, given_bit, size_eq,
    Nat.zero_le, Nat.zero_mul, Nat.zero_xor, Nat.xor_zero, Nat.zero_add, Nat.reduceEqDiff, Nat.reduceBEq, beq_self_eq_true, Bool.false_eq_true,
    false_implies, true_and, and_true, false_and, if_true, if_false, and_imp, forall_const, implies_true, not_false_eq_true, reduceIte, ne_eq, Nat.not_lt]
  repeat' first | with_reducible exact True.intro | with_reducible assumption | with_reducible apply And.intro | with_reducible intro
  all_goals try have he := (by with_reducible assumption : State.var _ 17 < List.length _)
  all_goals try have ht := (by with_reducible assumption : State.var _ 25 < 2 ^ _)
  all_goals try have hu := Nat.xor_lt_two_pow ht (by with_reducible assumption : State.word _ 1 (State.var _ 17) < 2 ^ _)
  all_goals try have r := rows (N := 2 ^ B.detectors) he
  all_goals try have m := next_word he edges
  all_goals try have p := place small (Nat.lt_succ_of_lt he) ht
  all_goals try have p' := place small (Nat.lt_succ_of_lt he) hu
  all_goals try have p'' := place small (Nat.add_lt_add_right he 1) ht
  all_goals try simp only [m, p, p', p'']
  all_goals try simp only [m] at *
  all_goals try simp only [p, p'] at *
  -- the edge before `e` is `q`
  all_goals try
    (have both := back_word (by with_reducible assumption : State.var _ 42 + State.var _ 43 = _)
      (by with_reducible assumption : State.var _ 43 < List.length _) edges
     obtain ⟨q, back, is, hq⟩ := both)
  all_goals try simp only [back] at *
  all_goals try simp only [is] at *
  all_goals try have h40 := (by with_reducible assumption : State.var _ 40 < 2 ^ _)
  all_goals try have n := next_word hq edges
  all_goals try have n' := place small (Nat.lt_succ_of_lt hq) h40
  all_goals try have n'' := place small (Nat.add_lt_add_right hq 1) h40
  all_goals try have r := rows (N := 2 ^ B.detectors) hq
  all_goals try simp only [n, n', n'']
  all_goals try simp only [n, n', n''] at *
  all_goals try omega
  · -- the syndrome, bit by bit
    rename_i is _ same h
    rw [same _ h, Nat.mod_eq_of_lt (a := State.var _ 2 + 1) (by omega)]
    exact number_next is (by omega)
  · -- the detectors of an edge
    rename_i sum _ _ _ _ _ _
    refine code_next (by rw [← code_cons]; exact sum) ?_
    exact Nat.lt_trans code_lt (Nat.pow_lt_pow_right (by decide) d32)
  · rename_i sum before _ _ _ _ h i hi
    split
    · rename_i e; subst e; exact sum
    · exact before i (by omega)
  · -- the first row
    rw [if_neg (by omega)]; assumption
  · rename_i none _ _ _ _ _ _ _ _ i _ _
    split
    · rfl
    · exact none i (by omega) (by omega)
  · rename_i none _ _ _ _ _ _ _ _ _ _; exact none _ (by assumption) (by omega)
  · rename_i zero none _ _ _ _ _ _ _ i _
    by_cases h : i = 0
    · subst h; omega
    · exact Nat.le_of_eq (none i (by omega) (by omega))
  · rename_i zero _ _ _ _ _ _ _ _ i _ is
    rw [show i = 0 from is, zero]; exact Nat.zero_le _
  · -- one row after the other
    rename_i cols _ _ _ _ _ _
    rw [cols _ (by omega)]; exact code_lt
  -- the entry gets the value with this edge, or keeps the value without it
  iterate 2
    · exact keep_first (by assumption) (by assumption) (by assumption)
    · exact ((by with_reducible assumption : ∀ i, i < State.var _ 17 → State.word _ 1 i < _ ∧ _) _ (by assumption)).1
    · exact keep_row (by assumption) (by assumption) (by assumption)
    · exact keep_most (by assumption) (by assumption)
    · exact keep_bound (by assumption) (by assumption) (by assumption)
    · refine fill ht (by assumption) (by first | exact with_edge (by assumption) (by assumption) (by assumption) (by assumption) |
        exact without_edge (by assumption) (by assumption) (by assumption) (by assumption)) (by assumption) _ ?_
      exact Nat.lt_of_lt_of_le (by assumption) (Nat.mod_le ..)
  -- the next row is full
  · exact (next_rows (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)).1
  · exact (next_rows (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)).2 _ (by assumption)
  · exact next_most (by assumption) (by assumption) (by assumption) (by assumption)
  · exact bounded (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  -- the entry for the syndrome
  all_goals try have number := same_number (by with_reducible assumption : State.var _ 1 = _) (by with_reducible assumption) (by with_reducible assumption) known
  · rw [number, last known]; omega
  · have ⟨same, light⟩ := happens (by assumption)
    rw [number, last known]
    exact Nat.lt_of_le_of_lt (reach (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) known same) light
  · rw [none_left, xorAll_nil, Nat.xor_zero]
  · rw [none_left, xorAll_nil]
  · rw [number]; exact known
  · rw [number]; exact known
  · rw [none_left, sumAll_nil, Nat.add_zero]
  · rw [number, ← last known, ← number]; assumption
  -- the way back: the edge is not taken, or it is taken
  · exact out_xor hq (by assumption)
  · rw [back_xor hq]; simpa using (by assumption : State.var _ 41 = _)
  · exact left_out hq (by assumption) (by assumption)
  · exact in_xor hq (by assumption)
  · rw [back_xor hq, Bool.toNat_true, Nat.one_mul, Nat.xor_comm]; exact congrArg _ (by assumption)
  · exact Nat.xor_lt_two_pow h40 ((by with_reducible assumption : ∀ i, i < State.var _ 17 → State.word _ 1 i < _ ∧ _) _ (Nat.lt_of_lt_of_le hq (by assumption))).1
  · exact taken (by assumption) (by assumption) hq h40 (by assumption) (by assumption)
  · exact finished (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
      (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) known
  · rfl
  · rw [Bool.true_and]

/-! ## What the program promises -/

/-- What is known at the end is about the answer and the correction. -/
theorem about (s : Nat) (T : Choice) : About (some [.var 0, .bit 3]) (Good B s T) := by
  rintro _ ⟨⟩ σ τ same h
  have a := same.var 0 (.head _)
  have b := same.bit 3 (.tail _ (.head _))
  rw [Good, a, b]; exact h

variable {M : Plan} {turns : Nat} {p : Stmt}

/-- The table fits into the memory, and so its places are words. -/
theorem places [B.Good] (c : Compiles M text.cmd 0 p) (least : M.arrays[2]? = some (false, .mul (.add .edges (.num 1)) (.pow (.num 2) .detectors)))
    (used : .of 2 ∈ M.keys) (sized : (tabled M B turns p).sized = true) : (B.graph.length + 1) * 2 ^ B.detectors < 1073741824 :=
  array_fits c.first sized least used

/-- **`Lightest ⊨ lightest`**, for every graph whose table fits into the memory, and for the instructions that run. -/
theorem lightest [B.Good] (c : Compiles M text.cmd 0 p) (least : M.arrays[2]? = some (false, .mul (.add .edges (.num 1)) (.pow (.num 2) .detectors)))
    (used : .of 2 ∈ M.keys) (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Lightest B.graph B.detectors := by
  have small := places c least used sized
  have each := every_set (P := text) (Q := Good B) (l := [.var 0, .bit 3]) c (by decide +kernel) about (fun s low T => right small low (fun h => nomatch h)) sound sized
  intro s low words o a
  obtain ⟨τ, rfl, all⟩ := each s low words o a
  exact ⟨τ.bit 3, ⟨(all fun _ => false).1, fun y same => (all y).2.2 same⟩, (all fun _ => false).2.1⟩

/-- **`Lightest ⊨ answers T | weight(T) < 0xffffffff`**: if edges with this weight have happened, there is an answer. -/
theorem answered [good : B.Good] (c : Compiles M text.cmd 0 p) (least : M.arrays[2]? = some (false, .mul (.add .edges (.num 1)) (.pow (.num 2) .detectors)))
    (used : .of 2 ∈ M.keys) {n : Size} (turning : text.cmd.turning = some n) (enough : n.val B ≤ turns)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Answered B.graph fun T => B.graph.weight T < 4294967295 := by
  have small := places c least used sized
  intro T light words
  have low := syndrome_low (B := B) T
  obtain ⟨o, a, _⟩ := sure_set (P := text) (Q := Good B) (l := [.var 0, .bit 3]) c (by decide +kernel) (by decide +kernel) turning enough (about _ T)
    (right small low fun _ => ⟨rfl, light⟩) sound sized
  exact ⟨o, a⟩

/-- **`Lightest ⊨ corrects T | 2·weight(T) < g.distance ∧ weight(T) < 0xffffffff`**: if the edges in `T` have happened, there is an answer, and it is
what `T` flips.  This is about every graph whose table fits into the memory, and about the instructions that run. -/
theorem corrects [B.Good] (c : Compiles M text.cmd 0 p) (least : M.arrays[2]? = some (false, .mul (.add .edges (.num 1)) (.pow (.num 2) .detectors)))
    (used : .of 2 ∈ M.keys) {n : Size} (turning : text.cmd.turning = some n) (enough : n.val B ≤ turns)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Right B.graph fun T => B.graph.BelowDistance (2 * B.graph.weight T) ∧ B.graph.weight T < 4294967295 :=
  ((answered c least used turning enough sound sized).mono fun _ h => h.2).right (lightest c least used sound sized) syndrome_low fun _ h => h.1
end DecoderProof.IR.Named.Table
