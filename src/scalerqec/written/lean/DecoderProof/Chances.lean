import DecoderProof.Table
/-!
# How likely each answer is

`g.chance[e]` is the probability of the edge `e` in units of `2^-32`, and the edges happen independently.  `G.likely s o` is the probability that the
edges `T` that happen have `∂T = s` and `L(T) = o`, times `2^(32·|E|)`.  It is a whole number: a sum over all sets of edges (`everySet`).

`spread` computes this number edge by edge, without a sum over all sets (`spread_sum`), and a table that rounds every entry down to `1/M`
is never further away from it than one unit for each edge (`close`).
-/
namespace DecoderProof
open IR.Named IR.Named.Table

/-! ## Sums over all sets of edges -/

/-- All sets of the first `n` edges. -/
def everySet : Nat → List Choice
  | 0 => [fun _ => false]
  | n + 1 => everySet n ++ (everySet n).map fun x i => i == n || x i

/-- The probability that just the edges `x` happen, of the first `n`, times `2^(32·n)`. -/
def chanceOf (q : Nat → Nat) : Nat → Choice → Nat
  | 0, _ => 1
  | n + 1, x => chanceOf q n x * if x n then q n else 4294967296 - q n

/-- The probability that just the edges `x` happen, times `2^(32·|E|)`. -/
def Graph.chance (G : Graph) (x : Choice) : Nat := chanceOf (fun e => (G[e]?.map Edge.w).getD 0) G.length x

/-- `ℙ[∂T = s ∧ L(T) = o]`, times `2^(32·|E|)`. -/
def Graph.likely (G : Graph) (s o : Nat) : Nat :=
  ((everySet G.length).map fun x => if G.syndrome x = s ∧ G.observables x = o then G.chance x else 0).sum

/-- The same for the first `n` edges, if the edge `e` flips the bits `c e`: each step is about one edge. -/
def spread (c q : Nat → Nat) : Nat → Nat → Nat
  | 0, v => if 0 = v then 1 else 0
  | n + 1, v => spread c q n v * (4294967296 - q n) + spread c q n (v ^^^ c n) * q n

theorem none_after {n : Nat} : ∀ x ∈ everySet n, ∀ i, n ≤ i → x i = false := by
  induction n with
  | zero => intro x h i _; rw [everySet, List.mem_singleton] at h; subst h; rfl
  | succ n ih =>
    intro x h i le
    rcases List.mem_append.1 h with h | h
    · exact ih x h i (by omega)
    · obtain ⟨y, hy, rfl⟩ := List.mem_map.1 h
      simp [ih y hy i (by omega), show i ≠ n by omega]

theorem chanceOf_congr {q : Nat → Nat} {x y : Choice} : ∀ {n : Nat}, (∀ i < n, x i = y i) → chanceOf q n x = chanceOf q n y := by
  intro n
  induction n with
  | zero => exact fun _ => rfl
  | succ n ih => intro h; rw [chanceOf, chanceOf, ih fun i l => h i (by omega), h n (by omega)]

theorem sum_mul (l : List Choice) (p : Choice → Prop) [DecidablePred p] (f : Choice → Nat) (k : Nat) :
    (l.map fun x => if p x then f x else 0).sum * k = (l.map fun x => if p x then f x * k else 0).sum := by
  induction l with
  | nil => simp
  | cons x l ih => simp only [List.map_cons, List.sum_cons, Nat.add_mul, ih]; congr 1; split <;> simp

/-- What `spread` computes is the sum over all sets of the first `n` edges. -/
theorem spread_sum {c q : Nat → Nat} : ∀ {n v : Nat}, spread c q n v =
    ((everySet n).map fun x => if (xorAll (between 0 n) fun i => (x i).toNat * c i) = v then chanceOf q n x else 0).sum := by
  intro n
  induction n with
  | zero => intro v; simp only [spread, everySet, none_left, xorAll_nil, chanceOf, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
  | succ n ih =>
    intro v
    rw [spread, ih, ih, sum_mul, sum_mul, everySet, List.map_append, List.sum_append, List.map_map]
    congr 2
    · refine List.map_congr_left fun x h => ?_
      have no := none_after x h n (Nat.le_refl n)
      rw [xor_next, chanceOf, no]; simp
    · refine List.map_congr_left fun x h => ?_
      have same : (xorAll (between 0 n) fun i => (i == n || x i).toNat * c i) = xorAll (between 0 n) fun i => (x i).toNat * c i :=
        xorAll_in fun i _ l => by rw [show (i == n) = false by simp; omega, Bool.false_or]
      have chance : chanceOf q n (fun i => i == n || x i) = chanceOf q n x := chanceOf_congr fun i l => by simp; omega
      simp only [Function.comp_apply, xor_next, chanceOf, same, chance, beq_self_eq_true, Bool.true_or, Bool.toNat_true, Nat.one_mul, if_true]
      have : (xorAll (between 0 n) fun i => (x i).toNat * c i) ^^^ c n = v ↔ (xorAll (between 0 n) fun i => (x i).toNat * c i) = v ^^^ c n := by
        constructor <;> intro h
        · rw [← h, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
        · rw [h, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
      simp only [this]

/-! ## A table with rounded entries -/

/-- One step for one entry: `p' = p − ⌊p·q⌋ + ⌊u·q⌋`, with `q` in units of `2^-32`. -/
theorem step_close {p u p' q : Nat} (small : q ≤ 4294967296) (is : p' + (p * q) >>> 32 = p + (u * q) >>> 32) :
    p' * 4294967296 ≤ p * (4294967296 - q) + u * q + 4294967296 ∧ p * (4294967296 - q) + u * q ≤ p' * 4294967296 + 4294967296 := by
  have split : p * (4294967296 - q) + p * q = p * 4294967296 := by rw [← Nat.mul_add, Nat.sub_add_cancel small]
  simp only [Nat.shiftRight_eq_div_pow] at is
  generalize p * (4294967296 - q) = a at *
  generalize p * q = b at *
  generalize u * q = d at *
  omega

theorem step_most {p u p' q m : Nat} (small : q ≤ 4294967296) (is : p' + (p * q) >>> 32 = p + (u * q) >>> 32) (hp : p ≤ m) (hu : u ≤ m) : p' ≤ m := by
  have split : p * (4294967296 - q) + p * q = p * 4294967296 := by rw [← Nat.mul_add, Nat.sub_add_cancel small]
  have whole : m * (4294967296 - q) + m * q = m * 4294967296 := by rw [← Nat.mul_add, Nat.sub_add_cancel small]
  have a := Nat.mul_le_mul_right (4294967296 - q) hp
  have b := Nat.mul_le_mul_right q hu
  simp only [Nat.shiftRight_eq_div_pow] at is
  generalize p * (4294967296 - q) = x at *
  generalize m * (4294967296 - q) = y at *
  generalize p * q = z at *
  generalize u * q = t at *
  generalize m * q = r at *
  omega

private theorem mix_up {p' p u s t r q e z M N : Nat} (sum : r + q = N) (a : p * z ≤ M * s + e * z) (b : u * z ≤ M * t + e * z)
    (up : p' * N ≤ p * r + u * q + N) : p' * (z * N) ≤ M * (s * r + t * q) + (e + 1) * (z * N) :=
  calc p' * (z * N) = p' * N * z := by ac_rfl
    _ ≤ (p * r + u * q + N) * z := Nat.mul_le_mul_right z up
    _ = p * z * r + u * z * q + N * z := by rw [Nat.add_mul, Nat.add_mul]; ac_rfl
    _ ≤ (M * s + e * z) * r + (M * t + e * z) * q + N * z :=
      Nat.add_le_add_right (Nat.add_le_add (Nat.mul_le_mul_right r a) (Nat.mul_le_mul_right q b)) _
    _ = M * (s * r + t * q) + (e + 1) * (z * N) := by subst sum; grind

private theorem mix_down {p' p u s t r q e z M N : Nat} (sum : r + q = N) (a : M * s ≤ p * z + e * z) (b : M * t ≤ u * z + e * z)
    (down : p * r + u * q ≤ p' * N + N) : M * (s * r + t * q) ≤ p' * (z * N) + (e + 1) * (z * N) :=
  calc M * (s * r + t * q) = M * s * r + M * t * q := by rw [Nat.mul_add]; ac_rfl
    _ ≤ (p * z + e * z) * r + (u * z + e * z) * q := Nat.add_le_add (Nat.mul_le_mul_right r a) (Nat.mul_le_mul_right q b)
    _ = (p * r + u * q) * z + e * (z * N) := by subst sum; grind
    _ ≤ (p' * N + N) * z + e * (z * N) := Nat.add_le_add_right (Nat.mul_le_mul_right z down) _
    _ = p' * (z * N) + (e + 1) * (z * N) := by grind

/-- **After `e` edges no entry of the table is further than `e` units away from the probability.** -/
theorem close {w c q : Nat → Nat} {n W M : Nat} (small : ∀ i < n, q i ≤ 4294967296) (first : w 0 = M ∧ ∀ v, 1 ≤ v → v < 2 ^ W → w v = 0)
    (row : ∀ i, i < n → c i < 2 ^ W ∧ ∀ v, v < 2 ^ W →
      w ((i + 1) * 2 ^ W + v) + (w (i * 2 ^ W + v) * q i) >>> 32 = w (i * 2 ^ W + v) + (w (i * 2 ^ W + (v ^^^ c i)) * q i) >>> 32) :
    ∀ e, e ≤ n → ∀ v, v < 2 ^ W → w (e * 2 ^ W + v) * 4294967296 ^ e ≤ M * spread c q e v + e * 4294967296 ^ e ∧
      M * spread c q e v ≤ w (e * 2 ^ W + v) * 4294967296 ^ e + e * 4294967296 ^ e := by
  intro e
  induction e with
  | zero =>
    intro _ v hv
    rw [Nat.zero_mul, Nat.zero_add, spread]
    by_cases h : 0 = v
    · subst h; simp [first.1]
    · simp [h, first.2 v (by omega) hv]
  | succ e ih =>
    intro le v hv
    have ⟨low, step⟩ := row e (by omega)
    have ⟨a, b⟩ := ih (by omega) v hv
    have ⟨c', d⟩ := ih (by omega) (v ^^^ c e) (Nat.xor_lt_two_pow hv low)
    have ⟨up, down⟩ := step_close (small e (by omega)) (step v hv)
    have sum := Nat.sub_add_cancel (small e (by omega))
    rw [spread, Nat.pow_succ]
    exact ⟨mix_up sum a c' up, mix_down sum b d down⟩

/-! ## Detectors and observables in one number -/

theorem xorAll_map {f : Nat → Nat} (zero : f 0 = 0) (hom : ∀ a b, f (a ^^^ b) = f a ^^^ f b) {g : Nat → Nat} (l : List Nat) :
    f (xorAll l g) = xorAll l fun d => f (g d) := by
  induction l with
  | nil => exact zero
  | cons d l ih => rw [xorAll_cons, xorAll_cons, hom, ih]

/-- `a + (b << D)` has the detectors `a` in its first `D` bits, and the observables `b` in the others. -/
theorem two_parts {a b D : Nat} (h : a < 2 ^ D) : (a + b <<< D) % 2 ^ D = a ∧ (a + b <<< D) >>> D = b := by
  rw [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h, Nat.add_mul_div_right _ _ (Nat.two_pow_pos D),
    Nat.div_eq_of_lt h, Nat.zero_add]
  exact ⟨rfl, rfl⟩

variable {B : Board}

/-- What the edges `x` flip, in one number. -/
theorem flips_both [good : B.Good] {c : Nat → Nat} (cols : ∀ i, i < B.graph.length → c i = (sumAll (B.ends i) fun d => 1 <<< d) + B.flips i <<< B.detectors) (x : Choice) :
    (xorAll (between 0 B.graph.length) fun i => (x i).toNat * c i) % 2 ^ B.detectors = B.graph.syndrome x ∧
      (xorAll (between 0 B.graph.length) fun i => (x i).toNat * c i) >>> B.detectors = B.graph.observables x := by
  rw [xorAll_map (f := (· % 2 ^ B.detectors)) (Nat.zero_mod _) (fun _ _ => Nat.xor_mod_two_pow),
    xorAll_map (f := (· >>> B.detectors)) (Nat.zero_shiftRight _) (fun _ _ => Nat.shiftRight_xor_distrib), flips_sum,
    ← syndrome_code B.graph x good.once good.inside]
  have each (i : Nat) (h : i < B.graph.length) := two_parts (b := B.flips i) (code_lt (B := B) (e := i))
  constructor
  · refine xorAll_in fun i _ h => ?_
    rw [cols i h]
    cases x i
    · simp
    · simp only [Bool.toNat_true, Nat.one_mul]; exact (each i h).1
  · refine xorAll_in fun i _ h => ?_
    rw [cols i h]
    cases x i
    · simp
    · simp only [Bool.toNat_true, Nat.one_mul]; exact (each i h).2

/-- The number that `spread` computes is `ℙ[∂T = s ∧ L(T) = o]`, times `2^(32·|E|)`. -/
theorem spread_likely [B.Good] {c : Nat → Nat} (cols : ∀ i, i < B.graph.length → c i = (sumAll (B.ends i) fun d => 1 <<< d) + B.flips i <<< B.detectors)
    {s o : Nat} (h : s < 2 ^ B.detectors) : spread c B.weight B.graph.length (s + o <<< B.detectors) = B.graph.likely s o := by
  rw [spread_sum, Graph.likely]
  congr 1
  refine List.map_congr_left fun x _ => ?_
  have ⟨a, b⟩ := flips_both cols x
  have ⟨a', b'⟩ := two_parts (b := o) h
  have : (xorAll (between 0 B.graph.length) fun i => (x i).toNat * c i) = s + o <<< B.detectors ↔ B.graph.syndrome x = s ∧ B.graph.observables x = o := by
    rw [← a, ← b]
    constructor
    · intro e; rw [e]; exact ⟨a', b'⟩
    · rintro ⟨e, e'⟩
      rw [← Nat.div_add_mod (xorAll _ _) (2 ^ B.detectors), ← Nat.shiftRight_eq_div_pow, e, e', Nat.shiftLeft_eq, Nat.mul_comm, Nat.add_comm]
  simp only [this]; rfl

/-- What no set of edges flips is impossible. -/
theorem likely_none {K s o : Nat} (few : ∀ i, i < B.graph.length → B.flips i < 2 ^ K) (h : 2 ^ K ≤ o) : B.graph.likely s o = 0 := by
  have (l : List Choice) : (l.map fun x => if B.graph.syndrome x = s ∧ B.graph.observables x = o then B.graph.chance x else 0).sum = 0 := by
    induction l with
    | nil => rfl
    | cons x l ih =>
      have small : B.graph.observables x < 2 ^ K := by
        rw [flips_sum]
        refine xorAll_lt fun i m => ?_
        cases x i with
        | false => rw [Bool.toNat_false, Nat.zero_mul]; exact Nat.two_pow_pos _
        | true => rw [Bool.toNat_true, Nat.one_mul]; exact few i (mem_between.1 m).2
      rw [List.map_cons, List.sum_cons, ih, if_neg fun e => by omega]
  exact this _

/-! ## The promise, and what it says about other decoders -/

/-- `likeliest within a/b`: for the syndrome `s` no answer is more likely than the one of the decoder by more than `a/b`:
`ℙ[∂T = s ∧ L(T) = o] ≤ ℙ[∂T = s ∧ L(T) = c] + a/b`. -/
def IR.Decoder.Likeliest {W : Type} (D : IR.Decoder W) (G : Graph) (n a b : Nat) : Prop :=
  D.Every n fun s c => ∀ o, b * G.likely s o ≤ b * G.likely s c + a * 4294967296 ^ G.length

/-- `ℙ[L(T) = f(∂T)]`, times `2^(32·|E|)`: how likely the answer `f(s)` to the syndrome `s` is what the errors flip. -/
def Graph.agrees (G : Graph) (f : Nat → Nat) : Nat := ((everySet G.length).map fun x => if G.observables x = f (G.syndrome x) then G.chance x else 0).sum

/-- It is a sum over all syndromes. -/
theorem agrees_sum {G : Graph} {f : Nat → Nat} {n : Nat} (low : ∀ x, G.syndrome x < 2 ^ n) :
    G.agrees f = sumAll (between 0 (2 ^ n)) fun s => G.likely s (f s) := by
  unfold Graph.agrees Graph.likely
  generalize everySet G.length = l
  induction l with
  | nil => simp only [List.map_nil, List.sum_nil]; rw [sum_const, Nat.mul_zero]
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [sum_add, ← ih]
    congr 1
    have (a N : Nat) (k : Nat → Nat) : (sumAll (between 0 N) fun s => if a = s then k s else 0) = if a < N then k a else 0 := by
      induction N with
      | zero => rw [none_left]; rfl
      | succ N ih =>
        rw [sum_next, ih]
        by_cases h : a = N
        · subst h; simp
        · simp only [if_neg h, Nat.add_zero]
          by_cases l : a < N
          · rw [if_pos l, if_pos (by omega)]
          · rw [if_neg l, if_neg (by omega)]
    have h := this (G.syndrome x) (2 ^ n) fun s => if G.observables x = f s then G.chance x else 0
    rw [if_pos (low x)] at h
    rw [← h]
    exact sumAll_in fun s _ _ => by by_cases a : G.syndrome x = s <;> simp [a]

/-- **No decoder does better by more than `2^D·a/b`.**  `f` is any function of the syndrome, and `g` the answers of the decoder: `ℙ[L(T) = f(∂T)] ≤ ℙ[L(T) = g(∂T)] +
2^D·a/b`. -/
theorem IR.Decoder.Likeliest.best {W : Type} {D : IR.Decoder W} {G : Graph} {n a b : Nat} (h : D.Likeliest G n a b) (low : ∀ x, G.syndrome x < 2 ^ n)
    {words : W} {g : Nat → Nat} (is : ∀ s < 2 ^ n, D.Answers s words (g s)) (f : Nat → Nat) :
    b * G.agrees f ≤ b * G.agrees g + 2 ^ n * (a * 4294967296 ^ G.length) := by
  rw [agrees_sum low, agrees_sum low]
  have (N : Nat) (le : N ≤ 2 ^ n) : b * (sumAll (between 0 N) fun s => G.likely s (f s)) ≤
      b * (sumAll (between 0 N) fun s => G.likely s (g s)) + N * (a * 4294967296 ^ G.length) := by
    induction N with
    | zero => rw [none_left]; simp [sumAll]
    | succ N ih =>
      have one := h N (by omega) words (g N) (is N (by omega)) (f N)
      have := ih (by omega)
      rw [sum_next, sum_next, Nat.mul_add, Nat.mul_add, Nat.succ_mul]
      omega
  exact this _ (Nat.le_refl _)

/-! ## The best possible decoder, as a fact about the graph -/

/-- The largest one of `f 0`, …, `f (n - 1)`. -/
def largest (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => max (largest f n) (f n)

theorem le_largest {f : Nat → Nat} : ∀ {n i : Nat}, i < n → f i ≤ largest f n := by
  intro n
  induction n with
  | zero => intro i h; omega
  | succ n ih =>
    intro i h
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ h) with l | rfl
    · exact Nat.le_trans (ih l) (Nat.le_max_left ..)
    · exact Nat.le_max_right ..

theorem largest_le {f : Nat → Nat} {m : Nat} : ∀ {n : Nat}, (∀ i < n, f i ≤ m) → largest f n ≤ m := by
  intro n
  induction n with
  | zero => exact fun _ => Nat.zero_le _
  | succ n ih => exact fun h => Nat.max_le.2 ⟨ih fun i l => h i (by omega), h n (by omega)⟩

/-- `Σ s, max o, ℙ[∂T = s ∧ L(T) = o]`, times `2^(32·|E|)`: how often the best possible decoder answers what the errors flip. -/
def Graph.best (G : Graph) (n k : Nat) : Nat := sumAll (between 0 (2 ^ n)) fun s => largest (G.likely s) (2 ^ k)

/-- **No function of the syndrome does better.** -/
theorem agrees_le [good : B.Good] {k : Nat} (few : ∀ i, i < B.graph.length → B.flips i < 2 ^ k) (low : ∀ x, B.graph.syndrome x < 2 ^ B.detectors) (f : Nat → Nat) :
    B.graph.agrees f ≤ B.graph.best B.detectors k := by
  rw [agrees_sum low]
  unfold Graph.best
  generalize between 0 (2 ^ B.detectors) = l
  induction l with
  | nil => exact Nat.le_refl _
  | cons s l ih =>
    rw [sumAll_cons, sumAll_cons]
    refine Nat.add_le_add ?_ ih
    by_cases h : f s < 2 ^ k
    · exact le_largest h
    · rw [likely_none few (Nat.not_lt.1 h)]; exact Nat.zero_le _

/-- **A decoder that is `likeliest within a/b` is as good as the best one, but for `2^D·a/b`.** -/
theorem IR.Decoder.Likeliest.near {W : Type} {D : IR.Decoder W} {G : Graph} {n a b : Nat} (h : D.Likeliest G n a b) (low : ∀ x, G.syndrome x < 2 ^ n)
    {words : W} {g : Nat → Nat} (is : ∀ s < 2 ^ n, D.Answers s words (g s)) (k : Nat) :
    b * G.best n k ≤ b * G.agrees g + 2 ^ n * (a * 4294967296 ^ G.length) := by
  have (s : Nat) : ∃ o, largest (G.likely s) (2 ^ k) ≤ G.likely s o := by
    generalize 2 ^ k = m
    induction m with
    | zero => exact ⟨0, Nat.zero_le _⟩
    | succ m ih =>
      obtain ⟨o, h⟩ := ih
      by_cases l : G.likely s o ≤ G.likely s m
      · exact ⟨m, Nat.max_le.2 ⟨Nat.le_trans h l, Nat.le_refl _⟩⟩
      · exact ⟨o, Nat.max_le.2 ⟨h, Nat.le_of_lt (Nat.not_le.1 l)⟩⟩
  refine Nat.le_trans (Nat.mul_le_mul_left b ?_) (h.best low is fun s => Classical.choose (this s))
  rw [agrees_sum low]
  unfold Graph.best
  generalize between 0 (2 ^ n) = l
  induction l with
  | nil => exact Nat.le_refl _
  | cons s l ih => rw [sumAll_cons, sumAll_cons]; exact Nat.add_le_add (Classical.choose_spec (this s)) ih

/-! ### … which the kernel can compute -/

/-- A row of the exact table, as a list. -/
def spreadRow (c q : Nat → Nat) (W : Nat) : Nat → List Nat
  | 0 => (List.range (2 ^ W)).map fun v => if 0 = v then 1 else 0
  | e + 1 => next (spreadRow c q W e) (c e) (q e)
where
  next (r : List Nat) (c q : Nat) : List Nat := (List.range (2 ^ W)).map fun v => r.getD v 0 * (4294967296 - q) + r.getD (v ^^^ c) 0 * q

theorem spreadRow_is {c q : Nat → Nat} {W : Nat} : ∀ {e : Nat}, (∀ i < e, c i < 2 ^ W) → ∀ v < 2 ^ W, (spreadRow c q W e).getD v 0 = spread c q e v := by
  intro e
  induction e with
  | zero => intro _ v hv; simp [spreadRow, spread, List.getD_eq_getElem?_getD, hv]
  | succ e ih =>
    intro low v hv
    have := ih fun i h => low i (by omega)
    rw [spreadRow, spreadRow.next, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hv, Option.map_some, Option.getD_some, this v hv,
      this _ (Nat.xor_lt_two_pow hv (low e (by omega))), spread]

/-- `Σ s, max o` from the last row. -/
def IR.Named.Board.bestFrom (B : Board) (r : List Nat) (k : Nat) : Nat :=
  sumAll (between 0 (2 ^ B.detectors)) fun s => largest (fun o => r.getD (s + o <<< B.detectors) 0) (2 ^ k)

/-- **How good the best possible decoder is**: a number that the kernel computes from the graph. -/
theorem best_is [B.Good] {k : Nat} (few : ∀ i, i < B.graph.length → B.flips i < 2 ^ k)
    {c : Nat → Nat} (cols : ∀ i, i < B.graph.length → c i = (sumAll (B.ends i) fun d => 1 <<< d) + B.flips i <<< B.detectors) :
    B.graph.best B.detectors k = B.bestFrom (spreadRow c B.weight (B.detectors + k) B.graph.length) k := by
  refine sumAll_in fun s _ hs => ?_
  have same (o : Nat) (ho : o < 2 ^ k) : (spreadRow c B.weight (B.detectors + k) B.graph.length).getD (s + o <<< B.detectors) 0 = B.graph.likely s o := by
    rw [spreadRow_is (fun i h => by rw [cols i h]; exact two_low code_lt (few i h)) _ (two_low hs ho), spread_likely cols hs]
  have (m : Nat) (le : m ≤ 2 ^ k) : largest (B.graph.likely s) m = largest (fun o => (spreadRow c B.weight (B.detectors + k) B.graph.length).getD (s + o <<< B.detectors) 0) m := by
    induction m with
    | zero => rfl
    | succ m ih => rw [largest, largest, ih (by omega), same m (by omega)]
  exact this _ (Nat.le_refl _)
where
  two_low {f o D K : Nat} (hf : f < 2 ^ D) (ho : o < 2 ^ K) : f + o <<< D < 2 ^ (D + K) := by
    have b := Nat.mul_le_mul_right (2 ^ D) (Nat.succ_le_of_lt ho)
    rw [Nat.shiftLeft_eq, Nat.pow_add, Nat.mul_comm (2 ^ D)]
    rw [Nat.succ_mul] at b
    omega

end DecoderProof
