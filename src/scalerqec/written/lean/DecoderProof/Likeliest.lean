import DecoderProof.LikeliestText
import DecoderProof.Chances
/-!
# The most likely answer from a table

`p[e, v]` is how likely the first `e` edges flip the bits `v`, which are the detectors and behind them the observables, in units of `2^-31` and rounded.
The program fills this table edge by edge, and gives the answer with the largest entry for the syndrome.  `right` is the derivation: no answer is
more likely than this one by more than `|E|/2^30`.
-/
namespace DecoderProof.IR.Named.Likeliest
open Table
variable {B : Board} {σ : State}

/-- The high word of a product, from products of numbers with 16 bits. -/
theorem high_word {a b : Nat} (ha : a < 4294967296) (hb : b < 4294967296) :
    ((Op.eval .srl a 16 * Op.eval .srl b 16 % 4294967296 +
      Op.eval .srl ((Op.eval .srl a 16 * (b &&& 65535) % 4294967296 + Op.eval .srl ((a &&& 65535) * (b &&& 65535) % 4294967296) 16) % 4294967296) 16) % 4294967296 +
      Op.eval .srl (((a &&& 65535) * Op.eval .srl b 16 % 4294967296 +
        ((Op.eval .srl a 16 * (b &&& 65535) % 4294967296 + Op.eval .srl ((a &&& 65535) * (b &&& 65535) % 4294967296) 16) % 4294967296 &&& 65535)) % 4294967296) 16) %
      4294967296 = (a * b) >>> 32 := by
  have shift (x : Nat) : Op.eval .srl x 16 = x / 65536 := by simp [Op.eval, Nat.shiftRight_eq_div_pow]
  have low (x : Nat) : x &&& 65535 = x % 65536 := Nat.and_two_pow_sub_one_eq_mod x 16
  simp only [shift, low, Nat.shiftRight_eq_div_pow, Nat.reducePow]
  have e : a * b = a / 65536 * (b / 65536) * 4294967296 + (a / 65536 * (b % 65536) + a % 65536 * (b / 65536)) * 65536 + a % 65536 * (b % 65536) := by
    conv => lhs; rw [← Nat.div_add_mod a 65536, ← Nat.div_add_mod b 65536]
    grind
  rw [e]
  have h1 : a / 65536 ≤ 65535 := by omega
  have h2 : b / 65536 ≤ 65535 := by omega
  have h3 : a % 65536 ≤ 65535 := by omega
  have h4 : b % 65536 ≤ 65535 := by omega
  have p1 := Nat.mul_le_mul h1 h2
  have p2 := Nat.mul_le_mul h1 h4
  have p3 := Nat.mul_le_mul h3 h2
  have p4 := Nat.mul_le_mul h3 h4
  generalize a / 65536 * (b / 65536) = A at *
  generalize a / 65536 * (b % 65536) = B at *
  generalize a % 65536 * (b / 65536) = C at *
  generalize a % 65536 * (b % 65536) = L at *
  omega

/-- What stands in the next row, in registers. -/
theorem entry {a b q x y : Nat} (ha : a ≤ 2147483648) (hb : b ≤ 2147483648) (hq : q < 4294967296) (hx : x = (a * q) >>> 32) (hy : y = (b * q) >>> 32) :
    ((a + (4294967296 - x)) % 4294967296 + y) % 4294967296 + (a * q) >>> 32 = a + (b * q) >>> 32 := by
  have xa : (a * q) >>> 32 ≤ a := by
    rw [Nat.shiftRight_eq_div_pow]
    exact Nat.div_le_of_le_mul (by rw [Nat.mul_comm]; exact Nat.mul_le_mul_right a (Nat.le_of_lt hq))
  have most := step_most (p := a) (u := b) (p' := a - (a * q) >>> 32 + (b * q) >>> 32) (Nat.le_of_lt hq) (by omega) ha hb
  omega

/-- One step for one entry: `p' = p − ⌊p·q⌋ + ⌊u·q⌋`, with `q` in units of `2^-32`. -/
abbrev Step (q p' p u : Nat) : Prop := p' + (p * q) >>> 32 = p + (u * q) >>> 32

variable {w c k : Nat → Nat} {e t a D m : Nat}

theorem low_entry {u : Nat} (most : ∀ u, u < 2 ^ D → w (e * 2 ^ D + u) ≤ 2147483648) (hu : u < 2 ^ D) : w (e * 2 ^ D + u) < 4294967296 :=
  Nat.lt_of_le_of_lt (most u hu) (by decide)

theorem keep_each (row : ∀ i, i < e → c i < 2 ^ D ∧ ∀ u, u < 2 ^ D → Step (k i) (w ((i + 1) * 2 ^ D + u)) (w (i * 2 ^ D + u)) (w (i * 2 ^ D + (u ^^^ c i))))
    {i u : Nat} (hi : i < e) (hu : u < 2 ^ D) :
    Step (k i) (if (i + 1) * 2 ^ D + u = (e + 1) * 2 ^ D + t then a else w ((i + 1) * 2 ^ D + u))
      (if i * 2 ^ D + u = (e + 1) * 2 ^ D + t then a else w (i * 2 ^ D + u))
      (if i * 2 ^ D + (u ^^^ c i) = (e + 1) * 2 ^ D + t then a else w (i * 2 ^ D + (u ^^^ c i))) := by
  rw [apart hi hu, apart (Nat.le_of_lt hi) hu, apart (Nat.le_of_lt hi) (Nat.xor_lt_two_pow hu (row i hi).1)]
  exact (row i hi).2 u hu

theorem fill_each (ht : t < 2 ^ D) (hc : c e < 2 ^ D) (value : Step (k e) a (w (e * 2 ^ D + t)) (w (e * 2 ^ D + (t ^^^ c e))))
    (before : ∀ u, u < t → Step (k e) (w ((e + 1) * 2 ^ D + u)) (w (e * 2 ^ D + u)) (w (e * 2 ^ D + (u ^^^ c e)))) {u : Nat} (hu : u < (t + 1) % 4294967296) :
    Step (k e) (if (e + 1) * 2 ^ D + u = (e + 1) * 2 ^ D + t then a else w ((e + 1) * 2 ^ D + u))
      (if e * 2 ^ D + u = (e + 1) * 2 ^ D + t then a else w (e * 2 ^ D + u))
      (if e * 2 ^ D + (u ^^^ c e) = (e + 1) * 2 ^ D + t then a else w (e * 2 ^ D + (u ^^^ c e))) := by
  have hu := Nat.lt_of_lt_of_le hu (Nat.mod_le ..)
  rw [apart (Nat.le_refl _) (by omega), apart (Nat.le_refl _) (Nat.xor_lt_two_pow (by omega) hc)]
  by_cases h : u = t
  · subst h; rw [if_pos rfl]; exact value
  · rw [if_neg (by omega)]; exact before u (by omega)

theorem next_each (row : ∀ i, i < e → c i < 2 ^ D ∧ ∀ u, u < 2 ^ D → Step (k i) (w ((i + 1) * 2 ^ D + u)) (w (i * 2 ^ D + u)) (w (i * 2 ^ D + (u ^^^ c i))))
    (hc : c e < 2 ^ D) (now : ∀ u, u < t → Step (k e) (w ((e + 1) * 2 ^ D + u)) (w (e * 2 ^ D + u)) (w (e * 2 ^ D + (u ^^^ c e)))) (full : 2 ^ D ≤ t)
    {i : Nat} (hi : i < e + 1) : c i < 2 ^ D ∧ ∀ u, u < 2 ^ D → Step (k i) (w ((i + 1) * 2 ^ D + u)) (w (i * 2 ^ D + u)) (w (i * 2 ^ D + (u ^^^ c i))) := by
  rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with l | rfl
  · exact row i l
  · exact ⟨hc, fun u hu => now u (Nat.lt_of_lt_of_le hu full)⟩

theorem next_low (small : k e < 4294967296) (most : ∀ u, u < 2 ^ D → w (e * 2 ^ D + u) ≤ m) (hc : c e < 2 ^ D)
    (now : ∀ u, u < t → Step (k e) (w ((e + 1) * 2 ^ D + u)) (w (e * 2 ^ D + u)) (w (e * 2 ^ D + (u ^^^ c e)))) (full : 2 ^ D ≤ t) {u : Nat} (hu : u < 2 ^ D) :
    w ((e + 1) * 2 ^ D + u) ≤ m :=
  step_most (Nat.le_of_lt small) (now u (Nat.lt_of_lt_of_le hu full)) (most u hu) (most _ (Nat.xor_lt_two_pow hu hc))

/-- The observables of an edge, behind the detectors. -/
theorem behind {x K : Nat} (h : x < 2 ^ K) (small : D + K < 32) : Op.eval .sll x D = x <<< D := by
  have : x * 2 ^ D < 2 ^ 32 := Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right h (Nat.two_pow_pos D))
    (by rw [← Nat.pow_add]; exact Nat.pow_le_pow_right (by decide) (by omega))
  simp only [Op.eval, Nat.mod_eq_of_lt (show D < 32 by omega), size_eq]
  rw [Nat.mod_eq_of_lt (by rw [Nat.shiftLeft_eq]; exact this)]

theorem column_low [B.Good] {i K : Nat} (h : B.flips i < 2 ^ K) : (sumAll (B.ends i) fun d => 1 <<< d) + B.flips i <<< B.detectors < 2 ^ (B.detectors + K) := by
  have a := code_lt (B := B) (e := i)
  have b := Nat.mul_le_mul_right (2 ^ B.detectors) (Nat.succ_le_of_lt h)
  rw [Nat.shiftLeft_eq, Nat.pow_add, Nat.mul_comm (2 ^ B.detectors)]
  rw [Nat.succ_mul] at b
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_right a _) (by omega)

/-- The columns up to the next edge. -/
theorem next_few {K : Nat} {f g : Nat → Nat} (cols : ∀ i, i < e → f i < K ∧ c i = g i) (few : f e < K) {i : Nat} (hi : i < (e + 1) % 4294967296) : f i < K := by
  have hi := Nat.lt_of_lt_of_le hi (Nat.mod_le ..)
  rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with l | rfl
  · exact (cols i l).1
  · exact few

theorem next_column {K v : Nat} {f g : Nat → Nat} (cols : ∀ i, i < e → f i < K ∧ c i = g i) (new : v = g e) {i : Nat} (hi : i < (e + 1) % 4294967296) :
    (if i = e then v else c i) = g i := by
  have hi := Nat.lt_of_lt_of_le hi (Nat.mod_le ..)
  split
  · rename_i h; subst h; exact new
  · exact (cols i (by omega)).2

/-- What holds at the end: no answer is more likely than this one by more than `|E|/2^30`. -/
def Good (B : Board) (s : Nat) (_ : Choice) (σ : State) : Prop :=
  ∀ o, 1073741824 * B.graph.likely s o ≤ 1073741824 * B.graph.likely s (σ.var 0) + B.graph.length * 4294967296 ^ B.graph.length

/-- The place of an answer. -/
theorem answer_low {f o K : Nat} (hf : f < 2 ^ D) (ho : o < 2 ^ K) : f + o <<< D < 2 ^ (D + K) := by
  have b := Nat.mul_le_mul_right (2 ^ D) (Nat.succ_le_of_lt ho)
  rw [Nat.shiftLeft_eq, Nat.pow_add, Nat.mul_comm (2 ^ D)]
  rw [Nat.succ_mul] at b
  omega

theorem answer_word {f o K E : Nat} (small : (E + 1) * 2 ^ (D + K) < 1073741824) (hf : f < 2 ^ D) (ho : o < 2 ^ K) :
    (E * 2 ^ (D + K) + (f + Op.eval .sll o D) % 4294967296) % 4294967296 = E * 2 ^ (D + K) + (f + o <<< D) := by
  have := answer_low hf ho
  have : (E + 1) * 2 ^ (D + K) = E * 2 ^ (D + K) + 2 ^ (D + K) := Nat.succ_mul ..
  rw [behind ho (Table.word small)]
  generalize f + o <<< D = x at *
  omega

/-- The largest entry up to the next answer. -/
theorem next_largest {p : Nat → Nat} {o best : Nat} {P : Nat → Prop} (before : ∀ u, u < o → P u → p u ≤ best) {new : Nat} (keeps : best ≤ new) (own : p o ≤ new)
    {u : Nat} (hu : u < (o + 1) % 4294967296) (h : P u) : p u ≤ new := by
  have hu := Nat.lt_of_lt_of_le hu (Nat.mod_le ..)
  rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hu) with l | rfl
  · exact Nat.le_trans (before u l h) keeps
  · exact own

/-- The last row has the probabilities, and the answer has the largest one. -/
theorem finished [B.Good] {s f n out best v : Nat} (chances : ∀ e, B.weight e < 4294967296)
    (cols : ∀ i, i < v → B.flips i < 2 ^ B.observables ∧ c i = (sumAll (B.ends i) fun d => 1 <<< d) + B.flips i <<< B.detectors) (all : B.graph.length ≤ v)
    (one : w 0 = 2147483648) (none : ∀ u, 1 ≤ u → u < 2 ^ (B.detectors + B.observables) → w u = 0)
    (row : ∀ i, i < e → c i < 2 ^ (B.detectors + B.observables) ∧ ∀ u, u < 2 ^ (B.detectors + B.observables) → Step (B.weight i)
      (w ((i + 1) * 2 ^ (B.detectors + B.observables) + u)) (w (i * 2 ^ (B.detectors + B.observables) + u)) (w (i * 2 ^ (B.detectors + B.observables) + (u ^^^ c i))))
    (le : e ≤ B.graph.length) (ge : B.graph.length ≤ e) (is : best = w (B.graph.length * 2 ^ (B.detectors + B.observables) + (f + out <<< B.detectors)))
    (place : f + out <<< B.detectors < 2 ^ (B.detectors + B.observables))
    (most : ∀ u, u < n → f + u <<< B.detectors < 2 ^ (B.detectors + B.observables) → w (B.graph.length * 2 ^ (B.detectors + B.observables) + (f + u <<< B.detectors)) ≤ best)
    (full : 2 ^ B.observables ≤ n) (number : f = s) (known : s < 2 ^ B.detectors) :
    ∀ o, 1073741824 * B.graph.likely s o ≤ 1073741824 * B.graph.likely s out + B.graph.length * 4294967296 ^ B.graph.length := by
  obtain rfl := Nat.le_antisymm le ge
  subst number
  have cols' (i : Nat) (h : i < B.graph.length) := cols i (Nat.lt_of_lt_of_le h all)
  have near := close (fun i _ => Nat.le_of_lt (chances i)) ⟨one, none⟩ row B.graph.length (Nat.le_refl _)
  intro o
  by_cases h : o < 2 ^ B.observables
  · have low := answer_low known h
    have a := (near _ low).2
    have b := (near _ place).1
    have less := Nat.mul_le_mul_right (4294967296 ^ B.graph.length) (most o (Nat.lt_of_lt_of_le h full) low)
    rw [is] at less
    rw [spread_likely (fun i h => (cols' i h).2) known] at a b
    omega
  · rw [likely_none (fun i h => (cols' i h).1) (Nat.not_lt.1 h), Nat.mul_zero]; exact Nat.zero_le _

set_option linter.all false
set_option maxHeartbeats 4000000
theorem right [B.Good] {s : Nat} {T : Choice} {sure : Bool} (small : (B.graph.length + 1) * 2 ^ (B.detectors + B.observables) < 1073741824)
    (known : s < 2 ^ B.detectors) (chances : ∀ e, B.weight e < 4294967296) (happens : sure = true → ∀ i, i < B.graph.length → B.flips i < 2 ^ B.observables) :
    text.duties B sure (given s T 0) (Good B s T) ∧ text.before B sure (given s T 0) (Good B s T) (start s) := by
  have d32 := Table.word small
  have pos := Nat.two_pow_pos (B.detectors + B.observables)
  have width : (B.graph.length + 1) * 2 ^ (B.detectors + B.observables) =
    B.graph.length * 2 ^ (B.detectors + B.observables) + 2 ^ (B.detectors + B.observables) := Nat.succ_mul ..
  have edges : B.graph.length < 1073741824 := by have := Nat.le_mul_of_pos_right (B.graph.length + 1) pos; omega
  have last {f : Nat} (h : f < 2 ^ (B.detectors + B.observables)) :
    (B.graph.length * 2 ^ (B.detectors + B.observables) + f) % 4294967296 = B.graph.length * 2 ^ (B.detectors + B.observables) + f := Nat.mod_eq_of_lt (by omega)
  simp only [text, Proof.duties, Proof.before, does, Formula.holds, Term.val, Val.val, Size.val, State.set, State.setBit, State.setWord, start,
    Board.among, Board.list, write, Named.put, ↓ltu_ne, ↓ltu_eq, eval_ltu, eval_add, eval_sub, eval_mul, eval_and, eval_xor,
    xorAll_nil, xorAll_cons, did_val, given_did, given_bit, size_eq,
    Nat.zero_le, Nat.zero_mul, Nat.zero_xor, Nat.xor_zero, Nat.zero_add, Nat.reduceEqDiff, Nat.reduceBEq, beq_self_eq_true, Bool.false_eq_true,
    false_implies, true_and, and_true, false_and, if_true, if_false, and_imp, forall_const, implies_true, not_false_eq_true, reduceIte, ne_eq, Nat.not_lt]
  repeat' first | with_reducible exact True.intro | with_reducible assumption | with_reducible apply And.intro | with_reducible intro
  all_goals try have he := (by with_reducible assumption : State.var _ 17 < List.length _)
  all_goals try have ht := (by with_reducible assumption : State.var _ 22 < 2 ^ _)
  all_goals try have hu := Nat.xor_lt_two_pow ht (by with_reducible assumption : State.word _ 1 (State.var _ 17) < 2 ^ _)
  all_goals try have r := rows (N := 2 ^ (B.detectors + B.observables)) he
  all_goals try have m := next_word he edges
  all_goals try have p := place small (Nat.lt_succ_of_lt he) ht
  all_goals try have p' := place small (Nat.lt_succ_of_lt he) hu
  all_goals try have p'' := place small (Nat.add_lt_add_right he 1) ht
  all_goals try simp only [m, p, p', p'']
  all_goals try simp only [m] at *
  all_goals try simp only [p, p'] at *
  all_goals try omega
  all_goals try
    (have ha := low_entry (w := State.word _ 2) (e := State.var _ 17) (by with_reducible assumption) ht
     have hb := low_entry (w := State.word _ 2) (e := State.var _ 17) (by with_reducible assumption) hu
     rw [high_word ha (chances _), high_word hb (chances _)])
  · -- the syndrome, bit by bit
    rename_i is _ same h
    rw [same _ h, Nat.mod_eq_of_lt (a := State.var _ 2 + 1) (by omega)]
    exact number_next is (by omega)
  -- the bits of an edge
  · exact happens (by assumption) _ (by assumption)
  · rw [behind (by assumption) d32, Nat.add_comm]
  · refine code_next (by rw [← code_cons]; assumption) ?_
    exact Nat.lt_trans (column_low (by assumption)) (Nat.pow_lt_pow_right (by decide) d32)
  · exact next_few (c := State.word _ 1) (g := fun i => (sumAll (B.ends i) fun d => 1 <<< d) + B.flips i <<< B.detectors) (by assumption) (by assumption) (by assumption)
  · exact next_column (f := B.flips) (g := fun i => (sumAll (B.ends i) fun d => 1 <<< d) + B.flips i <<< B.detectors) (by assumption) (by assumption) (by assumption)
  -- the first row
  · rw [if_neg (by omega)]; assumption
  · split
    · rfl
    · exact (by with_reducible assumption : ∀ u, 1 ≤ u → u < State.var _ 14 → State.word _ 2 u = 0) _ (by assumption) (by omega)
  · exact (by with_reducible assumption : ∀ u, 1 ≤ u → u < State.var _ 14 → State.word _ 2 u = 0) _ (by assumption) (by omega)
  · rename_i i _
    by_cases h : i = 0
    · subst h; exact Nat.le_of_eq (by assumption)
    · rw [(by with_reducible assumption : ∀ u, 1 ≤ u → u < State.var _ 14 → State.word _ 2 u = 0) i (by omega) (by omega)]; exact Nat.zero_le _
  · have col := (by with_reducible assumption : ∀ i, i < State.var _ 4 → B.flips i < _ ∧ _) (State.var _ 17) (Nat.lt_of_lt_of_le he (by assumption))
    rw [col.2]; exact column_low col.1
  -- the next entry
  · rw [if_neg (by omega)]; assumption
  · exact keep_first (by assumption) (by assumption) (by assumption)
  · exact ((by with_reducible assumption : ∀ i, i < State.var _ 17 → State.word _ 1 i < _ ∧ _) _ (by assumption)).1
  · exact keep_each (by assumption) (by assumption) (by assumption)
  · exact keep_most (by assumption) (by assumption)
  · refine fill_each ht (by assumption) ?_ (by assumption) (by assumption)
    exact entry ((by with_reducible assumption : ∀ u, u < _ → State.word _ 2 (State.var _ 17 * _ + u) ≤ 2147483648) _ ht)
      ((by with_reducible assumption : ∀ u, u < _ → State.word _ 2 (State.var _ 17 * _ + u) ≤ 2147483648) _ hu) (chances _) rfl rfl
  -- the next row is full
  · exact (next_each (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)).1
  · exact (next_each (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)).2 _ (by assumption)
  · exact next_low (chances _) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  -- the largest entry
  all_goals try have number := same_number (by with_reducible assumption : State.var _ 1 = _) (by with_reducible assumption) (by with_reducible assumption) known
  · rw [number, last (Nat.lt_of_lt_of_le known (Nat.pow_le_pow_right (by decide) (Nat.le_add_right ..)))]
    have := Nat.lt_of_lt_of_le known (Nat.pow_le_pow_right (Nat.zero_lt_two) (Nat.le_add_right B.detectors B.observables)); omega
  · exact Nat.two_pow_pos _
  · rw [number]; exact known
  · rw [number]; exact answer_low known (Nat.two_pow_pos _)
  · rw [Nat.zero_shiftLeft, Nat.add_zero, number, last (Nat.lt_of_lt_of_le known (Nat.pow_le_pow_right (by decide) (Nat.le_add_right ..)))]
  -- the largest entry of the row
  all_goals try have ho := (by with_reducible assumption : State.var _ 48 < 2 ^ _)
  all_goals try rw [number]
  all_goals try simp only [number] at *
  all_goals try simp only [answer_word small known ho] at *
  · have := answer_low known ho; omega
  · exact answer_low known ho
  · exact next_largest (p := fun u => State.word _ 2 (B.graph.length * 2 ^ (B.detectors + B.observables) + (s + u <<< B.detectors)))
      (P := fun u => s + u <<< B.detectors < 2 ^ (B.detectors + B.observables)) (by assumption) (Nat.le_of_lt (by assumption)) (Nat.le_refl _) (by assumption) (by assumption)
  · exact next_largest (p := fun u => State.word _ 2 (B.graph.length * 2 ^ (B.detectors + B.observables) + (s + u <<< B.detectors)))
      (P := fun u => s + u <<< B.detectors < 2 ^ (B.detectors + B.observables)) (by assumption) (Nat.le_refl _) (by assumption) (by assumption) (by assumption)
  · exact finished chances (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
      (by assumption) (by assumption) rfl known
  · rfl
  · rw [Bool.true_and]

/-! ## What the program promises -/

/-- What is known at the end is about the answer. -/
theorem about (s : Nat) (T : Choice) : About (some [.var 0]) (Good B s T) := by
  rintro _ ⟨⟩ σ τ same h
  have a := same.var 0 (.head _)
  rw [Good, a]; exact h

variable {M : Plan} {turns : Nat} {p : Stmt}

/-- The arrays and tables that the memory has. -/
structure Fits (M : Plan) : Prop where
  table : M.arrays[2]? = some (false, .mul (.add .edges (.num 1)) (.pow (.num 2) (.add .detectors .observables)))
  used : .of 2 ∈ M.keys
  chances : .weight ∈ M.keys

/-- **`Likeliest ⊨ likeliest within g.edges/2^30`**, for every graph whose table fits into the memory, and for the instructions that run: for the syndrome `s` no answer is
more likely than the one of the program by more than `|E|/2^30`. -/
theorem likeliest [B.Good] (c : Compiles M text.cmd 0 p) (fits : Fits M) (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Likeliest B.graph B.detectors B.graph.length 1073741824 := by
  have small := array_fits c.first sized fits.table fits.used
  have each := every_set (P := text) (Q := Good B) (l := [.var 0]) c (by decide +kernel) about
    (fun s low T => right small low (weight_word c.first sized fits.chances) (fun h => nomatch h)) sound sized
  intro s low words o a
  obtain ⟨τ, rfl, all⟩ := each s low words o a
  exact all fun _ => false

/-- **`Likeliest ⊨ { s = ∂T } ↦ { c ≠ ⊥ }`**: there is always an answer, if each edge flips only the observables that the graph has. -/
theorem answered [good : B.Good] (c : Compiles M text.cmd 0 p) (fits : Fits M) (few : ∀ i, i < B.graph.length → B.flips i < 2 ^ B.observables)
    {n : Size} (turning : text.cmd.turning = some n) (enough : n.val B ≤ turns)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Answered B.graph fun _ => True := by
  have small := array_fits c.first sized fits.table fits.used
  intro T _ words
  obtain ⟨o, a, _⟩ := sure_set (P := text) (Q := Good B) (l := [.var 0]) c (by decide +kernel) (by decide +kernel) turning enough (about _ T)
    (right small (syndrome_low (B := B) T) (weight_word c.first sized fits.chances) fun _ => few) sound sized
  exact ⟨o, a⟩

end DecoderProof.IR.Named.Likeliest
