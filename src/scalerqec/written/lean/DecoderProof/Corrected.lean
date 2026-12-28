import DecoderProof.Certain
import DecoderProof.Settled
import DecoderProof.Meant
/-!
# `{ s = ∂T } ↦ { c = L(T) }`, derived on the program

The set `T` of the errors that have happened is no part of the state: no program can read it.  A formula can, as `T[i]`, and so an invariant can
say what a variable has to do with the errors.  A derivation starts from what is known about the syndrome, that detector `v` fires if an odd
number of the errors at it have happened, and ends with the answer: it is what the errors flip.

`corrected` makes `∀ T, φ: { s = ∂T } ↦ { c = L(T) }` for the program that runs out of such a derivation, once for all graphs, and `derived` proves what is left of one.
-/
namespace DecoderProof.IR.Named

/-- No program has an array with this number.  At the start of a derivation it has the errors that have happened. -/
abbrev happened : Nat := 4294967296

/-- `T[i]`: 1 if the edge `i` is one of the errors that have happened. -/
def Term.did (i : Term) : Term := .xorTo happened i (.add i (.num 1)) (.old (.bit happened (.var happened)))

/-- What `old` speaks of in a derivation of `c = L(T)`: the start of the program, and the errors. -/
def given (s : Nat) (x : Choice) (turns : Nat) : State :=
  { start s turns with bit := fun a i => if a = happened then x i else (start s turns).bit a i }

variable {B : Board}

theorem between_one (a : Nat) : between a (a + 1) = [a] := by
  unfold between; rw [Nat.add_sub_cancel_left]; rfl

theorem did_val {i : Term} {σ₀ σ : State} : (Term.did i).val B σ₀ σ = (σ₀.bit happened (i.val B σ₀ σ)).toNat := by
  show xorAll (between (i.val B σ₀ σ) (i.val B σ₀ σ + 1)) _ = _
  rw [between_one, xorAll_cons, xorAll_nil, Nat.xor_zero]
  simp [Term.val, State.set, write]

theorem given_did {s turns i : Nat} {x : Choice} : (given s x turns).bit happened i = x i := by simp [given]
theorem given_bit {s turns i : Nat} {x : Choice} : (given s x turns).bit 0 i = s.testBit i := by simp [given, start]

/-! ## Sums -/

theorem sum_const {l : List Nat} {c : Nat} : sumAll l (fun _ => c) = l.length * c := by
  induction l with
  | nil => simp
  | cons d l ih => rw [sumAll_cons, ih, List.length_cons, Nat.add_mul, Nat.one_mul, Nat.add_comm]

theorem sum_add {l : List Nat} {f g : Nat → Nat} : sumAll l (fun i => f i + g i) = sumAll l f + sumAll l g := by
  induction l with
  | nil => rfl
  | cons d l ih => rw [sumAll_cons, ih, sumAll_cons, sumAll_cons]; omega

theorem sum_last {l : List Nat} {n : Nat} {f : Nat → Nat} : sumAll (l ++ [n]) f = sumAll l f + f n := by
  induction l with
  | nil => simp
  | cons d l ih => rw [List.cons_append, sumAll_cons, ih, sumAll_cons, Nat.add_assoc]

theorem xor_last {l : List Nat} {n : Nat} {f : Nat → Nat} : xorAll (l ++ [n]) f = xorAll l f ^^^ f n := by
  induction l with
  | nil => simp
  | cons d l ih => rw [List.cons_append, xorAll_cons, ih, xorAll_cons, Nat.xor_assoc]

theorem between_last {a b : Nat} (h : a ≤ b) : between a (b + 1) = between a b ++ [b] := by
  unfold between; rw [Nat.succ_sub h, List.range_succ, List.map_append]; simp; omega

theorem between_first {a b : Nat} (h : a < b) : between a b = a :: between (a + 1) b := by
  unfold between
  rw [show b - a = (b - (a + 1)) + 1 by omega, List.range_succ_eq_map, List.map_cons, List.map_map]
  simp; intro i _; omega

theorem xorAll_in {a b : Nat} {f g : Nat → Nat} (h : ∀ d, a ≤ d → d < b → f d = g d) : xorAll (between a b) f = xorAll (between a b) g :=
  xorAll_congr fun d i => h d (mem_between.1 i).1 (mem_between.1 i).2

/-- How many numbers are in the lists of the edges, or of the detectors, from `a` on, up to `b`. -/
def lengths (B : Board) (near : Bool) (a b : Nat) : Nat := sumAll (between a b) fun i => (B.list near i).length

theorem lengths_ends {a b : Nat} : (sumAll (between a b) fun i => (B.ends i).length) = lengths B false a b := rfl
theorem lengths_near {a b : Nat} : (sumAll (between a b) fun i => (B.near i).length) = lengths B true a b := rfl
theorem ends_first {a b : Nat} (h : a < b) : lengths B false a b = (B.ends a).length + lengths B false (a + 1) b := by
  unfold lengths; rw [between_first h, sumAll_cons]; rfl
theorem near_first {a b : Nat} (h : a < b) : lengths B true a b = (B.near a).length + lengths B true (a + 1) b := by
  unfold lengths; rw [between_first h, sumAll_cons]; rfl
theorem lengths_none {near : Bool} {a b : Nat} (h : b ≤ a) : lengths B near a b = 0 := by simp [lengths, between, Nat.sub_eq_zero_of_le h]

/-! ## How many errors there are -/

/-- How many of the edges in the list have an error. -/
def ones (l : List Nat) (T : Choice) : Nat := sumAll l fun i => (T i).toNat

@[simp] theorem length_between {a b : Nat} : (between a b).length = b - a := by simp [between]

theorem ones_none {T : Choice} {a : Nat} : ones (between a a) T = 0 := by simp [between, ones]

theorem ones_step {T : Choice} {a b : Nat} (h : a ≤ b) : ones (between a (b + 1)) T = ones (between a b) T + (T b).toNat := by
  unfold ones; rw [between_last h, sum_last]

theorem ones_le {T : Choice} (l : List Nat) : ones l T ≤ l.length := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons d l ih => unfold ones at ih ⊢; cases h : T d <;> simp [h] <;> omega

theorem ones_first {T : Choice} {a b : Nat} (h : a < b) : ones (between a b) T = (T a).toNat + ones (between (a + 1) b) T := by
  unfold ones; rw [between_first h, sumAll_cons]

/-- How many differ from one bit. -/
theorem sum_differ {b : Bool} {T : Choice} {l : List Nat} :
    sumAll l (fun i => b.toNat ^^^ (T i).toNat) = if b = true then l.length - ones l T else ones l T := by
  induction l with
  | nil => cases b <;> rfl
  | cons d l ih =>
    have := ones_le (T := T) l
    rw [sumAll_cons, ih]
    cases b <;> cases h : T d <;> simp [h, ones] at this ⊢ <;> omega

/-- `|T|` -/
theorem count_ones {G : Graph} {x : Choice} : G.count x = ones (between 0 G.length) x := by
  rw [between_zero]; unfold Graph.count
  generalize List.range G.length = l
  induction l with
  | nil => rfl
  | cons d l ih => unfold ones at ih ⊢; cases h : x d <;> simp [h, ih]; omega

/-- What `T` flips is a sum over the edges. -/
theorem flips_sum {B : Board} {x : Choice} :
    B.graph.observables x = xorAll (between 0 B.graph.length) fun e => (x e).toNat * B.flips e := by
  rw [between_zero, observables_sum]; rfl

/-! ## Numbers from bits -/

/-- The number with these bits: `2^a + 2^b + …` -/
def code (l : List Nat) : Nat := sumAll l fun i => 1 <<< i
/-- The number with the bits `s 0`, …, `s (n - 1)`. -/
def number (s : Nat → Bool) (n : Nat) : Nat := sumAll (between 0 n) fun i => (s i).toNat <<< i

theorem code_def {l : List Nat} : (sumAll l fun i => 2 ^ i) = code l := by simp [code, Nat.one_shiftLeft]
theorem number_def {s : Nat → Bool} {n : Nat} : (sumAll (between 0 n) fun i => (s i).toNat <<< i) = number s n := rfl
theorem code_nil : code [] = 0 := rfl
theorem code_cons {d : Nat} {l : List Nat} : code (d :: l) = 2 ^ d + code l := by
  unfold code; rw [sumAll_cons, Nat.one_shiftLeft]
theorem number_zero {s : Nat → Bool} : number s 0 = 0 := rfl

theorem number_step {s : Nat → Bool} {n : Nat} : number s (n + 1) = number s n + (s n).toNat * 2 ^ n := by
  unfold number; rw [between_last (Nat.zero_le n), sum_last, Nat.shiftLeft_eq]

theorem number_lt (s : Nat → Bool) (n : Nat) : number s n < 2 ^ n := by
  induction n with
  | zero => exact Nat.one_pos
  | succ n ih => rw [number_step, Nat.pow_succ]; cases s n <;> simp <;> omega

/-- Different bits, different numbers. -/
theorem number_inj {s t : Nat → Bool} : ∀ {n : Nat}, number s n = number t n ↔ ∀ i < n, s i = t i := by
  intro n
  induction n with
  | zero => simp [number_zero]
  | succ n ih =>
    have hs := number_lt s n
    have ht := number_lt t n
    rw [number_step, number_step]
    constructor
    · intro e
      have top : s n = t n := by cases a : s n <;> cases b : t n <;> simp [a, b] at e ⊢ <;> omega
      rw [top] at e
      intro i hi
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with l | rfl
      · exact ih.1 (Nat.add_right_cancel e) i l
      · exact top
    · intro h; rw [ih.2 fun i hi => h i (by omega), h n (by omega)]

theorem number_none {s : Nat → Bool} {n : Nat} (h : ∀ i < n, s i = false) : number s n = 0 := by
  rw [(number_inj (t := fun _ => false)).2 h]
  induction n with
  | zero => rfl
  | succ n ih => rw [number_step, ih fun i hi => h i (by omega)]; simp

theorem number_put {s : Nat → Bool} {d : Nat} (new : s d = false) : ∀ {n : Nat}, d < n →
    number (fun i => decide (i = d) || s i) n = 2 ^ d + number s n := by
  intro n
  induction n with
  | zero => intro h; omega
  | succ n ih =>
    intro h
    rw [number_step, number_step]
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ h) with l | rfl
    · rw [ih l, show decide (n = d) = false from decide_eq_false (by omega), Bool.false_or, Nat.add_assoc]
    · rw [(number_inj (t := s)).2 fun i hi => by rw [show decide (i = d) = false from decide_eq_false (by omega), Bool.false_or], new]
      simp [Nat.add_comm]

theorem code_number : ∀ {l : List Nat} {n : Nat}, l.Nodup → (∀ i ∈ l, i < n) → code l = number (fun i => decide (i ∈ l)) n := by
  intro l n
  induction l with
  | nil => intro _ _; rw [number_none fun i _ => by simp]; rfl
  | cons d l ih =>
    intro once low
    have ⟨new, once⟩ := List.nodup_cons.1 once
    rw [code_cons, ih once fun i m => low i (.tail _ m), ← number_put (decide_eq_false new) (low d (.head _))]
    exact number_inj.2 fun i _ => by simp

theorem code_lt {B : Board} [good : B.Good] {e : Nat} : code (B.ends e) < 2 ^ B.detectors := by
  rw [code_number (good.nodup_ends e) fun _ m => good.ends_lt m]; exact number_lt _ _

theorem size_eq : size = 4294967296 := rfl
theorem word_of {n : Nat} (h : n ≤ 32) : 2 ^ n ≤ 4294967296 := Nat.pow_le_pow_right (by decide) h

theorem eval_shift {b : Bool} {d : Nat} (h : d < 32) : Op.eval .sll b.toNat d = b.toNat * 2 ^ d := by
  show b.toNat <<< (d % 32) % size = _
  rw [Nat.mod_eq_of_lt h, Nat.shiftLeft_eq]
  apply Nat.mod_eq_of_lt
  have := word_of (n := d + 1) (by omega)
  have := Nat.two_pow_pos d
  rw [size_eq]; rw [Nat.pow_succ] at *
  cases b <;> simp <;> omega

/-- The next bit of a number, in a register. -/
theorem number_next {s : Nat → Bool} {d m : Nat} (is : m = number s d) (h : d < 32) :
    (m + Op.eval .sll (s d).toNat d) % 4294967296 = number s (d + 1) := by
  rw [is, eval_shift h, ← number_step]
  exact Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le (number_lt s _) (word_of h))

/-- The next number of a list as a bit, in a register. -/
theorem code_next {own d m : Nat} {l : List Nat} (h : own + (2 ^ d + code l) = m) (small : m < 4294967296) :
    (own + Op.eval .sll 1 d) % 4294967296 + code l = m := by
  have : d < 32 := (Nat.pow_lt_pow_iff_right (a := 2) (by decide)).1 (show 2 ^ d < 2 ^ 32 by omega)
  have e := eval_shift (b := true) this
  rw [Bool.toNat_true, Nat.one_mul] at e
  rw [e, Nat.mod_eq_of_lt (by omega)]; omega

/-! ## One error -/

theorem ones_zero {T : Choice} {n : Nat} (h : ones (between 0 n) T = 0) : ∀ i < n, T i = false := by
  induction n with
  | zero => intro i hi; omega
  | succ n ih =>
    rw [ones_step (Nat.zero_le n)] at h
    intro i hi
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with l | rfl
    · exact ih (by omega) i l
    · cases e : T i with
      | false => rfl
      | true => rw [e] at h; simp at h

/-- If there is at most one error, it is this one. -/
theorem only {T : Choice} {n : Nat} (few : ones (between 0 n) T ≤ 1) {e i : Nat} (he : e < n) (hi : i < n) (te : T e = true) (ti : T i = true) :
    i = e := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [ones_step (Nat.zero_le n)] at few
    have last {j k : Nat} (hj : j < n + 1) (hk : k < n + 1) (tj : T j = true) (tk : T k = true) (ne : j ≠ k) (lt : k = n) : False := by
      subst lt
      rw [tk] at few
      have := ones_zero (n := k) (by simp at few; omega) j (by omega)
      rw [this] at tj; cases tj
    by_cases a : e = n
    · exact Decidable.byContradiction fun ne => last hi he ti te ne a
    · by_cases b : i = n
      · exact Decidable.byContradiction fun ne => last he hi te ti (Ne.symm ne) b
      · exact ih (by revert few; cases T n <;> simp <;> omega) (by omega) (by omega)

/-- Before the only error, nothing is flipped. -/
theorem before_only {T : Choice} {n e : Nat} {f : Nat → Nat} (few : ones (between 0 n) T ≤ 1) (he : e < n) (te : T e = true) :
    xorAll (between 0 e) (fun i => (T i).toNat * f i) = 0 := xorAll_zero fun i m => by
  have m := (mem_between.1 m).2
  cases h : T i with
  | false => simp
  | true => have := only few he (by omega) te h; omega

/-- What one error does to a sum over the edges. -/
theorem one_next {T : Choice} {n : Nat} {f : Nat → Nat} (few : ones (between 0 n) T ≤ 1) {e : Nat} (he : e < n) :
    xorAll (between 0 (e + 1)) (fun i => (T i).toNat * f i) = if T e = true then f e else xorAll (between 0 e) fun i => (T i).toNat * f i := by
  rw [between_last (Nat.zero_le e), xor_last]
  cases te : T e with
  | true => rw [before_only few he te]; simp
  | false => simp

open Meant in
/-- **A table of syndromes works**: if at most one error has happened, each error has a syndrome, and no two have the same, then an edge has
this syndrome exactly if it is the error. -/
theorem found {B : Board} [good : B.Good] {T : Choice} {s : Nat → Bool} (few : ones (between 0 B.graph.length) T ≤ 1)
    (apart : ∀ e < B.graph.length, ¬ B.ends e ≐ [] ∧ ∀ f < e, ¬ B.ends e ≐ B.ends f)
    (fired : ∀ v < B.detectors, (s v).toNat = xorAll (B.near v) fun e => (T e).toNat) {e : Nat} (he : e < B.graph.length) :
    code (B.ends e) = number s B.detectors ↔ T e = true := by
  rw [code_number (good.nodup_ends e) fun _ m => good.ends_lt m, number_inj]
  by_cases h : ∃ i < B.graph.length, T i = true
  · obtain ⟨i, hi, ti⟩ := h
    have fires : ∀ v < B.detectors, s v = decide (v ∈ B.ends i) := fun v hv => by
      have one : xorAll (B.near v) (fun e => (T e).toNat) = xorAll (B.near v) fun e => if e = i then 1 else 0 :=
        xorAll_congr fun j m => by
          by_cases e : j = i
          · subst e; simp [ti]
          · cases tj : T j with
            | false => simp [e]
            | true => exact absurd (only few hi (Board.mem_near.1 m).1 ti tj) e
      have := fired v hv
      rw [one, xorAll_one (Board.nodup_near v)] at this
      simp only [Board.mem_near] at this
      by_cases m : v ∈ B.ends i <;> simp [m, hi] at this ⊢ <;> assumption
    constructor
    · intro same
      have same : ∀ v, v ∈ B.ends e ↔ v ∈ B.ends i := fun v => by
        by_cases hv : v < B.detectors
        · have := (same v hv).trans (fires v hv); simpa using this
        · exact ⟨fun m => absurd (good.ends_lt m) hv, fun m => absurd (good.ends_lt m) hv⟩
      rcases Nat.lt_trichotomy e i with l | rfl | l
      · exact absurd (fun v => (same v).symm) ((apart i hi).2 e l)
      · exact ti
      · exact absurd same ((apart e he).2 i l)
    · intro te v hv; rw [fires v hv, only few he hi te ti]
  · have none : ∀ i < B.graph.length, T i = false := fun i hi => by
      cases t : T i with
      | false => rfl
      | true => exact absurd ⟨i, hi, t⟩ h
    have quiet : ∀ v < B.detectors, s v = false := fun v hv => by
      have := fired v hv
      rw [xorAll_zero fun j m => by rw [none j (Board.mem_near.1 m).1]; rfl] at this
      cases sv : s v with
      | false => rfl
      | true => rw [sv] at this; cases this
    constructor
    · intro same
      refine absurd (fun v => ?_) (apart e he).1
      by_cases hv : v < B.detectors
      · have := (same v hv).trans (quiet v hv); simpa using this
      · exact ⟨fun m => absurd (good.ends_lt m) hv, fun m => nomatch m⟩
    · intro te; rw [none e he] at te; cases te

/-! ## From a derivation to the promise -/

/-- **A derivation for the text of a decoder, once for all graphs, proves `∀ T, φ: { s = ∂T } ↦ { c = L(T) }` for the program that runs.**  The derivation
is about any number of turns between `needed B` and `2^32`; the program may take more. -/
theorem corrected {M : Plan} {P : Proof} {p : Stmt} (c : Compiles M P.cmd 0 p) (framed : P.framed (some [.var 0]) = true)
    (whole : P.whole = true) {A : Board → Choice → Prop} {needed : Board → Nat}
    (h : ∀ (B : Board) [B.Good] (x : Choice) (turns : Nat), A B x → needed B ≤ turns → turns < size →
      P.needs B true (given (B.graph.syndrome x) x turns) (fun σ => σ.var 0 = B.graph.observables x) ∧
      P.pre B true (given (B.graph.syndrome x) x turns) (fun σ => σ.var 0 = B.graph.observables x) (start (B.graph.syndrome x) turns))
    {B : Board} [good : B.Good] {turns : Nat} (enough : needed B ≤ turns) (small : needed B < size)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Right B.graph (A B) :=
  Named.corrects c good.inside sound sized fun x few =>
    have ⟨needs, pre⟩ := h B x (needed B) few (Nat.le_refl _) small
    wlp_mono (p := P.cmd) (fun _ ⟨_, _, q⟩ => q) (wlp_more (σ := start (B.graph.syndrome x) turns) (Proof.right (sure := true) (l := some [.var 0])
      (fun _ e _ _ same q => by cases e; exact (same.var 0 (.head _)).trans q) framed (fun _ => whole) needs pre) enough)

/-! ## Conditions -/

open Meant in
instance {l l' : List Nat} : Decidable (l ≐ l') :=
  decidable_of_iff ((l.all fun v => l'.contains v) && l'.all fun v => l.contains v) <| by
    simp only [Alike, Bool.and_eq_true, List.all_eq_true, List.contains_iff_mem]
    exact ⟨fun ⟨a, b⟩ v => ⟨a v, b v⟩, fun h => ⟨fun v => (h v).1, fun v => (h v).2⟩⟩

/-- Two lists that go up and have the same numbers are the same. -/
theorem up_eq : ∀ {l l' : List Nat}, l.Pairwise (· < ·) → l'.Pairwise (· < ·) → (∀ v, v ∈ l ↔ v ∈ l') → l = l'
  | [], [], _, _, _ => rfl
  | [], b :: l', _, _, h => absurd ((h b).2 (.head _)) (by simp)
  | a :: l, [], _, _, h => absurd ((h a).1 (.head _)) (by simp)
  | a :: l, b :: l', u, u', h => by
    have ⟨ua, ul⟩ := List.pairwise_cons.1 u
    have ⟨ub, ul'⟩ := List.pairwise_cons.1 u'
    have e : a = b := by
      rcases List.mem_cons.1 ((h a).1 (.head _)) with e | m
      · exact e
      · rcases List.mem_cons.1 ((h b).2 (.head _)) with e | m'
        · exact e.symm
        · have := ub a m; have := ua b m'; omega
    subst e
    rw [up_eq ul ul' fun v => ⟨fun m => ?_, fun m => ?_⟩]
    · rcases List.mem_cons.1 ((h v).1 (.tail _ m)) with e | m'
      · have := ua v m; omega
      · exact m'
    · rcases List.mem_cons.1 ((h v).2 (.tail _ m)) with e | m'
      · have := ub v m; omega
      · exact m'

theorem near_up (B : Board) (v : Nat) : (B.near v).Pairwise (· < ·) := List.Pairwise.filter _ List.pairwise_lt_range

open Meant in
/-- The two edges at a detector. -/
theorem near_two {B : Board} {v a b : Nat} (h : a < b) : B.near v ≐ [a, b] ↔ B.near v = [a, b] :=
  ⟨up_eq (near_up B v) (by simpa using h), fun e _ => by rw [e]⟩

/-- `written.corrected k B T` says what the text says. -/
macro "conditions " d:ident A:ident F:ident : tactic => `(tactic| (
  simp only [Meant.Decoder.corrected, $d:ident, List.getElem?_cons_succ, List.getElem?_cons_zero, Meant.Value.holds, Meant.Value.number?, Meant.Value.list?,
    Meant.Value.field.injEq, String.reduceEq, and_false, false_implies, implies_true, List.lookup, String.reduceBEq, Option.map_some]
  simp [$A:ident, $F:ident, Meant.property, Size.val, and_assoc]))

/-! ## The tactic -/

theorem mul_bit {c : Prop} [Decidable c] {a : Nat} : a * (if c then 1 else 0) = if c then a else 0 := by split <;> simp
theorem xor_bits {a b : Bool} : a.toNat ^^^ b.toNat = (a ^^ b).toNat := by cases a <;> cases b <;> rfl
theorem xor_twice {a b c : Bool} : ((a ^^ b) ^^ (b ^^ c)) = (a ^^ c) := by cases a <;> cases b <;> cases c <;> rfl
theorem bit_num {b : Bool} : b.toNat = if b = true then 1 else 0 := by cases b <;> rfl

theorem small_xor {a b : Nat} : a ^^^ b < 1 ↔ a = b := by
  rw [Nat.lt_one_iff]
  exact ⟨fun h => by have := congrArg (a ^^^ ·) h; simpa [← Nat.xor_assoc] using this.symm, fun h => by rw [h, Nat.xor_self]⟩
theorem large_xor {a b : Nat} : 1 ≤ a ^^^ b ↔ a ≠ b := by rw [Ne, ← small_xor]; omega

/-- A statement that `simp` leaves as it is. -/
structure Kept (p : Prop) : Prop where
  out : p
simproc_decl keptOut (Kept _) := fun e => return .done { expr := e }

namespace Under
attribute [scoped congr] xorAll_in
end Under

/-- **What is left of a derivation of `c = L(T)`**: `turns` makes one goal for each formula, sums get their next term, words do not overflow, and
`grind` does the rest.  `few` says something of the errors, `fits` of the graph, and `left` that enough turns are left. -/
macro "derived " P:ident B:ident T:ident few:ident fits:ident left:ident : tactic => `(tactic| (
  have syndrome := Board.Good.syndrome (B := $B) inferInstance $T
  rw [flips_sum]
  generalize Graph.syndrome (Board.graph $B) $T = s at *
  try simp only [count_ones] at $few:ident
  have kept := Kept.mk $fits
  clear $fits
  try simp (disch := omega) only [near_two] at kept
  try simp only [Term.val, Size.val, Board.among, Board.list, State.set, start, write, sum_add, sum_const, length_between, Nat.mul_one, Bool.false_eq_true,
    if_true, if_false, lengths_ends, lengths_near] at $left:ident
  turns $P
  all_goals open DecoderProof.IR.Named.Under in try simp +contextual only [did_val, given_did, given_bit, Term.val, Size.val, Board.among, Board.list,
    State.set, start, write, takeOut, mem_between, xorAll_cons, xorAll_nil, sumAll_cons, sumAll_nil, xorAll_nothing, mul_bit, sum_differ, number_def,
    Nat.one_shiftLeft, code_def, lengths_ends, lengths_near, sum_add, sum_const, length_between, size_eq, kept.out, Nat.mul_one, Nat.add_sub_cancel,
    Nat.xor_self, Nat.xor_zero, small_xor, large_xor, ↓keptOut, if_true, if_false, reduceIte, Nat.reduceEqDiff] at *
  all_goals have now := kept.out
  all_goals try omega
  all_goals try simp (disch := omega) only [Nat.mod_eq_of_lt]
  all_goals try first
    | exact number_next ‹_› (by omega)
    | exact code_next ‹_› (Nat.lt_of_lt_of_le code_lt (word_of (by omega)))
  all_goals clear now
  all_goals open DecoderProof.IR.Named.Under in try simp (disch := omega) only [Nat.mod_eq_of_lt, xor_bits, xor_twice, *] at *
  all_goals first
    | omega
    | (have now := kept.out
       clear kept
       have next := fun e he => one_next (f := Board.flips $B) $few (e := e) he
       have table := fun e he => found (T := $T) $few (by first | exact now | exact now.1 | exact now.2 | grind) ‹_› (e := e) he
       grind)
    | grind [ones_step, ones_none, ones_first, ones_le, length_between, bit_num]
    | (have now := kept.out
       clear kept
       grind [xorAll_cons, xorAll_nil, bit_num])
    | grind [ends_first, near_first, lengths_none]))

end DecoderProof.IR.Named
