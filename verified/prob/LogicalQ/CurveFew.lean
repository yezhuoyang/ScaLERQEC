import LogicalQ.LightestForAll
import LogicalQ.ProgramCurve
/-!
# A curve from the cases with two errors

The probability is a sum over all cases of errors, and `p` is a name in it.  The cases with two errors have `p²`, and all others together at most `(M·p)³/6`.  For each pair of errors the kernel looks for
the lightest sets of edges, once for all `p ≤ p₀` (`only`):

* every set close to a lightest one gives the same value of the observable as the errors: then the pair does not count for the upper end;
* every such set gives the other value: then it counts for the lower end.

So one check says `(1 − M·u)·a·u² ≤ ℙ[event] ≤ b·u² + M³/6·u³` for all `u ≤ u₀`.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Few
open DecoderProof LerProof LerProof.Syndromes
open LogicalQ.Noise (Shares)
open LogicalQ.Noise.Curves (rate)

/-! ## Joining errors that flip the same -/

/-- One more error in a list without repetitions -/
def put (e k : ℕ) : List (ℕ × ℕ) → List (ℕ × ℕ)
  | [] => [(e, k)]
  | y :: l => if y.1 = e then (e, y.2 + k) :: l else y :: put e k l

/-- What the errors of one source flip of what counts.  Those that flip nothing of it are left out. -/
def squeeze (π : ℕ → ℕ) : List (ℕ × ℕ) → List (ℕ × ℕ)
  | [] => []
  | x :: r => if π x.1 = 0 then squeeze π r else put (π x.1) x.2 (squeeze π r)

/-- `Σ k·F(e)` -/
noncomputable def sumOver (l : List (ℕ × ℕ)) (F : ℕ → ℝ) : ℝ := (l.map fun x => (x.2 : ℝ) * F x.1).sum

theorem sumOver_cons (x : ℕ × ℕ) (l : List (ℕ × ℕ)) (F : ℕ → ℝ) : sumOver (x :: l) F = x.2 * F x.1 + sumOver l F := by simp [sumOver]
theorem sumOver_append (l l' : List (ℕ × ℕ)) (F : ℕ → ℝ) : sumOver (l ++ l') F = sumOver l F + sumOver l' F := by simp [sumOver]
theorem sumOver_nonneg {l : List (ℕ × ℕ)} {F : ℕ → ℝ} (h : ∀ v, 0 ≤ F v) : 0 ≤ sumOver l F :=
  List.sum_nonneg fun y hy => by obtain ⟨x, -, rfl⟩ := List.mem_map.1 hy; exact mul_nonneg (Nat.cast_nonneg _) (h _)
theorem sumOver_one (l : List (ℕ × ℕ)) : sumOver l (fun _ => 1) = rate l := by
  simp [sumOver, rate, List.map_map, Function.comp_def]
theorem sumOver_add (l : List (ℕ × ℕ)) (F G : ℕ → ℝ) : sumOver l (fun v => F v + G v) = sumOver l F + sumOver l G := by
  simp only [sumOver, mul_add, List.sum_map_add]
theorem sumOver_mul (l : List (ℕ × ℕ)) (c : ℝ) (F : ℕ → ℝ) : sumOver l (fun v => c * F v) = c * sumOver l F := by
  simp only [sumOver, ← List.sum_map_mul_left]; exact congrArg _ (List.map_congr_left fun _ _ => by ring)

theorem sumOver_put (e k : ℕ) (l : List (ℕ × ℕ)) (F : ℕ → ℝ) : sumOver (put e k l) F = k * F e + sumOver l F := by
  induction l with
  | nil => rfl
  | cons y l ih =>
    unfold put
    split
    · rename_i h; subst h; simp only [sumOver_cons]; push_cast; ring
    · simp only [sumOver_cons, ih]; ring

theorem sumOver_squeeze (π : ℕ → ℕ) (r : List (ℕ × ℕ)) (F : ℕ → ℝ) : sumOver r (fun v => F (π v)) = (rate r - rate (squeeze π r)) * F 0 + sumOver (squeeze π r) F := by
  have h1 : ∀ F : ℕ → ℝ, F 0 = 0 → sumOver r (fun v => F (π v)) = sumOver (squeeze π r) F := fun F zero => by
    induction r with
    | nil => rfl
    | cons x r ih =>
      unfold squeeze
      split
      · rename_i h; rw [sumOver_cons, ih, h, zero, mul_zero, zero_add]
      · rw [sumOver_cons, sumOver_put, ih]
  have h2 := h1 (fun v => F v - F 0) (sub_self _)
  have e (l : List (ℕ × ℕ)) (H : ℕ → ℝ) : sumOver l (fun v => H v - F 0) = sumOver l H - rate l * F 0 := by
    have := sumOver_add l (fun v => H v - F 0) fun _ => F 0 * 1
    rw [sumOver_mul, sumOver_one] at this
    simp only [mul_one, sub_add_cancel] at this
    linarith
  rw [e, e] at h2
  linarith

theorem mean_cons (u : ℝ) (r : List (ℕ × ℕ)) (W : Shares) (g : ℕ → ℝ) (v : ℕ) :
    Shares.mean u (r :: W) g v = (1 - rate r * u) * Shares.mean u W g v + u * sumOver r fun e => Shares.mean u W g (v ^^^ e) := by
  rw [Shares.mean, sumOver, ← List.sum_map_mul_left]
  exact congrArg _ (congrArg _ (List.map_congr_left fun _ _ => by ring))

/-- All sources, and those that flip nothing of what counts are left out. -/
def squeezed (π : ℕ → ℕ) (W : Shares) : Shares := (W.map (squeeze π)).filter fun r => !r.isEmpty

/-- **Only what counts**: the mean of a function of `π v`. -/
theorem mean_squeezed {π : ℕ → ℕ} (linear : ∀ v w, π (v ^^^ w) = π v ^^^ π w) (u : ℝ) (g : ℕ → ℝ) : ∀ (W : Shares) (v : ℕ),
    Shares.mean u W (fun v => g (π v)) v = Shares.mean u (squeezed π W) g (π v)
  | [], v => rfl
  | r :: W, v => by
    have ih := mean_squeezed linear u g W
    have here : Shares.mean u (r :: W) (fun v => g (π v)) v = (1 - rate (squeeze π r) * u) * Shares.mean u (squeezed π W) g (π v) + u * sumOver (squeeze π r) fun e => Shares.mean u (squeezed π W) g (π v ^^^ e) := by
      rw [mean_cons]
      simp only [ih, linear]
      rw [sumOver_squeeze π r fun e => Shares.mean u (squeezed π W) g (π v ^^^ e), Nat.xor_zero]
      ring
    rw [here]
    by_cases h : squeeze π r = []
    · have : squeezed π (r :: W) = squeezed π W := by simp [squeezed, h]
      rw [this, h]; simp [rate, sumOver]
    · have : squeezed π (r :: W) = squeeze π r :: squeezed π W := by simp [squeezed, h]
      rw [this, mean_cons]

/-! ## Two errors -/

/-- `Σ k·k'·g(e ⊕ e')` for all pairs of entries -/
noncomputable def pairSum (g : ℕ → ℝ) : List (ℕ × ℕ) → ℝ
  | [] => 0
  | x :: l => x.2 * sumOver l (fun e => g (x.1 ^^^ e)) + pairSum g l

/-- The pairs of the same source: two of its errors do not happen together. -/
noncomputable def inRows (W : Shares) (g : ℕ → ℝ) : ℝ := (W.map (pairSum g)).sum

/-- The same for all ordered pairs, with those of an entry and itself -/
noncomputable def twice (l l' : List (ℕ × ℕ)) (g : ℕ → ℝ) : ℝ := sumOver l fun e => sumOver l' fun e' => g (e ^^^ e')

theorem sumOver_comm (l l' : List (ℕ × ℕ)) (F : ℕ → ℕ → ℝ) : (sumOver l fun e => sumOver l' fun e' => F e e') = sumOver l' fun e' => sumOver l fun e => F e e' := by
  induction l with
  | nil => simp [sumOver]
  | cons x l ih => simp only [sumOver_cons, sumOver_add, sumOver_mul, ih]

theorem twice_symm (l l' : List (ℕ × ℕ)) (g : ℕ → ℝ) : twice l l' g = twice l' l g := by
  rw [twice, sumOver_comm]; simp only [twice, Nat.xor_comm]

theorem twice_append (l l' : List (ℕ × ℕ)) (g : ℕ → ℝ) : twice (l ++ l') (l ++ l') g = twice l l g + twice l' l' g + 2 * twice l l' g := by
  have h := twice_symm l' l g
  simp only [twice, sumOver_append, sumOver_add] at h ⊢
  linarith

theorem twice_pairs {g : ℕ → ℝ} (g0 : g 0 = 0) : ∀ l : List (ℕ × ℕ), twice l l g = 2 * pairSum g l
  | [] => by simp [twice, pairSum, sumOver]
  | x :: l => by
    have h := twice_append [x] l g
    have ih := twice_pairs g0 l
    have e : twice [x] [x] g = 0 := by simp [twice, sumOver, g0]
    have e' : twice [x] l g = x.2 * sumOver l fun e => g (x.1 ^^^ e) := by simp [twice, sumOver]
    rw [show x :: l = [x] ++ l from rfl, h, ih, e, e', List.singleton_append, pairSum]; ring

theorem count_one_eq (W : Shares) (g : ℕ → ℝ) (v : ℕ) : W.count 1 g v = sumOver W.flatten fun e => g (v ^^^ e) := by
  induction W with
  | nil => simp [Shares.count, sumOver]
  | cons r W ih => rw [Shares.count, ih, List.flatten_cons, sumOver_append, add_comm]; simp only [Shares.count]; rfl

theorem count_two_eq {g : ℕ → ℝ} (g0 : g 0 = 0) (W : Shares) : W.count 2 g 0 + inRows W g = pairSum g W.flatten := by
  have h : 2 * W.count 2 g 0 + 2 * inRows W g = twice W.flatten W.flatten g := by
    induction W with
    | nil => simp [Shares.count, inRows, twice, sumOver]
    | cons r W ih =>
      rw [List.flatten_cons, twice_append, ← ih, twice_pairs g0 r, Shares.count, inRows, List.map_cons, List.sum_cons, ← inRows]
      simp only [count_one_eq, Nat.zero_xor]
      rw [show (r.map fun x => (x.2 : ℝ) * sumOver W.flatten fun e => g (x.1 ^^^ e)).sum = twice r W.flatten g from rfl]
      ring
  rw [twice_pairs g0] at h; linarith

/-- **At most `M³/6`**, and in the same way for every number of errors. -/
theorem count_le (W : Shares) (j : ℕ) : (j.factorial : ℝ) * Shares.count j W (fun _ => (1 : ℝ)) 0 ≤ (((W.map rate).sum : ℕ) : ℝ) ^ j := by
  induction W generalizing j with
  | nil => cases j <;> simp [Shares.count]
  | cons r W ih =>
    cases j with
    | zero => simp [Shares.count]
    | succ j =>
      obtain ⟨M, hM⟩ : ∃ M : ℝ, (((W.map rate).sum : ℕ) : ℝ) = M := ⟨_, rfl⟩
      rw [hM] at ih
      have M0 : 0 ≤ M := hM ▸ Nat.cast_nonneg _
      have m0 : (0 : ℝ) ≤ rate r := Nat.cast_nonneg _
      have h1 := ih (j + 1)
      have h2 := ih j
      have e : (r.map fun x => (x.2 : ℝ) * Shares.count j W (fun _ => (1 : ℝ)) (0 ^^^ x.1)).sum = rate r * Shares.count j W (fun _ => (1 : ℝ)) 0 := by
        rw [← sumOver_one, sumOver, ← List.sum_map_mul_right]
        exact congrArg _ (List.map_congr_left fun x _ => by rw [Shares.count_one j W (0 ^^^ x.1), mul_one])
      rw [Shares.count, e, List.map_cons, List.sum_cons, Nat.cast_add, hM]
      have h3 : M ^ (j + 1) + (j + 1) * rate r * M ^ j ≤ (rate r + M) ^ (j + 1) := by
        have : ∀ j : ℕ, M ^ (j + 1) + (j + 1) * rate r * M ^ j ≤ (rate r + M) ^ (j + 1) := fun j => by
          induction j with
          | zero => simp [add_comm]
          | succ j ih =>
            have := mul_le_mul_of_nonneg_right ih (add_nonneg m0 M0)
            refine le_trans ?_ (this.trans (le_of_eq (pow_succ _ _).symm))
            push_cast
            have : 0 ≤ M ^ j * (rate r * rate r) * (j + 1) := by positivity
            have e : (M ^ (j + 1) + (j + 1) * rate r * M ^ j) * (rate r + M) = M ^ (j + 1 + 1) + ((j : ℝ) + 1 + 1) * rate r * M ^ (j + 1) + M ^ j * (rate r * rate r) * (j + 1) := by ring
            linarith
        exact this j
      refine le_trans ?_ h3
      rw [mul_add, Nat.factorial_succ]
      refine add_le_add (by rw [← Nat.factorial_succ]; exact h1) ?_
      push_cast
      have := mul_le_mul_of_nonneg_left h2 (show 0 ≤ ((j : ℝ) + 1) * rate r by positivity)
      linarith

/-! ## The kernel looks at one case -/

/-- For the case `v`, a set of edges that flips `v` has the number `256·W + n`: `n` edges, and together they weigh `W`.  Has every set with the other value of the observable `n` edges or
more, and does it weigh more than `W + κ`? -/
noncomputable def heavier (Tm To : List Kind) (f κ top v a : ℕ) (yes no : Bool) : Bool :=
  force (Nat.mod a 256) fun n => force (Nat.succ (Nat.add (Nat.div a 256) κ)) fun best =>
    if! (Nat.ble best top) then (if! (Nat.ble n f) then (lightest Tm f (Nat.xor v 1) 0 best fun c => if! (Nat.beq c best) then
      (if! (Nat.beq n 0) then yes else (lightest To f (Nat.xor v 1) 0 n fun m => if! (Nat.beq m n) then yes else no)) else no) else no) else no

/-- **One case**: `same`, `other`, or it is open. -/
noncomputable def judges (Tp Tm To : List Kind) (f κ high top v B : ℕ) (same other open_ : Bool) : Bool :=
  if! (Nat.ble B high) then (if! (Nat.blt 0 B) then (lightest Tp f v 0 B fun a => if! (Nat.blt a B) then (heavier Tm To f κ top v a same
    (if! (Nat.beq a 0) then open_ else (lightest Tp f (Nat.xor v 1) 0 a fun b => if! (Nat.blt b a) then (heavier Tm To f κ top (Nat.xor v 1) b other open_) else open_)))
    else open_) else open_) else open_

/-- The three lists of edges, with a table for the search in each of them: their numbers from above, those from below, and 1 for each edge. -/
structure Lists (mp mm : ℕ) (Ep Em Eo : Kind) (Tp Tm To : List Kind) : Prop where
  above : Listed mp Ep Tp
  below : Listed mm Em Tm
  ones : Listed 1 Eo To

/-- A set that flips `v`, and all sets with the other value of the observable are heavier and have as many edges. -/
def Settled (Ep Em Eo : Kind) (κ v : ℕ) : Prop := ∃ c, Sub Ep v c ∧ (∀ w, Sub Em (v ^^^ 1) w → c / 256 + κ < w) ∧ ∀ m, Sub Eo (v ^^^ 1) m → c % 256 ≤ m

section
variable {mp mm f κ high top : ℕ} {Ep Em Eo : Kind} {Tp Tm To : List Kind} (lists : Lists mp mm Ep Em Eo Tp Tm To) (h1 : high ≤ mp * f) (h2 : top ≤ mm * f)
include lists h2

theorem heavier_sound {v a : ℕ} {yes no : Bool} (found : Sub Ep v a) (ok : heavier Tm To f κ top v a yes no = true) : yes = true ∧ Settled Ep Em Eo κ v ∨ no = true := by
  rw [heavier, force_true, force_true, sel_rec] at ok
  split at ok <;> [rename_i t; exact .inr ok]
  rw [sel_rec] at ok; split at ok <;> [rename_i s; exact .inr ok]
  have t : a / 256 + κ + 1 ≤ top := Nat.le_of_ble_eq_true t
  have s : a % 256 ≤ f := Nat.le_of_ble_eq_true s
  obtain ⟨c, ok, -, -, least⟩ := lightest_sound lists.below f (Nat.succ_pos _) (by show a / 256 + κ + 1 ≤ _; omega) ok
  rw [sel_rec] at ok; split at ok <;> [rename_i e; exact .inr ok]
  obtain rfl := Nat.eq_of_beq_eq_true e
  have weigh : ∀ w, Sub Em (v ^^^ 1) w → a / 256 + κ < w := fun w hw => by have := least w hw; rw [Nat.zero_add] at this; exact this
  rw [sel_rec] at ok; split at ok
  · next z => exact .inl ⟨ok, a, found, weigh, fun m _ => by rw [show a % 256 = 0 from Nat.eq_of_beq_eq_true z]; exact Nat.zero_le _⟩
  · next pos =>
    have pos : a % 256 ≠ 0 := fun e => pos (by rw [show Nat.mod a 256 = a % 256 from rfl, e]; rfl)
    obtain ⟨m, ok, -, -, least'⟩ := lightest_sound lists.ones f (acc := 0) (Nat.pos_of_ne_zero pos) (by show a % 256 ≤ _; omega) ok
    rw [sel_rec] at ok; split at ok <;> [rename_i e; exact .inr ok]
    obtain rfl := Nat.eq_of_beq_eq_true e
    exact .inl ⟨ok, a, found, weigh, fun m hm => by have := least' m hm; rw [Nat.zero_add] at this; exact this⟩

include h1 in
theorem judges_sound {v B : ℕ} {same other open_ : Bool} (ok : judges Tp Tm To f κ high top v B same other open_ = true) :
    same = true ∧ Settled Ep Em Eo κ v ∨ (other = true ∧ v ≠ 0 ∧ Settled Ep Em Eo κ (v ^^^ 1)) ∨ open_ = true := by
  rw [judges, sel_rec] at ok
  split at ok <;> [rename_i b; exact .inr (.inr ok)]
  rw [sel_rec] at ok
  split at ok <;> [rename_i pos; exact .inr (.inr ok)]
  have b : B ≤ high := Nat.le_of_ble_eq_true b
  have pos : 0 < B := Nat.blt_eq ▸ pos
  have exactly {v w b : ℕ} (r : Reach Ep v w) (e : 0 + w = b) (least : ∀ w, Sub Ep v w → b ≤ 0 + w) : Sub Ep v b := by
    obtain ⟨u, le, s⟩ := r
    have := least u s
    rwa [show b = u by omega]
  obtain ⟨a, ok, -, found, least⟩ := lightest_sound lists.above f pos (by omega) ok
  rw [sel_rec] at ok; split at ok <;> [rename_i lt; exact .inr (.inr ok)]
  have lt : a < B := Nat.blt_eq ▸ lt
  obtain ⟨w, r, e⟩ := found.resolve_left lt.ne
  rcases heavier_sound lists h2 (exactly r e least) ok with ⟨ok, is⟩ | ok
  · exact .inl ⟨ok, is⟩
  rw [sel_rec] at ok; split at ok <;> [exact .inr (.inr ok); rename_i a0]
  have a0 : a ≠ 0 := fun e => a0 (by rw [e]; rfl)
  obtain ⟨b', ok, -, found, least'⟩ := lightest_sound lists.above f (Nat.pos_of_ne_zero a0) (by omega) ok
  rw [sel_rec] at ok; split at ok <;> [rename_i lt'; exact .inr (.inr ok)]
  have lt' : b' < a := Nat.blt_eq ▸ lt'
  obtain ⟨w', r', e'⟩ := found.resolve_left lt'.ne
  rcases heavier_sound lists h2 (exactly r' e' least') ok with ⟨ok, is⟩ | ok
  · refine .inr (.inl ⟨ok, fun z => a0 ?_, is⟩)
    have := least 0 (z ▸ Sub.empty Ep); omega
  · exact .inr (.inr ok)
end

/-! ## The kernel looks at all pairs -/

/-- An error `a` together with each one of `l`.  `x` adds up the pairs that are not settled as `same`, and `y` those that are `other`. -/
noncomputable def withEach (J : ℕ → ℕ → Bool → Bool → Bool → Bool) (a : Entry) (l : List Entry) (k : ℕ → ℕ → Bool) : ℕ → ℕ → Bool :=
  List.rec (motive := fun _ => ℕ → ℕ → Bool) k (fun b _ next x y => force (Nat.xor a.2.1 b.2.1) fun v => force (Nat.mul a.1 b.1) fun p => force (Nat.succ (Nat.add a.2.2 b.2.2)) fun B =>
    J v B (next x y) (force (Nat.add x p) fun x => force (Nat.add y p) fun y => next x y) (force (Nat.add x p) fun x => next x y)) l

/-- All pairs -/
noncomputable def allPairs (J : ℕ → ℕ → Bool → Bool → Bool → Bool) (Q : List Entry) (k : ℕ → ℕ → Bool) : ℕ → ℕ → Bool :=
  List.rec (motive := fun _ => ℕ → ℕ → Bool) k (fun a Q next => withEach J a Q next) Q

/-- The first `m` errors, each together with all behind it. -/
noncomputable def firstPairs (J : ℕ → ℕ → Bool → Bool → Bool → Bool) (k : ℕ → ℕ → Bool) (m : ℕ) : List Entry → ℕ → ℕ → Bool :=
  Nat.rec (motive := fun _ => List Entry → ℕ → ℕ → Bool) (fun _ => k) (fun _ next Q => List.rec (motive := fun _ => ℕ → ℕ → Bool) k (fun a Q _ => withEach J a Q (next Q)) Q) m

/-- Each error alone is `same`. -/
noncomputable def allSame (J : ℕ → ℕ → Bool → Bool → Bool → Bool) (Q : List Entry) : Bool := List.rec true (fun a _ next => J a.2.1 (Nat.succ a.2.2) next false false) Q

/-- Two errors of one source flip together nothing, or what one error flips.  (In a group of Pauli operators this is so.) -/
def closed (W : Shares) (Q : List Entry) : Bool := W.all fun r => r.all fun x => r.all fun y => Nat.beq (x.1 ^^^ y.1) 0 || Q.any fun q => Nat.beq (x.1 ^^^ y.1) q.2.1

/-- The entries as pairs -/
def flat (Q : List Entry) : List (ℕ × ℕ) := Q.map fun q => (q.2.1, q.1)

/-- What the kernel finds out about a case. -/
structure Judge (J : ℕ → ℕ → Bool → Bool → Bool → Bool) (Good Bad : ℕ → Prop) : Prop where
  tells : ∀ {v B : ℕ} {same other open_ : Bool}, J v B same other open_ = true → same = true ∧ Good v ∨ (other = true ∧ v ≠ 0 ∧ Bad v) ∨ open_ = true

open Classical in
/-- 1 if this is so -/
noncomputable def one (A : Prop) : ℝ := if A then 1 else 0
theorem one_true {A : Prop} (h : A) : one A = 1 := if_pos h
theorem one_false {A : Prop} (h : ¬ A) : one A = 0 := if_neg h
theorem one_nonneg (A : Prop) : 0 ≤ one A := by unfold one; split <;> norm_num
theorem one_le (A : Prop) : one A ≤ 1 := by unfold one; split <;> norm_num

section
variable {J : ℕ → ℕ → Bool → Bool → Bool → Bool} {Good Bad : ℕ → Prop} (judge : Judge J Good Bad)
include judge

theorem withEach_sound {a : Entry} {l : List Entry} {k : ℕ → ℕ → Bool} {x y : ℕ} (ok : withEach J a l k x y = true) : ∃ x' y', k x' y' = true ∧
    x + a.1 * sumOver (flat l) (fun e => one (¬ Good (a.2.1 ^^^ e))) ≤ x' ∧ (y' : ℝ) ≤ y + a.1 * sumOver (flat l) fun e => one (Bad (a.2.1 ^^^ e) ∧ a.2.1 ^^^ e ≠ 0) := by
  induction l generalizing x y with
  | nil => exact ⟨x, y, ok, by simp [flat, sumOver], by simp [flat, sumOver]⟩
  | cons b l ih =>
    change force _ (fun v => force _ fun p => force _ fun B => J v B (withEach J a l k x y) (force (Nat.add x p) fun x => force (Nat.add y p) fun y => withEach J a l k x y)
      (force (Nat.add x p) fun x => withEach J a l k x y)) = true at ok
    rw [force_true, force_true, force_true] at ok
    have p0 : (0 : ℝ) ≤ a.1 * b.1 := by positivity
    have e (F : ℕ → ℝ) : (a.1 : ℝ) * sumOver (flat (b :: l)) F = a.1 * b.1 * F b.2.1 + a.1 * sumOver (flat l) F := by rw [flat, List.map_cons, sumOver_cons, ← flat]; ring
    simp only [e]
    have some (P : Prop) : 0 ≤ (a.1 : ℝ) * b.1 * one P ∧ (a.1 : ℝ) * b.1 * one P ≤ a.1 * b.1 := ⟨mul_nonneg p0 (one_nonneg _), mul_le_of_le_one_right p0 (one_le _)⟩
    rcases judge.tells ok with ⟨ok, is⟩ | ⟨ok, ne, is⟩ | ok
    · obtain ⟨x', y', ok, le, le'⟩ := ih ok
      refine ⟨x', y', ok, ?_, by linarith [(some (Bad (a.2.1 ^^^ b.2.1) ∧ a.2.1 ^^^ b.2.1 ≠ 0)).1]⟩
      rw [one_false (not_not_intro (show Good (a.2.1 ^^^ b.2.1) from is))]; linarith
    · rw [force_true, force_true] at ok
      obtain ⟨x', y', ok, le, le'⟩ := ih ok
      refine ⟨x', y', ok, ?_, ?_⟩
      · rw [show Nat.add x (Nat.mul a.1 b.1) = x + a.1 * b.1 from rfl] at le
        push_cast at le; linarith [(some (¬ Good (a.2.1 ^^^ b.2.1))).2]
      · rw [show Nat.add y (Nat.mul a.1 b.1) = y + a.1 * b.1 from rfl] at le'
        rw [one_true (show Bad (a.2.1 ^^^ b.2.1) ∧ a.2.1 ^^^ b.2.1 ≠ 0 from ⟨is, ne⟩)]
        push_cast at le'; linarith
    · rw [force_true] at ok
      obtain ⟨x', y', ok, le, le'⟩ := ih ok
      refine ⟨x', y', ok, ?_, by linarith [(some (Bad (a.2.1 ^^^ b.2.1) ∧ a.2.1 ^^^ b.2.1 ≠ 0)).1]⟩
      rw [show Nat.add x (Nat.mul a.1 b.1) = x + a.1 * b.1 from rfl] at le
      push_cast at le; linarith [(some (¬ Good (a.2.1 ^^^ b.2.1))).2]

theorem allPairs_sound {Q : List Entry} {k : ℕ → ℕ → Bool} {x y : ℕ} (ok : allPairs J Q k x y = true) : ∃ x' y', k x' y' = true ∧
    x + pairSum (fun v => one (¬ Good v)) (flat Q) ≤ x' ∧ (y' : ℝ) ≤ y + pairSum (fun v => one (Bad v ∧ v ≠ 0)) (flat Q) := by
  induction Q generalizing x y with
  | nil => exact ⟨x, y, ok, by simp [flat, pairSum], by simp [flat, pairSum]⟩
  | cons a Q ih =>
    obtain ⟨x₁, y₁, ok, l₁, l₁'⟩ := withEach_sound judge ok
    obtain ⟨x₂, y₂, ok, l₂, l₂'⟩ := ih ok
    refine ⟨x₂, y₂, ok, ?_, ?_⟩ <;> · rw [flat, List.map_cons, pairSum, ← flat]; dsimp only; linarith

theorem firstPairs_sound {k : ℕ → ℕ → Bool} (m : ℕ) {Q : List Entry} {x y : ℕ} (ok : firstPairs J k m Q x y = true) : ∃ x' y', k x' y' = true ∧
    x + pairSum (fun v => one (¬ Good v)) (flat Q) ≤ x' + pairSum (fun v => one (¬ Good v)) (flat (Q.drop m)) ∧
    (y' : ℝ) + pairSum (fun v => one (Bad v ∧ v ≠ 0)) (flat (Q.drop m)) ≤ y + pairSum (fun v => one (Bad v ∧ v ≠ 0)) (flat Q) := by
  induction m generalizing Q x y with
  | zero => exact ⟨x, y, ok, le_refl _, le_refl _⟩
  | succ m ih =>
    cases Q with
    | nil => exact ⟨x, y, ok, le_refl _, le_refl _⟩
    | cons a Q =>
      obtain ⟨x₁, y₁, ok, l₁, l₁'⟩ := withEach_sound judge ok
      obtain ⟨x₂, y₂, ok, l₂, l₂'⟩ := ih ok
      have e : flat (a :: Q) = (a.2.1, a.1) :: flat Q := rfl
      refine ⟨x₂, y₂, ok, ?_, ?_⟩ <;> · rw [List.drop_succ_cons, e, pairSum]; dsimp only; linarith

theorem allSame_sound {Q : List Entry} (ok : allSame J Q = true) : ∀ q ∈ Q, Good q.2.1 := by
  induction Q with
  | nil => exact fun _ h => nomatch h
  | cons a Q ih =>
    rcases judge.tells (show J a.2.1 (Nat.succ a.2.2) (allSame J Q) false false = true from ok) with ⟨ok, is⟩ | ⟨h, -⟩ | h
    · exact List.forall_mem_cons.2 ⟨is, ih ok⟩
    · cases h
    · cases h

/-- **All pairs of `Q`**: from `x` and `y` on, those that are not settled as `same` give at most `x'`, and those that are `other` at least `y'`. -/
def Summed (J : ℕ → ℕ → Bool → Bool → Bool → Bool) (Q : List Entry) (x y x' y' : ℕ) : Prop := ∀ Good Bad : ℕ → Prop, Judge J Good Bad →
  x + pairSum (fun v => one (¬ Good v)) (flat Q) ≤ x' ∧ (y' : ℝ) ≤ y + pairSum (fun v => one (Bad v ∧ v ≠ 0)) (flat Q)

omit judge in
/-- By one computation -/
theorem Summed.all {Q : List Entry} {x y x' y' : ℕ} (ok : allPairs J Q (fun x y => Nat.ble x x' &&! Nat.ble y' y) x y = true) : Summed J Q x y x' y' := fun _ _ judge => by
  obtain ⟨a, b, ok, l, l'⟩ := allPairs_sound judge ok
  obtain ⟨h, h'⟩ := if_true'.1 ok
  have h : (a : ℝ) ≤ x' := by exact_mod_cast Nat.le_of_ble_eq_true h
  have h' : (y' : ℝ) ≤ b := by exact_mod_cast Nat.le_of_ble_eq_true h'
  exact ⟨l.trans h, h'.trans l'⟩

omit judge in
/-- One part after the other: the kernel of Lean has no room for a very long computation. -/
theorem Summed.part {Q : List Entry} {x y x₁ y₁ x' y' : ℕ} (m : ℕ) (ok : firstPairs J (fun x y => Nat.ble x x₁ &&! Nat.ble y₁ y) m Q x y = true) (rest : Summed J (Q.drop m) x₁ y₁ x' y') :
    Summed J Q x y x' y' := fun Good Bad judge => by
  obtain ⟨a, b, ok, l, l'⟩ := firstPairs_sound judge m ok
  obtain ⟨h, h'⟩ := if_true'.1 ok
  have h : (a : ℝ) ≤ x₁ := by exact_mod_cast Nat.le_of_ble_eq_true h
  have h' : (y₁ : ℝ) ≤ b := by exact_mod_cast Nat.le_of_ble_eq_true h'
  obtain ⟨r, r'⟩ := rest Good Bad judge
  constructor <;> linarith

/-- **Both ends of the curve**, for one `u`: `Good` and `Bad` are about the sets of edges that are close to a lightest one for this `u`. -/
theorem two_errors {W : Shares} {Q : List Entry} {u u₀ : ℝ} (strict : ∀ r ∈ W, rate r * u₀ < 1) (h0 : 0 ≤ u) (h1 : u ≤ u₀) (tally : W.flatten.foldr (fun x l => put x.1 x.2 l) [] = flat Q) (nothing : Good 0)
    (singles : allSame J Q = true) (rows : closed W Q = true) {hi lo : ℕ} (ok : Summed J Q 0 0 hi lo) (apart : ∀ v, Bad v → ¬ Good v) :
    (1 - (W.map rate).sum * u) * (lo * u ^ 2) ≤ W.mean u (fun v => one (Bad v)) 0 ∧ W.mean u (fun v => one (¬ Good v)) 0 ≤ hi * u ^ 2 + ((W.map rate).sum : ℕ) ^ 3 / 6 * u ^ 3 := by
  have fair : W.Fair u := Shares.Fair.less ⟨h0.trans h1, fun r hr => (strict r hr).le⟩ h0 h1
  obtain ⟨hx, hy⟩ := ok Good Bad judge
  simp only [Nat.cast_zero, zero_add] at hx hy
  have one_error := allSame_sound judge singles
  -- the entries of all sources are those of `Q`
  have all (F : ℕ → ℝ) : sumOver W.flatten F = sumOver (flat Q) F := by
    rw [← tally]
    induction W.flatten with
    | nil => rfl
    | cons x l ih => rw [List.foldr_cons, sumOver_put, sumOver_cons, ih]
  have pairs {g : ℕ → ℝ} (g0 : g 0 = 0) : pairSum g W.flatten = pairSum g (flat Q) := by
    have h1 := twice_pairs g0 W.flatten
    have h2 := twice_pairs g0 (flat Q)
    have : twice W.flatten W.flatten g = twice (flat Q) (flat Q) g := by simp only [twice, all]
    linarith
  -- no pair of one source counts
  have none {g : ℕ → ℝ} (zero : ∀ v, Good v → g v = 0) : inRows W g = 0 := by
    have inner : ∀ r ∈ W, pairSum g r = 0 := fun r hr => by
      have each : ∀ x ∈ r, ∀ y ∈ r, g (x.1 ^^^ y.1) = 0 := fun x hx y hy => by
        have := List.all_eq_true.1 (List.all_eq_true.1 (List.all_eq_true.1 rows r hr) x hx) y hy
        rcases Bool.or_eq_true_iff.1 this with h | h
        · rw [Nat.eq_of_beq_eq_true h]; exact zero _ nothing
        · obtain ⟨q, hq, h⟩ := List.any_eq_true.1 h
          rw [Nat.eq_of_beq_eq_true h]; exact zero _ (one_error q hq)
      clear hr
      induction r with
      | nil => rfl
      | cons x r ih =>
        rw [pairSum, ih fun a ha b hb => each a (.tail _ ha) b (.tail _ hb), add_zero]
        have : sumOver r (fun e => g (x.1 ^^^ e)) = 0 := List.sum_eq_zero fun y hy => by
          obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hy
          exact mul_eq_zero_of_right _ (each x (.head _) b (.tail _ hb))
        rw [this, mul_zero]
    exact List.sum_eq_zero fun y hy => by obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hy; exact inner r hr
  have single {g : ℕ → ℝ} (zero : ∀ v, Good v → g v = 0) : W.count 1 g 0 = 0 := by
    rw [count_one_eq, all]
    refine List.sum_eq_zero fun y hy => ?_
    obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hy
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hb
    dsimp only
    rw [Nat.zero_xor, zero _ (one_error q hq), mul_zero]
  have u0 : 0 ≤ u := fair.1
  constructor
  · let h : ℕ → ℝ := fun v => one ((Bad v ∧ v ≠ 0) ∧ ¬ Good v)
    have zero : ∀ v, Good v → h v = 0 := fun v is => one_false fun a => a.2 is
    have is : (fun v => if (@decide ((Bad v ∧ v ≠ 0) ∧ ¬ Good v) (Classical.propDecidable _)) = true then (1 : ℝ) else 0) = h := by
      funext v
      by_cases c : (Bad v ∧ v ≠ 0) ∧ ¬ Good v
      · rw [if_pos (by simpa using c)]; exact (one_true c).symm
      · rw [if_neg (by simpa using c)]; exact (one_false c).symm
    have h1 := Shares.least (fun v => @decide ((Bad v ∧ v ≠ 0) ∧ ¬ Good v) (Classical.propDecidable _)) strict h0 h1 3
    rw [is] at h1
    have h2 := Shares.mean_mono fair (g := h) (h := fun v => one (Bad v)) (fun v => by
      by_cases c : (Bad v ∧ v ≠ 0) ∧ ¬ Good v
      · exact ((one_true c).trans (one_true c.1.1).symm).le
      · rw [show h v = 0 from one_false c]; exact one_nonneg _) 0
    have h3 : (lo : ℝ) ≤ W.count 2 h 0 := by
      have e := count_two_eq (zero 0 nothing) W
      rw [none zero, add_zero, pairs (zero 0 nothing)] at e
      -- the same without `¬ Good`: no case is both
      refine hy.trans (le_of_eq (e ▸ ?_))
      congr 1; funext v
      by_cases c : Bad v ∧ v ≠ 0
      · rw [one_true c]; exact (one_true ⟨c, apart v c.1⟩).symm
      · rw [one_false c]; exact (one_false fun a => c a.1).symm
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_one, single zero, show W.count 0 h 0 = h 0 from by rw [Shares.count], zero 0 nothing, zero_mul, zero_mul, zero_add, zero_add] at h1
    refine le_trans ?_ (h1.trans h2)
    have h4 := Shares.idle_le fair
    have h5 : (lo : ℝ) * u ^ 2 ≤ W.count 2 h 0 * u ^ 2 := mul_le_mul_of_nonneg_right h3 (by positivity)
    exact (mul_le_mul_of_nonneg_right h4 (by positivity)).trans (mul_le_mul_of_nonneg_left h5 (Shares.idle_nonneg fair))
  · let h : ℕ → ℝ := fun v => one (¬ Good v)
    have zero : ∀ v, Good v → h v = 0 := fun v is => one_false (not_not_intro is)
    have h1 := Shares.most fair (fun v => one_nonneg _) (fun v => one_le _) 3 0 (g := h)
    have h3 : W.count 2 h 0 ≤ hi := by
      have e := count_two_eq (zero 0 nothing) W
      rw [none zero, add_zero, pairs (zero 0 nothing)] at e
      exact e ▸ hx
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_one, single zero, show W.count 0 h 0 = h 0 from by rw [Shares.count], zero 0 nothing, zero_mul, zero_mul, zero_add, zero_add] at h1
    refine h1.trans (add_le_add (mul_le_mul_of_nonneg_right h3 (by positivity)) (mul_le_mul_of_nonneg_right ?_ (by positivity)))
    have := count_le W 3
    rw [show ((3 : ℕ).factorial : ℝ) = 6 by norm_num [Nat.factorial]] at this
    linarith
end

end LogicalQ.Few
