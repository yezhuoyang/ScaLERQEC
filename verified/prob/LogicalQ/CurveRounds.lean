import LogicalQ.CurveLines
/-!
# Many rounds with the same noise: one matrix

**What it proves.**  `Coefficients.of_rounds`: the numbers `N₀, …, N_M` of an event after some rounds, so that for every `p` it has the probability `N₀·(1 − p)ⁿ + N₁·(p/S)·(1 − p)ⁿ⁻¹ + …`, up to more
than `M` errors.  The event says that some comparisons between rounds find no difference, and `g` of a few other parities.

**What it needs.**
* `SameRounds`: the table of all errors is that of one round, again and again.  An error of a round changes only two comparisons: of its results with those of the round before, and of the next round with
  it.  `SameRounds.of_pieces` checks this for a table that comes from the program (`QuickTable.lean`).
* At each place something happens with the same probability `p`, and the shares of all errors there add up to `S`.
* For a sign that some of these errors change, their shares add up to one of three numbers `C`.  `cls` says to which one.  For `S = 15` they are 8 (two qubits), 10 (one qubit) and 15 (a result).
* `Asks`, one for each event: the comparisons `nodes` (the last one first), `free` (those that find no difference), the other parities `forms`, the event `g`, and the numbers.  Python finds the numbers
  in the same way (`reproductions/cat_curves.py`).

**What it costs.**  The kernel counts once in one round.  Then the work grows with the number of rounds, and all events in the list use the same matrix.  With 6 checks, 72 places in a round and `M = 8`,
seven events after 2 to 4 rounds take about 5 seconds and 0.5 GB more than the imports.  A matrix has `4^checks` entries.

**The smallest example** is in `CurveRoundsExample.lean`: one bit that is measured twice.  With `minus` and `neither` (not all of these conditions) one gets other events, and from the numbers both ends of a
rate for all `p` (`CurveLines.lean`, `CurveCalls.lean`) and where the rate passes `c·p` (`CurveCrossing.lean`).

**How.**  The mean of a sign is a product of one number for each round, `t(c₀, c₁)·t(c₁, c₂)·…`, where `cᵣ` is the part of the sign for the comparisons of round `r`.  So the kernel calculates the matrix `t`
for one round, and then goes from round to round, as one multiplies matrices.  Where nothing may differ it adds up all `cᵣ`.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Signs
open Finset Characters
open LerProof (force force_eq Factors.Test Factors.read Factors.read_zero Factors.read_xor Factors.read_lt)

/-! ## Lanes -/
section lanes
variable {L : ℕ}
/-- Lane number `j` -/
def lane (L j A : ℕ) : ℕ := Nat.mod (Nat.div A (Nat.pow L j)) L
theorem lane_sum : ∀ {n j : ℕ} {f : ℕ → ℕ}, (∀ i < n, f i < L) → j < n → lane L j (∑ i ∈ range n, f i * L ^ i) = f j
  | 0, j, f, _, h => absurd h (Nat.not_lt_zero _)
  | n + 1, j, f, small, h => by
    have L0 : 0 < L := (Nat.zero_le _).trans_lt (small 0 (Nat.succ_pos n))
    have e : ∑ i ∈ range (n + 1), f i * L ^ i = f 0 + L * ∑ i ∈ range n, f (i + 1) * L ^ i := by
      rw [sum_range_succ', mul_sum, add_comm, pow_zero, mul_one]
      congr 1
      exact sum_congr rfl fun i _ => by rw [pow_succ]; ring
    have f0 := small 0 (Nat.succ_pos n)
    show (∑ i ∈ range (n + 1), f i * L ^ i) / L ^ j % L = f j
    rw [e]
    cases j with
    | zero => rw [pow_zero, Nat.div_one, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt f0]
    | succ j =>
      rw [pow_succ', ← Nat.div_div_eq_div_mul, Nat.add_mul_div_left _ _ L0, Nat.div_eq_of_lt f0, Nat.zero_add]
      exact lane_sum (f := fun i => f (i + 1)) (fun i hi => small _ (by omega)) (by omega)
theorem lane_eq {N j : ℕ} {f : ℕ → ℕ} (small : ∀ χ < 2 ^ N, f χ < L) (hj : j < 2 ^ N) : lane L j (lanes L f N) = f j := lane_sum small hj

theorem lanes_blocks (f : ℕ → ℕ) (a : ℕ) : ∀ s, lanes L f (a + s) = ∑ j ∈ range (2 ^ s), lanes L (fun c => f (c + 2 ^ a * j)) a * (L ^ 2 ^ a) ^ j
  | 0 => by simp
  | s + 1 => by
    rw [← Nat.add_assoc, lanes_succ, pow_succ, mul_two, sum_range_add, lanes_blocks f a s, lanes_blocks _ a s, mul_sum]
    congr 1
    refine sum_congr rfl fun j _ => ?_
    have : ∀ c, 2 ^ (a + s) + (c + 2 ^ a * j) = c + 2 ^ a * (2 ^ s + j) := fun c => by rw [pow_add]; ring
    simp only [this]
    rw [← pow_mul, ← pow_mul, show 2 ^ a * (2 ^ s + j) = 2 ^ (a + s) + 2 ^ a * j by rw [pow_add]; ring, pow_add]; ring
theorem lane_block {f : ℕ → ℕ} {a s j : ℕ} (small : ∀ χ < 2 ^ (a + s), f χ < L) (hj : j < 2 ^ s) : lane (L ^ 2 ^ a) j (lanes L f (a + s)) = lanes L (fun c => f (c + 2 ^ a * j)) a := by
  rw [lanes_blocks]
  refine lane_sum (f := fun j => lanes L (fun c => f (c + 2 ^ a * j)) a) (fun j hj => lanes_lt fun c hc => small _ ?_) hj
  rw [pow_add]
  calc c + 2 ^ a * j < 2 ^ a + 2 ^ a * j := Nat.add_lt_add_right hc _
    _ = 2 ^ a * (j + 1) := by ring
    _ ≤ _ := Nat.mul_le_mul_left _ hj

/-- `f A` for the number `A` in each lane, in lanes of the width `W` -/
noncomputable def pack (L W : ℕ) (f : ℕ → ℕ) : ℕ → ℕ → ℕ :=
  Nat.rec (fun A => Nat.add (f A) 0) fun N half A => force (Nat.pow L (Nat.pow 2 N)) fun P => Nat.add (force (Nat.mod A P) half) (Nat.mul (Nat.pow W (Nat.pow 2 N)) (force (Nat.div A P) half))
theorem pack_zero (L W : ℕ) (f : ℕ → ℕ) (A : ℕ) : pack L W f 0 A = f A := rfl
theorem pack_succ (L W : ℕ) (f : ℕ → ℕ) (N A : ℕ) :
    pack L W f (N + 1) A = force (Nat.pow L (Nat.pow 2 N)) fun P => Nat.add (force (Nat.mod A P) (pack L W f N)) (Nat.mul (Nat.pow W (Nat.pow 2 N)) (force (Nat.div A P) (pack L W f N))) := rfl
theorem pack_eq (hL : 0 < L) (W : ℕ) (f : ℕ → ℕ) : ∀ {N : ℕ} {g : ℕ → ℕ}, (∀ χ < 2 ^ N, g χ < L) → pack L W f N (lanes L g N) = lanes W (fun χ => f (g χ)) N
  | 0, g, _ => by simp [pack_zero, lanes]
  | N + 1, g, h => by
    obtain ⟨h1, h2⟩ := half g h
    rw [pack_succ, force_eq, force_eq, force_eq, lanes_succ (L := W)]
    show pack L W f N (lanes L g (N + 1) % L ^ 2 ^ N) + W ^ 2 ^ N * pack L W f N (lanes L g (N + 1) / L ^ 2 ^ N) = _
    rw [lanes_low h1, lanes_high hL h1, pack_eq hL W f h1, pack_eq hL W f h2]
end lanes

/-! ## Signs of all rounds -/
section signs
variable (R : Type*) [CommRing R]
/-- The product of the signs: `Λ` has one set of parities for each node. -/
def signs : List ℕ → List (List (List ℕ)) → ℕ → R
  | c :: Λ, φ :: φs, v => sgn R φ.length c (Factors.read φ v) * signs Λ φs v
  | _, _, _ => 1
variable {R}
theorem signs_zero : ∀ (Λ : List ℕ) (φs : List (List (List ℕ))), signs R Λ φs 0 = 1
  | [], _ => by simp [signs]
  | _ :: _, [] => by simp [signs]
  | c :: Λ, φ :: φs => by rw [signs, Factors.read_zero, sgn_zero, signs_zero Λ φs, one_mul]
theorem signs_xor (u v : ℕ) : ∀ (Λ : List ℕ) (φs : List (List (List ℕ))), signs R Λ φs (u ^^^ v) = signs R Λ φs u * signs R Λ φs v
  | [], _ => by simp [signs]
  | _ :: _, [] => by simp [signs]
  | c :: Λ, φ :: φs => by rw [signs, signs, signs, Factors.read_xor, sgn_xor, signs_xor u v Λ φs]; ring
/-- Where nothing is flipped the sign is 1. -/
theorem signs_none {v : ℕ} : ∀ (Λ : List ℕ) {φs : List (List (List ℕ))}, (∀ φ ∈ φs, Factors.read φ v = 0) → signs R Λ φs v = 1
  | [], _, _ => by simp [signs]
  | _ :: _, [], _ => by simp [signs]
  | c :: Λ, φ :: φs, h => by
    obtain ⟨h1, h2⟩ := List.forall_mem_cons.1 h
    rw [signs, h1, sgn_zero, signs_none Λ h2, one_mul]

/-- What an error in a round flips: the comparisons with the round before, those of the next round, and the rest `ψ` -/
abbrev inRound (φ φ' ψ : List (List ℕ)) (U : Shares) : Shares := seen (φ ++ (φ' ++ ψ)) U

/-- **The rounds are the same**: `T` is the table of one round, and an error flips no other comparison. -/
def Repeats (ψ : List (List ℕ)) (T : Shares) : List (List (List ℕ)) → List Shares → Prop
  | φ :: φ' :: φs, U :: Us => inRound φ φ' ψ U = T ∧ (∀ l ∈ U, ∀ a ∈ l, ∀ χ ∈ φs, Factors.read χ a.1 = 0) ∧ (∀ U' ∈ Us, ∀ l ∈ U', ∀ a ∈ l, Factors.read φ a.1 = 0) ∧ Repeats ψ T (φ' :: φs) Us
  | [_], [] => True
  | _, _ => False

/-- `t(c₀, c₁)·t(c₁, c₂)·…` -/
def steps (t : ℕ → ℕ → R) : List ℕ → R
  | c :: c' :: Λ => t c c' * steps t (c' :: Λ)
  | _ => 1

theorem oddIn_comm (c v : ℕ) : ∀ N, oddIn N c v = oddIn N v c
  | 0 => rfl
  | N + 1 => by rw [oddIn, oddIn, oddIn_comm c v N, Bool.and_comm]
theorem oddIn_low {N x : ℕ} (hx : x < 2 ^ N) (c y : ℕ) : oddIn N c (x + 2 ^ N * y) = oddIn N c x := by
  rw [oddIn_comm, oddIn_comm c]
  exact oddIn_congr fun i hi => by rw [Nat.add_comm, Nat.testBit_two_pow_mul_add _ hx, if_pos hi]
theorem sgn_join {φ χ : List (List ℕ)} {c : ℕ} (hc : c < 2 ^ φ.length) (d v : ℕ) :
    sgn R (φ ++ χ).length (c + 2 ^ φ.length * d) (Factors.read (φ ++ χ) v) = sgn R φ.length c (Factors.read φ v) * sgn R χ.length d (Factors.read χ v) := by
  rw [List.length_append, read_append]
  unfold sgn
  have lt := Factors.read_lt φ v
  rw [oddIn_join hc, Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt lt, Nat.zero_add,
    oddIn_low lt]
  cases oddIn φ.length c (Factors.read φ v) <;> cases oddIn χ.length d (Factors.read χ v) <;> simp

/-- The mean of the sign `f` at one place, where the errors have the shares `x, 2·x, …` -/
def meanAt (x : R) (f : ℕ → R) (l : List (ℕ × ℕ)) : R := 1 + (l.map fun b => (b.2 : R) * x * f b.1).sum
theorem meanAt_congr {x : R} {f g : ℕ → R} {l : List (ℕ × ℕ)} (h : ∀ b ∈ l, f b.1 = g b.1) : meanAt x f l = meanAt x g l := by
  unfold meanAt; congr 2; exact List.map_congr_left fun b hb => by rw [h b hb]

/-- **The mean of a sign is a product over the rounds.** -/
theorem rounds_prod {ψ : List (List ℕ)} {T : Shares} {a e : ℕ} (x : R) (he : ψ.length = e) (o : ℕ) : ∀ {φs : List (List (List ℕ))} {Us : List Shares} {Λ : List ℕ}, Repeats ψ T φs Us → (∀ φ ∈ φs, φ.length = a) →
    Λ.length = φs.length → (∀ c ∈ Λ, c < 2 ^ a) → (Us.flatten.map (meanAt x fun v => signs R Λ φs v * sgn R e o (Factors.read ψ v))).prod =
      steps (fun c c' => (T.map (meanAt x (sgn R (a + (a + e)) (c + 2 ^ a * (c' + 2 ^ a * o))))).prod) Λ
  | [], Us, Λ, h, _, _, _ => by cases Us <;> exact absurd h id
  | [φ], [], [c], _, _, _, _ => by simp [steps]
  | [φ], _ :: _, _, h, _, _, _ => absurd h id
  | φ :: φ' :: φs, [], _, h, _, _, _ => absurd h id
  | φ :: φ' :: φs, U :: Us, [], _, _, h, _ => by simp at h
  | φ :: φ' :: φs, U :: Us, [_], _, _, h, _ => by simp at h
  | [φ], [], [], _, _, h, _ => by simp at h
  | [φ], [], _ :: _ :: _, _, _, h, _ => by simp at h
  | φ :: φ' :: φs, U :: Us, c :: c' :: Λ, h, size, len, small => by
    obtain ⟨table, far, before, h⟩ := h
    obtain ⟨hφ, size⟩ := List.forall_mem_cons.1 size
    have hφ' := size φ' (List.mem_cons_self ..)
    obtain ⟨hc, small⟩ := List.forall_mem_cons.1 small
    have hc' := small c' (List.mem_cons_self ..)
    rw [List.flatten_cons, List.map_append, List.prod_append, steps, ← rounds_prod x he o h size (by simpa using len) small]
    congr 1
    · rw [← table, List.map_map]
      refine congrArg List.prod (List.map_congr_left fun l hl => ?_)
      simp only [Function.comp_apply, meanAt, List.map_map, Function.comp_def]
      congr 2
      refine List.map_congr_left fun b hb => ?_
      congr 1
      have j1 := sgn_join (R := R) (φ := φ) (χ := φ' ++ ψ) (c := c) (by rw [hφ]; exact hc) (c' + 2 ^ a * o) b.1
      have j2 := sgn_join (R := R) (φ := φ') (χ := ψ) (c := c') (by rw [hφ']; exact hc') o b.1
      simp only [List.length_append, hφ, hφ', he] at j1 j2
      rw [j1, j2, signs, signs, signs_none Λ (far l hl b hb), hφ, hφ']; ring
    · refine congrArg List.prod (List.map_congr_left fun l hl => ?_)
      obtain ⟨U', hU', hl⟩ := List.mem_flatten.1 hl
      exact meanAt_congr fun b hb => by rw [signs, before U' hU' l hl b hb, sgn_zero, one_mul]

/-! ## The sum over all sets at the free nodes -/

/-- The sum over all lists where `none` is any number below `P` -/
def sumOver (P : ℕ) : List (Option ℕ) → (List ℕ → R) → R
  | [], h => h []
  | some c :: s, h => sumOver P s fun Λ => h (c :: Λ)
  | none :: s, h => ∑ c ∈ range P, sumOver P s fun Λ => h (c :: Λ)
theorem sumOver_mul (P : ℕ) (k : R) : ∀ (s : List (Option ℕ)) (h : List ℕ → R), sumOver P s (fun Λ => k * h Λ) = k * sumOver P s h
  | [], h => rfl
  | some c :: s, h => sumOver_mul P k s fun Λ => h (c :: Λ)
  | none :: s, h => by simp only [sumOver, mul_sum, sumOver_mul P k s]
theorem sumOver_sum (P : ℕ) (V : Finset ℕ) : ∀ (s : List (Option ℕ)) (h : List ℕ → ℕ → R), sumOver P s (fun Λ => ∑ v ∈ V, h Λ v) = ∑ v ∈ V, sumOver P s fun Λ => h Λ v
  | [], h => rfl
  | some c :: s, h => sumOver_sum P V s fun Λ => h (c :: Λ)
  | none :: s, h => by
    simp only [sumOver, sumOver_sum P V s]
    exact sum_comm
/-- The lists in this sum -/
theorem sumOver_congr {P : ℕ} : ∀ {s : List (Option ℕ)} {h h' : List ℕ → R}, (∀ c, some c ∈ s → c < P) → (∀ Λ, Λ.length = s.length → (∀ c ∈ Λ, c < P) → h Λ = h' Λ) → sumOver P s h = sumOver P s h'
  | [], h, h', _, e => e [] rfl (by simp)
  | some c :: s, h, h', small, e => sumOver_congr (s := s) (fun d hd => small d (List.mem_cons_of_mem _ hd)) fun Λ len lt =>
      e _ (by simp [len]) (List.forall_mem_cons.2 ⟨small c (List.mem_cons_self ..), lt⟩)
  | none :: s, h, h', small, e => sum_congr rfl fun c hc => sumOver_congr (s := s) (fun d hd => small d (List.mem_cons_of_mem _ hd)) fun Λ len lt =>
      e _ (by simp [len]) (List.forall_mem_cons.2 ⟨mem_range.1 hc, lt⟩)

/-- What comes from the later rounds, for each `c` of this one -/
def message (P : ℕ) (t : ℕ → ℕ → R) : List (Option ℕ) → ℕ → R
  | [], _ => 1
  | some b :: s, c => t c b * message P t s b
  | none :: s, c => ∑ b ∈ range P, t c b * message P t s b
/-- **From round to round** -/
theorem sumOver_steps (P : ℕ) (t : ℕ → ℕ → R) : ∀ (s : List (Option ℕ)) (c : ℕ), sumOver P s (fun Λ => steps t (c :: Λ)) = message P t s c
  | [], c => rfl
  | some b :: s, c => by
    show sumOver P s (fun Λ => t c b * steps t (b :: Λ)) = _
    rw [sumOver_mul, sumOver_steps P t s b]; rfl
  | none :: s, c => by
    show ∑ b ∈ range P, sumOver P s (fun Λ => t c b * steps t (b :: Λ)) = _
    simp only [sumOver_mul, sumOver_steps P t s]; rfl
def whole' (P : ℕ) (t : ℕ → ℕ → R) : List (Option ℕ) → R
  | [] => 1
  | some b :: s => message P t s b
  | none :: s => ∑ b ∈ range P, message P t s b
theorem sumOver_whole (P : ℕ) (t : ℕ → ℕ → R) : ∀ s : List (Option ℕ), sumOver P s (steps t) = whole' P t s
  | [] => rfl
  | some b :: s => sumOver_steps P t s b
  | none :: s => by simp only [sumOver, sumOver_steps]; rfl

/-! ## The event -/

/-- `none` at the free nodes -/
def specs : List Bool → List ℕ → List (Option ℕ) := List.zipWith fun f c => bif f then none else some c
/-- The parities that have to be 0 -/
def zeros : List Bool → List (List (List ℕ)) → List (List ℕ)
  | true :: fs, φ :: φs => φ ++ zeros fs φs
  | false :: fs, _ :: φs => zeros fs φs
  | _, _ => []
theorem sumOver_signs {a : ℕ} (v : ℕ) : ∀ {fs : List Bool} {Λ : List ℕ} {φs : List (List (List ℕ))}, (∀ φ ∈ φs, φ.length = a) → fs.length = φs.length → Λ.length = φs.length →
    sumOver (2 ^ a) (specs fs Λ) (fun Λ => signs R Λ φs v) = if Factors.read (zeros fs φs) v = 0 then 2 ^ (zeros fs φs).length * signs R Λ φs v else 0
  | [], [], [], _, _, _ => by simp [specs, sumOver, zeros, Factors.read, signs]
  | f :: fs, c :: Λ, φ :: φs, size, l1, l2 => by
    obtain ⟨hφ, size⟩ := List.forall_mem_cons.1 size
    have ih := sumOver_signs v (fs := fs) (Λ := Λ) (φs := φs) size (by simpa using l1) (by simpa using l2)
    cases f with
    | false =>
      show sumOver _ (specs fs Λ) (fun Λ => sgn R φ.length c (Factors.read φ v) * signs R Λ φs v) = _
      rw [sumOver_mul, ih, zeros, signs]
      split_ifs <;> ring
    | true =>
      show ∑ c ∈ range (2 ^ a), sumOver _ (specs fs Λ) (fun Λ => sgn R φ.length c (Factors.read φ v) * signs R Λ φs v) = _
      have lt := Factors.read_lt φ v
      simp only [sumOver_mul, ← sum_mul, ih, zeros, signs, read_append, List.length_append]
      rw [← hφ, sum_sgn, Nat.mod_eq_of_lt lt]
      by_cases h : Factors.read φ v = 0
      · have : ¬(2 : ℕ) ^ φ.length = 0 := by positivity
        simp only [h, if_true, Nat.zero_add, Nat.mul_eq_zero, sgn_zero, one_mul, this, false_or]
        split_ifs <;> ring
      · simp [h]
  | [], _ :: _, [], _, _, h | [], [], _ :: _, _, h, _ | [], _ :: _, _ :: _, _, h, _ | _ :: _, _, [], _, h, _ | _ :: _, [], _ :: _, _, _, h => by simp at h

/-- The parities in the set `c` together -/
def chosen : ℕ → List (List ℕ) → List ℕ
  | _, [] => []
  | c, f :: φ => (if c % 2 = 1 then f else []) ++ chosen (c / 2) φ
def chosenAll : List ℕ → List (List (List ℕ)) → List ℕ
  | c :: Λ, φ :: φs => chosen c φ ++ chosenAll Λ φs
  | _, _ => []
theorem odd_append (a b : List ℕ) (v : ℕ) : LerProof.Kept.odd (a ++ b) v = (LerProof.Kept.odd a v ^^ LerProof.Kept.odd b v) := by
  induction a with
  | nil => simp [LerProof.Kept.odd]
  | cons j a ih => simp only [LerProof.Kept.odd, List.cons_append, List.foldr_cons] at ih ⊢; rw [ih, Bool.xor_assoc]
theorem sgn_cons (n j w : ℕ) (b : Bool) : sgn R (n + 1) j ((if b then 1 else 0) + 2 * w) = (if j % 2 = 1 ∧ b = true then -1 else 1) * sgn R n (j / 2) w := by
  have h := oddIn_join (r := 1) (z := j % 2) (Nat.mod_lt _ two_pos) (j / 2) ((if b then 1 else 0) + 2 * w) n
  rw [show j % 2 + 2 ^ 1 * (j / 2) = j by omega, Nat.add_comm 1 n, show ((if b then 1 else 0) + 2 * w) / 2 ^ 1 = w by cases b <;> simp <;> omega] at h
  unfold sgn
  rw [h]
  have e : oddIn 1 (j % 2) ((if b then 1 else 0) + 2 * w) = decide (j % 2 = 1 ∧ b = true) := by
    rcases Nat.mod_two_eq_zero_or_one j with hj | hj <;> cases b <;> simp [oddIn, hj, Nat.testBit_zero, Nat.add_mod]
  rw [e]
  by_cases hb : j % 2 = 1 ∧ b = true <;> cases oddIn n (j / 2) w <;> simp [hb]
theorem sgn_chosen (v : ℕ) : ∀ (φ : List (List ℕ)) (c : ℕ), sgn R φ.length c (Factors.read φ v) = if LerProof.Kept.odd (chosen c φ) v then -1 else 1
  | [], c => by simp [sgn, oddIn, chosen, LerProof.Kept.odd]
  | f :: φ, c => by
    rw [List.length_cons, Factors.read, sgn_cons, sgn_chosen v φ, chosen, odd_append]
    have none : LerProof.Kept.odd [] v = false := rfl
    by_cases hc : c % 2 = 1 <;> cases hf : LerProof.Kept.odd f v <;> cases LerProof.Kept.odd (chosen (c / 2) φ) v <;> simp [hc, hf, none]
theorem signs_chosen (v : ℕ) : ∀ (Λ : List ℕ) (φs : List (List (List ℕ))), signs R Λ φs v = if LerProof.Kept.odd (chosenAll Λ φs) v then -1 else 1
  | [], _ => by simp [signs, chosenAll, LerProof.Kept.odd]
  | _ :: _, [] => by simp [signs, chosenAll, LerProof.Kept.odd]
  | c :: Λ, φ :: φs => by
    rw [signs, sgn_chosen, signs_chosen v Λ φs, chosenAll, odd_append]
    cases LerProof.Kept.odd (chosen c φ) v <;> cases LerProof.Kept.odd (chosenAll Λ φs) v <;> simp

theorem sgn_xor_left (N χ χ' v : ℕ) : sgn R N (χ ^^^ χ') v = sgn R N χ v * sgn R N χ' v := by
  have := sgn_xor (R := R) N v χ χ'
  unfold sgn at this ⊢
  simpa only [oddIn_comm v] using this
theorem signs_mix (v : ℕ) : ∀ (Λ Λ' : List ℕ) (φs : List (List (List ℕ))), Λ.length = φs.length → Λ'.length = φs.length → signs R (List.zipWith (· ^^^ ·) Λ Λ') φs v = signs R Λ φs v * signs R Λ' φs v
  | [], [], [], _, _ => by simp [signs]
  | c :: Λ, c' :: Λ', φ :: φs, h, h' => by
    rw [List.zipWith_cons_cons, signs, signs, signs, sgn_xor_left, signs_mix v Λ Λ' φs (by simpa using h) (by simpa using h')]; ring
  | _ :: _, _, [], h, _ | [], _, _ :: _, h, _ | [], _ :: _, [], _, h | _ :: _, [], _ :: _, _, h => by simp at h

/-- The forms whose number stands in `j`, together -/
def mix (none : List ℕ) : List (List ℕ × ℕ) → ℕ → List ℕ × ℕ
  | [], _ => (none, 0)
  | y :: ys, j => if j % 2 = 1 then (List.zipWith (· ^^^ ·) y.1 (mix none ys (j / 2)).1, y.2 ^^^ (mix none ys (j / 2)).2) else mix none ys (j / 2)
/-- What a form is about: these outputs together -/
def about (φs : List (List (List ℕ))) (ψ : List (List ℕ)) (y : List ℕ × ℕ) : List ℕ := chosenAll y.1 φs ++ chosen y.2 ψ
theorem mix_length {n : ℕ} : ∀ {ys : List (List ℕ × ℕ)} {j : ℕ}, (∀ y ∈ ys, y.1.length = n) → (mix (List.replicate n 0) ys j).1.length = n
  | [], j, _ => by simp [mix]
  | y :: ys, j, h => by
    obtain ⟨h1, h2⟩ := List.forall_mem_cons.1 h
    rw [mix]; split_ifs
    · simp [h1, mix_length h2]
    · exact mix_length h2
theorem signs_replicate (v : ℕ) : ∀ (φs : List (List (List ℕ))), signs R (List.replicate φs.length 0) φs v = 1
  | [] => by simp [signs]
  | φ :: φs => by
    rw [List.length_cons, List.replicate_succ, signs, signs_replicate v φs, mul_one]
    unfold sgn; rw [oddIn_comm, oddIn_zero]; simp
theorem sgn_mix {φs : List (List (List ℕ))} {ψ : List (List ℕ)} (v : ℕ) : ∀ {ys : List (List ℕ × ℕ)} (j : ℕ), (∀ y ∈ ys, y.1.length = φs.length) →
    signs R (mix (List.replicate φs.length 0) ys j).1 φs v * sgn R ψ.length (mix (List.replicate φs.length 0) ys j).2 (Factors.read ψ v) = sgn R ys.length j (Factors.read (ys.map (about φs ψ)) v)
  | [], j, _ => by
    rw [mix, signs_replicate, one_mul]
    simp [sgn, oddIn_comm 0, oddIn_zero, Factors.read]
  | y :: ys, j, h => by
    obtain ⟨h1, h2⟩ := List.forall_mem_cons.1 h
    have ih := sgn_mix (ψ := ψ) v (j / 2) h2
    rw [List.map_cons, Factors.read, List.length_cons, sgn_cons, ← ih, mix]
    by_cases hj : j % 2 = 1
    · simp only [hj, if_true, true_and]
      rw [signs_mix v _ _ _ h1 (mix_length h2), sgn_xor_left, signs_chosen v y.1, sgn_chosen v ψ y.2, about, odd_append]
      cases LerProof.Kept.odd (chosenAll y.1 φs) v <;> cases LerProof.Kept.odd (chosen y.2 ψ) v <;> simp
    · simp [hj]
end signs

/-! ## What the kernel does -/

/-- Column `j` of the matrix: for each `c` the value of `f` for the number in lane `c + 2ᵃ·j` of `A` -/
noncomputable def column (L W a : ℕ) (f : ℕ → ℕ) (A j : ℕ) : ℕ := force (lane (Nat.pow L (Nat.pow 2 a)) j A) (pack L W f a)
/-- `f 0 + f 1 + …`, `n` numbers -/
noncomputable def total (f : ℕ → ℕ) : ℕ → ℕ := Nat.rec 0 fun b sum => Nat.add sum (f b)
theorem total_eq (f : ℕ → ℕ) : ∀ n, total f n = ∑ b ∈ range n, f b
  | 0 => rfl
  | n + 1 => by rw [sum_range_succ, ← total_eq f n]; rfl
/-- `message` for all `c` in one number -/
noncomputable def messages (W Q P : ℕ) (col : ℕ → ℕ) (one : ℕ) : List (Option ℕ) → ℕ :=
  List.rec one fun s _ rest => force rest fun m => Option.rec (total (fun b => Nat.mul (Nat.mod (lane W b m) Q) (col b)) P) (fun c => Nat.mul (Nat.mod (lane W c m) Q) (col c)) s
theorem messages_none (W Q P : ℕ) (col : ℕ → ℕ) (one : ℕ) (s : List (Option ℕ)) :
    messages W Q P col one (none :: s) = force (messages W Q P col one s) fun m => total (fun b => Nat.mul (Nat.mod (lane W b m) Q) (col b)) P := rfl
theorem messages_some (W Q P : ℕ) (col : ℕ → ℕ) (one c : ℕ) (s : List (Option ℕ)) :
    messages W Q P col one (some c :: s) = force (messages W Q P col one s) fun m => Nat.mul (Nat.mod (lane W c m) Q) (col c) := rfl
/-- The sum over all lists -/
noncomputable def allLists (W Q P : ℕ) (col : ℕ → ℕ) (one : ℕ) : List (Option ℕ) → ℕ
  | [] => 1
  | some c :: s => force (messages W Q P col one s) fun m => Nat.mod (lane W c m) Q
  | none :: s => force (messages W Q P col one s) fun m => total (fun b => Nat.mod (lane W b m) Q) P

section right
variable {R : Type} [CommRing R]
theorem cast_mod {Q : ℕ} (zero : ((Q : ℕ) : R) = 0) (n : ℕ) : ((n % Q : ℕ) : R) = n := by
  conv_rhs => rw [← Nat.mod_add_div n Q, Nat.cast_add, Nat.cast_mul, zero, zero_mul, add_zero]

theorem messages_right {a W Q : ℕ} {t : ℕ → ℕ → R} (zero : ((Q : ℕ) : R) = 0) (Q0 : 0 < Q) {col : ℕ → ℕ} {τ : ℕ → ℕ → ℕ} (hcol : ∀ b < 2 ^ a, col b = lanes W (fun c => τ c b) a) (lt : ∀ c b, τ c b < Q)
    (value : ∀ c < 2 ^ a, ∀ b < 2 ^ a, ((τ c b : ℕ) : R) = t c b) (wide : 2 ^ a * (Q * Q) ≤ W) (W1 : 1 < W) : ∀ {s : List (Option ℕ)}, (∀ c, some c ∈ s → c < 2 ^ a) →
      ∃ μ : ℕ → ℕ, messages W Q (2 ^ a) col (lanes W (fun _ => 1) a) s = lanes W μ a ∧ (∀ c < 2 ^ a, μ c < W) ∧ ∀ c < 2 ^ a, ((μ c : ℕ) : R) = message (2 ^ a) t s c
  | [], _ => ⟨fun _ => 1, rfl, fun _ _ => W1, fun _ _ => by simp [message]⟩
  | some d :: s, small => by
    obtain ⟨μ, h1, h2, h3⟩ := messages_right zero Q0 hcol lt value wide W1 (s := s) fun c hc => small c (List.mem_cons_of_mem _ hc)
    have hd := small d (List.mem_cons_self ..)
    refine ⟨fun c => μ d % Q * τ c d, ?_, fun c _ => ?_, fun c hc => ?_⟩
    · rw [messages_some, force_eq, h1, lane_eq h2 hd, hcol d hd, lanes_mul]; rfl
    · calc _ < Q * Q := Nat.mul_lt_mul_of_lt_of_lt (Nat.mod_lt _ Q0) (lt c d)
        _ ≤ 2 ^ a * (Q * Q) := Nat.le_mul_of_pos_left _ (by positivity)
        _ ≤ W := wide
    · rw [Nat.cast_mul, cast_mod zero, h3 d hd, value c hc d hd, message]; ring
  | none :: s, small => by
    obtain ⟨μ, h1, h2, h3⟩ := messages_right zero Q0 hcol lt value wide W1 (s := s) fun c hc => small c (List.mem_cons_of_mem _ hc)
    refine ⟨fun c => ∑ b ∈ range (2 ^ a), μ b % Q * τ c b, ?_, fun c _ => ?_, fun c hc => ?_⟩
    · rw [messages_none, force_eq, h1, total_eq]
      have : ∀ b ∈ range (2 ^ a), Nat.mul (Nat.mod (lane W b (lanes W μ a)) Q) (col b) = lanes W (fun c => μ b % Q * τ c b) a := fun b hb => by
        rw [lane_eq h2 (mem_range.1 hb), hcol b (mem_range.1 hb), lanes_mul]; rfl
      rw [sum_congr rfl this]
      simp only [lanes, sum_mul]
      exact sum_comm
    · refine lt_of_lt_of_le (sum_lt_sum_of_nonempty (g := fun _ => Q * Q) ⟨0, mem_range.2 (by positivity)⟩ fun b _ => Nat.mul_lt_mul_of_lt_of_lt (Nat.mod_lt _ Q0) (lt c b)) ?_
      rw [sum_const, card_range, smul_eq_mul]; exact wide
    · rw [Nat.cast_sum, message]
      exact sum_congr rfl fun b hb => by rw [Nat.cast_mul, cast_mod zero, h3 b (mem_range.1 hb), value c hc b (mem_range.1 hb)]; ring

theorem allLists_right {a W Q : ℕ} {t : ℕ → ℕ → R} (zero : ((Q : ℕ) : R) = 0) (Q0 : 0 < Q) {col : ℕ → ℕ} {τ : ℕ → ℕ → ℕ} (hcol : ∀ b < 2 ^ a, col b = lanes W (fun c => τ c b) a) (lt : ∀ c b, τ c b < Q)
    (value : ∀ c < 2 ^ a, ∀ b < 2 ^ a, ((τ c b : ℕ) : R) = t c b) (wide : 2 ^ a * (Q * Q) ≤ W) (W1 : 1 < W) {s : List (Option ℕ)} (small : ∀ c, some c ∈ s → c < 2 ^ a) :
    ((allLists W Q (2 ^ a) col (lanes W (fun _ => 1) a) s : ℕ) : R) = sumOver (2 ^ a) s (steps t) := by
  rw [sumOver_whole]
  match s, small with
  | [], _ => simp [allLists, whole']
  | some d :: s, small =>
    obtain ⟨μ, h1, h2, h3⟩ := messages_right zero Q0 hcol lt value wide W1 (s := s) fun c hc => small c (List.mem_cons_of_mem _ hc)
    have hd := small d (List.mem_cons_self ..)
    rw [allLists, force_eq, h1, lane_eq h2 hd]
    exact (cast_mod zero _).trans (h3 d hd)
  | none :: s, small =>
    obtain ⟨μ, h1, h2, h3⟩ := messages_right zero Q0 hcol lt value wide W1 (s := s) fun c hc => small c (List.mem_cons_of_mem _ hc)
    rw [allLists, force_eq, h1, total_eq, Nat.cast_sum]
    refine sum_congr rfl fun b hb => ?_
    rw [lane_eq h2 (mem_range.1 hb)]
    exact (cast_mod zero _).trans (h3 b (mem_range.1 hb))

theorem meanAt_sgn {S : ℕ} (x : R) (N χ : ℕ) {l : List (ℕ × ℕ)} (full : (l.map (·.2)).sum = S) : meanAt x (sgn R N χ) l = 1 + S * x - 2 * (oddOf N χ l : ℕ) * x := by
  have parts : (((l.map (·.2)).sum : ℕ) : R) * x - 2 * ((oddOf N χ l : ℕ) : R) * x = (l.map fun b => (b.2 : R) * x * sgn R N χ b.1).sum := by
    clear full
    induction l with
    | nil => simp [oddOf]
    | cons a l ih =>
      simp only [List.map_cons, List.sum_cons, ← ih, oddOf_cons, Nat.cast_add, Nat.cast_mul]
      unfold sgn
      split_ifs <;> simp only [Nat.cast_one, Nat.cast_zero] <;> ring
  rw [meanAt, ← parts, full]; ring

/-- The product over the places of a table, from the number of places of each kind -/
theorem term_right {N Q S B : ℕ} {C : ℕ × ℕ × ℕ} (BQ : B ≤ Q) (zero : ((Q : ℕ) : R) = 0) {T : Shares} {A : ℕ} {i j k : ℕ → ℕ} (c : Counted (2 ^ 27) N C T A i j k) (few : T.length < 512) (full : ∀ l ∈ T, (l.map (·.2)).sum = S)
    {χ : ℕ} (hχ : χ < 2 ^ N) :
    ((term Q T.length ((1 + S * B) % Q) ((1 + S * B + 2 * C.1 * (Q - B)) % Q) ((1 + S * B + 2 * C.2.1 * (Q - B)) % Q) ((1 + S * B + 2 * C.2.2 * (Q - B)) % Q) (i χ + 512 * j χ + 262144 * k χ) : ℕ) : R) =
      (T.map (meanAt (B : R) (sgn R N χ))).prod := by
  obtain ⟨F, hF⟩ : ∃ F : ℕ → R, ∀ t, F t = 1 + S * (B : R) - 2 * t * (B : R) := ⟨_, fun _ => rfl⟩
  have base (t : ℕ) : (((1 + S * B + 2 * t * (Q - B)) % Q : ℕ) : R) = F t := by
    rw [cast_mod zero, hF]; push_cast [Nat.cast_sub BQ]; rw [zero]; ring
  have base₀ : (((1 + S * B) % Q : ℕ) : R) = F 0 := by rw [cast_mod zero, hF]; push_cast; ring
  have size := c.few χ
  rw [show T.map (meanAt (B : R) (sgn R N χ)) = T.map fun l => F (oddOf N χ l) from List.map_congr_left fun l hl => by rw [meanAt_sgn _ N χ (full l hl), hF], c.prod F χ hχ, term]
  simp only [force_eq]
  have e1 : Nat.mod (i χ + 512 * j χ + 262144 * k χ) 512 = i χ := by change (i χ + 512 * j χ + 262144 * k χ) % 512 = _; omega
  have e2 : Nat.mod (Nat.div (i χ + 512 * j χ + 262144 * k χ) 512) 512 = j χ := by change (i χ + 512 * j χ + 262144 * k χ) / 512 % 512 = _; omega
  have e3 : Nat.div (i χ + 512 * j χ + 262144 * k χ) 262144 = k χ := by change (i χ + 512 * j χ + 262144 * k χ) / 262144 = _; omega
  rw [e1, e2, e3]
  change ((((1 + S * B) % Q) ^ (T.length - (i χ + (j χ + k χ))) * (((1 + S * B + 2 * C.1 * (Q - B)) % Q) ^ i χ * (((1 + S * B + 2 * C.2.1 * (Q - B)) % Q) ^ j χ * ((1 + S * B + 2 * C.2.2 * (Q - B)) % Q) ^ k χ)) % Q : ℕ) : R) = _
  rw [cast_mod zero, Nat.cast_mul, Nat.cast_mul, Nat.cast_mul, Nat.cast_pow, Nat.cast_pow, Nat.cast_pow, Nat.cast_pow, base, base, base, base₀]
end right

/-! ## The check -/

def sameRow : List (ℕ × ℕ) → List (ℕ × ℕ) → Bool
  | [], [] => true
  | a :: l, b :: l' => Nat.beq a.1 b.1 && (Nat.beq a.2 b.2 && sameRow l l')
  | _, _ => false
theorem sameRow_eq : ∀ {l l' : List (ℕ × ℕ)}, sameRow l l' = true → l = l'
  | [], [], _ => rfl
  | a :: l, b :: l', h => by
    simp only [sameRow, Bool.and_eq_true] at h
    rw [sameRow_eq h.2.2, Prod.ext (Nat.eq_of_beq_eq_true h.1) (Nat.eq_of_beq_eq_true h.2.1)]
  | [], _ :: _, h | _ :: _, [], h => by simp [sameRow] at h
def sameRows : Shares → Shares → Bool
  | [], [] => true
  | l :: U, l' :: U' => sameRow l l' && sameRows U U'
  | _, _ => false
theorem sameRows_eq : ∀ {U U' : Shares}, sameRows U U' = true → U = U'
  | [], [], _ => rfl
  | l :: U, l' :: U', h => by
    simp only [sameRows, Bool.and_eq_true] at h
    rw [sameRow_eq h.1, sameRows_eq h.2]
  | [], _ :: _, h | _ :: _, [], h => by simp [sameRows] at h
/-- No error of `U` flips one of the parities `φ`. -/
def untouched (φ : List (List ℕ)) (U : Shares) : Bool := U.all fun l => l.all fun a => Nat.beq (Factors.read φ a.1) 0
/-- `Repeats` for the kernel -/
def repeats (ψ : List (List ℕ)) (T : Shares) : List (List (List ℕ)) → List Shares → Bool
  | φ :: φ' :: φs, U :: Us => sameRows (inRound φ φ' ψ U) T && ((φs.all fun χ => untouched χ U) && ((Us.all (untouched φ)) && repeats ψ T (φ' :: φs) Us))
  | [_], [] => true
  | _, _ => false
theorem untouched_right {φ : List (List ℕ)} {U : Shares} (h : untouched φ U = true) : ∀ l ∈ U, ∀ a ∈ l, Factors.read φ a.1 = 0 := fun l hl a ha =>
  Nat.eq_of_beq_eq_true (List.all_eq_true.1 (List.all_eq_true.1 h l hl) a ha)
theorem repeats_right {ψ : List (List ℕ)} {T : Shares} : ∀ {φs : List (List (List ℕ))} {Us : List Shares}, repeats ψ T φs Us = true → Repeats ψ T φs Us
  | [], Us, h => by cases Us <;> simp [repeats] at h
  | [_], [], _ => trivial
  | [_], _ :: _, h => by simp [repeats] at h
  | _ :: _ :: _, [], h => by simp [repeats] at h
  | φ :: φ' :: φs, U :: Us, h => by
    simp only [repeats, Bool.and_eq_true] at h
    obtain ⟨h1, h2, h3, h4⟩ := h
    exact ⟨sameRows_eq h1, fun l hl a ha χ hχ => untouched_right (List.all_eq_true.1 h2 χ hχ) l hl a ha, fun U' hU' => untouched_right (List.all_eq_true.1 h3 U' hU'), repeats_right h4⟩

/-- The numbers of a list, one after the other: the kernel remembers what it has calculated for a list of numbers. -/
noncomputable def forced : List ℕ → (List ℕ → ℕ) → ℕ
  | [], k => k []
  | c :: Λ, k => force c fun c => forced Λ fun Λ => k (c :: Λ)
theorem forced_eq : ∀ (Λ : List ℕ) (k : List ℕ → ℕ), forced Λ k = k Λ
  | [], _ => rfl
  | c :: Λ, k => by rw [forced, force_eq, forced_eq Λ]

/-- **One event after some rounds.**  All `places` places together are the rounds and `idle` places where nothing is flipped.  The event says that the comparisons `nodes` are 0 where `free` says so, and that `g` holds for
the parities `forms`.  `Ns` are its numbers. -/
structure Asks where
  idle : ℕ
  places : ℕ
  nodes : List (List (List ℕ))
  free : List Bool
  forms : List (List ℕ × ℕ)
  g : Factors.Test
  Ns : List ℕ

/-- The sum over all signs for one event, with the matrix `col` of a round -/
noncomputable def Asks.sum (J : Asks) (Q W P b₀ one : ℕ) (col : ℕ → ℕ) : ℕ :=
  let s := J.forms.length; let none := List.replicate J.nodes.length 0
  force (weigh (2 ^ (s + 1)) s J.g.at_ (2 ^ s)) fun D => force (many J.g.at_ (2 ^ s)) fun G =>
    Nat.mul (Nat.pow b₀ J.idle) (total (fun j => force (Nat.mod (Nat.add G (Nat.mul (2 * (Q - 1)) (lane (2 ^ (s + 1)) j D))) Q) fun c => cond (Nat.beq c 0) 0 (Nat.mul c
      (force (mix none J.forms j).2 fun o => forced (mix none J.forms j).1 fun Λ => allLists W Q P (fun d => col (Nat.add d (Nat.mul P o))) one (specs J.free Λ)))) (2 ^ s))
/-- What the numbers have to be like -/
def Asks.fits (J : Asks) (S a e b M : ℕ) : Bool :=
  decide (J.free.length = J.nodes.length ∧ ∀ y ∈ J.forms, y.1.length = J.nodes.length ∧ (∀ c ∈ y.1, c < 2 ^ a) ∧ y.2 < 2 ^ e) && decide (0 < J.places * S ∧ 2 ^ ((zeros J.free J.nodes).length + J.forms.length) * (J.places * S) ^ M < 2 ^ b)

/-- **The check of the kernel.**  The table `V` of one round is about the comparisons `φ` and `φ'` and the rest `ψ`.  Its matrix is calculated once, for all events in `Js`. -/
noncomputable def rounds (V : Shares) (φ φ' ψ : List (List ℕ)) (S a : ℕ) (C : ℕ × ℕ × ℕ) (cls : List (ℕ × ℕ) → ℕ) (b M : ℕ) (Js : List Asks) : Bool :=
  let e := ψ.length; let n := V.length
  (V.all fun l => (l.map (·.2)).sum = S) && decide (φ.length = a ∧ φ'.length = a) && decide (n < 512 ∧ S < 2 ^ 27 ∧ (C.1 < 2 ^ 27 ∧ C.2.1 < 2 ^ 27 ∧ C.2.2 < 2 ^ 27) ∧ 0 < b) && (Js.all fun J => J.fits S a e b M) &&
    gather (φ ++ (φ' ++ ψ)) (2 ^ 27) (a + (a + e)) (ones (2 ^ 27) (a + (a + e))) C cls V 0 fun A =>
      force (2 ^ b) fun B => force (B ^ (M + 1)) fun Q => force (2 ^ a * (Q * Q)) fun W =>
      force ((1 + S * B) % Q) fun b₀ => force ((1 + S * B + 2 * C.1 * (Q - B)) % Q) fun b₁ => force ((1 + S * B + 2 * C.2.1 * (Q - B)) % Q) fun b₂ => force ((1 + S * B + 2 * C.2.2 * (Q - B)) % Q) fun b₃ =>
      force (2 ^ a) fun P => force (ones W a) fun one =>
        Js.all fun J => force (J.sum Q W P b₀ one (column (2 ^ 27) W a (term Q n b₀ b₁ b₂ b₃) A)) fun K =>
          (List.range (M + 1)).all fun k => Digits.digitOf B K k = 2 ^ ((zeros J.free J.nodes).length + J.forms.length) * J.Ns.getD k 0

/-- A table cut into pieces of `n` places -/
def pieces (n : ℕ) : ℕ → Shares → List Shares
  | 0, _ => []
  | k + 1, U => U.take n :: pieces n k (U.drop n)
theorem pieces_flatten (n : ℕ) : ∀ (k : ℕ) (U : Shares), U.length ≤ k * n → (pieces n k U).flatten = U
  | 0, U, h => by simp [pieces, List.eq_nil_of_length_eq_zero (by omega : U.length = 0)]
  | k + 1, U, h => by
    rw [pieces, List.flatten_cons, pieces_flatten n k _ (by rw [List.length_drop]; rw [Nat.succ_mul] at h; omega), List.take_append_drop]

/-- **The table `U` is some rounds with the same noise**: `T` is the table of one of them, and `φs` are the comparisons. -/
structure SameRounds (U : Shares) (φs : List (List (List ℕ))) (ψ : List (List ℕ)) (T : Shares) (S a : ℕ) : Prop where
  parts : ∃ Us, U.Perm Us.flatten ∧ Repeats ψ T φs Us
  full : ∀ l ∈ U, (l.map (·.2)).sum = S
  size : ∀ φ ∈ φs, φ.length = a

/-- For the kernel: the last round comes first, because the event asks for the bits of the last rounds. -/
theorem SameRounds.of_pieces {U : Shares} {φs : List (List (List ℕ))} {ψ : List (List ℕ)} {T : Shares} {S a : ℕ} (n k : ℕ) (len : U.length ≤ k * n) (rep : repeats ψ T φs (pieces n k U).reverse = true)
    (rest : ((U.all fun l => decide ((l.map (·.2)).sum = S)) && φs.all fun φ => decide (φ.length = a)) = true) : SameRounds U φs ψ T S a := by
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at rest
  refine ⟨⟨_, ?_, repeats_right rep⟩, rest.1, rest.2⟩
  have h : ((pieces n k U).flatten).Perm ((pieces n k U).reverse.flatten) := (List.reverse_perm _).symm.flatten
  rwa [pieces_flatten n k U len] at h

theorem xor_small {a : ℕ} : ∀ {Λ Λ' : List ℕ}, (∀ c ∈ Λ, c < 2 ^ a) → (∀ c ∈ Λ', c < 2 ^ a) → ∀ c ∈ List.zipWith (· ^^^ ·) Λ Λ', c < 2 ^ a
  | [], _, _, _, c, h => by simp at h
  | _ :: _, [], _, _, c, h => by simp at h
  | d :: Λ, d' :: Λ', h, h', c, hc => by
    obtain ⟨h1, h2⟩ := List.forall_mem_cons.1 h
    obtain ⟨h3, h4⟩ := List.forall_mem_cons.1 h'
    rcases List.mem_cons.1 (by simpa using hc : c ∈ (d ^^^ d') :: List.zipWith (· ^^^ ·) Λ Λ') with e | e
    · rw [e]; exact Nat.xor_lt_two_pow h1 h3
    · exact xor_small h2 h4 c e
theorem mix_small {a e n : ℕ} : ∀ {ys : List (List ℕ × ℕ)} {j : ℕ}, (∀ y ∈ ys, y.1.length = n ∧ (∀ c ∈ y.1, c < 2 ^ a) ∧ y.2 < 2 ^ e) →
    (∀ c ∈ (mix (List.replicate n 0) ys j).1, c < 2 ^ a) ∧ (mix (List.replicate n 0) ys j).2 < 2 ^ e
  | [], j, _ => by
    refine ⟨fun c hc => ?_, by simp [mix]⟩
    have h : c ∈ List.replicate n 0 := hc
    rw [(List.mem_replicate.1 h).2]; positivity
  | y :: ys, j, h => by
    obtain ⟨⟨-, h1, h2⟩, h3⟩ := List.forall_mem_cons.1 h
    obtain ⟨i1, i2⟩ := mix_small (j := j / 2) h3
    rw [mix]; split_ifs
    · exact ⟨xor_small h1 i1, Nat.xor_lt_two_pow h2 i2⟩
    · exact ⟨i1, i2⟩
theorem specs_small {a : ℕ} : ∀ {fs : List Bool} {Λ : List ℕ}, (∀ c ∈ Λ, c < 2 ^ a) → ∀ c, some c ∈ specs fs Λ → c < 2 ^ a
  | [], _, _, _, h => by simp [specs] at h
  | _ :: _, [], _, _, h => by simp [specs] at h
  | f :: fs, d :: Λ, small, c, h => by
    obtain ⟨h1, h2⟩ := List.forall_mem_cons.1 small
    rcases List.mem_cons.1 (show some c ∈ (bif f then none else some d) :: specs fs Λ from h) with e | e
    · cases f <;> simp at e; rwa [e]
    · exact specs_small h2 c e
theorem specs_length : ∀ {fs : List Bool} {Λ : List ℕ}, fs.length = Λ.length → (specs fs Λ).length = Λ.length := fun h => by simp [specs, h]

section sound
variable {R : Type} [CommRing R]
/-- **The mean of the signs, summed over all lists** -/
theorem allLists_mean {U : Shares} {φs : List (List (List ℕ))} {ψ : List (List ℕ)} {T : Shares} {S a N : ℕ} (same : SameRounds U φs ψ T S a) (small : ∀ l ∈ U, ∀ a ∈ l, a.1 < 2 ^ N) (x : R) (m o : ℕ) {s : List (Option ℕ)}
    (len : s.length = φs.length) (hs : ∀ c, some c ∈ s → c < 2 ^ a) :
    (1 + S * x) ^ m * sumOver (2 ^ a) s (steps fun c c' => (T.map (meanAt x (sgn R (a + (a + ψ.length)) (c + 2 ^ a * (c' + 2 ^ a * o))))).prod) =
      ∑ v ∈ range (2 ^ N), sumOver (2 ^ a) s (fun Λ => signs R Λ φs v) * sgn R ψ.length o (Factors.read ψ v) * weight (Digits.rowsAt x (whole (List.replicate m [(0, S)] ++ U))) v := by
  obtain ⟨Us, perm, rep⟩ := same.parts
  have each : ∀ Λ : List ℕ, Λ.length = s.length → (∀ c ∈ Λ, c < 2 ^ a) → (1 + S * x) ^ m * steps (fun c c' => (T.map (meanAt x (sgn R (a + (a + ψ.length)) (c + 2 ^ a * (c' + 2 ^ a * o))))).prod) Λ =
      ∑ v ∈ range (2 ^ N), signs R Λ φs v * (sgn R ψ.length o (Factors.read ψ v) * weight (Digits.rowsAt x (whole (List.replicate m [(0, S)] ++ U))) v) := fun Λ hΛ lt => by
    rw [← rounds_prod x rfl o rep same.size (hΛ.trans len) lt, ← (perm.map _).prod_eq]
    have := char_sum (R := R) (N := N) (f := fun v => signs R Λ φs v * sgn R ψ.length o (Factors.read ψ v)) (T := Digits.rowsAt x (whole (List.replicate m [(0, S)] ++ U)))
      (by simp only [signs_zero, Factors.read_zero, sgn_zero, mul_one]) (fun u v => by simp only [signs_xor, Factors.read_xor, sgn_xor]; ring) (by
        intro r' hr' b hb
        simp only [Digits.rowsAt, whole, List.map_map, List.mem_map] at hr'
        obtain ⟨l, hl, rfl⟩ := hr'
        obtain ⟨b', hb', rfl⟩ := List.mem_map.1 hb
        rcases List.mem_append.1 hl with hl | hl
        · rw [(List.mem_replicate.1 hl).2] at hb'
          rw [List.mem_singleton.1 hb']; positivity
        · exact small l hl b' hb') (Nat.two_pow_pos N)
    simp only [Nat.xor_zero, signs_zero, Factors.read_zero, sgn_zero, one_mul, mul_assoc] at this
    rw [this]
    simp only [Digits.rowsAt, whole, List.map_map, List.map_append, List.prod_append, List.map_replicate, List.prod_replicate]
    congr 1
    · simp [signs_zero, Factors.read_zero, sgn_zero]
    · refine congrArg List.prod (List.map_congr_left fun l _ => ?_)
      simp [meanAt, List.map_map, Function.comp_def]
  rw [← sumOver_mul, sumOver_congr hs each, sumOver_sum]
  refine sum_congr rfl fun v _ => ?_
  have : ∀ Λ : List ℕ, signs R Λ φs v * (sgn R ψ.length o (Factors.read ψ v) * weight (Digits.rowsAt x (whole (List.replicate m [(0, S)] ++ U))) v) =
      (sgn R ψ.length o (Factors.read ψ v) * weight (Digits.rowsAt x (whole (List.replicate m [(0, S)] ++ U))) v) * signs R Λ φs v := fun Λ => mul_comm _ _
  simp only [this, sumOver_mul]
  ring

theorem term_lt {Q : ℕ} (Q0 : 0 < Q) (n b₀ b₁ b₂ b₃ A : ℕ) : term Q n b₀ b₁ b₂ b₃ A < Q := by
  unfold term; simp only [force_eq]; exact Nat.mod_lt _ Q0
theorem guarded (c y : ℕ) : (bif Nat.beq c 0 then 0 else Nat.mul c y) = c * y := by
  cases h : Nat.beq c 0
  · rfl
  · rw [Nat.eq_of_beq_eq_true h]; simp
/-- The coefficients of the signs, from the numbers of the kernel -/
theorem coef_right {Q s : ℕ} (zero : ((Q : ℕ) : R) = 0) (Q0 : 0 < Q) (g : ℕ → Bool) {j : ℕ} (hj : j < 2 ^ s) :
    ((Nat.mod (Nat.add (many g (2 ^ s)) (Nat.mul (2 * (Q - 1)) (lane (2 ^ (s + 1)) j (weigh (2 ^ (s + 1)) s g (2 ^ s))))) Q : ℕ) : R) = ∑ w ∈ range (2 ^ s), if g w then sgn R s j w else 0 := by
  rw [weigh_eq (Nat.pow_le_pow_right two_pos (Nat.succ_pos s) : 2 ^ 1 ≤ 2 ^ (s + 1)), lane_eq (fun y _ => ?_) hj]
  · refine (cast_mod zero _).trans ?_
    change ((many g (2 ^ s) + 2 * (Q - 1) * (∑ w ∈ range (2 ^ s), if g w then (if oddIn s j w then 1 else 0) else 0) : ℕ) : R) = _
    push_cast [Nat.cast_sub (Nat.one_le_iff_ne_zero.2 Q0.ne' : 1 ≤ Q)]
    rw [many_eq, zero, mul_sum]
    push_cast
    rw [← sum_add_distrib]
    refine sum_congr rfl fun w _ => ?_
    unfold sgn; split_ifs <;> ring
  · refine lt_of_le_of_lt (sum_le_sum (g := fun _ => 1) fun w _ => ?_) (by simp [pow_succ])
    split_ifs <;> simp

/-- The digits are the coefficients, times `c`. -/
theorem coefficients_of {U : Shares} {E : Finset ℕ} {S b M c places K : ℕ} {Ns : List ℕ} (c0 : 0 < c) (full : ∀ l ∈ U, (l.map (·.2)).sum = S) (size : U.length = places) (pos : 0 < places * S) (wide : c * (places * S) ^ M < 2 ^ b)
    (value : ((K : ℕ) : ZMod ((2 ^ b) ^ (M + 1))) = ((c * ∑ v ∈ E, weight (Digits.rowsAt (2 ^ b) (whole U)) v : ℕ) : ZMod ((2 ^ b) ^ (M + 1)))) (h : ∀ k < M + 1, Digits.digitOf (2 ^ b) K k = c * Ns.getD k 0) :
    ∀ k ≤ M, (Digits.polyOf (whole U) E).coeff k = Ns.getD k 0 := by
  rw [ZMod.natCast_eq_natCast_iff'] at value
  intro k hk
  have coeffs (k : ℕ) (hk : k ≤ M) : c * (Digits.polyOf (whole U) E).coeff k < 2 ^ b := by
    have under := (Digits.polyOf_under (W := whole U) (m := S) (by simpa [whole] using full) E).coeff_le k
    rw [show (whole U).length = places by simp [size]] at under
    refine (Nat.mul_le_mul_left _ (under.trans ?_)).trans_lt wide
    calc _ ≤ places ^ k * S ^ k := Nat.mul_le_mul_right _ (Nat.choose_le_pow _ _)
      _ = (places * S) ^ k := (mul_pow ..).symm
      _ ≤ _ := Nat.pow_le_pow_right pos hk
  have scale (k : ℕ) : ((Polynomial.C c : Polynomial ℕ) * Digits.polyOf (whole U) E).coeff k = c * (Digits.polyOf (whole U) E).coeff k := Polynomial.coeff_C_mul _
  have := Digits.digit (P := (Polynomial.C c : Polynomial ℕ) * Digits.polyOf (whole U) E) (B := 2 ^ b) (M := M) (fun k hk => by rw [scale]; exact coeffs k hk) (value.trans (by
    rw [Polynomial.eval_mul, Digits.polyOf_eval]; simp)) hk
  rw [h k (by omega), scale] at this
  exact (Nat.eq_of_mul_eq_mul_left c0 this).symm

/-- **From the check to the coefficients** -/
theorem rounds_right {U V : Shares} {φ φ' ψ ψ' : List (List ℕ)} {φs : List (List (List ℕ))} {S a m places : ℕ} (same : SameRounds U φs ψ (inRound φ φ' ψ' V) S a) (hψ : ψ'.length = ψ.length) {N : ℕ} (small : ∀ l ∈ U, ∀ a ∈ l, a.1 < 2 ^ N)
    (size : (List.replicate m [(0, S)] ++ U).length = places) {fs : List Bool} {ys : List (List ℕ × ℕ)} {g : Factors.Test} {C : ℕ × ℕ × ℕ} {cls : List (ℕ × ℕ) → ℕ} {b M : ℕ} {Ns : List ℕ} {Js : List Asks}
    (h : rounds V φ φ' ψ' S a C cls b M Js = true) (which : ⟨m, places, φs, fs, ys, g, Ns⟩ ∈ Js) :
    ∀ k ≤ M, (Digits.polyOf (whole (List.replicate m [(0, S)] ++ U)) (event N (zeros fs φs) (ys.map (about φs ψ)) g)).coeff k = Ns.getD k 0 := by
  unfold rounds at h
  rw [hψ] at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true (l := V), List.all_eq_true (l := Js)] at h
  obtain ⟨⟨⟨⟨full, hφ, hφ'⟩, few, hS, hC, b0⟩, fits⟩, h⟩ := h
  have fits := fits _ which
  simp only [Asks.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
  obtain ⟨⟨hfs, hys⟩, pos, wide⟩ := fits
  obtain ⟨A, i, j, k, c, h⟩ := gather_right (by decide) hC hS (done := []) (f := fun _ => 0) (g := fun _ => 0) (h := fun _ => 0) (fun l hl => (full l hl).le) ⟨by simp [lanes], by simp, by simp⟩ h
  simp only [force_eq] at h
  have h := List.all_eq_true.1 h _ which
  simp only [Asks.sum] at h
  rw [List.nil_append] at c
  simp only [force_eq, List.all_eq_true, decide_eq_true_eq, List.mem_range] at h
  set W' := List.replicate m [(0, S)] ++ U with hW'
  have B0 : 0 < 2 ^ b := by positivity
  have BQ : 2 ^ b ≤ (2 ^ b) ^ (M + 1) := by rw [pow_succ]; exact Nat.le_mul_of_pos_left _ (by positivity)
  set B := 2 ^ b with hB
  set Q := B ^ (M + 1) with hQ
  have Q0 : 0 < Q := by positivity
  have Q2 : 2 ≤ Q := by
    calc 2 = 2 ^ 1 := rfl
      _ ≤ 2 ^ b := Nat.pow_le_pow_right two_pos b0
      _ ≤ Q := BQ
  have zero : ((Q : ℕ) : ZMod Q) = 0 := ZMod.natCast_self _
  set s := ys.length with hs
  set z := (zeros fs φs).length with hz
  have lenT : (inRound φ φ' ψ' V).length = V.length := by simp [inRound]
  have fullT : ∀ l ∈ inRound φ φ' ψ' V, (l.map (·.2)).sum = S := fun l hl => by
    obtain ⟨l', hl', rfl⟩ := List.mem_map.1 hl
    rw [List.map_map]; exact full l' hl'
  -- the matrix
  set f := term Q V.length ((1 + S * B) % Q) ((1 + S * B + 2 * C.1 * (Q - B)) % Q) ((1 + S * B + 2 * C.2.1 * (Q - B)) % Q) ((1 + S * B + 2 * C.2.2 * (Q - B)) % Q) with hf
  have entry (χ : ℕ) (hχ : χ < 2 ^ (a + (a + ψ.length))) : ((f (i χ + 512 * j χ + 262144 * k χ) : ℕ) : ZMod Q) = ((inRound φ φ' ψ' V).map (meanAt ((B : ℕ) : ZMod Q) (sgn (ZMod Q) (a + (a + ψ.length)) χ))).prod := by
    have := term_right BQ zero c (by rw [lenT]; exact few) fullT hχ
    rwa [lenT] at this
  have code (χ : ℕ) : i χ + 512 * j χ + 262144 * k χ < 2 ^ 27 := by
    have := c.few χ; rw [lenT] at this; omega
  have wide' : 2 ^ a * (Q * Q) ≤ 2 ^ a * (Q * Q) := le_rfl
  have W1 : 1 < 2 ^ a * (Q * Q) := by
    calc 1 < Q * Q := by nlinarith
      _ ≤ _ := Nat.le_mul_of_pos_left _ (by positivity)
  have one : ones (2 ^ a * (Q * Q)) a = lanes (2 ^ a * (Q * Q)) (fun _ => 1) a := ones_eq W1 a
  have each (Λ : List ℕ) (o : ℕ) (ho : o < 2 ^ ψ.length) (len : Λ.length = φs.length) (lt : ∀ c ∈ Λ, c < 2 ^ a) :
      ((((1 + S * B) % Q) ^ m * allLists (2 ^ a * (Q * Q)) Q (2 ^ a) (fun d => column (2 ^ 27) (2 ^ a * (Q * Q)) a f A (Nat.add d (Nat.mul (2 ^ a) o))) (ones (2 ^ a * (Q * Q)) a) (specs fs Λ) : ℕ) : ZMod Q) =
        ∑ v ∈ range (2 ^ N), (if Factors.read (zeros fs φs) v = 0 then 2 ^ z * signs (ZMod Q) Λ φs v else 0) * sgn (ZMod Q) ψ.length o (Factors.read ψ v) * weight (Digits.rowsAt ((B : ℕ) : ZMod Q) (whole W')) v := by
    have ls := specs_small (fs := fs) lt
    have ll : (specs fs Λ).length = φs.length := (specs_length (hfs.trans len.symm)).trans len
    rw [one, Nat.cast_mul, allLists_right (t := fun c c' => ((inRound φ φ' ψ' V).map (meanAt ((B : ℕ) : ZMod Q) (sgn (ZMod Q) (a + (a + ψ.length)) (c + 2 ^ a * (c' + 2 ^ a * o))))).prod) zero Q0
      (τ := fun c d => f (i (c + 2 ^ a * (d + 2 ^ a * o)) + 512 * j (c + 2 ^ a * (d + 2 ^ a * o)) + 262144 * k (c + 2 ^ a * (d + 2 ^ a * o)))) ?_ ?_ ?_ wide' W1 ls]
    · have := allLists_mean same small ((B : ℕ) : ZMod Q) m o ll ls
      rw [Nat.cast_pow, cast_mod zero]
      push_cast at this ⊢
      rw [this]
      refine sum_congr rfl fun v _ => ?_
      rw [sumOver_signs v same.size hfs len]
    · intro d hd
      have hd' : d + 2 ^ a * o < 2 ^ (a + ψ.length) := by
        rw [pow_add]
        calc _ < 2 ^ a + 2 ^ a * o := Nat.add_lt_add_right hd _
          _ = 2 ^ a * (o + 1) := by ring
          _ ≤ _ := Nat.mul_le_mul_left _ ho
      rw [column, force_eq, c.lanes]
      change pack _ _ f a (lane ((2 ^ 27) ^ 2 ^ a) (d + 2 ^ a * o) (lanes (2 ^ 27) (fun χ => i χ + 512 * j χ + 262144 * k χ) (a + (a + ψ.length)))) = _
      rw [lane_block (fun χ _ => code χ) hd', pack_eq (by positivity) _ _ (fun χ _ => code _)]
    · intro c d
      exact term_lt Q0 ..
    · intro c hc d hd
      refine entry _ ?_
      rw [pow_add, pow_add]
      calc _ < 2 ^ a + 2 ^ a * (d + 2 ^ a * o) := Nat.add_lt_add_right hc _
        _ = 2 ^ a * (d + 2 ^ a * o + 1) := by ring
        _ ≤ _ := Nat.mul_le_mul_left _ (by
          calc _ ≤ 2 ^ a + 2 ^ a * o := by omega
            _ = 2 ^ a * (o + 1) := by ring
            _ ≤ _ := Nat.mul_le_mul_left _ ho)
  -- the sum over the signs of the forms
  have value : ((Nat.mul (Nat.pow ((1 + S * B) % Q) m) (total (fun j => bif Nat.beq (Nat.mod (Nat.add (many g.at_ (2 ^ s)) (Nat.mul (2 * (Q - 1)) (lane (2 ^ (s + 1)) j (weigh (2 ^ (s + 1)) s g.at_ (2 ^ s))))) Q) 0 then 0 else
      Nat.mul (Nat.mod (Nat.add (many g.at_ (2 ^ s)) (Nat.mul (2 * (Q - 1)) (lane (2 ^ (s + 1)) j (weigh (2 ^ (s + 1)) s g.at_ (2 ^ s))))) Q)
        (forced (mix (List.replicate φs.length 0) ys j).1 fun Λ => allLists (2 ^ a * (Q * Q)) Q (2 ^ a) (fun d => column (2 ^ 27) (2 ^ a * (Q * Q)) a f A (Nat.add d (Nat.mul (2 ^ a) (mix (List.replicate φs.length 0) ys j).2)))
          (ones (2 ^ a * (Q * Q)) a) (specs fs Λ))) (2 ^ s)) : ℕ) : ZMod Q) =
      ((2 ^ (z + s) * ∑ v ∈ event N (zeros fs φs) (ys.map (about φs ψ)) g, weight (Digits.rowsAt B (whole W')) v : ℕ) : ZMod Q) := by
    have cast (v : ℕ) : ((weight (Digits.rowsAt B (whole W')) v : ℕ) : ZMod Q) = weight (Digits.rowsAt ((B : ℕ) : ZMod Q) (whole W')) v := by
      have := Digits.weight_map (Nat.castRingHom (ZMod Q)) (Digits.rowsAt B (whole W')) v
      simpa [Digits.rowsAt, List.map_map, Function.comp_def] using this
    have one' : ∀ j ∈ range (2 ^ s), ((((1 + S * B) % Q) ^ m * (Nat.mod (Nat.add (many g.at_ (2 ^ s)) (Nat.mul (2 * (Q - 1)) (lane (2 ^ (s + 1)) j (weigh (2 ^ (s + 1)) s g.at_ (2 ^ s))))) Q *
        allLists (2 ^ a * (Q * Q)) Q (2 ^ a) (fun d => column (2 ^ 27) (2 ^ a * (Q * Q)) a f A (Nat.add d (Nat.mul (2 ^ a) (mix (List.replicate φs.length 0) ys j).2))) (ones (2 ^ a * (Q * Q)) a)
          (specs fs (mix (List.replicate φs.length 0) ys j).1)) : ℕ) : ZMod Q) = (∑ w ∈ range (2 ^ s), if g.at_ w then sgn (ZMod Q) s j w else 0) *
        ∑ v ∈ range (2 ^ N), (if Factors.read (zeros fs φs) v = 0 then 2 ^ z * signs (ZMod Q) (mix (List.replicate φs.length 0) ys j).1 φs v else 0) * sgn (ZMod Q) ψ.length (mix (List.replicate φs.length 0) ys j).2 (Factors.read ψ v) *
          weight (Digits.rowsAt ((B : ℕ) : ZMod Q) (whole W')) v := fun j hj => by
      obtain ⟨m1, m2⟩ := mix_small (j := j) hys
      rw [← each _ _ m2 (mix_length fun y hy => (hys y hy).1) m1, ← coef_right zero Q0 g.at_ (mem_range.1 hj), ← Nat.cast_mul, Nat.mul_left_comm]
    have point (v : ℕ) : ∑ j ∈ range (2 ^ s), (∑ w ∈ range (2 ^ s), if g.at_ w then sgn (ZMod Q) s j w else 0) *
        ((if Factors.read (zeros fs φs) v = 0 then 2 ^ z * signs (ZMod Q) (mix (List.replicate φs.length 0) ys j).1 φs v else 0) * sgn (ZMod Q) ψ.length (mix (List.replicate φs.length 0) ys j).2 (Factors.read ψ v) *
          weight (Digits.rowsAt ((B : ℕ) : ZMod Q) (whole W')) v) =
        2 ^ (z + s) * if Factors.read (zeros fs φs) v = 0 ∧ g.at_ (Factors.read (ys.map (about φs ψ)) v) = true then weight (Digits.rowsAt ((B : ℕ) : ZMod Q) (whole W')) v else 0 := by
      have lt : Factors.read (ys.map (about φs ψ)) v < 2 ^ s := by have := Factors.read_lt (ys.map (about φs ψ)) v; rwa [List.length_map] at this
      have all := event_sum (R := ZMod Q) 0 s g.at_ (u := Factors.read (ys.map (about φs ψ)) v) (by simpa using lt)
      simp only [pow_zero, range_one, sum_singleton, Nat.zero_add, one_mul, Nat.mod_one, Nat.div_one, true_and] at all
      by_cases hZ : Factors.read (zeros fs φs) v = 0
      · simp only [hZ, if_true, true_and]
        have : ∀ j ∈ range (2 ^ s), (∑ w ∈ range (2 ^ s), if g.at_ w then sgn (ZMod Q) s j w else 0) * (2 ^ z * signs (ZMod Q) (mix (List.replicate φs.length 0) ys j).1 φs v *
            sgn (ZMod Q) ψ.length (mix (List.replicate φs.length 0) ys j).2 (Factors.read ψ v) * weight (Digits.rowsAt ((B : ℕ) : ZMod Q) (whole W')) v) =
            2 ^ z * weight (Digits.rowsAt ((B : ℕ) : ZMod Q) (whole W')) v * ((∑ w ∈ range (2 ^ s), if g.at_ w then sgn (ZMod Q) s j w else 0) * sgn (ZMod Q) s j (Factors.read (ys.map (about φs ψ)) v)) := fun j _ => by
          rw [← sgn_mix (R := ZMod Q) (φs := φs) (ψ := ψ) v j fun y hy => (hys y hy).1]; ring
        rw [sum_congr rfl this, ← mul_sum, all, pow_add]
        split_ifs <;> ring
      · simp [hZ]
    rw [total_eq]
    change ((((1 + S * B) % Q) ^ m * ∑ j ∈ range (2 ^ s), _ : ℕ) : ZMod Q) = _
    simp only [guarded, forced_eq]
    rw [mul_sum, Nat.cast_sum, sum_congr rfl one']
    conv_lhs => simp only [mul_sum]
    rw [sum_comm]
    rw [sum_congr rfl fun v _ => point v, ← mul_sum, event, Finset.sum_filter, Nat.cast_mul, Nat.cast_sum]
    push_cast
    refine congrArg _ (sum_congr rfl fun v _ => ?_)
    split_ifs
    · rw [cast]
    · rfl
  have fullW : ∀ l ∈ W', (l.map (·.2)).sum = S := fun l hl => by
    rcases List.mem_append.1 hl with h | h
    · rw [(List.mem_replicate.1 h).2]; simp
    · exact same.full l h
  exact coefficients_of (E := event N (zeros fs φs) (ys.map (about φs ψ)) g) (c := 2 ^ (z + s)) (by positivity) fullW size pos wide value h
end sound

/-- Conditions that say the same -/
theorem Coefficients.same {U : Shares} {N S M : ℕ} {T T' : List Factors.Test} {Ns : List ℕ} (h : Coefficients U N S M T Ns) (is : Conditions.sameAll T T' = true) : Coefficients U N S M T' Ns := ⟨h.full, h.small, fun k hk => by
  rw [← h.is k hk]; congr 2
  refine Finset.filter_congr fun v _ => ?_
  have := Conditions.sameAll_holds (r := v.testBit) is
  have e : ∀ l : List Factors.Test, (l.all fun a => a.at_ v) = l.all (holdsFor v.testBit) := fun l => by congr 1; funext a; exact at_eq v a
  rw [e, e, this]⟩

/-- **H-neither**: neither all of the conditions `B` hold nor all of `B'`. -/
theorem Coefficients.neither {U : Shares} {N S M : ℕ} {T B B' : List Factors.Test} {Ns Ks Ks' Js Ls : List ℕ} (all : Coefficients U N S M T Ns) (one : Coefficients U N S M (B ++ T) Ks) (two : Coefficients U N S M (B' ++ T) Ks')
    (both : Coefficients U N S M (B ++ (B' ++ T)) Js) (h : ((List.range (M + 1)).all fun k => Ls.getD k 0 + Ks.getD k 0 + Ks'.getD k 0 = Ns.getD k 0 + Js.getD k 0) = true) :
    Coefficients U N S M (.not (.every B) :: .not (.every B') :: T) Ls := ⟨all.full, all.small, fun k hk => by
  have a := congrArg (·.coeff k) (Coefficients.poly_split U N T B')
  have b := congrArg (·.coeff k) (Coefficients.poly_split U N (.not (.every B') :: T) B)
  have c := congrArg (·.coeff k) (Coefficients.poly_split U N (B ++ T) B')
  have e : (range (2 ^ N)).filter (fun v => (B ++ .not (.every B') :: T).all (·.at_ v) = true) = (range (2 ^ N)).filter fun v => (.not (.every B') :: (B ++ T)).all (·.at_ v) = true :=
    Finset.filter_congr fun v _ => by simp only [List.all_cons, List.all_append, Bool.and_left_comm]
  have e' : (range (2 ^ N)).filter (fun v => (B' ++ (B ++ T)).all (·.at_ v) = true) = (range (2 ^ N)).filter fun v => (B ++ (B' ++ T)).all (·.at_ v) = true :=
    Finset.filter_congr fun v _ => by simp only [List.all_append, Bool.and_left_comm]
  rw [e] at b
  rw [e'] at c
  simp only [Polynomial.coeff_add, all.is k hk, one.is k hk, two.is k hk, both.is k hk] at a b c
  simp only [List.all_eq_true, List.mem_range, decide_eq_true_eq] at h
  have := h k (by omega)
  omega⟩

/-- **H-rounds**: the numbers that the kernel has found, one round after the other -/
theorem Coefficients.of_rounds {U V : Shares} {φ φ' ψ ψ' : List (List ℕ)} {φs : List (List (List ℕ))} {S a m places : ℕ} (same : SameRounds U φs ψ (inRound φ φ' ψ' V) S a) {N : ℕ} (small : ∀ l ∈ U, ∀ a ∈ l, a.1 < 2 ^ N)
    {fs : List Bool} {ys : List (List ℕ × ℕ)} {g : Factors.Test} {C : ℕ × ℕ × ℕ} {cls : List (ℕ × ℕ) → ℕ} {b M : ℕ} {Ns : List ℕ} {Js : List Asks} (h : rounds V φ φ' ψ' S a C cls b M Js = true) (which : ⟨m, places, φs, fs, ys, g, Ns⟩ ∈ Js)
    (size : (List.replicate m [(0, S)] ++ U).length = places) {T : List Factors.Test} (is : Conditions.sameAll (asked (zeros fs φs) (ys.map (about φs ψ)) g) T = true) (hψ : ψ'.length = ψ.length := by rfl) :
    Coefficients (List.replicate m [(0, S)] ++ U) N S M T Ns := by
  refine Coefficients.same ⟨fun l hl => ?_, fun l hl => ?_, fun k hk => ?_⟩ is
  · rcases List.mem_append.1 hl with h | h
    · rw [(List.mem_replicate.1 h).2]; simp
    · exact same.full l h
  · rcases List.mem_append.1 hl with h | h
    · rw [(List.mem_replicate.1 h).2]; intro a ha; rw [List.mem_singleton.1 ha]; positivity
    · exact small l h
  · rw [← rounds_right same hψ small size h which k hk]
    congr 2
    refine Finset.filter_congr fun v _ => ?_
    rw [asked, List.all_append, Bool.and_eq_true, read_none]
    simp [through_at, Factors.Test.at_]
end LogicalQ.Noise.Signs
