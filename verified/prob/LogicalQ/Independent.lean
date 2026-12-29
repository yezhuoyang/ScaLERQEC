import LogicalQ.Together
import LogicalQ.SetNoise
/-!
# Errors at one place, as if they were independent

At most one of the errors of a place happens: for a gate with noise, one of 15.  A decoder sees only what they flip.  If they flip `a`, `b` or `a ⊕ b`, each with the
probability `s`, then this has the same law as three independent errors, each with the probability `q` with `q·(1 − q) = s` (`flipLaw_apart`).  And independent errors that flip the
same are one error (`flipLaw_gather`).  So noise at operations becomes a list of different effects, each with its own probability (`flipLaw_effects`), and all rules for independent
places can be used.

The probability of an effect `v` is no simple number.  It is between `m·u − (m·u)²` and `m·u·(1 + w·u)`, where `m` is the sum of the shares of all errors that flip `v`.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise

/-! ## The law of independent errors -/

/-- How likely it is that independent errors flip together just `v`. -/
noncomputable def flipLaw : List (ℕ × ℝ) → ℕ → ℝ
  | [], v => if v = 0 then 1 else 0
  | x :: S, v => (1 - x.2) * flipLaw S v + x.2 * flipLaw S (v ^^^ x.1)

theorem flipLaw_single : ∀ (S : List (ℕ × ℝ)) (v : ℕ), weight (rowsFor (S.map ([·]))) v = flipLaw S v
  | [], v => rfl
  | x :: S, v => by
    show (1 - ([x].map (·.2)).sum) * weight (rowsFor (S.map ([·]))) v + ([x].map fun y => y.2 * weight (rowsFor (S.map ([·]))) (v ^^^ y.1)).sum = _
    rw [flipLaw, ← flipLaw_single S v, ← flipLaw_single S (v ^^^ x.1)]
    simp

theorem flipLaw_cons {S S' : List (ℕ × ℝ)} (h : flipLaw S = flipLaw S') (x : ℕ × ℝ) : flipLaw (x :: S) = flipLaw (x :: S') := by funext v; rw [flipLaw, flipLaw, h]

theorem flipLaw_perm {S S' : List (ℕ × ℝ)} (h : S.Perm S') : flipLaw S = flipLaw S' := by
  induction h with
  | nil => rfl
  | cons x _ ih => exact flipLaw_cons ih x
  | swap x y S =>
    funext v
    simp only [flipLaw]
    rw [Nat.xor_assoc, Nat.xor_assoc, Nat.xor_comm x.1 y.1]
    ring
  | trans _ _ h1 h2 => exact h1.trans h2

/-- One of two independent errors happens, and not both. -/
noncomputable def either (a b : ℝ) : ℝ := a * (1 - b) + (1 - a) * b

/-- Two errors that flip the same. -/
theorem flipLaw_same (v : ℕ) (a b : ℝ) (S : List (ℕ × ℝ)) : flipLaw ((v, a) :: (v, b) :: S) = flipLaw ((v, either a b) :: S) := by
  funext w
  simp only [flipLaw, either]
  rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
  ring

theorem flipLaw_never (v : ℕ) (S : List (ℕ × ℝ)) : flipLaw ((v, 0) :: S) = flipLaw S := by funext w; simp [flipLaw]

/-- An odd number of these independent errors happens. -/
noncomputable def unpaired : List ℝ → ℝ
  | [] => 0
  | a :: l => either a (unpaired l)

theorem flipLaw_unpaired (v : ℕ) (S : List (ℕ × ℝ)) : ∀ l : List ℝ, flipLaw (l.map (fun q => (v, q)) ++ S) = flipLaw ((v, unpaired l) :: S)
  | [] => (flipLaw_never v S).symm
  | a :: l => by
    rw [List.map_cons, List.cons_append, flipLaw_cons (flipLaw_unpaired v S l) (v, a), flipLaw_same]; rfl

/-- The probabilities of the errors that flip `v`. -/
noncomputable def chancesOf (S : List (ℕ × ℝ)) (v : ℕ) : List ℝ := (S.filter fun x => x.1 = v).map (·.2)

/-- **Errors that flip the same are one error.** -/
theorem flipLaw_gather : ∀ {V : List ℕ} {S : List (ℕ × ℝ)}, V.Nodup → (∀ x ∈ S, x.1 ∈ V) → flipLaw S = flipLaw (V.map fun v => (v, unpaired (chancesOf S v)))
  | [], S, _, all => by
    cases S with
    | nil => rfl
    | cons x S => exact absurd (all x (by simp)) (by simp)
  | v :: V, S, once, all => by
    obtain ⟨new, once⟩ := List.nodup_cons.1 once
    have ih := flipLaw_gather (S := S.filter fun x => ¬ x.1 = v) once fun x hx => by
      obtain ⟨h1, h2⟩ := List.mem_filter.1 hx
      exact (List.mem_cons.1 (all x h1)).resolve_left (by simpa using h2)
    have rest : ∀ w ∈ V, chancesOf (S.filter fun x => ¬ x.1 = v) w = chancesOf S w := fun w hw => by
      have ne : w ≠ v := fun e => new (e ▸ hw)
      rw [chancesOf, chancesOf, List.filter_filter]
      congr 1
      refine List.filter_congr fun x _ => ?_
      by_cases e : x.1 = w
      · simp [e, ne]
      · simp [e]
    have parts : (S.filter fun x => x.1 = v) = (chancesOf S v).map fun q => (v, q) := by
      rw [chancesOf, List.map_map]
      conv_lhs => rw [← List.map_id (S.filter fun x => x.1 = v)]
      refine List.map_congr_left fun x hx => ?_
      have := (List.mem_filter.1 hx).2
      simp only [decide_eq_true_eq] at this
      exact Prod.ext this rfl
    have perm := (List.filter_append_perm (fun x : ℕ × ℝ => decide (x.1 = v)) S).symm
    rw [flipLaw_perm perm, parts, flipLaw_unpaired, List.map_cons]
    refine flipLaw_cons ?_ _
    have e : (S.filter fun x => !decide (x.1 = v)) = S.filter fun x => ¬ x.1 = v := List.filter_congr fun x _ => by simp
    rw [e, ih]
    exact congrArg flipLaw (List.map_congr_left fun w hw => by rw [rest w hw])

/-! ## Errors that exclude each other -/

/-- **Three errors, of which at most one happens**, have the same law as three independent ones, if each of them flips what the other two flip together. -/
theorem flipLaw_apart {a b c : ℕ} (sum : a ^^^ b = c) {q s : ℝ} (h : q * (1 - q) = s) (f : ℕ → ℝ) (v : ℕ) :
    let step (x : ℕ) (f : ℕ → ℝ) (v : ℕ) := (1 - q) * f v + q * f (v ^^^ x)
    (1 - 3 * s) * f v + (s * f (v ^^^ a) + (s * f (v ^^^ b) + s * f (v ^^^ c))) = step a (step b (step c f)) v := by
  subst sum h
  intro step
  have e1 : v ^^^ a ^^^ b = v ^^^ (a ^^^ b) := Nat.xor_assoc ..
  have e2 : v ^^^ a ^^^ (a ^^^ b) = v ^^^ b := by rw [Nat.xor_assoc, ← Nat.xor_assoc a a b, Nat.xor_self, Nat.zero_xor]
  have e3 : v ^^^ b ^^^ (a ^^^ b) = v ^^^ a := by rw [Nat.xor_assoc, Nat.xor_comm a b, ← Nat.xor_assoc b b a, Nat.xor_self, Nat.zero_xor]
  have e4 : v ^^^ (a ^^^ b) ^^^ (a ^^^ b) = v := by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
  simp only [step, e1, e2, e3, e4]
  ring

/-- The probability `q ≤ 1/2` with `q·(1 − q) = s`. -/
noncomputable def root (s : ℝ) : ℝ := (1 - √(1 - 4 * s)) / 2

theorem root_mul {s : ℝ} (h : 4 * s ≤ 1) : root s * (1 - root s) = s := by
  have := Real.mul_self_sqrt (show 0 ≤ 1 - 4 * s by linarith)
  rw [root]; nlinarith

theorem root_bounds {s : ℝ} (h0 : 0 ≤ s) (h : 4 * s ≤ 1) : s ≤ root s ∧ root s ≤ 1 / 2 ∧ root s ≤ s * (1 + 4 * s) := by
  have pos : 0 ≤ √(1 - 4 * s) := Real.sqrt_nonneg _
  have one : √(1 - 4 * s) ≤ 1 := Real.sqrt_le_iff.2 ⟨by norm_num, by linarith⟩
  have q0 : 0 ≤ root s := by rw [root]; linarith
  have q1 : root s ≤ 1 / 2 := by rw [root]; linarith
  have e := root_mul h
  have two : root s ≤ 2 * s := by nlinarith
  exact ⟨by nlinarith, q1, by nlinarith⟩

/-- The errors of a place with the share `k`, as independent errors. -/
noncomputable def parted (u : ℝ) : List ℕ → ℕ → List (ℕ × ℝ)
  | [v], k => [(v, k * u)]
  | l, k => l.map fun v => (v, root (k * u))

/-- Places with one error, or with three, each of which flips what the others flip together. -/
def threes : List ℕ → Bool
  | [_] => true
  | [a, b, c] => Nat.beq (Nat.xor a b) c
  | _ => false

theorem flipLaw_parted {u : ℝ} (h0 : 0 ≤ u) : ∀ {U : List (List ℕ)} {k : List ℕ}, (∀ l ∈ U, threes l = true) → (∀ x ∈ k, 4 * (x * u) ≤ 1) →
    weight (rowsFor (shared u U k)) = flipLaw ((List.zipWith (parted u) U k).flatten)
  | [], k, _, _ => by funext v; simp [shared, rowsFor, weight, flipLaw]
  | l :: U, [], _, _ => by funext v; simp [shared, rowsFor, weight, flipLaw]
  | l :: U, k :: K, fits, small => by
    have ih := flipLaw_parted h0 (U := U) (k := K) (fun l hl => fits l (List.mem_cons_of_mem _ hl)) fun x hx => small x (List.mem_cons_of_mem _ hx)
    have fit := fits l (by simp)
    have hk := small k (by simp)
    funext v
    show (1 - ((l.map fun v => (v, (k : ℝ) * u)).map (·.2)).sum) * weight (rowsFor (shared u U K)) v +
      ((l.map fun v => (v, (k : ℝ) * u)).map fun x => x.2 * weight (rowsFor (shared u U K)) (v ^^^ x.1)).sum = _
    rw [ih, List.zipWith_cons_cons, List.flatten_cons]
    match l, fit with
    | [a], _ => simp [parted, flipLaw]
    | [a, b, c], fit =>
      have sum : a ^^^ b = c := Nat.eq_of_beq_eq_true fit
      have := flipLaw_apart sum (root_mul hk) (flipLaw (List.zipWith (parted u) U K).flatten) v
      simp only [parted, List.map_cons, List.map_nil, List.cons_append, List.nil_append, flipLaw, List.sum_cons, List.sum_nil, add_zero]
      refine Eq.trans ?_ this
      ring

/-! ## How likely an effect is -/

theorem unpaired_bounds : ∀ {l : List ℝ}, (∀ q ∈ l, 0 ≤ q ∧ q ≤ 1 / 2) → 0 ≤ unpaired l ∧ unpaired l ≤ 1 / 2 ∧ unpaired l ≤ l.sum
  | [], _ => by simp [unpaired]
  | a :: l, h => by
    obtain ⟨h0, h1, h2⟩ := unpaired_bounds (l := l) fun q hq => h q (List.mem_cons_of_mem _ hq)
    obtain ⟨a0, a1⟩ := h a (by simp)
    rw [unpaired, either, List.sum_cons]
    exact ⟨by nlinarith, by nlinarith, by nlinarith⟩

/-- The same with a lower end, from numbers `x ≤ q`. -/
theorem unpaired_least {α : Type*} {f g : α → ℝ} : ∀ {l : List α}, (∀ a ∈ l, 0 ≤ g a ∧ g a ≤ f a ∧ f a ≤ 1 / 2) → (l.map g).sum - (l.map g).sum ^ 2 ≤ unpaired (l.map f)
  | [], _ => by simp [unpaired]
  | a :: l, h => by
    have ih := unpaired_least (l := l) fun q hq => h q (List.mem_cons_of_mem _ hq)
    obtain ⟨a0, a1, a2⟩ := h a (by simp)
    obtain ⟨h0, h1, -⟩ := unpaired_bounds (l := l.map f) fun q hq => by
      obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hq
      have := h b (List.mem_cons_of_mem _ hb)
      exact ⟨this.1.trans this.2.1, this.2.2⟩
    have s0 : 0 ≤ (l.map g).sum := List.sum_nonneg fun x hx => by
      obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hx; exact (h b (List.mem_cons_of_mem _ hb)).1
    rw [List.map_cons, List.map_cons, unpaired, either, List.sum_cons]
    generalize unpaired (l.map f) = t at *
    generalize (l.map g).sum = s at *
    -- first `g a` in the place of `f a`, then the lower end of `t`
    have h3 : g a * (1 - t) + (1 - g a) * t ≤ f a * (1 - t) + (1 - f a) * t := by nlinarith
    have h4 : g a + (s - s ^ 2) * (1 - 2 * g a) ≤ g a * (1 - t) + (1 - g a) * t := by nlinarith
    nlinarith [mul_nonneg a0 (sq_nonneg s), sq_nonneg (g a)]
end LogicalQ.Noise
