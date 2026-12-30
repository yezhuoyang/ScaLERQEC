import LerProof.EveryDigits
/-!
# Numbers whose digits are counts

A number `X < E ^ n` with the digits `x₀, x₁, …` stands for the sum `Σ xᵢ · f(i)` of any function `f` (`row`).  A product stands for the sum over pairs, with the
positions added on a circle of length `n` (`row_mul`).  So one product of two large numbers adds up all ways with one more step.  Only one direction is needed:
`Over E n X s` says that the digits of `X` have at least the terms of the sum `s`.
-/
namespace LerProof

private theorem nsum_le_of {l : List Nat} {f g : Nat → Nat} (h : ∀ a ∈ l, f a ≤ g a) : nsum l f ≤ nsum l g := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons a l ih => rw [nsum_cons, nsum_cons]; exact Nat.add_le_add (h a List.mem_cons_self) (ih fun b hb => h b (List.mem_cons_of_mem _ hb))

theorem nsum_add {α : Type} (l : List α) (f g : α → Nat) : nsum l (fun i => f i + g i) = nsum l f + nsum l g := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [nsum_cons, ih]; omega

theorem nsum_one (n p : Nat) (f : Nat → Nat) : (nsum (List.range n) fun i => if i = p then f i else 0) = if p < n then f p else 0 := by
  induction n with
  | zero => rw [if_neg (Nat.not_lt_zero _)]; rfl
  | succ n ih =>
    rw [List.range_succ, nsum_append, ih, nsum_cons, nsum_nil, Nat.add_zero]
    by_cases h : n = p
    · subst h; rw [if_neg (Nat.lt_irrefl _), if_pos rfl, if_pos (Nat.lt_succ_self _), Nat.zero_add]
    · rw [if_neg h, Nat.add_zero]
      by_cases c : p < n
      · rw [if_pos c, if_pos (by omega)]
      · rw [if_neg c, if_neg (by omega)]

/-- One term, at its position. -/
theorem nsum_at (n c p : Nat) (f : Nat → Nat) : (nsum (List.range n) fun i => c * (if p = i then 1 else 0) * f i) = if p < n then c * f p else 0 := by
  rw [← nsum_one n p fun i => c * f i]
  refine nsum_congr fun i _ => ?_
  by_cases h : p = i
  · rw [if_pos h, if_pos h.symm, Nat.mul_one]
  · rw [if_neg h, if_neg fun e => h e.symm, Nat.mul_zero, Nat.zero_mul]

theorem le_nsum {α : Type} {l : List α} {f : α → Nat} {x : α} (hx : x ∈ l) : f x ≤ nsum l f := by
  induction l with
  | nil => cases hx
  | cons y l ih =>
    rw [nsum_cons]
    rcases List.mem_cons.1 hx with rfl | hx
    · omega
    · have := ih hx; omega

section
variable {E n : Nat}

/-- The sum of `f` over the digits of `X`. -/
def row (E n X : Nat) (f : Nat → Nat) : Nat := nsum (List.range n) fun i => dig E X i * f i

/-- The sum of all digits. -/
def bulk (E n X : Nat) : Nat := row E n X fun _ => 1

theorem row_adds (X : Nat) : Adds (row E n X) := adds_dig X n

theorem row_number {X : Nat} (h : X < E ^ n) : row E n X (fun g => E ^ g) = X := (dig_sum n h).symm

theorem row_mono {X : Nat} {f g : Nat → Nat} (h : ∀ i < n, f i ≤ g i) : row E n X f ≤ row E n X g :=
  nsum_le_of fun i hi => Nat.mul_le_mul_left _ (h i (List.mem_range.1 hi))

theorem row_congr {X : Nat} {f g : Nat → Nat} (h : ∀ i < n, f i = g i) : row E n X f = row E n X g :=
  nsum_congr fun i hi => by rw [h i (List.mem_range.1 hi)]

theorem row_one (X : Nat) {p : Nat} (hp : p < n) : (row E n X fun i => if i = p then 1 else 0) = dig E X p := by
  rw [row, nsum_congr (g := fun i => if i = p then dig E X i else 0) fun i _ => by by_cases h : i = p <;> simp [h], nsum_one, if_pos hp]

/-- A sum as the sum over its positions on the circle. -/
theorem Adds.fold {s : (Nat → Nat) → Nat} (h : Adds s) (pos : 0 < n) (f : Nat → Nat) :
    (nsum (List.range n) fun p => (s fun g => if g % n = p then 1 else 0) * f p) = s fun g => f (g % n) := by
  obtain ⟨l, h⟩ := h
  simp only [h]
  clear h
  induction l with
  | nil => simp only [nsum_nil, Nat.zero_mul]; exact nsum_zero fun _ _ => rfl
  | cons x l ih =>
    simp only [nsum_cons, Nat.add_mul]
    rw [← ih, nsum_add, nsum_at, if_pos (Nat.mod_lt _ pos)]

/-! ## The remainder on the circle -/

/-- The digits from `n` on are added to the first ones. -/
def wrap (E n X : Nat) : Nat := X / E ^ n + X % E ^ n

/-- **On a circle**, for positions below `2 n`. -/
theorem Adds.wrap {s : (Nat → Nat) → Nat} (h : Adds s) (few : s (fun _ => 1) + 1 < E) (short : (s fun g => if 2 * n ≤ g then 1 else 0) = 0) :
    LerProof.wrap E n (s fun g => E ^ g) = s fun g => E ^ (g % n) := by
  have E₀ : 0 < E := by omega
  by_cases pos : 0 < n
  · obtain ⟨l, h⟩ := h
    simp only [h] at few short ⊢
    have inside : ∀ x ∈ l, x.1 ≠ 0 → x.2 < 2 * n := by
      clear few h
      induction l with
      | nil => exact nofun
      | cons y l ih =>
        rw [nsum_cons] at short
        intro x hx ne
        rcases List.mem_cons.1 hx with rfl | hx
        · refine Nat.lt_of_not_le fun c => ?_
          rw [if_pos c] at short; omega
        · exact ih (by omega) x hx ne
    have split : (nsum l fun x => x.1 * E ^ x.2) = E ^ n * (nsum l fun x => x.1 * if x.2 < n then 0 else E ^ (x.2 - n)) + nsum l fun x => x.1 * if x.2 < n then E ^ x.2 else 0 := by
      clear few short inside h
      induction l with
      | nil => rfl
      | cons x l ih =>
        simp only [nsum_cons, ih, Nat.mul_add]
        by_cases c : x.2 < n
        · rw [if_pos c, if_pos c]; simp only [Nat.mul_zero]; omega
        · rw [if_neg c, if_neg c, show E ^ x.2 = E ^ n * E ^ (x.2 - n) by rw [← Nat.pow_add]; congr 1; omega, Nat.mul_left_comm x.1]
          simp only [Nat.mul_zero]; omega
    have low : (nsum l fun x => x.1 * if x.2 < n then E ^ x.2 else 0) < E ^ n := by
      have a : (nsum l fun x => x.1 * if x.2 < n then E ^ x.2 else 0) ≤ (nsum l fun x => x.1 * 1) * E ^ (n - 1) := by
        rw [Nat.mul_comm, ← nsum_mul]
        refine Memory.Ways.nsum_le fun x _ => ?_
        rw [Nat.mul_one, Nat.mul_comm]
        refine Nat.mul_le_mul_right _ ?_
        split
        · exact Nat.pow_le_pow_right E₀ (by omega)
        · exact Nat.zero_le _
      refine Nat.lt_of_le_of_lt a ?_
      have : E ^ n = E * E ^ (n - 1) := by rw [← Nat.pow_succ']; congr 1; omega
      rw [this]; exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos E₀)
    rw [LerProof.wrap, split, Nat.mul_add_div (Nat.pow_pos E₀), Nat.div_eq_of_lt low, Nat.mul_add_mod, Nat.mod_eq_of_lt low, Nat.add_zero]
    clear split low few short h
    induction l with
    | nil => rfl
    | cons x l ih =>
      have ih := ih fun y hy => inside y (List.mem_cons_of_mem _ hy)
      have here := inside x List.mem_cons_self
      simp only [nsum_cons]
      rw [← ih]
      by_cases z : x.1 = 0
      · simp only [z, Nat.zero_mul]; omega
      · by_cases c : x.2 < n
        · rw [if_pos c, if_pos c, Nat.mod_eq_of_lt c]; omega
        · rw [if_neg c, if_neg c, show x.2 % n = x.2 - n by rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by have := here z; omega)]]; omega
  · obtain rfl : n = 0 := by omega
    rw [LerProof.wrap, Nat.pow_zero, Nat.div_one, Nat.mod_one, Nat.add_zero]
    simp only [Nat.mod_zero]

theorem row_pairs (X Y : Nat) : (row E n X fun _ => row E n Y fun _ => 1) = bulk E n X * bulk E n Y := by
  have := (row_adds (E := E) (n := n) X).linear (bulk E n Y) fun _ => 1
  rw [Nat.mul_comm (bulk E n X)]
  refine Eq.trans ?_ this
  exact row_congr fun _ _ => (Nat.mul_one _).symm

/-- The product on the circle. -/
def turnMul (E n X Y : Nat) : Nat := wrap E n (X * Y)

/-- **A product adds over all pairs of digits.** -/
theorem row_mul {X Y : Nat} (hX : X < E ^ n) (hY : Y < E ^ n) (few : bulk E n X * bulk E n Y + 1 < E) (f : Nat → Nat) :
    row E n (turnMul E n X Y) f = row E n X fun i => row E n Y fun j => f ((i + j) % n) := by
  have E₀ : 0 < E := by omega
  by_cases pos : 0 < n
  · have adds := (row_adds (E := E) (n := n) X).mul (row_adds (E := E) (n := n) Y)
    have ones := row_pairs (E := E) (n := n) X Y
    have few' : (row E n X fun _ => row E n Y fun _ => 1) + 1 < E := by rw [ones]; exact few
    have number : X * Y = row E n X fun i => row E n Y fun j => E ^ (i + j) := by
      rw [← (row_adds X).product (row_adds Y), row_number hX, row_number hY]
    have short : (row E n X fun i => row E n Y fun j => if 2 * n ≤ i + j then 1 else 0) = 0 := by
      rw [row_congr (g := fun _ => 0) fun i hi => ?_]
      · exact nsum_zero fun _ _ => Nat.mul_zero _
      · rw [row_congr (g := fun _ => 0) fun j hj => if_neg (by omega)]; exact nsum_zero fun _ _ => Nat.mul_zero _
    have whole : turnMul E n X Y = row E n X fun i => row E n Y fun j => E ^ ((i + j) % n) := by
      rw [turnMul, number]; exact adds.wrap few' short
    have digits (p : Nat) : dig E (turnMul E n X Y) p = row E n X fun i => row E n Y fun j => if (i + j) % n = p then 1 else 0 := by
      rw [whole, dig]
      exact (adds.comp (· % n)).digit (Nat.lt_of_succ_lt few') p
    rw [row, nsum_congr fun p _ => by rw [digits p]]
    exact adds.fold pos f
  · obtain rfl : n = 0 := by omega
    rfl

theorem turnMul_lt {X Y : Nat} (hX : X < E ^ n) (hY : Y < E ^ n) (few : bulk E n X * bulk E n Y + 1 < E) (pos : 0 < n) : turnMul E n X Y < E ^ n := by
  have E₀ : 0 < E := by omega
  rw [turnMul, wrap]
  -- the first part is small, because the product is less than the square
  have adds := (row_adds (E := E) (n := n) X).mul (row_adds (E := E) (n := n) Y)
  have ones := row_pairs (E := E) (n := n) X Y
  have number : X * Y = row E n X fun i => row E n Y fun j => E ^ (i + j) := by
    rw [← (row_adds X).product (row_adds Y), row_number hX, row_number hY]
  have short : (row E n X fun i => row E n Y fun j => if 2 * n ≤ i + j then 1 else 0) = 0 := by
    rw [row_congr (g := fun _ => 0) fun i hi => ?_]
    · exact nsum_zero fun _ _ => Nat.mul_zero _
    · rw [row_congr (g := fun _ => 0) fun j hj => if_neg (by omega)]; exact nsum_zero fun _ _ => Nat.mul_zero _
  have := adds.wrap (n := n) (by rw [ones]; exact few) short
  rw [← number, wrap] at this
  rw [this]
  have a : (row E n X fun i => row E n Y fun j => E ^ ((i + j) % n)) ≤ (bulk E n X * bulk E n Y) * E ^ (n - 1) := by
    rw [← ones, Nat.mul_comm]
    have := adds.linear (E ^ (n - 1)) fun _ => 1
    simp only [Nat.mul_one] at this
    rw [← this]
    exact adds.mono (f := fun g => E ^ (g % n)) (g := fun _ => E ^ (n - 1)) fun g => Nat.pow_le_pow_right E₀ (by have := Nat.mod_lt g pos; omega)
  refine Nat.lt_of_le_of_lt a ?_
  have : E ^ n = E * E ^ (n - 1) := by rw [← Nat.pow_succ']; congr 1; omega
  rw [this]; exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos E₀)

theorem bulk_mul {X Y : Nat} (hX : X < E ^ n) (hY : Y < E ^ n) (few : bulk E n X * bulk E n Y + 1 < E) : bulk E n (turnMul E n X Y) = bulk E n X * bulk E n Y := by
  rw [bulk, row_mul hX hY few, row_pairs]

theorem bulk_le {X c : Nat} (h : ∀ i, dig E X i ≤ c) : bulk E n X ≤ n * c := by
  unfold bulk row
  induction n with
  | zero => exact Nat.zero_le _
  | succ n ih => rw [List.range_succ, nsum_append, nsum_cons, nsum_nil, Nat.succ_mul, Nat.mul_one]; have := h n; omega

/-- **The sum of the digits**, if it is known not to be too large. -/
theorem bulk_mod {X : Nat} (h : X < E ^ n) (few : bulk E n X + 1 < E) : X % (E - 1) = bulk E n X := by
  have := (row_adds (E := E) (n := n) X).all few
  rwa [row_number h] at this

/-! ## At least these terms -/

/-- **The digits of `X` have at least the terms of the sum `s`.** -/
def Over (E n X : Nat) (s : (Nat → Nat) → Nat) : Prop := X < E ^ n ∧ ∀ f, s f ≤ row E n X f

theorem Over.digit {X : Nat} {s : (Nat → Nat) → Nat} (h : Over E n X s) {p : Nat} (hp : p < n) : (s fun g => if g = p then 1 else 0) ≤ dig E X p :=
  row_one X hp ▸ h.2 _

theorem Over.refl {X : Nat} (h : X < E ^ n) : Over E n X (row E n X) := ⟨h, fun _ => Nat.le_refl _⟩

theorem Over.mul {X Y : Nat} {s s' : (Nat → Nat) → Nat} (hX : Over E n X s) (hY : Over E n Y s') (few : bulk E n X * bulk E n Y + 1 < E) (pos : 0 < n)
    (mono : ∀ f g : Nat → Nat, (∀ i, f i ≤ g i) → s f ≤ s g) : Over E n (turnMul E n X Y) fun f => s fun i => s' fun j => f ((i + j) % n) := by
  refine ⟨turnMul_lt hX.1 hY.1 few pos, fun f => ?_⟩
  rw [row_mul hX.1 hY.1 few]
  exact Nat.le_trans (mono _ _ fun i => hY.2 _) (hX.2 _)

/-- A number that is such a sum. -/
theorem Over.of_sum {s : (Nat → Nat) → Nat} (h : Adds s) (few : s (fun _ => 1) < E) (short : (s fun g => if n ≤ g then 1 else 0) = 0) (lt : (s fun g => E ^ g) < E ^ n) :
    Over E n (s fun g => E ^ g) s := by
  refine ⟨lt, fun f => ?_⟩
  by_cases pos : 0 < n
  · rw [row, nsum_congr (g := fun p => (s fun g => if g = p then 1 else 0) * f p) fun p _ => by rw [dig, h.digit few p]]
    obtain ⟨l, h⟩ := h
    simp only [h] at short ⊢
    clear h few lt
    induction l with
    | nil => exact Nat.zero_le _
    | cons x l ih =>
      rw [nsum_cons] at short
      have ih := ih (by omega)
      simp only [nsum_cons, Nat.add_mul]
      rw [nsum_add, nsum_at]
      refine Nat.add_le_add ?_ ih
      split
      · exact Nat.le_refl _
      · next c => rw [if_pos (by omega)] at short; rw [show x.1 = 0 by omega, Nat.zero_mul]; exact Nat.zero_le _
  · obtain rfl : n = 0 := by omega
    have : s f ≤ s (fun g => f g * if 0 ≤ g then 1 else 0) := h.mono fun g => by simp
    obtain ⟨l, h⟩ := h
    simp only [h] at short ⊢
    refine Nat.le_trans (Nat.le_of_eq (nsum_zero fun x hx => ?_)) (Nat.zero_le _)
    have : x.1 * (if 0 ≤ x.2 then 1 else 0) ≤ nsum l fun x => x.1 * if 0 ≤ x.2 then 1 else 0 := le_nsum (f := fun x => x.1 * if 0 ≤ x.2 then 1 else 0) hx
    rw [short] at this; simp at this; rw [this, Nat.zero_mul]
end
end LerProof
