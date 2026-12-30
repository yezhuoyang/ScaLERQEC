import LerProof.EveryNumbers
import LerProof.EveryStraight
/-!
# The sum over all skeletons, as the kernel computes it

`HasPairs.straight` asks for two sums over all words and all ways, of products over the pieces of a way.  The ways with the same places between their
pieces are counted together: `mass` goes on by a level, either in the same piece or, at one of the places, in a new one.

* Places are pairs of a level and a number `< A`.
* `mass_words`: `mass` is that sum, or a limit for it, whatever a piece counts (`ψ`), and with any function `f` of the number of letters `true`.
* With `f g = y ^ g` it is a polynomial in `y`, computed for one large `y`; `Adds.at_` reads the coefficient off that number.
* `run`, `tables`, `number`: the same with one number for the counts at all places of a level, `Σ n j · B ^ j`.
-/
namespace LerProof.Memory.Ways

section
variable {α : Type}

private theorem pull (l : List α) (a : Rat) (g h : α → Rat) (e : ∀ π, g π = a * h π) : rsum l g = a * rsum l h := by
  rw [show g = fun π => a * h π from funext e, rsum_mul]

theorem nsum_add (l : List α) (f g : α → Nat) : nsum l (fun a => f a + g a) = nsum l f + nsum l g := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [nsum_cons, ih]; omega

theorem nsum_filter (l : List α) (p : α → Bool) (f : α → Nat) : nsum (l.filter p) f = nsum l fun a => if p a then f a else 0 := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.filter_cons, nsum_cons, ← ih]; split <;> simp

theorem nsum_comm {β : Type} (l : List α) (k : List β) (f : α → β → Nat) :
    nsum l (fun a => nsum k fun b => f a b) = nsum k fun b => nsum l fun a => f a b := by
  induction l with
  | nil => exact (nsum_zero fun _ _ => rfl).symm
  | cons a l ih => rw [nsum_cons, ih, ← nsum_add]; rfl

theorem nsum_le {l : List α} {f g : α → Nat} (h : ∀ a ∈ l, f a ≤ g a) : nsum l f ≤ nsum l g := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons a l ih => rw [nsum_cons, nsum_cons]; exact Nat.add_le_add (h a (.head _)) (ih fun b hb => h b (.tail _ hb))

theorem le_nsum {l : List α} {a : α} (ha : a ∈ l) (f : α → Nat) : f a ≤ nsum l f := by
  induction l with
  | nil => cases ha
  | cons b l ih =>
    rw [nsum_cons]
    rcases List.mem_cons.1 ha with rfl | ha
    · omega
    · have := ih ha; omega

/-- One number of the range. -/
theorem nsum_one {A a : Nat} (h : a < A) (g : Nat → Nat) : nsum (List.range A) (fun j => if a = j then g j else 0) = g a := by
  induction A with
  | zero => omega
  | succ A ih =>
    rw [List.range_succ, nsum_append, nsum_cons, nsum_nil, Nat.add_zero]
    by_cases same : a = A
    · subst same
      rw [if_pos rfl, nsum_zero fun j hj => if_neg (by have := List.mem_range.1 hj; omega), Nat.zero_add]
    · rw [if_neg same, ih (by omega), Nat.add_zero]

theorem rsum_one {A a : Nat} (h : a < A) (g : Nat → Rat) : rsum (List.range A) (fun j => if a = j then g j else 0) = g a := by
  induction A with
  | zero => omega
  | succ A ih =>
    rw [List.range_succ, rsum_append, rsum_cons, rsum_nil, Rat.add_zero]
    by_cases same : a = A
    · subst same
      rw [if_pos rfl, rsum_congr (g := fun _ => 0) fun j hj => if_neg (by have := List.mem_range.1 hj; omega), rsum_zero, Rat.zero_add]
    · rw [if_neg same, ih (by omega), Rat.add_zero]
end

/-! ## The sum -/

/-- A place: its level, and its number in this level. -/
abbrev Spot := Nat × Nat

/-- **All ways to go on**, from a piece with the letter `b` that began `m` levels before, where `n` and `t` are as in `pieces`.  A piece counts `ψ`, and
`f` is applied to the number of letters `true`, of which there are `c` in the pieces before. -/
def mass (ψ : Bool → Nat → Nat → Nat) (f : Nat → Nat) (A : Nat) : List (List (Rung Spot)) → Nat → Bool → Nat → Nat → (Spot → Nat) → Nat → Nat
  | [], _, b, c, m, _, t => ψ b m t * f (c + bif b then m else 0)
  | L :: Ls, i, b, c, m, n, _ => mass ψ f A Ls (i + 1) b c (m + 1) (push L n) (total L n) +
      nsum (List.range A) fun j => ψ b m (n (i, j)) *
        mass ψ f A Ls (i + 1) (!b) (c + bif b then m else 0) 1 (push L (only (i, j))) (total L (only (i, j)))

/-- The flips of the levels `i`, `i + 1`, …: their places have numbers `< A`, and rates of at most `G` leave one place. -/
def Fine (A G : Nat) : List (List (Rung Spot)) → Nat → Prop
  | [], _ => True
  | L :: Ls, i => ((∀ e ∈ L, (e.2.1.1 = i ∧ e.2.1.2 < A) ∧ e.2.2.1 = i + 1 ∧ e.2.2.2 < A) ∧
      ∀ j < A, nsum (L.filter fun e => e.2.1.2 = j) (·.1) ≤ G) ∧ Fine A G Ls (i + 1)

section
variable {A G i : Nat} {φ : Piece → Rat}

private theorem letter (w : List Bool) : (true :: w).count true = w.count true + 1 ∧ (true :: w).count false = w.count false ∧
    (false :: w).count true = w.count true ∧ (false :: w).count false = w.count false + 1 := by simp

theorem over_same (L : List (Rung Spot)) (Ls : List (List (Rung Spot))) (w : List Bool) (b : Bool) (m : Nat) (n : Spot → Nat) (t : Nat) :
    over (L :: Ls) n t (fun π => worth π * weigh φ (pieces (L :: Ls) (b :: w) b m n t π)) =
      over Ls (push L n) (total L n) fun π => worth π * weigh φ (pieces Ls w b (m + 1) (push L n) (total L n) π) := by
  rw [← over_push, over]
  refine rsum_congr fun e _ => congrArg _ (pull _ _ _ _ fun π => ?_)
  simp only [worth, List.foldr_cons, pieces, List.headD_cons, if_true, List.tail_cons]
  exact Rat.mul_assoc _ _ _

theorem over_other {L : List (Rung Spot)} (Ls : List (List (Rung Spot))) (here : ∀ e ∈ L, e.2.1.1 = i ∧ e.2.1.2 < A) (w : List Bool) (b : Bool)
    (m : Nat) (n : Spot → Nat) (t : Nat) :
    over (L :: Ls) n t (fun π => worth π * weigh φ (pieces (L :: Ls) ((!b) :: w) b m n t π)) =
      rsum (List.range A) fun j => (n (i, j) * φ (b, m, n (i, j)) : Rat) * over Ls (push L (only (i, j))) (total L (only (i, j)))
        fun π => worth π * weigh φ (pieces Ls w (!b) 1 (push L (only (i, j))) (total L (only (i, j))) π) := by
  let g (j : Nat) (e : Rung Spot) : Rat := e.1 * rsum (trails Ls (some e.2.2)) fun π =>
    worth π * weigh φ (pieces Ls w (!b) 1 (push L (only (i, j))) (total L (only (i, j))) π)
  have back (j : Nat) : (n (i, j) * φ (b, m, n (i, j)) : Rat) * over Ls (push L (only (i, j))) (total L (only (i, j)))
      (fun π => worth π * weigh φ (pieces Ls w (!b) 1 (push L (only (i, j))) (total L (only (i, j))) π)) =
      rsum L fun e => (n (i, j) * φ (b, m, n (i, j)) : Rat) * (only (i, j) e.2.1 * g j e) := by rw [← over_push, ← rsum_mul]
  rw [funext back, rsum_comm, over]
  refine rsum_congr fun e he => ?_
  obtain ⟨level, small⟩ := here e he
  have same : (i, e.2.1.2) = e.2.1 := Prod.ext level.symm rfl
  have pick : (fun j => (n (i, j) * φ (b, m, n (i, j)) : Rat) * (only (i, j) e.2.1 * g j e)) =
      fun j => if e.2.1.2 = j then (n (i, j) * φ (b, m, n (i, j)) : Rat) * g j e else 0 := by
    funext j
    by_cases h : e.2.1.2 = j
    · subst h
      rw [if_pos rfl, only, if_pos same.symm]
      exact congrArg _ (Rat.one_mul _)
    · rw [if_neg h, only, if_neg fun h' => h (congrArg Prod.snd h')]
      show _ * ((0 : Rat) * _) = 0
      rw [Rat.zero_mul, Rat.mul_zero]
  rw [pick, rsum_one small fun j => (n (i, j) * φ (b, m, n (i, j)) : Rat) * g j e, same, Rat.mul_assoc]
  refine congrArg _ ?_
  simp only [g, same]
  rw [← Rat.mul_assoc]
  refine pull _ _ _ _ fun π => ?_
  cases b <;> simp only [worth, List.foldr_cons, pieces, List.headD_cons, Bool.not_true, Bool.not_false, Bool.false_eq_true, Bool.true_eq_false,
    if_false, List.tail_cons, weigh] <;> grind

/-- **`mass` is the sum over all words and all ways**, or a limit for it: `R` is `=`, `≤` or `≥`. -/
theorem mass_words {R : Rat → Rat → Prop} (refl : ∀ a, R a a) (trans : ∀ {a b c}, R a b → R b c → R a c)
    (add : ∀ {a b c e}, R a b → R c e → R (a + c) (b + e)) (mul : ∀ {a b c}, 0 ≤ c → R a b → R (c * a) (c * b))
    (φ₀ : ∀ a, 0 ≤ φ a) {z : Nat} {ψ : Bool → Nat → Nat → Nat}
    (counts : ∀ b m (n : Nat), R ((n : Rat) * φ (b, m, n) * (z : Rat) ^ (bif b then 0 else m)) (ψ b m n : Nat)) (f : Nat → Nat) (Ls : List (List (Rung Spot))) :
    ∀ i b c m n t, Fine A G Ls i → R (rsum (allWords Ls.length) fun w => over Ls n t (fun π => worth π * weigh φ (pieces Ls w b m n t π)) *
      ((z : Rat) ^ (w.count false + bif b then 0 else m) * f (c + (bif b then m else 0) + w.count true))) (mass ψ f A Ls i b c m n t : Nat) := by
  induction Ls with
  | nil =>
    intro i b c m n t _
    have h := mul (Rat.natCast_nonneg (a := f (c + bif b then m else 0))) (counts b m t)
    simp only [List.length_nil, allWords, rsum_cons, rsum_nil, over, pieces, weigh, List.foldr_cons, List.foldr_nil, worth, List.count_nil,
      Nat.zero_add, Nat.add_zero, Rat.add_zero, mass, Rat.natCast_mul]
    rw [Rat.mul_comm (ψ b m t : Rat)]
    refine Eq.mpr (congrArg (R · _) ?_) h
    grind
  | cons L Ls ih =>
    intro i b c m n t fine
    obtain ⟨⟨here, _⟩, fine⟩ := fine
    let side (b' : Bool) : Rat := rsum (allWords Ls.length) fun w =>
      over (L :: Ls) n t (fun π => worth π * weigh φ (pieces (L :: Ls) (b' :: w) b m n t π)) *
        ((z : Rat) ^ ((b' :: w).count false + bif b then 0 else m) * f (c + (bif b then m else 0) + (b' :: w).count true))
    have both : rsum (allWords (L :: Ls).length) (fun w => over (L :: Ls) n t (fun π => worth π * weigh φ (pieces (L :: Ls) w b m n t π)) *
        ((z : Rat) ^ (w.count false + bif b then 0 else m) * f (c + (bif b then m else 0) + w.count true))) = side b + side (!b) := by
      rw [List.length_cons, allWords, rsum_append, rsum_map, rsum_map]
      cases b
      · exact Rat.add_comm _ _
      · rfl
    rw [both, mass, Rat.natCast_add, nsum_cast]
    refine add (Eq.mpr (congrArg (R · _) ?_) (ih (i + 1) b c (m + 1) (push L n) (total L n) fine)) ?_
    · refine rsum_congr fun w _ => ?_
      rw [over_same]
      obtain ⟨tt, tf, ft, ff⟩ := letter w
      refine congrArg _ (congr (congrArg _ (congrArg ((z : Rat) ^ ·) ?_)) (congrArg (fun u => ((f u : Nat) : Rat)) ?_)) <;>
        cases b <;> simp only [cond_true, cond_false, tt, tf, ft, ff] <;> omega
    · let more (j : Nat) : Rat := rsum (allWords Ls.length) fun w =>
        over Ls (push L (only (i, j))) (total L (only (i, j))) (fun π => worth π * weigh φ (pieces Ls w (!b) 1 (push L (only (i, j))) (total L (only (i, j))) π)) *
          ((z : Rat) ^ (w.count false + bif !b then 0 else 1) * f ((c + bif b then m else 0) + (bif !b then 1 else 0) + w.count true))
      have split : side (!b) = rsum (List.range A) fun j => (n (i, j) * φ (b, m, n (i, j)) * (z : Rat) ^ (bif b then 0 else m) : Rat) * more j := by
        simp only [side, more]
        rw [funext fun j => (rsum_mul (allWords Ls.length) _ _).symm, rsum_comm]
        refine rsum_congr fun w _ => ?_
        rw [over_other Ls (fun e he => (here e he).1), Rat.mul_comm, ← rsum_mul]
        refine rsum_congr fun j _ => ?_
        obtain ⟨tt, tf, ft, ff⟩ := letter w
        cases b <;> simp only [cond_true, cond_false, tt, tf, ft, ff, Bool.not_true, Bool.not_false, Nat.add_zero, Rat.pow_zero, pow_add, Nat.add_assoc,
          Nat.add_comm 1] <;> grind
      have sums (l : List Nat) {g h : Nat → Rat} (each : ∀ j, R (g j) (h j)) : R (rsum l g) (rsum l h) := by
        induction l with
        | nil => exact refl _
        | cons a l ih => exact add (each a) ih
      rw [split]
      refine sums _ fun j => ?_
      rw [Rat.natCast_mul]
      have weight : (0 : Rat) ≤ n (i, j) * φ (b, m, n (i, j)) * (z : Rat) ^ (bif b then 0 else m) :=
        Rat.mul_nonneg (Rat.mul_nonneg Rat.natCast_nonneg (φ₀ _)) (Rat.pow_nonneg Rat.natCast_nonneg)
      refine trans (mul weight (ih (i + 1) (!b) (c + bif b then m else 0) 1 _ _ fine)) ?_
      rw [Rat.mul_comm, Rat.mul_comm (ψ b m (n (i, j)) : Rat)]
      exact mul Rat.natCast_nonneg (counts b m _)

/-- The two sums of `mass`, for ways from the near side. -/
def masses (ψ : Bool → Nat → Nat → Nat) (f : Nat → Nat) (A : Nat) (L : List (Rung Spot)) (Ls : List (List (Rung Spot))) : Nat :=
  mass ψ f A Ls 1 true 0 1 (push L fun _ => 1) (total L fun _ => 1) + mass ψ f A Ls 1 false 0 1 (push L fun _ => 1) (total L fun _ => 1)

/-- The same for the words with `k` letters `true`, from the near side. -/
theorem masses_words {R : Rat → Rat → Prop} (refl : ∀ a, R a a) (trans : ∀ {a b c}, R a b → R b c → R a c)
    (add : ∀ {a b c e}, R a b → R c e → R (a + c) (b + e)) (mul : ∀ {a b c}, 0 ≤ c → R a b → R (c * a) (c * b))
    (φ₀ : ∀ a, 0 ≤ φ a) {z : Nat} {ψ : Bool → Nat → Nat → Nat}
    (counts : ∀ b m (n : Nat), R ((n : Rat) * φ (b, m, n) * (z : Rat) ^ (bif b then 0 else m)) (ψ b m n : Nat)) (k : Nat) {L : List (Rung Spot)}
    {Ls : List (List (Rung Spot))} (fine : Fine A G Ls 1) :
    R ((z : Rat) ^ (Ls.length + 1 - k) * rsum (words (Ls.length + 1) k) fun w => rsum (trails (L :: Ls) none) fun π => worth π * weigh φ (cut (L :: Ls) w π))
      (masses ψ (fun g => if g = k then 1 else 0) A L Ls : Nat) := by
  let f : Nat → Nat := fun g => if g = k then 1 else 0
  have all : leaving L none = L := List.filter_eq_self.2 fun _ _ => rfl
  have one (b : Bool) := mass_words (A := A) (G := G) refl trans add mul φ₀ counts f Ls 1 b 0 1 (push L fun _ => 1) (total L fun _ => 1) fine
  have start (b : Bool) (w : List Bool) : rsum (trails (L :: Ls) none) (fun π => worth π * weigh φ (cut (L :: Ls) (b :: w) π)) =
      over Ls (push L fun _ => 1) (total L fun _ => 1) fun π => worth π * weigh φ (pieces Ls w b 1 (push L fun _ => 1) (total L fun _ => 1) π) := by
    rw [trails_cons, all, ← over_push]
    refine rsum_congr fun e _ => ?_
    refine Eq.trans (pull _ _ _ _ fun π => ?_) (Rat.one_mul _).symm
    simp only [worth, List.foldr_cons, cut, pieces, List.headD_cons, if_true, List.tail_cons, Nat.zero_add]
    exact Rat.mul_assoc _ _ _
  show R _ ((mass ψ f A Ls 1 true 0 1 (push L fun _ => 1) (total L fun _ => 1) + mass ψ f A Ls 1 false 0 1 (push L fun _ => 1) (total L fun _ => 1) : Nat) : Rat)
  rw [Rat.natCast_add]
  refine Eq.mpr (congrArg (R · _) ?_) (add (one true) (one false))
  rw [words_true, allWords, rsum_append, rsum_map, rsum_map, Rat.mul_add, ← rsum_mul, ← rsum_mul]
  have same (b : Bool) (w : List Bool) (hw : w ∈ allWords Ls.length) : over Ls (push L fun _ => 1) (total L fun _ => 1)
      (fun π => worth π * weigh φ (pieces Ls w b 1 (push L fun _ => 1) (total L fun _ => 1) π)) *
        ((z : Rat) ^ (w.count false + bif b then 0 else 1) * f ((0 + bif b then 1 else 0) + w.count true)) =
      (z : Rat) ^ (Ls.length + 1 - k) * if (b :: w).count true = k then
        rsum (trails (L :: Ls) none) (fun π => worth π * weigh φ (cut (L :: Ls) (b :: w) π)) else 0 := by
    have len := mem_allWords hw
    obtain ⟨tt, tf, ft, ff⟩ := letter w
    have count : (0 + bif b then 1 else 0) + w.count true = (b :: w).count true := by cases b <;> simp only [tt, ft, cond_true, cond_false] <;> omega
    rw [count, start]
    by_cases h : (b :: w).count true = k
    · have power : w.count false + (bif b then 0 else 1) = Ls.length + 1 - k := by
        cases b <;> simp only [tt, ft] at h <;> simp only [cond_true, cond_false] <;> omega
      rw [if_pos h, power, show f ((b :: w).count true) = 1 from if_pos h, show (((1 : Nat) : Rat)) = 1 from rfl, Rat.mul_one, Rat.mul_comm]
    · rw [if_neg h, show f ((b :: w).count true) = 0 from if_neg h, show (((0 : Nat) : Rat)) = 0 from rfl, Rat.mul_zero, Rat.mul_zero, Rat.mul_zero]
  exact congr (congrArg _ (rsum_congr (same true)).symm) (rsum_congr (same false)).symm
end

/-! ## One coefficient -/

/-- **A coefficient of a sum**, read off one number. -/
theorem _root_.LerProof.Adds.at_ {s : (Nat → Nat) → Nat} (h : Adds s) {y k : Nat} (few : s (fun _ => 1) + 1 < y) (k₁ : 1 ≤ k) :
    s (fun g => if g = k then 1 else 0) = s (fun g => y ^ g) % y ^ (k + 1) % (y - 1) - s (fun g => y ^ g) % y ^ k % (y - 1) := by
  obtain ⟨j, rfl⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
  have few (n : Nat) : s (fun g => if g ≤ n then 1 else 0) + 1 < y := by
    refine Nat.lt_of_le_of_lt (Nat.add_le_add_right ?_ 1) few
    obtain ⟨l, h⟩ := h
    rw [h, h]; exact nsum_le fun x _ => Nat.mul_le_mul_left _ (by split <;> omega)
  rw [← h.low (few _), ← h.low (few j)]
  obtain ⟨l, h⟩ := h
  rw [h, h, h]
  have : (nsum l fun x => x.1 * if x.2 ≤ j + 1 then 1 else 0) =
      (nsum l fun x => x.1 * if x.2 = j + 1 then 1 else 0) + nsum l fun x => x.1 * if x.2 ≤ j then 1 else 0 := by
    rw [← nsum_add]
    refine nsum_congr fun x _ => ?_
    rw [← Nat.mul_add]
    refine congrArg _ ?_
    split <;> split <;> split <;> omega
  rw [this, Nat.add_sub_cancel]

theorem mass_adds (ψ : Bool → Nat → Nat → Nat) (A : Nat) (Ls : List (List (Rung Spot))) : ∀ i b c m n t, Adds fun f => mass ψ f A Ls i b c m n t := by
  induction Ls with
  | nil => intro i b c m n t; exact (Adds.one _).times _
  | cons L Ls ih => intro i b c m n t; exact (ih ..).add (.sum _ fun j _ => (ih ..).times _)

/-- Each letter `true` counts `y` times. -/
def scaled (ψ : Bool → Nat → Nat → Nat) (y : Nat) (b : Bool) (m n : Nat) : Nat := ψ b m n * bif b then y ^ m else 1

theorem mass_pow (ψ : Bool → Nat → Nat → Nat) (y A : Nat) (Ls : List (List (Rung Spot))) : ∀ i b c c' m n t,
    mass ψ (fun g => y ^ g) A Ls i b c m n t = y ^ c * mass (scaled ψ y) (fun _ => 1) A Ls i b c' m n t := by
  induction Ls with
  | nil =>
    intro i b c c' m n t
    simp only [mass, scaled]
    cases b <;> simp only [cond_true, cond_false, Nat.pow_add, Nat.add_zero, Nat.mul_one] <;> ac_rfl
  | cons L Ls ih =>
    intro i b c c' m n t
    rw [mass, mass, Nat.mul_add, ← ih, ← nsum_mul]
    refine congrArg _ (nsum_congr fun j _ => ?_)
    rw [ih (i + 1) (!b) _ (c' + bif b then m else 0) 1]
    simp only [scaled]
    cases b <;> simp only [cond_true, cond_false, Nat.pow_add, Nat.add_zero, Nat.mul_one] <;> ac_rfl

/-! ## What the kernel does -/

/-- The lowest `n` digits of `P`, to the base `B`. -/
noncomputable def digits {γ : Type} (B n : Nat) : Nat → (List Nat → γ) → γ :=
  Nat.rec (fun _ k => k []) (fun _ more P k => force (P % B) fun a => force (P / B) fun P => more P fun l => k (a :: l)) n

/-- A place: the number for `push`, and what comes behind a piece that ends there, if the next piece has the letter `true`, and if it has the letter
`false`. -/
abbrev Place := Nat × Nat × Nat

/-- Through the places of a level, with their counts as the digits of `P`: the next number, and the sums for the pieces that end here. -/
noncomputable def walk {γ : Type} (B : Nat) (f g : Nat → Nat) (D : List Place) : (P c a b : Nat) → (Nat → Nat → Nat → γ) → γ :=
  D.rec (fun _ c a b k => k c a b) fun e _ more P c a b k => cond (Nat.beq P 0) (k c a b) (force (P % B) fun n => force (P / B) fun P =>
    cond (Nat.beq n 0) (more P c a b k) (force (n * e.1 + c) fun c => force (f n * e.2.2 + a) fun a => force (g n * e.2.1 + b) fun b => more P c a b k))

/-- The places of each level that is left. -/
abbrev Tables := List (List Place)

/-- One piece with all its ends, for both letters. -/
noncomputable def run {γ : Type} (B : Nat) (ψ : Bool → Nat → Nat → Nat) (Rs : Tables) : (m P a b : Nat) → (Nat → Nat → γ) → γ :=
  Rs.rec (fun m P a b k => force (ψ true m P + a) fun a => force (ψ false m P + b) fun b => k a b)
    fun D _ more m P a b k => walk B (ψ true m) (ψ false m) D P 0 a b fun P a b => force (m + 1) fun m => more m P a b k

noncomputable def tables {γ : Type} (B : Nat) (ψ : Bool → Nat → Nat → Nat) (Rs : Tables) (R : List Nat) : (List Place → γ) → γ :=
  R.rec (fun k => k []) fun P _ more k => run B ψ Rs 1 P 0 0 fun a b => more fun D => k ((P, a, b) :: D)

/-- From the far side to the near one. -/
noncomputable def sweep {γ : Type} (B : Nat) (ψ : Bool → Nat → Nat → Nat) (rows : List (List Nat)) : (Tables → γ) → γ :=
  rows.rec (fun k => k []) fun R _ more k => more fun Rs => tables B ψ Rs R fun D => k (D :: Rs)

noncomputable def number {γ : Type} (B : Nat) (ψ : Bool → Nat → Nat → Nat) (rows : List (List Nat)) (P : Nat) (k : Nat → γ) : γ :=
  sweep B ψ rows fun Rs => run B ψ Rs 1 P 0 0 fun a b => force (a + b) k

section
variable {γ : Type} {A B G : Nat}

theorem digits_eq (A : Nat) : ∀ {f : Nat → Nat} (k : List Nat → γ), (∀ j < A, f j < B) →
    digits B A (nsum (List.range A) fun j => f j * B ^ j) k = k ((List.range A).map f) := by
  induction A with
  | zero => intro f k _; rfl
  | succ A ih =>
    intro f k small
    have b₀ : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le _) (small 0 (Nat.succ_pos _))
    have split : (nsum (List.range (A + 1)) fun j => f j * B ^ j) = f 0 + B * nsum (List.range A) fun j => f (j + 1) * B ^ j := by
      rw [List.range_succ_eq_map, nsum_cons, Nat.pow_zero, Nat.mul_one, ← nsum_mul]
      simp only [nsum, List.map_map, Function.comp_def, Nat.succ_eq_add_one, Nat.pow_succ]
      refine congrArg (f 0 + List.sum ·) (List.map_congr_left fun j _ => ?_)
      ac_rfl
    have low := small 0 (Nat.succ_pos _)
    show force _ (fun a => force _ fun P => digits B A P fun l => k (a :: l)) = _
    rw [force_eq, force_eq, split, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt low, Nat.add_mul_div_left _ _ b₀, Nat.div_eq_of_lt low, Nat.zero_add,
      ih _ fun j hj => small (j + 1) (by omega), List.range_succ_eq_map, List.map_cons, List.map_map]
    rfl

theorem walk_eq {f g : Nat → Nat} (f₀ : f 0 = 0) (g₀ : g 0 = 0) (A : Nat) : ∀ {n : Nat → Nat} (h : Nat → Place) (c a b : Nat) (k : Nat → Nat → Nat → γ),
    (∀ j < A, n j < B) → walk B f g ((List.range A).map h) (nsum (List.range A) fun j => n j * B ^ j) c a b k =
      k (nsum (List.range A) (fun j => n j * (h j).1) + c) (nsum (List.range A) (fun j => f (n j) * (h j).2.2) + a)
        (nsum (List.range A) (fun j => g (n j) * (h j).2.1) + b) := by
  have more (A : Nat) (f : Nat → Nat) : nsum (List.range (A + 1)) f = f 0 + nsum (List.range A) fun j => f (j + 1) := by
    rw [List.range_succ_eq_map, nsum_cons]; simp only [nsum, List.map_map, Function.comp_def, Nat.succ_eq_add_one]
  induction A with
  | zero => intro n h c a b k _; simp only [List.range_zero, List.map_nil, nsum_nil, Nat.zero_add]; rfl
  | succ A ih =>
    intro n h c a b k small
    have low := small 0 (Nat.succ_pos _)
    have b₀ : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le _) low
    by_cases none : (nsum (List.range (A + 1)) fun j => n j * B ^ j) = 0
    · have zero : ∀ j ∈ List.range (A + 1), n j = 0 := fun j hj => by
        have := le_nsum hj fun j => n j * B ^ j
        rw [none] at this
        exact (Nat.mul_eq_zero.1 (Nat.le_zero.1 this)).resolve_right (Nat.ne_of_gt (Nat.pow_pos b₀))
      rw [none, nsum_zero fun j hj => by rw [zero j hj, Nat.zero_mul], nsum_zero fun j hj => by rw [zero j hj, f₀, Nat.zero_mul],
        nsum_zero fun j hj => by rw [zero j hj, g₀, Nat.zero_mul], Nat.zero_add, Nat.zero_add, Nat.zero_add, List.range_succ_eq_map, List.map_cons]
      rfl
    · have split : (nsum (List.range (A + 1)) fun j => n j * B ^ j) = n 0 + B * nsum (List.range A) fun j => n (j + 1) * B ^ j := by
        rw [more, Nat.pow_zero, Nat.mul_one, ← nsum_mul]
        exact congrArg _ (nsum_congr fun j _ => by rw [Nat.pow_succ]; ac_rfl)
      have tail := @ih (fun j => n (j + 1)) (fun j => h (j + 1))
      have map : (List.range (A + 1)).map h = h 0 :: (List.range A).map fun j => h (j + 1) := by
        rw [List.range_succ_eq_map, List.map_cons, List.map_map]; rfl
      rw [map]
      show cond (Nat.beq _ 0) _ (force _ fun n => force _ fun P => cond (Nat.beq n 0) (walk B f g ((List.range A).map fun j => h (j + 1)) P c a b k)
        (force _ fun c => force _ fun a => force _ fun b => walk B f g ((List.range A).map fun j => h (j + 1)) P c a b k)) = _
      rw [Bool.eq_false_iff.2 fun b => none (Nat.eq_of_beq_eq_true b), cond_false, force_eq, force_eq, split, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt low,
        Nat.add_mul_div_left _ _ b₀, Nat.div_eq_of_lt low, Nat.zero_add, more, more, more]
      by_cases z : n 0 = 0
      · rw [Nat.beq_eq.mpr z, cond_true, tail c a b k fun j hj => small (j + 1) (by omega), z, f₀, g₀]
        simp only [Nat.zero_mul, Nat.zero_add]
      · rw [Bool.eq_false_iff.2 fun b => z (Nat.eq_of_beq_eq_true b), cond_false, force_eq, force_eq, force_eq, tail _ _ _ k fun j hj => small (j + 1) (by omega)]
        congr 1 <;> omega

/-- The row of a level: what leaves the place `j`, as one number. -/
def row (B : Nat) (last : Bool) (L : List (Rung Spot)) (j : Nat) : Nat := nsum (L.filter fun e => e.2.1.2 = j) fun e => e.1 * bif last then 1 else B ^ e.2.2.2

def rowsOf (B A : Nat) : List (List (Rung Spot)) → List (List Nat)
  | [] => []
  | L :: Ls => (List.range A).map (row B Ls.isEmpty L) :: rowsOf B A Ls

/-- The counts at all places of a level in one number, or only their sum behind the last level. -/
def packed (B A : Nat) (last : Bool) (i : Nat) (n : Spot → Nat) (t : Nat) : Nat := bif last then t else nsum (List.range A) fun j => n (i, j) * B ^ j

def behind (ψ : Bool → Nat → Nat → Nat) (A : Nat) (L : List (Rung Spot)) (Ls : List (List (Rung Spot))) (i : Nat) (b : Bool) (j : Nat) : Nat :=
  mass ψ (fun _ => 1) A Ls (i + 1) b 0 1 (push L (only (i, j))) (total L (only (i, j)))

def tablesOf (ψ : Bool → Nat → Nat → Nat) (B A : Nat) : List (List (Rung Spot)) → Nat → Tables
  | [], _ => []
  | L :: Ls, i => ((List.range A).map fun j => (row B Ls.isEmpty L j, behind ψ A L Ls i true j, behind ψ A L Ls i false j)) :: tablesOf ψ B A Ls (i + 1)

variable {L : List (Rung Spot)} {i : Nat}

theorem by_start (here : ∀ e ∈ L, e.2.1.1 = i ∧ e.2.1.2 < A) (n : Spot → Nat) (h : Rung Spot → Nat) :
    (nsum (List.range A) fun j => n (i, j) * nsum (L.filter fun e => e.2.1.2 = j) h) = nsum L fun e => n e.2.1 * h e := by
  simp only [nsum_filter, ← nsum_mul]
  rw [nsum_comm]
  refine nsum_congr fun e he => ?_
  obtain ⟨level, small⟩ := here e he
  have same : (i, e.2.1.2) = e.2.1 := Prod.ext level.symm rfl
  refine Eq.trans (nsum_congr (g := fun j => if e.2.1.2 = j then n (i, j) * h e else 0) fun j _ => ?_) ((nsum_one small _).trans (by rw [same]))
  simp only [decide_eq_true_eq]
  split <;> rfl

theorem by_stop (here : ∀ e ∈ L, e.2.2.1 = i ∧ e.2.2.2 < A) (n : Spot → Nat) (g : Nat → Nat) :
    (nsum (List.range A) fun j => push L n (i, j) * g j) = nsum L fun e => n e.2.1 * e.1 * g e.2.2.2 := by
  simp only [push, reaching, nsum_filter, Nat.mul_comm _ (g _), ← nsum_mul]
  rw [nsum_comm]
  refine nsum_congr fun e he => ?_
  obtain ⟨level, small⟩ := here e he
  refine Eq.trans (nsum_congr (g := fun j => if e.2.2.2 = j then g j * (n e.2.1 * e.1) else 0) fun j _ => ?_) (nsum_one small _)
  have iff_ : e.2.2 = (i, j) ↔ e.2.2.2 = j := ⟨fun h => by rw [h], fun h => Prod.ext level h⟩
  simp only [decide_eq_true_eq, iff_]
  split <;> rfl

/-- What `dot` computes is the next number. -/
theorem row_push (last : Bool) (here : ∀ e ∈ L, (e.2.1.1 = i ∧ e.2.1.2 < A) ∧ e.2.2.1 = i + 1 ∧ e.2.2.2 < A) (n : Spot → Nat) :
    (nsum (List.range A) fun j => n (i, j) * row B last L j) = packed B A last (i + 1) (push L n) (total L n) := by
  unfold row packed
  rw [by_start fun e he => (here e he).1]
  cases last
  · rw [cond_false, by_stop fun e he => (here e he).2]
    exact nsum_congr fun e _ => (Nat.mul_assoc _ _ _).symm
  · rw [cond_true, total]
    exact nsum_congr fun e _ => by rw [cond_true, Nat.mul_one]

/-- All counts together grow by the factor `G` at most. -/
theorem total_le (here : ∀ e ∈ L, e.2.1.1 = i ∧ e.2.1.2 < A) (out : ∀ j < A, nsum (L.filter fun e => e.2.1.2 = j) (·.1) ≤ G) (n : Spot → Nat) :
    total L n ≤ (nsum (List.range A) fun j => n (i, j)) * G := by
  rw [total, ← by_start here n (·.1), Nat.mul_comm, ← nsum_mul]
  exact nsum_le fun j hj => Nat.le_trans (Nat.mul_le_mul_left _ (out j (List.mem_range.1 hj))) (Nat.le_of_eq (Nat.mul_comm _ _))

theorem run_spec {ψ : Bool → Nat → Nat → Nat} (zero : ∀ b m, ψ b m 0 = 0) (G₁ : 1 ≤ G) (Ls : List (List (Rung Spot))) :
    ∀ {i m : Nat} {n : Spot → Nat} {t : Nat} (a b : Nat) (k : Nat → Nat → γ), Fine A G Ls i → (nsum (List.range A) fun j => n (i, j)) * G ^ Ls.length < B →
      run B ψ (tablesOf ψ B A Ls i) m (packed B A Ls.isEmpty i n t) a b k =
        k (mass ψ (fun _ => 1) A Ls i true 0 m n t + a) (mass ψ (fun _ => 1) A Ls i false 0 m n t + b) := by
  induction Ls with
  | nil =>
    intro i m n t a b k _ _
    show force _ (fun a => force _ fun b => k a b) = _
    simp only [force_eq, packed, List.isEmpty_nil, cond_true, mass, Nat.mul_one]
  | cons L Ls ih =>
    intro i m n t a b k fine bound
    obtain ⟨⟨here, out⟩, fine⟩ := fine
    have small : ∀ j < A, n (i, j) < B := fun j hj => by
      have one := le_nsum (List.mem_range.2 hj) fun j => n (i, j)
      have := Nat.mul_le_mul one (Nat.pow_pos (n := (L :: Ls).length) G₁)
      omega
    show walk B (ψ true m) (ψ false m) _ (nsum (List.range A) fun j => n (i, j) * B ^ j) 0 a b (fun P a b => force _ fun m => _) = _
    rw [walk_eq (zero true m) (zero false m) A _ 0 a b _ small, force_eq, row_push Ls.isEmpty here n, Nat.add_zero (packed ..)]
    refine (ih (m := m + 1) (n := push L n) (t := total L n) _ _ k fine ?_).trans ?_
    · have grow := total_le (fun e he => (here e he).1) out n
      have next : (nsum (List.range A) fun j => push L n (i + 1, j)) = total L n := by
        have := by_stop (fun e he => (here e he).2) n fun _ => 1
        simpa only [Nat.mul_one, total] using this
      rw [next]
      refine Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ grow) ?_
      rw [Nat.mul_assoc, ← Nat.pow_succ']; exact bound
    · have constant (b c c' m n t) : mass ψ (fun _ => 1) A Ls (i + 1) b c m n t = mass ψ (fun _ => 1) A Ls (i + 1) b c' m n t := by
        clear ih fine bound small out here
        generalize i + 1 = i
        induction Ls generalizing b c c' m n t i with
        | nil => rfl
        | cons L Ls ih =>
          rw [mass, mass]
          exact congr (congrArg _ (ih ..)) (nsum_congr fun j _ => congrArg _ (ih ..))
      rw [mass, mass]
      congr 1
      · rw [← Nat.add_assoc]; refine congrArg (· + a) (congrArg _ (nsum_congr fun j _ => congrArg _ (constant ..)))
      · rw [← Nat.add_assoc]; refine congrArg (· + b) (congrArg _ (nsum_congr fun j _ => congrArg _ (constant ..)))

theorem sweep_spec {ψ : Bool → Nat → Nat → Nat} (zero : ∀ b m, ψ b m 0 = 0) (G₁ : 1 ≤ G) (Ls : List (List (Rung Spot))) :
    ∀ {i : Nat} (k : Tables → γ), Fine A G Ls i → G ^ Ls.length < B → sweep B ψ (rowsOf B A Ls) k = k (tablesOf ψ B A Ls i) := by
  induction Ls with
  | nil => intro i k _ _; rfl
  | cons L Ls ih =>
    intro i k fine bound
    obtain ⟨⟨here, out⟩, fine⟩ := fine
    have pow : G ^ (L :: Ls).length = G * G ^ Ls.length := Nat.pow_succ'
    rw [pow] at bound
    show sweep B ψ (rowsOf B A Ls) (fun Rs => tables B ψ Rs ((List.range A).map (row B Ls.isEmpty L)) fun D => k (D :: Rs)) = _
    rw [ih _ fine (Nat.lt_of_le_of_lt (Nat.le_mul_of_pos_left _ G₁) bound)]
    have all (l : List Nat) (hl : ∀ j ∈ l, j < A) : ∀ k : List Place → γ, tables B ψ (tablesOf ψ B A Ls (i + 1)) (l.map (row B Ls.isEmpty L)) k =
        k (l.map fun j => (row B Ls.isEmpty L j, behind ψ A L Ls i true j, behind ψ A L Ls i false j)) := by
      induction l with
      | nil => intro k; rfl
      | cons j l more =>
        intro k
        obtain ⟨hj, hl⟩ := List.forall_mem_cons.1 hl
        have start : row B Ls.isEmpty L j = packed B A Ls.isEmpty (i + 1) (push L (only (i, j))) (total L (only (i, j))) := by
          rw [← row_push Ls.isEmpty here, ← nsum_one hj (row B Ls.isEmpty L)]
          refine nsum_congr fun j' _ => ?_
          by_cases h : j = j'
          · subst h; rw [if_pos rfl, only, if_pos rfl, Nat.one_mul]
          · rw [if_neg h, only, if_neg fun h' => h (congrArg Prod.snd h').symm, Nat.zero_mul]
        show run B ψ (tablesOf ψ B A Ls (i + 1)) 1 (row B Ls.isEmpty L j) 0 0 (fun a b => tables B ψ (tablesOf ψ B A Ls (i + 1)) (l.map (row B Ls.isEmpty L)) _) = _
        rw [start, run_spec zero G₁ Ls 0 0 _ fine, more hl]
        · rw [← start]; rfl
        · have next : (nsum (List.range A) fun j' => push L (only (i, j)) (i + 1, j')) = total L (only (i, j)) := by
            have := by_stop (fun e he => (here e he).2) (only (i, j)) fun _ => 1
            simpa only [Nat.mul_one, total] using this
          have grow := total_le (fun e he => (here e he).1) out (only (i, j))
          have one : (nsum (List.range A) fun j' => only (i, j) (i, j')) = 1 := by
            rw [← nsum_one hj fun _ => 1]
            refine nsum_congr fun j' _ => ?_
            by_cases h : j = j'
            · subst h; rw [if_pos rfl, only, if_pos rfl]
            · rw [if_neg h, only, if_neg fun h' => h (congrArg Prod.snd h').symm]
          rw [one, Nat.one_mul] at grow
          rw [next]
          exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ grow) bound
    exact all _ (fun _ => List.mem_range.1) _

/-- **What the kernel computes** is the sum over all ways from the near side. -/
theorem number_spec {ψ : Bool → Nat → Nat → Nat} (zero : ∀ b m, ψ b m 0 = 0) (G₁ : 1 ≤ G) (A₁ : 1 ≤ A) {L : List (Rung Spot)} {Ls : List (List (Rung Spot))}
    (fine : Fine A G (L :: Ls) 0) (bound : A * G ^ (Ls.length + 1) < B) (k : Nat → γ) :
    number B ψ (rowsOf B A Ls) (nsum L fun e => e.1 * bif Ls.isEmpty then 1 else B ^ e.2.2.2) k = k (masses ψ (fun _ => 1) A L Ls) := by
  obtain ⟨⟨here, out⟩, fine⟩ := fine
  have start : (nsum L fun e => e.1 * bif Ls.isEmpty then 1 else B ^ e.2.2.2) = packed B A Ls.isEmpty 1 (push L fun _ => 1) (total L fun _ => 1) := by
    rw [← row_push (i := 0) Ls.isEmpty here]
    exact Eq.trans (nsum_congr fun e _ => (Nat.one_mul _).symm) (by_start (fun e he => (here e he).1) (fun _ => 1) _).symm
  have grow := total_le (fun e he => (here e he).1) out fun _ => 1
  have size : (nsum (List.range A) fun _ => 1) = A := by
    clear bound grow start here out fine A₁
    induction A with
    | zero => rfl
    | succ A ih => rw [List.range_succ, nsum_append, ih]; rfl
  have next : (nsum (List.range A) fun j => push L (fun _ => 1) (0 + 1, j)) = total L fun _ => 1 := by
    have := by_stop (fun e he => (here e he).2) (fun _ => 1) fun _ => 1
    simpa only [Nat.mul_one, total] using this
  rw [size] at grow
  rw [Nat.pow_succ', ← Nat.mul_assoc] at bound
  rw [number, sweep_spec zero G₁ Ls _ fine, start, run_spec zero G₁ Ls 0 0 _ fine, force_eq]
  · rfl
  · refine Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ ?_) bound
    rw [show (1 : Nat) = 0 + 1 from rfl, next]; exact grow
  · refine Nat.lt_of_le_of_lt (Nat.le_mul_of_pos_left _ (Nat.mul_pos A₁ G₁)) bound
end

end LerProof.Memory.Ways
