import LerProof.EveryCount
import LerProof.EveryPieces
/-!
# All straight ways together

Independent flips, each with two ends, sorted by levels: a flip of level `i` leads from level `i` to level `i + 1`.  A *way* has one flip of
each of the `d = 2 k - 1` levels, each beginning where the one before it ends.  Its flips together change nothing but `Λ`, so `k` of them and the
other `k - 1` look the same to every decoder.

    near ─ X ─ X ─ ● ─ ─ ─ ● ─ X ─ ● ─ ─ far        the same skeleton for all sets that have the same places ● between
                   └ free ─┘       └ free             the k flips X and the others

The sets of `k` flips with the same skeleton together have the probability `a`, those of the `k - 1` others `b`: products over the pieces between two
places, of the number `n` of all ways from one place to the other.  They are paired as a whole, with the weight `min a b`.  No set is in two skeletons,
so nothing is given away twice (`shares_le`).  The pairs together have at least the weight

    quiet · Σ (a - a² / (4 b)),    since  min a b ≥ a - a² / (4 b),

which is a sum of products over the pieces, too (`HasPairs.straight`).
-/
namespace LerProof.Memory.Ways

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl
private theorem add_le' {a b c e : Rat} (h : a ≤ b) (h' : c ≤ e) : a + c ≤ b + e := by grind

/-! ## From an inequality to pairs -/

/-- The law `E` has pairs of twins with the weight `A` in it: as an inequality. -/
def HasPairs (E : (Nat → Rat) → Rat) (Λ : Nat) (A : Rat) : Prop :=
  ∃ T : List (Rat × Nat), (∀ a ∈ T, 0 ≤ a.1) ∧ rsum T (·.1) = A ∧
    ∀ f, (∀ u, 0 ≤ f u) → rsum T (fun a => a.1 * (f a.2 + f (a.2 ^^^ Λ))) ≤ E f

theorem HasPairs.zero {E : (Nat → Rat) → Rat} (Λ : Nat) (h : ∀ f : Nat → Rat, (∀ u, 0 ≤ f u) → 0 ≤ E f) : HasPairs E Λ 0 :=
  ⟨[], nofun, rfl, fun f hf => h f hf⟩

/-- Pairs may count less. -/
theorem HasPairs.less {E : (Nat → Rat) → Rat} {Λ : Nat} {A B : Rat} (h : HasPairs E Λ A) (B₀ : 0 ≤ B) (le : B ≤ A) : HasPairs E Λ B := by
  obtain ⟨T, T₀, weight, is⟩ := h
  by_cases zero : A = 0
  · exact ⟨T, T₀, by rw [weight, zero]; rw [zero] at le; exact Rat.le_antisymm B₀ le, is⟩
  have pos : 0 < A := by have := Rat.le_trans B₀ le; grind
  have inv := Rat.mul_inv_cancel _ zero
  have inv₀ := Rat.le_of_lt (Rat.inv_pos.2 pos)
  have t₀ : 0 ≤ B * A⁻¹ := Rat.mul_nonneg B₀ inv₀
  have t₁ : B * A⁻¹ ≤ 1 := by rw [← inv]; exact Rat.mul_le_mul_of_nonneg_right le inv₀
  refine ⟨T.map fun a => (B * A⁻¹ * a.1, a.2), fun a ha => ?_, ?_, fun f f₀ => ?_⟩
  · obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha
    exact Rat.mul_nonneg t₀ (T₀ b hb)
  · rw [rsum_map, rsum_mul, weight, Rat.mul_assoc, Rat.mul_comm _ A, inv, Rat.mul_one]
  · refine Rat.le_trans ?_ (is f f₀)
    rw [rsum_map]
    refine rsum_le fun a ha => ?_
    have := Rat.mul_le_mul_of_nonneg_right t₁ (Rat.mul_nonneg (T₀ a ha) (Rat.add_nonneg (f₀ a.2) (f₀ (a.2 ^^^ Λ))))
    show B * A⁻¹ * a.1 * _ ≤ _
    grind

/-- The weight of `x` in a list. -/
private def at_ (l : List (Rat × Nat)) (x : Nat) : Rat := rsum l fun a => a.1 * if a.2 = x then 1 else 0

private theorem by_values {l : List (Rat × Nat)} {n : Nat} (small : ∀ a ∈ l, a.2 < n) (f : Nat → Rat) :
    rsum l (fun a => a.1 * f a.2) = rsum (List.range n) fun x => at_ l x * f x := by
  induction l with
  | nil => simp only [at_, rsum_nil, Rat.zero_mul]; exact (rsum_zero _).symm
  | cons a l ih =>
    have one := rsum_unit (small a List.mem_cons_self) f
    have : (fun x => at_ (a :: l) x * f x) = fun x => a.1 * ((if a.2 = x then 1 else 0) * f x) + at_ l x * f x := funext fun x => by
      simp only [at_, rsum_cons]; grind
    rw [rsum_cons, ih fun b hb => small b (.tail _ hb), this, rsum_add, rsum_mul, one]

private theorem above_all (l : List Nat) : ∃ n, ∀ x ∈ l, x < n := by
  induction l with
  | nil => exact ⟨0, nofun⟩
  | cons a l ih =>
    obtain ⟨n, h⟩ := ih
    exact ⟨n + a + 1, List.forall_mem_cons.2 ⟨by omega, fun x hx => by have := h x hx; omega⟩⟩

/-- **What is over is the rest.** -/
theorem HasPairs.loses {E : (Nat → Rat) → Rat} {Λ : Nat} {A : Rat} (h : HasPairs E Λ A) (law : ∃ μ : List (Rat × Nat), ∀ f, E f = rsum μ fun a => a.1 * f a.2) :
    Loses E Λ A := by
  obtain ⟨T, T₀, weight, le⟩ := h
  obtain ⟨μ, law⟩ := law
  let two := T ++ T.map fun a => (a.1, a.2 ^^^ Λ)
  have twice (f : Nat → Rat) : rsum T (fun a => a.1 * (f a.2 + f (a.2 ^^^ Λ))) = rsum two fun a => a.1 * f a.2 := by
    rw [rsum_append, rsum_map, ← rsum_add]; exact rsum_congr fun a _ => Rat.mul_add _ _ _
  obtain ⟨n, small⟩ := above_all ((μ ++ two).map (·.2))
  have hμ : ∀ a ∈ μ, a.2 < n := fun a ha => small _ (List.mem_map_of_mem (List.mem_append_left _ ha))
  have htwo : ∀ a ∈ two, a.2 < n := fun a ha => small _ (List.mem_map_of_mem (List.mem_append_right _ ha))
  refine ⟨T, (List.range n).map fun x => (at_ μ x - at_ two x, x), T₀, fun a ha => ?_, weight, fun f => ?_⟩
  · obtain ⟨x, -, rfl⟩ := List.mem_map.1 ha
    have := le (fun y => if y = x then 1 else 0) fun u => by show (0 : Rat) ≤ if u = x then 1 else 0; split <;> decide
    rw [law, twice fun y => if y = x then 1 else 0] at this
    show 0 ≤ at_ μ x - at_ two x
    simp only [at_]; grind
  · rw [law, twice, by_values hμ, by_values htwo, rsum_map, ← rsum_add]
    exact rsum_congr fun x _ => by grind

theorem flipping_law (l : List (Rat × Nat)) : ∃ μ : List (Rat × Nat), ∀ f, flipping l f = rsum μ fun a => a.1 * f a.2 := by
  induction l with
  | nil => exact ⟨[(1, 0)], fun f => by simp only [flipping, rsum_cons, rsum_nil]; grind⟩
  | cons a l ih =>
    obtain ⟨μ, h⟩ := ih
    refine ⟨(μ.map fun b => (a.1 * b.1, a.2 ^^^ b.2)) ++ μ.map fun b => ((1 - a.1) * b.1, b.2), fun f => ?_⟩
    rw [flipping, h, h, rsum_append, rsum_map, rsum_map, ← rsum_mul, ← rsum_mul]
    simp only [Rat.mul_assoc]

theorem flipping_nonneg {l : List (Rat × Nat)} (rates : ∀ a ∈ l, 0 ≤ a.1 ∧ a.1 ≤ 1) : ∀ {f : Nat → Rat}, (∀ u, 0 ≤ f u) → 0 ≤ flipping l f := by
  induction l with
  | nil => exact fun h => h _
  | cons a l ih =>
    intro f h
    obtain ⟨⟨p₀, p₁⟩, rates⟩ := List.forall_mem_cons.1 rates
    exact Rat.add_nonneg (Rat.mul_nonneg p₀ (ih rates fun _ => h _)) (Rat.mul_nonneg (by grind) (ih rates h))

theorem flipping_mono {l : List (Rat × Nat)} (rates : ∀ a ∈ l, 0 ≤ a.1 ∧ a.1 ≤ 1) : ∀ {f g : Nat → Rat}, (∀ u, f u ≤ g u) → flipping l f ≤ flipping l g := by
  induction l with
  | nil => exact fun h => h _
  | cons a l ih =>
    intro f g h
    obtain ⟨⟨p₀, p₁⟩, rates⟩ := List.forall_mem_cons.1 rates
    have := Rat.mul_le_mul_of_nonneg_left (ih rates fun u => h (a.2 ^^^ u)) p₀
    have := Rat.mul_le_mul_of_nonneg_left (ih rates h) (show 0 ≤ 1 - a.1 by grind)
    rw [flipping, flipping]; grind

theorem flipping_perm {l m : List (Rat × Nat)} (h : l.Perm m) : ∀ f, flipping l f = flipping m f := by
  induction h with
  | nil => exact fun _ => rfl
  | cons a _ ih => intro f; rw [flipping, flipping, ih, ih]
  | swap a b l =>
    intro f
    simp only [flipping, ← Nat.xor_assoc, Nat.xor_comm b.2 a.2]; grind
  | trans _ _ h₁ h₂ => exact fun f => (h₁ f).trans (h₂ f)

/-! ## One flip of each level, or none -/

section
variable {V : Type} [DecidableEq V] (c : V → Nat) (x : Rat)

/-- A flip with its rate, in units of `x`, and its two ends.  `c` has the bits that are seen of an end. -/
abbrev Rung (V : Type) := Nat × V × V

def Rung.bits (e : Rung V) : Nat := c e.2.1 ^^^ c e.2.2

/-- That none of the flips happens. -/
def quiet (l : List (Rung V)) : Rat := l.foldr (fun e q => (1 - e.1 * x) * q) 1

/-- At most one flip of each level, without the factors for those that do not happen. -/
def chosen : List (List (Rung V)) → (Nat → Rat) → Rat
  | [], f => f 0
  | L :: Ls, f => chosen Ls f + rsum L fun e => e.1 * x * chosen Ls fun v => f (e.bits c ^^^ v)

/-- One flip of each level that has the letter `true`. -/
def lettered : List (List (Rung V)) → List Bool → (Nat → Rat) → Rat
  | [], _, f => f 0
  | L :: Ls, w, f => bif w.headD false then rsum L fun e => e.1 * x * lettered Ls w.tail fun v => f (e.bits c ^^^ v) else lettered Ls w.tail f

variable {c x}

omit [DecidableEq V] in
theorem chosen_lettered (Ls : List (List (Rung V))) : ∀ f, chosen c x Ls f = rsum (allWords Ls.length) fun w => lettered c x Ls w f := by
  induction Ls with
  | nil => intro f; simp only [chosen, List.length_nil, allWords, rsum_cons, rsum_nil, lettered, Rat.add_zero]
  | cons L Ls ih =>
    intro f
    rw [chosen, List.length_cons, allWords, rsum_append, rsum_map, rsum_map, ih, Rat.add_comm]
    congr 1
    simp only [lettered, List.headD_cons, List.tail_cons, cond_true, ih]
    simp only [← rsum_mul]
    exact rsum_comm ..

private theorem unit_nonneg (x₀ : 0 ≤ x) (n : Nat) : 0 ≤ (n : Rat) * x := Rat.mul_nonneg Rat.natCast_nonneg x₀

omit [DecidableEq V] in
theorem lettered_nonneg (x₀ : 0 ≤ x) (Ls : List (List (Rung V))) : ∀ w {f : Nat → Rat}, (∀ u, 0 ≤ f u) → 0 ≤ lettered c x Ls w f := by
  induction Ls with
  | nil => intro _ f h; exact h _
  | cons L Ls ih =>
    intro w f h
    rw [lettered]
    cases w.headD false with
    | true => exact rsum_nonneg fun e _ => Rat.mul_nonneg (unit_nonneg x₀ _) (ih _ fun _ => h _)
    | false => exact ih _ h

omit [DecidableEq V] in
theorem quiet_nonneg {l : List (Rung V)} (rates : ∀ e ∈ l, e.1 * x ≤ 1) : 0 ≤ quiet x l := by
  induction l with
  | nil => exact (by decide : (0 : Rat) ≤ 1)
  | cons e l ih =>
    obtain ⟨h, rates⟩ := List.forall_mem_cons.1 rates
    exact Rat.mul_nonneg (by grind) (ih rates)

omit [DecidableEq V] in
theorem quiet_append (l m : List (Rung V)) : quiet x (l ++ m) = quiet x l * quiet x m := by
  induction l with
  | nil => exact (Rat.one_mul _).symm
  | cons e l ih => show (1 - e.1 * x) * quiet x (l ++ m) = (1 - e.1 * x) * quiet x l * quiet x m; rw [ih, Rat.mul_assoc]

omit [DecidableEq V] in
/-- The flips of one level: none of them, or a given one and no other. -/
private theorem one_level {L : List (Rung V)} (x₀ : 0 ≤ x) (rates : ∀ e ∈ L, e.1 * x ≤ 1) : ∀ {f : Nat → Rat}, (∀ u, 0 ≤ f u) →
    quiet x L * (f 0 + rsum L fun e => e.1 * x * f (e.bits c)) ≤ flipping (L.map fun e => (e.1 * x, e.bits c)) f := by
  induction L with
  | nil => intro f _; rw [rsum_nil]; exact le_of_same (by simp only [quiet, List.foldr_nil, List.map_nil, flipping]; grind)
  | cons e L ih =>
    intro f h
    obtain ⟨p₁, rates⟩ := List.forall_mem_cons.1 rates
    have p₀ := unit_nonneg x₀ e.1
    have a := Rat.mul_le_mul_of_nonneg_left (ih rates h) (show 0 ≤ 1 - e.1 * x by grind)
    have others : 0 ≤ rsum L fun g => g.1 * x * f (e.bits c ^^^ g.bits c) := rsum_nonneg fun g _ => Rat.mul_nonneg (unit_nonneg x₀ _) (h _)
    have b := Rat.mul_le_mul_of_nonneg_left (ih rates fun u => h (e.bits c ^^^ u)) p₀
    have q₀ := quiet_nonneg rates
    have once : 0 ≤ quiet x L * f (e.bits c) := Rat.mul_nonneg q₀ (h _)
    have less := Rat.mul_le_mul_of_nonneg_left (show e.1 * x * (1 - e.1 * x) ≤ e.1 * x by have := Rat.mul_nonneg p₀ p₀; grind) once
    have more := Rat.mul_nonneg p₀ (Rat.mul_nonneg q₀ others)
    rw [Nat.xor_zero] at b
    rw [List.map_cons, flipping, rsum_cons]
    show (1 - e.1 * x) * quiet x L * _ ≤ _
    grind

omit [DecidableEq V] in
theorem chosen_nonneg (x₀ : 0 ≤ x) (Ls : List (List (Rung V))) {f : Nat → Rat} (h : ∀ u, 0 ≤ f u) : 0 ≤ chosen c x Ls f := by
  rw [chosen_lettered]; exact rsum_nonneg fun w _ => lettered_nonneg x₀ Ls w h

omit [DecidableEq V] in
/-- **At most one flip of each level**, and no other. -/
theorem chosen_le (x₀ : 0 ≤ x) {Ls : List (List (Rung V))} (rates : ∀ L ∈ Ls, ∀ e ∈ L, e.1 * x ≤ 1) : ∀ {f : Nat → Rat}, (∀ u, 0 ≤ f u) →
    quiet x Ls.flatten * chosen c x Ls f ≤ flipping (Ls.flatten.map fun e => (e.1 * x, e.bits c)) f := by
  induction Ls with
  | nil => intro f _; exact le_of_same (by simp only [quiet, List.flatten_nil, List.foldr_nil, chosen, List.map_nil, flipping]; grind)
  | cons L Ls ih =>
    intro f h
    obtain ⟨here, rates⟩ := List.forall_mem_cons.1 rates
    have q₀ : 0 ≤ quiet x Ls.flatten := quiet_nonneg fun e he => by
      obtain ⟨M, hM, he⟩ := List.mem_flatten.1 he; exact rates M hM e he
    have first := one_level (c := c) x₀ here (f := fun u => quiet x Ls.flatten * chosen c x Ls fun v => f (u ^^^ v)) fun u =>
      Rat.mul_nonneg q₀ (chosen_nonneg x₀ Ls fun _ => h _)
    rw [List.flatten_cons, List.map_append, flipping_append, quiet_append]
    refine Rat.le_trans (Rat.le_trans (le_of_same ?_) first) ?_
    · simp only [Nat.zero_xor, chosen]
      rw [show (fun e : Rung V => e.1 * x * (quiet x Ls.flatten * chosen c x Ls fun v => f (e.bits c ^^^ v))) =
        fun e => quiet x Ls.flatten * (e.1 * x * chosen c x Ls fun v => f (e.bits c ^^^ v)) from funext fun e => by grind, rsum_mul]
      grind
    · exact flipping_mono (fun a ha => by obtain ⟨e, he, rfl⟩ := List.mem_map.1 ha; exact ⟨unit_nonneg x₀ _, here e he⟩) fun u => ih rates fun _ => h _

/-! ## The ways -/

/-- The flips of `L` that begin at a given place. -/
def leaving (L : List (Rung V)) (o : Option V) : List (Rung V) := L.filter fun e => o.elim true fun u => e.2.1 = u

/-- The flips of `L` that end at a given place. -/
def reaching (L : List (Rung V)) (v : V) : List (Rung V) := L.filter fun e => e.2.2 = v

/-- **All ways on** from a place, or from any place. -/
def trails : List (List (Rung V)) → Option V → List (List (Rung V))
  | [], _ => [[]]
  | L :: Ls, o => (leaving L o).flatMap fun e => (trails Ls (some e.2.2)).map (e :: ·)

/-- The product of the rates of a way. -/
def worth (π : List (Rung V)) : Rat := π.foldr (fun e q => e.1 * q) 1

variable (c) in
/-- What those flips of a way change that have the letter `true`. -/
def picked : List (Rung V) → List Bool → Nat
  | [], _ => 0
  | e :: π, w => bif w.headD false then e.bits c ^^^ picked π w.tail else picked π w.tail

/-- All ways end in places of which `F` is seen. -/
def EndsIn (F : Nat) : List (List (Rung V)) → Prop
  | [] => False
  | [L] => ∀ e ∈ L, c e.2.2 = F
  | _ :: Ls => EndsIn F Ls

omit [DecidableEq V] in
theorem worth_nonneg (π : List (Rung V)) : 0 ≤ worth π := by
  induction π with
  | nil => exact (by decide : (0 : Rat) ≤ 1)
  | cons e π ih => exact Rat.mul_nonneg Rat.natCast_nonneg ih

/-- **The other flips of the same way** change the same and the two ends, of which `U` and `F` are seen. -/
theorem picked_other {F : Nat} {Ls : List (List (Rung V))} : ∀ {w : List Bool} {o : Option V} {U : Nat}, w.length = Ls.length →
    (Ls = [] → U = F) → (Ls ≠ [] → EndsIn (c := c) F Ls) → (∀ e ∈ leaving (Ls.headD []) o, c e.2.1 = U) →
    ∀ π ∈ trails Ls o, picked c π (w.map (!·)) = picked c π w ^^^ (U ^^^ F) := by
  induction Ls with
  | nil => intro w o U _ h _ _ π hπ; rw [List.mem_singleton.1 hπ, h rfl, Nat.xor_self, Nat.xor_zero]; simp only [picked]
  | cons L Ls ih =>
    intro w o U len _ h start π hπ
    obtain ⟨e, he, rest⟩ := List.mem_flatMap.1 hπ
    obtain ⟨π, onward, rfl⟩ := List.mem_map.1 rest
    cases w with
    | nil => simp at len
    | cons b w =>
      have begins : c e.2.1 = U := start e he
      have he := (List.mem_filter.1 he).1
      have rest := ih (w := w) (o := some e.2.2) (U := c e.2.2) (by simpa using len) (fun h' => by subst h'; exact h (by simp) e he)
        (fun h' => by
          have := h (by simp)
          cases Ls with
          | nil => exact absurd rfl h'
          | cons M Ls => exact this)
        (fun g hg => congrArg c (of_decide_eq_true (List.mem_filter.1 hg).2)) π onward
      simp only [picked, List.map_cons, List.headD_cons, List.tail_cons, rest]
      subst begins
      apply Nat.eq_of_testBit_eq; intro i
      cases b <;> simp only [Bool.not_false, Bool.not_true, cond_true, cond_false, Rung.bits, Nat.testBit_xor] <;>
        cases (c e.2.1).testBit i <;> cases (c e.2.2).testBit i <;> cases (picked c π w).testBit i <;> cases F.testBit i <;> rfl

/-! ## The pieces of a way, and how many ways are between their ends -/

/-- What the numbers `n` at the places of one level become at the next one: the sum over the flips of `L`. -/
def push (L : List (Rung V)) (n : V → Nat) (v : V) : Nat := nsum (reaching L v) fun e => n e.2.1 * e.1

omit [DecidableEq V] in
/-- The same, without looking where the flips end. -/
def total (L : List (Rung V)) (n : V → Nat) : Nat := nsum L fun e => n e.2.1 * e.1

/-- One way of no flips, at `u`. -/
def only (u : V) : V → Nat := fun v => if v = u then 1 else 0

/-- A piece of a way: its letter, its length, and the sum `n` over all ways from its first place to its last one. -/
abbrev Piece := Bool × Nat × Nat

/-- **The pieces of a way**, cut where the letter changes.  The first piece has the letter `b` and began `m` levels before; `n` counts the ways from
there, `t` all of them. -/
def pieces : List (List (Rung V)) → List Bool → Bool → Nat → (V → Nat) → Nat → List (Rung V) → List Piece
  | [], _, b, m, _, t, _ => [(b, m, t)]
  | _ :: _, _, _, _, _, _, [] => []
  | L :: Ls, w, b, m, n, _, e :: π =>
    if w.headD false = b then pieces Ls w.tail b (m + 1) (push L n) (total L n) π
    else (b, m, n e.2.1) :: pieces Ls w.tail (w.headD false) 1 (push L (only e.2.1)) (total L (only e.2.1)) π

/-- A product over pieces. -/
def weigh (φ : Piece → Rat) (l : List Piece) : Rat := l.foldr (fun a q => φ a * q) 1

theorem weigh_nonneg {φ : Piece → Rat} (h : ∀ a, 0 ≤ φ a) (l : List Piece) : 0 ≤ weigh φ l := by
  induction l with
  | nil => exact (by decide : (0 : Rat) ≤ 1)
  | cons a l ih => exact Rat.mul_nonneg (h a) ih

theorem weigh_mul {φ ψ χ : Piece → Rat} {l : List Piece} (h : ∀ a ∈ l, φ a * ψ a = χ a) : weigh φ l * weigh ψ l = weigh χ l := by
  induction l with
  | nil => exact Rat.mul_one 1
  | cons a l ih =>
    obtain ⟨here, h⟩ := List.forall_mem_cons.1 h
    show φ a * weigh φ l * (ψ a * weigh ψ l) = χ a * weigh χ l
    rw [← here, ← ih h]; grind

theorem weigh_pos {φ : Piece → Rat} {l : List Piece} (h : ∀ a ∈ l, 0 < φ a) : 0 < weigh φ l := by
  induction l with
  | nil => exact (by decide : (0 : Rat) < 1)
  | cons a l ih =>
    obtain ⟨here, h⟩ := List.forall_mem_cons.1 h
    exact Rat.mul_pos here (ih h)

/-- The other word has the same pieces with the other letter. -/
theorem pieces_other (Ls : List (List (Rung V))) : ∀ (w : List Bool) b m n t π, w.length = Ls.length →
    pieces Ls (w.map (!·)) (!b) m n t π = (pieces Ls w b m n t π).map fun a => (!a.1, a.2) := by
  induction Ls with
  | nil => intros; rfl
  | cons L Ls ih =>
    intro w b m n t π len
    cases w with
    | nil => simp at len
    | cons a w =>
      cases π with
      | nil => rfl
      | cons e π =>
        have short : w.length = Ls.length := by simpa using len
        simp only [pieces, List.map_cons, List.headD_cons, List.tail_cons]
        by_cases h : a = b
        · subst h; simp only [if_true, ih _ _ _ _ _ _ short]
        · have h' : ¬(!a) = !b := by cases a <;> cases b <;> simp_all
          simp only [h, h', if_false, List.map_cons, ih _ _ _ _ _ _ short]

private theorem nsum_pos {α : Type} {l : List α} {f : α → Nat} {a : α} (ha : a ∈ l) (h : 0 < f a) : 0 < nsum l f := by
  induction l with
  | nil => cases ha
  | cons b l ih =>
    rw [nsum_cons]
    rcases List.mem_cons.1 ha with rfl | ha
    · omega
    · have := ih ha; omega

/-- Between the ends of a piece of a way there is at least one way. -/
theorem pieces_pos {Ls : List (List (Rung V))} (rates : ∀ L ∈ Ls, ∀ e ∈ L, 0 < e.1) : ∀ (w : List Bool) b m n t o,
    (∀ u, (∀ v, o = some v → u = v) → 0 < n u) → 0 < t → ∀ π ∈ trails Ls o, ∀ a ∈ pieces Ls w b m n t π, 0 < a.2.2 := by
  induction Ls with
  | nil => intro w b m n t o _ ht π _ a ha; rw [List.mem_singleton.1 ha]; exact ht
  | cons L Ls ih =>
    intro w b m n t o hn ht π hπ a ha
    obtain ⟨here, rates⟩ := List.forall_mem_cons.1 rates
    obtain ⟨e, he, rest⟩ := List.mem_flatMap.1 hπ
    obtain ⟨π, onward, rfl⟩ := List.mem_map.1 rest
    obtain ⟨he, from_⟩ := List.mem_filter.1 he
    have at_ : 0 < n e.2.1 := hn _ fun v h => by subst h; exact of_decide_eq_true from_
    have next (n : V → Nat) (h : 0 < n e.2.1) : (∀ u, (∀ v, some e.2.2 = some v → u = v) → 0 < push L n u) ∧ 0 < total L n := by
      have pos : 0 < n e.2.1 * e.1 := Nat.mul_pos h (here e he)
      refine ⟨fun u hu => ?_, nsum_pos he pos⟩
      obtain rfl := hu _ rfl
      exact nsum_pos (List.mem_filter.2 ⟨he, decide_eq_true rfl⟩) pos
    simp only [pieces] at ha
    split at ha
    · exact ih rates _ _ _ _ _ _ (next n at_).1 (next n at_).2 π onward a ha
    · rcases List.mem_cons.1 ha with rfl | ha
      · exact at_
      · have one : 0 < only e.2.1 e.2.1 := by simp [only]
        exact ih rates _ _ _ _ _ _ (next _ one).1 (next _ one).2 π onward a ha

/-! ## Sums over ways -/

/-- The sum over all ways, each counted as often as `n` says for its first place. -/
def over (Ls : List (List (Rung V))) (n : V → Nat) (t : Nat) (g : List (Rung V) → Rat) : Rat :=
  match Ls with
  | [] => t * g []
  | L :: Ls => rsum L fun e => n e.2.1 * rsum (trails Ls (some e.2.2)) fun π => g (e :: π)

private theorem rsum_filter {α : Type} (l : List α) (p : α → Bool) (f : α → Rat) : rsum (l.filter p) f = rsum l fun a => if p a then f a else 0 := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.filter_cons, rsum_cons, ← ih]; split <;> simp [rsum_cons, Rat.zero_add]

private theorem filter_le {α : Type} {l : List α} (p : α → Bool) {f : α → Rat} (h : ∀ a ∈ l, 0 ≤ f a) : rsum (l.filter p) f ≤ rsum l f := by
  rw [rsum_filter]; exact rsum_le fun a ha => by split <;> first | exact Rat.le_refl | exact h a ha

theorem trails_cons (L : List (Rung V)) (Ls : List (List (Rung V))) (o : Option V) (g : List (Rung V) → Rat) :
    rsum (trails (L :: Ls) o) g = rsum (leaving L o) fun e => rsum (trails Ls (some e.2.2)) fun π => g (e :: π) := by
  rw [trails, rsum_flatMap]; exact rsum_congr fun e _ => rsum_map _ _ _

/-- **One level more.** -/
theorem over_push (L : List (Rung V)) (Ls : List (List (Rung V))) (n : V → Nat) (h : List (Rung V) → Rat) :
    rsum L (fun e => n e.2.1 * (e.1 * rsum (trails Ls (some e.2.2)) h)) = over Ls (push L n) (total L n) h := by
  cases Ls with
  | nil =>
    simp only [trails, rsum_cons, rsum_nil, Rat.add_zero, over, total, nsum_cast, Rat.natCast_mul]
    rw [Rat.mul_comm, ← rsum_mul]; exact rsum_congr fun e _ => by grind
  | cons M Ls =>
    simp only [trails_cons, over, leaving, rsum_filter, Option.elim, decide_eq_true_eq]
    have left (e : Rung V) : (n e.2.1 : Rat) * (e.1 * rsum M fun g => if g.2.1 = e.2.2 then rsum (trails Ls (some g.2.2)) fun π => h (g :: π) else 0) =
        rsum M fun g => if e.2.2 = g.2.1 then (n e.2.1 * e.1 : Rat) * rsum (trails Ls (some g.2.2)) fun π => h (g :: π) else 0 := by
      rw [← rsum_mul, ← rsum_mul]
      refine rsum_congr fun g _ => ?_
      by_cases same : e.2.2 = g.2.1
      · rw [if_pos same, if_pos same.symm, Rat.mul_assoc]
      · rw [if_neg same, if_neg fun h => same h.symm, Rat.mul_zero, Rat.mul_zero]
    have right (g : Rung V) : (push L n g.2.1 : Rat) * rsum (trails Ls (some g.2.2)) (fun π => h (g :: π)) =
        rsum L fun e => if e.2.2 = g.2.1 then (n e.2.1 * e.1 : Rat) * rsum (trails Ls (some g.2.2)) fun π => h (g :: π) else 0 := by
      rw [push, reaching, nsum_cast, rsum_filter, Rat.mul_comm, ← rsum_mul]
      refine rsum_congr fun e _ => ?_
      simp only [decide_eq_true_eq]
      split
      · rw [Rat.natCast_mul]; exact Rat.mul_comm _ _
      · exact Rat.mul_zero _
    rw [funext left, funext right, rsum_comm]

theorem leaving_only (L : List (Rung V)) (u : V) (g : Rung V → Rat) : rsum (leaving L (some u)) g = rsum L fun e => only u e.2.1 * g e := by
  rw [leaving, rsum_filter]
  refine rsum_congr fun e _ => ?_
  simp only [Option.elim, decide_eq_true_eq, only]
  split
  · exact (Rat.one_mul _).symm
  · exact (Rat.zero_mul _).symm

/-! ## Nothing is given away twice -/

/-- The share of one way in a set of its flips with the letter `true`: one of all ways between the ends of its other pieces. -/
def share : Piece → Rat
  | (true, _) => 1
  | (false, _, n) => (n : Rat)⁻¹

theorem share_nonneg : ∀ a, 0 ≤ share a
  | (true, _) => (by decide : (0 : Rat) ≤ 1)
  | (false, _, n) => by
    rcases Nat.eq_zero_or_pos n with rfl | h
    · exact (by decide +kernel : (0 : Rat) ≤ (((0 : Nat) : Rat))⁻¹)
    · exact Rat.le_of_lt (Rat.inv_pos.2 (by exact_mod_cast h))

private theorem mul_inv_le (n : Nat) : (n : Rat) * (n : Rat)⁻¹ ≤ 1 := by
  rcases Nat.eq_zero_or_pos n with rfl | h
  · rw [show (((0 : Nat) : Rat)) = 0 from rfl, Rat.zero_mul]; decide
  · exact le_of_same (Rat.mul_inv_cancel _ (Rat.ne_of_gt (by exact_mod_cast h)))

private theorem pull {α : Type} (l : List α) (a : Rat) (g h : α → Rat) (e : ∀ π, g π = a * h π) : rsum l g = a * rsum l h := by
  rw [show g = fun π => a * h π from funext e, rsum_mul]

/-- **The ways of one set share it.**  First: the piece at the beginning is free, and `n` counts the ways up to here.  Then: it is given, and the way
begins at `u`. -/
theorem shares_le (x₀ : 0 ≤ x) (Ls : List (List (Rung V))) : ∀ (w : List Bool) (f : Nat → Rat), w.length = Ls.length → (∀ v, 0 ≤ f v) →
    (∀ m n t, x ^ w.count true * over Ls n t (fun π => worth π * (weigh share (pieces Ls w false m n t π) * f (picked c π w))) ≤ lettered c x Ls w f) ∧
    ∀ u m n t, x ^ w.count true * rsum (trails Ls (some u)) (fun π => worth π * (weigh share (pieces Ls w true m n t π) * f (picked c π w))) ≤
      lettered c x Ls w f := by
  induction Ls with
  | nil =>
    intro w f len f₀
    rw [List.length_eq_zero_iff.1 len]
    refine ⟨fun m n t => ?_, fun u m n t => le_of_same ?_⟩
    · simp only [List.count_nil, Rat.pow_zero, over, worth, List.foldr_nil, pieces, weigh, List.foldr_cons, share, picked, lettered]
      have := Rat.mul_le_mul_of_nonneg_right (mul_inv_le t) (f₀ 0)
      grind
    · simp only [List.count_nil, Rat.pow_zero, trails, rsum_cons, rsum_nil, worth, List.foldr_nil, pieces, weigh, List.foldr_cons, share, picked, lettered]
      grind
  | cons L Ls ih =>
    intro w f len f₀
    cases w with
    | nil => simp at len
    | cons b w =>
      have short : w.length = Ls.length := by simpa using len
      have x_pow : 0 ≤ x ^ w.count true := Rat.pow_nonneg x₀
      -- the rest of a way, behind its first flip
      let rest (b : Bool) (m : Nat) (n : V → Nat) (t : Nat) (f : Nat → Rat) : List (Rung V) → Rat := fun π =>
        worth π * (weigh share (pieces Ls w b m n t π) * f (picked c π w))
      have rest₀ (b : Bool) (m : Nat) (n : V → Nat) (t : Nat) {f : Nat → Rat} (f₀ : ∀ v, 0 ≤ f v) (π : List (Rung V)) : 0 ≤ rest b m n t f π :=
        Rat.mul_nonneg (worth_nonneg π) (Rat.mul_nonneg (weigh_nonneg share_nonneg _) (f₀ _))
      cases b
      · have count : List.count true (false :: w) = List.count true w := by simp
        rw [lettered, List.headD_cons, cond_false, List.tail_cons, count]
        refine ⟨fun m n t => ?_, fun u m n t => ?_⟩
        · refine Rat.le_trans (le_of_same (congrArg _ ?_)) ((ih w f short f₀).1 (m + 1) (push L n) (total L n))
          rw [← over_push, over]
          refine rsum_congr fun e _ => congrArg _ ?_
          refine pull _ _ _ (rest false (m + 1) (push L n) (total L n) f) fun π => ?_
          simp only [rest, worth, List.foldr_cons, pieces, List.headD_cons, if_true, List.tail_cons, picked, cond_false]; grind
        · refine Rat.le_trans (le_of_same (congrArg _ ?_)) ((ih w f short f₀).1 1 (push L (only u)) (total L (only u)))
          rw [← over_push, trails_cons, ← leaving_only]
          refine rsum_congr fun e he => ?_
          have same : e.2.1 = u := of_decide_eq_true (List.mem_filter.1 he).2
          refine pull _ _ _ (rest false 1 (push L (only u)) (total L (only u)) f) fun π => ?_
          simp only [rest, worth, List.foldr_cons, pieces, List.headD_cons, Bool.false_eq_true, if_false, List.tail_cons, picked, cond_false, weigh, share, same]
          grind
      · have count : List.count true (true :: w) = List.count true w + 1 := by simp
        rw [lettered, List.headD_cons, cond_true, List.tail_cons, count, Rat.pow_succ]
        have later (e : Rung V) := (ih w (fun v => f (e.bits c ^^^ v)) short fun _ => f₀ _).2 e.2.2
        have scaled (e : Rung V) := Rat.mul_nonneg (unit_nonneg x₀ e.1) x_pow
        refine ⟨fun m n t => ?_, fun u m n t => ?_⟩
        · rw [over, ← rsum_mul]
          refine rsum_le fun e _ => ?_
          let g := rest true 1 (push L (only e.2.1)) (total L (only e.2.1)) fun v => f (e.bits c ^^^ v)
          have inner : rsum (trails Ls (some e.2.2)) (fun π => worth (e :: π) * (weigh share (pieces (L :: Ls) (true :: w) false m n t (e :: π)) *
              f (picked c (e :: π) (true :: w)))) = e.1 * (n e.2.1 : Rat)⁻¹ * rsum (trails Ls (some e.2.2)) g := by
            refine pull _ _ _ g fun π => ?_
            simp only [g, rest, worth, List.foldr_cons, pieces, List.headD_cons, Bool.true_eq_false, if_false, List.tail_cons, picked, cond_true, weigh, share]
            grind
          rw [inner]
          have sum₀ : 0 ≤ rsum (trails Ls (some e.2.2)) g := rsum_nonneg fun π _ => rest₀ _ _ _ _ (fun _ => f₀ _) π
          have a := Rat.mul_le_mul_of_nonneg_left (later e 1 (push L (only e.2.1)) (total L (only e.2.1))) (unit_nonneg x₀ e.1)
          have b := Rat.mul_le_mul_of_nonneg_right (mul_inv_le (n e.2.1)) (Rat.mul_nonneg (scaled e) sum₀)
          refine Rat.le_trans (Rat.le_trans (le_of_same ?_) b) (Rat.le_trans (le_of_same ?_) a)
          · grind
          · show 1 * (e.1 * x * x ^ w.count true * rsum _ g) = e.1 * x * (x ^ w.count true * rsum _ g); grind
        · rw [trails_cons, ← rsum_mul]
          refine Rat.le_trans (rsum_le (g := fun e => e.1 * x * lettered c x Ls w fun v => f (e.bits c ^^^ v)) fun e _ => ?_)
            (filter_le _ fun e _ => Rat.mul_nonneg (unit_nonneg x₀ _) (lettered_nonneg x₀ Ls w fun _ => f₀ _))
          let g := rest true (m + 1) (push L n) (total L n) fun v => f (e.bits c ^^^ v)
          have inner : rsum (trails Ls (some e.2.2)) (fun π => worth (e :: π) * (weigh share (pieces (L :: Ls) (true :: w) true m n t (e :: π)) *
              f (picked c (e :: π) (true :: w)))) = e.1 * rsum (trails Ls (some e.2.2)) g := by
            refine pull _ _ _ g fun π => ?_
            simp only [g, rest, worth, List.foldr_cons, pieces, List.headD_cons, if_true, List.tail_cons, picked, cond_true]
            grind
          rw [inner]
          refine Rat.le_trans (le_of_same ?_) (Rat.mul_le_mul_of_nonneg_left (later e (m + 1) (push L n) (total L n)) (unit_nonneg x₀ e.1))
          show x ^ w.count true * x * (e.1 * rsum _ g) = e.1 * x * (x ^ w.count true * rsum _ g); grind

/-- The pieces of a way from the near side. -/
def cut (Ls : List (List (Rung V))) (w : List Bool) (π : List (Rung V)) : List Piece := pieces Ls w (w.headD false) 0 (fun _ => 1) 1 π

/-- **All ways from the near side**, for one word. -/
theorem cut_le (x₀ : 0 ≤ x) {Ls : List (List (Rung V))} (ne : Ls ≠ []) {w : List Bool} {f : Nat → Rat} (len : w.length = Ls.length) (f₀ : ∀ v, 0 ≤ f v) :
    x ^ w.count true * rsum (trails Ls none) (fun π => worth π * (weigh share (cut Ls w π) * f (picked c π w))) ≤ lettered c x Ls w f := by
  cases Ls with
  | nil => exact absurd rfl ne
  | cons L Ls =>
    cases w with
    | nil => simp at len
    | cons b w =>
      have all : leaving L none = L := List.filter_eq_self.2 fun _ _ => rfl
      cases b
      · refine Rat.le_trans (le_of_same (congrArg _ ?_)) ((shares_le x₀ (L :: Ls) (false :: w) f len f₀).1 0 (fun _ => 1) 1)
        rw [trails_cons, all, over]
        exact rsum_congr fun e _ => (Rat.one_mul _).symm
      · have short : w.length = Ls.length := by simpa using len
        have count : List.count true (true :: w) = List.count true w + 1 := by simp
        rw [trails_cons, all, lettered, List.headD_cons, cond_true, List.tail_cons, count, Rat.pow_succ, ← rsum_mul]
        refine rsum_le fun e _ => ?_
        have later := (shares_le (c := c) x₀ Ls w (fun v => f (e.bits c ^^^ v)) short fun _ => f₀ _).2 e.2.2 1 (push L fun _ => 1) (total L fun _ => 1)
        refine Rat.le_trans (le_of_same ?_) (Rat.mul_le_mul_of_nonneg_left later (unit_nonneg x₀ e.1))
        rw [pull _ (e.1 : Rat) _ (fun π => worth π * (weigh share (pieces Ls w true 1 (push L fun _ => 1) (total L fun _ => 1) π) *
          f (e.bits c ^^^ picked c π w))) fun π => by
            simp only [worth, List.foldr_cons, cut, pieces, List.headD_cons, if_true, List.tail_cons, picked, cond_true, Nat.zero_add]; grind]
        grind

/-! ## The pairs -/

/-- `a² / b` for the pairs of a skeleton: `n` for each piece of the `k` flips, `1 / n²` for each of the others. -/
def square : Piece → Rat
  | (true, _, n) => n
  | (false, _, n) => (n : Rat)⁻¹ * (n : Rat)⁻¹

private theorem min_split {a b q : Rat} (b₀ : 0 < b) (h : q * b = a * a) (q₀ : 0 ≤ q) : a - q / 4 ≤ min a b := by
  rcases (Rat.le_total : a ≤ b ∨ b ≤ a) with le | le
  · rw [Rat.min_def, if_pos le]; grind
  · have : a - q / 4 ≤ b := by
      have sq : 0 ≤ (a / 2 - b) * (a / 2 - b) := by
        rcases (Rat.le_total : 0 ≤ a / 2 - b ∨ a / 2 - b ≤ 0) with h | h
        · exact Rat.mul_nonneg h h
        · have := Rat.mul_nonneg (show 0 ≤ -(a / 2 - b) by grind) (show 0 ≤ -(a / 2 - b) by grind); grind
      refine Rat.not_lt.1 fun lt => ?_
      have := Rat.mul_pos (show 0 < a - q / 4 - b by grind) b₀
      grind
    rw [Rat.min_def]; split
    · grind
    · exact this

theorem square_nonneg : ∀ a, 0 ≤ square a
  | (true, _, _) => Rat.natCast_nonneg
  | (false, m, n) => Rat.mul_nonneg (share_nonneg (false, m, n)) (share_nonneg (false, m, n))

private theorem letters (w : List Bool) : w.count true + w.count false = w.length ∧ (w.map (!·)).count false = w.count true ∧
    (w.map (!·)).count true = w.count false := by
  induction w with
  | nil => exact ⟨rfl, rfl, rfl⟩
  | cons b w ih =>
    obtain ⟨h₁, h₂, h₃⟩ := ih
    rw [List.map_cons]
    cases b
    · refine ⟨?_, ?_, ?_⟩
      · rw [List.count_cons_self, List.count_cons_of_ne (by decide), List.length_cons, ← Nat.add_assoc, h₁]
      · show List.count false (true :: _) = _; rw [List.count_cons_of_ne (by decide), List.count_cons_of_ne (by decide), h₂]
      · show List.count true (true :: _) = _; rw [List.count_cons_self, List.count_cons_self, h₃]
    · refine ⟨?_, ?_, ?_⟩
      · rw [List.count_cons_self, List.count_cons_of_ne (by decide), List.length_cons, Nat.add_right_comm, h₁]
      · show List.count false (false :: _) = _; rw [List.count_cons_self, List.count_cons_self, h₂]
      · show List.count true (false :: _) = _; rw [List.count_cons_of_ne (by decide), List.count_cons_of_ne (by decide), h₃]

/-- **All straight ways, in pairs of sets.** -/
theorem HasPairs.straight {Ls : List (List (Rung V))} {U F k : Nat} (x₀ : 0 < x) (rates : ∀ L ∈ Ls, ∀ e ∈ L, 0 < e.1 ∧ e.1 * x ≤ 1)
    (starts : ∀ e ∈ Ls.headD [], c e.2.1 = U) (ends : EndsIn (c := c) F Ls) (len : Ls.length + 1 = 2 * k) (k₂ : 2 ≤ k) {A : Rat} (A₀ : 0 ≤ A)
    (le : A ≤ quiet x Ls.flatten * (x ^ k * rsum (words Ls.length k) (fun w => rsum (trails Ls none) fun π => worth π * weigh share (cut Ls w π)) -
      x ^ (k + 1) / 4 * rsum (words Ls.length k) (fun w => rsum (trails Ls none) fun π => worth π * weigh square (cut Ls w π)))) :
    HasPairs (flipping (Ls.flatten.map fun e => (e.1 * x, e.bits c))) (U ^^^ F) A := by
  have x₀' := Rat.le_of_lt x₀
  let q := quiet x Ls.flatten
  have q₀ : 0 ≤ q := quiet_nonneg fun e he => by
    obtain ⟨M, hM, he⟩ := List.mem_flatten.1 he; exact (rates M hM e he).2
  have ne : Ls ≠ [] := fun h => by subst h; simp at len; omega
  let a (w : List Bool) (π : List (Rung V)) : Rat := x ^ k * weigh share (cut Ls w π)
  let b (w : List Bool) (π : List (Rung V)) : Rat := x ^ (k - 1) * weigh share (cut Ls (w.map (!·)) π)
  have a₀ (w π) : 0 ≤ a w π := Rat.mul_nonneg (Rat.pow_nonneg x₀') (weigh_nonneg share_nonneg _)
  have b₀ (w π) : 0 ≤ b w π := Rat.mul_nonneg (Rat.pow_nonneg x₀') (weigh_nonneg share_nonneg _)
  have min₀ (w π) : 0 ≤ min (a w π) (b w π) := by rw [Rat.min_def]; split <;> first | exact a₀ w π | exact b₀ w π
  have min_a (w π) : min (a w π) (b w π) ≤ a w π := by rw [Rat.min_def]; split <;> grind
  have min_b (w π) : min (a w π) (b w π) ≤ b w π := by rw [Rat.min_def]; split <;> grind
  suffices HasPairs (flipping (Ls.flatten.map fun e => (e.1 * x, e.bits c))) (U ^^^ F)
      (q * rsum (words Ls.length k) fun w => rsum (trails Ls none) fun π => worth π * min (a w π) (b w π)) by
    refine this.less A₀ (Rat.le_trans le (Rat.mul_le_mul_of_nonneg_left ?_ q₀))
    refine Rat.le_trans (le_of_same (b := rsum (words Ls.length k) fun w => rsum (trails Ls none) fun π =>
      worth π * (a w π - x ^ (k + 1) * weigh square (cut Ls w π) / 4)) ?_) (rsum_le fun w hw => rsum_le fun π hπ =>
        Rat.mul_le_mul_of_nonneg_left (min_split ?_ ?_ ?_) (worth_nonneg π))
    · have minus {α : Type} (l : List α) (g h : α → Rat) : rsum l g - rsum l h = rsum l fun a => g a - h a := by
        induction l with
        | nil => simp only [rsum_nil]; grind
        | cons a l ih => simp only [rsum_cons, ← ih]; grind
      rw [← rsum_mul, ← rsum_mul, minus]
      refine rsum_congr fun w _ => ?_
      rw [← rsum_mul, ← rsum_mul, minus]
      exact rsum_congr fun π _ => by simp only [a]; grind
    · -- each piece has a way
      have pos := pieces_pos (fun L hL e he => (rates L hL e he).1) (w.map (!·)) ((w.map (!·)).headD false) 0 (fun _ => 1) 1 none
        (fun _ _ => Nat.one_pos) (by decide) π hπ
      refine Rat.mul_pos (Rat.pow_pos x₀) (weigh_pos fun p hp => ?_)
      have := pos p hp
      match p, this with
      | (true, _), _ => exact (by decide : (0 : Rat) < 1)
      | (false, _, n), h => exact Rat.inv_pos.2 (by exact_mod_cast h)
    · have pos := pieces_pos (fun L hL e he => (rates L hL e he).1) w (w.headD false) 0 (fun _ => 1) 1 none (fun _ _ => Nat.one_pos) (by decide) π hπ
      obtain ⟨hw, count⟩ := mem_words hw
      have swap : cut Ls (w.map (!·)) π = (cut Ls w π).map fun p => (!p.1, p.2) := by
        have head : (w.map (!·)).headD false = !w.headD false := by cases w with | nil => simp at hw; exact absurd (List.length_eq_zero_iff.1 hw.symm) ne | cons _ _ => rfl
        rw [cut, head]; exact pieces_other Ls w _ _ _ _ _ hw
      have product : weigh square (cut Ls w π) * weigh share (cut Ls (w.map (!·)) π) = weigh share (cut Ls w π) * weigh share (cut Ls w π) := by
        have mapped : weigh share ((cut Ls w π).map fun p => (!p.1, p.2)) = weigh (fun p => share (!p.1, p.2)) (cut Ls w π) := by
          simp only [weigh, List.foldr_map]
        rw [swap, mapped, weigh_mul (χ := fun p => share p * share p) (fun p hp => ?_), weigh_mul fun _ _ => rfl]
        have := pos p hp
        match p, this with
        | (true, _, n), h => exact (Rat.mul_inv_cancel (n : Rat) (Rat.ne_of_gt (by exact_mod_cast h))).trans (Rat.mul_one 1).symm
        | (false, _, n), _ => exact Rat.mul_one _
      show x ^ (k + 1) * _ * (x ^ (k - 1) * _) = x ^ k * _ * (x ^ k * _)
      obtain ⟨j, rfl⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
      rw [Nat.add_sub_cancel, Rat.pow_succ x (j + 1), Rat.pow_succ x j]
      grind
    · exact Rat.mul_nonneg (Rat.pow_nonneg x₀') (weigh_nonneg square_nonneg _)
  -- the pairs
  refine ⟨(words Ls.length k).flatMap fun w => (trails Ls none).map fun π => (q * (worth π * min (a w π) (b w π)), picked c π w), fun p hp => ?_, ?_, fun f f₀ => ?_⟩
  · obtain ⟨w, -, hp⟩ := List.mem_flatMap.1 hp
    obtain ⟨π, -, rfl⟩ := List.mem_map.1 hp
    exact Rat.mul_nonneg q₀ (Rat.mul_nonneg (worth_nonneg π) (min₀ w π))
  · rw [rsum_flatMap, ← rsum_mul]
    exact rsum_congr fun w _ => by rw [rsum_map, rsum_mul]
  · rw [rsum_flatMap]
    have both : ∀ w ∈ words Ls.length k, rsum ((trails Ls none).map fun π => (q * (worth π * min (a w π) (b w π)), picked c π w))
        (fun p => p.1 * (f p.2 + f (p.2 ^^^ (U ^^^ F)))) ≤ q * (lettered c x Ls w f + lettered c x Ls (w.map (!·)) f) := fun w hw => by
      obtain ⟨hw, count⟩ := mem_words hw
      obtain ⟨two, neg, neg'⟩ := letters w
      have first := cut_le (c := c) x₀' ne hw f₀
      have second := cut_le (c := c) x₀' ne (w := w.map (!·)) (by rw [List.length_map, hw]) f₀
      rw [count, ← rsum_mul] at first
      rw [neg', show w.count false = k - 1 by omega, ← rsum_mul] at second
      rw [rsum_map]
      refine Rat.le_trans (le_of_same (b := q * (rsum (trails Ls none) (fun π => worth π * min (a w π) (b w π) * f (picked c π w)) +
        rsum (trails Ls none) fun π => worth π * min (a w π) (b w π) * f (picked c π w ^^^ (U ^^^ F)))) ?_) (Rat.mul_le_mul_of_nonneg_left
          (add_le' (Rat.le_trans (rsum_le fun π _ => ?_) first) (Rat.le_trans (rsum_le fun π hπ => ?_) second)) q₀)
      · rw [← rsum_add, ← rsum_mul]; exact rsum_congr fun π _ => by grind
      · have := Rat.mul_le_mul_of_nonneg_left (min_a w π) (Rat.mul_nonneg (worth_nonneg π) (f₀ (picked c π w)))
        simp only [a] at this ⊢; grind
      · rw [picked_other hw (fun h => absurd h ne) (fun _ => ends) (fun e he => starts e (List.mem_filter.1 he).1) π hπ]
        have := Rat.mul_le_mul_of_nonneg_left (min_b w π) (Rat.mul_nonneg (worth_nonneg π) (f₀ (picked c π w ^^^ (U ^^^ F))))
        simp only [b] at this ⊢; grind
    refine Rat.le_trans (rsum_le both) (Rat.le_trans ?_ (chosen_le x₀' (fun L hL e he => (rates L hL e he).2) f₀))
    rw [rsum_mul]
    refine Rat.mul_le_mul_of_nonneg_left ?_ q₀
    rw [rsum_add, words_true, words_false Ls.length k fun w => lettered c x Ls w f, ← rsum_add, chosen_lettered]
    refine rsum_le fun w hw => ?_
    have := mem_allWords hw
    have m₀ := lettered_nonneg (c := c) x₀' Ls w f₀
    split <;> split <;> first | omega | (simp only [Rat.add_zero, Rat.zero_add]; first | exact Rat.le_refl | exact m₀)

end
end LerProof.Memory.Ways
