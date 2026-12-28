import LerProof.Binomial
import LerProof.Channel
/-!
# Drawing failures

A certificate lists sets of marks, `𝓕`, such that every failure contains one of them, and the sum `U` of the products of
their prices is an upper bound for the logical error rate.  It is too large, because many failures contain several of the
sets, and because a pattern can contain one of them and still be no failure.  The same list can be used to *draw* patterns of
faults, and failures are not rare among them.  One draw has four steps.

1. Choose a set `F` from the list, with the product of the prices of its marks, divided by `U`, as the probability.
2. For each mark in `F` choose a noisy operation and a fault of it that flips the mark, with the probability of the fault,
   divided by the price of the mark, as the probability.  Two marks cannot choose the same operation.
3. All other operations have a fault, or none, as in the circuit.
4. Let `many` be the number of ways in which the pattern could have been found, that is, the number of choices of a set from
   the list and of a different operation for each of its marks that has flipped it.  Accept the pattern with the probability
   `1 / many`.

The probabilities in the steps 1 and 2 may add up to less than one.  With the remaining probability the draw is void.

A pattern that can be found in many ways is drawn more often, and accepted more rarely, and this cancels: *the probability
that a draw is accepted and has a property `A` is the probability of `A` in the circuit, divided by `U`* (`draw_law`).  Here
every pattern with the property has to contain one of the sets.  So the share of failures among the draws tells how much of
`U` is really there, no matter how small `U` is.
-/
namespace LerProof
open DecoderProof

/-! ## Random values -/

/-- A random value, described by the expected value of each function of it. -/
abbrev Chance (α : Type) : Type := (α → Rat) → Rat

namespace Chance
variable {α β : Type}

/-- One step after the other. -/
instance : Monad Chance where
  pure a := fun g => g a
  bind x f := fun g => x fun a => f a g

/-- An item of the list `l`.  Item `a` is chosen with the probability `p a`, and none with the remaining probability. -/
def choose (l : List α) (p : α → Rat) : Chance (Option α) := fun g =>
  rsum l (fun a => p a * g (some a)) + (1 - rsum l p) * g none

/-- The probability of an event. -/
noncomputable def Pr (x : Chance α) (A : α → Prop) : Rat := x fun a => ind (A a)

end Chance

/-! ## The law of one draw -/

namespace Drawn
open Chance

/-- How many operations have flipped each mark. -/
abbrev Tally := Nat → Nat

/-- One more operation, which has flipped the given mark, if any. -/
def Tally.add (n : Tally) (mark : Option Nat) : Tally := fun i => if mark = some i then n i + 1 else n i

/-- Without one of the operations that have flipped mark `i`. -/
def Tally.less (n : Tally) (i : Nat) : Tally := fun j => if j = i then n j - 1 else n j

/-- The noise of the circuit: each operation has one of its faults, or none, independently of the others. -/
def noise (den : Nat) : List Channel → Chance Tally
  | [] => return fun _ => 0
  | c :: cs => do
    let fault ← choose c fun a => a.1 / den
    let n ← noise den cs
    return n.add (fault.bind (·.2))

/-- Steps 2 and 3.  Each mark in `F` takes one of the operations that are left, and the noise acts on the others. -/
def forced (den : Nat) (q : Nat → Rat) : List Nat → List Channel → Chance (Option Tally)
  | [], cs => do return some (← noise den cs)
  | i :: F, cs => do
    let some k ← choose (List.range cs.length) fun k => share i (cs.getD k []) / den / q i | return none
    let some n ← forced den q F (cs.eraseIdx k) | return none
    return some (n.add (some i))

/-- In how many ways the marks in `F` can be given to different operations that have flipped them.  Without repetitions in
`F` this is the product of the numbers `n i`. -/
def ways : List Nat → Tally → Nat
  | [], _ => 1
  | i :: F, n => n i * ways F (n.less i)

/-- In how many ways a pattern can be found. -/
def many (𝓕 : List (List Nat)) (n : Tally) : Nat := (𝓕.map fun F => ways F n).sum

/-- **One draw**, for the prices `q` and the bound `U`.  The result is `none` if the draw is void or not accepted. -/
def draw (den : Nat) (q : Nat → Rat) (U : Rat) (𝓕 : List (List Nat)) (cs : List Channel) : Chance (Option Tally) := do
  let some F ← choose 𝓕 fun F => wgt q F / U | return none
  let some n ← forced den q F cs | return none
  let some _ ← choose [()] fun _ => 1 / many 𝓕 n | return none
  return some n

/-- The draw is accepted, and the pattern has the property `A`. -/
def Accepted (A : Tally → Prop) : Option Tally → Prop
  | none => False
  | some n => A n

/-- The marks that were flipped an odd number of times. -/
def Tally.odd (n : Tally) : Choice := fun i => n i % 2 == 1

end Drawn

/-! ## Expected values -/

namespace Chance
variable {α β : Type} {x : Chance α}

/-- Expected values of sums and multiples. -/
structure Linear (x : Chance α) : Prop where
  add : ∀ g h : α → Rat, x (fun a => g a + h a) = x g + x h
  mul : ∀ (c : Rat) (g : α → Rat), x (fun a => c * g a) = c * x g

/-- The probabilities are not negative, and they add up to one. -/
structure Proper (x : Chance α) : Prop extends x.Linear where
  one : x (fun _ => 1) = 1
  mono : ∀ {g h : α → Rat}, (∀ a, g a ≤ h a) → x g ≤ x h

theorem Linear.zero (h : x.Linear) : x (fun _ => 0) = 0 := by
  have := h.mul 0 fun _ => 0
  simp only [Rat.zero_mul] at this; exact this

/-- The expected value of a sum over a list. -/
theorem Linear.rsum (h : x.Linear) {γ : Type} (l : List γ) (f : γ → α → Rat) :
    x (fun a => rsum l fun c => f c a) = LerProof.rsum l fun c => x (f c) := by
  induction l with
  | nil => exact h.zero
  | cons c l ih => simp only [rsum_cons, h.add, ih]

section
variable (h : x.Proper) (A B : α → Prop)
include h

theorem Proper.pr_mono {A B : α → Prop} (hAB : ∀ a, A a → B a) : x.Pr A ≤ x.Pr B := h.mono fun a => ind_mono (hAB a)

theorem Proper.pr_nonneg : 0 ≤ x.Pr A := h.toLinear.zero ▸ h.mono fun _ => ind_nonneg _

theorem Proper.pr_le_one : x.Pr A ≤ 1 := h.one ▸ h.mono fun _ => ind_le_one _

/-- An event and its opposite. -/
theorem Proper.pr_not : x.Pr (fun a => ¬ A a) = 1 - x.Pr A := by
  have sum := h.add (fun a => ind (A a)) fun a => ind (¬ A a)
  have (a : α) : ind (A a) + ind (¬ A a) = 1 := by
    by_cases hA : A a
    · rw [ind_true hA, ind_false (not_not_intro hA), Rat.add_zero]
    · rw [ind_false hA, ind_true hA, Rat.zero_add]
  simp only [this, h.one] at sum
  show x (fun a => ind (¬ A a)) = 1 - x fun a => ind (A a)
  grind

/-- One of two events. -/
theorem Proper.pr_or : x.Pr (fun a => A a ∨ B a) ≤ x.Pr A + x.Pr B := by
  show _ ≤ x (fun a => ind (A a)) + x fun a => ind (B a)
  rw [← h.add]
  refine h.mono fun a => ?_
  have := ind_nonneg (A a); have := ind_nonneg (B a)
  by_cases hA : A a
  · rw [ind_true (Or.inl hA), ind_true hA]; grind
  · by_cases hB : B a
    · rw [ind_true (Or.inr hB), ind_true hB]; grind
    · rw [ind_false fun c => c.elim hA hB]; grind

end

theorem pure_proper (a : α) : (pure a : Chance α).Proper := ⟨⟨fun _ _ => rfl, fun _ _ => rfl⟩, rfl, fun h => h a⟩

theorem bind_linear (hx : x.Linear) {f : α → Chance β} (hf : ∀ a, (f a).Linear) : (x >>= f).Linear where
  add g h := by
    show x (fun a => f a fun b => g b + h b) = _
    simp only [(hf _).add]; exact hx.add _ _
  mul c g := by
    show x (fun a => f a fun b => c * g b) = _
    simp only [(hf _).mul]; exact hx.mul _ _

theorem bind_proper (hx : x.Proper) {f : α → Chance β} (hf : ∀ a, (f a).Proper) : (x >>= f).Proper where
  toLinear := bind_linear hx.toLinear fun a => (hf a).toLinear
  one := by
    show x (fun a => f a fun _ => 1) = 1
    simp only [(hf _).one]; exact hx.one
  mono h := hx.mono fun a => (hf a).mono h

theorem choose_linear (l : List α) (p : α → Rat) : (choose l p).Linear where
  add g h := by simp only [choose, Rat.mul_add, rsum_add]; grind
  mul c g := by
    have (a : α) : p a * (c * g (some a)) = c * (p a * g (some a)) := by grind
    simp only [choose, this, rsum_mul]; grind

theorem choose_proper {l : List α} {p : α → Rat} (h₀ : ∀ a ∈ l, 0 ≤ p a) (h₁ : rsum l p ≤ 1) : (choose l p).Proper where
  toLinear := choose_linear l p
  one := by simp only [choose, Rat.mul_one]; grind
  mono {g h} le := by
    have some := rsum_le fun a ha => Rat.mul_le_mul_of_nonneg_left (le (some a)) (h₀ a ha)
    have none := Rat.mul_le_mul_of_nonneg_left (le none) (show 0 ≤ 1 - rsum l p by grind)
    simp only [choose]; grind

end Chance

namespace Drawn
open Chance

variable {den : Nat} {q : Nat → Rat} {U : Rat} {𝓕 : List (List Nat)} {cs : List Channel}

/-! ## The noise -/

@[simp] private theorem add_none (n : Tally) : n.add none = n := by funext i; simp [Tally.add]

/-- The expected value for one more operation. -/
private theorem noise_cons (den : Nat) (c : Channel) (cs : List Channel) (g : Tally → Rat) :
    noise den (c :: cs) g = rsum c (fun a => (a.1 : Rat) / den * noise den cs fun n => g (n.add a.2)) +
      (1 - rsum c fun a => (a.1 : Rat) / den) * noise den cs g := by
  show rsum c (fun a => (a.1 : Rat) / den * noise den cs fun n => g (n.add a.2)) +
      (1 - rsum c fun a => (a.1 : Rat) / den) * noise den cs (fun n => g (n.add none)) = _
  simp only [add_none]

theorem noise_linear (den : Nat) (cs : List Channel) : (noise den cs).Linear := by
  induction cs with
  | nil => exact (pure_proper _).toLinear
  | cons c cs ih => exact bind_linear (choose_linear _ _) fun _ => bind_linear ih fun _ => (pure_proper _).toLinear

private theorem rsum_mass (den : Nat) (c : Channel) : rsum c (fun a => (a.1 : Rat) / den) = (mass c : Rat) / den := by
  induction c with
  | nil => rw [rsum_nil, mass, Rat.div_def]; exact (Rat.zero_mul _).symm
  | cons a c ih => rw [rsum_cons, ih, mass, Rat.natCast_add]; grind

/-- The options of an operation have proper probabilities. -/
theorem noise_proper (h : Exclusive den cs) : (noise den cs).Proper := by
  induction cs with
  | nil => exact pure_proper _
  | cons c cs ih =>
    obtain ⟨hc, hs⟩ := List.forall_mem_cons.1 h.2
    exact bind_proper (choose_proper (fun a _ => ratio_nonneg a.1 den) (rsum_mass den c ▸ (ratio_unit h.1 hc).2))
      fun _ => bind_proper (ih ⟨h.1, hs⟩) fun _ => pure_proper _

/-- `noise` and `flipped` describe the same law. -/
theorem noise_odd (den : Nat) (f : Choice → Rat) (cs : List Channel) :
    noise den cs (fun n => f n.odd) = flipped den f cs quiet := by
  have one (f : Choice → Rat) (y : Choice) (c : Channel) (rest : Rat) : oneEdge den f y c rest =
      rsum c (fun a => (a.1 : Rat) / den * f (toggle y a.2)) + (rest - rsum c fun a => (a.1 : Rat) / den) * f y := by
    induction c generalizing rest with
    | nil => simp only [oneEdge, rsum_nil]; grind
    | cons a c ih => simp only [oneEdge, rsum_cons, ih]; grind
  have from_ (y : Choice) : noise den cs (fun n => f fun i => y i ^^ n.odd i) = flipped den f cs y := by
    induction cs generalizing y with
    | nil => show f _ = f y; congr 1; funext i; simp [Tally.odd]
    | cons c cs ih =>
      have step (o : Option Nat) (n : Tally) (i : Nat) : (y i ^^ (n.add o).odd i) = (toggle y o i ^^ n.odd i) := by
        cases o with
        | none => simp [toggle]
        | some j =>
          by_cases h : j = i
          · subst h
            have : ((n j + 1) % 2 == 1) = !(n j % 2 == 1) := by
              rcases Nat.mod_two_eq_zero_or_one (n j) with e | e <;> simp [Nat.add_mod, e]
            simp [toggle, put, Tally.add, Tally.odd, this]
          · simp [toggle, put, Tally.add, Tally.odd, h, Ne.symm h]
      rw [noise_cons, flipped, one]
      simp only [step, ih]
  have := from_ quiet
  simpa [quiet] using this

/-! ## Marks that take operations -/

/-- **The step from one mark to its operation.**  Choose an operation that flips mark `i`, and let the noise act on the
others.  Compared to the noise on all operations, a pattern has the chance of `n i` such choices. -/
private theorem noise_taken (den i : Nat) (cs : List Channel) (g : Tally → Rat) :
    rsum (List.range cs.length) (fun k => (share i (cs.getD k []) : Rat) / den *
      noise den (cs.eraseIdx k) fun n => g (n.add (some i))) = noise den cs fun n => n i * g n := by
  induction cs generalizing g with
  | nil => show 0 = ((0 : Nat) : Rat) * g _; exact (Rat.zero_mul _).symm
  | cons c cs ih =>
    have swap (n : Tally) (o : Option Nat) : (n.add (some i)).add o = (n.add o).add (some i) := by
      funext j; simp only [Tally.add]; grind
    -- the other operations take the mark
    have later : rsum (List.range cs.length) (fun k => (share i (cs.getD k []) : Rat) / den *
          noise den (c :: cs.eraseIdx k) fun n => g (n.add (some i))) =
        rsum c (fun a => (a.1 : Rat) / den * noise den cs fun n => n i * g (n.add a.2)) +
          (1 - rsum c fun a => (a.1 : Rat) / den) * noise den cs fun n => n i * g n := by
      have parts (k : Nat) : (share i (cs.getD k []) : Rat) / den *
            noise den (c :: cs.eraseIdx k) (fun n => g (n.add (some i))) =
          rsum c (fun a => (a.1 : Rat) / den * ((share i (cs.getD k []) : Rat) / den *
              noise den (cs.eraseIdx k) fun n => g ((n.add (some i)).add a.2))) +
            (1 - rsum c fun a => (a.1 : Rat) / den) * ((share i (cs.getD k []) : Rat) / den *
              noise den (cs.eraseIdx k) fun n => g (n.add (some i))) := by
        have (a : Nat × Option Nat) (s t u : Rat) : s * (t * u) = t * (s * u) := by grind
        rw [noise_cons, Rat.mul_add, ← rsum_mul]
        simp only [swap]
        congr 1
        · exact rsum_congr fun a _ => this a _ _ _
        · exact this (0, none) _ _ _
      simp only [parts, rsum_add, rsum_mul, ih]
      rw [rsum_comm]
      simp only [rsum_mul, fun a : Nat × Option Nat => ih fun n => g (n.add a.2)]
    -- the first operation takes it
    have first (x : Rat) :
        rsum c (fun a => if a.2 = some i then (a.1 : Rat) / den * x else 0) = (share i c : Rat) / den * x := by
      clear later
      induction c with
      | nil => rw [rsum_nil, share, Rat.div_def]; grind
      | cons a c ih => rw [rsum_cons, ih, share, Rat.natCast_add]; split <;> grind
    have gain (a : Nat × Option Nat) : (a.1 : Rat) / den * noise den cs (fun n => ((n.add a.2) i : Nat) * g (n.add a.2)) =
        (if a.2 = some i then (a.1 : Rat) / den * noise den cs (fun n => g (n.add (some i))) else 0) +
          (a.1 : Rat) / den * noise den cs fun n => n i * g (n.add a.2) := by
      split
      · rename_i h
        rw [h, ← Rat.mul_add, ← (noise_linear den cs).add]
        congr 2; funext n
        rw [show (n.add (some i)) i = n i + 1 by simp [Tally.add], Rat.natCast_add]; grind
      · rename_i h
        rw [Rat.zero_add]; congr 2; funext n
        rw [show (n.add a.2) i = n i by simp [Tally.add, h]]
    rw [List.length_cons, List.range_succ_eq_map, rsum_cons, rsum_map, noise_cons]
    simp only [List.getD_cons_zero, List.eraseIdx_cons_zero, List.getD_cons_succ, List.eraseIdx_cons_succ,
      Nat.succ_eq_add_one]
    rw [later, rsum_congr fun a _ => gain a, rsum_add, first]; grind

/-- Steps 2 and 3, with one more mark. -/
private theorem forced_cons (i : Nat) (F : List Nat) (cs : List Channel) (g : Option Tally → Rat) :
    forced den q (i :: F) cs g = rsum (List.range cs.length) (fun k => (share i (cs.getD k []) : Rat) / den / q i *
        forced den q F (cs.eraseIdx k) fun r => g (r.map (·.add (some i)))) +
      (1 - rsum (List.range cs.length) fun k => (share i (cs.getD k []) : Rat) / den / q i) * g none := by
  have (k : Nat) : (forced den q F (cs.eraseIdx k) fun r => g (r.map (·.add (some i)))) =
      forced den q F (cs.eraseIdx k) fun r => (match r with
        | some n => pure (some (n.add (some i)))
        | _ => pure none : Chance (Option Tally)) g := by
    congr 1; funext r; cases r <;> rfl
  simp only [this]; rfl

private theorem load_erase (i : Nat) (cs : List Channel) (k : Nat) : load i (cs.eraseIdx k) ≤ load i cs := by
  induction cs generalizing k with
  | nil => exact Nat.le_refl _
  | cons c cs ih =>
    cases k with
    | zero => exact Nat.le_add_left _ _
    | succ k => exact Nat.add_le_add_left (ih k) _

private theorem share_load (i : Nat) (cs : List Channel) (k : Nat) : share i (cs.getD k []) ≤ load i cs := by
  induction cs generalizing k with
  | nil => exact Nat.zero_le _
  | cons c cs ih =>
    cases k with
    | zero => exact Nat.le_add_right _ _
    | succ k => exact Nat.le_trans (ih k) (Nat.le_add_left _ _)

private theorem ratio_mono {a b : Nat} (h : a ≤ b) (den : Nat) : (a : Rat) / den ≤ (b : Rat) / den := by
  obtain ⟨c, rfl⟩ := Nat.exists_eq_add_of_le h
  have := ratio_nonneg c den
  rw [Rat.natCast_add]; grind

/-- The price of a mark cancels.  If the price is zero, no fault flips the mark. -/
private theorem price_cancel {a b x : Rat} (h₀ : 0 ≤ a) (h : a ≤ x) : x * (a / x * b) = a * b := by
  by_cases hx : x = 0
  · have : a = 0 := Rat.le_antisymm (hx ▸ h) h₀
    rw [this, hx]; grind
  · grind

/-- **Steps 2 and 3.**  After the product of the prices is taken out, a pattern has the chance of `ways F n` choices. -/
theorem forced_eq (hq : ∀ i, (load i cs : Rat) / den ≤ q i) (F : List Nat) {g : Option Tally → Rat}
    (hg : g none = 0) : wgt q F * forced den q F cs g = noise den cs fun n => ways F n * g (some n) := by
  induction F generalizing cs g with
  | nil =>
    show 1 * noise den cs (fun n => g (some n)) = noise den cs fun n => ((1 : Nat) : Rat) * g (some n)
    simp only [Rat.one_mul, show ((1 : Nat) : Rat) = 1 from rfl]
  | cons i F ih =>
    have rest (k : Nat) := ih (cs := cs.eraseIdx k) (g := fun r => g (r.map (·.add (some i))))
      (fun j => Rat.le_trans (ratio_mono (load_erase j cs k) den) (hq j)) hg
    have back (n : Tally) : (n.add (some i)).less i = n := by
      funext j; by_cases h : j = i
      · subst h; simp [Tally.add, Tally.less]
      · simp [Tally.add, Tally.less, h, Ne.symm h]
    have (k : Nat) : wgt q (i :: F) * ((share i (cs.getD k []) : Rat) / den / q i *
          forced den q F (cs.eraseIdx k) fun r => g (r.map (·.add (some i)))) =
        (share i (cs.getD k []) : Rat) / den * noise den (cs.eraseIdx k) fun n =>
          (fun n => ways F (n.less i) * g (some n)) (n.add (some i)) := by
      have paid := Rat.le_trans (ratio_mono (share_load i cs k) den) (hq i)
      have cancel := price_cancel (b := wgt q F * forced den q F (cs.eraseIdx k) fun r => g (r.map (·.add (some i))))
        (ratio_nonneg _ _) paid
      simp only [back]
      have rest := rest k
      simp only [Option.map_some] at rest
      rw [← rest, ← cancel, wgt]; grind
    rw [forced_cons, hg, Rat.mul_zero, Rat.add_zero, ← rsum_mul, rsum_congr fun k _ => this k,
      noise_taken den i cs fun n => ways F (n.less i) * g (some n)]
    congr 1; funext n
    rw [ways, Rat.natCast_mul]; grind

/-! ## The identity -/

/-- The sum of natural numbers, as a fraction. -/
private theorem rsum_cast {α : Type} (l : List α) (f : α → Nat) : rsum l (fun a => (f a : Rat)) = ((l.map f).sum : Nat) := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [rsum_cons, ih, List.map_cons, List.sum_cons, Rat.natCast_add]

/-- The expected value for one draw, if a void draw counts nothing. -/
theorem draw_eq (hq : ∀ i, (load i cs : Rat) / den ≤ q i) {g : Option Tally → Rat} (hg : g none = 0) :
    draw den q U 𝓕 cs g = (noise den cs fun n => if many 𝓕 n = 0 then 0 else g (some n)) / U := by
  -- step 4
  let accept (r : Option Tally) : Rat := r.elim 0 fun n => 1 / (many 𝓕 n : Rat) * g (some n)
  have expand : draw den q U 𝓕 cs g =
      rsum 𝓕 (fun F => wgt q F / U * forced den q F cs accept) + (1 - rsum 𝓕 fun F => wgt q F / U) * g none := by
    have (F : List Nat) : forced den q F cs accept = forced den q F cs fun r => (match r with
        | some n => do
          let some _ ← choose [()] fun _ => 1 / (many 𝓕 n : Rat) | return none
          return some n
        | _ => pure none : Chance (Option Tally)) g := by
      congr 1; funext r
      cases r with
      | none => exact hg.symm
      | some n =>
        show _ = rsum [()] (fun _ => 1 / (many 𝓕 n : Rat) * g (some n)) +
          (1 - rsum [()] fun _ => 1 / (many 𝓕 n : Rat)) * g none
        rw [hg]; simp only [rsum_cons, rsum_nil, accept, Option.elim_some]; grind
    simp only [this]; rfl
  have (F : List Nat) : wgt q F / U * forced den q F cs accept =
      1 / U * noise den cs fun n => ways F n * accept (some n) := by
    rw [← forced_eq hq F rfl]; grind
  rw [expand, hg, Rat.mul_zero, Rat.add_zero]
  simp only [this, rsum_mul]
  rw [← (noise_linear den cs).rsum]
  have (n : Tally) : rsum 𝓕 (fun F => (ways F n : Rat) * accept (some n)) = if many 𝓕 n = 0 then 0 else g (some n) := by
    simp only [fun F => Rat.mul_comm (ways F n : Rat) (accept (some n)), rsum_mul, rsum_cast]
    rw [show ((𝓕.map fun F => ways F n).sum) = many 𝓕 n from rfl,
      show accept (some n) = 1 / (many 𝓕 n : Rat) * g (some n) from rfl]
    split
    · rename_i h; rw [h]; exact Rat.mul_zero _
    · rename_i h
      have : (many 𝓕 n : Rat) ≠ 0 := by exact_mod_cast h
      grind
  simp only [this]; grind

/-- A set without repetitions can be found in every pattern that contains it. -/
theorem ways_pos {F : List Nat} (hF : F.Nodup) {n : Tally} (h : ∀ i ∈ F, 0 < n i) : 0 < ways F n := by
  induction F generalizing n with
  | nil => exact Nat.one_pos
  | cons i F ih =>
    obtain ⟨hi, hF⟩ := List.nodup_cons.1 hF
    refine Nat.mul_pos (h i (by simp)) (ih hF fun j hj => ?_)
    have : j ≠ i := fun e => hi (e ▸ hj)
    rw [Tally.less, if_neg this]; exact h j (by simp [hj])

/-- **The law of one draw.**  Let the price of each mark cover the faults that flip it, and let every pattern with the
property `A` contain one of the sets.  Then the probability that a draw is accepted and has the property `A` is the
probability of `A` in the circuit, divided by `U`. -/
theorem draw_law (hq : ∀ i, (load i cs : Rat) / den ≤ q i) {A : Tally → Prop}
    (hA : ∀ n, A n → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, 0 < n i) :
    (draw den q U 𝓕 cs).Pr (Accepted A) = (noise den cs).Pr A / U := by
  show draw den q U 𝓕 cs (fun r => ind (Accepted A r)) = noise den cs (fun n => ind (A n)) / U
  rw [draw_eq hq (ind_false id)]
  congr 2; funext n
  split
  · rename_i none
    refine (ind_false fun a => ?_).symm
    obtain ⟨F, hF, hn, hs⟩ := hA n a
    have := List.sum_eq_zero_iff_forall_eq_nat.1 none _ (List.mem_map_of_mem hF)
    exact Nat.ne_of_gt (ways_pos hn hs) this
  · rfl

/-! ## The numbers are probabilities -/

/-- A share of a sum that is not larger than `y`. -/
theorem part_unit {x y : Rat} (h₀ : 0 ≤ x) (h : x ≤ y) : 0 ≤ x / y ∧ x / y ≤ 1 := by
  by_cases hy : y = 0
  · rw [hy, Rat.div_def, Rat.inv_zero, Rat.mul_zero]; exact ⟨Rat.le_refl, by decide⟩
  · have pos : 0 < y := Rat.lt_of_le_of_ne (Rat.le_trans h₀ h) (Ne.symm hy)
    have back : x / y * y = x := Rat.div_mul_cancel hy
    exact ⟨Rat.le_of_mul_le_mul_right (by rw [back, Rat.zero_mul]; exact h₀) pos,
      Rat.le_of_mul_le_mul_right (by rw [back, Rat.one_mul]; exact h) pos⟩

/-- An operation for mark `i` is chosen with the total probability of the faults that flip it, divided by its price. -/
private theorem rsum_share (den i : Nat) (x : Rat) (cs : List Channel) :
    rsum (List.range cs.length) (fun k => (share i (cs.getD k []) : Rat) / den / x) = (load i cs : Rat) / den / x := by
  induction cs with
  | nil => rw [load, List.length_nil, List.range_zero, rsum_nil]; simp only [Rat.div_def]; grind
  | cons c cs ih =>
    rw [List.length_cons, List.range_succ_eq_map, rsum_cons, rsum_map]
    simp only [List.getD_cons_zero, List.getD_cons_succ, Nat.succ_eq_add_one, ih, load, Rat.natCast_add]
    grind

theorem forced_proper (hc : Exclusive den cs) (hq : ∀ i, (load i cs : Rat) / den ≤ q i) (F : List Nat) :
    (forced den q F cs).Proper := by
  induction F generalizing cs with
  | nil => exact bind_proper (noise_proper hc) fun _ => pure_proper _
  | cons i F ih =>
    have total : (load i cs : Rat) / den / q i ≤ 1 := (part_unit (ratio_nonneg _ _) (hq i)).2
    refine bind_proper (choose_proper (fun k _ => ?_) (rsum_share den i (q i) cs ▸ total)) fun k => ?_
    · exact (part_unit (ratio_nonneg _ _) (Rat.le_trans (ratio_mono (share_load i cs k) den) (hq i))).1
    · cases k with
      | none => exact pure_proper _
      | some k =>
        have fewer : Exclusive den (cs.eraseIdx k) := ⟨hc.1, fun c h => hc.2 c (List.mem_of_mem_eraseIdx h)⟩
        refine bind_proper (ih fewer fun j => Rat.le_trans (ratio_mono (load_erase j cs k) den) (hq j)) fun r => ?_
        cases r <;> exact pure_proper _

/-- All numbers in the law of a draw are probabilities, if the prices cover the faults and `U` covers the listed sets. -/
theorem draw_proper (hc : Exclusive den cs) (hq : ∀ i, (load i cs : Rat) / den ≤ q i) (hU : rsum 𝓕 (wgt q) ≤ U) :
    (draw den q U 𝓕 cs).Proper := by
  have q₀ (i : Nat) : 0 ≤ q i := Rat.le_trans (ratio_nonneg _ _) (hq i)
  have total : rsum 𝓕 (fun F => wgt q F / U) = rsum 𝓕 (wgt q) / U := by
    simp only [Rat.div_def, fun F => Rat.mul_comm (wgt q F) U⁻¹, rsum_mul]; exact Rat.mul_comm _ _
  refine bind_proper (choose_proper (fun F hF => ?_) ?_) fun F => ?_
  · exact (part_unit (wgt_nonneg q₀ F) (Rat.le_trans (le_rsum (fun F _ => wgt_nonneg q₀ F) hF) hU)).1
  · exact total ▸ (part_unit (rsum_nonneg fun F _ => wgt_nonneg q₀ F) hU).2
  · cases F with
    | none => exact pure_proper _
    | some F =>
      refine bind_proper (forced_proper hc hq F) fun n => ?_
      cases n with
      | none => exact pure_proper _
      | some n =>
        have unit : 0 ≤ 1 / (many 𝓕 n : Rat) ∧ 1 / (many 𝓕 n : Rat) ≤ 1 := by
          rcases Nat.eq_zero_or_pos (many 𝓕 n) with h | h
          · rw [h, Rat.div_def, show (((0 : Nat) : Rat))⁻¹ = 0 from Rat.inv_zero, Rat.mul_zero]
            exact ⟨Rat.le_refl, by decide⟩
          · exact part_unit (by decide) (by exact_mod_cast h)
        refine bind_proper (choose_proper (fun _ _ => unit.1) ?_) fun a => ?_
        · simp only [rsum_cons, rsum_nil, Rat.add_zero]; exact unit.2
        · cases a <;> exact pure_proper _

/-- Without a condition on the patterns, a draw is accepted at most as often. -/
theorem draw_le (hc : Exclusive den cs) (hq : ∀ i, (load i cs : Rat) / den ≤ q i) (hU : 0 ≤ U) (A : Tally → Prop) :
    (draw den q U 𝓕 cs).Pr (Accepted A) ≤ (noise den cs).Pr A / U := by
  show draw den q U 𝓕 cs (fun r => ind (Accepted A r)) ≤ noise den cs (fun n => ind (A n)) / U
  rw [draw_eq hq (ind_false id), Rat.div_def, Rat.div_def]
  refine Rat.mul_le_mul_of_nonneg_right ((noise_proper hc).mono fun n => ?_) ?_
  · split
    · exact ind_nonneg _
    · exact Rat.le_refl
  · by_cases h : U = 0
    · rw [h, Rat.inv_zero]; exact Rat.le_refl
    · exact Rat.le_of_lt (Rat.inv_pos.2 (Rat.lt_of_le_of_ne hU (Ne.symm h)))

end Drawn

/-! ## Many draws -/

namespace Chance
variable {α : Type} {x : Chance α} {A B : α → Prop} {n : Nat}

open Classical in
/-- How many of the results have the property. -/
noncomputable def number (A : α → Prop) (l : List α) : Nat := l.countP fun a => decide (A a)

/-- The numbers `a` and `b` lie in a tail of their law: among `n` independent results of `x` there are, with a probability of
`δ` or less, at least `a` with the property `A`, or, with a probability of `δ` or less, at most `b` with the property `B`. -/
def Unlikely (x : Chance α) (n a b : Nat) (A B : α → Prop) (δ : Rat) : Prop :=
  Pr (shots x n) (fun l => a ≤ number A l) ≤ δ ∨ Pr (shots x n) (fun l => number B l ≤ b) ≤ δ

/-- `lo` is a lower limit for `U` times a probability, after `a` of `n` draws: if the true value were smaller, so many draws
would have a probability of at most `δ`. -/
def LowerLimit (U : Rat) (n a : Nat) (δ lo : Rat) : Prop :=
  ∀ p, 0 ≤ p → p ≤ 1 → U * p < lo → atMost (1 - p) n (n - a) ≤ δ

/-- `hi` is an upper limit for `U` times a probability, after `b` of `n` draws: if the true value were larger, so few draws
would have a probability of at most `δ`. -/
def UpperLimit (U : Rat) (n b : Nat) (δ hi : Rat) : Prop := ∀ p, 0 ≤ p → p ≤ 1 → hi < U * p → atMost p n b ≤ δ

private theorem mix (h : x.Proper) (A : α → Prop) (u v : Rat) : x (fun a => if @decide (A a) (Classical.propDecidable _) then
    u else v) = x.Pr A * u + (1 - x.Pr A) * v := by
  have : (fun a => if @decide (A a) (Classical.propDecidable _) then u else v) =
      fun a => u * ind (A a) + v * ind (¬ A a) := by
    funext a
    by_cases hA : A a
    · rw [ind_true hA, ind_false (not_not_intro hA)]; simp [hA]; grind
    · rw [ind_false hA, ind_true hA]; simp [hA]; grind
  rw [this, h.add, h.mul, h.mul, ← h.pr_not]
  show u * x.Pr A + v * _ = _
  rw [Rat.mul_comm u, Rat.mul_comm v]; rfl

/-- The law of the number of results with a property. -/
theorem atMost_number (h : x.Proper) (A : α → Prop) (n k : Nat) :
    Pr (shots x n) (fun l => number A l ≤ k) = atMost (x.Pr A) n k := by
  rw [← shots_atMost (mix h A)]
  show shots x n (fun l => ind (number A l ≤ k)) = _
  congr 1; funext l
  by_cases hl : number A l ≤ k
  · rw [ind_true hl]; exact (if_pos hl).symm
  · rw [ind_false hl]; exact (if_neg hl).symm

/-- The results with a property, and all others. -/
private theorem number_not (A : α → Prop) (l : List α) : number A l + number (fun a => ¬ A a) l = l.length := by
  rw [List.length_eq_countP_add_countP (p := fun a => @decide (A a) (Classical.propDecidable _)), number, number]
  congr 2; funext a; by_cases h : A a <;> simp [h]

theorem atLeast_number (h : x.Proper) (A : α → Prop) (n a : Nat) :
    Pr (shots x n) (fun l => a ≤ number A l) ≤ atMost (1 - x.Pr A) n (n - a) := by
  rw [← h.pr_not, ← atMost_number h]
  refine shots_mono (fun _ _ => h.mono) fun l hl => ind_mono fun ha => ?_
  have := number_not A l; omega

/-- **What the numbers of draws prove.**  Let `value` lie between `U` times the probabilities of two events.  Then it lies
between the limits, or the numbers of draws are unlikely. -/
theorem Proper.limits (h : x.Proper) {U value lo hi δ : Rat} {a b : Nat} (below : U * x.Pr A ≤ value)
    (above : value ≤ U * x.Pr B) (h₁ : LowerLimit U n a δ lo) (h₂ : UpperLimit U n b δ hi) :
    (lo ≤ value ∧ value ≤ hi) ∨ x.Unlikely n a b A B δ := by
  by_cases low : lo ≤ value
  · by_cases high : value ≤ hi
    · exact .inl ⟨low, high⟩
    · refine .inr (.inr (atMost_number h B n b ▸ h₂ _ (h.pr_nonneg B) (h.pr_le_one B) ?_))
      exact Std.lt_of_lt_of_le (Rat.not_le.1 high) above
  · refine .inr (.inl (Rat.le_trans (atLeast_number h A n a) (h₁ _ (h.pr_nonneg A) (h.pr_le_one A) ?_)))
    exact Std.lt_of_le_of_lt below (Rat.not_le.1 low)

/-- Independent results have a proper law, too. -/
theorem shots_proper (h : x.Proper) (n : Nat) : Proper (shots x n) := by
  induction n with
  | zero => exact pure_proper []
  | succ n ih =>
    refine ⟨⟨fun f g => ?_, fun c g => ?_⟩, ?_, fun {f g} le => ?_⟩
    · simp only [shots, ih.add, h.add]
    · simp only [shots, ih.mul, h.mul]
    · simp only [shots, ih.one, h.one]
    · exact h.mono fun a => ih.mono fun l => le (a :: l)

/-- **Confidence.**  A rule that reports limits for all possible numbers of draws reports wrong ones with a probability of at
most `2 δ`. -/
theorem Proper.confidence (h : x.Proper) (A B : α → Prop) {U δ : Rat} (hδ : 0 ≤ δ) {lower upper : Nat → Rat}
    (h₁ : ∀ a ≤ n, LowerLimit U n a δ (lower a)) (h₂ : ∀ b ≤ n, UpperLimit U n b δ (upper b)) :
    Pr (shots x n) (fun l => ¬ (lower (number A l) ≤ U * x.Pr A ∧ U * x.Pr B ≤ upper (number B l))) ≤ δ + δ := by
  have proper := shots_proper h n
  -- a limit is wrong
  have wrong (C : α → Prop) (bad : Nat → Prop) (hbad : ∀ k ≤ n, bad k → atMost (x.Pr C) n k ≤ δ) :
      Pr (shots x n) (fun l => bad (number C l)) ≤ δ := by
    classical
    let limit (k : Nat) : Rat := if k ≤ n ∧ bad k then x.Pr C - 1 else x.Pr C
    have less (k : Nat) : limit k < x.Pr C ↔ k ≤ n ∧ bad k := by
      by_cases hk : k ≤ n ∧ bad k
      · simp only [limit, if_pos hk, hk, and_self, iff_true]; grind
      · simp only [limit, if_neg hk, hk, iff_false]; exact Rat.not_lt.2 Rat.le_refl
    have := shots_confidence (mix h C) (fun _ _ => h.mono) (n := n) (limit := limit) hδ fun k hk =>
      hbad k ((less k).1 hk).1 ((less k).1 hk).2
    refine Rat.le_trans (shots_mono (fun _ _ => h.mono) fun l hl => ?_) this
    show ind (bad (number C l)) ≤ if limit (number C l) < x.Pr C then 1 else 0
    by_cases hb : bad (number C l)
    · have : number C l ≤ n := hl ▸ List.countP_le_length
      rw [ind_true hb, if_pos ((less _).2 ⟨this, hb⟩)]; exact Rat.le_refl
    · rw [ind_false hb]; split <;> decide
  have low := wrong (fun a => ¬ A a) (fun k => U * x.Pr A < lower (n - k)) fun k hk bad => by
    have := h₁ (n - k) (Nat.sub_le n k) _ (h.pr_nonneg A) (h.pr_le_one A) bad
    rwa [← h.pr_not, show n - (n - k) = k by omega] at this
  have high := wrong B (fun k => upper k < U * x.Pr B) fun k hk bad => h₂ k hk _ (h.pr_nonneg B) (h.pr_le_one B) bad
  refine Rat.le_trans (Rat.le_trans (shots_mono (fun _ _ => h.mono) fun l hl => ind_mono fun fails => ?_)
    (proper.pr_or (fun l => U * x.Pr A < lower (n - number (fun a => ¬ A a) l)) fun l => upper (number B l) < U * x.Pr B))
    (by grind)
  have := number_not A l
  rw [show n - number (fun a => ¬ A a) l = number A l by omega]
  by_cases low : lower (number A l) ≤ U * x.Pr A
  · exact .inr (Rat.not_le.1 fun high => fails ⟨low, high⟩)
  · exact .inl (Rat.not_le.1 low)

/-! ## Limits that the kernel can check -/

/-- A guess for a limit: the fraction `u / v`, and how many terms the check `nearOk` uses on both sides. -/
structure Guess where
  u : Nat
  v : Nat
  down : Nat
  up : Nat

section
variable {U : Rat} (hU : 0 ≤ U) {a b d₁ d₂ : Nat} (g : Guess)
include hU

/-- A lower limit.  The guess is for the probability that a draw is not accepted. -/
theorem lowerLimit_of (ok : nearOk n (n - a) g.u g.v d₁ d₂ g.down g.up = true) {lo : Rat}
    (le : lo ≤ U * (1 - (g.u : Rat) / g.v)) : LowerLimit U n a ((d₁ : Rat) / d₂) lo := by
  intro p h₀ h₁ less
  refine atMost_of_nearOk ok ?_ (by grind)
  have : p < 1 - (g.u : Rat) / g.v :=
    Rat.not_le.1 fun h => Rat.not_lt.2 (Rat.mul_le_mul_of_nonneg_left h hU) (Std.lt_of_lt_of_le less le)
  grind

/-- An upper limit.  The guess is for the probability that a draw is accepted. -/
theorem upperLimit_of (ok : nearOk n b g.u g.v d₁ d₂ g.down g.up = true) {hi : Rat} (le : U * ((g.u : Rat) / g.v) ≤ hi) :
    UpperLimit U n b ((d₁ : Rat) / d₂) hi := fun _ _ h₁ less =>
  atMost_of_nearOk ok
    (Rat.not_le.1 fun h => Rat.not_lt.2 (Rat.mul_le_mul_of_nonneg_left h hU) (Std.lt_of_le_of_lt le less)) h₁

/-- A probability is not negative, so zero is always a lower limit. -/
theorem lowerLimit_zero {δ : Rat} : LowerLimit U n a δ 0 := fun _ h₀ _ less =>
  absurd less (Rat.not_lt.2 (Rat.mul_nonneg hU h₀))

/-- A probability is at most one, so `U` is always an upper limit. -/
theorem upperLimit_all {δ hi : Rat} (le : U ≤ hi) : UpperLimit U n b δ hi := fun _ _ h₁ less => by
  have := Rat.mul_le_mul_of_nonneg_left h₁ hU
  exact absurd (Std.lt_of_le_of_lt le less) (Rat.not_lt.2 (by grind))

end

/-- The lower limit after `a` accepted draws: the one of the guess if that passes the check, and zero otherwise. -/
def lowerOf (U : Rat) (n d₁ d₂ : Nat) (guess : Nat → Guess) (a : Nat) : Rat :=
  let g := guess a
  if nearOk n (n - a) g.u g.v d₁ d₂ g.down g.up then U * (1 - (g.u : Rat) / g.v) else 0

/-- The upper limit after `b` accepted draws: the one of the guess if that passes the check, and `U` otherwise. -/
def upperOf (U : Rat) (n d₁ d₂ : Nat) (guess : Nat → Guess) (b : Nat) : Rat :=
  let g := guess b
  if nearOk n b g.u g.v d₁ d₂ g.down g.up then U * ((g.u : Rat) / g.v) else U

theorem lowerOf_limit {U : Rat} (hU : 0 ≤ U) (n d₁ d₂ : Nat) (guess : Nat → Guess) (a : Nat) :
    LowerLimit U n a ((d₁ : Rat) / d₂) (lowerOf U n d₁ d₂ guess a) := by
  simp only [lowerOf]
  split
  · rename_i ok; exact lowerLimit_of hU _ ok Rat.le_refl
  · exact lowerLimit_zero hU

theorem upperOf_limit {U : Rat} (hU : 0 ≤ U) (n d₁ d₂ : Nat) (guess : Nat → Guess) (b : Nat) :
    UpperLimit U n b ((d₁ : Rat) / d₂) (upperOf U n d₁ d₂ guess b) := by
  simp only [upperOf]
  split
  · rename_i ok; exact upperLimit_of hU _ ok Rat.le_refl
  · exact upperLimit_all hU Rat.le_refl

end Chance
end LerProof
