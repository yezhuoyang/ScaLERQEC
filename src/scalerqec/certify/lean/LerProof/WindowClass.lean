import LerProof.WindowCircuit
import LerProof.WindowLines
/-!
# Windows whose outcomes are grouped by what they flip

`Floor.ofList` lists joint outcomes one by one.  Here an operation is asked for a *cell* only, a list of outcomes that all
flip the same: for instance all its faults that flip the detectors of some slot, or no fault together with all faults that
flip nothing.  A *pattern* `a` gives a cell `a j` to each operation `j` of the window, and `e j` is what the outcomes of this
cell flip.  That they do so is a hypothesis about what is seen, `Cells.Fits`; for a circuit it is proved from its law, by the
pass in `SoundClass`.

`Cells.window`: the listed patterns come in groups.  A group `g` has some patterns that flip `σ g`, and some that flip `σ g`
and the observable.  Every decoder fails on all of the first or on all of the second, whatever happens elsewhere, so the
sum over the groups of any number below both probabilities is a floor.
-/
namespace LerProof
open DecoderProof
namespace Cells

/-- `1` if each operation shows an outcome of its cell. -/
def meets (a : Nat → List Nat) : List Nat → Draw → Rat
  | [], _ => 1
  | j :: Γ, o => rsum (a j) (fun k => shows j k o) * meets a Γ o

/-- The probability of this. -/
def chance (π : Nat → Nat → Rat) (a : Nat → List Nat) : List Nat → Rat
  | [] => 1
  | j :: Γ => rsum (a j) (π j) * chance π a Γ

/-- What the cells flip together. -/
def flips (e : Nat → Nat) : List Nat → Nat
  | [] => 0
  | j :: Γ => e j ^^^ flips e Γ

/-- All outcomes of the cell of `j` flip `e j`, and no outcome is listed twice. -/
structure Fits (S : Draw → Nat) (a : Nat → List Nat) (e : Nat → Nat) (Γ : List Nat) : Prop where
  nodup : ∀ j ∈ Γ, (a j).Nodup
  effect : ∀ j ∈ Γ, ∀ o : Draw, o j ∈ a j → S o = S (o.set j 0) ^^^ e j

theorem meets_eq {a : Nat → List Nat} {Γ : List Nat} (nodup : ∀ j ∈ Γ, (a j).Nodup) (o : Draw) :
    meets a Γ o = ind (∀ j ∈ Γ, o j ∈ a j) := by
  induction Γ with
  | nil => rw [meets, ind_true (by simp)]
  | cons j Γ ih =>
    rw [meets, ih fun i hi => nodup i (List.mem_cons_of_mem _ hi), shows_sum j o (nodup j List.mem_cons_self)]
    by_cases e : o j ∈ a j
    · rw [ind_true e, Rat.one_mul]
      by_cases all : ∀ i ∈ Γ, o i ∈ a i
      · rw [ind_true all, ind_true (by simpa [e] using all)]
      · rw [ind_false all, ind_false (fun both => all fun i hi => both i (List.mem_cons_of_mem _ hi))]
    · rw [ind_false e, Rat.zero_mul, ind_false fun both => e (both j List.mem_cons_self)]

theorem meets_skips (a : Nat → List Nat) {Γ : List Nat} {j : Nat} (hj : j ∉ Γ) : Skips (meets a Γ) j := by
  induction Γ with
  | nil => exact fun _ _ => rfl
  | cons i Γ ih =>
    have ne : i ≠ j := fun e => hj (e ▸ List.mem_cons_self)
    refine Skips.mul (fun o v => ?_) (ih fun m => hj (List.mem_cons_of_mem _ m))
    exact rsum_congr fun k _ => shows_skips ne k o v

theorem chance_nonneg {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} (h : Draws E π) (a : Nat → List Nat) (Γ : List Nat) :
    0 ≤ chance π a Γ := by
  induction Γ with
  | nil => show (0 : Rat) ≤ 1; decide
  | cons j Γ ih => exact Rat.mul_nonneg (rsum_nonneg fun k _ => h.prob_nonneg j k) ih

/-- **Each operation shows an outcome of its cell.**  This has the product of the probabilities of the cells, and what is seen
is what would be seen without faults in `Γ`, and what the cells flip. -/
theorem exactly {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} (h : Draws E π) {Γ : List Nat} (distinct : Γ.Nodup)
    {S : Draw → Nat} {a : Nat → List Nat} {e : Nat → Nat} (fits : Fits S a e Γ) (H : Nat → Rat) {G : Draw → Rat}
    (hG : ∀ j ∈ Γ, Skips G j) :
    E (fun o => meets a Γ o * (H (S o) * G o)) = chance π a Γ * E fun o => H (S (o.clear Γ) ^^^ flips e Γ) * G o := by
  induction Γ generalizing S H with
  | nil =>
    have : (fun o : Draw => meets a [] o * (H (S o) * G o)) = fun o => H (S (o.clear []) ^^^ flips e []) * G o :=
      funext fun o => by
        rw [meets, Rat.one_mul, flips, Nat.xor_zero, show o.clear [] = o from funext fun i => by simp [Draw.clear]]
    rw [this, chance, Rat.one_mul]
  | cons j Γ ih =>
    obtain ⟨hj, distinct⟩ := List.nodup_cons.1 distinct
    let F (o : Draw) : Rat := meets a Γ o * (H (S (o.set j 0) ^^^ e j) * G o)
    have first : (fun o : Draw => meets a (j :: Γ) o * (H (S o) * G o))
        = fun o => rsum (a j) fun k => shows j k o * (meets a Γ o * (H (S o) * G o)) := funext fun o => by
      rw [meets, rsum_mul_right, Rat.mul_assoc]
    have each (k : Nat) (hk : k ∈ a j) :
        E (fun o => shows j k o * (meets a Γ o * (H (S o) * G o))) = E F * π j k := by
      rw [h.hit, Rat.mul_comm]
      congr 2; funext o
      have := fits.effect j List.mem_cons_self (o.set j k) (by rw [Draw.set_at]; exact hk)
      rw [meets_skips a hj, hG j List.mem_cons_self, this, Draw.set_set]
    have rest : Fits (fun o => S (o.set j 0)) a e Γ := by
      refine ⟨fun i hi => fits.nodup i (List.mem_cons_of_mem _ hi), fun i hi o ho => ?_⟩
      have ne : i ≠ j := fun e => hj (e ▸ hi)
      have := fits.effect i (List.mem_cons_of_mem _ hi) (o.set j 0) (by rw [Draw.set_other o ne]; exact ho)
      show S (o.set j 0) = S ((o.set i 0).set j 0) ^^^ e i
      rw [this, Draw.set_comm o ne]
    rw [first, h.sum, rsum_congr each, rsum_mul, Rat.mul_comm (E F), chance, Rat.mul_assoc]
    congr 1
    refine (ih distinct rest (fun v => H (v ^^^ e j)) fun i hi => hG i (List.mem_cons_of_mem _ hi)).trans ?_
    congr 2; funext o
    rw [Draw.clear_cons, flips, Nat.xor_assoc, Nat.xor_comm (e j)]

section
variable {ι γ : Type}

/-- The draws that show one of the patterns of the groups. -/
def listed (a : ι → Nat → List Nat) (Γ : List Nat) (𝓖 : List γ) (As Bs : γ → List ι) (o : Draw) : Rat :=
  rsum 𝓖 fun g => rsum (As g) (fun i => meets (a i) Γ o) + rsum (Bs g) fun i => meets (a i) Γ o

/-- The sum of the probabilities of the patterns of the groups. -/
def mass (π : Nat → Nat → Rat) (a : ι → Nat → List Nat) (Γ : List Nat) (𝓖 : List γ) (As Bs : γ → List ι) : Rat :=
  rsum 𝓖 fun g => rsum (As g) (fun i => chance π (a i) Γ) + rsum (Bs g) fun i => chance π (a i) Γ

/-- **The window of some groups of patterns.**  `Bad` tells from what is seen whether the decoder fails, and it does so for one
of any two runs that differ in the observable alone.  No draw shows two of the patterns (`one`). -/
theorem window {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} (h : Draws E π) {S : Draw → Nat} {Bad : Nat → Prop}
    (pair : ∀ v, 1 ≤ ind (Bad v) + ind (Bad (v ^^^ 1))) {Γ : List Nat} (distinct : Γ.Nodup) {a : ι → Nat → List Nat}
    {e : ι → Nat → Nat} {𝓖 : List γ} {As Bs : γ → List ι} (fits : ∀ g ∈ 𝓖, ∀ i ∈ As g ++ Bs g, Fits S (a i) (e i) Γ)
    (one : ∀ o, listed a Γ 𝓖 As Bs o ≤ 1) {σ : γ → Nat} (hA : ∀ g ∈ 𝓖, ∀ i ∈ As g, flips (e i) Γ = σ g)
    (hB : ∀ g ∈ 𝓖, ∀ i ∈ Bs g, flips (e i) Γ = σ g ^^^ 1) {φ : γ → Rat} (φ₀ : ∀ g ∈ 𝓖, φ g ≤ rsum (As g) fun i => chance π (a i) Γ)
    (φ₁ : ∀ g ∈ 𝓖, φ g ≤ rsum (Bs g) fun i => chance π (a i) Γ) :
    Floor E (fun o => Bad (S o)) Γ (listed a Γ 𝓖 As Bs) (rsum 𝓖 φ) (mass π a Γ 𝓖 As Bs) where
  nonneg o := rsum_nonneg fun g hg => Rat.add_nonneg
    (rsum_nonneg fun i hi => by
      rw [meets_eq (fits g hg i (List.mem_append_left _ hi)).nodup]; exact ind_nonneg _)
    (rsum_nonneg fun i hi => by
      rw [meets_eq (fits g hg i (List.mem_append_right _ hi)).nodup]; exact ind_nonneg _)
  le_one := one
  inside j hj o k := rsum_congr fun g _ => by
    rw [rsum_congr fun i _ => meets_skips (a i) hj o k, rsum_congr fun i _ => meets_skips (a i) hj o k]
  mass G _ hG := by
    have part (l : List ι) (hl : ∀ i ∈ l, Fits S (a i) (e i) Γ) :
        E (fun o => rsum l (fun i => meets (a i) Γ o) * G o) = rsum l (fun i => chance π (a i) Γ) * E G := by
      have : (fun o => rsum l (fun i => meets (a i) Γ o) * G o)
          = fun o => rsum l fun i => meets (a i) Γ o * ((fun _ => (1 : Rat)) (S o) * G o) := funext fun o => by
        rw [← rsum_mul_right]; exact rsum_congr fun i _ => by rw [Rat.one_mul]
      rw [this, h.sum, rsum_congr fun i hi => exactly h distinct (hl i hi) (fun _ => 1) hG, ← rsum_mul_right]
      exact rsum_congr fun i _ => by congr 2; funext o; rw [Rat.one_mul]
    have whole : (fun o => listed a Γ 𝓖 As Bs o * G o) = fun o => rsum 𝓖 fun g =>
        rsum (As g) (fun i => meets (a i) Γ o) * G o + rsum (Bs g) (fun i => meets (a i) Γ o) * G o := funext fun o => by
      rw [listed, ← rsum_mul_right]; exact rsum_congr fun g _ => Rat.add_mul ..
    rw [whole, h.sum, mass, ← rsum_mul_right]
    refine rsum_le fun g hg => ?_
    rw [h.add, part _ fun i hi => fits g hg i (List.mem_append_left _ hi),
      part _ fun i hi => fits g hg i (List.mem_append_right _ hi), Rat.add_mul]
    exact Rat.le_refl
  floor G G₀ hG := by
    let bad (s : Nat) (o : Draw) : Rat := ind (Bad (S (o.clear Γ) ^^^ s)) * G o
    have part (l : List ι) (s : Nat) (hl : ∀ i ∈ l, Fits S (a i) (e i) Γ) (hs : ∀ i ∈ l, flips (e i) Γ = s) :
        E (fun o => rsum l fun i => meets (a i) Γ o * (ind (Bad (S o)) * G o))
          = rsum l (fun i => chance π (a i) Γ) * E (bad s) := by
      rw [h.sum, rsum_congr fun i hi => exactly h distinct (hl i hi) (fun v => ind (Bad v)) hG, ← rsum_mul_right]
      exact rsum_congr fun i hi => by rw [hs i hi]
    have whole : (fun o => ind (Bad (S o)) * (listed a Γ 𝓖 As Bs o * G o)) = fun o => rsum 𝓖 fun g =>
        rsum (As g) (fun i => meets (a i) Γ o * (ind (Bad (S o)) * G o))
          + rsum (Bs g) fun i => meets (a i) Γ o * (ind (Bad (S o)) * G o) := funext fun o => by
      have : ind (Bad (S o)) * (listed a Γ 𝓖 As Bs o * G o) = listed a Γ 𝓖 As Bs o * (ind (Bad (S o)) * G o) := by grind
      rw [this, listed, ← rsum_mul_right]
      exact rsum_congr fun g _ => by rw [Rat.add_mul, rsum_mul_right, rsum_mul_right]
    rw [whole, h.sum, ← rsum_mul_right]
    refine rsum_le fun g hg => ?_
    rw [h.add, part _ (σ g) (fun i hi => fits g hg i (List.mem_append_left _ hi)) (hA g hg),
      part _ (σ g ^^^ 1) (fun i hi => fits g hg i (List.mem_append_right _ hi)) (hB g hg)]
    have b₀ (s : Nat) : 0 ≤ E (bad s) := h.nonneg fun o => Rat.mul_nonneg (ind_nonneg _) (G₀ o)
    have both : E G ≤ E (bad (σ g)) + E (bad (σ g ^^^ 1)) := by
      rw [← h.add]
      refine h.mono fun o => ?_
      have := Rat.mul_le_mul_of_nonneg_right (pair (S (o.clear Γ) ^^^ σ g)) (G₀ o)
      rw [Rat.one_mul, Rat.add_mul, Nat.xor_assoc] at this
      exact this
    have EG : 0 ≤ E G := h.nonneg G₀
    have x := φ₀ g hg
    have y := φ₁ g hg
    have x₀ : 0 ≤ rsum (As g) fun i => chance π (a i) Γ := rsum_nonneg fun i _ => chance_nonneg h _ _
    have q₀ : 0 ≤ rsum (Bs g) fun i => chance π (a i) Γ := rsum_nonneg fun i _ => chance_nonneg h _ _
    generalize (rsum (As g) fun i => chance π (a i) Γ) = p at *
    generalize (rsum (Bs g) fun i => chance π (a i) Γ) = q at *
    have u := b₀ (σ g)
    have v := b₀ (σ g ^^^ 1)
    generalize E (bad (σ g)) = r at *
    generalize E (bad (σ g ^^^ 1)) = s at *
    have h₁ := Rat.mul_le_mul_of_nonneg_right x u
    have h₂ := Rat.mul_le_mul_of_nonneg_right y v
    by_cases neg : φ g ≤ 0
    · have := Rat.mul_nonneg x₀ u
      have := Rat.mul_nonneg x₀ u
      have := Rat.mul_nonneg q₀ v
      have := Rat.mul_nonneg (show 0 ≤ - φ g by grind) EG
      grind
    · have := Rat.mul_le_mul_of_nonneg_left both (show 0 ≤ φ g by grind)
      grind

end
end Cells
end LerProof
