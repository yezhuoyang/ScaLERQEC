import LerProof.Spec
/-!
# Probability of independent flips

`Ex ps F` is the expected value of `F e` when position `i` of the pattern `e` is set with probability `ps[i]`,
independently.  The two facts used later are independence (`Ex_indep`) and the union bound over a family of fault sets
(`Pr_cover`).
-/
namespace LerProof
open DecoderProof

/-! ## Finite sums -/

def rsum {α : Type} : List α → (α → Rat) → Rat
  | [], _ => 0
  | a :: l, f => f a + rsum l f

section rsum
variable {α β : Type}

@[simp] theorem rsum_nil (f : α → Rat) : rsum [] f = 0 := rfl
@[simp] theorem rsum_cons (a : α) (l : List α) (f : α → Rat) : rsum (a :: l) f = f a + rsum l f := rfl

theorem rsum_append (l k : List α) (f : α → Rat) : rsum (l ++ k) f = rsum l f + rsum k f := by
  induction l with
  | nil => simp [Rat.zero_add]
  | cons a l ih => simp only [List.cons_append, rsum_cons, ih]; grind

theorem rsum_add (l : List α) (f g : α → Rat) : rsum l (fun a => f a + g a) = rsum l f + rsum l g := by
  induction l with
  | nil => simp [Rat.zero_add]
  | cons a l ih => simp only [rsum_cons, ih]; grind

theorem rsum_mul (l : List α) (c : Rat) (f : α → Rat) : rsum l (fun a => c * f a) = c * rsum l f := by
  induction l with
  | nil => simp [Rat.mul_zero]
  | cons a l ih => simp only [rsum_cons, ih]; grind

theorem rsum_le {l : List α} {f g : α → Rat} (h : ∀ a ∈ l, f a ≤ g a) : rsum l f ≤ rsum l g := by
  induction l with
  | nil => exact Rat.le_refl
  | cons a l ih =>
    have h1 := h a (by simp)
    have h2 := ih fun b hb => h b (by simp [hb])
    simp only [rsum_cons]; grind

theorem rsum_congr {l : List α} {f g : α → Rat} (h : ∀ a ∈ l, f a = g a) : rsum l f = rsum l g := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [rsum_cons, h a (by simp), ih fun b hb => h b (by simp [hb])]

theorem rsum_zero (l : List α) : rsum l (fun _ => 0) = 0 := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [rsum_cons, ih]; grind

theorem rsum_nonneg {l : List α} {f : α → Rat} (h : ∀ a ∈ l, 0 ≤ f a) : 0 ≤ rsum l f := by
  have := rsum_le (f := fun _ => 0) h
  rwa [rsum_zero] at this

theorem rsum_map (g : α → β) (l : List α) (f : β → Rat) : rsum (l.map g) f = rsum l fun a => f (g a) := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons, rsum_cons, ih]

theorem rsum_flatMap (g : α → List β) (l : List α) (f : β → Rat) :
    rsum (l.flatMap g) f = rsum l fun a => rsum (g a) f := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [List.flatMap_cons, rsum_append, rsum_cons, ih]

theorem rsum_comm (l : List α) (k : List β) (f : α → β → Rat) :
    rsum l (fun a => rsum k (f a)) = rsum k fun b => rsum l fun a => f a b := by
  induction l with
  | nil => simp [rsum_zero]
  | cons a l ih => simp only [rsum_cons, ih, rsum_add]

theorem le_rsum {l : List α} {f : α → Rat} (h : ∀ a ∈ l, 0 ≤ f a) {a : α} (ha : a ∈ l) : f a ≤ rsum l f := by
  induction l with
  | nil => simp at ha
  | cons b l ih =>
    have hb := h b (by simp)
    have hl := rsum_nonneg fun c hc => h c (List.mem_cons_of_mem b hc)
    simp only [rsum_cons]
    rcases List.mem_cons.1 ha with rfl | ha
    · grind
    · have := ih (fun c hc => h c (List.mem_cons_of_mem b hc)) ha; grind

end rsum

/-! ## Indicators -/

open Classical in
/-- `1` if `A` holds and `0` otherwise. -/
noncomputable def ind (A : Prop) : Rat := if A then 1 else 0

theorem ind_true {A : Prop} (h : A) : ind A = 1 := by simp [ind, h]
theorem ind_false {A : Prop} (h : ¬ A) : ind A = 0 := by simp [ind, h]

theorem ind_nonneg (A : Prop) : 0 ≤ ind A := by
  by_cases h : A
  · rw [ind_true h]; decide
  · rw [ind_false h]; exact Rat.le_refl

theorem ind_le_one (A : Prop) : ind A ≤ 1 := by
  by_cases h : A
  · rw [ind_true h]; exact Rat.le_refl
  · rw [ind_false h]; decide

theorem ind_mono {A B : Prop} (h : A → B) : ind A ≤ ind B := by
  by_cases hA : A
  · rw [ind_true hA, ind_true (h hA)]; exact Rat.le_refl
  · rw [ind_false hA]; exact ind_nonneg B

/-! ## Expectation -/

def Ex : List Rat → (Choice → Rat) → Rat
  | [], F => F quiet
  | p :: ps, F => (1 - p) * Ex ps (fun e => F (cons false e)) + p * Ex ps fun e => F (cons true e)

/-- Every number is a probability. -/
def Law (ps : List Rat) : Prop := ∀ p ∈ ps, 0 ≤ p ∧ p ≤ 1

theorem Law.head {p : Rat} {ps : List Rat} (h : Law (p :: ps)) : 0 ≤ p ∧ p ≤ 1 := h p (by simp)
theorem Law.tail {p : Rat} {ps : List Rat} (h : Law (p :: ps)) : Law ps := fun q hq => h q (by simp [hq])

theorem Ex_mono {ps : List Rat} (h : Law ps) {F G : Choice → Rat} (hF : ∀ e, F e ≤ G e) : Ex ps F ≤ Ex ps G := by
  induction ps generalizing F G with
  | nil => exact hF _
  | cons p ps ih =>
    have a := Rat.mul_le_mul_of_nonneg_left (ih h.tail (F := fun e => F (cons false e)) fun e => hF _)
      (c := 1 - p) (by have := h.head; grind)
    have b := Rat.mul_le_mul_of_nonneg_left (ih h.tail (F := fun e => F (cons true e)) fun e => hF _) h.head.1
    simp only [Ex]; grind

theorem Ex_const (ps : List Rat) (c : Rat) : Ex ps (fun _ => c) = c := by
  induction ps with
  | nil => rfl
  | cons p ps ih => simp only [Ex, ih]; grind

theorem Ex_add (ps : List Rat) (F G : Choice → Rat) : Ex ps (fun e => F e + G e) = Ex ps F + Ex ps G := by
  induction ps generalizing F G with
  | nil => rfl
  | cons p ps ih => simp only [Ex, ih]; grind

theorem Ex_mul (ps : List Rat) (c : Rat) (F : Choice → Rat) : Ex ps (fun e => c * F e) = c * Ex ps F := by
  induction ps generalizing F with
  | nil => rfl
  | cons p ps ih => simp only [Ex, ih]; grind

theorem Ex_nonneg {ps : List Rat} (h : Law ps) {F : Choice → Rat} (hF : ∀ e, 0 ≤ F e) : 0 ≤ Ex ps F := by
  have := Ex_mono h (F := fun _ => 0) hF
  rwa [Ex_const] at this

theorem Ex_rsum {α : Type} (ps : List Rat) (l : List α) (F : α → Choice → Rat) :
    Ex ps (fun e => rsum l fun a => F a e) = rsum l fun a => Ex ps (F a) := by
  induction l with
  | nil => exact Ex_const ps 0
  | cons a l ih => simp only [rsum_cons, Ex_add, ih]

theorem cons_put (b c : Bool) (e : Choice) (i : Nat) : cons b (put e i c) = put (cons b e) (i + 1) c := by
  funext j; cases j <;> simp [cons, put]

theorem put_cons_zero (b c : Bool) (e : Choice) : put (cons b e) 0 c = cons c e := by
  funext j; cases j <;> simp [cons, put]

/-- **Independence.**  A quantity that does not look at position `i` is independent of that position. -/
theorem Ex_indep (ps : List Rat) (i : Nat) (G : Choice → Rat) (hG : ∀ e b, G (put e i b) = G e) :
    Ex ps (fun e => if e i then G e else 0) = ps.getD i 0 * Ex ps G := by
  induction ps generalizing i G with
  | nil => simp [Ex, quiet, Rat.zero_mul]
  | cons p ps ih =>
    cases i with
    | zero =>
      have h : (fun e => G (cons true e)) = fun e => G (cons false e) := by
        funext e; rw [← hG (cons false e) true, put_cons_zero]
      simp only [Ex, cons, h, List.getD_cons_zero]
      simp only [Bool.false_eq_true, if_false, if_true, Ex_const]; grind
    | succ i =>
      have step (b : Bool) := ih i (fun e => G (cons b e)) fun e c => by show G (cons b (put e i c)) = G (cons b e); rw [cons_put, hG]
      have s0 := step false
      have s1 := step true
      show (1 - p) * Ex ps (fun e => if e i then G (cons false e) else 0)
          + p * Ex ps (fun e => if e i then G (cons true e) else 0)
        = ps.getD i 0 * ((1 - p) * Ex ps (fun e => G (cons false e)) + p * Ex ps fun e => G (cons true e))
      rw [s0, s1]
      generalize Ex ps (fun e => G (cons false e)) = a
      generalize Ex ps (fun e => G (cons true e)) = b
      grind

/-! ## Probability and the union bound -/

/-- Probability of an event. -/
noncomputable def Pr (ps : List Rat) (A : Choice → Prop) : Rat := Ex ps fun e => ind (A e)

theorem Pr_mono {ps : List Rat} (h : Law ps) {A B : Choice → Prop} (hAB : ∀ e, A e → B e) : Pr ps A ≤ Pr ps B :=
  Ex_mono h fun e => ind_mono (hAB e)

theorem Pr_nonneg {ps : List Rat} (h : Law ps) (A : Choice → Prop) : 0 ≤ Pr ps A := Ex_nonneg h fun _ => ind_nonneg _

theorem Pr_le_one {ps : List Rat} (h : Law ps) (A : Choice → Prop) : Pr ps A ≤ 1 := by
  have := Ex_mono h (F := fun e => ind (A e)) (G := fun _ => 1) fun _ => ind_le_one _
  rwa [Ex_const] at this

/-- Product of the numbers `q i` along a list of positions. -/
def wgt (q : Nat → Rat) : List Nat → Rat
  | [] => 1
  | i :: F => q i * wgt q F

theorem wgt_append (q : Nat → Rat) (F G : List Nat) : wgt q (F ++ G) = wgt q F * wgt q G := by
  induction F with
  | nil => simp [wgt, Rat.one_mul]
  | cons i F ih => simp only [List.cons_append, wgt, ih]; grind

theorem wgt_nonneg {q : Nat → Rat} (hq : ∀ i, 0 ≤ q i) (F : List Nat) : 0 ≤ wgt q F := by
  induction F with
  | nil => simp [wgt]; decide
  | cons i F ih => exact Rat.mul_nonneg (hq i) ih

theorem Law.getD_nonneg {ps : List Rat} (h : Law ps) (i : Nat) : 0 ≤ ps.getD i 0 := by
  by_cases hi : i < ps.length
  · rw [← List.getElem_eq_getD (h := hi)]; exact (h _ (List.getElem_mem hi)).1
  · simp [List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.le_of_not_lt hi)]

/-- Distinct positions are all set with the product of their probabilities. -/
theorem Pr_all (ps : List Rat) {F : List Nat} (hF : F.Nodup) :
    Pr ps (fun e => ∀ i ∈ F, e i = true) = wgt (fun i => ps.getD i 0) F := by
  induction F with
  | nil =>
    have : (fun e : Choice => ind (∀ i ∈ ([] : List Nat), e i = true)) = fun _ => 1 := by
      funext e; exact ind_true (by simp)
    simp only [Pr, this, Ex_const, wgt]
  | cons i F ih =>
    have hi := (List.nodup_cons.1 hF).1
    have split : (fun e : Choice => ind (∀ j ∈ i :: F, e j = true))
        = fun e => if e i then ind (∀ j ∈ F, e j = true) else 0 := by
      funext e
      cases h : e i
      · rw [ind_false (fun a => by simp [a i (by simp)] at h)]; simp
      · simp only [if_true]; congr 1; simp [h]
    have indep : ∀ (e : Choice) (b : Bool), ind (∀ j ∈ F, put e i b j = true) = ind (∀ j ∈ F, e j = true) := by
      intro e b; congr 1; apply propext
      constructor <;> intro a j hj <;> have hij : j ≠ i := (fun h => hi (h ▸ hj)) <;> have := a j hj <;>
        simpa [put, hij] using this
    simp only [Pr, split]
    rw [Ex_indep ps i _ indep]
    have := ih (List.nodup_cons.1 hF).2
    simp only [Pr] at this
    rw [this, wgt]

theorem wgt_mono {p q : Nat → Rat} (hp : ∀ i, 0 ≤ p i) (h : ∀ i, p i ≤ q i) (F : List Nat) : wgt p F ≤ wgt q F := by
  induction F with
  | nil => exact Rat.le_refl
  | cons i F ih =>
    have a := Rat.mul_le_mul_of_nonneg_left ih (hp i)
    have b := Rat.mul_le_mul_of_nonneg_right (h i) (wgt_nonneg (fun j => Rat.le_trans (hp j) (h j)) F)
    exact Rat.le_trans a b

/-- **Union bound over fault sets.**  If each bad pattern contains, without repetition, some member of the family `𝓕`,
then the bad patterns weigh no more than the members of `𝓕` together. -/
theorem Pr_cover {ps : List Rat} (h : Law ps) {q : Nat → Rat} (hq : ∀ i, ps.getD i 0 ≤ q i) (𝓕 : List (List Nat))
    {A : Choice → Prop} (cover : ∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) :
    Pr ps A ≤ rsum 𝓕 (wgt q) := by
  have q0 : ∀ i, 0 ≤ q i := fun i => Rat.le_trans (h.getD_nonneg i) (hq i)
  have one : ∀ F : List Nat, Pr ps (fun e => F.Nodup ∧ ∀ i ∈ F, e i = true) ≤ wgt q F := by
    intro F
    by_cases hF : F.Nodup
    · refine Rat.le_trans (Pr_mono h (B := fun e => ∀ i ∈ F, e i = true) fun e a => a.2) ?_
      rw [Pr_all ps hF]; exact wgt_mono h.getD_nonneg hq F
    · refine Rat.le_trans (Pr_mono h (B := fun _ => False) fun e a => hF a.1) ?_
      have : (fun _ : Choice => ind False) = fun _ => 0 := by funext e; exact ind_false id
      simp only [Pr, this, Ex_const]; exact wgt_nonneg q0 F
  refine Rat.le_trans ?_ (rsum_le (l := 𝓕) fun F _ => one F)
  simp only [Pr]
  rw [← Ex_rsum]
  refine Ex_mono h fun e => ?_
  by_cases hA : A e
  · obtain ⟨F, hF, hN, hs⟩ := cover e hA
    refine Rat.le_trans ?_ (le_rsum (fun _ _ => ind_nonneg _) hF)
    rw [ind_true hA, ind_true ⟨hN, hs⟩]; exact Rat.le_refl
  · rw [ind_false hA]; exact rsum_nonneg fun _ _ => ind_nonneg _

end LerProof
