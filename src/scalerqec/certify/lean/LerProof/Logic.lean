import LerProof.Prob
/-!
# A Hoare logic for error rates

A memory experiment is a small probabilistic program: noise flips bits, a decoder runs, and the run is good or bad.
`Cmd.E c ψ s` is the expected value of `ψ` after running `c` from `s`.  Two judgements are used.

* `Der φ c ψ` is quantitative: the expected value of `ψ` after `c` is at most `φ` before it.  Its rules are sound and,
  relative to true inequalities between expectations, complete.
* `Risk A c B ε` is the error-budget triple: started in `A`, the program ends outside `B` with probability at most `ε`.
  A deterministic triple is the case `ε = 0`, budgets add under sequencing and under conjunction, and the exploration
  rule (`LerProof.Explore`) bounds the noise part.
-/
namespace LerProof
open DecoderProof

inductive Cmd (σ : Type) : Type
  | skip : Cmd σ
  | act (f : σ → σ) : Cmd σ
  | flip (p : Rat) (f : σ → σ) : Cmd σ
  /-- At most one of the listed steps happens, each with its probability. -/
  | any (l : List (Rat × (σ → σ))) : Cmd σ
  | seq (a b : Cmd σ) : Cmd σ
  | cond (c : σ → Bool) (a b : Cmd σ) : Cmd σ
  | iter (n : Nat) (a : Cmd σ) : Cmd σ

namespace Cmd
variable {σ : Type}

/-- Repeat a transformer of expectations. -/
def rep (T : (σ → Rat) → σ → Rat) : Nat → (σ → Rat) → σ → Rat
  | 0, ψ => ψ
  | n + 1, ψ => T (rep T n ψ)

/-- Expected value of `ψ` after at most one of the listed steps, where `rest` is the probability of all other cases. -/
def mix (ψ : σ → Rat) (s : σ) : List (Rat × (σ → σ)) → Rat → Rat
  | [], rest => rest * ψ s
  | a :: l, rest => a.1 * ψ (a.2 s) + mix ψ s l (rest - a.1)

/-- The listed steps have probabilities, and their sum is at most `rest`. -/
def Share : List (Rat × (σ → σ)) → Rat → Prop
  | [], rest => 0 ≤ rest
  | a :: l, rest => 0 ≤ a.1 ∧ Share l (rest - a.1)

/-- Expected value of `ψ` after the program. -/
def E : Cmd σ → (σ → Rat) → σ → Rat
  | skip, ψ => ψ
  | act f, ψ => fun s => ψ (f s)
  | flip p f, ψ => fun s => (1 - p) * ψ s + p * ψ (f s)
  | any l, ψ => fun s => mix ψ s l 1
  | seq a b, ψ => a.E (b.E ψ)
  | cond c a b, ψ => fun s => if c s then a.E ψ s else b.E ψ s
  | iter n a, ψ => rep a.E n ψ

/-- All numbers are probabilities. -/
def Fair : Cmd σ → Prop
  | skip => True
  | act _ => True
  | flip p _ => 0 ≤ p ∧ p ≤ 1
  | any l => Share l 1
  | seq a b => a.Fair ∧ b.Fair
  | cond _ a b => a.Fair ∧ b.Fair
  | iter _ a => a.Fair

theorem rep_mono {T : (σ → Rat) → σ → Rat} (hT : ∀ φ ψ, (∀ s, φ s ≤ ψ s) → ∀ s, T φ s ≤ T ψ s) (n : Nat)
    {φ ψ : σ → Rat} (h : ∀ s, φ s ≤ ψ s) : ∀ s, rep T n φ s ≤ rep T n ψ s := by
  induction n with
  | zero => exact h
  | succ n ih => exact hT _ _ ih

theorem mix_mono {φ ψ : σ → Rat} (h : ∀ s, φ s ≤ ψ s) (s : σ) {l : List (Rat × (σ → σ))} {rest : Rat}
    (hl : Share l rest) : mix φ s l rest ≤ mix ψ s l rest := by
  induction l generalizing rest with
  | nil => exact Rat.mul_le_mul_of_nonneg_left (h s) hl
  | cons a l ih =>
    have now := Rat.mul_le_mul_of_nonneg_left (h (a.2 s)) hl.1
    have later := ih hl.2
    simp only [mix]; grind

theorem mix_add (φ ψ : σ → Rat) (s : σ) (l : List (Rat × (σ → σ))) (rest : Rat) :
    mix (fun s => φ s + ψ s) s l rest = mix φ s l rest + mix ψ s l rest := by
  induction l generalizing rest with
  | nil => simp only [mix]; grind
  | cons a l ih => simp only [mix, ih]; grind

theorem mix_const (k : Rat) (s : σ) (l : List (Rat × (σ → σ))) (rest : Rat) : mix (fun _ => k) s l rest = rest * k := by
  induction l generalizing rest with
  | nil => rfl
  | cons a l ih => simp only [mix, ih]; grind

theorem E_mono {c : Cmd σ} (hc : c.Fair) {φ ψ : σ → Rat} (h : ∀ s, φ s ≤ ψ s) : ∀ s, c.E φ s ≤ c.E ψ s := by
  induction c generalizing φ ψ with
  | skip => exact h
  | act f => exact fun s => h (f s)
  | flip p f =>
    intro s
    have a := Rat.mul_le_mul_of_nonneg_left (h s) (c := 1 - p) (by have := hc.2; grind)
    have b := Rat.mul_le_mul_of_nonneg_left (h (f s)) hc.1
    simp only [E]; grind
  | any l => exact fun s => mix_mono h s hc
  | seq a b iha ihb => exact iha hc.1 (ihb hc.2 h)
  | cond c a b iha ihb =>
    intro s; simp only [E]; split
    · exact iha hc.1 h s
    · exact ihb hc.2 h s
  | iter n a ih => exact rep_mono (fun _ _ h => ih hc h) n h

theorem rep_add {T : (σ → Rat) → σ → Rat} (hT : ∀ φ ψ s, T (fun s => φ s + ψ s) s = T φ s + T ψ s) (n : Nat)
    (φ ψ : σ → Rat) : ∀ s, rep T n (fun s => φ s + ψ s) s = rep T n φ s + rep T n ψ s := by
  induction n with
  | zero => exact fun _ => rfl
  | succ n ih =>
    intro s
    have : rep T n (fun s => φ s + ψ s) = fun s => rep T n φ s + rep T n ψ s := funext ih
    simp only [rep, this, hT]

theorem E_add (c : Cmd σ) (φ ψ : σ → Rat) : ∀ s, c.E (fun s => φ s + ψ s) s = c.E φ s + c.E ψ s := by
  induction c generalizing φ ψ with
  | skip => exact fun _ => rfl
  | act f => exact fun _ => rfl
  | flip p f => intro s; simp only [E]; grind
  | any l => exact fun s => mix_add φ ψ s l 1
  | seq a b iha ihb =>
    intro s
    have : b.E (fun s => φ s + ψ s) = fun s => b.E φ s + b.E ψ s := funext (ihb φ ψ)
    simp only [E, this, iha]
  | cond c a b iha ihb =>
    intro s; simp only [E]; split
    · exact iha φ ψ s
    · exact ihb φ ψ s
  | iter n a ih => exact rep_add ih n φ ψ

theorem rep_const {T : (σ → Rat) → σ → Rat} {k : Rat} (hT : T (fun _ => k) = fun _ => k) (n : Nat) :
    rep T n (fun _ => k) = fun _ => k := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [rep, ih, hT]

theorem E_const (c : Cmd σ) (k : Rat) : c.E (fun _ => k) = fun _ => k := by
  induction c with
  | skip => rfl
  | act f => rfl
  | flip p f => funext s; simp only [E]; grind
  | any l => funext s; simp only [E, mix_const]; grind
  | seq a b iha ihb => simp only [E, ihb, iha]
  | cond c a b iha ihb => funext s; simp only [E, iha, ihb]; split <;> rfl
  | iter n a ih => exact rep_const ih n

end Cmd

/-! ## The quantitative rules -/

variable {σ : Type}

/-- `Der φ c ψ`: derivable upper bounds on expected values. -/
inductive Der : (σ → Rat) → Cmd σ → (σ → Rat) → Prop
  | skip (ψ : σ → Rat) : Der ψ .skip ψ
  | act (f : σ → σ) (ψ : σ → Rat) : Der (fun s => ψ (f s)) (.act f) ψ
  | flip (p : Rat) (f : σ → σ) (ψ : σ → Rat) : Der (fun s => (1 - p) * ψ s + p * ψ (f s)) (.flip p f) ψ
  | any (l : List (Rat × (σ → σ))) (ψ : σ → Rat) : Der (fun s => Cmd.mix ψ s l 1) (.any l) ψ
  | seq {φ χ ψ : σ → Rat} {a b : Cmd σ} : Der φ a χ → Der χ b ψ → Der φ (.seq a b) ψ
  | cond {φ φ' ψ : σ → Rat} {c : σ → Bool} {a b : Cmd σ} :
      Der φ a ψ → Der φ' b ψ → Der (fun s => if c s then φ s else φ' s) (.cond c a b) ψ
  /-- A loop is bounded by a family of invariants, one for each number of rounds still to run. -/
  | iter {n : Nat} {a : Cmd σ} (inv : Nat → σ → Rat) :
      (∀ i, i < n → Der (inv (i + 1)) a (inv i)) → Der (inv n) (.iter n a) (inv 0)
  /-- Consequence. -/
  | weaken {φ φ' ψ ψ' : σ → Rat} {c : Cmd σ} :
      (∀ s, φ' s ≤ φ s) → Der φ' c ψ' → (∀ s, ψ s ≤ ψ' s) → Der φ c ψ

/-- Derivable bounds hold. -/
theorem Der.sound {φ ψ : σ → Rat} {c : Cmd σ} (h : Der φ c ψ) (hc : c.Fair) : ∀ s, c.E ψ s ≤ φ s := by
  induction h with
  | skip | act | flip | any => exact fun _ => Rat.le_refl
  | seq _ _ iha ihb => exact fun s => Rat.le_trans (Cmd.E_mono hc.1 (ihb hc.2) s) (iha hc.1 s)
  | cond _ _ iha ihb =>
    intro s; simp only [Cmd.E]; split
    · exact iha hc.1 s
    · exact ihb hc.2 s
  | @iter n a inv _ ih =>
    have : ∀ k, k ≤ n → ∀ s, Cmd.rep a.E k (inv 0) s ≤ inv k s := by
      intro k
      induction k with
      | zero => exact fun _ _ => Rat.le_refl
      | succ k ihk =>
        exact fun hk s => Rat.le_trans (Cmd.E_mono (c := a) hc (ihk (by omega)) s) (ih k (by omega) hc s)
    exact this n (Nat.le_refl n)
  | weaken h₁ _ h₂ ih => exact fun s => Rat.le_trans (Rat.le_trans (Cmd.E_mono hc h₂ s) (ih hc s)) (h₁ s)

/-- The expected value itself is derivable. -/
theorem Der.exact (c : Cmd σ) (ψ : σ → Rat) : Der (c.E ψ) c ψ := by
  induction c generalizing ψ with
  | skip => exact .skip ψ
  | act f => exact .act f ψ
  | flip p f => exact .flip p f ψ
  | any l => exact .any l ψ
  | seq a b iha ihb => exact .seq (iha _) (ihb _)
  | cond c a b iha ihb => exact .cond (iha _) (ihb _)
  | iter n a ih => exact .iter (fun k => Cmd.rep a.E k ψ) fun i _ => ih _

/-- Every true bound is derivable, given the inequality between expectations that the consequence rule asks for. -/
theorem Der.complete {φ ψ : σ → Rat} {c : Cmd σ} (h : ∀ s, c.E ψ s ≤ φ s) : Der φ c ψ :=
  .weaken h (Der.exact c ψ) fun _ => Rat.le_refl

/-! ## Error-budget triples -/

/-- Started in `A`, the program ends outside `B` with probability at most `ε`.  This is what the inequality says if all
probabilities in the program are proper (`Cmd.Fair`). -/
def Risk (A : σ → Prop) (c : Cmd σ) (B : σ → Prop) (ε : Rat) : Prop := ∀ s, A s → c.E (fun t => ind (¬ B t)) s ≤ ε

namespace Risk
variable {A A' B B' C : σ → Prop} {a b c : Cmd σ} {ε δ : Rat}

theorem of_der {φ : σ → Rat} (hc : c.Fair) (h : Der φ c fun t => ind (¬ B t)) (hA : ∀ s, A s → φ s ≤ ε) :
    Risk A c B ε := fun s hs => Rat.le_trans (h.sound hc s) (hA s hs)

/-- Nothing is lost: every valid triple has a derivation in the quantitative calculus `Der`. -/
theorem to_der (h : Risk A c B ε) : ∃ φ : σ → Rat, Der φ c (fun t => ind (¬ B t)) ∧ ∀ s, A s → φ s ≤ ε :=
  ⟨_, Der.exact c _, h⟩

theorem weaken (hc : c.Fair) (hA : ∀ s, A s → A' s) (h : Risk A' c B' ε) (hB : ∀ s, B' s → B s) (hε : ε ≤ δ) :
    Risk A c B δ := fun s hs =>
  Rat.le_trans (Rat.le_trans (Cmd.E_mono hc (fun _ => ind_mono fun n m => n (hB _ m)) s) (h s (hA s hs))) hε

/-- A deterministic step that is correct has budget zero.  This is where a Hoare triple about a decoder enters. -/
theorem act {f : σ → σ} (h : ∀ s, A s → B (f s)) : Risk A (.act f) B 0 := fun s hs => by
  simp only [Cmd.E]; rw [ind_false (fun n => n (h s hs))]; exact Rat.le_refl

theorem skip : Risk A .skip A 0 := fun s hs => by
  simp only [Cmd.E]; rw [ind_false (fun n => n hs)]; exact Rat.le_refl

/-- A flip that is harmless when it does not fire costs its probability. -/
theorem flip {p : Rat} {f : σ → σ} (hp : 0 ≤ p) (h : ∀ s, A s → B s) : Risk A (.flip p f) B p := fun s hs => by
  have := Rat.mul_le_mul_of_nonneg_left (ind_le_one (¬ B (f s))) hp
  simp only [Cmd.E]; rw [ind_false (fun n => n (h s hs))]; grind

/-- A noisy operation that is harmless when no fault occurs costs the total probability of its faults. -/
theorem any {l : List (Rat × (σ → σ))} (hl : Cmd.Share l 1) (h : ∀ s, A s → B s) :
    Risk A (.any l) B (rsum l fun a => a.1) := fun s hs => by
  have : ∀ rest, Cmd.Share l rest → Cmd.mix (fun t => ind (¬ B t)) s l rest ≤ rsum l fun a => a.1 := by
    clear hl
    induction l with
    | nil => intro rest _; simp only [Cmd.mix, rsum_nil]; rw [ind_false (fun n => n (h s hs))]; grind
    | cons a l ih =>
      intro rest hl
      have now := Rat.mul_le_mul_of_nonneg_left (ind_le_one (¬ B (a.2 s))) hl.1
      have later := ih _ hl.2
      simp only [Cmd.mix, rsum_cons]; grind
  exact this 1 hl

theorem indicator_split (hc : c.Fair) (k : Rat) (hk : 0 ≤ k) (ψ : σ → Rat) (h₁ : ∀ t, ψ t ≤ 1)
    (h : ∀ t, B t → ψ t ≤ k) (hψ : Risk A c B ε) : ∀ s, A s → c.E ψ s ≤ ε + k := fun s hs => by
  have bound : ∀ t, ψ t ≤ ind (¬ B t) + k := by
    intro t
    by_cases hB : B t
    · rw [ind_false (fun n => n hB)]; have := h t hB; grind
    · rw [ind_true hB]; have := h₁ t; grind
  have := Cmd.E_mono hc bound s
  rw [Cmd.E_add, Cmd.E_const] at this
  have := hψ s hs; grind

/-- Budgets add along a sequence. -/
theorem seq (ha : a.Fair) (hb : b.Fair) (hδ : 0 ≤ δ) (h₁ : Risk A a B ε) (h₂ : Risk B b C δ) :
    Risk A (.seq a b) C (ε + δ) :=
  indicator_split ha δ hδ _ (fun t => by
    have := Cmd.E_mono hb (φ := fun t => ind (¬ C t)) (ψ := fun _ => 1) (fun _ => ind_le_one _) t
    rwa [Cmd.E_const] at this) h₂ h₁

/-- Budgets add under conjunction (union bound). -/
theorem both (hc : c.Fair) (h₁ : Risk A c B ε) (h₂ : Risk A c C δ) : Risk A c (fun s => B s ∧ C s) (ε + δ) :=
  fun s hs => by
    have := Cmd.E_mono hc (φ := fun t => ind (¬ (B t ∧ C t))) (ψ := fun t => ind (¬ B t) + ind (¬ C t)) (fun t => by
      by_cases hB : B t <;> by_cases hC : C t <;>
        simp only [hB, hC, ind_true, ind_false, not_true_eq_false, not_false_eq_true, and_self, and_false, and_true] <;>
        grind) s
    rw [Cmd.E_add] at this
    have := h₁ s hs; have := h₂ s hs; grind

theorem cond {g : σ → Bool} (h₁ : Risk (fun s => A s ∧ g s = true) a B ε) (h₂ : Risk (fun s => A s ∧ g s = false) b B ε) :
    Risk A (.cond g a b) B ε := fun s hs => by
  simp only [Cmd.E]
  cases h : g s
  · simpa using h₂ s ⟨hs, h⟩
  · simpa using h₁ s ⟨hs, h⟩

/-- A loop that keeps an invariant except with probability `ε` per round. -/
theorem iter (ha : a.Fair) (hε : 0 ≤ ε) (h : Risk A a A ε) (n : Nat) : Risk A (.iter n a) A (n * ε) := by
  induction n with
  | zero => intro s hs; have := skip (A := A) s hs; simpa [Cmd.E, Cmd.rep, Rat.zero_mul] using this
  | succ n ih =>
    have := seq (b := .iter n a) ha ha (Rat.mul_nonneg (by exact_mod_cast Nat.zero_le n) hε) h ih
    intro s hs
    have := this s hs
    simp only [Cmd.E, Cmd.rep] at this ⊢
    have e : ((n + 1 : Nat) : Rat) * ε = ε + n * ε := by simp only [Rat.natCast_add]; grind
    rw [e]; exact this

end Risk
end LerProof
