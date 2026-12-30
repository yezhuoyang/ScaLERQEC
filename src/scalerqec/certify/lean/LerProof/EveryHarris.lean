import LerProof.Prob
/-!
# Harris' inequality

Errors happen independently of each other.  If two quantities both go down with each additional error, they help each other:

    𝔼[F · G] ≥ 𝔼[F] · 𝔼[G]                      (`harris`)
    ℙ[A ∧ B] ≥ ℙ[A] · ℙ[B]                      (`harris_events`)

So a lower end for "no error near here" and one for "no way of errors through there" may be multiplied, although the two events are about the same errors.
The same holds if both go up (`harris_up`), and the other way round if one goes up and the other one down (`harris_opposite`).
-/
namespace LerProof
open DecoderProof

/-- `e'` has all errors of `e`. -/
def Fewer (e e' : Choice) : Prop := ∀ i, e i = true → e' i = true

/-- `F` goes down, or stays, with each additional error. -/
def Falls (F : Choice → Rat) : Prop := ∀ e e', Fewer e e' → F e' ≤ F e

/-- `F` goes up, or stays, with each additional error. -/
def Rises (F : Choice → Rat) : Prop := ∀ e e', Fewer e e' → F e ≤ F e'

theorem Fewer.put {e e' : Choice} (h : Fewer e e') (b : Bool) : Fewer (cons b e) (cons b e') := fun i => by
  cases i with
  | zero => exact id
  | succ i => exact h i

theorem fewer_error (e : Choice) : Fewer (cons false e) (cons true e) := fun i => by
  cases i with
  | zero => exact fun h => (Bool.false_ne_true h).elim
  | succ i => exact id

theorem Falls.cons {F : Choice → Rat} (h : Falls F) (b : Bool) : Falls fun e => F (cons b e) := fun _ _ le => h _ _ (le.put b)

/-- **Harris' inequality**: quantities that go down with each independent error are positively correlated. -/
theorem harris {ps : List Rat} (law : Law ps) : ∀ {F G : Choice → Rat}, Falls F → Falls G → Ex ps F * Ex ps G ≤ Ex ps fun e => F e * G e := by
  induction ps with
  | nil => exact fun _ _ => Rat.le_refl
  | cons p ps ih =>
    intro F G hF hG
    obtain ⟨p₀, p₁⟩ := law.head
    have a := Rat.mul_le_mul_of_nonneg_left (ih law.tail (hF.cons false) (hG.cons false)) (show 0 ≤ 1 - p by grind)
    have b := Rat.mul_le_mul_of_nonneg_left (ih law.tail (hF.cons true) (hG.cons true)) p₀
    have f := Ex_mono law.tail fun e => hF _ _ (fewer_error e)
    have g := Ex_mono law.tail fun e => hG _ _ (fewer_error e)
    -- with and without this error both go the same way
    have diff {x y : Rat} (h : y ≤ x) : 0 ≤ x - y := by grind
    have c := Rat.mul_nonneg (Rat.mul_nonneg (diff p₁) p₀) (Rat.mul_nonneg (diff f) (diff g))
    simp only [Ex] at a b f g c ⊢
    grind

/-- Both go up. -/
theorem harris_up {ps : List Rat} (law : Law ps) {F G : Choice → Rat} (hF : Rises F) (hG : Rises G) : Ex ps F * Ex ps G ≤ Ex ps fun e => F e * G e := by
  have := harris law (F := fun e => -1 * F e) (G := fun e => -1 * G e) (fun e e' h => by have := hF e e' h; grind) fun e e' h => by have := hG e e' h; grind
  rw [Ex_mul, Ex_mul, show (fun e => -1 * F e * (-1 * G e)) = fun e => F e * G e from funext fun e => by grind] at this
  grind

/-- One goes down and the other one up. -/
theorem harris_opposite {ps : List Rat} (law : Law ps) {F G : Choice → Rat} (hF : Falls F) (hG : Rises G) : (Ex ps fun e => F e * G e) ≤ Ex ps F * Ex ps G := by
  have := harris law (G := fun e => -1 * G e) hF fun e e' h => by have := hG e e' h; grind
  rw [Ex_mul, show (fun e => F e * (-1 * G e)) = fun e => -1 * (F e * G e) from funext fun e => by grind, Ex_mul] at this
  grind

/-- **Harris' inequality for events** that no additional error can bring about. -/
theorem harris_events {ps : List Rat} (law : Law ps) {A B : Choice → Prop} (hA : ∀ e e', Fewer e e' → A e' → A e) (hB : ∀ e e', Fewer e e' → B e' → B e) :
    Pr ps A * Pr ps B ≤ Pr ps fun e => A e ∧ B e := by
  refine Rat.le_trans (harris law (fun e e' h => ind_mono (hA e e' h)) fun e e' h => ind_mono (hB e e' h)) (Ex_mono law fun e => ?_)
  by_cases a : A e
  · by_cases b : B e
    · rw [ind_true a, ind_true b, ind_true ⟨a, b⟩, Rat.mul_one]; exact Rat.le_refl
    · rw [ind_false b, Rat.mul_zero]; exact ind_nonneg _
  · rw [ind_false a, Rat.zero_mul]; exact ind_nonneg _

end LerProof
