import LerProof.EveryTube
/-!
# Why the program for the edges close to a curve is right

`Tube.most` is at least the number of units of all edges close to a curve (`tube_le`): each edge is counted at the first place that it is close to, for the end that is close, and
`fresh` counts it there.
-/
namespace LerProof.Memory.Ways
open DecoderProof

/-- Different members of a larger list. -/
theorem nsum_inject {α β : Type} {l : List α} {m : List β} (g : α → β) (nodup : l.Nodup) (inj : ∀ a ∈ l, ∀ a' ∈ l, g a = g a' → a = a') (sub : ∀ a ∈ l, g a ∈ m) {f : α → Nat} {h : β → Nat}
    (le : ∀ a ∈ l, f a ≤ h (g a)) : nsum l f ≤ nsum m h := by
  have := rsum_into (f := fun b => (h b : Rat)) (nodup_map nodup inj) (m := m) (fun b hb => by obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hb; exact sub a ha) fun _ _ => Rat.natCast_nonneg
  rw [← nsum_cast, ← nsum_cast] at this
  have := Rat.natCast_le_natCast.1 this
  rw [nsum_map] at this
  exact Nat.le_trans (nsum_le le) this

theorem offsets_bounds {D Z : Nat} {v : Int × Int × Int} (h : v ∈ offsets D Z) : v.1.natAbs ≤ D ∧ v.2.1.natAbs ≤ D ∧ v.2.2.natAbs ≤ Z := by
  simp only [offsets, List.mem_flatMap, List.mem_map, List.mem_range] at h
  obtain ⟨i, hi, j, hj, k, hk, rfl⟩ := h
  simp only; omega

namespace Tube
variable {B : Tube} {r : Nat}

/-- What the numbers of the program have to fulfil. -/
def Ready (B : Tube) : Prop := B.d % 2 = 1 ∧ 3 ≤ B.d ∧ 0 < B.W.time ∧ 2 * (B.d + B.ρ) + 16 ≤ 1024
instance (B : Tube) : Decidable B.Ready := by unfold Ready; infer_instance

/-- From one end of a step to the other. -/
def kindOf (e : Point × Point) : Point := (e.2.1 - e.1.1, e.2.2.1 - e.1.2.1, e.2.2.2 - e.1.2.2)
/-- The units of a step. -/
def units (B : Tube) (e : Point × Point) : Nat := B.F e.1.1 e.1.2.1 (kindOf e)

/-- From the place `Q` to `A`. -/
def to (Q A : Point) : Int × Int × Int := ((A.1 : Int) - Q.1, (A.2.1 : Int) - Q.2.1, (A.2.2 : Int) - Q.2.2)
/-- `A` is a check close to `Q`. -/
def Hits (B : Tube) (Q A : Point) : Prop := (1 ≤ A.1 ∧ A.1 < B.d) ∧ B.W.gapOf (to Q A) < B.ρ
/-- `Q` is a check, and one of the ends of the step is close to it. -/
def Near (B : Tube) (Q : Point) (e : Point × Point) : Prop := (1 ≤ Q.1 ∧ Q.1 < B.d) ∧ (B.Hits Q e.1 ∨ B.Hits Q e.2)

instance (Q A : Point) : Decidable (B.Hits Q A) := by unfold Hits; infer_instance
instance (Q : Point) (e : Point × Point) : Decidable (B.Near Q e) := by unfold Near; infer_instance

/-- A displacement with small numbers. -/
def Fine (B : Tube) (v : Int × Int × Int) : Prop := v.1.natAbs ≤ B.d + B.ρ + 4 ∧ v.2.1.natAbs ≤ B.d + B.ρ + 4 ∧ v.2.2.natAbs ≤ B.d + B.ρ + 4

theorem enc_int {v : Int × Int × Int} (hv : B.Fine v) : (B.enc v : Int) = (v.1 + B.z) * 1048576 + ((v.2.1 + B.z) * 1024 + (v.2.2 + B.z)) := by
  simp only [Fine, enc, z] at *; omega

theorem enc_inj (ready : B.Ready) {v w : Int × Int × Int} (hv : B.Fine v) (hw : B.Fine w) (h : B.enc v = B.enc w) : v = w := by
  obtain ⟨-, -, -, small⟩ := ready
  have a := enc_int hv
  have b := enc_int hw
  rw [h, b] at a
  clear h b
  obtain ⟨v₁, v₂, v₃⟩ := v
  obtain ⟨w₁, w₂, w₃⟩ := w
  simp only [Fine, z] at *
  have h₁ : v₁ = w₁ := by omega
  subst h₁
  have h₂ : v₂ = w₂ := by omega
  subst h₂
  have h₃ : v₃ = w₃ := by omega
  subst h₃
  rfl

theorem nearby_fine {v : Int × Int × Int} (h : v ∈ B.nearby) : B.Fine v ∧ B.W.gapOf v < B.ρ := by
  obtain ⟨h, g⟩ := List.mem_filter.1 h
  have := offsets_bounds h
  have := Nat.div_le_self B.ρ B.W.time
  exact ⟨by unfold Fine; omega, Nat.le_of_ble_eq_true g⟩

theorem has_spec (ready : B.Ready) {v : Int × Int × Int} (hv : B.Fine v) (h : has (B.nearby.map B.enc) (B.enc v) = true) : B.W.gapOf v < B.ρ := by
  have mem : ∀ {l : List Nat} {a : Nat}, has l a = true → a ∈ l := by
    intro l a h
    induction l with
    | nil => cases h
    | cons b l ih =>
      have h : (Nat.beq a b || has l a) = true := h
      rcases Bool.or_eq_true_iff.1 h with h | h
      · exact Nat.eq_of_beq_eq_true h ▸ List.mem_cons_self
      · exact List.mem_cons_of_mem _ (ih h)
  obtain ⟨w, hw, same⟩ := List.mem_map.1 (mem h)
  obtain ⟨fine, g⟩ := nearby_fine hw
  exact enc_inj ready fine hv same ▸ g

theorem mem_nearby (ready : B.Ready) {Q A : Point} (hQ : Inner B.d r Q) (hA : Here B.d r A) (h : B.Hits Q A) : to Q A ∈ B.nearby := by
  obtain ⟨-, -, time, -⟩ := ready
  obtain ⟨a, b⟩ := Plan.inner_near hQ ⟨hA, h.1⟩
  refine List.mem_filter.2 ⟨mem_offsets a b ((Nat.le_div_iff_mul_le time).2 ?_), Nat.ble_eq_true_of_le h.2⟩
  have := B.W.time_gap (to Q A).1 (to Q A).2.1 (to Q A).2.2
  have : B.W.gap (to Q A).1 (to Q A).2.1 (to Q A).2.2 < B.ρ := h.2
  rw [Nat.mul_comm]
  exact Nat.le_trans ‹_› (Nat.le_of_lt this)

/-- Where a step is counted. -/
def code (B : Tube) (Q : Point) (e : Point × Point) : Code := if B.Hits Q e.1 then (true, B.enc (to Q e.1), kindOf e) else (false, B.enc (to Q e.2), kindOf e)

/-- The numbers of a displacement, back from its code. -/
theorem enc_parts (ready : B.Ready) {v : Int × Int × Int} (hv : B.Fine v) : ((B.enc v / 1048576 : Nat) : Int) = v.1 + B.z ∧ ((B.enc v / 1024 % 1024 : Nat) : Int) = v.2.1 + B.z := by
  obtain ⟨-, -, -, small⟩ := ready
  have split {n a b c : Nat} (h : n = a * 1048576 + (b * 1024 + c)) (hb : b < 1024) (hc : c < 1024) : n / 1048576 = a ∧ n / 1024 % 1024 = b := by omega
  have e := enc_int hv
  simp only [Fine] at hv
  have hz : B.z = B.d + B.ρ + 4 := rfl
  obtain ⟨a, ha⟩ : ∃ a : Nat, (a : Int) = v.1 + B.z := ⟨(v.1 + B.z).toNat, by omega⟩
  obtain ⟨b, hb⟩ : ∃ a : Nat, (a : Int) = v.2.1 + B.z := ⟨(v.2.1 + B.z).toNat, by omega⟩
  obtain ⟨c, hc⟩ : ∃ a : Nat, (a : Int) = v.2.2 + B.z := ⟨(v.2.2 + B.z).toNat, by omega⟩
  rw [← ha, ← hb, ← hc] at e
  obtain ⟨h₁, h₂⟩ := split (n := B.enc v) (a := a) (b := b) (c := c) (by omega) (by omega) (by omega)
  rw [h₁, h₂]; exact ⟨ha, hb⟩

/-- `term`, if the edge is there and new. -/
theorem term_eq {l u : Nat} {e : Side} {A : Point} (ha : l + e.x = A.1 + B.z) (hb : u + e.y = A.2.1 + B.z) (low : A.1 < B.d) (here : A.1 ≤ 2 * A.2.1 ∧ 2 * A.2.1 ≤ A.1 + B.d)
    (here' : A.1 + e.κ.1 ≤ 2 * (A.2.1 + e.κ.2.1) ∧ 2 * (A.2.1 + e.κ.2.1) ≤ A.1 + e.κ.1 + B.d) (top : A.1 + e.κ.1 ≤ B.d) (kind : e.κ.1 = 1 ∨ 1 ≤ A.1)
    (first : e.first = true → 1 ≤ A.1) (second : e.first = false → A.1 + e.κ.1 < B.d ∧ (e.n = true → A.1 = 0)) (hm : e.m = true → A.1 = 0) (hm' : e.m' = true → A.1 + e.κ.1 = B.d) :
    B.term l u e = B.F A.1 A.2.1 e.κ := by
  unfold term
  simp only [force_eq, ha, hb, Nat.add_sub_cancel]
  rw [cond_eq_ite, if_pos]
  have lt {a b : Nat} : Nat.blt a b = true ↔ a < b := by rw [Nat.blt_eq]
  have pos : Nat.blt B.z (A.1 + B.z) = decide (1 ≤ A.1) := by
    rw [Bool.eq_iff_iff, lt, decide_eq_true_eq]; omega
  have below : Nat.blt (A.1 + B.z + e.κ.1) (B.z + B.d) = decide (A.1 + e.κ.1 < B.d) := by
    rw [Bool.eq_iff_iff, lt, decide_eq_true_eq]; omega
  rw [pos, below]
  simp only [Bool.and_eq_true, Nat.ble_eq, lt, Bool.or_eq_true, Nat.beq_eq, decide_eq_true_eq]
  refine ⟨⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩, ⟨?_, ?_⟩, ?_⟩
  · cases h : e.first with
    | true => simp [first h]
    | false =>
      have := second h
      cases h' : e.n with
      | true => have a := this.2 h'; have b := this.1; simp; omega
      | false => simp [this.1]
  · cases h : e.m with
    | true => simp [hm h]
    | false => simp
  · cases h : e.m' with
    | true => simp [hm' h]
    | false => simp

private theorem pack₁ {n m o : Nat} {a b c z : Int} {i j k : Nat} (h : (n : Int) = (a + i + z) * 1048576 + ((b + j + z) * 1024 + (c + k + z)))
    (h' : (m : Int) = (a + z) * 1048576 + ((b + z) * 1024 + (c + z))) (ho : o = i * 1048576 + (j * 1024 + k)) : n = m + o := by omega
private theorem pack₂ {n m : Nat} {a b c z i j k : Int} {δ δ' : Nat} (h : (n : Int) = (a + i + z) * 1048576 + ((b + j + z) * 1024 + (c + k + z)))
    (h' : (m : Int) = (a + z) * 1048576 + ((b + z) * 1024 + (c + z))) (go : (δ : Int) - δ' = i * 1048576 + (j * 1024 + k)) : m + δ - δ' = n := by omega

theorem lower_true (a : Nat) (κ : Point) : lower (true, a, κ) = a := rfl
theorem lower_false (a : Nat) (κ : Point) : lower (false, a, κ) = a - off κ := cond_false _ _

/-- The codes of the two ends of a step, seen from two places. -/
theorem enc_ends {P Q A A' κ : Point} {δ δ' : Nat} (hA : A' = shift A κ) (few : κ.1 ≤ 1 ∧ κ.2.1 ≤ 1 ∧ κ.2.2 ≤ 1)
    (a₁ : (to Q A).1.natAbs ≤ B.d + B.ρ) (a₂ : (to Q A).2.1.natAbs ≤ B.d + B.ρ) (a₃ : (to Q A).2.2.natAbs ≤ B.d + B.ρ)
    (one : (to P Q).1.natAbs ≤ 1 ∧ (to P Q).2.1.natAbs ≤ 1 ∧ (to P Q).2.2.natAbs ≤ 1) (go : (δ : Int) - δ' = (to P Q).1 * 1048576 + ((to P Q).2.1 * 1024 + (to P Q).2.2)) :
    B.enc (to Q A') = B.enc (to Q A) + off κ ∧ B.enc (to Q A) + δ - δ' = B.enc (to P A) ∧ B.enc (to P A') = B.enc (to P A) + off κ ∧ B.Fine (to P A) ∧ B.Fine (to P A') := by
  subst hA
  have b₁ : (to Q (shift A κ)).1 = (to Q A).1 + κ.1 := by simp only [to, shift]; omega
  have b₂ : (to Q (shift A κ)).2.1 = (to Q A).2.1 + κ.2.1 := by simp only [to, shift]; omega
  have b₃ : (to Q (shift A κ)).2.2 = (to Q A).2.2 + κ.2.2 := by simp only [to, shift]; omega
  have c₁ : (to P A).1 = (to Q A).1 + (to P Q).1 := by simp only [to]; omega
  have c₂ : (to P A).2.1 = (to Q A).2.1 + (to P Q).2.1 := by simp only [to]; omega
  have c₃ : (to P A).2.2 = (to Q A).2.2 + (to P Q).2.2 := by simp only [to]; omega
  have d₁ : (to P (shift A κ)).1 = (to P A).1 + κ.1 := by simp only [to, shift]; omega
  have d₂ : (to P (shift A κ)).2.1 = (to P A).2.1 + κ.2.1 := by simp only [to, shift]; omega
  have d₃ : (to P (shift A κ)).2.2 = (to P A).2.2 + κ.2.2 := by simp only [to, shift]; omega
  have hz : B.z = B.d + B.ρ + 4 := rfl
  have fine₁ : B.Fine (to Q A) := by unfold Fine; omega
  have fine₂ : B.Fine (to Q (shift A κ)) := by unfold Fine; omega
  have fine₃ : B.Fine (to P A) := by unfold Fine; omega
  have fine₄ : B.Fine (to P (shift A κ)) := by unfold Fine; omega
  have e₁ := enc_int fine₁
  have e₂ := enc_int fine₂
  have e₃ := enc_int fine₃
  have e₄ := enc_int fine₄
  rw [b₁, b₂, b₃] at e₂
  rw [d₁, d₂, d₃] at e₄
  rw [c₁, c₂, c₃] at e₃ e₄
  exact ⟨pack₁ e₂ e₁ rfl, pack₂ e₃ e₁ go, pack₁ e₄ e₃ rfl, fine₃, fine₄⟩

variable (B r) in
/-- The units of the edges that are close to `Q` and not to `P`. -/
def onto (old : Bool) (P Q : Point) : Nat := nsum (steps B.d r) fun e => if B.Near Q e ∧ ¬ (old = true ∧ B.Near P e) then B.units e else 0

/-- **The new edges at a place**: close to `Q` and not to the place `P` before it. -/
theorem fresh_le (ready : B.Ready) {old : Bool} {P Q : Point} {δ δ' : Nat} (hQ : Inner B.d r Q) (inner : old = true → 1 ≤ P.1 ∧ P.1 < B.d)
    (one : (to P Q).1.natAbs ≤ 1 ∧ (to P Q).2.1.natAbs ≤ 1 ∧ (to P Q).2.2.natAbs ≤ 1) (go : (δ : Int) - δ' = (to P Q).1 * 1048576 + ((to P Q).2.1 * 1024 + (to P Q).2.2)) :
    B.onto r old P Q ≤ B.fresh (B.sideList old δ δ') P.1 P.2.1 := by
  unfold onto
  have odd := ready.1
  have hd := ready.2.1
  have small := ready.2.2.2
  -- the kind of a step
  have kind {e : Point × Point} (he : e ∈ steps B.d r) : kindOf e ∈ kinds ∧ e.2 = shift e.1 (kindOf e) ∧ Here B.d r e.1 ∧ Here B.d r e.2 ∧ e.1.1 < B.d ∧ ((kindOf e).1 = 1 ∨ 1 ≤ e.1.1) := by
    obtain ⟨κ, hκ, h, rest⟩ := (mem_steps odd).1 he
    have : kindOf e = κ := by
      rw [kindOf, h]; simp only [shift, Nat.add_sub_cancel_left]
    rw [this]; exact ⟨hκ, h, rest⟩
  have few : ∀ κ ∈ kinds, κ.1 ≤ 1 ∧ κ.2.1 ≤ 1 ∧ κ.2.2 ≤ 1 := by decide
  -- the ends are not far
  have fine {e : Point × Point} (he : e ∈ steps B.d r) (h : B.Hits Q e.1 ∨ B.Hits Q e.2) :
      ((to Q e.1).1.natAbs ≤ B.d + B.ρ ∧ (to Q e.1).2.1.natAbs ≤ B.d + B.ρ ∧ (to Q e.1).2.2.natAbs ≤ B.d + B.ρ) ∧ (to Q e.2).1.natAbs ≤ B.d + B.ρ ∧ (to Q e.2).2.1.natAbs ≤ B.d + B.ρ ∧
        (to Q e.2).2.2.natAbs ≤ B.d + B.ρ := by
    obtain ⟨hκ, h₂, here, here', _⟩ := kind he
    have := few _ hκ
    have e₁ : e.2.1 = e.1.1 + (kindOf e).1 := congrArg (·.1) h₂
    have e₂ : e.2.2.1 = e.1.2.1 + (kindOf e).2.1 := congrArg (·.2.1) h₂
    have e₃ : e.2.2.2 = e.1.2.2 + (kindOf e).2.2 := congrArg (·.2.2) h₂
    have div := Nat.div_le_self B.ρ B.W.time
    rcases h with h | h
    · have := offsets_bounds (List.mem_filter.1 (mem_nearby ready hQ here h)).1
      simp only [to] at *; omega
    · have := offsets_bounds (List.mem_filter.1 (mem_nearby ready hQ here' h)).1
      simp only [to] at *; omega
  have ends {e : Point × Point} (he : e ∈ steps B.d r) (h : B.Hits Q e.1 ∨ B.Hits Q e.2) :=
    enc_ends (B := B) (P := P) (Q := Q) (kind he).2.1 (few _ (kind he).1) (fine he h).1.1 (fine he h).1.2.1 (fine he h).1.2.2 one go
  -- the lower end, seen from `Q`
  have low {e : Point × Point} (he : e ∈ steps B.d r) (h : B.Hits Q e.1 ∨ B.Hits Q e.2) : lower (B.code Q e) = B.enc (to Q e.1) := by
    unfold code
    split
    · exact lower_true _ _
    · rw [lower_false, (ends he h).1, Nat.add_sub_cancel]
  have last (e : Point × Point) : (B.code Q e).2.2 = kindOf e := by unfold code; split <;> rfl
  have flag (e : Point × Point) : (B.code Q e).1 = decide (B.Hits Q e.1) := by unfold code; split <;> simp [*]
  have start : (nsum (steps B.d r) fun e => if B.Near Q e ∧ ¬ (old = true ∧ B.Near P e) then B.units e else 0) =
      nsum ((steps B.d r).filter fun e => decide (B.Near Q e ∧ ¬ (old = true ∧ B.Near P e))) B.units := by
    rw [nsum_filter]; exact nsum_congr fun e _ => by simp only [decide_eq_true_eq]
  rw [start, fresh, sideList, nsum_filter (List.map _ _), nsum_map]
  refine nsum_inject (B.code Q) (steps_nodup.filter _) (fun e he e' he' same => ?_) (fun e he => ?_) fun e he => ?_
  · obtain ⟨he, h⟩ := List.mem_filter.1 he
    obtain ⟨he', h'⟩ := List.mem_filter.1 he'
    have h := (of_decide_eq_true h).1.2
    have h' := (of_decide_eq_true h').1.2
    have fine₁ : B.Fine (to Q e.1) := by have := fine he h; unfold Fine; omega
    have fine₂ : B.Fine (to Q e'.1) := by have := fine he' h'; unfold Fine; omega
    have a := enc_inj ready fine₁ fine₂ (by rw [← low he h, ← low he' h', same])
    have b : kindOf e = kindOf e' := by rw [← last, ← last, same]
    have c : e.1 = e'.1 := by
      obtain ⟨⟨a₁, a₂, a₃⟩, _⟩ := e
      obtain ⟨⟨b₁, b₂, b₃⟩, _⟩ := e'
      simp only [to, Prod.mk.injEq] at a ⊢; omega
    exact Prod.ext c (by rw [(kind he).2.1, (kind he').2.1, b, c])
  · obtain ⟨he, h⟩ := List.mem_filter.1 he
    have h := (of_decide_eq_true h).1.2
    obtain ⟨hκ, -, here, here', -⟩ := kind he
    refine List.mem_flatMap.2 ⟨(B.code Q e).2.1, List.mem_map.2 ?_, List.mem_flatMap.2 ⟨kindOf e, hκ, ?_⟩⟩
    · unfold code
      split
      · next h => exact ⟨_, mem_nearby ready hQ here h, rfl⟩
      · next n => exact ⟨_, mem_nearby ready hQ here' (h.resolve_left n), rfl⟩
    · unfold code
      split
      · exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ List.mem_cons_self
  · obtain ⟨he, h⟩ := List.mem_filter.1 he
    obtain ⟨⟨-, h⟩, new⟩ := of_decide_eq_true h
    obtain ⟨hκ, h₂, here, here', below, up⟩ := kind he
    obtain ⟨-, move, across, fine₁, fine₂⟩ := ends he h
    -- the flags
    have old₁ (h : (old && has (B.nearby.map B.enc) (B.enc (to P e.1))) = true) : e.1.1 = 0 := by
      obtain ⟨o, h⟩ := Bool.and_eq_true_iff.1 h
      refine Classical.byContradiction fun pos => new ⟨o, inner o, .inl ⟨⟨by omega, below⟩, has_spec ready fine₁ h⟩⟩
    have e₁ : e.2.1 = e.1.1 + (kindOf e).1 := congrArg (·.1) h₂
    have e₂ : e.2.2.1 = e.1.2.1 + (kindOf e).2.1 := congrArg (·.2.1) h₂
    have old₂ (h : (old && has (B.nearby.map B.enc) (B.enc (to P e.2))) = true) : e.1.1 + (kindOf e).1 = B.d := by
      obtain ⟨o, h⟩ := Bool.and_eq_true_iff.1 h
      refine Classical.byContradiction fun pos => new ⟨o, inner o, .inr ⟨⟨by omega, by unfold Here at here'; omega⟩, has_spec ready fine₂ h⟩⟩
    obtain ⟨x, y⟩ := enc_parts ready fine₁
    have near (h : has (B.nearby.map B.enc) (B.enc (to Q e.1)) = true) : e.1.1 = 0 ∨ B.Hits Q e.1 := by
      by_cases pos : e.1.1 = 0
      · exact .inl pos
      · have := (fine he ‹_›).1
        exact .inr ⟨⟨by omega, below⟩, has_spec ready (by unfold Fine; omega) h⟩
    have two : e.1.1 = 0 → e.1.1 + (kindOf e).1 ≠ B.d := by have := (few _ hκ).1; omega
    have first (h : (B.code Q e).1 = true) : B.Hits Q e.1 := by rw [flag] at h; exact of_decide_eq_true h
    have second (h : (B.code Q e).1 = false) : ¬ B.Hits Q e.1 := by rw [flag] at h; exact of_decide_eq_false h
    unfold Here at here here'
    obtain ⟨s, hs⟩ : ∃ s, s = side (B.nearby.map B.enc) old δ δ' (B.code Q e) := ⟨_, rfl⟩
    have sx : s.x = B.enc (to P e.1) / 1048576 := by rw [hs, side, low he ‹_›, move]
    have sy : s.y = B.enc (to P e.1) / 1024 % 1024 := by rw [hs, side, low he ‹_›, move]
    have sκ : s.κ = kindOf e := by rw [hs, side, last]
    have sf : s.first = (B.code Q e).1 := by rw [hs, side]
    have sn : s.n = has (B.nearby.map B.enc) (B.enc (to Q e.1)) := by rw [hs, side, low he ‹_›]
    have sm : s.m = (old && has (B.nearby.map B.enc) (B.enc (to P e.1))) := by rw [hs, side, low he ‹_›, move]
    have sm' : s.m' = (old && has (B.nearby.map B.enc) (B.enc (to P e.2))) := by rw [hs, side, low he ‹_›, move, last, across]
    rw [← hs]
    rw [← sx] at x
    rw [← sy] at y
    rw [← sm] at old₁
    rw [← sm'] at old₂
    rw [← sf] at first second
    rw [← sn] at near
    have same : B.units e = B.F e.1.1 e.1.2.1 s.κ := by rw [sκ]; rfl
    rw [← sκ] at up e₁ e₂ old₂ two
    have kept : keep s = true := by
      unfold keep
      cases h₁ : s.m with
      | false => rfl
      | true =>
        cases h₂ : s.m' with
        | false => rfl
        | true => exact absurd (old₂ h₂) (two (old₁ h₁))
    simp only [to] at x y
    have top := here'.1
    refine Nat.le_of_eq (same.trans ?_)
    rw [if_pos kept]
    refine (term_eq (A := e.1) (by omega) (by omega) below ⟨here.2.1, here.2.2.1⟩ ⟨by omega, by omega⟩ (by omega) up (fun f => (first f).1.1) (fun f => ?_) old₁ old₂).symm
    have hit := (h.resolve_left (second f)).1
    refine ⟨by omega, fun h => (near (sn ▸ h)).resolve_right (second f)⟩
/-! ## Along a trail -/

variable (B r) in
/-- The units of the edges close to one of the places `Z`, and not to `P`. -/
def after (old : Bool) (P : Point) (Z : List Point) : Nat := nsum (steps B.d r) fun e => if (∃ Y ∈ Z, B.Near Y e) ∧ ¬ (old = true ∧ B.Near P e) then B.units e else 0

theorem after_cons (old : Bool) (P Q : Point) (Z : List Point) :
    B.after r old P (Q :: Z) ≤ B.onto r old P Q + B.after r true Q Z := by
  unfold after onto
  rw [← nsum_add]
  refine nsum_le fun e _ => ?_
  by_cases o : old = true ∧ B.Near P e
  · rw [if_neg fun h => h.2 o]; exact Nat.zero_le _
  by_cases q : B.Near Q e
  · rw [if_pos (⟨q, o⟩ : _ ∧ _)]; split <;> omega
  · by_cases z : ∃ Y ∈ Z, B.Near Y e
    · rw [if_pos (⟨z, fun h => q h.2⟩ : (∃ Y ∈ Z, B.Near Y e) ∧ _)]; split <;> omega
    · rw [if_neg]
      · exact Nat.zero_le _
      · rintro ⟨⟨Y, hY, near⟩, _⟩
        rcases List.mem_cons.1 hY with rfl | hY
        · exact q near
        · exact z ⟨Y, hY, near⟩

theorem after_nil (old : Bool) (P : Point) : B.after r old P [] = 0 := nsum_zero fun e _ => if_neg fun h => by simp at h

/-- A place on the far side is close to nothing. -/
theorem after_far (old : Bool) (P : Point) {Q : Point} (h : Q.1 = B.d) : B.after r old P [Q] = 0 := nsum_zero fun e _ => if_neg fun h' => by
  obtain ⟨⟨Y, hY, near⟩, _⟩ := h'
  rw [List.mem_singleton.1 hY] at near
  exact absurd near.1.2 (by omega)

theorem column_true {l u : Nat} (h : l ≤ 2 * u) (h' : 2 * u ≤ l + B.d) : B.column l u = true := by
  unfold column; rw [Nat.ble_eq_true_of_le h, Nat.ble_eq_true_of_le h']; rfl

/-- **A step up.** -/
theorem ups_le (ready : B.Ready) {old : Bool} {P Q : Point} (he : (P, Q) ∈ steps B.d r) (up : Q.1 = P.1 + 1) (lt : Q.1 < B.d) (inner : old = true → 1 ≤ P.1) {g : Nat → Nat} {Z : List Point}
    (rest : B.after r true Q Z ≤ g Q.2.1) :
    B.after r old P (Q :: Z) ≤ B.ups (B.sideList old 1048576 0) (B.sideList old 1048577 0) (B.sideList old 1049600 0) (B.sideList old 1049601 0) g P.1 P.2.1 := by
  refine Nat.le_trans (after_cons old P Q Z) ?_
  obtain ⟨κ, hκ, h, here, here', -⟩ := (mem_steps ready.1).1 he
  simp only at h here here'
  have hQ : Inner B.d r Q := ⟨here', by omega, lt⟩
  have inner' (h : old = true) : 1 ≤ P.1 ∧ P.1 < B.d := ⟨inner h, by omega⟩
  have col : B.column (P.1 + 1) Q.2.1 = true := by unfold Here at here'; exact column_true (by omega) (by omega)
  unfold ups
  simp only [larger_eq, force_eq, Nat.add_eq]
  have one : κ.1 = 1 := by have := congrArg (·.1) h; simp only [shift] at this; omega
  simp only [kinds, List.mem_cons, List.not_mem_nil, or_false] at hκ
  rcases hκ with rfl | rfl | rfl | rfl | rfl | rfl <;> first | (exact absurd one (by decide)) | skip
  · have f := fresh_le (r := r) ready (old := old) (P := P) (δ := 1048576) (δ' := 0) hQ inner' (by simp only [h, to, shift]; omega) (by simp only [h, to, shift]; omega)
    have e : Q.2.1 = P.2.1 := by rw [h]; rfl
    rw [e] at col rest
    rw [col, cond_true]
    omega
  · have f := fresh_le (r := r) ready (old := old) (P := P) (δ := 1049601) (δ' := 0) hQ inner' (by simp only [h, to, shift]; omega) (by simp only [h, to, shift]; omega)
    have e : Q.2.1 = P.2.1 + 1 := by rw [h]; rfl
    rw [e] at col rest
    rw [col, cond_true]
    omega
  · have f := fresh_le (r := r) ready (old := old) (P := P) (δ := 1049600) (δ' := 0) hQ inner' (by simp only [h, to, shift]; omega) (by simp only [h, to, shift]; omega)
    have e : Q.2.1 = P.2.1 + 1 := by rw [h]; rfl
    rw [e] at col rest
    rw [col, cond_true]
    omega
  · have f := fresh_le (r := r) ready (old := old) (P := P) (δ := 1048577) (δ' := 0) hQ inner' (by simp only [h, to, shift]; omega) (by simp only [h, to, shift]; omega)
    have e : Q.2.1 = P.2.1 := by rw [h]; rfl
    rw [e] at col rest
    rw [col, cond_true]
    omega

/-- **An additional step.** -/
theorem turns_le (ready : B.Ready) {P Q : Point} (beside : Beside B.d r P Q) (same : Q.1 = P.1) (pos : 1 ≤ P.1) (lt : P.1 < B.d) {g : Nat → Nat} {Z : List Point}
    (rest : B.after r true Q Z ≤ g Q.2.1) : B.after r true P (Q :: Z) ≤ B.turns B.lists g P.1 P.2.1 := by
  refine Nat.le_trans (after_cons true P Q Z) ?_
  have here : Here B.d r P ∧ Here B.d r Q := beside.elim (fun h => by obtain ⟨_, _, _, a, b, _⟩ := (mem_steps ready.1).1 h; exact ⟨a, b⟩)
    fun h => by obtain ⟨_, _, _, a, b, _⟩ := (mem_steps ready.1).1 h; exact ⟨b, a⟩
  have hQ : Inner B.d r Q := ⟨here.2, by omega, by omega⟩
  have inner (_ : true = true) : 1 ≤ P.1 ∧ P.1 < B.d := ⟨pos, lt⟩
  have col : B.column P.1 Q.2.1 = true := by have := here.2; unfold Here at this; exact column_true (by omega) (by omega)
  unfold turns
  simp only [larger_eq, Nat.add_eq, lists]
  have go {P Q : Point} (h : (P, Q) ∈ steps B.d r) (same : Q.1 = P.1) : Q = (P.1, P.2.1, P.2.2 + 1) ∨ Q = (P.1, P.2.1 + 1, P.2.2) := by
    obtain ⟨κ, hκ, h, _⟩ := (mem_steps ready.1).1 h
    simp only at h
    have one : κ.1 = 0 := by have := congrArg (·.1) h; simp only [shift] at this; omega
    simp only [kinds, List.mem_cons, List.not_mem_nil, or_false] at hκ
    rcases hκ with rfl | rfl | rfl | rfl | rfl | rfl <;> first | (exact absurd one (by decide)) | skip
    · exact .inl h
    · exact .inr h
  rcases beside with h | h
  · rcases go h same with h | h
    · have f := fresh_le (r := r) ready (old := true) (P := P) (δ := 1) (δ' := 0) hQ inner (by simp only [h, to]; omega) (by simp only [h, to]; omega)
      have e : Q.2.1 = P.2.1 := by rw [h]
      rw [e] at rest
      omega
    · have f := fresh_le (r := r) ready (old := true) (P := P) (δ := 1024) (δ' := 0) hQ inner (by simp only [h, to]; omega) (by simp only [h, to]; omega)
      have e : Q.2.1 = P.2.1 + 1 := by rw [h]
      rw [e] at rest col
      rw [col, cond_true]
      omega
  · rcases go h same.symm with h | h
    · have f := fresh_le (r := r) ready (old := true) (P := P) (δ := 0) (δ' := 1) hQ inner (by simp only [h, to]; omega) (by simp only [h, to]; omega)
      have e : Q.2.1 = P.2.1 := by rw [h]
      rw [e] at rest
      omega
    · have f := fresh_le (r := r) ready (old := true) (P := P) (δ := 0) (δ' := 1024) hQ inner (by simp only [h, to]; omega) (by simp only [h, to]; omega)
      have e : P.2.1 = Q.2.1 + 1 := by rw [h]
      have e' : Q.2.1 = P.2.1 - 1 := by omega
      rw [e'] at rest col
      rw [col, Nat.ble_eq_true_of_le (show 1 ≤ P.2.1 by omega), Bool.and_self, cond_true]
      omega
/-! ## The whole trail -/

/-- The places of a trail after its first one. -/
def path (S : List Leg) : List Point := S.flatMap fun s => [s.1, s.2.1]

theorem path_cons (s : Leg) (S : List Leg) : path (s :: S) = s.1 :: s.2.1 :: path S := rfl

/-- A place that comes twice. -/
theorem after_same (P : Point) (Z : List Point) (_ : 1 ≤ P.1 ∧ P.1 < B.d) : B.after r true P (P :: Z) ≤ B.after r true P Z := by
  unfold after
  refine nsum_le fun e _ => ?_
  split
  · next h =>
    obtain ⟨⟨Y, hY, near⟩, no⟩ := h
    exact Nat.le_of_eq (if_pos ⟨⟨Y, (List.mem_cons.1 hY).resolve_left (by rintro rfl; exact no ⟨rfl, near⟩), near⟩, no⟩).symm
  · exact Nat.zero_le _

/-- The first step up of a trail, and then the rest. -/
theorem step_le (ready : B.Ready) {P Q : Point} {S : List Leg} {X : List Hop} (he : (P, Q) ∈ steps B.d r) (up : Q.1 = P.1 + 1) (pos : 1 ≤ P.1) {k : Nat} (hk : P.1 + k + 1 = B.d) {g : Nat → Nat}
    (t : Trail B.d r Q.1 Q S X) (rest : 1 ≤ k → B.after r true Q (path S) ≤ g Q.2.1) :
    B.after r true P (Q :: path S) ≤ if k = 0 then 0 else B.ups B.lists.up B.lists.up₁ B.lists.up₂ B.lists.up₃ g P.1 P.2.1 := by
  split
  · have : S = [] := by have := t.length; exact List.length_eq_zero_iff.1 (by omega)
    subst this
    rw [show path [] = [] from rfl, after_far _ _ (by omega)]; exact Nat.le_refl _
  · exact ups_le ready he up (by omega) (fun _ => pos) (rest (by omega))

theorem plain_le (ready : B.Ready) {l : Nat} {P : Point} {S : List Leg} {X : List Hop} (t : Trail B.d r l P S X) (none : X = []) :
    ∀ k, 1 ≤ l → l + k + 1 = B.d → B.after r true P (path S) ≤ B.plain B.lists k l P.2.1 := by
  induction t with
  | stop h => intro k _ h'; omega
  | @up l P Q b S X he low high t ih =>
    intro k pos hk
    subst low
    rw [path_cons]
    refine Nat.le_trans (after_same P _ (by omega)) ?_
    have := step_le ready he high pos hk (g := B.plain B.lists (k - 1) (P.1 + 1)) (high ▸ t) fun hk' => ih none (k - 1) (by omega) (by omega)
    cases k with
    | zero => exact this
    | succ k => exact this
  | turn => cases none

theorem bent_ge (k l u : Nat) : B.plain B.lists k l u ≤ B.bent B.lists k l u := by
  have (k : Nat) : B.plain B.lists k l u ≤ B.turns B.lists (B.plain B.lists k l) l u := by
    unfold turns; simp only [larger_eq, Nat.add_eq]; omega
  cases k with
  | zero => exact this 0
  | succ k => exact Nat.le_trans (this (k + 1)) (by unfold bent; rw [larger_eq]; exact Nat.le_max_right _ _)

theorem bent_le (ready : B.Ready) {l : Nat} {P : Point} {S : List Leg} {X : List Hop} (t : Trail B.d r l P S X) :
    ∀ k, X.length ≤ 1 → 1 ≤ l → l + k + 1 = B.d → B.after r true P (path S) ≤ B.bent B.lists k l P.2.1 := by
  induction t with
  | stop h => intro k _ _ h'; omega
  | @up l P Q b S X he low high t ih =>
    intro k few pos hk
    cases X with
    | nil => exact Nat.le_trans (plain_le ready (.up he low high t) rfl k pos hk) (bent_ge _ _ _)
    | cons x X =>
      subst low
      rw [path_cons]
      refine Nat.le_trans (after_same P _ (by omega)) ?_
      have := step_le ready he high pos hk (g := B.bent B.lists (k - 1) (P.1 + 1)) (high ▸ t) fun hk' => ih (k - 1) few (by omega) (by omega)
      cases k with
      | zero => exact Nat.le_trans this (Nat.zero_le _)
      | succ k => exact Nat.le_trans this (by unfold bent; rw [larger_eq]; exact Nat.le_max_left _ _)
  | @turn l P R Q b S X _ low beside same he high t =>
    intro k few pos hk
    obtain rfl : X = [] := List.length_eq_zero_iff.1 (by simpa using few)
    subst low
    have p := plain_le (B := B) ready (l := P.1) (.up (b := b) he same high t) rfl k pos hk
    rw [path_cons] at p ⊢
    have q : B.after r true R (Q :: path S) ≤ B.plain B.lists k P.1 R.2.1 := by
      have := step_le (k := k) ready he (by omega) (by omega) (by omega) (g := B.plain B.lists (k - 1) (P.1 + 1)) ((show Q.1 = P.1 + 1 from high) ▸ t) fun hk' => plain_le ready t rfl (k - 1) (by omega) (by omega)
      rw [same] at this
      cases k with
      | zero => exact this
      | succ k => exact this
    have := turns_le ready beside same pos (by omega) q
    cases k with
    | zero => exact this
    | succ k => exact Nat.le_trans this (by unfold bent; rw [larger_eq]; exact Nat.le_max_right _ _)

theorem le_largest {l : List Nat} {a : Nat} (h : a ∈ l) : a ≤ largest l := by
  induction l with
  | nil => cases h
  | cons b l ih =>
    show a ≤ larger b (largest l)
    rw [larger_eq]
    rcases List.mem_cons.1 h with rfl | h
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih h) (Nat.le_max_right _ _)

/-- **All edges close to a trail from side to side** have at most `most` units. -/
theorem trail_le (ready : B.Ready) {P : Point} {S : List Leg} {X : List Hop} (t : Trail B.d r 0 P S X) (few : X.length ≤ 1) : B.after r false P (path S) ≤ B.most := by
  have odd := ready.1
  have hd := ready.2.1
  cases t with
  | stop h => omega
  | turn pos => omega
  | @up _ _ Q b S _ he low high t =>
    have here : Here B.d r P := by obtain ⟨_, _, _, h, _⟩ := (mem_steps odd).1 he; exact h
    have first : B.after r false P (P :: Q :: path S) ≤ B.after r false P (Q :: path S) := by
      unfold after
      refine nsum_le fun e _ => ?_
      split
      · next h =>
        obtain ⟨⟨Y, hY, near⟩, no⟩ := h
        exact Nat.le_of_eq (if_pos ⟨⟨Y, (List.mem_cons.1 hY).resolve_left (by rintro rfl; exact absurd near.1.1 (by omega)), near⟩, no⟩).symm
      · exact Nat.zero_le _
    rw [path_cons]
    refine Nat.le_trans first (Nat.le_trans (ups_le ready he (by omega) (by omega) (by simp) (g := B.bent B.lists (B.d - 2) 1) (bent_le ready t _ few (by omega) (by omega))) ?_)
    refine le_largest (List.mem_map.2 ⟨P.2.1, ?_, ?_⟩)
    · unfold Here at here; exact List.mem_range'_1.2 (by omega)
    · rw [low]; rfl
/-! ## The program -/

theorem mem_cols (odd : B.d % 2 = 1) {l u : Nat} : B.column l u = true ↔ u ∈ cols B.d l := by
  unfold column cols
  rw [Bool.and_eq_true, Nat.ble_eq, Nat.ble_eq, List.mem_range'_1]; omega

theorem look_cols (odd : B.d % 2 = 1) (l : Nat) (f : Nat → Nat) {u : Nat} (h : B.column l u = true) : look l ((cols B.d l).map f) u = f u :=
  (⟨B.W, B.d, 0, fun _ _ _ => 0, 0, 1, 0⟩ : Bill).look_map l f u ((mem_cols odd).1 h)

theorem ups_congr {E E₁ E₂ E₃ : List Side} {g g' : Nat → Nat} {l : Nat} (h : ∀ u, B.column (l + 1) u = true → g u = g' u) (u : Nat) : B.ups E E₁ E₂ E₃ g l u = B.ups E E₁ E₂ E₃ g' l u := by
  have one (v : Nat) (E E' : List Side) : (bif B.column (l + 1) v then force (g v) fun G => Nat.add (larger (B.fresh E l u) (B.fresh E' l u)) G else 0) =
      bif B.column (l + 1) v then force (g' v) fun G => Nat.add (larger (B.fresh E l u) (B.fresh E' l u)) G else 0 := by
    cases c : B.column (l + 1) v with
    | true => rw [h v c]
    | false => rfl
  unfold ups
  rw [one, one]

theorem turns_congr {T : Lists} {g g' : Nat → Nat} {l : Nat} (h : ∀ u, B.column l u = true → g u = g' u) {u : Nat} (hu : B.column l u = true) : B.turns T g l u = B.turns T g' l u := by
  have one (b : Bool) (v : Nat) (E : List Side) (hb : b = true → B.column l v = true) : (bif b then Nat.add (B.fresh E l u) (g v) else 0) = bif b then Nat.add (B.fresh E l u) (g' v) else 0 := by
    cases b with
    | true => rw [h v (hb rfl)]
    | false => rfl
  unfold turns
  rw [h u hu, one _ (u + 1) _ id, one _ (u - 1) _ fun h => (Bool.and_eq_true_iff.1 h).2]

theorem row_eq {γ : Type} (g : Nat → Nat → Nat) (l : Nat) (k : List Nat → γ) : B.row g l k = k ((cols B.d l).map (g l)) := each_eq (fun _ _ => force_eq _ _) _ _

/-- **The program goes through the levels from above.** -/
theorem tables_eq {γ : Type} (odd : B.d % 2 = 1) (T : Lists) (n : Nat) (hn : n < B.d) : ∀ k : List Nat → List Nat → γ,
    B.tables T n k = k ((cols B.d (B.d - 1 - n)).map (B.plain T n (B.d - 1 - n))) ((cols B.d (B.d - 1 - n)).map (B.bent T n (B.d - 1 - n))) := by
  induction n with
  | zero =>
    intro k
    show force (B.d - 1) (fun l => B.row (fun _ _ => 0) l fun A => B.row (fun l u => B.turns T (look l A) l u) l fun A' => k A A') = _
    rw [force_eq, row_eq, row_eq]
    refine congrArg _ (List.map_congr_left fun u hu => ?_)
    exact turns_congr (fun v hv => look_cols odd _ _ hv) ((mem_cols odd).2 hu)
  | succ n ih =>
    intro k
    show B.tables T n (fun A A' => force (B.d - 1 - n) fun l' => force (l' - 1) fun l => B.row (fun l u => B.ups T.up T.up₁ T.up₂ T.up₃ (look l' A) l u) l fun C =>
      B.row (fun l u => larger (B.ups T.up T.up₁ T.up₂ T.up₃ (look l' A') l u) (B.turns T (look l C) l u)) l fun C' => k C C') = _
    rw [ih (by omega), force_eq, force_eq, row_eq, row_eq, show B.d - 1 - n - 1 = B.d - 1 - (n + 1) by omega]
    have next : B.d - 1 - n = B.d - 1 - (n + 1) + 1 := by omega
    generalize B.d - 1 - (n + 1) = l at *
    rw [next]
    have one : (cols B.d l).map (fun u => B.ups T.up T.up₁ T.up₂ T.up₃ (look (l + 1) ((cols B.d (l + 1)).map (B.plain T n (l + 1)))) l u) = (cols B.d l).map (B.plain T (n + 1) l) :=
      List.map_congr_left fun u _ => ups_congr (fun v hv => look_cols odd _ _ hv) u
    rw [one]
    refine congrArg _ (List.map_congr_left fun u hu => ?_)
    rw [ups_congr (fun v hv => look_cols odd _ _ hv) u, turns_congr (fun v hv => look_cols odd _ _ hv) ((mem_cols odd).2 hu)]
    rfl

theorem listsIn_eq {γ : Type} (k : Lists → γ) : B.listsIn k = k B.lists := by
  unfold listsIn
  rw [each_eq (g := B.enc) (fun _ _ => force_eq _ _), each_eq (g := fun v => v) (fun _ _ => rfl), List.map_id']
  have get {γ : Type} (old : Bool) (δ δ' : Nat) (k : List Side → γ) : sift (sideIn (B.nearby.map B.enc) old δ δ') keep (codes (B.nearby.map B.enc)) k = k (B.sideList old δ δ') := by
    rw [sift_eq (g := side (B.nearby.map B.enc) old δ δ') (fun c k => sideIn_eq _ old δ δ' c k), sideList]
  simp only [get]
  rfl

theorem run_eq {γ : Type} (ready : B.Ready) (k : Nat → γ) : B.run k = k B.most := by
  obtain ⟨odd, hd, -, -⟩ := ready
  unfold run
  rw [listsIn_eq, tables_eq odd _ _ (by omega), row_eq, force_eq, show B.d - 1 - (B.d - 2) = 1 by omega]
  unfold most
  refine congrArg k (congrArg largest (List.map_congr_left fun u _ => ?_))
  exact ups_congr (fun v hv => look_cols odd _ _ hv) u
end Tube

/-! ## The edges close to a curve -/

variable {W : Weights} {d r : Nat} {P : Point} {S : List Leg} {X : List Hop}

theorem stands_path {l : Nat} {Q : Point} (t : Trail d r 0 P S X) (pos : 1 ≤ l) (lt : l < d) (h : Stands S l Q) : Q ∈ Tube.path S := by
  have len := t.length
  have mem (k : Nat) (hk : k < d) : S.getD k default ∈ S := by rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega)]; exact List.getElem_mem _
  rcases h with rfl | rfl
  · exact List.mem_flatMap.2 ⟨_, mem l lt, List.mem_cons_self⟩
  · exact List.mem_flatMap.2 ⟨_, mem (l - 1) (by omega), List.mem_cons_of_mem _ List.mem_cons_self⟩

/-- **The edges close to a curve have at most `N` units**, if the program says so. -/
theorem tube_le {B : Tube} (ready : B.Ready) (hd' : B.d = d) (hW : B.W = W) {good : W.Good} {odd : d % 2 = 1} {hd : 3 ≤ d} {few : X.length ≤ 1} (t : Trail d r 0 P S X) {n : Nat → Nat}
    (units : ∀ e ∈ steps d r, n (index d r e) = B.units e) {N : Nat} (h : B.run (fun M => Nat.ble M N) = true) :
    (((t.curve W few odd hd).around (sides W d r good odd hd) B.ρ).map n).sum ≤ N := by
  subst hd' hW
  rw [Tube.run_eq ready] at h
  refine Nat.le_trans ?_ (Nat.le_trans (Tube.trail_le ready t few) (Nat.le_of_ble_eq_true h))
  show nsum _ n ≤ _
  unfold Tube.after
  refine nsum_inject (fun i => (steps B.d r).getD i default) (List.nodup_range.filter _) (fun i hi i' hi' same => ?_) (fun i hi => ?_) fun i hi => ?_
  · obtain ⟨e, he, rfl⟩ := edge_step (List.mem_range.1 (List.mem_filter.1 hi).1)
    obtain ⟨e', he', rfl⟩ := edge_step (List.mem_range.1 (List.mem_filter.1 hi').1)
    simp only [steps_index he, steps_index he'] at same
    rw [same]
  · obtain ⟨e, he, rfl⟩ := edge_step (List.mem_range.1 (List.mem_filter.1 hi).1)
    simp only [steps_index he]; exact he
  · obtain ⟨⟨a, ha, a₁, b, c, joins, b₁, near⟩, -⟩ := @of_decide_eq_true _ (_) (List.mem_filter.1 hi).2
    obtain ⟨e, he, rfl, ends⟩ := joins_step (show (net B.d r).joins i b c = true from joins)
    simp only [steps_index he]
    obtain ⟨l, l₁, l₂, stand, level, -⟩ := t.stands ha a₁
    obtain ⟨h₁, -, -, h₄, h₅, -, -, h₈⟩ := ends_cases (r := r) odd (by omega) he
    obtain ⟨κ, -, h₂, here, here', low, up⟩ := (mem_steps odd).1 he
    have e₁ : e.2.1 = e.1.1 + κ.1 := congrArg (·.1) h₂
    have hit : B.Near (place B.d r a) e := by
      refine ⟨by omega, ?_⟩
      rcases ends with ⟨rfl, -⟩ | ⟨rfl, -⟩
      · refine .inl ⟨⟨h₁.1 b₁, low⟩, ?_⟩
        have near : B.W.gapOf (Tube.to (place B.d r a) (place B.d r (Memory.number B.d r e.1))) < B.ρ := near
        rwa [h₄ b₁] at near
      · refine .inr ⟨⟨by omega, h₅.1 b₁⟩, ?_⟩
        have near : B.W.gapOf (Tube.to (place B.d r a) (place B.d r (Memory.number B.d r e.2))) < B.ρ := near
        rwa [h₈ b₁] at near
    rw [units e he, if_pos ⟨⟨_, stands_path t l₁ l₂ stand, hit⟩, by simp⟩]
    exact Nat.le_refl _
end LerProof.Memory.Ways
