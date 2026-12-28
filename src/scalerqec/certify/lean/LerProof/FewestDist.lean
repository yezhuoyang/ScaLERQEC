import LerProof.FewestCheck
import LerProof.LocalFit
/-!
# Soundness of the tables of the search for the fewest faults: sets of nodes, links and distances
-/
namespace LerProof.FewestTables
open DecoderProof
open Net (edges)
open Tables (cut fits)
variable {C : FewestTables} {near far : C.Ref}

/-! ## Recursors -/

theorem and_rec (a b : Bool) : @Bool.rec (fun _ => Bool) false b a = (a && b) := by cases a <;> rfl
theorem or_rec (a b : Bool) : @Bool.rec (fun _ => Bool) b true a = (a || b) := by cases a <;> rfl
theorem sel_rec {α : Type} (c : Bool) (a b : α) : @Bool.rec (fun _ => α) b a c = if c = true then a else b := by
  cases c <;> rfl

theorem list_rec {α : Type} {β : Type} (z : β) (p : α → β → β) (l : List α) :
    @List.rec α (fun _ => β) z (fun a _ ih => p a ih) l = l.foldr p z := by
  induction l with
  | nil => rfl
  | cons a l ih => exact congrArg (p a) ih

/-! ## Lanes -/

/-- What `sizesOk` says. -/
structure Sizes (C : FewestTables) : Prop where
  spots : C.spots.fills 0 (C.n + 2) = true
  W_lt : C.W < C.ρ
  K_ge : 2 ≤ C.K
  kd_ge : 16 ≤ C.kd
  room : 2 * (C.ρ + C.M) + (C.W + 1) < 2 ^ (C.kd - 1)
  kr_ge : C.t + 3 ≤ C.kr
  s_le : C.s ≤ C.cap
  wide : C.cap + C.t < C.k - 1
  many : C.K * 2 ^ (C.t + 1) < 2 ^ (C.kr - 1)
  Hd : C.Hd = fill C.kd (2 ^ (C.kd - 1)) (C.n + 2)
  ones : C.ones = fill C.kd 1 (C.n + 2)
  Hr : C.Hr = fill C.kr (2 ^ (C.kr - 1)) (C.n + 2)
  H : C.H = fill C.k (2 ^ (C.k - 1)) C.L
  unit : C.unit = fill C.k 1 C.L

theorem sizes_sound (h : C.sizesOk = true) : C.Sizes := by
  simp only [sizesOk, and_rec, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at h
  obtain ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇, h₈, h₉, h₁₀, h₁₁, h₁₂, h₁₃, h₁₄⟩ := h
  have h₆ : C.t + 3 ≤ C.kr := h₆
  have h₈ : C.cap + C.t < C.k - 1 := h₈
  exact ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇, h₈, h₉, Tables.isFill_sound (by omega) h₁₀, Tables.isFill_sound (by omega) h₁₁,
    Tables.isFill_sound (by omega) h₁₂, Tables.isFill_sound (by omega) h₁₃, Tables.isFill_sound (by omega) h₁₄⟩

/-- A lane for distances has room for all sums that occur. -/
theorem Sizes.width (h : C.Sizes) : 2 ^ C.kd = 2 * 2 ^ (C.kd - 1) := by
  have := h.kd_ge; rw [← Nat.pow_succ']; congr 1; omega

/-- A number whose lanes are distances. -/
def Col (C : FewestTables) (x : Nat) : Prop := ∀ j, lane C.kd x j ≤ C.ρ ∧ (C.n + 2 ≤ j → lane C.kd x j = 0)

/-- Node `j` belongs to the set `x`. -/
def Has (C : FewestTables) (x j : Nat) : Prop := x.testBit (C.kd * j) = true

theorem at_eq (x : Nat) (r : C.Ref) : at' C x r = lane C.kd x r.a := by rw [at', ← r.bit_eq]; rfl

theorem has_lor {x y j : Nat} : C.Has (Nat.lor x y) j ↔ C.Has x j ∨ C.Has y j := by
  have := Nat.testBit_or x y (C.kd * j)
  change (x ||| y).testBit _ = true ↔ _
  rw [this, Bool.or_eq_true]; exact Iff.rfl

theorem has_land {x y j : Nat} : C.Has (Nat.land x y) j ↔ C.Has x j ∧ C.Has y j := by
  have := Nat.testBit_and x y (C.kd * j)
  change (x &&& y).testBit _ = true ↔ _
  rw [this, Bool.and_eq_true]; exact Iff.rfl

theorem not_has_zero {j : Nat} : ¬C.Has 0 j := by simp [Has]

theorem within_sound {x y : Nat} (h : within x y = true) {j : Nat} (hj : C.Has x j) : C.Has y j := by
  have e : Nat.land x y = x := Nat.eq_of_beq_eq_true h
  exact (has_land.1 (e.symm ▸ hj)).2

namespace Sizes
variable (h : C.Sizes)
include h

theorem has_lane {x j : Nat} : C.Has x j ↔ lane C.kd x j % 2 = 1 := by
  have bit := testBit_lane C.kd x j 0
  have := h.kd_ge
  rw [Nat.testBit_zero, Nat.add_zero, decide_eq_true (by omega : 0 < C.kd), Bool.true_and] at bit
  rw [Has, ← bit, decide_eq_true_eq]

theorem lane_scale {c : Nat} (hc : c < 2 ^ C.kd) (j : Nat) :
    lane C.kd (c * C.ones) j = if j < C.n + 2 then c else 0 := by
  have := h.kd_ge
  have one : ∀ j, lane C.kd C.ones j = if j < C.n + 2 then 1 else 0 := fun j => by
    rw [h.ones, lane_fill (Nat.one_lt_two_pow (by omega))]
  rw [lane_mul fun j => by rw [one]; split <;> omega, one]
  split <;> simp

theorem lane_ones (j : Nat) : lane C.kd C.ones j = if j < C.n + 2 then 1 else 0 := by
  have := h.lane_scale (c := 1) (Nat.one_lt_two_pow (by have := h.kd_ge; omega)) j
  rwa [Nat.one_mul] at this

theorem has_ones {j : Nat} : C.Has C.ones j ↔ j < C.n + 2 := by
  rw [h.has_lane, h.lane_ones]; split <;> simp_all

theorem has_one {r : C.Ref} {j : Nat} : C.Has (one C r) j ↔ j = r.a := by
  have := h.kd_ge
  have e : lane C.kd (one C r) j = if j = r.a then 1 else 0 := by
    rw [one, ← r.bit_eq]; exact lane_single (Nat.one_lt_two_pow (by omega)) r.a j
  rw [h.has_lane, e]; split <;> simp_all

omit h in
theorem col_zero : C.Col 0 := fun j => by simp [lane]

theorem lane_lift {x c : Nat} (hx : C.Col x) (hc : c ≤ C.ρ + 2 * C.M + (C.W + 1)) (j : Nat) :
    lane C.kd (lift C x c) j = lane C.kd x j + if j < C.n + 2 then c else 0 := by
  have := h.width; have := h.room
  have scale := h.lane_scale (c := c) (by omega)
  have := lane_add (k := C.kd) (x := x) (y := c * C.ones)
    (fun j => by rw [scale]; have := (hx j).1; split <;> omega) j
  rw [scale] at this; exact this

/-- Two distances with something added to each. -/
theorem has_above {x y c c' : Nat} (hx : C.Col x) (hy : C.Col y) (hc : c ≤ C.ρ + 2 * C.M + (C.W + 1))
    (hc' : c' ≤ C.ρ + 2 * C.M + (C.W + 1)) {j : Nat} :
    C.Has (above C x c y c') j ↔ j < C.n + 2 ∧ lane C.kd x j + c ≤ lane C.kd y j + c' := by
  have := h.width; have := h.room; have := h.kd_ge
  have lx := h.lane_lift hx hc; have ly := h.lane_lift hy hc'
  have e : lane C.kd (above C x c y c') j =
      if j < C.n + 2 ∧ lane C.kd (lift C x c) j ≤ lane C.kd (lift C y c') j then 1 else 0 := by
    change lane C.kd (lanesCmp C.kd (C.n + 2) C.Hd _ _) j = _
    rw [h.Hd]
    refine lanesCmp_sound (by omega) (fun j => ?_) (fun j hj => ?_) (fun j => ?_) j
    · rw [lx]; have := (hx j).1; split <;> omega
    · rw [lx, (hx j).2 hj, if_neg (by omega)]
    · rw [ly]; have := (hy j).1; split <;> omega
  rw [h.has_lane, e, lx, ly]
  by_cases hj : j < C.n + 2
  · simp only [hj, if_true, true_and]; split <;> simp_all
  · simp [hj]

theorem le_sound {x y : Nat} (hl : le C x y = true) : ∀ j < C.n + 2, lane C.kd x j ≤ lane C.kd y j := by
  rw [le, lanesOk_eq, h.Hd] at hl
  exact lanesLe_sound (by have := h.kd_ge; omega) hl

theorem col_of_fits {x : Nat} (hf : fitsOk C.kd (Nat.add C.n 2) C.Hd x (Nat.mul C.ρ C.ones) = true) : C.Col x := by
  have := h.width; have := h.room; have := h.kd_ge
  rw [fitsOk_eq, h.Hd] at hf
  obtain ⟨lt, le⟩ := Tables.fits_sound (by omega) (Nat.le_refl _) hf
  intro j
  have high : C.n + 2 ≤ j → lane C.kd x j = 0 := fun hj => lane_eq_zero lt hj
  refine ⟨?_, high⟩
  rcases Nat.lt_or_ge j (C.n + 2) with hj | hj
  · have := le j hj
    change _ ≤ lane C.kd (C.ρ * C.ones) j at this
    rwa [h.lane_scale (by omega), if_pos hj] at this
  · rw [high hj]; exact Nat.zero_le _

theorem has_level {x i j : Nat} : C.Has (level' C x i) j ↔ x.testBit (C.kd * j + i) = true ∧ j < C.n + 2 := by
  rw [level', has_land, h.has_ones]
  refine and_congr_left' ?_
  change (x >>> i).testBit _ = true ↔ _
  rw [Nat.testBit_shiftRight, Nat.add_comm]

end Sizes

/-! ## What the tables describe -/

/-- `ρ` minus the distance from `h` to `b`, or zero. -/
noncomputable def E (C : FewestTables) (h b : Nat) : Nat := lane C.kd (C.spot b).col h

/-- Everything that the checks of a node look at. -/
structure Data (C : FewestTables) where
  r : C.Ref
  arms : List C.Arm
  inner : Pack C.Gap
  cuts : Pack C.Gap
  longs : Pack C.Ref
  choices : Shelf Choices

/-- What `spotOk` says about a node, in parts. -/
structure Parts (C : FewestTables) (near far : C.Ref) (D : C.Data) : Prop where
  arms : armsOk C near far D.r D.arms = true
  col : colOk C near far D.r = true
  room : roomOk C D.r D.arms D.inner D.cuts D.longs = true
  leave : ∀ j : Slot, j.num < D.r.s.J → leaveOk C near far D.r D.inner D.cuts j = true
  groups : D.r.a ≠ far.a → groupsOk C near far D.r D.arms D.inner D.cuts D.longs D.choices = true
  far_y : D.r.a = far.a → D.r.s.y.a0 = 0 ∧ D.r.s.walk = []

theorem num_lt (s : Slot) : s.num < 16 := by cases s <;> decide

theorem below_sound {p : Slot → Bool} {J : Nat} (h : Slot.below p J = true) (s : Slot) (hs : s.num < J) : p s = true := by
  simp only [Slot.below, and_rec, or_rec, Bool.and_eq_true, Bool.or_eq_true, Nat.ble_eq] at h
  obtain ⟨h₀, h₁, h₂, h₃, h₄, h₅, h₆, h₇, h₈, h₉, h₁₀, h₁₁, h₁₂, h₁₃, h₁₄, h₁₅⟩ := h
  cases s
  · exact h₀.resolve_left (Nat.not_le.2 hs)
  · exact h₁.resolve_left (Nat.not_le.2 hs)
  · exact h₂.resolve_left (Nat.not_le.2 hs)
  · exact h₃.resolve_left (Nat.not_le.2 hs)
  · exact h₄.resolve_left (Nat.not_le.2 hs)
  · exact h₅.resolve_left (Nat.not_le.2 hs)
  · exact h₆.resolve_left (Nat.not_le.2 hs)
  · exact h₇.resolve_left (Nat.not_le.2 hs)
  · exact h₈.resolve_left (Nat.not_le.2 hs)
  · exact h₉.resolve_left (Nat.not_le.2 hs)
  · exact h₁₀.resolve_left (Nat.not_le.2 hs)
  · exact h₁₁.resolve_left (Nat.not_le.2 hs)
  · exact h₁₂.resolve_left (Nat.not_le.2 hs)
  · exact h₁₃.resolve_left (Nat.not_le.2 hs)
  · exact h₁₄.resolve_left (Nat.not_le.2 hs)
  · exact h₁₅.resolve_left (Nat.not_le.2 hs)

theorem Sites.exists_data (h : C.Sites near far) (b : Nat) :
    ∃ D : C.Data, b ≤ C.n + 1 → D.r.a = b ∧ C.Parts near far D := by
  by_cases hb : b ≤ C.n + 1
  · obtain ⟨r, arms, inner, cuts, longs, choices, ok⟩ := h.site b hb
    refine ⟨⟨r, arms, inner, cuts, longs, choices⟩, fun _ => ⟨rfl, ?_⟩⟩
    simp only [spotOk, and_rec] at ok
    simp only [sel_rec, Bool.and_eq_true, Nat.beq_eq] at ok
    obtain ⟨h₁, h₂, h₃, h₄, h₅⟩ := ok
    refine ⟨h₁, h₂, h₃, below_sound h₄, fun e => by rwa [if_neg e] at h₅, fun e => ?_⟩
    rw [if_pos e, Bool.and_eq_true, Nat.beq_eq] at h₅
    refine ⟨h₅.1, ?_⟩
    change r.s.walk = []
    generalize r.s.walk = l at h₅
    cases l with
    | nil => rfl
    | cons a l => exact absurd h₅.2 Bool.false_ne_true
  · exact ⟨⟨near, [], .nil, .nil, .nil, ⟨.nil, .nil, .nil, .nil, .nil, .nil, .nil, .nil, .nil, .nil, .nil, .nil, .nil, .nil, .nil, .nil⟩⟩,
      fun e => absurd e hb⟩

/-- What the checks of node `b` have looked at. -/
noncomputable def Sites.data (h : C.Sites near far) (b : Nat) : C.Data := (h.exists_data b).choose

theorem Sites.data_eq (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) : (h.data b).r.a = b :=
  ((h.exists_data b).choose_spec hb).1

theorem Sites.parts (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) : C.Parts near far (h.data b) :=
  ((h.exists_data b).choose_spec hb).2

theorem Sites.spot_eq (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) : (h.data b).r.s = C.spot b := by
  rw [← (h.data b).r.spot_eq, h.data_eq hb]

/-! ## Links and arms -/

/-- The members of the list are the links listed at the node. -/
private theorem listed_iff {arms : List C.Arm} {is : List Nat} (h : listed C arms is = true) :
    ∀ i, i ∈ is ↔ ∃ A ∈ arms, A.i = i := by
  induction arms generalizing is with
  | nil => cases is with
    | nil => simp
    | cons i is => cases h
  | cons A arms ih => cases is with
    | nil => cases h
    | cons j is =>
      have h : (@Bool.rec (fun _ => Bool) false (listed C arms is) (Nat.beq A.i j)) = true := h
      rw [and_rec, Bool.and_eq_true, Nat.beq_eq] at h
      intro i
      rw [List.mem_cons, ih h.2, ← h.1]
      simp [eq_comm (a := i)]

/-- What `armOk` says about an arm at `b`. -/
structure ArmFacts (C : FewestTables) (b : Nat) (A : C.Arm) : Prop where
  ends : ((C.base.link A.i).u = b ∧ (C.base.link A.i).v = A.to.a) ∨
    ((C.base.link A.i).v = b ∧ (C.base.link A.i).u = A.to.a)
  lt : A.i < C.base.shape.m
  w_le : (C.base.link A.i).w ≤ C.W
  e_le : (C.spot b).e ≤ (C.spot A.to.a).e + (C.base.link A.i).w
  f_le : b ≠ C.n → A.to.a ≠ C.n + 1 → (C.spot b).f ≤ (C.base.link A.i).w + (C.spot A.to.a).f
  start : b ≠ C.n + 1 → A.to.a = C.n + 1 → C.ρ ≤ C.E (C.n + 1) b + (C.base.link A.i).w
  step : b ≠ C.n + 1 → A.to.a ≠ C.n + 1 → A.to.a ≠ C.n → ∀ j < C.n + 2, C.E j A.to.a ≤ C.E j b + (C.base.link A.i).w

/-- What `colOk` says about the column of node `b`. -/
structure ColFacts (C : FewestTables) (b : Nat) : Prop where
  refl : C.E b b = C.ρ
  col : C.Col (C.spot b).col
  near_symm : C.E (C.n + 1) b = C.E b (C.n + 1)
  far_symm : C.E C.n b = C.E b C.n
  e_le : (C.spot b).e ≤ C.M

theorem col_facts (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) : C.ColFacts b := by
  have hs := sizes_sound h.sizes
  have ok := (h.parts hb).col
  simp only [colOk, and_rec, Bool.and_eq_true, Nat.beq_eq, Nat.ble_eq, at_eq, h.near_eq, h.far_eq, h.data_eq hb, h.spot_eq hb,
    ← near.spot_eq, ← far.spot_eq] at ok
  obtain ⟨h₁, h₂, h₃, h₄, h₅⟩ := ok
  exact ⟨h₁, hs.col_of_fits h₂, h₄, h₅, h₃⟩

/-- What is known about the arms of a node. -/
structure ArmsFacts (C : FewestTables) (near far : C.Ref) (b : Nat) (arms : List C.Arm) : Prop where
  arm : ∀ A ∈ arms, C.ArmFacts b A
  all : ∀ i < C.base.shape.m, (C.base.link i).u = b ∨ (C.base.link i).v = b → ∃ A ∈ arms, A.i = i
  hits : ∀ j, b ≠ C.n + 1 → 0 < C.E j b → j ≠ b → j ≠ C.n → j < C.n + 2 →
    ∃ A ∈ arms, A.to.a ≠ C.n ∧ (A.to.a = C.n + 1 → j = C.n + 1) ∧ C.E j b + (C.base.link A.i).w ≤ C.E j A.to.a
  e_zero : b = C.n ∨ b = C.n + 1 → (C.spot b).e = 0
  e_ge : b < C.n → ∃ A ∈ arms, (C.spot A.to.a).e + (C.base.link A.i).w ≤ (C.spot b).e
  f_zero : b = C.n → (C.spot b).f = 0

theorem armOk_sound (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) {A : C.Arm}
    (ok : armOk C near far (h.data b).r A = true) : C.ArmFacts b A := by
  have hs := sizes_sound h.sizes
  have col := (col_facts h hb).col
  simp only [armOk, and_rec, or_rec] at ok
  simp only [sel_rec, h.near_eq, h.far_eq, Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq, Nat.blt_eq, Nat.ble_eq,
    at_eq, ← A.link_eq, h.data_eq hb, h.spot_eq hb, ← A.to.spot_eq] at ok
  obtain ⟨ends, lt, w_le, e_le, f_le, step⟩ := ok
  refine ⟨ends, lt, w_le, e_le, fun hr ha => ?_, fun hr ha => ?_, fun hr ha hf j hj => ?_⟩
  · exact (f_le.resolve_left hr).resolve_left ha
  · have := (step.resolve_left hr).resolve_left (by omega)
    rw [if_pos ha, Nat.ble_eq] at this
    exact this
  · have := (step.resolve_left hr).resolve_left hf
    rw [if_neg ha] at this
    have := hs.le_sound this j hj
    rwa [hs.lane_lift col (by omega), if_pos hj] at this

theorem ArmFacts.to_le (h : C.Sites near far) {b : Nat} {A : C.Arm} (arm : C.ArmFacts b A) : A.to.a ≤ C.n + 1 := by
  have := Tables.links_sound (Tables.sizes_sound h.base) h.links A.i arm.lt
  rcases arm.ends with e | e
  · exact e.2 ▸ this.v_le
  · exact e.2 ▸ this.u_le

theorem has_hits {near far b : C.Ref} {arms : List C.Arm} {j : Nat} :
    C.Has (hits C near far b arms) j ↔ ∃ A ∈ arms, C.Has (hits C near far b [A]) j := by
  induction arms with
  | nil => simp [hits, not_has_zero]
  | cons A arms ih =>
    have split : hits C near far b (A :: arms) = Nat.lor (hits C near far b arms) (hits C near far b [A]) := by
      have : ∀ x, Nat.lor 0 x = x := Nat.zero_or
      simp only [hits, this]
    rw [split, has_lor, ih]; simp [or_comm]

theorem arms_facts (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) :
    C.ArmsFacts near far b (h.data b).arms := by
  have hs := sizes_sound h.sizes
  have ok := (h.parts hb).arms
  simp only [armsOk, and_rec, or_rec] at ok
  simp only [sel_rec, every_eq, among_eq, List.all_eq_true, h.near_eq, h.far_eq, Bool.and_eq_true, Bool.or_eq_true,
    Nat.beq_eq, h.data_eq hb, h.spot_eq hb] at ok
  obtain ⟨h₁, h₂, h₃, h₄, h₅⟩ := ok
  have arm : ∀ A ∈ (h.data b).arms, C.ArmFacts b A := fun A hA => armOk_sound h hb (h₂ A hA)
  have col := (col_facts h hb).col
  refine ⟨arm, fun i hi ends => (listed_iff h₁ i).1 ?_, fun j hn pos ne hf hj => ?_, fun e => ?_, fun e => ?_, fun e => ?_⟩
  · have link := Tables.links_sound (Tables.sizes_sound h.base) h.links i hi
    rcases ends with e | e
    · exact e ▸ link.at_u
    · exact e ▸ link.at_v
  · have sees : C.Has (seen C (C.spot b).col) j :=
      (hs.has_above Sizes.col_zero col (by omega) (by omega)).2 ⟨hj, by
        have : lane C.kd 0 j = 0 := by simp [lane]
        rw [this]; exact pos⟩
    have := within_sound (h₃.resolve_left hn) sees
    rw [has_lor, has_lor, hs.has_one, hs.has_one, h.data_eq hb, h.far_eq, has_hits] at this
    obtain ⟨A, hA, hit⟩ := this.resolve_right (by omega)
    have w_le := (arm A hA).w_le
    refine ⟨A, hA, ?_⟩
    simp only [hits, sel_rec, h.near_eq, h.far_eq, Nat.beq_eq, Nat.ble_eq, at_eq, h.spot_eq hb, ← A.link_eq,
      ← A.to.spot_eq] at hit
    have : ∀ x, Nat.lor 0 x = x := Nat.zero_or
    rw [this] at hit
    split at hit
    · exact absurd hit not_has_zero
    rename_i far
    refine ⟨far, ?_⟩
    split at hit
    · rename_i e
      split at hit
      · rename_i le
        have := hs.has_one.1 hit
        rw [h.near_eq] at this
        subst this
        refine ⟨fun _ => rfl, ?_⟩
        rw [e, (col_facts h (Nat.le_refl _)).refl]; exact le
      · exact absurd hit not_has_zero
    · rename_i ne'
      refine ⟨fun e => absurd e ne', ?_⟩
      exact ((hs.has_above col (col_facts h ((arm A hA).to_le h)).col (by omega) (by omega)).1 hit).2
  · rw [if_pos e] at h₄; exact Nat.eq_of_beq_eq_true h₄
  · rw [if_neg (by omega)] at h₄
    obtain ⟨A, hA, le⟩ := List.any_eq_true.1 h₄
    rw [Nat.ble_eq, ← A.link_eq, ← A.to.spot_eq] at le
    exact ⟨A, hA, le⟩
  · rw [if_pos e] at h₅; exact Nat.eq_of_beq_eq_true h₅

/-! ## The graph -/

/-- The graph that the links describe. -/
noncomputable abbrev net (C : FewestTables) : Net := C.base.net

theorem net_ok (h : C.Sites near far) : C.net.Ok := Tables.net_ok (Tables.sizes_sound h.base) h.links

/-- The dart along an arm, towards the node of the arm, and the one back. -/
theorem ArmFacts.uses {b : Nat} {A : C.Arm} (h : C.ArmFacts b A) (hb : b ≠ C.n) (hA : A.to.a ≠ C.n + 1) :
    C.net.Uses ⟨A.i, b, A.to.a⟩ := ⟨h.lt, h.ends.imp id id, hb, hA⟩

theorem ArmFacts.back {b : Nat} {A : C.Arm} (h : C.ArmFacts b A) (hA : A.to.a ≠ C.n) (hb : b ≠ C.n + 1) :
    C.net.Uses ⟨A.i, A.to.a, b⟩ := ⟨h.lt, h.ends.symm.imp (fun e => ⟨e.2, e.1⟩) (fun e => ⟨e.2, e.1⟩), hA, hb⟩

/-- Every dart has an arm at the node where it ends, and one at the node where it begins. -/
theorem ArmsFacts.dart (h : C.Sites near far) {b : Nat} {arms : List C.Arm} (ok : C.ArmsFacts near far b arms)
    {d : Dart} (hd : C.net.Uses d) :
    (d.b = b → ∃ A ∈ arms, A.i = d.i ∧ A.to.a = d.a) ∧ (d.a = b → ∃ A ∈ arms, A.i = d.i ∧ A.to.a = d.b) := by
  obtain ⟨hi, ends, -, -⟩ := hd
  have ends : ((C.base.link d.i).u = d.a ∧ (C.base.link d.i).v = d.b) ∨
    ((C.base.link d.i).v = d.a ∧ (C.base.link d.i).u = d.b) := ends
  have ne := (Tables.links_sound (Tables.sizes_sound h.base) h.links d.i hi).ends
  constructor <;> intro e
  · obtain ⟨A, hA, hi⟩ := ok.all d.i hi (by grind)
    refine ⟨A, hA, hi, ?_⟩
    have := (ok.arm A hA).ends
    rw [hi] at this; grind
  · obtain ⟨A, hA, hi⟩ := ok.all d.i hi (by grind)
    refine ⟨A, hA, hi, ?_⟩
    have := (ok.arm A hA).ends
    rw [hi] at this; grind

end LerProof.FewestTables
