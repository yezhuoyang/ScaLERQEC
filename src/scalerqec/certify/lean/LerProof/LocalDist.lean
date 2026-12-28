import LerProof.LocalCheck
import LerProof.Eval
/-!
# Soundness of the local tables: links and distances
-/
namespace LerProof.LocalTables
open DecoderProof
open Tables (cut fits)
variable {C : LocalTables} {near far : C.Ref}

/-! ## Lanes -/

/-- What `sizesOk` says. -/
structure Sizes (C : LocalTables) : Prop where
  sites : C.sites.fills 0 (C.n + 2) = true
  W_lt : C.W < C.ρ
  room : (2 * C.B + C.G) * C.δ + 2 * C.ρ < 2 ^ (C.kd - 1)
  shift : C.k * (C.G + C.ρ / C.δ) < 2 ^ C.kd
  kr_ge : C.base.shape.t + 3 ≤ C.kr
  k_pos : 0 < C.k
  Hd : C.Hd = fill C.kd (2 ^ (C.kd - 1)) (C.n + 2)
  ones : C.ones = fill C.kd 1 (C.n + 2)
  Hr : C.Hr = fill C.kr (2 ^ (C.kr - 1)) (C.n + 2)
  H : C.H = fill C.k (2 ^ (C.k - 1)) (C.B + C.G)
  unit : C.unit = fill C.k 1 (C.B + C.G)
  edge : Tables.fits C.kd (C.n + 2) C.Hd C.edge (C.B * C.δ * C.ones) = true

/-- A lane for distances has room for all sums that occur. -/
theorem Sizes.width (h : C.Sizes) : 3 ≤ C.kd ∧ 2 ^ C.kd = 2 * 2 ^ (C.kd - 1) := by
  have := h.W_lt
  have := h.room
  have : 3 ≤ C.kd := by
    refine Nat.le_of_not_lt fun small => ?_
    have : 2 ^ (C.kd - 1) ≤ 2 ^ 1 := Nat.pow_le_pow_right (by omega) (by omega)
    omega
  exact ⟨this, by rw [← Nat.pow_succ']; congr 1; omega⟩

theorem sizes_sound (h : C.sizesOk = true) : C.Sizes := by
  simp only [sizesOk, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, fitsOk_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h₁, h₂⟩, h₃⟩, h₀⟩, h₄⟩, h₅⟩, h₆⟩, h₇⟩, h₈⟩, h₉⟩, h₁₀⟩, h₁₁⟩ := h
  have h₃ : (2 * C.B + C.G) * C.δ + 2 * C.ρ < 2 ^ (C.kd - 1) := h₃
  have h₄ : C.base.shape.t + 3 ≤ C.kr := h₄
  have kd : 0 < C.kd := by
    refine Nat.pos_of_ne_zero fun e => ?_
    rw [e, Nat.zero_sub, Nat.pow_zero] at h₃; omega
  exact ⟨h₁, h₂, h₃, h₀, h₄, h₅, Tables.isFill_sound kd h₆, Tables.isFill_sound kd h₇, Tables.isFill_sound (by omega) h₈,
    Tables.isFill_sound h₅ h₉, Tables.isFill_sound h₅ h₁₀, h₁₁⟩

namespace Sizes
variable (h : C.Sizes)
include h

theorem lane_scale {c : Nat} (hc : c < 2 ^ C.kd) (j : Nat) :
    lane C.kd (c * C.ones) j = if j < C.n + 2 then c else 0 := by
  have := h.width
  have one : ∀ j, lane C.kd C.ones j = if j < C.n + 2 then 1 else 0 := fun j => by
    rw [h.ones, lane_fill (Nat.one_lt_two_pow (by omega))]
  rw [lane_mul fun j => by rw [one]; split <;> omega, one]
  split <;> simp

theorem lane_ones (j : Nat) : lane C.kd C.ones j = if j < C.n + 2 then 1 else 0 := by
  have := h.lane_scale (c := 1) (Nat.one_lt_two_pow (by have := h.width; omega)) j
  rwa [Nat.one_mul] at this

theorem le_sound {x y : Nat} (hl : le C x y = true) : ∀ j < C.n + 2, lane C.kd x j ≤ lane C.kd y j := by
  rw [le, lanesOk_eq, h.Hd] at hl
  exact lanesLe_sound (by have := h.width; omega) hl

/-- Lanes of a comparison. -/
theorem lane_cmp {x y : Nat} (hx : ∀ j, lane C.kd x j < 2 ^ (C.kd - 1)) (hx' : ∀ j ≥ C.n + 2, lane C.kd x j = 0)
    (hy : ∀ j, lane C.kd y j < 2 ^ (C.kd - 1)) (j : Nat) :
    lane C.kd (cmp C x y) j = if j < C.n + 2 ∧ lane C.kd x j ≤ lane C.kd y j then 1 else 0 := by
  change lane C.kd (lanesCmp C.kd (C.n + 2) C.Hd x y) j = _
  rw [h.Hd]; exact lanesCmp_sound (by have := h.width; omega) hx hx' hy j

/-- Numbers with `n + 2` lanes that are at most `c`. -/
theorem fits_sound {x c : Nat} (hc : c < 2 ^ C.kd) (hf : Tables.fits C.kd (C.n + 2) C.Hd x (c * C.ones) = true) (j : Nat) :
    lane C.kd x j ≤ c ∧ (C.n + 2 ≤ j → lane C.kd x j = 0) := by
  rw [h.Hd] at hf
  obtain ⟨lt, le⟩ := Tables.fits_sound (by have := h.width; omega) (Nat.le_refl _) hf
  have high : C.n + 2 ≤ j → lane C.kd x j = 0 := fun hj => lane_eq_zero lt hj
  refine ⟨?_, high⟩
  rcases Nat.lt_or_ge j (C.n + 2) with hj | hj
  · have := le j hj
    rwa [h.lane_scale hc, if_pos hj] at this
  · rw [high hj]; exact Nat.zero_le _

omit h in
theorem at_eq (x : Nat) (r : C.Ref) : at' C x r = lane C.kd x r.a := by rw [at', ← r.bit_eq]; rfl

theorem lane_one (r : C.Ref) (j : Nat) : lane C.kd (one C r) j = if j = r.a then 1 else 0 := by
  rw [one, ← r.bit_eq]; exact lane_single (Nat.one_lt_two_pow (by have := h.width; omega)) r.a j

/-- Clearing a lane. -/
theorem lane_drop {x : Nat} (hx : ∀ j, lane C.kd x j ≤ 1) (r : C.Ref) (j : Nat) :
    lane C.kd (drop C x r) j = if j = r.a then 0 else lane C.kd x j := by
  have up : ∀ j, lane C.kd (Nat.lor x (one C r)) j = if j = r.a then 1 else lane C.kd x j := fun j => by
    have := lane_or C.kd x (one C r) j
    change lane C.kd (x ||| one C r) j = _
    rw [this, h.lane_one]
    have := hx j
    split
    · rcases Nat.le_one_iff_eq_zero_or_eq_one.1 this with e | e <;> rw [e] <;> rfl
    · exact Nat.or_zero _
  show lane C.kd (Nat.lor x (one C r) - one C r) j = _
  rw [lane_sub fun j => by rw [up, h.lane_one]; split <;> simp, up, h.lane_one]
  split <;> simp

end Sizes

/-! ## What the tables describe -/

/-- `ρ` minus the distance from `h` to `b`, or zero. -/
noncomputable def E (C : LocalTables) (h b : Nat) : Nat := lane C.kd (C.site b).col h

/-- The rules of the search. -/
noncomputable def rules (C : LocalTables) : Rules where
  sees h a := decide (h ≠ C.n ∧ a ≤ C.n ∧ 0 < C.E h a)
  cut h a := decide (a ≠ C.n ∧ C.E h a ≤ C.W)
  gap h a := lane C.kd (C.site h).gap a
  gain a c := lane C.kd (C.site a).gain c
  dip a := ((C.site a).e + C.base.shape.κ) / C.δ
  cap a := ((C.site a).e + (C.δ - 1)) / C.δ
  last h := (C.site h).stop - (C.z : Int)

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
      have h : (Nat.beq A.i j && listed C arms is) = true := h
      rw [Bool.and_eq_true, Nat.beq_eq] at h
      intro i
      rw [List.mem_cons, ih h.2, ← h.1]
      simp [eq_comm (a := i)]

/-- What `siteOk` says about node `b`, in parts. -/
structure Parts (C : LocalTables) (near far r : C.Ref) (arms : List C.Arm) (inner rim : List C.Ref) : Prop where
  arms : armsOk C near far r arms = true
  col : colOk C near far r = true
  pot : potOk C far r = true
  sums : sumsOk C near far r inner rim = true

/-- What is known about each node. -/
theorem Sites.parts (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) :
    ∃ r arms inner rim, r.a = b ∧ C.Parts near far r arms inner rim := by
  obtain ⟨r, arms, inner, rim, ok⟩ := h.site b hb
  simp only [siteOk, Bool.and_eq_true] at ok
  exact ⟨r, arms, inner, rim, rfl, ok.1.1.1, ok.1.1.2, ok.1.2, ok.2⟩

/-! ## Links and arms -/

/-- What `armOk` says about an arm at `r`. -/
structure ArmFacts (C : LocalTables) (near far r : C.Ref) (A : C.Arm) : Prop where
  ends : ((C.base.link A.i).u = r.a ∧ (C.base.link A.i).v = A.to.a) ∨
    ((C.base.link A.i).v = r.a ∧ (C.base.link A.i).u = A.to.a)
  lt : A.i < C.base.shape.m
  w_le : (C.base.link A.i).w ≤ C.W
  f_le : r.a ≠ C.n → A.to.a ≠ C.n + 1 → (C.site r.a).f ≤ (C.base.link A.i).w + (C.site A.to.a).f
  start : r.a ≠ C.n + 1 → A.to.a = C.n + 1 → C.ρ ≤ C.E (C.n + 1) r.a + (C.base.link A.i).w
  step : r.a ≠ C.n + 1 → A.to.a ≠ C.n + 1 → A.to.a ≠ C.n → ∀ j < C.n + 2, C.E j A.to.a ≤
    lane C.kd (Nat.add (C.site r.a).col (Nat.mul (C.base.link A.i).w C.ones)) j

theorem armOk_sound (h : C.Sites near far) {r : C.Ref} {A : C.Arm} (ok : armOk C near far r A = true) :
    C.ArmFacts near far r A := by
  have hs := sizes_sound h.sizes
  simp only [armOk, h.near_eq, h.far_eq, Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq, Nat.blt_eq, Nat.ble_eq,
    Bool.cond_eq_ite, Sizes.at_eq, ← A.link_eq, ← r.site_eq, ← A.to.site_eq] at ok
  obtain ⟨⟨⟨⟨ends, lt⟩, w_le⟩, f_le⟩, step⟩ := ok
  refine ⟨ends, lt, w_le, fun hr ha => ?_, fun hr ha => ?_, fun hr ha hf => ?_⟩
  · exact (f_le.resolve_left (by simp [hr, ha]))
  · have := step.resolve_left (by simp [hr, ha])
    rw [if_pos ha, Nat.ble_eq] at this
    exact this
  · have := step.resolve_left (by simp [hr, hf])
    rw [if_neg ha] at this
    exact hs.le_sound this

/-- The arms at a node are the links that end there. -/
structure ArmsFacts (C : LocalTables) (near far r : C.Ref) (arms : List C.Arm) : Prop where
  arm : ∀ A ∈ arms, C.ArmFacts near far r A
  all : ∀ i < C.base.shape.m, (C.base.link i).u = r.a ∨ (C.base.link i).v = r.a → ∃ A ∈ arms, A.i = i
  len : arms.length < 2 ^ (C.kd - 1)

/-- The parts of `armsOk`. -/
theorem armsOk_split {r : C.Ref} {arms : List C.Arm} (ok : armsOk C near far r arms = true) :
    listed C arms (C.base.row r.a).adj = true ∧ (∀ A ∈ arms, armOk C near far r A = true) ∧
    (arms.length + 1) * 2 ^ (2 * C.base.shape.t + 2) < 2 ^ (C.kr - 1) ∧ arms.length < 2 ^ (C.kd - 1) ∧
    fits C.kr (C.n + 2) C.Hr r.s.run (C.Hr >>> (C.kr - (C.base.shape.t + 2))) = true ∧
    (if r.a = near.a then r.s.run = 2 ^ C.base.shape.t <<< (C.kr * r.a) else
      le C (drop C (drop C (cmp C C.ones r.s.col) far) r) (hits C near far r arms) = true ∧
        lanesLe C.kr (C.n + 2) C.Hr (runSum C far r arms) (r.s.run <<< C.base.shape.t) = true) ∧
    (if r.a = far.a ∨ r.a = near.a then r.s.e = 0 else ∃ A ∈ arms, A.to.s.e + A.l.w ≤ r.s.e) ∧
    (r.a = far.a → r.s.f = 0) := by
  simp only [armsOk, every_eq, among_eq, count_eq, fitsOk_eq, lanesOk_eq, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq, Bool.cond_eq_ite, Bool.or_eq_true, Nat.beq_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩, h₅⟩, h₆⟩, h₇⟩, h₈⟩ := ok
  refine ⟨h₁, h₂, h₃, h₄, h₅, ?_, ?_, fun e => ?_⟩
  · split at h₆ <;> rename_i e
    · rw [if_pos e]; exact Nat.eq_of_beq_eq_true h₆
    · rw [if_neg e]; exact Bool.and_eq_true_iff.1 h₆
  · split at h₇ <;> rename_i e
    · rw [if_pos e]; exact Nat.eq_of_beq_eq_true h₇
    · rw [if_neg e]
      obtain ⟨A, hA, le⟩ := List.any_eq_true.1 h₇
      exact ⟨A, hA, Nat.le_of_ble_eq_true le⟩
  · rw [if_pos e] at h₈; exact Nat.eq_of_beq_eq_true h₈

theorem arms_sound (h : C.Sites near far) {r : C.Ref} {arms : List C.Arm} (ok : armsOk C near far r arms = true) :
    C.ArmsFacts near far r arms := by
  obtain ⟨h₁, h₂, -, h₄, -⟩ := armsOk_split ok
  refine ⟨fun A hA => armOk_sound h (h₂ A hA), fun i hi ends => (listed_iff h₁ i).1 ?_, h₄⟩
  have link := Tables.links_sound (Tables.sizes_sound h.base) h.links i hi
  rcases ends with e | e
  · exact e ▸ link.at_u
  · exact e ▸ link.at_v

/-- The graph that the links describe. -/
noncomputable abbrev net (C : LocalTables) : Net := C.base.net

theorem net_ok (h : C.Sites near far) : C.net.Ok := Tables.net_ok (Tables.sizes_sound h.base) h.links

/-- The dart along an arm, towards the node of the arm. -/
theorem ArmFacts.uses {r : C.Ref} {A : C.Arm} (h : C.ArmFacts near far r A) (ha : A.to.a ≠ C.n) (hr : r.a ≠ C.n + 1) :
    C.net.Uses ⟨A.i, A.to.a, r.a⟩ := ⟨h.lt, h.ends.symm.imp (fun e => ⟨e.2, e.1⟩) (fun e => ⟨e.2, e.1⟩), ha, hr⟩

/-- Every dart has an arm at the node where it ends, and one at the node where it begins. -/
theorem ArmsFacts.dart (h : C.Sites near far) {r : C.Ref} {arms : List C.Arm} (ok : C.ArmsFacts near far r arms)
    {d : Dart} (hd : C.net.Uses d) :
    (d.b = r.a → ∃ A ∈ arms, A.i = d.i ∧ A.to.a = d.a) ∧ (d.a = r.a → ∃ A ∈ arms, A.i = d.i ∧ A.to.a = d.b) := by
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

/-! ## Distances -/

/-- What `colOk` says about the column of node `b`. -/
structure ColFacts (C : LocalTables) (b : Nat) : Prop where
  refl : C.E b b = C.ρ
  small : ∀ j, C.E j b ≤ C.ρ
  high : ∀ j ≥ C.n + 2, C.E j b = 0
  near_symm : C.E (C.n + 1) b = C.E b (C.n + 1)
  far_symm : C.E C.n b = C.E b C.n
  edge : lane C.kd C.edge b = (C.site b).e
  gap : ∀ j < C.n + 2, C.δ * lane C.kd (C.site b).gap j + C.E j b ≤ C.ρ
  gap_le : ∀ j, lane C.kd (C.site b).gap j ≤ C.ρ / C.δ
  gain_le : ∀ j, lane C.kd (C.site b).gain j ≤ C.G
  gain : ∀ j < C.n + 2, 0 < C.E j b → C.ρ ≤ C.δ * lane C.kd (C.site b).gain j + C.E j b ∨
    lane C.kd C.edge j + (C.site b).e ≤ C.δ * lane C.kd (C.site b).gain j

theorem edge_le (hs : C.Sizes) (j : Nat) : lane C.kd C.edge j ≤ C.B * C.δ ∧ (C.n + 2 ≤ j → lane C.kd C.edge j = 0) := by
  have := hs.width; have := hs.room
  have : (2 * C.B + C.G) * C.δ = 2 * (C.B * C.δ) + C.G * C.δ := by rw [Nat.add_mul, Nat.mul_assoc]
  exact hs.fits_sound (by omega) hs.edge j

theorem col_sound (h : C.Sites near far) {r : C.Ref} (ok : colOk C near far r = true) : C.ColFacts r.a := by
  have hs := sizes_sound h.sizes
  have width := hs.width
  have room := hs.room
  have pos := hs.W_lt
  have split : (2 * C.B + C.G) * C.δ = 2 * (C.B * C.δ) + C.G * C.δ := by rw [Nat.add_mul, Nat.mul_assoc]
  simp only [colOk, fitsOk_eq, Bool.and_eq_true, Nat.beq_eq, Sizes.at_eq, h.near_eq, h.far_eq, ← r.site_eq, ← near.site_eq,
    ← far.site_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨own, col⟩, near_symm⟩, far_symm⟩, edge⟩, gap_fits⟩, gap⟩, gain_fits⟩, gain⟩ := ok
  have small := hs.fits_sound (by omega) col
  have E_le (j : Nat) : C.E j r.a ≤ C.ρ := (small j).1
  have ρs := hs.lane_scale (c := C.ρ) (by omega)
  have div : C.δ * (C.ρ / C.δ) ≤ C.ρ := Nat.mul_div_le _ _
  have gap_le := hs.fits_sound (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (by omega : C.ρ < 2 ^ C.kd)) gap_fits
  have δ_pos := (Tables.sizes_sound h.base).δ_pos
  have G_le : C.G ≤ C.G * C.δ := Nat.le_mul_of_pos_right _ δ_pos
  have gain_le := hs.fits_sound (by omega) gain_fits
  have gaps (j : Nat) : C.δ * lane C.kd (C.site r.a).gap j ≤ C.ρ := Nat.le_trans (Nat.mul_le_mul_left _ (gap_le j).1) div
  have gains (j : Nat) : C.δ * lane C.kd (C.site r.a).gain j ≤ C.G * C.δ :=
    Nat.mul_comm C.G C.δ ▸ Nat.mul_le_mul_left _ (gain_le j).1
  have saved := lane_mul (k := C.kd) (c := C.δ) (x := (C.site r.a).gain) fun j => by have := gains j; omega
  have edges := edge_le hs
  have e_le : (C.site r.a).e ≤ C.B * C.δ := by rw [← edge]; exact (edges r.a).1
  have es := hs.lane_scale (c := (C.site r.a).e) (by omega)
  -- the sums
  have sum₁ (j : Nat) : lane C.kd (Nat.add (Nat.mul C.δ (C.site r.a).gap) (C.site r.a).col) j =
      C.δ * lane C.kd (C.site r.a).gap j + C.E j r.a := by
    have mul := lane_mul (k := C.kd) (c := C.δ) (x := (C.site r.a).gap) fun j => by have := gaps j; omega
    have := lane_add (k := C.kd) (x := C.δ * (C.site r.a).gap) (y := (C.site r.a).col)
      (fun j => by rw [mul]; have := gaps j; have := (small j).1; omega) j
    rw [mul] at this; exact this
  have sum₂ (j : Nat) : lane C.kd (Nat.add (Nat.mul C.δ (C.site r.a).gain) (C.site r.a).col) j =
      C.δ * lane C.kd (C.site r.a).gain j + C.E j r.a := by
    have := lane_add (k := C.kd) (x := C.δ * (C.site r.a).gain) (y := (C.site r.a).col)
      (fun j => by rw [saved]; have := gains j; have := (small j).1; omega) j
    rw [saved] at this; exact this
  have sum₃ (j : Nat) : lane C.kd (Nat.add C.edge (Nat.mul (C.site r.a).e C.ones)) j =
      lane C.kd C.edge j + if j < C.n + 2 then (C.site r.a).e else 0 := by
    have := lane_add (k := C.kd) (x := C.edge) (y := (C.site r.a).e * C.ones)
      (fun j => by rw [es]; have := (edges j).1; split <;> omega) j
    rw [es] at this; exact this
  refine ⟨own, fun j => (small j).1, fun j hj => (small j).2 hj, near_symm, far_symm, edge, fun j hj => ?_,
    fun j => (gap_le j).1, fun j => (gain_le j).1, fun j hj pos => ?_⟩
  · have := hs.le_sound gap j hj
    rw [sum₁] at this
    exact Nat.le_trans this (by have := ρs j; rw [if_pos hj] at this; exact Nat.le_of_eq this)
  · have le := hs.le_sound gain j hj
    have c₀ := hs.lane_cmp (x := C.ones) (y := (C.site r.a).col) (fun j => by rw [hs.lane_ones]; split <;> omega)
      (fun j hj => by rw [hs.lane_ones, if_neg (by omega)]) (fun j => by have := (small j).1; omega) j
    have c₁ := hs.lane_cmp (x := Nat.mul C.ρ C.ones) (y := Nat.add (Nat.mul C.δ (C.site r.a).gain) (C.site r.a).col)
      (fun j => by have := ρs j; change lane _ (C.ρ * C.ones) j < _; rw [this]; split <;> omega)
      (fun j hj => by have := ρs j; rw [if_neg (by omega)] at this; exact this)
      (fun j => by rw [sum₂]; have := gains j; have := E_le j; omega)
    have c₂ := hs.lane_cmp (x := Nat.add C.edge (Nat.mul (C.site r.a).e C.ones)) (y := Nat.mul C.δ (C.site r.a).gain)
      (fun j => by rw [sum₃]; have := (edges j).1; split <;> omega)
      (fun j hj => by rw [sum₃, (edges j).2 hj, if_neg (by omega)])
      (fun j => by have := saved j; change lane _ (C.δ * (C.site r.a).gain) j < _; rw [this]; have := gains j; omega)
    have add := lane_add (k := C.kd)
      (x := cmp C (Nat.mul C.ρ C.ones) (Nat.add (Nat.mul C.δ (C.site r.a).gain) (C.site r.a).col))
      (y := cmp C (Nat.add C.edge (Nat.mul (C.site r.a).e C.ones)) (Nat.mul C.δ (C.site r.a).gain))
      (fun j => by rw [c₁, c₂]; split <;> split <;> omega) j
    rw [c₁, c₂] at add
    change lane C.kd (cmp C C.ones (C.site r.a).col) j ≤ lane C.kd (_ + _) j at le
    rw [c₀, add, hs.lane_ones, sum₂, sum₃] at le
    have e₁ : lane C.kd (Nat.mul C.ρ C.ones) j = C.ρ := by have := ρs j; rw [if_pos hj] at this; exact this
    have e₂ : lane C.kd (Nat.mul C.δ (C.site r.a).gain) j = C.δ * lane C.kd (C.site r.a).gain j := saved j
    rw [e₁, e₂] at le
    have pos : 1 ≤ lane C.kd (C.site r.a).col j := pos
    simp only [hj, if_true, true_and, pos] at le
    by_cases a₁ : C.ρ ≤ C.δ * lane C.kd (C.site r.a).gain j + C.E j r.a
    · exact .inl a₁
    · rw [if_neg a₁] at le
      by_cases a₂ : lane C.kd C.edge j + (C.site r.a).e ≤ C.δ * lane C.kd (C.site r.a).gain j
      · exact .inr a₂
      · rw [if_neg a₂] at le; omega

/-- Column facts for every node. -/
theorem col_facts (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) : C.ColFacts b := by
  obtain ⟨r, arms, inner, rim, rfl, ok⟩ := h.parts hb
  exact col_sound h ok.col

end LerProof.LocalTables
