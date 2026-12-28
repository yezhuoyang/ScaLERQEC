import LerProof.FewestWays
/-!
# Soundness of the tables of the search for the fewest faults: gaps, groups and rules

The rules read off the tables fit the graph.
-/
namespace LerProof.FewestTables
open DecoderProof
open Net (edges)
variable {C : FewestTables} {near far : C.Ref}

/-! ## Slots -/

/-- The slot with number `j`. -/
def _root_.LerProof.Slot.of : Nat → Slot
  | 0 => .s0 | 1 => .s1 | 2 => .s2 | 3 => .s3 | 4 => .s4 | 5 => .s5 | 6 => .s6 | 7 => .s7
  | 8 => .s8 | 9 => .s9 | 10 => .s10 | 11 => .s11 | 12 => .s12 | 13 => .s13 | 14 => .s14 | 15 => .s15
  | _ => .s0

theorem of_num (s : Slot) : Slot.of s.num = s := by cases s <;> rfl

theorem num_of {j : Nat} (h : j < 16) : (Slot.of j).num = j := by
  have all : ∀ j < 16, (Slot.of j).num = j := by decide +kernel
  exact all j h

/-! ## Units of slack -/

/-- The number of units that cover `x`. -/
def units (C : FewestTables) (x : Nat) : Nat := (x + (C.u - 1)) / C.u

theorem units_ge (h : C.Sites near far) (x : Nat) : x ≤ C.u * C.units x ∧ C.u * C.units x < x + C.u := by
  have pos : 0 < C.u := (Tables.sizes_sound h.base).δ_pos
  have := Nat.lt_mul_div_succ (x + (C.u - 1)) pos
  have := Nat.mul_div_le (x + (C.u - 1)) C.u
  rw [Nat.mul_succ] at *
  unfold units
  omega

/-- Joining `a` and `c` costs at most this, directly or through the boundary. -/
noncomputable def way (C : FewestTables) (a c : Nat) : Nat :=
  if C.E c a = 0 ∨ C.height a + C.height c ≤ C.ρ - C.E c a then C.height a + C.height c else C.ρ - C.E c a

theorem way_le (hs : C.Sizes) (h : C.Sites near far) {a c : Nat} (ha : a ≤ C.n + 1) (hc : c ≤ C.n + 1) :
    C.way a c ≤ C.ρ + 2 * C.M := by
  have := (col_facts h ha).e_le; have := (col_facts h hc).e_le
  have := hs.W_lt
  unfold way height; split <;> omega

theorem gain_le_way (h : C.Sites near far) {a c : Nat} (ha : a ≤ C.n + 1) (hf : a ≠ C.n) (hc : c ≤ C.n) :
    C.net.gain a c ≤ C.way a c ∧ (a ≠ c → c < C.n → 0 < C.way a c) := by
  have hc' : c ≤ C.n + 1 := Nat.le_succ_of_le hc
  have ea := height_eq h ha; have ec := height_eq h hc'
  have le₁ : C.net.gain a c ≤ C.net.height a + C.net.height c := Nat.min_le_right _ _
  have le₂ := C.net.gain_le_dist a c
  unfold way
  split
  · exact ⟨by omega, fun _ hc => by have := height_pos h hc; omega⟩
  · have pos : 0 < C.E a c := by rw [symm h ha hc']; omega
    obtain ⟨hr, eq⟩ := dist_eq h ha hf hc' (by omega) pos
    rw [symm h ha hc'] at eq
    exact ⟨by omega, fun ne _ => by have := hr.dist_pos (net_ok h) ne; omega⟩

/-! ## Gaps -/

/-- The gaps from a node; the second entry says whether a gap may be cut. -/
def Data.gaps (D : C.Data) : List (C.Gap × Bool) := D.cuts.list.map (·, true) ++ D.inner.list.map (·, false)

/-- The gap to node `x`. -/
def Data.find (D : C.Data) (x : Nat) : Option (C.Gap × Bool) := D.gaps.find? fun p => p.1.to.a == x

/-- Units that a gap from `b` to `x` costs. -/
noncomputable def cost (C : FewestTables) (b x : Nat) : Nat := (C.ρ - C.E x b + C.height b - C.height x) / C.u

noncomputable def topOf (C : FewestTables) (a : Nat) : Nat := C.units (2 * C.height a + C.κ)

theorem has_fold {α : Type} (f : α → Nat) (z : Nat) (l : List α) (j : Nat) :
    C.Has (l.foldr (fun a ih => Nat.lor ih (f a)) z) j ↔ C.Has z j ∨ ∃ a ∈ l, C.Has (f a) j := by
  induction l with
  | nil => simp
  | cons a l ih => rw [List.foldr_cons, has_lor, ih, or_assoc]; simp [or_comm]

theorem fold_zero {α : Type} (f : α → Nat) (z : Nat) (l : List α)
    (h : l.foldr (fun a ih => Nat.add ih (f a)) z = 0) : z = 0 ∧ ∀ a ∈ l, f a = 0 := by
  induction l with
  | nil => exact ⟨h, by simp⟩
  | cons a l ih =>
    have h := Nat.add_eq_zero_iff.1 h
    exact ⟨(ih h.1).1, List.forall_mem_cons.2 ⟨h.2, (ih h.1).2⟩⟩

/-- What is known about the gaps from node `b`. -/
structure GapFacts (C : FewestTables) (b : Nat) (gs : List (C.Gap × Bool)) : Prop where
  lt : ∀ p ∈ gs, p.1.to.a < C.n
  ne : ∀ p ∈ gs, p.1.to.a ≠ b
  deep : ∀ p ∈ gs, C.W < C.E p.1.to.a b
  mem : ∀ p ∈ gs, (C.spot p.1.to.a).mem.testBit (C.kd * b + p.1.g.num) = true
  len : ∀ p ∈ gs, C.topOf b < C.cost b p.1.to.a + (C.spot p.1.to.a).len
  cover : ∀ y < C.n, y ≠ b → 0 < C.E y b → (∃ p ∈ gs, p.1.to.a = y) ∨
    ∃ p ∈ gs, p.2 = true ∧ C.E y b + (C.ρ - C.E p.1.to.a b) ≤ C.E y p.1.to.a
  far : ∀ p ∈ gs, p.2 = true → C.ρ ≤ 4 * (C.ρ - C.E p.1.to.a b)

theorem gapOf_eq (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) (r : C.Ref) :
    gapOf C (h.data b).r r = C.cost b r.a := by
  rw [gapOf, at_eq, h.spot_eq hb, ← r.spot_eq]; rfl

theorem topAt_eq (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) : topAt C (h.data b).r = C.topOf b := by
  rw [topAt, h.spot_eq hb]; rfl

theorem gap_facts (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) (hf : b ≠ C.n) :
    C.GapFacts b (h.data b).gaps := by
  have hs := sizes_sound h.sizes
  have room := hs.room; have W_lt := hs.W_lt
  have ok := (h.parts hb).groups (by rw [h.data_eq hb, h.far_eq]; exact hf)
  simp only [groupsOk, and_rec, Bool.and_eq_true] at ok
  obtain ⟨-, ok, -⟩ := ok
  simp only [gapsOk, and_rec, Bool.and_eq_true, Nat.beq_eq, covers, goals, Pack.fold_eq] at ok
  obtain ⟨faults, out, deep, all, long⟩ := ok
  obtain ⟨faults, cuts⟩ := fold_zero _ _ _ faults
  obtain ⟨-, inner⟩ := fold_zero _ _ _ faults
  have col := (col_facts h hb).col
  have mem {p : C.Gap × Bool} (hp : p ∈ (h.data b).gaps) :
      (p.2 = true ∧ p.1 ∈ (h.data b).cuts.list) ∨ (p.2 = false ∧ p.1 ∈ (h.data b).inner.list) := by
    simp only [Data.gaps, List.mem_append, List.mem_map] at hp
    rcases hp with ⟨g, hg, rfl⟩ | ⟨g, hg, rfl⟩
    · exact .inl ⟨rfl, hg⟩
    · exact .inr ⟨rfl, hg⟩
  have goal {p : C.Gap × Bool} (hp : p ∈ (h.data b).gaps) :
      C.Has (List.foldr (fun g ih => Nat.lor ih (one C g.to))
        (List.foldr (fun g ih => Nat.lor ih (one C g.to)) 0 (h.data b).inner.list) (h.data b).cuts.list) p.1.to.a := by
    rw [has_fold, has_fold]
    rcases mem hp with ⟨-, hp⟩ | ⟨-, hp⟩
    · exact .inr ⟨p.1, hp, hs.has_one.2 rfl⟩
    · exact .inl (.inr ⟨p.1, hp, hs.has_one.2 rfl⟩)
  have fault {p : C.Gap × Bool} (hp : p ∈ (h.data b).gaps) : gapFault C (h.data b).r p.1 = 0 := by
    rcases mem hp with ⟨-, hp⟩ | ⟨-, hp⟩
    · exact cuts _ hp
    · exact inner _ hp
  have inside {p : C.Gap × Bool} (hp : p ∈ (h.data b).gaps) :
      p.1.to.a < C.n + 2 ∧ C.W + 1 ≤ C.E p.1.to.a b := by
    have := within_sound deep (goal hp)
    rw [h.spot_eq hb, hs.has_above Sizes.col_zero col (by simp only [Nat.succ_eq_add_one]; omega) (by omega)] at this
    have zero (j : Nat) : lane C.kd 0 j = 0 := by simp [lane]
    rw [zero, Nat.zero_add] at this
    exact this
  have apart {p : C.Gap × Bool} (hp : p ∈ (h.data b).gaps) :
      p.1.to.a ≠ b ∧ p.1.to.a ≠ C.n + 1 ∧ p.1.to.a ≠ C.n := by
    have := fun x => not_has_zero (C := C) (j := p.1.to.a) (out ▸ has_land.2 ⟨goal hp, x⟩)
    rw [has_lor, has_lor, hs.has_one, hs.has_one, hs.has_one, h.data_eq hb, h.near_eq, h.far_eq] at this
    exact ⟨fun e => this (.inl e), fun e => this (.inr (.inl e)), fun e => this (.inr (.inr e))⟩
  refine ⟨fun p hp => ?_, fun p hp => (apart hp).1, fun p hp => (inside hp).2, fun p hp => ?_, fun p hp => ?_,
    fun y hy hn pos => ?_, fun p hp cut => ?_⟩
  · have := (inside hp).1; have := (apart hp).2; omega
  · have := (Nat.add_eq_zero_iff.1 (fault hp)).1
    rw [← p.1.to.spot_eq, ← (h.data b).r.bit_eq, h.data_eq hb] at this
    change 1 - ((C.spot p.1.to.a).mem >>> (C.kd * b + p.1.g.num)) % 2 = 0 at this
    rw [Nat.testBit_eq_decide_div_mod_eq, decide_eq_true_eq, ← Nat.shiftRight_eq_div_pow]
    have := Nat.mod_lt ((C.spot p.1.to.a).mem >>> (C.kd * b + p.1.g.num)) Nat.two_pos
    omega
  · have := (Nat.add_eq_zero_iff.1 (fault hp)).2
    rw [gapOf_eq h hb, topAt_eq h hb, ← p.1.to.spot_eq] at this
    change C.topOf b + 1 - (_ + _) = 0 at this
    omega
  · have sees : C.Has (seen C (h.data b).r.s.col) y := by
      rw [h.spot_eq hb]
      refine (hs.has_above Sizes.col_zero col (by omega) (by omega)).2 ⟨by omega, ?_⟩
      have : lane C.kd 0 y = 0 := by simp [lane]
      rw [this]; exact pos
    have := within_sound all sees
    rw [has_lor, has_lor, has_lor, has_lor, has_fold, has_fold, has_fold, hs.has_one, hs.has_one, hs.has_one, h.data_eq hb,
      h.near_eq, h.far_eq] at this
    rcases this with ((this | ⟨g, hg, e⟩) | this) | this
    · rcases this with this | ⟨g, hg, e⟩
      · exact absurd this not_has_zero
      · exact .inl ⟨(g, false), by simp [Data.gaps, hg], (hs.has_one.1 e).symm⟩
    · exact .inl ⟨(g, true), by simp [Data.gaps, hg], (hs.has_one.1 e).symm⟩
    · rcases this with this | ⟨g, hg, e⟩
      · exact absurd this not_has_zero
      · have hp : (g, true) ∈ (h.data b).gaps := by simp [Data.gaps, hg]
        have to_le : g.to.a ≤ C.n + 1 := by have := (inside hp).1; exact Nat.le_of_lt_succ this
        rw [h.spot_eq hb, at_eq, ← g.to.spot_eq, hs.has_above col (col_facts h to_le).col (by simp only [Nat.sub_eq]; omega)
          (by omega)] at e
        exact .inr ⟨(g, true), hp, rfl, e.2⟩
    · omega
  · obtain ⟨-, long⟩ := fold_zero _ _ _ long
    rcases mem hp with ⟨-, hp⟩ | ⟨no, -⟩
    · have := long _ hp
      rw [at_eq, h.spot_eq hb] at this
      change C.ρ - 4 * (C.ρ - C.E p.1.to.a b) = 0 at this
      omega
    · rw [no] at cut; cases cut

/-! ## Groups -/

/-- The arms of a node, each with the class to which a group sends it, or none if the group leaves it out. -/
def pairs : List C.Arm → Choices → List (C.Arm × Option Slot)
  | A :: l, .drop c => (A, none) :: pairs l c
  | A :: l, .take s c => (A, some s) :: pairs l c
  | _, _ => []

/-- What a check of the choices says about each arm. -/
private theorem choices_sound {P : C.Arm → Prop} {Q : C.Arm → Slot → Prop} {p : C.Arm → Bool → Bool} {q : C.Arm → Slot → Bool → Bool}
    (hp : ∀ A b, p A b = true → P A ∧ b = true) (hq : ∀ A s b, q A s b = true → Q A s ∧ b = true) {arms : List C.Arm}
    {l : Choices} (ok : @List.rec C.Arm (fun _ => Choices → Bool)
      (fun l => @Choices.rec (fun _ => Bool) true (fun _ _ => false) (fun _ _ _ => false) l)
      (fun A _ ih l => @Choices.rec (fun _ => Bool) false (fun l _ => p A (ih l)) (fun s l _ => q A s (ih l)) l) arms l = true) :
    (pairs arms l).map Prod.fst = arms ∧ ∀ x ∈ pairs arms l, (x.2 = none → P x.1) ∧ ∀ s, x.2 = some s → Q x.1 s := by
  induction arms generalizing l with
  | nil => cases l <;> simp [pairs]
  | cons A arms ih =>
    cases l with
    | nil => cases ok
    | drop l =>
      obtain ⟨h, rest⟩ := hp _ _ ok
      obtain ⟨e, all⟩ := ih rest
      exact ⟨congrArg (A :: ·) e, List.forall_mem_cons.2 ⟨⟨fun _ => h, by simp⟩, all⟩⟩
    | take s l =>
      obtain ⟨h, rest⟩ := hq _ _ _ ok
      obtain ⟨e, all⟩ := ih rest
      exact ⟨congrArg (A :: ·) e, List.forall_mem_cons.2 ⟨⟨by simp, fun _ e => Option.some.inj e ▸ h⟩, all⟩⟩

/-- Units that a run from `a` to `c` saves. -/
noncomputable def saves (C : FewestTables) (a c : Nat) : Nat := C.units (C.way a c + C.height c - C.height a)

theorem wayOf_eq (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) (r : C.Ref) :
    wayOf C (h.data b).r r = C.way b r.a := by
  simp only [wayOf, or_rec]
  simp only [sel_rec, Bool.or_eq_true, Nat.beq_eq, Nat.ble_eq, at_eq, h.spot_eq hb, ← r.spot_eq]
  rfl

theorem gainOf_eq (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) (r : C.Ref) :
    gainOf C (h.data b).r r = C.saves b r.a := by
  rw [gainOf, wayOf_eq h hb, h.spot_eq hb, ← r.spot_eq]; rfl

/-- After a run that ended at `c` in class `j`, no gap leads to `v`. -/
def Hides (C : FewestTables) (c j v : Nat) : Prop := (C.spot c).hide.testBit (C.kd * v + j) = true

/-- Node `h` belongs to group `g` of node `a`. -/
def Joins (C : FewestTables) (h a g : Nat) : Prop := (C.spot a).mem.testBit (C.kd * h + g) = true

/-- The class `j` after a fault from `a` to `c` hides only nodes to which the way is shorter without the fault. -/
def Alone (C : FewestTables) (a c j : Nat) : Prop := ∀ v < C.n + 2, C.Hides c j v → C.E v c + C.way a c ≤ C.E v a

/-- What is known about the choices of group `g` at node `a`. -/
structure GroupFacts (C : FewestTables) (a : Nat) (arms : List C.Arm) (g : Nat) (l : Choices) : Prop where
  all : (pairs arms l).map Prod.fst = arms
  drop : ∀ p ∈ pairs arms l, p.2 = none → p.1.to.a = C.n + 1 ∨
    g ≠ 0 ∧ ∀ h < C.n + 2, C.Joins h a g → C.E h a + C.way a p.1.to.a ≤ C.E h p.1.to.a
  goes : ∀ p ∈ pairs arms l, ∀ s, p.2 = some s →
    s.num < (C.spot p.1.to.a).J ∧ C.topOf a + C.saves a p.1.to.a < (C.spot p.1.to.a).len
  keep : ∀ p ∈ pairs arms l, ∀ s, p.2 = some s → C.Alone a p.1.to.a s.num ∨ g ≠ 0 ∧ p.1.to.a ≠ C.n ∧
    (∀ h < C.n + 2, C.Joins h a g → C.E h a + C.height a ≤ C.E h p.1.to.a + C.height p.1.to.a ∧ 0 < C.E h p.1.to.a) ∧
    ∀ v < C.n + 2, C.Hides p.1.to.a s.num v → C.E v p.1.to.a + C.way a p.1.to.a ≤ C.E v a ∨
      C.E v p.1.to.a + (if (C.base.link p.1.i).u = a then C.height p.1.to.a + 1 else C.height p.1.to.a) ≤
        C.E v a + C.height a ∧ 0 < C.E v a

theorem group_facts (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) (hf : a ≠ C.n) {g : Slot}
    (hg : g.num < (C.spot a).G) : C.GroupFacts a (h.data a).arms g.num ((h.data a).choices.at g) := by
  have hs := sizes_sound h.sizes
  have room := hs.room; have W_lt := hs.W_lt
  have arm := (arms_facts h ha).arm
  have ok := (h.parts ha).groups (by rw [h.data_eq ha, h.far_eq]; exact hf)
  simp only [groupsOk, and_rec, or_rec, Bool.and_eq_true] at ok
  obtain ⟨-, -, -, -, -, free, below⟩ := ok
  have below := below_sound below g (by rw [h.spot_eq ha]; exact hg)
  simp only [Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq] at below
  have big := below.2
  have col := (col_facts h ha).col
  have to_le : ∀ A ∈ (h.data a).arms, A.to.a ≤ C.n + 1 := fun A hA => (arm A hA).to_le h
  have e_le := (col_facts h ha).e_le
  have zero (j : Nat) : lane C.kd 0 j = 0 := by simp [lane]
  have level {c j v : Nat} (hv : v < C.n + 2) : C.Hides c j v ↔ C.Has (level' C (C.spot c).hide j) v := by
    rw [hs.has_level]; exact ⟨fun x => ⟨x, hv⟩, fun x => x.1⟩
  have goes {A : C.Arm} {s : Slot} (ok : goesOk C (h.data a).r A s = true) :
      s.num < (C.spot A.to.a).J ∧ C.topOf a + C.saves a A.to.a < (C.spot A.to.a).len := by
    simp only [goesOk, and_rec, Bool.and_eq_true, Nat.blt_eq, topAt_eq h ha, gainOf_eq h ha, ← A.to.spot_eq] at ok
    exact ok
  have above {A : C.Arm} (hA : A ∈ (h.data a).arms) {v : Nat} :
      C.Has (without' C (h.data a).r A) v ↔ v < C.n + 2 ∧ C.E v A.to.a + C.way a A.to.a ≤ C.E v a := by
    have := way_le hs h ha (to_le A hA)
    rw [without', wayOf_eq h ha, h.spot_eq ha, ← A.to.spot_eq,
      hs.has_above (col_facts h (to_le A hA)).col col (by omega) (by omega)]
    exact Iff.rfl
  have alone {A : C.Arm} (hA : A ∈ (h.data a).arms) {s : Slot} (ok : aloneOk C (h.data a).r A s = true) :
      C.Alone a A.to.a s.num := fun v hv hide => by
    rw [aloneOk, ← A.to.spot_eq] at ok
    exact ((above hA).1 (within_sound ok ((level hv).1 hide))).2
  have mem_of {x : C.Arm × Option Slot} {l : Choices} (e : (pairs (h.data a).arms l).map Prod.fst = (h.data a).arms)
      (hx : x ∈ pairs (h.data a).arms l) : x.1 ∈ (h.data a).arms := e ▸ List.mem_map.2 ⟨x, hx, rfl⟩
  rcases Nat.eq_zero_or_pos g.num with e | pos
  · obtain rfl : g = .s0 := by rw [← of_num g, e]; rfl
    have ok := choices_sound (P := fun A => A.to.a = C.n + 1)
      (Q := fun A s => goesOk C (h.data a).r A s = true ∧ aloneOk C (h.data a).r A s = true)
      (p := fun A b => @Bool.rec (fun _ => Bool) false b (Nat.beq A.to.a near.a))
      (q := fun A s b => @Bool.rec (fun _ => Bool) false (@Bool.rec (fun _ => Bool) false b (aloneOk C (h.data a).r A s))
        (goesOk C (h.data a).r A s))
      (fun A b => by simp [and_rec, h.near_eq]) (fun A s b => by simp only [and_rec, Bool.and_eq_true]; exact fun x => ⟨⟨x.1, x.2.1⟩, x.2.2⟩)
      free
    refine ⟨ok.1, fun p hp e => .inl ((ok.2 p hp).1 e), fun p hp s e => goes ((ok.2 p hp).2 s e).1,
      fun p hp s e => .inl (alone (mem_of ok.1 hp) ((ok.2 p hp).2 s e).2)⟩
  · have ok := choices_sound (P := fun A => A.to.a = C.n + 1 ∨
        within (level' C (h.data a).r.s.mem g.num) (without C (h.data a).r A) = true)
      (Q := fun A s => goesOk C (h.data a).r A s = true ∧
        backOk C far (h.data a).r (level' C (h.data a).r.s.mem g.num) A s = true)
      (p := fun A b => @Bool.rec (fun _ => Bool) false b (@Bool.rec (fun _ => Bool)
        (within (level' C (h.data a).r.s.mem g.num) (without C (h.data a).r A)) true (Nat.beq A.to.a near.a)))
      (q := fun A s b => @Bool.rec (fun _ => Bool) false (@Bool.rec (fun _ => Bool) false b
        (backOk C far (h.data a).r (level' C (h.data a).r.s.mem g.num) A s)) (goesOk C (h.data a).r A s))
      (fun A b => by simp [and_rec, or_rec, h.near_eq])
      (fun A s b => by simp only [and_rec, Bool.and_eq_true]; exact fun x => ⟨⟨x.1, x.2.1⟩, x.2.2⟩)
      (big.2.resolve_left (by omega))
    have joins {x : Nat} (hx : x < C.n + 2) : C.Joins x a g.num ↔ C.Has (level' C (h.data a).r.s.mem g.num) x := by
      rw [h.spot_eq ha, hs.has_level]; exact ⟨fun y => ⟨y, hx⟩, fun y => y.1⟩
    refine ⟨ok.1, fun p hp e => ((ok.2 p hp).1 e).imp id fun w => ⟨by omega, fun x hx join => ?_⟩,
      fun p hp s e => goes ((ok.2 p hp).2 s e).1, fun p hp s e => ?_⟩
    · have hA := mem_of ok.1 hp
      have := way_le hs h ha (to_le _ hA)
      have := within_sound w ((joins hx).1 join)
      rw [without, wayOf_eq h ha, h.spot_eq ha, ← p.1.to.spot_eq,
        hs.has_above col (col_facts h (to_le _ hA)).col (by omega) (by omega)] at this
      exact this.2
    · have hA := mem_of ok.1 hp
      have back := ((ok.2 p hp).2 s e).2
      simp only [backOk, and_rec, or_rec] at back
      simp only [sel_rec, Bool.or_eq_true, Bool.and_eq_true, Nat.beq_eq, h.far_eq] at back
      rcases back with one | ⟨turned, back⟩
      · exact .inl (alone hA one)
      split at back
      · cases back
      rename_i ne
      have colA := (col_facts h (to_le _ hA)).col
      have eA := (col_facts h (to_le _ hA)).e_le
      refine .inr ⟨by omega, ne, fun x hx join => ?_, fun v hv hide => ?_⟩
      · have := within_sound turned ((joins hx).1 join)
        rw [FewestTables.turned, has_land, h.spot_eq ha, ← p.1.to.spot_eq, hs.has_above col colA (by omega) (by omega),
          FewestTables.seen, hs.has_above Sizes.col_zero colA (by omega) (by omega), zero] at this
        exact ⟨this.1.2, this.2.2⟩
      · rw [← p.1.to.spot_eq] at back
        have := within_sound back ((level hv).1 hide)
        rw [has_lor, above hA] at this
        refine this.imp (fun x => x.2) fun x => ?_
        rw [turned', has_land, h.spot_eq ha, ← p.1.to.spot_eq, h.data_eq ha, ← p.1.link_eq, sel_rec,
          hs.has_above colA col (by split <;> omega) (by omega),
          FewestTables.seen, hs.has_above Sizes.col_zero col (by omega) (by omega), zero] at x
        simp only [Nat.beq_eq] at x
        exact ⟨x.1.2, x.2.2⟩

end LerProof.FewestTables
