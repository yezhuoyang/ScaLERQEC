import DecoderProof.First
import DecoderProof.Levels
/-!
# Which of the smallest sets the search returns: the first one in its order

What each turn of the search does to its invariants.  At level `j` the edges `e[j + 1], …, e[m]` are chosen, and `v[a]` is the first detector that was lit when
`e[a]` was chosen.  All edges there below `nx[a]` have been tried.  A set `T` is still to come (`Comes`) if at some level the edges above are those of `T` with the
smallest numbers, and no edge of `T` has been tried there.  At the end this says that the set that has been found comes before `T` (`before`).
-/
namespace DecoderProof.IR.Named.Order
open Table BitRows Eliminate Levels

variable {B : Board} {x t s : Nat → Bool} {e v v' nx : Nat → Nat} {C T : Choice} {a b c d h i j k m p u w J S : Nat}

/-- `v` is the first detector that is lit in `s`. -/
def Lit (B : Board) (s : Nat → Bool) (v : Nat) : Prop := (v < B.detectors ∧ s v = true) ∧ ∀ d, d < v → s d = false

theorem Lit.unique {v' w : Nat} (one : Lit B s v') (two : Lit B s w) : v' = w := by
  rcases Nat.lt_trichotomy v' w with l | l | l
  · have := two.2 _ l; rw [one.1.2] at this; cases this
  · exact l
  · have := one.2 _ l; rw [two.1.2] at this; cases this

/-! ## What is lit at a level -/

/-- What is left of `s` at the detector `d`, if the edges above level `a` have flipped it. -/
abbrev leftAt (B : Board) (s : Nat → Bool) (e : Nat → Nat) (k m a d : Nat) : Nat :=
  (s d).toNat ^^^ xorAll (between 0 k) fun c => (if a < c then 1 else 0) * (if c < m + 1 then 1 else 0) * xorAll (B.near d) fun i => if i = e c then 1 else 0

/-- At each level where an edge has been tried, `v` is the first detector that is lit there. -/
abbrev Firsts (B : Board) (s : Nat → Bool) (e v nx : Nat → Nat) (k j m : Nat) : Prop :=
  ∀ b, b < k → j ≤ b → b ≤ m → nx b = 0 ∨ (v b < B.detectors ∧ leftAt B s e k m b (v b) = 1) ∧ ∀ d, d < B.detectors → d < v b → leftAt B s e k m b d = 0

/-- Each chosen edge is at the detector of its level, and all edges up to it have been tried. -/
abbrev Stacked (B : Board) (e v nx : Nat → Nat) (k j m : Nat) : Prop := 
  ∀ b, b < k → j < b → b ≤ m → (v b < B.detectors ∧ ∃ i, i ∈ B.near (v b) ∧ i = e b) ∧ nx b = e b + 1

theorem at_level (stacked : Stacked B e v nx k j m) (hb : b < k) (gt : j < b) (le : b ≤ m) : e b ∈ B.near (v b) ∧ nx b = e b + 1 := by
  obtain ⟨⟨_, _, mem, rfl⟩, up⟩ := stacked b hb gt le
  exact ⟨mem, up⟩

/-- The edge `h` is not chosen above level `a`. -/
abbrev New (e : Nat → Nat) (k a m h : Nat) : Prop := ∀ b, b < k → a < b → b ≤ m → ¬e b = h

/-- **`T` is still to come.**  At some level the edges above are those of `T` with the smallest numbers, and no edge of `T` has been tried there. -/
abbrev Comes (B : Board) (T : Choice) (e v nx : Nat → Nat) (k j m : Nat) : Prop :=
  ∃ a, a < k ∧ ((j ≤ a ∧ a ≤ m) ∧ ∀ b, b < k → a < b → b ≤ m → (e b < B.graph.length ∧ T (e b) = true) ∧ ∀ h, h ∈ B.near (v b) → T h = true → New e k b m h → e b ≤ h) ∧
    ∀ h, h ∈ B.near (v a) → T h = true → New e k a m h → nx a ≤ h

/-- The same as the program says it, where each place has to exist. -/
abbrev Said (B : Board) (T : Choice) (e v nx : Nat → Nat) (k j m : Nat) : Prop :=
  ∃ a, a < k ∧ ((j ≤ a ∧ a ≤ m) ∧ ∀ b, b < k → a < b → b ≤ m → ((v b < B.detectors ∧ e b < B.graph.length) ∧ T (e b) = true) ∧
    ∀ h, h ∈ B.near (v b) → T h = true → New e k b m h → e b ≤ h) ∧ (nx a = 0 ∨ v a < B.detectors ∧ ∀ h, h ∈ B.near (v a) → T h = true → New e k a m h → nx a ≤ h)

theorem comes_of (said : Said B T e v nx k j m) : Comes B T e v nx k j m := by
  obtain ⟨a, ha, ⟨le, above⟩, some⟩ := said
  refine ⟨a, ha, ⟨le, fun b hb gt le => ⟨⟨(above b hb gt le).1.1.2, (above b hb gt le).1.2⟩, (above b hb gt le).2⟩⟩, ?_⟩
  rcases some with zero | some
  · exact fun h _ _ _ => by omega
  · exact some.2
theorem said_of (stacked : Stacked B e v nx k j m) (firsts : Firsts B s e v nx k j m) (come : Comes B T e v nx k j m) : Said B T e v nx k j m := by
  obtain ⟨a, ha, ⟨le, above⟩, some⟩ := come
  refine ⟨a, ha, ⟨le, fun b hb gt le' => ⟨⟨⟨(stacked b hb (by omega) le').1.1, (above b hb gt le').1.1⟩, (above b hb gt le').1.2⟩, (above b hb gt le').2⟩⟩, ?_⟩
  exact (firsts a ha le.1 le.2).imp_right fun is => ⟨is.1.1, some⟩

theorem one_le (d : Nat) : (xorAll (B.near d) fun i => if i = h then 1 else 0) < 2 ^ 1 := xorAll_lt fun i _ => by split <;> decide

theorem left_small (d : Nat) : leftAt B s e k m a d < 2 ^ 1 := by
  refine Nat.xor_lt_two_pow (by cases s d <;> decide) (xorAll_lt fun c _ => ?_)
  by_cases l : a < c <;> by_cases r : c < m + 1 <;> simp only [l, r, if_true, if_false, Nat.zero_mul, Nat.one_mul, Nat.mul_zero] <;> first | exact one_le d | decide

theorem near_mem [B.Good] {d : Nat} : (xorAll (B.near d) fun i => if i = h then 1 else 0) = if h ∈ B.near d then 1 else 0 :=
  xorAll_one (Board.nodup_near d)

/-- One level down, the edge of the level has flipped its checks. -/
theorem left_down [B.Good] (hk : a + 1 < k) (hm : a + 1 ≤ m) (d : Nat) :
    leftAt B s e k m a d = leftAt B s e k m (a + 1) d ^^^ if e (a + 1) ∈ B.near d then 1 else 0 := by
  unfold leftAt
  rw [Nat.xor_assoc, xorAll_change (nodup_between 0 k) (e := a + 1) (f := fun c => (if a + 1 < c then 1 else 0) * (if c < m + 1 then 1 else 0) *
    xorAll (B.near d) fun i => if i = e c then 1 else 0) fun c _ ne => ?_]
  · rw [if_pos (mem_between.2 ⟨Nat.zero_le _, hk⟩), if_neg (Nat.lt_irrefl _), if_pos (Nat.lt_succ_self a), if_pos (Nat.lt_succ_of_le hm), near_mem]
    simp
  · have is : a < c ↔ a + 1 < c := by omega
    simp only [is]

/-- What the levels above `a` say does not depend on `e` at `a` and below. -/
theorem left_same {e' : Nat → Nat} (same : ∀ c, a < c → e' c = e c) (d : Nat) : leftAt B s e' k m a d = leftAt B s e k m a d := by
  unfold leftAt
  congr 1
  refine xorAll_congr fun c _ => ?_
  by_cases l : a < c
  · rw [same c l]
  · simp only [if_neg l, Nat.zero_mul]

/-- What the edges on the stack flip is what the set of these edges flips. -/
theorem stack_flips (list : Listed x e B.graph.length k j m) (apart : Apart x e B.graph.length k j m) (d : Nat) : (xorAll (B.near d) fun i => (x i).toNat) =
    xorAll (between 0 k) fun c => (if j < c then 1 else 0) * (if c < m + 1 then 1 else 0) * xorAll (B.near d) fun i => if i = e c then 1 else 0 := by
  rw [show (xorAll (between 0 k) fun c => (if j < c then 1 else 0) * (if c < m + 1 then 1 else 0) * xorAll (B.near d) fun i => if i = e c then 1 else 0) =
    xorAll (between 0 k) fun c => xorAll (B.near d) fun i => (if j < c then 1 else 0) * (if c < m + 1 then 1 else 0) * if i = e c then 1 else 0 from
      xorAll_congr fun c _ => by
        by_cases l : j < c <;> by_cases r : c < m + 1 <;> simp only [l, r, if_true, if_false, Nat.zero_mul, Nat.one_mul, Nat.mul_zero, xorAll_nothing], xorAll_swap]
  refine xorAll_congr fun i mem => ?_
  have hi := (Board.mem_near.1 mem).1
  cases one : x i with
  | false =>
    refine (xorAll_zero fun c hc => ?_).symm
    by_cases l : j < c
    · by_cases r : c < m + 1
      · rw [if_neg (c := i = e c), Nat.mul_zero]
        intro is
        have := (apart c (mem_between.1 hc).2 l (by omega)).1.2
        rw [← is, one] at this; cases this
      · rw [if_neg r, Nat.mul_zero, Nat.zero_mul]
    · rw [if_neg l, Nat.zero_mul, Nat.zero_mul]
  | true =>
    obtain ⟨a, ha, ⟨gt, le⟩, is⟩ := list i hi one
    rw [xorAll_congr (g := fun c => if c = a then 1 else 0) fun c hc => ?_, xorAll_one (nodup_between 0 k), if_pos (mem_between.2 ⟨Nat.zero_le _, ha⟩)]
    · rfl
    · show _ = if c = a then 1 else 0
      by_cases l : c = a
      · subst l; rw [if_pos gt, if_pos (by omega), if_pos is.symm, if_pos rfl]
      · rw [if_neg l]
        by_cases l' : j < c
        · by_cases r : c < m + 1
          · rw [if_neg (c := i = e c), Nat.mul_zero]
            intro same
            rcases Nat.lt_or_gt_of_ne l with o | o
            · exact (apart a ha gt le).2 c o l' (by rw [is, same])
            · exact (apart c (mem_between.1 hc).2 l' (by omega)).2 a o gt (by rw [is, same])
          · rw [if_neg r, Nat.mul_zero, Nat.zero_mul]
        · rw [if_neg l', Nat.zero_mul, Nat.zero_mul]

/-- **What the program has in `t`** is what is left at its level. -/
theorem left_now (left : ∀ d, d < B.detectors → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat)
    (list : Listed x e B.graph.length k j m) (apart : Apart x e B.graph.length k j m) (hd : d < B.detectors) : (t d).toNat = leftAt B s e k m j d := by
  rw [left d hd, stack_flips list apart d]

/-! ## One turn -/

/-- The first detector that is lit now is the one of the level, if an edge has been tried there. -/
theorem same_check (firsts : Firsts B s e v nx k j m) (now : ∀ d, d < B.detectors → (t d).toNat = leftAt B s e k m j d) (lit : Lit B t w) (jk : j < k) (jm : j ≤ m)
    (some : ¬nx j = 0) : w = v j := by
  rcases firsts j jk (Nat.le_refl j) jm with zero | ⟨⟨low, one⟩, before⟩
  · exact absurd zero some
  · refine lit.unique ⟨⟨low, ?_⟩, fun d lt => ?_⟩
    · have := now _ low; rw [one] at this; cases h : t (v j) <;> simp [h] at this ⊢
    · have := now d (by omega); rw [before d (by omega) lt] at this; cases h : t d <;> simp [h] at this ⊢

/-- **Either `T` comes at a level above, or it goes on here**: the edges above are in `T`, and it has an edge at the first detector that is lit.  None of its edges there
has been tried. -/
theorem now_or_above [B.Good] (come : Comes B T e v nx k j m) (firsts : Firsts B s e v nx k j m) (list : Listed x e B.graph.length k j m)
    (apart : Apart x e B.graph.length k j m) (left : ∀ d, d < B.detectors → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat)
    (happened : Happened B s T) (lit : Lit B t w) (jk : j < k) (jm : j ≤ m) :
    Comes B T e v nx k (j + 1) m ∨ (Comes B T e v nx k j m ∧ Above T e B.graph.length k j m ∧
      (∀ b, b < k → j < b → b ≤ m → ∀ h, h ∈ B.near (v b) → T h = true → New e k b m h → e b ≤ h) ∧ (∃ h, h ∈ B.near w ∧ nx j ≤ h ∧ T h = true ∧ x h = false) ∧
      ∀ h, h ∈ B.near w → T h = true → x h = false → nx j ≤ h) := by
  have come' := come
  obtain ⟨a, ha, ⟨⟨ge, le⟩, above⟩, some⟩ := come
  rcases Nat.lt_or_eq_of_le ge with l | rfl
  · exact .inl ⟨a, ha, ⟨⟨l, le⟩, above⟩, some⟩
  have inT : Above T e B.graph.length k j m := fun b hb gt le => (above b hb gt le).1
  have all : ∀ h, h ∈ B.near w → T h = true → x h = false → nx j ≤ h := fun h mem yes no => by
    by_cases zero : nx j = 0
    · omega
    · refine some h (same_check firsts (fun d hd => left_now left list apart hd) lit jk jm zero ▸ mem) yes fun b hb gt le is => ?_
      have := (apart b hb gt le).1.2
      rw [is, no] at this; cases this
  refine .inr ⟨come', inT, fun b hb gt le => (above b hb gt le).2, ?_, all⟩
  apply Classical.byContradiction
  intro no
  have same : ∀ i ∈ B.near w, (T i).toNat = (x i).toNat := fun i mem => by
    cases l : x i with
    | true => rw [Levels.inside list inT (Board.mem_near.1 mem).1 l]
    | false => cases o : T i with
      | false => rfl
      | true => exact absurd ⟨i, mem, all i mem o l, o, l⟩ no
  have now := left w lit.1.1
  rw [happened w lit.1.1, xorAll_congr same, Nat.xor_self, lit.1.2] at now
  cases now

/-- **An edge `p` is put in at level `j + 1`**, and no edge of `T` there comes before it. -/
theorem push [B.Good] (above : Above T e B.graph.length k (j + 1) m) (small : ∀ b, b < k → j + 1 < b → b ≤ m → ∀ h, h ∈ B.near (v b) → T h = true → New e k b m h → e b ≤ h)
    (list : Listed x e B.graph.length k (j + 1) m) (jk : j + 1 < k) (jm : j + 1 ≤ m) (mem : p ∈ B.near w)
    (first : ∀ h, h ∈ B.near w → T h = true → x h = false → p ≤ h) :
    Comes B T (fun a => if a = j + 1 then p else e a) (fun a => if a = j + 1 then w else v a) (fun a => if a = j then 0 else if a = j + 1 then p + 1 else nx a) k j m := by
  have here : ∀ h, h ∈ B.near w → T h = true → New e k (j + 1) m h → p ≤ h := fun h near yes new => first h near yes (by
    cases o : x h with
    | false => rfl
    | true => obtain ⟨b, hb, ⟨gt, le⟩, is⟩ := list h (Board.mem_near.1 near).1 o; exact absurd is (new b hb gt le))
  have later : ∀ b, b < k → j + 1 < b → b ≤ m → ((if b = j + 1 then p else e b) < B.graph.length ∧ T (if b = j + 1 then p else e b) = true) ∧
      ∀ h, h ∈ B.near (if b = j + 1 then w else v b) → T h = true → New (fun a => if a = j + 1 then p else e a) k b m h → (if b = j + 1 then p else e b) ≤ h := fun b hb gt le => by
    rw [if_neg (by omega), if_neg (by omega)]
    refine ⟨above b hb gt le, fun h near yes new => small b hb gt le h near yes fun c hc gt' le' => ?_⟩
    have := new c hc gt' le'
    dsimp only at this
    rwa [if_neg (by omega)] at this
  cases yes : T p with
  | true =>
    refine ⟨j, by omega, ⟨⟨Nat.le_refl j, by omega⟩, fun b hb gt le => ?_⟩, fun h _ _ _ => by dsimp only; rw [if_pos rfl]; exact Nat.zero_le h⟩
    by_cases o : b = j + 1
    · subst o
      dsimp only
      rw [if_pos rfl, if_pos rfl]
      refine ⟨⟨(Board.mem_near.1 mem).1, yes⟩, fun h near yes new => here h near yes fun c hc gt' le' => ?_⟩
      have := new c hc gt' le'
      dsimp only at this
      rwa [if_neg (by omega)] at this
    · exact later b hb (by omega) le
  | false =>
    refine ⟨j + 1, jk, ⟨⟨by omega, jm⟩, later⟩, fun h near yes' new => ?_⟩
    dsimp only at near new ⊢
    rw [if_pos rfl] at near
    rw [if_neg (by omega), if_pos rfl]
    have le := here h near yes' fun c hc gt' le' => by have := new c hc gt' le'; dsimp only at this; rwa [if_neg (by omega)] at this
    rcases Nat.lt_or_eq_of_le le with l | rfl
    · exact l
    · rw [yes] at yes'; cases yes'

/-- `T` comes at a level above: what is written at this level and below does not matter. -/
theorem push_above {e' v' nx' : Nat → Nat} (come : Comes B T e v nx k (j + 2) m) (same : ∀ a, j + 1 < a → e' a = e a ∧ v' a = v a ∧ nx' a = nx a) :
    Comes B T e' v' nx' k j m := by
  obtain ⟨a, ha, ⟨⟨ge, le⟩, above⟩, some⟩ := come
  have new : ∀ {b h}, j + 1 < b → New e' k b m h → New e k b m h := fun gt n c hc gt' le' => by rw [← (same c (by omega)).1]; exact n c hc gt' le'
  refine ⟨a, ha, ⟨⟨by omega, le⟩, fun b hb gt le => ?_⟩, fun h mem yes n => ?_⟩
  · have ⟨is, is', _⟩ := same b (by omega)
    rw [is, is']
    exact ⟨(above b hb gt le).1, fun h mem yes n => (above b hb gt le).2 h mem yes (new (by omega) n)⟩
  · have ⟨_, is, is'⟩ := same a (by omega)
    rw [is'] ; rw [is] at mem
    exact some h mem yes (new (by omega) n)

/-- The detectors of the levels, after an edge is put in at the first detector that is lit. -/
theorem push_firsts [B.Good] (firsts : Firsts B s e v nx k (j + 1) m) (now : ∀ d, d < B.detectors → (t d).toNat = leftAt B s e k m (j + 1) d) (lit : Lit B t w)
    (jm : j + 1 ≤ m) : Firsts B s (fun a => if a = j + 1 then p else e a) (fun a => if a = j + 1 then w else v a) (fun a => if a = j then 0 else if a = j + 1 then p + 1 else nx a) k j m := by
  intro b hb ge le
  by_cases o : b = j
  · exact .inl (if_pos o)
  have is : ∀ d, leftAt B s (fun a => if a = j + 1 then p else e a) k m b d = leftAt B s e k m b d := left_same fun c gt => if_neg (by omega)
  simp only [is, if_neg o]
  by_cases l : b = j + 1
  · subst l
    simp only [if_true]
    refine .inr ⟨⟨lit.1.1, ?_⟩, fun d hd lt => ?_⟩
    · rw [← now w lit.1.1, lit.1.2]; rfl
    · rw [← now d hd, lit.2 d lt]; rfl
  · simp only [if_neg l]
    exact firsts b hb (by omega) le

theorem push_stacked (stacked : Stacked B e v nx k (j + 1) m) (mem : p ∈ B.near w) (hw : w < B.detectors) :
    Stacked B (fun a => if a = j + 1 then p else e a) (fun a => if a = j + 1 then w else v a) (fun a => if a = j then 0 else if a = j + 1 then p + 1 else nx a) k j m := by
  intro b hb gt le
  have l : ¬b = j := by omega
  by_cases o : b = j + 1
  · simp only [if_neg l, if_pos o]; exact ⟨⟨hw, p, mem, rfl⟩, trivial⟩
  · simp only [if_neg l, if_neg o]; exact stacked b hb (by omega) le

/-! ## At the end -/

/-- The set without the edges above level `a`. -/
def rest (T : Choice) (e : Nat → Nat) (k m : Nat) (a : Nat) : Choice := fun i => T i && !decide (∃ c, c < k ∧ a < c ∧ c ≤ m ∧ e c = i)

theorem rest_new : rest T e k m a i = true ↔ T i = true ∧ New e k a m i := by
  simp only [rest, Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not]
  exact and_congr_right fun _ => ⟨fun h c hc gt le is => h ⟨c, hc, gt, le, is⟩, fun h ⟨c, hc, gt, le, is⟩ => h c hc gt le is⟩

/-- What is lit at level `a`. -/
def lits (B : Board) (s : Nat → Bool) (e : Nat → Nat) (k m a : Nat) : Nat → Bool := fun d => decide (leftAt B s e k m a d = 1)

theorem near_of (mem : d ∈ B.graph.ends h) : h ∈ B.near d := by
  refine Board.mem_near.2 ⟨Nat.lt_of_not_le fun le => ?_, mem⟩
  unfold Graph.ends at mem; rw [List.getElem?_eq_none le] at mem; cases mem

theorem lits_down [good : B.Good] (is : ∀ d, d < B.detectors → S.testBit d = lits B s e k m (a + 1) d) (hk : a + 1 < k) (hm : a + 1 ≤ m) (d : Nat) (hd : d < B.detectors) :
    (S ^^^ DecoderProof.flips (B.graph.ends (e (a + 1)))).testBit d = lits B s e k m a d := by
  have same : e (a + 1) ∈ B.near d ↔ d ∈ B.graph.ends (e (a + 1)) := ⟨fun h => (Board.mem_near.1 h).2, near_of⟩
  rw [Nat.testBit_xor, is d hd, Table.flips_bit (show (B.graph.ends (e (a + 1))).Nodup from good.nodup_ends _)]
  unfold lits
  rw [left_down hk hm]
  have := left_small (B := B) (s := s) (e := e) (k := k) (m := m) (a := a + 1) d
  generalize leftAt B s e k m (a + 1) d = l at *
  have : l = 0 ∨ l = 1 := by omega
  by_cases o : d ∈ B.graph.ends (e (a + 1)) <;> rcases this with rfl | rfl <;> simp [same, o]

theorem rest_down (hk : a + 1 < k) (hm : a + 1 ≤ m) : DecoderProof.put (rest T e k m (a + 1)) (e (a + 1)) false = rest T e k m a := by
  funext i
  rw [Bool.eq_iff_iff, rest_new]
  unfold DecoderProof.put
  by_cases o : i = e (a + 1)
  · rw [if_pos o]
    exact ⟨(nomatch ·), fun ⟨_, n⟩ => absurd o.symm (n (a + 1) hk (Nat.lt_succ_self a) hm)⟩
  · rw [if_neg o, rest_new]
    refine and_congr_right fun _ => ⟨fun n c hc gt le => ?_, fun n c hc gt le => n c hc (by omega) le⟩
    by_cases l : c = a + 1
    · rw [l]; exact fun is => o is.symm
    · exact n c hc (by omega) le

theorem rest_top (i : Nat) : rest T e k m m i = T i := by
  rw [Bool.eq_iff_iff, rest_new]
  exact ⟨fun h => h.1, fun h => ⟨h, fun _ _ gt le => by omega⟩⟩

theorem lits_top : lits B s e k m m = s := by
  funext d
  unfold lits leftAt
  rw [xorAll_zero fun c _ => ?_]
  · cases s d <;> simp
  · by_cases l : m < c
    · rw [if_neg (c := c < m + 1) (by omega), Nat.mul_zero, Nat.zero_mul]
    · rw [if_neg l, Nat.zero_mul, Nat.zero_mul]

theorem least_of {P : Nat → Prop} (some : ∃ n, P n) : ∃ n, P n ∧ ∀ i, P i → n ≤ i := by
  obtain ⟨n, h⟩ := some
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases l : ∃ i, i < n ∧ P i
    · obtain ⟨i, lt, hi⟩ := l; exact ih i lt hi
    · exact ⟨n, h, fun i hi => Nat.le_of_not_lt fun lt => l ⟨i, lt, hi⟩⟩

theorem lits_first (firsts : Firsts B s e v nx k 0 m) (stacked : Stacked B e v' nx k 0 m) (hb : b < k) (pos : 0 < b) (le : b ≤ m) : Lit B (lits B s e k m b) (v b) := by
  rcases firsts b hb (Nat.zero_le b) le with zero | ⟨⟨low, one⟩, before⟩
  · have := (at_level stacked hb pos le).2; omega
  · exact ⟨⟨low, decide_eq_true one⟩, fun d lt => decide_eq_false (by rw [before d (Nat.lt_trans lt low) lt]; decide)⟩

theorem takes (lit : Lit B s w) (is : ∀ d, d < B.detectors → S.testBit d = s d) (mem : a ∈ B.near w) (yes : C a = true) (least : ∀ i, i ∈ B.near w → C i = true → a ≤ i) :
    B.graph.Takes S C w a :=
  ⟨(is w lit.1.1).trans lit.1.2, fun i lt => (is i (Nat.lt_trans lt lit.1.1)).trans (lit.2 i lt), ⟨yes, (Board.mem_near.1 mem).2⟩, fun i yes mem => least i (near_of mem) yes⟩

/-- **The set that has been found comes before `T`**, for each `T` with this syndrome that is still to come and has as many edges. -/
theorem before [good : B.Good] (list : Listed x e B.graph.length k 0 m) (apart : Apart x e B.graph.length k 0 m) (stacked : Stacked B e v nx k 0 m)
    (firsts : Firsts B s e v nx k 0 m) (mk : m < k) (firsts' : Firsts B s e v' nx k 0 m) (own : Comes B x e v' nx k 0 m) (come : Comes B T e v nx k 0 m)
    (same : (∀ i, i < B.graph.length → x i = true → T i = true) → ∀ i, i < B.graph.length → x i = T i) (happened : Happened B s T) (is : ∀ d, d < B.detectors → S.testBit d = s d) :
    B.graph.Before S x T := by
  have lit : ∀ b, b < k → 0 < b → b ≤ m → Lit B (lits B s e k m b) (v b) := fun b hb pos le => lits_first firsts stacked hb pos le
  have one : ∀ b, b < k → 0 < b → b ≤ m → v' b = v b := fun b hb pos le => (lits_first firsts' stacked hb pos le).unique (lit b hb pos le)
  -- the edges of the set itself are taken in the order of their numbers
  have least : ∀ b, b < k → 0 < b → b ≤ m → ∀ h, h ∈ B.near (v b) → x h = true → New e k b m h → e b ≤ h := by
    obtain ⟨a, ha, ⟨⟨_, le⟩, above⟩, some⟩ := own
    rcases Nat.eq_zero_or_pos a with rfl | pos
    · exact fun b hb gt le h mem => (above b hb gt le).2 h (one b hb gt le ▸ mem)
    · have ⟨mem, is⟩ := at_level stacked ha pos le
      have := some (e a) (one a ha pos le ▸ mem) (apart a ha pos le).1.2 fun b hb gt le => fun is => (apart b hb (by omega) le).2 a gt pos is.symm
      omega
  have smallest : ∀ b, b < k → 0 < b → b ≤ m → ∀ S : Nat, (∀ d, d < B.detectors → S.testBit d = lits B s e k m b d) → B.graph.Takes S (rest x e k m b) (v b) (e b) :=
    fun b hb pos le S is => takes (lit b hb pos le) is (at_level stacked hb pos le).1
      (rest_new.2 ⟨(apart b hb pos le).1.2, fun c hc gt le' is => (apart c hc (by omega) le').2 b gt pos is.symm⟩)
      fun h mem yes => least b hb pos le h mem (rest_new.1 yes).1 (rest_new.1 yes).2
  obtain ⟨a, ha, ⟨⟨_, le⟩, above⟩, some⟩ := come
  -- from the level where `T` comes up to the first one
  have up : ∀ n, a + n ≤ m → ∀ S : Nat, (∀ d, d < B.detectors → S.testBit d = lits B s e k m (a + n) d) → B.graph.Before S (rest x e k m (a + n)) (rest T e k m (a + n)) := by
    intro n
    induction n with
    | succ n ih =>
      intro hn S is
      have hb : a + (n + 1) < k := by omega
      have pos : 0 < a + (n + 1) := by omega
      refine .next (smallest _ hb pos hn S is) (takes (lit _ hb pos hn) is (at_level stacked hb pos hn).1 (rest_new.2 ⟨(above _ hb (by omega) hn).1.2,
        fun c hc gt le' is => (apart c hc (by omega) le').2 _ gt pos is.symm⟩) fun h mem yes => (above _ hb (by omega) hn).2 h mem (rest_new.1 yes).1 (rest_new.1 yes).2) ?_
      rw [show a + (n + 1) = a + n + 1 from rfl, rest_down (a := a + n) hb hn, rest_down (a := a + n) hb hn]
      exact ih (by omega) _ (lits_down (a := a + n) is hb hn)
    | zero =>
      intro _ S is
      rw [Nat.add_zero] at is ⊢
      rcases Nat.eq_zero_or_pos a with rfl | pos
      · -- all edges are in `T`, and there are as many
        have all := same fun i hi one => by obtain ⟨b, hb, ⟨gt, le⟩, is⟩ := list i hi one; rw [← is]; exact (above b hb gt le).1.2
        refine .same fun i hi => ?_
        unfold rest
        rw [all i hi]
      · -- `T` has another edge at the detector of this level, and it comes later
        have ⟨⟨low, one⟩, _⟩ := lit a ha pos le
        have some' : ∃ h, h ∈ B.near (v a) ∧ rest T e k m a h = true := by
          apply Classical.byContradiction
          intro no
          let U : Choice := fun i => decide (∃ c, c < k ∧ (a < c ∧ c ≤ m) ∧ e c = i)
          have flips := stack_flips (B := B) (x := U) (e := e) (k := k) (j := a) (m := m) (fun i _ is => of_decide_eq_true is)
            (fun b hb gt le => ⟨⟨(above b hb gt le).1.1, decide_eq_true ⟨b, hb, ⟨gt, le⟩, rfl⟩⟩, fun c lt gt' => (apart b hb (by omega) le).2 c lt (by omega)⟩) (v a)
          have odd : leftAt B s e k m a (v a) = 1 := of_decide_eq_true one
          unfold leftAt at odd
          rw [← flips, happened _ low, xorAll_congr (g := fun i => (U i).toNat) fun i mem => ?_, Nat.xor_self] at odd
          · cases odd
          · congr 1
            rw [Bool.eq_iff_iff]
            refine ⟨fun yes => ?_, fun is => ?_⟩
            · refine Classical.byContradiction fun out => no ⟨i, mem, rest_new.2 ⟨yes, fun c hc gt le is => out (decide_eq_true ⟨c, hc, ⟨gt, le⟩, is⟩)⟩⟩
            · obtain ⟨c, hc, ⟨gt, le⟩, is⟩ := of_decide_eq_true is
              rw [← is]; exact (above c hc gt le).1.2
        obtain ⟨h, ⟨mem, yes⟩, first⟩ := least_of some'
        have gt := some h mem (rest_new.1 yes).1 (rest_new.1 yes).2
        rw [(at_level stacked ha pos le).2] at gt
        exact .less (smallest a ha pos le S is) (takes (lit a ha pos le) is mem yes fun i mem yes => first i ⟨mem, yes⟩) gt
  have top := up (m - a) (by omega) S (by rw [show a + (m - a) = m by omega, lits_top]; exact is)
  rw [show a + (m - a) = m by omega] at top
  have is : ∀ T : Choice, rest T e k m m = T := fun T => funext rest_top
  rwa [is, is] at top

/-- A set with as many edges, and with all edges of the other one, is the same set. -/
theorem same_set (sub : ∀ i, i < d → x i = true → T i = true) (size : (sumAll (between 0 d) fun i => (T i).toNat) ≤ sumAll (between 0 d) fun i => (x i).toNat) :
    ∀ i, i < d → x i = T i := by
  intro i hi
  have parts : (sumAll (between 0 d) fun i => (T i).toNat) = sumAll (between 0 d) fun i => (x i).toNat + (T i && !x i).toNat := sum_congr fun i mem => by
    have := sub i (mem_between.1 mem).2
    cases l : x i <;> cases o : T i <;> simp_all
  rw [sum_plus] at parts
  have := sum_has (f := fun i => (T i && !x i).toNat) (mem_between.2 ⟨Nat.zero_le i, hi⟩)
  have := sub i hi
  cases l : x i <;> cases o : T i <;> simp_all <;> omega

/-- What the invariants say when the loop has ended, for any set `T`. -/
abbrev Ended (B : Board) (s : Nat → Bool) (T x : Choice) (e nx : Nat → Nat) (k j m : Nat) : Prop :=
  (((sumAll (between 0 B.graph.length) fun i => (x i).toNat) + j = m ∧ m < k) ∧ (Happened B s T → m ≤ sumAll (between 0 B.graph.length) fun i => (T i).toNat)) ∧
    ∃ v, (((Listed x e B.graph.length k j m ∧ Apart x e B.graph.length k j m) ∧ Stacked B e v nx k j m) ∧ Firsts B s e v nx k j m) ∧
      (Happened B s T → (sumAll (between 0 B.graph.length) fun i => (T i).toNat) ≤ m → Said B T e v nx k j m)

/-- **The set that has been found is the first smallest one**, if this holds for every set `T`, also for the set itself. -/
theorem is_first [good : B.Good] {x : Choice} (input : ∀ d, d < B.detectors → s d = S.testBit d) (is : B.graph.syndrome x = S) (ended : ∀ T, Ended B s T x e nx k j m) (T : Choice) (same : B.graph.syndrome T = S) :
    B.graph.count x < B.graph.count T ∨ B.graph.count x = B.graph.count T ∧ B.graph.Before S x T := by
  obtain ⟨⟨⟨size, mk⟩, least⟩, v, ⟨⟨⟨on, apart⟩, stacked⟩, firsts⟩, come⟩ := ended T
  obtain ⟨⟨_, least'⟩, v', ⟨_, firsts'⟩, own⟩ := ended x
  have hx : Happened B s x := fun r hr => bits_near input is r hr
  have hT : Happened B s T := fun r hr => bits_near input same r hr
  have most := least' hx
  have most' := least hT
  obtain rfl : j = 0 := by omega
  show ((List.range B.graph.length).filter x).length < ((List.range B.graph.length).filter T).length ∨
    ((List.range B.graph.length).filter x).length = ((List.range B.graph.length).filter T).length ∧ _
  rw [← count_sum, ← count_sum]
  by_cases lt : m < sumAll (between 0 B.graph.length) fun i => (T i).toNat
  · exact .inl (by omega)
  · exact .inr ⟨by omega, before on apart stacked firsts mk firsts' (comes_of (own hx (by omega))) (comes_of (come hT (by omega)))
      (fun sub => same_set sub (by omega)) hT fun d hd => (input d hd).symm⟩

end DecoderProof.IR.Named.Order
