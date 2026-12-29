import LerProof.FewestSearch
import LerProof.LocalPrice
import LerProof.Order
/-!
# Potentials for the search for the fewest faults

`X h j b` bounds the total price of all fault sets that the search finds after a run that ended at `h` in class `j` with
slack `b`, and `Y a g b` the same before a run from `a` in group `g`.  `T k a c` bounds the total price of all walks from `a`
to `c` with `k` faults that do not come back to `a`.
-/
namespace LerProof.Fewest
open DecoderProof
open Net (edges places)

namespace Rules

/-- The local inequalities for the tables.  `J` and `G` are the numbers of classes and of groups at a node. -/
structure Costs (R : Rules) (N : Net) (K : Nat) (q : Nat → Rat) (T : Nat → Nat → Nat → Rat) (J G : Nat → Nat)
    (X Y : Nat → Nat → Nat → Rat) : Prop where
  q_nonneg : ∀ i, 0 ≤ q i
  T_nonneg : ∀ k a c, 0 ≤ T k a c
  X_nonneg : ∀ h j b, 0 ≤ X h j b
  Y_nonneg : ∀ a g b, 0 ≤ Y a g b
  J_pos : ∀ h ≤ N.near, 0 < J h
  G_pos : ∀ a ≤ N.near, a ≠ N.far → 0 < G a
  group_lt : ∀ h x, h ≤ N.near → h ≠ N.far → x ∈ R.ends N h → R.group h x < G x
  after_lt : ∀ a g i c j, N.Uses ⟨i, a, c⟩ → R.after a g i = some j → j < J c
  /-- The empty walk, and one more fault at the end of a walk. -/
  T_self : ∀ a, 1 ≤ T 0 a a
  T_next : ∀ k a c, k < K → a ≤ N.near → a ≠ N.far → c ≤ N.far → c ≠ a →
    rsum (N.into c) (fun d => q d.1 * T k a d.2) ≤ T (k + 1) a c
  far_close : R.close N.far ≤ R.low N.far
  X_stop : ∀ h j b, h ≤ N.near → j < J h → b ≤ R.top h → R.close h ≤ b → 1 ≤ X h j b
  /-- A gap. -/
  X_ge : ∀ h j b, h ≤ N.near → h ≠ N.far → j < J h → R.low h ≤ b → b ≤ R.top h → b < R.close h →
    rsum ((R.ends N h).filter fun x => !R.hide h j x && decide (R.gap h x + R.low x ≤ b)) (fun x =>
      Y x (R.group h x) (min (b - R.gap h x) (R.top x)) +
        if R.cut h x then X x 0 (min (b - R.gap h x) (R.top x)) else 0) ≤ X h j b
  /-- One fault, or a piece of a longer run. -/
  Y_ge : ∀ a g b, a ≤ N.near → a ≠ N.far → g < G a → R.low a ≤ b → b ≤ R.top a →
    rsum (N.darts a) (fun d => match R.after a g d.1 with
      | none => 0
      | some j => q d.1 * X d.2 j (R.saved a d.2 b)) +
    rsum ((List.range (N.n + 1)).filter fun c => c != a) (fun c =>
      rsum (List.range (K - 1)) (fun k => T (k + 2) a c) * X c 0 (R.saved a c b) + T K a c * Y c 0 (R.saved a c b))
      ≤ Y a g b

/-- The potential. -/
def value (X Y : Nat → Nat → Nat → Rat) : Stage → Rat
  | .free h j b => X h j b
  | .go a g b => Y a g b

/-- Stages that the search visits. -/
def Visits (R : Rules) (N : Net) (J G : Nat → Nat) : Stage → Prop
  | .free h j b => h ≤ N.near ∧ j < J h ∧ R.low h ≤ b ∧ b ≤ R.top h
  | .go a g b => a ≤ N.near ∧ (a ≠ N.far → g < G a) ∧ R.low a ≤ b ∧ b ≤ R.top a

theorem ends_le {R : Rules} {N : Net} {h a : Nat} (ha : a ∈ R.ends N h) : a ≤ N.near ∧ a ≠ N.far := by grind [ends]

end Rules

variable {R : Rules} {N : Net} {K : Nat}

private theorem add_le_add {a b c d : Rat} (h : a ≤ b) (h' : c ≤ d) : a + c ≤ b + d := by grind

theorem _root_.LerProof.Net.dart_ne (hN : N.Ok) {i a c : Nat} (h : N.Uses ⟨i, a, c⟩) : a ≠ c := fun e => by
  have := hN.loopless i h.1
  rcases h.2.1 with ⟨h₁, h₂⟩ | ⟨h₁, h₂⟩ <;> simp only at h₁ h₂ <;> omega

theorem walks_walk {a k : Nat} {r : List Nat × Nat} (h : r ∈ walks N a k) :
    ∃ P, N.Walk a P r.2 ∧ P.length = k ∧ (0 < k → r.2 ≠ a) := by
  induction k generalizing r with
  | zero => simp only [walks, List.mem_singleton] at h; subst h; exact ⟨[], rfl, rfl, fun h => absurd h (Nat.lt_irrefl _)⟩
  | succ k ih =>
    obtain ⟨r', hr', h⟩ := List.mem_flatMap.1 h
    obtain ⟨i, hu, ne, -⟩ := mem_longer.1 h
    obtain ⟨P, hP, len, -⟩ := ih hr'
    exact ⟨P ++ [⟨i, r'.2, r.2⟩], hP.snoc (d := ⟨i, r'.2, r.2⟩) hu, by simp [len], fun _ => ne⟩

theorem walks_far {k : Nat} : walks N N.far (k + 1) = [] := by
  refine List.flatMap_eq_nil_iff.2 fun r hr => List.eq_nil_iff_forall_not_mem.2 fun r' h => ?_
  obtain ⟨i, hu, -⟩ := mem_longer.1 h
  obtain ⟨P, hP, -⟩ := walks_walk hr
  exact hu.2.2.1 (Net.Reach.of_far ⟨P, hP⟩)

namespace Rules.Costs
variable {q : Nat → Rat} {T : Nat → Nat → Nat → Rat} {J G : Nat → Nat} {X Y : Nat → Nat → Nat → Rat}

/-- The price of all walks from `a` with `k` faults, when a walk that ends at `c` is worth `Z c`. -/
theorem walks_le (h : R.Costs N K q T J G X Y) (hN : N.Ok) {a : Nat} (ha : a ≤ N.near) (hf : a ≠ N.far) {k : Nat}
    (hk : k ≤ K) {Z : Nat → Rat} (hZ : ∀ c, 0 ≤ Z c) :
    rsum (walks N a k) (fun r => wgt q r.1 * Z r.2) ≤ rsum (List.range (N.n + 2)) (fun c => T k a c * Z c) ∧
    (0 < k → rsum (walks N a k) (fun r => wgt q r.1 * Z r.2) ≤
      rsum ((List.range (N.n + 1)).filter fun c => c != a) fun c => T k a c * Z c) := by
  have wide (k : Nat) : rsum ((List.range (N.n + 1)).filter fun c => c != a) (fun c => T k a c * Z c) ≤
      rsum (List.range (N.n + 2)) fun c => T k a c * Z c := by
    rw [rsum_filter, List.range_succ (n := N.n + 1), rsum_append]
    have := rsum_nonneg (l := [N.n + 1]) (f := fun c => T k a c * Z c) fun c _ => Rat.mul_nonneg (h.T_nonneg ..) (hZ c)
    have := rsum_le (l := List.range (N.n + 1)) (f := fun c => if c != a then T k a c * Z c else 0) (g := fun c => T k a c * Z c)
      fun c _ => by show (if c != a then T k a c * Z c else 0) ≤ T k a c * Z c; split; exact Rat.le_refl; exact Rat.mul_nonneg (h.T_nonneg ..) (hZ c)
    grind
  induction k generalizing Z with
  | zero =>
    refine ⟨?_, fun e => absurd e (Nat.lt_irrefl _)⟩
    rw [walks, rsum_cons, rsum_nil, wgt, Rat.one_mul, Rat.add_zero, ← rsum_unit (Nat.lt_succ_of_le ha) Z]
    refine rsum_le fun c _ => ?_
    split
    · rename_i e; subst e; exact Rat.mul_le_mul_of_nonneg_right (h.T_self a) (hZ a)
    · rw [Rat.zero_mul]; exact Rat.mul_nonneg (h.T_nonneg ..) (hZ c)
  | succ k ih =>
    -- The worth of one more fault.
    let more (c : Nat) : Rat := rsum (N.darts c) fun d => if d.2 != a then q d.1 * Z d.2 else 0
    have hm (c : Nat) : 0 ≤ more c := rsum_nonneg fun d _ => by
      split
      · exact Rat.mul_nonneg (h.q_nonneg _) (hZ _)
      · exact Rat.le_refl
    have long (r : List Nat × Nat) :
        rsum (longer N (fun _ => true) a r) (fun r => wgt q r.1 * Z r.2) = wgt q r.1 * more r.2 := by
      simp only [longer, rsum_map, rsum_filter, more, ← rsum_mul, Bool.and_true]
      refine rsum_congr fun d _ => ?_
      split
      · simp only [wgt_append, wgt]; grind
      · exact (Rat.mul_zero _).symm
    suffices le : rsum (walks N a (k + 1)) (fun r => wgt q r.1 * Z r.2) ≤
        rsum ((List.range (N.n + 1)).filter fun c => c != a) fun c => T (k + 1) a c * Z c from
      ⟨Rat.le_trans le (wide (k + 1)), fun _ => le⟩
    rw [walks, rsum_flatMap, rsum_congr fun r _ => long r]
    refine Rat.le_trans (ih (by omega) hm (fun k => ?_)).1 ?_
    · rw [rsum_filter, List.range_succ (n := N.n + 1), rsum_append]
      have := rsum_nonneg (l := [N.n + 1]) (f := fun c => T k a c * more c) fun c _ => Rat.mul_nonneg (h.T_nonneg ..) (hm c)
      have := rsum_le (l := List.range (N.n + 1)) (f := fun c => if c != a then T k a c * more c else 0)
        (g := fun c => T k a c * more c) fun c _ => by
          show (if c != a then T k a c * more c else 0) ≤ T k a c * more c; split; exact Rat.le_refl; exact Rat.mul_nonneg (h.T_nonneg ..) (hm c)
      grind
    have swap := hN.rsum_into fun c i b => T k a c * if b != a then q i * Z b else 0
    simp only [rsum_mul] at swap
    rw [swap]
    have none : N.into (N.n + 1) = [] := by
      simp only [Net.into, List.flatMap_eq_nil_iff]; intro i _; simp
    rw [List.range_succ (n := N.n + 1), rsum_append, rsum_cons, none, rsum_nil, rsum_nil, Rat.add_zero, Rat.add_zero,
      rsum_filter]
    refine rsum_le fun c hc => ?_
    split
    · rename_i ok
      have step := Rat.mul_le_mul_of_nonneg_left
        (h.T_next k a c hk ha hf (Nat.le_of_lt_succ (List.mem_range.1 hc)) (by simpa using ok)) (hZ c)
      rw [← rsum_mul] at step
      have : (fun d : Nat × Nat => T k a d.2 * (q d.1 * Z c)) = fun d => Z c * (q d.1 * T k a d.2) := by funext d; grind
      rw [this]; grind
    · simp only [Rat.mul_zero, rsum_zero]; exact Rat.le_refl

variable {u κ : Nat} {off : Nat → Nat}

private theorem le_of_units {a b : Nat} (h : u * a < u * b + u) : a ≤ b :=
  Nat.le_of_lt_succ (Nat.lt_of_mul_lt_mul_left (a := u) (by rwa [Nat.mul_succ]))

/-- The search only visits stages with a slack between the limits. -/
theorem visits (h : R.Costs N K q T J G X Y) (hN : N.Ok) (fit : R.Fit N K u κ off) {s : Stage} (hs : R.Visits N J G s) (hfar : R.stop s = false)
    {m : List Nat × Stage} (hm : m ∈ R.moves N K s) : R.Visits N J G m.2 := by
  cases s with
  | free g j b =>
    have far : g ≠ N.far := fun e => by
      have := h.far_close; have := hs.2.2.1; subst e
      simp only [Rules.stop, decide_eq_false_iff_not] at hfar; omega
    obtain ⟨x, hx, hm⟩ := List.mem_flatMap.1 hm
    obtain ⟨hx, low⟩ := List.mem_filter.1 hx
    have low := of_decide_eq_true (Bool.and_eq_true_iff.1 low).2
    obtain ⟨le, ne⟩ := ends_le hx
    have top : R.low x ≤ R.top x := le_of_units (u := u) (by have := fit.low x le; have := fit.top x le; omega)
    simp only [List.mem_cons] at hm
    obtain rfl | hm := hm
    · exact ⟨le, fun _ => h.group_lt g x hs.1 far hx, by omega, by omega⟩
    · split at hm
      · obtain rfl := List.mem_singleton.1 hm; exact ⟨le, h.J_pos x le, by omega, by omega⟩
      · simp at hm
  | go a g b =>
    have slack {P : List Dart} {c : Nat} (hP : N.Walk a P c) (hc : c ≠ a) (len : P.length ≤ K) :
        R.low c ≤ R.saved a c b ∧ R.saved a c b ≤ R.top c := by
      have le := hP.end_le hN hs.1
      have g := fit.gain a P c hs.1 hP hc len
      have up := (Net.height_le_gain hs.1 le).1
      have la := fit.low a hs.1; have lc := fit.low c le; have tc := fit.top c le
      have h₁ : R.low c ≤ R.low a + R.gain a c := le_of_units (u := u) (by rw [Nat.mul_add]; omega)
      have h₂ : R.low c ≤ R.top c := le_of_units (u := u) (by omega)
      have := hs.2.2.1; simp only [saved]; omega
    rcases List.mem_append.1 hm with hm | hm
    · obtain ⟨d, hd, hm⟩ := List.mem_flatMap.1 hm
      have hu := Net.mem_darts.1 hd
      split at hm
      · simp at hm
      · rename_i j hj
        obtain rfl := List.mem_singleton.1 hm
        exact ⟨Nat.le_succ_of_le (hN.dart_le hd), h.after_lt a g d.1 d.2 j hu hj, 
          slack (P := [⟨d.1, a, d.2⟩]) ⟨hu, rfl, rfl⟩ (Net.dart_ne hN hu).symm (by simpa using Nat.le_of_succ_le fit.len)⟩
    · have le {r : List Nat × Nat} {k : Nat} (hr : r ∈ walks N a k) : r.2 ≤ N.near := by
        obtain ⟨P, hP, -⟩ := walks_walk hr; exact hP.end_le hN hs.1
      rcases List.mem_append.1 hm with hm | hm
      · obtain ⟨k, hk, hm⟩ := List.mem_flatMap.1 hm
        obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hm
        obtain ⟨P, hP, len, ne⟩ := walks_walk hr
        exact ⟨le hr, h.J_pos _ (le hr), slack hP (ne (by omega)) (by have := List.mem_range.1 hk; omega)⟩
      · obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hm
        obtain ⟨P, hP, len, ne⟩ := walks_walk hr
        exact ⟨le hr, h.G_pos _ (le hr), slack hP (ne (by have := fit.len; omega)) (by omega)⟩

/-- The sets that the search finds from a stage weigh at most the potential there. -/
theorem found_le (h : R.Costs N K q T J G X Y) (hN : N.Ok) (fit : R.Fit N K u κ off) (n : Nat) (s : Stage) (hs : R.Visits N J G s) :
    rsum (R.found N K n s) (wgt q) ≤ value X Y s := by
  have nonneg (s : Stage) : 0 ≤ value X Y s := by
    cases s
    · exact h.X_nonneg ..
    · exact h.Y_nonneg ..
  have stop {s : Stage} (hs : R.Visits N J G s) (st : R.stop s = true) : rsum [[]] (wgt q) ≤ value X Y s := by
    cases s with
    | free g j b => simpa [wgt, Rat.add_zero, value] using h.X_stop g j b hs.1 hs.2.1 hs.2.2.2 (of_decide_eq_true st)
    | go a g b => simp [Rules.stop] at st
  induction n generalizing s with
  | zero =>
    simp only [found]
    split
    · rename_i st; exact stop hs st
    · exact nonneg s
  | succ n ih =>
    simp only [found]
    split
    · rename_i st; exact stop hs st
    · rename_i st
      have st := Bool.eq_false_iff.2 st
      rw [rsum_flatMap]
      have move : ∀ m ∈ R.moves N K s, rsum ((R.found N K n m.2).map (m.1 ++ ·)) (wgt q) ≤ wgt q m.1 * value X Y m.2 := by
        intro m hm
        rw [rsum_map, rsum_congr fun F _ => wgt_append q m.1 F, rsum_mul]
        exact Rat.mul_le_mul_of_nonneg_left (ih m.2 (h.visits hN fit hs st hm)) (wgt_nonneg h.q_nonneg _)
      refine Rat.le_trans (rsum_le move) ?_
      cases s with
      | free g j b =>
        have below : b < R.close g := by simpa [Rules.stop] using st
        have far : g ≠ N.far := fun e => by have := h.far_close; have := hs.2.2.1; subst e; omega
        refine Rat.le_trans ?_ (h.X_ge g j b hs.1 far hs.2.1 hs.2.2.1 hs.2.2.2 below)
        simp only [moves, gaps, rsum_flatMap]
        refine rsum_le fun x _ => ?_
        simp only [rsum_cons, wgt, Rat.one_mul, value]
        split <;> simp [Rat.add_zero, wgt, Rat.one_mul]
      | go a g b =>
        by_cases far : a = N.far
        · subst far
          have none : R.moves N K (.go N.far g b) = [] := by
            obtain ⟨K, rfl⟩ : ∃ k, K = k + 2 := ⟨K - 2, by have := fit.len; omega⟩
            have : N.darts N.far = [] := List.eq_nil_iff_forall_not_mem.2 fun d hd => (Net.mem_darts.1 hd).2.2.1 rfl
            simp [moves, singles, pieces, this, walks_far]
          rw [none, rsum_nil]; exact nonneg _
        refine Rat.le_trans ?_ (h.Y_ge a g b hs.1 far (hs.2.1 far) hs.2.2.1 hs.2.2.2)
        simp only [moves, rsum_append]
        refine add_le_add ?_ ?_
        · rw [singles, rsum_flatMap]
          refine rsum_le fun d _ => ?_
          cases R.after a g d.1 with
          | none => exact Rat.le_refl
          | some j => simp only [rsum_cons, rsum_nil, wgt, Rat.mul_one, Rat.add_zero, value]; exact Rat.le_refl
        · simp only [pieces, rsum_append, rsum_flatMap, rsum_map, value]
          have ends : rsum (List.range (K - 1)) (fun k => rsum (walks N a (k + 2)) fun r => wgt q r.1 * X r.2 0 (R.saved a r.2 b))
              ≤ rsum ((List.range (N.n + 1)).filter fun c => c != a) fun c =>
                rsum (List.range (K - 1)) (fun k => T (k + 2) a c) * X c 0 (R.saved a c b) := by
            refine Rat.le_trans (rsum_le fun k hk => ((h.walks_le hN hs.1 far (k := k + 2)
              (by have := List.mem_range.1 hk; omega) (Z := fun c => X c 0 (R.saved a c b)) fun c => h.X_nonneg ..).2 (by omega))) ?_
            rw [rsum_comm]
            refine rsum_le fun c _ => ?_
            rw [Rat.mul_comm (rsum _ _), ← rsum_mul, rsum_congr fun k _ => Rat.mul_comm ..]; exact Rat.le_refl
          have more := (h.walks_le hN hs.1 far (Nat.le_refl K) (Z := fun c => Y c 0 (R.saved a c b))
            fun c => h.Y_nonneg ..).2 (by have := fit.len; omega)
          rw [rsum_add]
          exact add_le_add ends more

/-! ## The bound -/

/-- The potential at the near side bounds the price of all sets that the search finds from there. -/
theorem start_le (h : R.Costs N K q T J G X Y) (hN : N.Ok) (fit : R.Fit N K u κ off) {b : Nat}
    (hb : off N.near ≤ u * b) (hb' : b ≤ R.top N.near) (n : Nat) :
    rsum (R.found N K n (.free N.near 0 b)) (wgt q) ≤ X N.near 0 b := by
  refine h.found_le hN fit n (.free N.near 0 b) ⟨Nat.le_refl _, h.J_pos _ (Nat.le_refl _), ?_, hb'⟩
  have low := (fit.low N.near (Nat.le_refl _)).2
  exact le_of_units (u := u) (by omega)

/-- **The matching theorem for the chain with the fewest faults**, for edges that flip independently. -/
theorem flips (h : R.Costs N K q T J G X Y) (hN : N.Ok) (hJ : N.Joined) (fit : R.Fit N K u κ off) {b : Nat}
    (hb : off N.near ≤ u * b) (hb' : b ≤ R.top N.near) {ps : List Rat} (law : Law ps) (hq : ∀ i, ps.getD i 0 ≤ q i) :
    Pr ps (N.Bad κ) ≤ X N.near 0 b := by
  obtain ⟨n, find⟩ := cover hN hJ fit hb hb'
  refine Rat.le_trans (Pr_cover law hq (R.found N K n (.free N.near 0 b)) fun y hy => ?_) (h.start_le hN fit hb hb' n)
  obtain ⟨F, hF, hn, hs⟩ := find y hy
  exact ⟨F, hF, hn, fun i hi => (hs i hi).2⟩

/-- **The matching theorem for weaker noise.**  If all sets that the search finds have at least `t` faults, and the fault
probabilities are at most `r` times the prices, the bound falls by the factor `r ^ t`. -/
theorem power (h : R.Costs N K q T J G X Y) (hN : N.Ok) (hJ : N.Joined) (fit : R.Fit N K u κ off) {b : Nat}
    (hb : off N.near ≤ u * b) (hb' : b ≤ R.top N.near) {t : Nat}
    (order : ∀ {n F}, F ∈ R.found N K n (.free N.near 0 b) → t ≤ F.length) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {den : Nat}
    {cs : List Channel} (hc : Exclusive den cs) (hq : ∀ i, (LerProof.load i cs : Rat) / den ≤ r * q i) :
    flipped den (fun y => ind (N.Bad κ y)) cs quiet ≤ r ^ t * X N.near 0 b := by
  obtain ⟨n, find⟩ := cover hN hJ fit hb hb'
  refine Rat.le_trans (flipped_cover hc hq (R.found N K n (.free N.near 0 b)) fun y hy => ?_)
    (Rat.le_trans (rsum_scale (fun _ hF => order hF) h.q_nonneg h₀ h₁)
      (Rat.mul_le_mul_of_nonneg_left (h.start_le hN fit hb hb' n) (Rat.pow_nonneg h₀)))
  obtain ⟨F, hF, hn, hs⟩ := find y hy
  exact ⟨F, hF, hn, fun i hi => (hs i hi).2⟩

/-- **The matching theorem for the chain with the fewest faults**, for exclusive faults. -/
theorem channels (h : R.Costs N K q T J G X Y) (hN : N.Ok) (hJ : N.Joined) (fit : R.Fit N K u κ off) {b : Nat}
    (hb : off N.near ≤ u * b) (hb' : b ≤ R.top N.near) {den : Nat} {cs : List Channel} (hc : Exclusive den cs)
    (hq : ∀ i, (LerProof.load i cs : Rat) / den ≤ q i) :
    flipped den (fun y => ind (N.Bad κ y)) cs quiet ≤ X N.near 0 b := by
  obtain ⟨n, find⟩ := cover hN hJ fit hb hb'
  refine Rat.le_trans (flipped_cover hc hq (R.found N K n (.free N.near 0 b)) fun y hy => ?_) (h.start_le hN fit hb hb' n)
  obtain ⟨F, hF, hn, hs⟩ := find y hy
  exact ⟨F, hF, hn, fun i hi => (hs i hi).2⟩

end Rules.Costs
end LerProof.Fewest
