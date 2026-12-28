import LerProof.Local
import LerProof.Channel
/-!
# Potentials for the local search

`X h b` bounds the total price of all fault sets that the search finds after a run that ended at `h`, or a gap cut at `h`,
with slack `b`, and `Y a b` the same before a run from `a`.  `K a c` bounds the total price of all runs from `a` to `c`
that stay in the neighbourhood of `a`.  Slacks lie between `-dip` and `cap`, so the tables are finite.
-/
namespace LerProof
open DecoderProof
open Net (edges places)

/-- The edges on which a run can reach `c`, each with the node where it comes from. -/
def Net.into (N : Net) (c : Nat) : List (Nat × Nat) :=
  (List.range N.m).flatMap fun i =>
    (if N.v i = c ∧ c ≠ N.near ∧ N.u i ≠ N.far then [(i, N.u i)] else [])
      ++ if N.u i = c ∧ c ≠ N.near ∧ N.v i ≠ N.far then [(i, N.v i)] else []

namespace Rules

/-- The local inequalities for the tables. -/
structure Costs (R : Rules) (N : Net) (q : Nat → Rat) (K : Nat → Nat → Rat) (X Y : Nat → Int → Rat) : Prop where
  q_nonneg : ∀ i, 0 ≤ q i
  K_nonneg : ∀ a c, 0 ≤ K a c
  X_nonneg : ∀ h b, 0 ≤ X h b
  Y_nonneg : ∀ a b, 0 ≤ Y a b
  /-- No run is cut at the far side, and a gap is not needed there. -/
  far_cut : ∀ a, R.cut a N.far = false
  far_last : R.last N.far ≤ -R.dip N.far
  /-- Runs: the empty run, and one more fault at the end of a run. -/
  K_self : ∀ a, a ≤ N.near → a ≠ N.far → 1 ≤ K a a
  K_ge : ∀ a c, a ≤ N.near → a ≠ N.far → c ≤ N.far → c ≠ a → R.sees a c = true →
    rsum (N.into c) (fun d => q d.1 * K a d.2) ≤ K a c
  X_stop : ∀ h (b : Int), h ≤ N.near → b ≤ R.cap h → R.last h ≤ b → 1 ≤ X h b
  /-- A gap in front of a run or of the rest of a gap. -/
  X_ge : ∀ h (b : Int), h ≤ N.near → h ≠ N.far → -R.dip h ≤ b → b ≤ R.cap h → b < R.last h →
    rsum ((R.ends N h).filter fun a => decide (-R.dip a ≤ b - R.gap h a)) (fun a =>
      Y a (min (b - R.gap h a) (R.cap a)) + if R.cut h a then X a (min (b - R.gap h a) (R.cap a)) else 0) ≤ X h b
  /-- A run in front of a gap or of the rest of a run. -/
  Y_ge : ∀ a (b : Int), a ≤ N.near → a ≠ N.far → -R.dip a ≤ b → b ≤ R.cap a →
    rsum ((List.range (N.n + 1)).filter fun c => c != a && R.sees a c) (fun c =>
      K a c * if -R.dip c ≤ b + R.gain a c then X c (min (b + R.gain a c) (R.cap c))
        + (if R.cut a c then Y c (min (b + R.gain a c) (R.cap c)) else 0) else 0) ≤ Y a b

/-- The potential. -/
def value (X Y : Nat → Int → Rat) : Stage → Rat
  | .free h b => X h b
  | .go a b => Y a b

/-- Stages that the search visits. -/
def Visits (R : Rules) (N : Net) : Stage → Prop
  | .free h b => h ≤ N.near ∧ -R.dip h ≤ b ∧ b ≤ R.cap h
  | .go a b => a ≤ N.near ∧ a ≠ N.far ∧ -R.dip a ≤ b ∧ b ≤ R.cap a

end Rules

/-! ## Sums over edges -/

theorem rsum_filter {α : Type} (l : List α) (p : α → Bool) (f : α → Rat) :
    rsum (l.filter p) f = rsum l fun a => if p a then f a else 0 := by
  induction l with
  | nil => rfl
  | cons a l ih => cases h : p a <;> simp [h, ih, Rat.zero_add]

private theorem rsum_ite {α : Type} (A : Prop) [Decidable A] (a : α) (f : α → Rat) :
    rsum (if A then [a] else []) f = if A then f a else 0 := by
  split <;> simp [Rat.add_zero]

/-- Each edge counts once at the node where a run enters it and once at the node where the run leaves it. -/
theorem Net.Ok.rsum_into {N : Net} (hN : N.Ok) (f : Nat → Nat → Nat → Rat) :
    rsum (List.range (N.n + 2)) (fun a => rsum (N.darts a) fun d => f a d.1 d.2)
      = rsum (List.range (N.n + 2)) fun c => rsum (N.into c) fun d => f d.2 d.1 c := by
  have one {b : Nat} (hb : b ≤ N.near) (A : Nat → Prop) [DecidablePred A] (g : Nat → Rat) :
      rsum (List.range (N.n + 2)) (fun a => if b = a ∧ A a then g a else 0) = if A b then g b else 0 := by
    rw [← rsum_unit (Nat.lt_succ_of_le hb) fun a => if A a then g a else 0]
    exact rsum_congr fun a _ => by by_cases h : b = a <;> simp [h, Rat.one_mul, Rat.zero_mul]
  simp only [Net.darts, Net.into, rsum_flatMap, rsum_append, rsum_ite]
  rw [rsum_comm, rsum_comm (List.range (N.n + 2)) (List.range N.m)]
  refine rsum_congr fun i hi => ?_
  have hi := List.mem_range.1 hi
  simp only [rsum_add]
  rw [one (hN.u_le i hi) (fun a => a ≠ N.far ∧ N.v i ≠ N.near) fun a => f a i (N.v i),
    one (hN.v_le i hi) (fun a => a ≠ N.far ∧ N.u i ≠ N.near) fun a => f a i (N.u i),
    one (hN.v_le i hi) (fun c => c ≠ N.near ∧ N.u i ≠ N.far) fun c => f (N.u i) i c,
    one (hN.u_le i hi) (fun c => c ≠ N.near ∧ N.v i ≠ N.far) fun c => f (N.v i) i c]
  simp only [and_comm]

namespace Rules.Costs
variable {R : Rules} {N : Net} {q : Nat → Rat} {K : Nat → Nat → Rat} {X Y : Nat → Int → Rat}

/-- The price of all runs from `a`, when a run that ends at `c` is worth `Z c`. -/
theorem runs_le (h : R.Costs N q K X Y) (hN : N.Ok) {a : Nat} (ha : a ≤ N.near) (hf : a ≠ N.far) (k : Nat)
    {Z : Nat → Rat} (hZ : ∀ c, 0 ≤ Z c) : rsum (runs N (R.sees a) a k) (fun r => wgt q r.1 * Z r.2)
      ≤ rsum ((List.range (N.n + 1)).filter fun c => c != a && R.sees a c) fun c => K a c * Z c := by
  induction k generalizing Z with
  | zero => exact rsum_nonneg fun c _ => Rat.mul_nonneg (h.K_nonneg _ _) (hZ c)
  | succ k ih =>
    -- The worth of one more fault.
    let more (c : Nat) : Rat := rsum (N.darts c) fun d => if d.2 != a && R.sees a d.2 then q d.1 * Z d.2 else 0
    have hm (c : Nat) : 0 ≤ more c := rsum_nonneg fun d _ => by
      split
      · exact Rat.mul_nonneg (h.q_nonneg _) (hZ _)
      · exact Rat.le_refl
    have long (r : List Nat × Nat) : rsum (longer N (R.sees a) a r) (fun r => wgt q r.1 * Z r.2) = wgt q r.1 * more r.2 := by
      simp only [longer, rsum_map, rsum_filter, more, ← rsum_mul]
      refine rsum_congr fun d _ => ?_
      split
      · simp only [wgt_append, wgt]; grind
      · exact (Rat.mul_zero _).symm
    rw [runs, rsum_append, long, rsum_flatMap, rsum_congr fun r _ => long r]
    have first : more a + rsum ((List.range (N.n + 1)).filter fun c => c != a && R.sees a c) (fun c => K a c * more c)
        ≤ rsum (List.range (N.n + 2)) fun c => K a c * more c := by
      rw [← rsum_unit (Nat.lt_succ_of_le ha) more, rsum_filter, List.range_succ (n := N.n + 1), rsum_append, rsum_append]
      have low : rsum (List.range (N.n + 1)) (fun c => (if a = c then 1 else 0) * more c)
          + rsum (List.range (N.n + 1)) (fun c => if c != a && R.sees a c then K a c * more c else 0)
          ≤ rsum (List.range (N.n + 1)) fun c => K a c * more c := by
        rw [← rsum_add]
        refine rsum_le fun c _ => ?_
        have hK := Rat.mul_nonneg (h.K_nonneg a c) (hm c)
        by_cases e : a = c
        · subst e
          have := Rat.mul_le_mul_of_nonneg_right (h.K_self a ha hf) (hm a)
          simp; grind
        · simp only [if_neg e]; split <;> grind
      have top : rsum [N.n + 1] (fun c => (if a = c then 1 else 0) * more c) ≤ rsum [N.n + 1] fun c => K a c * more c := by
        refine rsum_le fun c _ => ?_
        by_cases e : a = c
        · subst e; simpa using Rat.mul_le_mul_of_nonneg_right (h.K_self a ha hf) (hm a)
        · rw [if_neg e, Rat.zero_mul]; exact Rat.mul_nonneg (h.K_nonneg _ _) (hm c)
      grind
    have swap := hN.rsum_into fun c i b => K a c * if b != a && R.sees a b then q i * Z b else 0
    simp only [rsum_mul] at swap
    have last : rsum (List.range (N.n + 2)) (fun c => rsum (N.into c) fun d =>
          K a d.2 * if c != a && R.sees a c then q d.1 * Z c else 0)
        ≤ rsum ((List.range (N.n + 1)).filter fun c => c != a && R.sees a c) fun c => K a c * Z c := by
      have none : N.into (N.n + 1) = [] := by
        simp only [Net.into, List.flatMap_eq_nil_iff]; intro i _; simp
      rw [List.range_succ (n := N.n + 1), rsum_append, rsum_cons, none, rsum_nil, rsum_nil, Rat.add_zero, Rat.add_zero,
        rsum_filter]
      refine rsum_le fun c hc => ?_
      split
      · rename_i ok
        have ok := Bool.and_eq_true_iff.1 ok
        have step := Rat.mul_le_mul_of_nonneg_left
          (h.K_ge a c ha hf (Nat.le_of_lt_succ (List.mem_range.1 hc)) (by simpa using ok.1) ok.2) (hZ c)
        rw [← rsum_mul] at step
        have : (fun d : Nat × Nat => K a d.2 * (q d.1 * Z c)) = fun d => Z c * (q d.1 * K a d.2) := by funext d; grind
        rw [this]; grind
      · simp only [Rat.mul_zero, rsum_zero]; exact Rat.le_refl
    have := ih hm
    rw [← swap] at last
    simp only [wgt, Rat.one_mul]
    exact Rat.le_trans (Rat.add_le_add_left.2 this) (Rat.le_trans first last)

end Rules.Costs

namespace Rules

/-- The first node of a new run or gap. -/
theorem ends_le {R : Rules} {N : Net} {h a : Nat} (ha : a ∈ R.ends N h) : a ≤ N.near ∧ a ≠ N.far := by grind [ends]

theorem runs_end {R : Rules} {N : Net} (hN : N.Ok) {a k : Nat} {r : List Nat × Nat} (h : r ∈ runs N (R.sees a) a k) :
    r.2 ≤ N.far := by
  cases k with
  | zero => simp [runs] at h
  | succ k =>
    simp only [runs, List.mem_append, List.mem_flatMap] at h
    obtain h | ⟨_, _, h⟩ := h <;> obtain ⟨i, hu, _⟩ := mem_longer.1 h <;> exact hN.dart_le (d := (i, r.2)) (Net.mem_darts.2 hu)

namespace Costs
variable {R : Rules} {N : Net} {q : Nat → Rat} {K : Nat → Nat → Rat} {X Y : Nat → Int → Rat}

/-- The search only visits stages with a slack between the limits. -/
theorem visits (h : R.Costs N q K X Y) (hN : N.Ok) {s : Stage} (hs : R.Visits N s) {m : List Nat × Stage}
    (hm : m ∈ R.moves N s) : R.Visits N m.2 := by
  cases s with
  | free g b =>
    obtain ⟨a, ha, hm⟩ := List.mem_flatMap.1 hm
    obtain ⟨ha, low⟩ := List.mem_filter.1 ha
    have low := of_decide_eq_true low
    obtain ⟨le, ne⟩ := ends_le ha
    simp only [onward, List.mem_cons] at hm
    obtain rfl | hm := hm
    · exact ⟨le, ne, by omega, by omega⟩
    · split at hm
      · obtain rfl := List.mem_singleton.1 hm; exact ⟨le, by omega, by omega⟩
      · simp at hm
  | go a b =>
    obtain ⟨r, hr, hm⟩ := List.mem_flatMap.1 hm
    obtain ⟨hr, low⟩ := List.mem_filter.1 hr
    have low := of_decide_eq_true low
    have le := runs_end hN hr
    simp only [onward, List.mem_cons] at hm
    obtain rfl | hm := hm
    · exact ⟨Nat.le_succ_of_le le, by omega, by omega⟩
    · split at hm
      · rename_i hc
        obtain rfl := List.mem_singleton.1 hm
        exact ⟨Nat.le_succ_of_le le, fun e => by simp [e, h.far_cut] at hc, by omega, by omega⟩
      · simp at hm

/-- The sets that the search finds from a stage weigh at most the potential there. -/
theorem found_le (h : R.Costs N q K X Y) (hN : N.Ok) (n : Nat) (s : Stage) (hs : R.Visits N s) :
    rsum (R.found N n s) (wgt q) ≤ value X Y s := by
  have nonneg (s : Stage) : 0 ≤ value X Y s := by
    cases s
    · exact h.X_nonneg _ _
    · exact h.Y_nonneg _ _
  have stop {s : Stage} (hs : R.Visits N s) (st : R.stop s = true) : rsum [[]] (wgt q) ≤ value X Y s := by
    cases s with
    | free g b => simpa [wgt, Rat.add_zero, value] using h.X_stop g b hs.1 hs.2.2 (of_decide_eq_true st)
    | go a b => simp [Rules.stop] at st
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
      rw [rsum_flatMap]
      have move : ∀ m ∈ R.moves N s, rsum ((R.found N n m.2).map (m.1 ++ ·)) (wgt q) ≤ wgt q m.1 * value X Y m.2 := by
        intro m hm
        rw [rsum_map, rsum_congr fun F _ => wgt_append q m.1 F, rsum_mul]
        exact Rat.mul_le_mul_of_nonneg_left (ih m.2 (h.visits hN hs hm)) (wgt_nonneg h.q_nonneg _)
      refine Rat.le_trans (rsum_le move) ?_
      cases s with
      | free g b =>
        have far : g ≠ N.far := fun e => st (decide_eq_true (by have := h.far_last; have := hs.2.1; subst e; omega))
        refine Rat.le_trans ?_ (h.X_ge g b hs.1 far hs.2.1 hs.2.2 (Int.not_le.1 fun hl => st (decide_eq_true hl)))
        simp only [moves, rsum_flatMap]
        refine rsum_le fun a _ => ?_
        simp only [onward, rsum_cons, wgt, Rat.one_mul, value]
        split <;> simp [Rat.add_zero, wgt, Rat.one_mul]
      | go a b =>
        refine Rat.le_trans ?_ (h.Y_ge a b hs.1 hs.2.1 hs.2.2.1 hs.2.2.2)
        have worth (c : Nat) : 0 ≤ if -R.dip c ≤ b + R.gain a c then X c (min (b + R.gain a c) (R.cap c))
            + (if R.cut a c then Y c (min (b + R.gain a c) (R.cap c)) else 0) else 0 := by
          have := h.X_nonneg c (min (b + R.gain a c) (R.cap c)); have := h.Y_nonneg c (min (b + R.gain a c) (R.cap c))
          split
          · split <;> grind
          · exact Rat.le_refl
        refine Rat.le_trans ?_ (h.runs_le hN hs.1 hs.2.1 N.m worth)
        simp only [moves, rsum_flatMap, rsum_filter]
        refine rsum_le fun r _ => ?_
        simp only [decide_eq_true_eq]
        split
        · simp only [onward, rsum_cons, value]
          split <;> simp [Rat.add_zero] <;> grind
        · rw [Rat.mul_zero]; exact Rat.le_refl

end Costs
end Rules
end LerProof
